"""Tests for unified suite/CLI resolution, live mixed-group capped_rem, partial-overlap compare, and CLI auto-parallelism."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import cli as cli_mod
from benchrunner import pool as pool_mod
from benchrunner.cli import app
from benchrunner.sets import BENCHMARKS
from benchrunner.types import Choice, Observation, Outcome

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


class _SlowCappedEnv:
    """Picklable episode env sleeping briefly on step to exercise live mixed-group SimPool rebalancing."""

    def __init__(self, delay_s: float = 0.08) -> None:
        self._delay_s = delay_s
        self._seed = 0

    def reset(self, seed: int) -> Observation:
        self._seed = int(seed)
        return Observation(
            text=f"seed={self._seed}",
            menu=(Choice(id="go", text="Go"),),
            data={"seed": self._seed, "pid": os.getpid()},
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        time.sleep(self._delay_s)
        return Observation(text="done", menu=()), Outcome(done=True, success=True, reward=1.0)

    def metrics(self) -> dict[str, float]:
        return {"score": 1.0}


class _FastUncappedEnv:
    """Fast picklable episode env sharing the `default` SimPool group with a capped benchmark."""

    def reset(self, seed: int) -> Observation:
        return Observation(text=f"fast={seed}", menu=(Choice(id="go", text="Go"),))

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        time.sleep(0.01)
        return Observation(text="done", menu=()), Outcome(done=True, success=True, reward=1.0)


def _register_test_trio(monkeypatch: pytest.MonkeyPatch):
    """Register 3 lightweight benchmarks (closed, generate, episode) with dev and heldout splits."""

    def _read_closed(_raw: Path):
        for i in range(8):
            yield br.closed.pair(
                f"cl-{i}",
                f"Evidence {i}",
                [(f"Q{i}?", ["right", "wrong_a", "wrong_b"], 0)],
                group=f"cl-g-{i}",
                split="dev" if i < 4 else "heldout",
                fixed=True,
            )

    def _read_gen(_raw: Path):
        for i in range(8):
            yield br.generate.pair(
                f"gen-{i}",
                f"Emit ans-{i}",
                f"ans-{i}",
                group=f"gen-g-{i}",
                split="dev" if i < 4 else "heldout",
            )

    b_closed = br.closed.benchmark("el_closed", _read_closed, area="Logic")
    b_gen = br.generate.benchmark("el_gen", _read_gen, area="Coding")
    b_ep = br.episode.episode_benchmark(
        "el_ep",
        area="Control",
        make_env=_FastUncappedEnv,
        mission="Go",
        dev=(10, 11, 12, 13),
        heldout=(20, 21, 22),
        max_ticks=2,
    )
    for b in (b_closed, b_gen, b_ep):
        monkeypatch.setitem(BENCHMARKS, b.name, b)
    return b_closed, b_gen, b_ep


def test_limit_never_truncates_explicit_ids_in_suite_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--limit` applies only to non-ID slices and NEVER truncates explicit `ids` in SuiteConfig or CLI."""
    _register_test_trio(monkeypatch)
    for bname in ("el_closed", "el_gen", "el_ep"):
        br.ingest(BENCHMARKS[bname], tmp_path)

    cfg = br.SuiteConfig(
        name="mixed-ids",
        split="dev",
        limit=4,
        benchmarks={
            "el_closed": br.BenchmarkSlice(ids=("cl-0", "cl-1", "cl-2")),
            "el_gen": br.BenchmarkSlice(limit=4),
        },
    )
    suite_path = cfg.save(tmp_path / "mixed.yaml")

    # 1. Python `SuiteConfig.to_selections(..., limit=1)` keeps all 3 explicit IDs and limits only non-ID slice.
    sels = cfg.to_selections(tmp_path, tmp_path / "out", limit=1)
    by_name = {s.benchmark.name: s for s in sels}
    assert by_name["el_closed"].ids == ("cl-0", "cl-1", "cl-2")
    assert by_name["el_closed"].limit == 0
    assert by_name["el_gen"].ids is None
    assert by_name["el_gen"].limit == 1

    # 2. CLI `benchrunner run mixed.yaml --limit 1` executes ALL 3 explicit IDs for el_closed and 1 case for el_gen!
    cli = CliRunner()
    res = cli.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--solver",
            "uninformed",
            "--limit",
            "1",
            "--workers",
            "4",
            "--sim-workers",
            "0",
            "--tag",
            "lim1",
            "--out-dir",
            str(tmp_path / "runs"),
            "--data",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    recs_closed = br.benchmark.records(tmp_path / "runs" / "lim1" / "el_closed")
    recs_gen = br.benchmark.records(tmp_path / "runs" / "lim1" / "el_gen")
    assert set(recs_closed) == {"cl-0", "cl-1", "cl-2"}
    assert len(recs_gen) == 1
    hdr_closed = json.loads((tmp_path / "runs" / "lim1" / "el_closed" / br.benchmark.HEADER).read_text())
    assert hdr_closed["limit"] == 0 and hdr_closed["ids"] == ["cl-0", "cl-1", "cl-2"]

    # 3. Direct CLI spec `el_closed:cl-0+cl-1+cl-2,el_gen --limit 1` obeys the exact same rule.
    res2 = cli.invoke(
        app,
        [
            "run",
            "el_closed:cl-0+cl-1+cl-2,el_gen",
            "--solver",
            "uninformed",
            "--limit",
            "1",
            "--workers",
            "4",
            "--sim-workers",
            "0",
            "--tag",
            "lim1-direct",
            "--out-dir",
            str(tmp_path / "runs"),
            "--data",
            str(tmp_path),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert set(br.benchmark.records(tmp_path / "runs" / "lim1-direct" / "el_closed")) == {"cl-0", "cl-1", "cl-2"}
    assert len(br.benchmark.records(tmp_path / "runs" / "lim1-direct" / "el_gen")) == 1


def test_suite_from_specs_and_cli_save_override_precedence_and_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitted flags in `from_specs`/`cmd_save` preserve base suite slices; explicit flags cleanly override all slices."""
    _register_test_trio(monkeypatch)
    base = br.SuiteConfig(
        name="base-suite",
        split="dev",
        limit=4,
        repeats=1,
        benchmarks={
            "el_closed": br.BenchmarkSlice(ids=("cl-0", "cl-1"), repeats=2),
            "el_gen": br.BenchmarkSlice(limit=3, split="heldout"),
            "el_ep": br.BenchmarkSlice(ids=("seed-10",), split="dev", repeats=3),
        },
    )
    base_path = base.save(tmp_path / "base.yaml")
    cli = CliRunner()

    # 1. Omitted flags: `benchrunner save copy.yaml base.yaml` preserves EVERY per-slice setting!
    copy_path = tmp_path / "copy.yaml"
    r_copy = cli.invoke(app, ["save", str(copy_path), str(base_path)])
    assert r_copy.exit_code == 0, r_copy.output
    copy_resolved = {r.benchmark.name: r for r in br.SuiteConfig.load(copy_path).resolve(BENCHMARKS)}
    assert copy_resolved["el_closed"].ids == ("cl-0", "cl-1")
    assert copy_resolved["el_closed"].repeats == 2 and copy_resolved["el_closed"].split == "dev"
    assert copy_resolved["el_gen"].ids is None and copy_resolved["el_gen"].limit == 3 and copy_resolved["el_gen"].split == "heldout"
    assert copy_resolved["el_ep"].ids == ("seed-10",) and copy_resolved["el_ep"].repeats == 3

    # 2. Explicit flags override EVERY slice (including explicit-`ids` slices!) instead of pinning base.yaml's old values!
    over_path = tmp_path / "overridden.yaml"
    r_over = cli.invoke(
        app,
        [
            "save",
            str(over_path),
            str(base_path),
            "--split",
            "heldout",
            "--repeats",
            "4",
            "--limit",
            "2",
        ],
    )
    assert r_over.exit_code == 0, r_over.output
    over_cfg = br.SuiteConfig.load(over_path)
    assert over_cfg.split == "heldout" and over_cfg.repeats == 4 and over_cfg.limit == 2
    over_resolved = {r.benchmark.name: r for r in over_cfg.resolve(BENCHMARKS)}
    for bname in ("el_closed", "el_gen", "el_ep"):
        assert over_resolved[bname].split == "heldout"
        assert over_resolved[bname].repeats == 4
    assert over_resolved["el_closed"].ids == ("cl-0", "cl-1") and over_resolved["el_closed"].limit == 0
    assert over_resolved["el_ep"].ids == ("seed-10",) and over_resolved["el_ep"].limit == 0
    assert over_resolved["el_gen"].ids is None and over_resolved["el_gen"].limit == 2

    # 3. Partial override (`--repeats 5` only) overrides repeats everywhere while preserving split/limit!
    partial = br.SuiteConfig.from_specs(str(base_path), BENCHMARKS, name="partial", repeats=5)
    p_res = {r.benchmark.name: r for r in partial.resolve(BENCHMARKS)}
    assert all(r.repeats == 5 for r in p_res.values())
    assert p_res["el_closed"].split == "dev"
    assert p_res["el_gen"].split == "heldout" and p_res["el_gen"].limit == 3


def test_resolve_specs_duplicate_merge_preserves_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Merging `base.yaml,bench:id` preserves `prev`'s non-None repeats/split/level instead of wiping them."""
    _register_test_trio(monkeypatch)
    base = br.SuiteConfig(
        name="base-meta",
        split="heldout",
        limit=3,
        repeats=2,
        benchmarks={
            "el_ep": br.BenchmarkSlice(ids=("seed-20", "seed-21")),
            "el_gen": br.BenchmarkSlice(limit=2),
            "el_closed": br.BenchmarkSlice(ids=("cl-4",)),
        },
    )
    base_path = base.save(tmp_path / "base_meta.yaml")

    # 1. Unioning explicit IDs (`base.yaml,el_ep:seed-22`) preserves repeats/split/level!
    merged_ids = {r.benchmark.name: r for r in br.resolve_specs(f"{base_path},el_ep:seed-22", BENCHMARKS)}
    ep = merged_ids["el_ep"]
    assert ep.ids == ("seed-20", "seed-21", "seed-22")
    assert ep.limit is None
    assert ep.repeats == 2 and ep.split == "heldout"

    # 2. Replacing a limit slice with explicit IDs (`base.yaml,el_gen:gen-5`) clears limit and preserves metadata!
    replaced_limit = {r.benchmark.name: r for r in br.resolve_specs(f"{base_path},el_gen:gen-5", BENCHMARKS)}
    gen = replaced_limit["el_gen"]
    assert gen.ids == ("gen-5",)
    assert gen.limit is None
    assert gen.repeats == 2 and gen.split == "heldout"

    # 3. Trailing bare benchmark name (`base.yaml,el_gen`) preserves limit and metadata!
    bare = {r.benchmark.name: r for r in br.resolve_specs(f"{base_path},el_gen", BENCHMARKS)}
    assert bare["el_gen"].ids is None and bare["el_gen"].limit == 2
    assert bare["el_gen"].repeats == 2 and bare["el_gen"].split == "heldout"

    # 4. Leading explicit IDs merged with suite file (`el_gen:gen-6,base.yaml`) keeps explicit IDs and inherits metadata!
    lead = {r.benchmark.name: r for r in br.resolve_specs(f"el_gen:gen-6,{base_path}", BENCHMARKS)}
    assert lead["el_gen"].ids == ("gen-6",) and lead["el_gen"].limit is None
    assert lead["el_gen"].repeats == 2 and lead["el_gen"].split == "heldout"


def test_cli_save_check_data_rejects_unknown_explicit_ids(tmp_path: Path) -> None:
    """`benchrunner save --check-data` fails loudly naming unknown explicit IDs."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    dev_cases = br.dataset.cases(tmp_path / "planted", split="dev")
    clean_id = dev_cases[0].id

    cli = CliRunner()
    out_bad = tmp_path / "bad.yaml"
    r_bad = cli.invoke(
        app,
        ["save", str(out_bad), f"planted:{clean_id}+no-such-case", "--check-data", "--data", str(tmp_path)],
    )
    assert r_bad.exit_code != 0
    assert "no-such-case" in _plain(r_bad.output)
    assert not out_bad.exists()

    # Valid explicit IDs -> succeeds!
    out_good = tmp_path / "good.yaml"
    r_ok = cli.invoke(
        app,
        ["save", str(out_good), f"planted:{clean_id}+{dev_cases[1].id}", "--check-data", "--data", str(tmp_path)],
    )
    assert r_ok.exit_code == 0, r_ok.output
    assert out_good.is_file()


@pytest.mark.slow
def test_run_portfolio_mixed_group_capped_rem_prevents_worker_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed uncapped + capped benchmarks in `"default"` never starve an external group once the uncapped one drains."""
    worker_py = tmp_path / "sleep_ext_worker.py"
    worker_py.write_text(
        "import json, os, sys, time\n"
        "PREFIX = '\\x02BRIPC '\n"
        "for raw in sys.stdin:\n"
        "    req = json.loads(raw)\n"
        "    op = req['op']\n"
        "    if op == 'shutdown':\n"
        "        break\n"
        "    if op in ('open', 'reset'):\n"
        "        rep = {'ok': True, 'obs': {'text': 'hi', 'menu': [{'id': 'go', 'text': 'go'}], 'question': 'q', 'data': {'pid': os.getpid()}}}\n"
        "    elif op == 'step':\n"
        "        time.sleep(0.08)\n"
        "        rep = {'ok': True, 'obs': {'text': 'done', 'menu': [], 'question': 'q', 'data': {}}, 'outcome': {'done': True, 'success': True, 'reward': 1.0, 'progress': 1.0, 'note': ''}}\n"
        "    elif op == 'metrics':\n"
        "        rep = {'ok': True, 'metrics': {'score': 1.0}}\n"
        "    else:\n"
        "        rep = {'ok': True}\n"
        "    sys.stdout.write(PREFIX + json.dumps(rep) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    class _ExtFactory:
        def __call__(self):
            return _FastUncappedEnv()

        def external_worker_spec(self):
            return ([sys.executable, str(worker_py)], {}, "ext_grp")

    # `"default"` group: uncapped fast (2 tasks, mp=0, weight=60 -> runs first!) + capped slow (8 tasks, mp=2, weight=20).
    # `"ext_grp"` group: uncapped external (10 tasks, mp=0, weight=50).
    # Total sim_workers = 6. Exact max useful concurrency for `"default"` is 2 + 2 = 4 initially,
    # dropping to 2 as soon as `def_fast` completes -> `"ext_grp"` MUST get 4 workers (never starved!).
    b_def_fast = br.episode.episode_benchmark(
        "def_fast", area="Sim", make_env=_FastUncappedEnv, mission="m", dev=(1, 2), heldout=(9,), max_ticks=60
    )
    b_def_cap = br.episode.episode_benchmark(
        "def_cap",
        area="Sim",
        make_env=_SlowCappedEnv,
        mission="m",
        dev=(10, 11, 12, 13, 14, 15, 16, 17),
        heldout=(99,),
        max_ticks=20,
        max_parallel=2,
    )
    b_ext = br.episode.episode_benchmark(
        "ext_ep",
        area="Sim",
        make_env=_ExtFactory(),
        mission="m",
        dev=(20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
        heldout=(88,),
        max_ticks=10,
    )
    for b in (b_def_fast, b_def_cap, b_ext):
        br.ingest(b, tmp_path)

    observed_caps: list[dict[str, int]] = []
    orig_set_caps = pool_mod.SimPool.set_group_caps

    def _spy_set_caps(self: pool_mod.SimPool, caps: dict[str, int]) -> None:
        observed_caps.append(dict(caps))
        orig_set_caps(self, caps)

    monkeypatch.setattr(pool_mod.SimPool, "set_group_caps", _spy_set_caps)

    lock = threading.Lock()
    active_by_bench: dict[str, int] = {"def_fast": 0, "def_cap": 0, "ext_ep": 0}
    peak_by_bench: dict[str, int] = {"def_fast": 0, "def_cap": 0, "ext_ep": 0}

    def _solve_ep(case: br.Case, env: br.Env, _m: str, _q: str, _mt: int) -> br.SolveResult:
        # Infer benchmark from seed range.
        seed = int(case.payload["seed"])
        bname = "def_fast" if seed < 10 else ("def_cap" if seed < 20 else "ext_ep")
        with lock:
            active_by_bench[bname] += 1
            peak_by_bench[bname] = max(peak_by_bench[bname], active_by_bench[bname])
        try:
            env.reset(seed)
            env.step("go")
            return br.SolveResult(output=None)
        finally:
            with lock:
                active_by_bench[bname] -= 1

    solver = br.FunctionSolver(name="stepper", episode_fn=_solve_ep)
    sels = [
        br.Selection(b, tmp_path / b.name, tmp_path / "runs" / b.name, split="dev")
        for b in (b_def_fast, b_def_cap, b_ext)
    ]
    tallies = br.run_portfolio(sels, solver, workers=12, sim_workers=6)
    assert all(t.complete for t in tallies.values())
    assert observed_caps
    # `"default"` can NEVER be allocated more than 4 (2 uncapped + 2 capped)!
    assert max(c.get("default", 0) for c in observed_caps) <= 4
    # Once `def_fast` finishes while `def_cap` and `ext_ep` remain, `"default"` MUST drop to <= 2 and `"ext_grp"` MUST reach >= 4!
    assert any(c.get("default", 0) <= 2 and c.get("ext_grp", 0) >= 4 for c in observed_caps), observed_caps
    assert peak_by_bench["def_cap"] <= 2
    assert peak_by_bench["ext_ep"] >= 3


def test_partial_overlap_portfolio_compare_shared_audit_floor_and_parallel_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`compare_portfolios` fixes partial-overlap closed floor crashes, audits once on shared cases, and grades in parallel."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    p_dir = tmp_path / "planted"

    # Run A on 5 dev cases (uninformed), Run B on 9 dev cases (first) — exact repro from board #10!
    out_a = tmp_path / "runs" / "arm_a" / "planted"
    out_b = tmp_path / "runs" / "arm_b" / "planted"
    br.run_portfolio([br.Selection(BENCHMARKS["planted"], p_dir, out_a, split="dev", limit=5)], br.benchmark.impostor_solver("uninformed"), workers=2)
    br.run_portfolio([br.Selection(BENCHMARKS["planted"], p_dir, out_b, split="dev", limit=9)], br.benchmark.impostor_solver("first"), workers=2)

    # Confirm the individual subsets really DO have distinct audit floors (the exact trigger for the old crash!).
    raw_rows_a = br.portfolio_rows([br.Selection(BENCHMARKS["planted"], p_dir, out_a, split="dev", limit=5)])
    raw_rows_b = br.portfolio_rows([br.Selection(BENCHMARKS["planted"], p_dir, out_b, split="dev", limit=9)])
    assert raw_rows_a[0].floor != raw_rows_b[0].floor

    # Spy on audit calls to prove shared audit runs ONCE on the exact 5 shared paired cases!
    audit_calls: list[list[str]] = []
    orig_audit = BENCHMARKS["planted"].audit
    assert orig_audit is not None

    def _counting_audit(cases, answers):
        audit_calls.append([c.id for c in cases])
        return orig_audit(cases, answers)

    spied_planted = br.Benchmark(**{**BENCHMARKS["planted"].__dict__, "audit": _counting_audit})
    sel_a = br.Selection(spied_planted, p_dir, out_a, split="dev", limit=5)
    sel_b = br.Selection(spied_planted, p_dir, out_b, split="dev", limit=9)

    comp = br.benchmark.compare_portfolios([sel_a], [sel_b], grade_workers=4)
    assert len(audit_calls) == 1, f"expected single shared audit call, got {len(audit_calls)}"
    assert len(audit_calls[0]) == 5
    assert comp.per_benchmark["planted"]["n_paired"] == 5
    assert comp.overlap_rates["planted"] == pytest.approx(5 / 9)
    assert comp.low_overlap_benchmarks == ("planted",)
    assert len(comp.backfill_plan["planted"]["missing_in_a"]) == 4
    assert comp.backfill_plan["planted"]["missing_in_b"] == []

    # End-to-end CLI `benchrunner compare` succeeds on the exact 5-vs-9 portfolio directories!
    cli = CliRunner()
    r_cmp = cli.invoke(app, ["compare", str(tmp_path / "runs" / "arm_a"), str(tmp_path / "runs" / "arm_b"), "--data", str(tmp_path)])
    assert r_cmp.exit_code == 0, r_cmp.output
    assert "planted" in r_cmp.output and "55.6%" in r_cmp.output

    # Zero-overlap closed benchmark compares cleanly without crashing (reports n_paired=0, 0% overlap).
    dev_cases = br.dataset.cases(p_dir, split="dev")
    disjoint_ids = [c.id for c in dev_cases[5:9]]
    out_disjoint = tmp_path / "runs" / "arm_disjoint" / "planted"
    br.run_portfolio(
        [br.Selection(BENCHMARKS["planted"], p_dir, out_disjoint, split="dev", ids=disjoint_ids)],
        br.benchmark.impostor_solver("first"),
        workers=2,
    )
    comp_zero = br.benchmark.compare_portfolios(
        [br.Selection(BENCHMARKS["planted"], p_dir, out_a, split="dev", limit=5)],
        [br.Selection(BENCHMARKS["planted"], p_dir, out_disjoint, split="dev", ids=disjoint_ids)],
        grade_workers=2,
    )
    assert comp_zero.per_benchmark["planted"]["n_paired"] == 0
    assert comp_zero.overlap_rates["planted"] == 0.0
    assert comp_zero.low_overlap_benchmarks == ("planted",)

    # Genuinely different explicit scale/floor STILL raises strict mismatch error!
    diff_scale_planted = br.Benchmark(
        **{**BENCHMARKS["planted"].__dict__, "scale": br.Scale(floor=0.9, ceiling=1.0)}
    )
    with pytest.raises(ValueError, match="scale, floor or area mismatch"):
        br.benchmark.compare_portfolios(
            [br.Selection(BENCHMARKS["planted"], p_dir, out_a, split="dev", limit=5)],
            [br.Selection(diff_scale_planted, p_dir, out_b, split="dev", limit=9)],
        )

    # Parallel grading proof for `portfolio_rows`, `portfolio_table`, and `compare_portfolios` via a 2-thread barrier!
    barrier_rows = threading.Barrier(2, timeout=5.0)
    barrier_table = threading.Barrier(2, timeout=5.0)
    active_barrier: list[threading.Barrier | None] = [None]

    def _make_barrier_bench(name: str):
        def _read(_raw: Path):
            for i in range(2):
                yield br.generate.pair(f"{name}-{i}", f"p {i}", "ok", split="dev")

        def _grade(case: br.Case, output: Any, answer: Any) -> dict[str, float]:
            bar = active_barrier[0]
            if bar is not None and case.id.endswith("-0"):
                bar.wait()
            return br.generate.exact_match_grade(case, output, answer)

        return br.generate.benchmark(name, _read, grade_fn=_grade, area="Parallel")

    b1 = _make_barrier_bench("par_g1")
    b2 = _make_barrier_bench("par_g2")
    br.ingest(b1, tmp_path)
    br.ingest(b2, tmp_path)
    ok_solver = br.FunctionSolver(name="ok", generate_fn=lambda c, _r: br.SolveResult(output={"text": "ok"}))
    s1 = br.Selection(b1, tmp_path / "par_g1", tmp_path / "par_runs" / "par_g1", split="dev")
    s2 = br.Selection(b2, tmp_path / "par_g2", tmp_path / "par_runs" / "par_g2", split="dev")
    br.run_portfolio([s1, s2], ok_solver, workers=2)

    active_barrier[0] = barrier_rows
    rows = br.portfolio_rows([s1, s2], grade_workers=4)
    assert [r.benchmark for r in rows] == ["par_g1", "par_g2"]

    # Force fresh grading by removing GradeBook cache so `portfolio_table` invokes `_grade` in parallel!
    for s in (s1, s2):
        for gfile in (s.out / "grades").glob("*.json"):
            gfile.unlink()
    active_barrier[0] = barrier_table
    tbl = br.benchmark.portfolio_table([s1, s2], grade_workers=4)
    assert "par_g1" in tbl and "par_g2" in tbl

    # Force fresh grading again so `compare_portfolios` also proves parallel grading across benchmarks/arms!
    s1_b = br.Selection(b1, tmp_path / "par_g1", tmp_path / "par_runs_b" / "par_g1", split="dev")
    s2_b = br.Selection(b2, tmp_path / "par_g2", tmp_path / "par_runs_b" / "par_g2", split="dev")
    br.run_portfolio([s1_b, s2_b], ok_solver, workers=2)
    for s in (s1, s2, s1_b, s2_b):
        for gfile in (s.out / "grades").glob("*.json"):
            gfile.unlink()
    active_barrier[0] = threading.Barrier(4, timeout=5.0)
    comp_par = br.benchmark.compare_portfolios([s1, s2], [s1_b, s2_b], grade_workers=4)
    assert comp_par.ties == 2 and comp_par.wins == 0 and comp_par.losses == 0


@pytest.mark.slow
def test_cmd_diagnose_worker_budgets_and_parallel_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_diagnose_worker_budgets` uses actual concurrency demand + weights so episode benchmarks get SimPool workers."""
    # Exact 9-benchmark Frankenstein mix (4 closed/generate + 5 episodes, including capped `twc(mp=4)`).
    frank_names = ("mmlu_pro", "medxpert", "gsm8k", "bfcl", "dm_control", "hanabi", "driving", "twc", "workbench")
    targets = [BENCHMARKS[n] for n in frank_names]

    ep_names = ("dm_control", "hanabi", "driving", "twc", "workbench")
    # Longer episodes weigh more; among the benchmarks with no parallelism cap of their own, a heavier one never
    # gets fewer workers than a lighter one. (The weights follow each benchmark's upstream step limit, so the test
    # states the allocation rule rather than the numbers one set of limits happens to produce.)
    uncapped = sorted((n for n in ep_names if BENCHMARKS[n].max_parallel == 0), key=lambda n: -BENCHMARKS[n].max_ticks)
    assert uncapped[0] == "dm_control" and len(uncapped) == 4

    def _follows_weight(budgets: dict[str, int]) -> bool:
        return all(budgets[heavy] >= budgets[light] for heavy, light in itertools.pairwise(uncapped))

    # 1. `--workers 8` across 9 benchmarks MUST NOT collapse to `{b: 1}`!
    b8 = cli_mod._diagnose_worker_budgets(targets, workers=8, episode_limit=5)
    assert all(b8[n] == 1 for n in ("mmlu_pro", "medxpert", "gsm8k", "bfcl"))
    assert sum(b8[n] for n in ep_names) == 8
    assert all(b8[n] >= 1 for n in ep_names) and b8["dm_control"] >= 2
    assert b8["twc"] <= 4 and _follows_weight(b8)

    # 2. `--workers 16` across 9 benchmarks spends every worker on the episode benchmarks without exceeding demand!
    b16 = cli_mod._diagnose_worker_budgets(targets, workers=16, episode_limit=5)
    assert all(1 <= b16[n] <= 5 for n in ep_names)
    assert all(b16[n] >= b8[n] for n in ep_names) and sum(1 for n in ep_names if b16[n] >= 2) >= 4
    assert b16["twc"] <= 4 and _follows_weight(b16)
    assert sum(b16[n] for n in ep_names) == 16

    # 3. `--workers 20 --episode-limit 2` caps every episode benchmark strictly at 2 (zero wasted workers!).
    b20_lim2 = cli_mod._diagnose_worker_budgets(targets, workers=20, episode_limit=2)
    assert all(b20_lim2[n] == 2 for n in ep_names)
    assert all(b20_lim2[n] == 1 for n in ("mmlu_pro", "medxpert", "gsm8k", "bfcl"))

    # 4. Serial-only (`max_parallel=1`) episode benchmark stays at 1 and never steals workers from parallel episodes.
    serial_ep = br.Benchmark(**{**BENCHMARKS["driving"].__dict__, "name": "serial_ep", "max_parallel": 1})
    b_ser = cli_mod._diagnose_worker_budgets([serial_ep, BENCHMARKS["dm_control"]], workers=6, episode_limit=5)
    assert b_ser == {"serial_ep": 1, "dm_control": 5}

    # 5. CLI `benchrunner diagnose` forwards the computed budgets and preserves benchmark order!
    _register_test_trio(monkeypatch)
    seen_workers: dict[str, int] = {}
    orig_diag = br.audit.diagnose_benchmark

    def _spy_diag(bench, data_root, **kw):
        seen_workers[bench.name] = kw["workers"]
        return orig_diag(bench, data_root, **kw)

    monkeypatch.setattr(br.audit, "diagnose_benchmark", _spy_diag)
    for n in ("el_closed", "el_gen", "el_ep"):
        br.ingest(BENCHMARKS[n], tmp_path)
    cli = CliRunner()
    res = cli.invoke(
        app,
        [
            "diagnose",
            "el_closed,el_gen,el_ep",
            "--format",
            "json",
            "--episode-limit",
            "4",
            "--workers",
            "4",
            "--no-baselines",
            "--data",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.output)
    assert [row["benchmark"] for row in parsed] == ["el_closed", "el_gen", "el_ep"]
    assert seen_workers == {"el_closed": 1, "el_gen": 1, "el_ep": 4}


def test_cli_ingest_parallel_multifile_fetch_and_serve_run_agent_sim_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`cmd_ingest` fetches multi-file sources concurrently; `serve`/`run-agent` forward `--sim-workers` & parallel grade."""
    # 1. Multi-file benchmark (4 pinned sources) fetches files concurrently under `cmd_ingest --fetch --workers 4`.
    payloads = {f"part_{i}.txt": f"row-{i}\n".encode() for i in range(4)}
    sources = tuple(
        br.Source(file=fname, sha256=hashlib.sha256(body).hexdigest(), url=f"https://example.test/{fname}")
        for fname, body in payloads.items()
    )

    def _read_multi(raw: Path):
        for i in range(4):
            txt = (raw / f"part_{i}.txt").read_text(encoding="utf-8").strip()
            yield br.generate.pair(f"m-{i}", f"Prompt {txt}", txt, split="dev")

    multi_bench = br.generate.benchmark("multi_src", _read_multi, area="Test", sources=sources)
    monkeypatch.setitem(BENCHMARKS, "multi_src", multi_bench)

    fetch_barrier = threading.Barrier(2, timeout=5.0)
    concurrent_confirmed = threading.Event()
    fetch_active = 0
    fetch_peak = 0
    fetch_lock = threading.Lock()

    def _fake_fetch(source: br.Source, raw_dir: Path, **_kw: Any) -> Path:
        nonlocal fetch_active, fetch_peak
        raw_dir.mkdir(parents=True, exist_ok=True)
        with fetch_lock:
            fetch_active += 1
            fetch_peak = max(fetch_peak, fetch_active)
        try:
            if source.file in ("part_0.txt", "part_1.txt"):
                fetch_barrier.wait()
                concurrent_confirmed.set()
            dest = raw_dir / source.file
            dest.write_bytes(payloads[source.file])
            return dest
        finally:
            with fetch_lock:
                fetch_active -= 1

    monkeypatch.setattr(br.dataset, "fetch", _fake_fetch)
    cli = CliRunner()
    r_ing = cli.invoke(app, ["ingest", "multi_src", "--fetch", "--workers", "4", "--data", str(tmp_path)])
    assert r_ing.exit_code == 0, r_ing.output
    assert concurrent_confirmed.is_set() and fetch_peak >= 2
    assert len(br.dataset.cases(tmp_path / "multi_src", split="dev")) == 4

    # 2. `cmd_run_agent` forwards `--sim-workers` to `BenchServer` and passes parallel `grade_workers > 1` to `portfolio_rows`!
    br.ingest(BENCHMARKS["planted"], tmp_path)
    seen_server_sim_workers: list[int | None] = []
    seen_grade_workers: list[int] = []
    orig_server_cls = cli_mod.BenchServer
    orig_portfolio_rows = br.benchmark.portfolio_rows

    class _SpyServer(orig_server_cls):
        def __init__(self, selections, *, host="127.0.0.1", port=0, sample_count=2, sim_workers=None, **kwargs):
            seen_server_sim_workers.append(sim_workers)
            super().__init__(selections, host=host, port=port, sample_count=sample_count, sim_workers=sim_workers, **kwargs)

    def _spy_portfolio_rows(selections, *, grade_workers=1, **kwargs):
        seen_grade_workers.append(grade_workers)
        return orig_portfolio_rows(selections, grade_workers=grade_workers, **kwargs)

    monkeypatch.setattr(cli_mod, "BenchServer", _SpyServer)
    monkeypatch.setattr(br.benchmark, "portfolio_rows", _spy_portfolio_rows)

    r_agent = cli.invoke(
        app,
        [
            "run-agent",
            "planted",
            "--cmd",
            "true",
            "--limit",
            "2",
            "--sim-workers",
            "0",
            "--allow-incomplete",
            "--tag",
            "sw0",
            "--out-dir",
            str(tmp_path / "runs"),
            "--data",
            str(tmp_path),
        ],
    )
    assert r_agent.exit_code == 0, r_agent.output
    assert seen_server_sim_workers == [0]
    assert seen_grade_workers and seen_grade_workers[-1] == min(16, os.cpu_count() or 8)

    # 3. `cmd_serve` also accepts `--sim-workers` and passes parallel `grade_workers`!
    r_serve_help = cli.invoke(app, ["serve", "--help"])
    assert r_serve_help.exit_code == 0 and "--sim-workers" in _plain(r_serve_help.output)

    orig_wait = _SpyServer.wait_until_complete
    monkeypatch.setattr(_SpyServer, "wait_until_complete", lambda self: None)
    try:
        r_serve = cli.invoke(
            app,
            [
                "serve",
                "planted",
                "--limit",
                "2",
                "--sim-workers",
                "0",
                "--allow-incomplete",
                "--tag",
                "srv0",
                "--out-dir",
                str(tmp_path / "runs"),
                "--data",
                str(tmp_path),
            ],
        )
    finally:
        monkeypatch.setattr(_SpyServer, "wait_until_complete", orig_wait)
    assert r_serve.exit_code == 0, r_serve.output
    assert seen_server_sim_workers[-1] == 0
    assert seen_grade_workers[-1] == min(16, os.cpu_count() or 8)
