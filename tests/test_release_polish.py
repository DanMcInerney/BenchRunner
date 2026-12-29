"""Focused regression tests for release-polish fixes, CLI contracts, retry usage, paired CIs, and packaging metadata."""

from __future__ import annotations

import json
import math
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from scipy import stats as scipy_stats
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import engine, plan, runner, score
from benchrunner.cli import app
from benchrunner.sets import BENCHMARKS
from benchrunner.types import CleanupStatus, SolveResult, Status, Unavailable, Usage

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def test_http_commands_support_multi_repeat_and_validate_drift_and_pass_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP mode supports `repeats > 1`, surfaces resume plan drift via BadParameter, and validates `--pass-env` up front."""
    br.ingest(BENCHMARKS["planted"], tmp_path)

    def _read_gen(_raw: Path):
        for i in range(4):
            yield br.generate.pair(f"g-{i}", f"Emit ok-{i}", f"ok-{i}", group=f"g-{i}", split="dev")

    gen_bench = br.generate.benchmark("polish_gen", _read_gen, area="Coding")
    monkeypatch.setitem(BENCHMARKS, "polish_gen", gen_bench)
    br.ingest(gen_bench, tmp_path)

    suite_path = br.SuiteConfig(
        name="multi-rep-http",
        split="dev",
        limit=2,
        repeats=1,
        benchmarks={
            "planted": br.BenchmarkSlice(limit=2, repeats=2),
            "polish_gen": br.BenchmarkSlice(limit=2, repeats=3),
        },
    ).save(tmp_path / "multi_rep.yaml")

    cli = CliRunner()
    runs_dir = tmp_path / "runs"

    # 1. `benchrunner run-agent` accepts `repeats > 1` cleanly (serving case x repeat trials over HTTP).
    r_agent = cli.invoke(
        app,
        [
            "run-agent",
            str(suite_path),
            "--cmd",
            "true",
            "--sim-workers",
            "0",
            "--allow-incomplete",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(runs_dir),
            "--tag",
            "agent-rep",
        ],
    )
    assert r_agent.exit_code == 0, r_agent.output
    assert (runs_dir / "agent-rep" / "planted" / "plan.json").is_file()
    assert (runs_dir / "agent-rep" / "polish_gen" / "plan.json").is_file()

    # 2. `BenchServer` ValueError (e.g. resume plan drift in HTTP mode) surfaces cleanly as BadParameter (no traceback).
    r_ok = cli.invoke(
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
            "--data",
            str(tmp_path),
            "--out-dir",
            str(runs_dir),
            "--tag",
            "http-drift",
        ],
    )
    assert r_ok.exit_code == 0, r_ok.output
    r_drift = cli.invoke(
        app,
        [
            "run-agent",
            "planted",
            "--cmd",
            "true",
            "--limit",
            "3",
            "--sim-workers",
            "0",
            "--allow-incomplete",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(runs_dir),
            "--tag",
            "http-drift",
        ],
    )
    assert r_drift.exit_code == 2, r_drift.output
    drift_out = _plain(r_drift.output)
    assert "plan drift on resume" in drift_out and "planted" in drift_out
    assert "Traceback" not in drift_out

    # 4. Missing `--pass-env` variables fail up front via BadParameter naming every missing var (no KeyError).
    monkeypatch.delenv("BR_MISSING_ALPHA", raising=False)
    monkeypatch.delenv("BR_MISSING_BETA", raising=False)
    r_env = cli.invoke(
        app,
        [
            "run-agent",
            "planted",
            "--cmd",
            "true",
            "--limit",
            "2",
            "--pass-env",
            "BR_MISSING_ALPHA",
            "--pass-env",
            "BR_MISSING_BETA",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(runs_dir),
            "--tag",
            "bad-env",
        ],
    )
    assert r_env.exit_code == 2, r_env.output
    env_out = _plain(r_env.output)
    assert "BR_MISSING_ALPHA" in env_out and "BR_MISSING_BETA" in env_out
    assert "KeyError" not in env_out and "Traceback" not in env_out
    assert not (runs_dir / "bad-env").exists()


def test_run_agent_isolates_external_workspace_outside_eval_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run-agent` puts agent `cwd`/`HOME`/`{workspace}` in a cleaned temp dir outside `sel.out` and persists logs in `agent_logs`."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    monkeypatch.setenv("BR_ALLOWED_KEY", "secret-val-123")
    monkeypatch.setenv("BR_AMBIENT_SECRET", "must-not-leak")

    probe_out = tmp_path / "probe.json"
    agent_py = tmp_path / "probe_agent.py"
    agent_py.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "ws_arg = Path(sys.argv[1])\n"
        "(ws_arg / 'agent_scratch.txt').write_text('ephemeral', encoding='utf-8')\n"
        "info = {\n"
        "    'cwd': str(Path.cwd().resolve()),\n"
        "    'home': str(Path(os.environ['HOME']).resolve()),\n"
        "    'workspace': str(ws_arg.resolve()),\n"
        "    'has_records_in_parent': (ws_arg.parent / 'records.jsonl').exists(),\n"
        "    'has_plan_in_parent': (ws_arg.parent / 'plan.json').exists(),\n"
        "    'allowed_key': os.environ.get('BR_ALLOWED_KEY'),\n"
        "    'ambient_secret': os.environ.get('BR_AMBIENT_SECRET'),\n"
        "}\n"
        f"Path({str(probe_out)!r}).write_text(json.dumps(info), encoding='utf-8')\n"
        "print('agent stdout marker')\n"
        "print('agent stderr marker', file=sys.stderr)\n",
        encoding="utf-8",
    )

    runs_dir = tmp_path / "runs"
    cli = CliRunner()
    res = cli.invoke(
        app,
        [
            "run-agent",
            "planted",
            "--cmd",
            f"{sys.executable} {agent_py} {{workspace}}",
            "--limit",
            "2",
            "--sim-workers",
            "0",
            "--pass-env",
            "BR_ALLOWED_KEY",
            "--allow-incomplete",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(runs_dir),
            "--tag",
            "iso",
        ],
    )
    assert res.exit_code == 0, res.output

    sel_out = (runs_dir / "iso" / "planted").resolve()
    info = json.loads(probe_out.read_text(encoding="utf-8"))
    ws = Path(info["workspace"])
    assert info["cwd"] == info["home"] == info["workspace"]
    assert not ws.is_relative_to(sel_out)
    assert not ws.is_relative_to(runs_dir.resolve())
    assert not info["has_records_in_parent"]
    assert not info["has_plan_in_parent"]
    assert info["allowed_key"] == "secret-val-123"
    assert info["ambient_secret"] is None
    # Temporary external workspace cleaned up on exit; evaluator run dir never got a `workspace/` subdir.
    assert not ws.exists()
    assert not (sel_out / "workspace").exists()
    # Agent logs persisted cleanly inside `sel.out / "agent_logs"`.
    assert "agent stdout marker" in (sel_out / "agent_logs" / "agent.stdout.log").read_text(encoding="utf-8")
    assert "agent stderr marker" in (sel_out / "agent_logs" / "agent.stderr.log").read_text(encoding="utf-8")


def test_unavailable_preserves_partial_usage_and_result_metadata_across_retries(tmp_path: Path) -> None:
    """`Unavailable(usage=..., result=...)` preserves partial billable spend and telemetry across `engine.run_stream` and `run_portfolio`."""
    case = br.Case("c-0", {"prompt": "hi"})

    # 1. Every attempt is saved with what it cost, from `usage=` or `result=`.
    calls = {"n": 0}

    def _work_recover(_case: br.Case) -> SolveResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise Unavailable("rate limit", usage=Usage(requests=1, questions=1, input_tokens=100, output_tokens=20, cost_usd=0.005))
        if calls["n"] == 2:
            partial = SolveResult(
                output=None,
                usage=Usage(requests=2, questions=1, input_tokens=200, output_tokens=30, cache_hits=1, cost_usd=0.010),
                requested_model="m-req",
                observed_model="m-obs",
                exchanges=({"ask": "step1"},),
                meta={"attempt": 2},
            )
            raise Unavailable("503 gateway", result=partial)
        return SolveResult(
            output={"text": "ok"},
            usage=Usage(requests=1, questions=1, input_tokens=50, output_tokens=10, cost_usd=0.002),
            requested_model="m-req",
            observed_model="m-req",
        )

    rec_recover_path = tmp_path / "recover.jsonl"
    engine.run_stream([case], _work_recover, rec_recover_path, workers=1, retries=2, retry_backoff=0.0)
    recs = runner.load_all(rec_recover_path)
    assert [rec.status for rec in recs] == [Status.UNANSWERED, Status.UNANSWERED, Status.ANSWERED]
    spent = sum((rec.usage for rec in recs), Usage())
    assert (spent.requests, spent.questions, spent.input_tokens, spent.output_tokens, spent.cache_hits) == (4, 3, 350, 60, 1)
    assert spent.cost_usd == pytest.approx(0.017)

    # 2. Exhausted retries preserve each attempt's `result` telemetry (`requested_model`, `observed_model`, `exchanges`, `meta`).
    def _work_exhaust(_case: br.Case) -> SolveResult:
        partial = SolveResult(
            output=None,
            usage=Usage(requests=1, input_tokens=40, cost_usd=0.004),
            cleanup_status=CleanupStatus.FAILED,
            requested_model="req-model",
            observed_model="obs-model",
            exchanges=({"ask": "q"},),
            meta={"stage": "tool_call"},
        )
        raise Unavailable("upstream down", result=partial)

    rec_exhaust_path = tmp_path / "exhaust.jsonl"
    engine.run_stream([case], _work_exhaust, rec_exhaust_path, workers=1, retries=2, retry_backoff=0.0)
    fails = runner.load_all(rec_exhaust_path)
    rec_fail = fails[-1]
    assert len(fails) == 3 and rec_fail.status is Status.UNANSWERED
    assert rec_fail.meta == {"stage": "tool_call"}
    assert (rec_fail.usage.requests, rec_fail.usage.input_tokens) == (1, 40)
    assert rec_fail.usage.cost_usd == pytest.approx(0.004)
    assert rec_fail.requested_model == "req-model" and rec_fail.observed_model == "obs-model"
    assert rec_fail.cleanup_status is CleanupStatus.FAILED
    assert rec_fail.exchanges == ({"ask": "q"},)

    # 3. Explicit `usage=` takes precedence over `result.usage`, while plain `Unavailable()` keeps empty Usage().
    rec_override = runner.attempt(
        case,
        lambda _c: (_ for _ in ()).throw(
            Unavailable(
                "override",
                result=SolveResult(None, usage=Usage(requests=99), requested_model="m1", meta={"k": "v"}),
                usage=Usage(requests=2, cost_usd=0.003),
            )
        ),
    )
    assert rec_override.usage.requests == 2 and rec_override.usage.cost_usd == pytest.approx(0.003)
    assert rec_override.requested_model == "m1" and rec_override.meta == {"k": "v"}

    rec_plain = runner.attempt(case, lambda _c: (_ for _ in ()).throw(Unavailable()))
    assert rec_plain.status is Status.UNANSWERED and rec_plain.usage == Usage() and rec_plain.error == ""

    # 4. E2E `launch` + `judged` surfaces cumulative partial spend in `Scored.usage`.
    bench = br.generate.benchmark(
        "retry_usage",
        lambda _r: [br.generate.pair("u-0", "Say ok", "ok", split="dev")],
        area="Test",
    )
    br.ingest(bench, tmp_path)
    seen = {"n": 0}

    def _solve_gen(_c: br.Case, _root: Path) -> SolveResult:
        seen["n"] += 1
        if seen["n"] == 1:
            raise Unavailable("blip", usage=Usage(requests=2, input_tokens=80, cost_usd=0.008))
        return SolveResult(output={"text": "ok"}, usage=Usage(requests=1, input_tokens=20, cost_usd=0.002))

    out_dir = tmp_path / "retry_run"
    br.run_portfolio(
        [br.Selection(bench, tmp_path / "retry_usage", out_dir)],
        br.FunctionSolver("s", generate_fn=_solve_gen),
        retries=2,
        retry_backoff=0.0,
    )
    sc = br.judged(bench, tmp_path / "retry_usage", out_dir)
    assert sc.complete and sc.usage.requests == 3 and sc.usage.input_tokens == 100 and sc.usage.cost_usd == pytest.approx(0.010)


def test_plan_verify_matches_mismatch_and_cli_run_clean_drift_error(tmp_path: Path) -> None:
    """`RunPlan.verify_matches` raises `Mismatch` naming benchmark(s) & cause; `cmd_run` catches it without a traceback."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    sel_base = br.Selection(BENCHMARKS["planted"], tmp_path / "planted", tmp_path / "out", split="dev", limit=2, repeats=1)
    sel_lim = br.Selection(BENCHMARKS["planted"], tmp_path / "planted", tmp_path / "out", split="dev", limit=4, repeats=1)
    sel_rep = br.Selection(BENCHMARKS["planted"], tmp_path / "planted", tmp_path / "out", split="dev", limit=2, repeats=2)
    sel_cfg = br.Selection(BENCHMARKS["planted"], tmp_path / "planted", tmp_path / "out", split="dev", limit=2, config_digest="v2")

    p_base = plan.build_plan([sel_base], solver_name="arm-a")
    p_solver = plan.build_plan([sel_base], solver_name="arm-b")
    p_lim = plan.build_plan([sel_lim], solver_name="arm-a")
    p_rep = plan.build_plan([sel_rep], solver_name="arm-a")
    p_cfg = plan.build_plan([sel_cfg], solver_name="arm-a")

    assert issubclass(plan.Mismatch, ValueError)
    with pytest.raises(plan.Mismatch, match=r"planted:.*solver 'arm-a' != 'arm-b'"):
        p_base.verify_matches(p_solver)
    with pytest.raises(plan.Mismatch, match=r"planted:.*cases differ \(2 existing vs 4 requested\)"):
        p_base.verify_matches(p_lim)
    with pytest.raises(plan.Mismatch, match=r"planted:.*repeats 1 != 2"):
        p_base.verify_matches(p_rep)
    with pytest.raises(plan.Mismatch, match=r"planted:.*coordinate configuration changed"):
        p_base.verify_matches(p_cfg)

    # CLI `benchrunner run` catches `Mismatch` on resume drift cleanly (exit 1, no Rich traceback).
    cli = CliRunner()
    runs_dir = tmp_path / "runs"
    r1 = cli.invoke(
        app,
        ["run", "planted", "--solver", "uninformed", "--limit", "2", "--tag", "resume-tag", "--out-dir", str(runs_dir), "--data", str(tmp_path)],
    )
    assert r1.exit_code == 0, r1.output
    r2 = cli.invoke(
        app,
        ["run", "planted", "--solver", "uninformed", "--limit", "4", "--tag", "resume-tag", "--out-dir", str(runs_dir), "--data", str(tmp_path)],
    )
    assert r2.exit_code == 1, r2.output
    out = _plain(r2.output)
    assert "planted" in out and "plan drift on resume" in out and "cases differ" in out
    assert "Traceback" not in out


def test_paired_interval_clamping_repeat_mismatch_name_portfolio_pass_k_and_autopsy_retries(tmp_path: Path) -> None:
    """Paired small-N CIs clamp to `[-span, +span]`, repeat mismatch names benchmark, `portfolio_report` notes pass@k, `autopsy` shows retries."""
    # 1. Small-N paired Student-t CI clamping on [0, 1] metric (reproduces bfcl -0.1496..+1.1496 case).
    cases = [br.Case(f"c{i}", {"x": i}, group=f"c{i}") for i in range(4)]
    ans = dict.fromkeys(c.id for c in cases)
    a_vals = [0.0, 0.0, 0.5, 0.0]
    b_vals = [0.5, 1.0, 0.5, 0.5]  # diffs = [0.5, 1.0, 0.0, 0.5], mean=0.5, se=0.2041, t(df=3)=3.1824 -> raw [-0.1496, +1.1496]
    recs_a = {f"c{i}": br.Record(case=f"c{i}", status=Status.ANSWERED, output=a_vals[i]) for i in range(4)}
    recs_b = {f"c{i}": br.Record(case=f"c{i}", status=Status.ANSWERED, output=b_vals[i]) for i in range(4)}

    def _grade(c: br.Case, out: Any, _ans: Any) -> dict[str, float]:
        idx = int(c.id[1:])
        return {"correct": float(out), "ticks": float(10 * (idx + 1)) * (1.0 + float(out))}

    sc_a = score.scored(cases, ans, recs_a, _grade, metric="correct", scale=score.Scale(floor=0.0, ceiling=1.0))
    sc_b = score.scored(cases, ans, recs_b, _grade, metric="correct", scale=score.Scale(floor=0.0, ceiling=1.0))

    raw_t = float(scipy_stats.t.ppf(0.975, df=3)) * math.sqrt(0.5 / 12.0)
    assert 0.5 + raw_t > 1.1

    gap = score.compare(sc_a, sc_b, "correct")
    assert gap.mean == pytest.approx(0.5)
    assert gap.low == pytest.approx(0.5 - raw_t)
    assert gap.high == pytest.approx(1.0)
    assert -1.0 <= gap.low <= gap.mean <= gap.high <= 1.0

    # Antisymmetry on swap: B vs A clamps lower bound to -1.0 and preserves exact upper bound.
    gap_rev = score.compare(sc_b, sc_a, "correct")
    assert gap_rev.mean == pytest.approx(-0.5)
    assert gap_rev.low == pytest.approx(-1.0)
    assert gap_rev.high == pytest.approx(-(0.5 - raw_t))

    # `paired_test` uses the same clamped interval.
    pt = score.paired_test(sc_a, sc_b, "correct")
    assert pt.complete_delta == gap

    # Auxiliary metric (`ticks`) on the same `Scored` objects is NOT falsely clamped to `[-1, +1]`.
    ticks_gap = score.compare(sc_a, sc_b, "ticks")
    assert ticks_gap.high > 10.0

    # Half-bounded scale `(0, inf)` leaves paired diff unclamped.
    half_scale = score.Scale(floor=0.0, ceiling=1.0, domain=(0.0, math.inf))
    sc_half_a = score.scored(cases, ans, recs_a, _grade, metric="correct", scale=half_scale)
    sc_half_b = score.scored(cases, ans, recs_b, _grade, metric="correct", scale=half_scale)
    assert score.compare(sc_half_a, sc_half_b, "correct").high == pytest.approx(0.5 + raw_t)

    # Direct `_paired_interval` honors optional `limits` and keeps `limits=None` unclamped.
    pairs = score._paired_cases(sc_a, sc_b, "correct", strict=True)
    assert score._paired_interval(pairs).high == pytest.approx(0.5 + raw_t)
    assert score._paired_interval(pairs, limits=(0.0, 1.0)).high == pytest.approx(1.0)

    # 2. `portfolio_compare` names the offending benchmark and counts on repeat mismatch.
    sc_rep2 = score.scored(
        cases,
        ans,
        {},
        _grade,
        metric="correct",
        repeats=2,
        all_attempts=[
            br.Record(case=f"c{i}", repeat=r, status=Status.ANSWERED, output=1.0 if (i + r) % 2 == 0 else 0.0)
            for i in range(4)
            for r in range(2)
        ],
        scale=score.resolve_scale(None, metric="correct"),
    )
    with pytest.raises(ValueError, match=r"benchmark 'beta_bench': repeat count mismatch between runs \(1 vs 2\)"):
        score.portfolio_compare(
            [
                score.PortfolioRow("A", "alpha_bench", "correct", sc_a),
                score.PortfolioRow("B", "beta_bench", "correct", sc_a),
            ],
            [
                score.PortfolioRow("A", "alpha_bench", "correct", sc_b),
                score.PortfolioRow("B", "beta_bench", "correct", sc_rep2),
            ],
        )

    # 3. `portfolio_report` appends concise `pass@k` / `pass^k` footnote without altering table columns.
    rep_multi = score.portfolio_report(
        [
            score.PortfolioRow("A", "alpha_bench", "correct", sc_a),
            score.PortfolioRow("B", "beta_bench", "correct", sc_rep2, sc_rep2.scale),
        ]
    )
    header_line = rep_multi.splitlines()[0]
    assert header_line == "| area | benchmark | cases | answered | unmeas | metric | score (95% CI) | skill | upstream | reqs | cost (USD) |"
    assert "beta_bench: repeats=2 (pass@1=0.500, pass@2=1.000; pass^2=0.000)." in rep_multi
    assert "alpha_bench: repeats=" not in rep_multi

    # 4. `autopsy` displays `attempts: N` for a trial that ran more than once.
    bench = br.generate.benchmark(
        "autopsy_retry",
        lambda _r: [
            br.generate.pair("r-0", "Say ok", "ok", split="dev"),
            br.generate.pair("r-1", "Say ok", "ok", split="dev"),
        ],
        area="Test",
    )
    br.ingest(bench, tmp_path)
    counts = {"r-0": 0, "r-1": 0}

    def _flaky_gen(c: br.Case, _root: Path) -> SolveResult:
        counts[c.id] += 1
        if c.id == "r-0" and counts[c.id] <= 2:
            raise Unavailable("transient")
        return SolveResult(output={"text": "ok"}, usage=Usage(requests=1))

    out_dir = tmp_path / "autopsy_run"
    br.run_portfolio(
        [br.Selection(bench, tmp_path / "autopsy_retry", out_dir)],
        br.FunctionSolver("s", generate_fn=_flaky_gen),
        retries=2,
        retry_backoff=0.0,
    )
    br.judged(bench, tmp_path / "autopsy_retry", out_dir)
    retried_txt = br.benchmark.autopsy(bench, tmp_path / "autopsy_retry", out_dir, "r-0")
    clean_txt = br.benchmark.autopsy(bench, tmp_path / "autopsy_retry", out_dir, "r-1")
    assert "attempts: 3" in retried_txt
    assert "attempts:" not in clean_txt


def test_mit_license_and_pep639_metadata() -> None:
    """Repository ships standard MIT `LICENSE` and clean PEP 639 metadata in `pyproject.toml`."""
    repo_root = Path(__file__).resolve().parents[1]
    license_text = (repo_root / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Copyright (c) 2026 Dan McInerney" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["license"] == "MIT"
    assert proj["license-files"] == ["LICENSE"]
    assert not any(c.startswith("License ::") for c in proj.get("classifiers", ()))
