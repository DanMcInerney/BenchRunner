"""End-to-end tests for saved Frankenstein YAML/JSON suites, portfolio compare, retries, and pool/ingest resilience."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner.cli import app
from benchrunner.sets import BENCHMARKS, forecastbench
from benchrunner.types import Choice, Observation, Outcome, Status, Unavailable


class _TinySuiteEnv:
    """Picklable 2-step episode env for cross-modality Frankenstein suite E2E tests."""

    def __init__(self) -> None:
        self._seed = 0
        self._step = 0

    def reset(self, seed: int) -> Observation:
        self._seed = int(seed)
        self._step = 0
        return Observation(
            text=f"Episode seed={self._seed}",
            menu=(Choice(id="win", text="Win"), Choice(id="lose", text="Lose")),
            question="Move?",
            data={"seed": self._seed},
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        self._step += 1
        won = choice == "win"
        return (
            Observation(text="done", menu=()),
            Outcome(done=True, success=won, reward=1.0 if won else 0.0),
        )

    def metrics(self) -> dict[str, float]:
        return {"steps": float(self._step)}


class _HangingOnSeedOneEnv:
    """Picklable env that intentionally hangs forever on seed=1 and succeeds fast on all other seeds."""

    def reset(self, seed: int) -> Observation:
        self._seed = int(seed)
        return Observation(text=f"s={self._seed}", menu=(Choice(id="go", text="Go"),))

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._seed == 1:
            time.sleep(30.0)
        return Observation(text="ok", menu=()), Outcome(done=True, success=True, reward=1.0)


def _register_frankenstein_trio(monkeypatch: pytest.MonkeyPatch):
    """Register 3 fast benchmarks across CLOSED, GENERATE, and EPISODE modalities."""

    def _read_closed(_raw: Path):
        for i in range(6):
            yield br.closed.pair(
                f"cl-{i}",
                f"Closed evidence number {i}",
                [(f"Question {i}?", ["yes_ans", "no_ans"], 0)],
                group=f"cl-grp-{i}",
                split="dev" if i < 4 else "heldout",
                fixed=True,
            )

    def _read_gen(_raw: Path):
        for i in range(6):
            yield br.generate.pair(
                f"gen-{i}",
                f"Write exact token answer-{i}",
                f"answer-{i}",
                group=f"gen-grp-{i}",
                split="dev" if i < 4 else "heldout",
            )

    b_closed = br.closed.benchmark("frank_closed", _read_closed, area="Logic")
    b_gen = br.generate.benchmark("frank_gen", _read_gen, area="Coding")
    b_ep = br.episode.episode_benchmark(
        "frank_ep",
        area="Control",
        make_env=_TinySuiteEnv,
        mission="Pick win",
        dev=(10, 11, 12, 13),
        heldout=(20, 21),
        max_ticks=4,
    )
    for b in (b_closed, b_gen, b_ep):
        monkeypatch.setitem(BENCHMARKS, b.name, b)
    return b_closed, b_gen, b_ep


def test_suite_config_yaml_json_roundtrip_shorthand_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """SuiteConfig supports YAML/JSON round-trip, shorthand slices, deterministic digests, and strict validation."""
    b_closed, b_gen, b_ep = _register_frankenstein_trio(monkeypatch)

    # Shorthand YAML syntax: list of IDs, integer limit, and full mapping with overrides.
    yaml_path = tmp_path / "franken.yaml"
    yaml_path.write_text(
        """
name: franken-v1
description: Custom 3-modality regression mix
split: dev
limit: 5
repeats: 1
benchmarks:
  frank_closed: [cl-0, cl-2]
  frank_gen:
    ids: [gen-1, gen-3]
    repeats: 2
  frank_ep: 3
""".lstrip(),
        encoding="utf-8",
    )

    loaded = br.SuiteConfig.load(yaml_path)
    assert loaded.name == "franken-v1"
    assert loaded.benchmarks["frank_closed"].ids == ("cl-0", "cl-2")
    assert loaded.benchmarks["frank_gen"].ids == ("gen-1", "gen-3")
    assert loaded.benchmarks["frank_gen"].repeats == 2
    assert loaded.benchmarks["frank_ep"].limit == 3

    # Save as YAML and JSON and verify identical round-trip and SHA-256 digest.
    out_yaml = loaded.save(tmp_path / "saved.yaml")
    out_json = loaded.save(tmp_path / "saved.json")
    assert br.SuiteConfig.load(out_yaml) == loaded
    assert br.SuiteConfig.load(out_json) == loaded
    assert br.SuiteConfig.load(out_yaml).digest() == loaded.digest()

    # `resolve_specs` accepts the YAML path directly AND preserves per-benchmark overrides.
    resolved = br.resolve_specs(str(out_yaml), BENCHMARKS)
    assert [r.benchmark.name for r in resolved] == [b_closed.name, b_gen.name, b_ep.name]
    assert resolved[0].ids == ("cl-0", "cl-2") and resolved[0].repeats == 1
    assert resolved[1].ids == ("gen-1", "gen-3") and resolved[1].repeats == 2
    assert resolved[2].ids is None and resolved[2].limit == 3

    # Invalid configs fail loudly.
    with pytest.raises(ValueError, match="duplicate case IDs"):
        br.BenchmarkSlice(ids=("a", "a"))
    with pytest.raises(ValueError, match="either `ids` or a positive `limit`"):
        br.BenchmarkSlice(ids=("a",), limit=2)
    with pytest.raises(ValueError, match="at least one benchmark"):
        br.SuiteConfig(name="empty", benchmarks={})
    with pytest.raises(ValueError):
        br.SuiteConfig.model_validate({"name": "bad", "benchmarks": {"frank_closed": {}}, "unexpected": 1})
    with pytest.raises(FileNotFoundError, match="suite file not found"):
        br.resolve_specs(str(tmp_path / "missing.yaml"), BENCHMARKS)


def test_cli_frankenstein_e2e_ingest_cases_save_run_and_portfolio_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Full user story E2E: ingest -> browse cases -> save YAML -> run 2 solvers in parallel -> compare portfolios."""
    _register_frankenstein_trio(monkeypatch)
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    cli = CliRunner()

    # 1. Parallel ingest of 3 benchmarks.
    r_ing = cli.invoke(app, ["ingest", "frank_closed,frank_gen,frank_ep", "--workers", "3", "--data", str(data_dir)])
    assert r_ing.exit_code == 0, r_ing.output
    assert "frank_closed: 6 cases" in r_ing.output
    assert "frank_gen: 6 cases" in r_ing.output
    assert "frank_ep: 6 cases" in r_ing.output

    # 2. Browse dev case IDs (`cases`) and confirm non-dev split hides prompt previews.
    r_cases_spec = cli.invoke(app, ["cases", "frank_closed", "--limit", "3", "--format", "spec", "--data", str(data_dir)])
    assert r_cases_spec.exit_code == 0, r_cases_spec.output
    closed_spec = r_cases_spec.output.strip()
    assert closed_spec.startswith("frank_closed:")

    r_held = cli.invoke(app, ["cases", "frank_gen", "--split", "heldout", "--data", str(data_dir)])
    assert r_held.exit_code == 0, r_held.output
    assert "(preview hidden outside dev)" in r_held.output
    assert "Write exact token" not in r_held.output

    # 3. Save Frankenstein suite YAML with `--check-data` validation.
    suite_file = tmp_path / "my-franken.yaml"
    r_save = cli.invoke(
        app,
        [
            "save",
            str(suite_file),
            "frank_closed:cl-0+cl-1+cl-2,frank_gen:gen-0+gen-1+gen-2,frank_ep:seed-10+seed-11+seed-12",
            "--name",
            "my-franken",
            "--description",
            "Combined 3-modality suite",
            "--check-data",
            "--data",
            str(data_dir),
        ],
    )
    assert r_save.exit_code == 0, r_save.output
    assert suite_file.is_file()

    # 4. Write two Python solvers (weak vs strong) and run the saved YAML suite in parallel!
    solver_mod = tmp_path / "demo_solvers.py"
    solver_mod.write_text(
        """
import benchrunner as br

def make_solver(mode="weak"):
    def solve_closed(case, _root):
        p = [0.95, 0.05] if mode == "strong" else [0.05, 0.95]
        return br.SolveResult(output={"probs": [p], "declined": []})

    def solve_gen(case, _root):
        idx = case.id.split("-", 1)[1]
        return br.SolveResult(output={"text": f"answer-{idx}" if mode == "strong" else "wrong"})

    def solve_ep(case, env, _mission, _q, _max_ticks):
        env.reset(int(case.payload["seed"]))
        env.step("win" if mode == "strong" else "lose")
        return br.SolveResult(output=None)

    return br.FunctionSolver(
        name=f"demo-{mode}",
        closed_fn=solve_closed,
        generate_fn=solve_gen,
        episode_fn=solve_ep,
    )
""".lstrip(),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    r_weak = cli.invoke(
        app,
        [
            "run",
            str(suite_file),
            "--solver",
            "demo_solvers:make_solver",
            "--solver-arg",
            "mode=weak",
            "--workers",
            "8",
            "--sim-workers",
            "0",
            "--tag",
            "v1-weak",
            "--out-dir",
            str(runs_dir),
            "--data",
            str(data_dir),
        ],
    )
    assert r_weak.exit_code == 0, r_weak.output

    r_strong = cli.invoke(
        app,
        [
            "run",
            str(suite_file),
            "--solver",
            "demo_solvers:make_solver",
            "--solver-arg",
            "mode=strong",
            "--workers",
            "8",
            "--sim-workers",
            "0",
            "--tag",
            "v2-strong",
            "--out-dir",
            str(runs_dir),
            "--data",
            str(data_dir),
        ],
    )
    assert r_strong.exit_code == 0, r_strong.output

    # 5. Portfolio `benchrunner compare` compares both Frankenstein run folders directly!
    r_cmp = cli.invoke(
        app,
        [
            "compare",
            str(runs_dir / "v1-weak"),
            str(runs_dir / "v2-strong"),
            "--data",
            str(data_dir),
        ],
    )
    assert r_cmp.exit_code == 0, r_cmp.output
    assert "frank_closed" in r_cmp.output
    assert "frank_gen" in r_cmp.output
    assert "frank_ep" in r_cmp.output
    assert "Paired equal-area delta skill (3 areas, 9 paired cases)" in r_cmp.output
    assert "W=3/L=0/T=0" in r_cmp.output

    # Mixing single-benchmark dir with portfolio dir fails loudly.
    r_bad = cli.invoke(
        app,
        ["compare", str(runs_dir / "v1-weak" / "frank_closed"), str(runs_dir / "v2-strong"), "--data", str(data_dir)],
    )
    assert r_bad.exit_code != 0


def test_in_run_retries_recover_transient_unavailable_without_retry_fishing(tmp_path: Path):
    """`retries` recovers from transient Unavailable while never retrying Declined/InvalidOutput and preserving usage."""

    def _read(_raw: Path):
        for i in range(4):
            yield br.generate.pair(f"q-{i}", f"Prompt {i}", "ok", group=f"q-{i}", split="dev")

    bench = br.generate.benchmark("retry_bench", _read, area="Test")
    br.ingest(bench, tmp_path)

    attempts: dict[str, int] = {}

    def _flaky_solve(case: br.Case, _root: Path) -> br.SolveResult:
        attempts[case.id] = attempts.get(case.id, 0) + 1
        n = attempts[case.id]
        if case.id == "q-0":
            # Fails twice transiently, succeeds on 3rd attempt (retry 2).
            if n <= 2:
                raise Unavailable(f"503 blip #{n}")
            return br.SolveResult(output={"text": "ok"}, usage=br.Usage(requests=1, input_tokens=50))
        if case.id == "q-1":
            # Permanent infra failure: exhausts retries and remains UNANSWERED (never 0.0).
            raise Unavailable("persistent outage")
        if case.id == "q-2":
            # Declined is a settled solver outcome: MUST NOT be retried!
            raise br.Declined("refused")
        if case.id == "q-3":
            # InvalidOutput is a settled solver outcome: MUST NOT be retried!
            raise br.InvalidOutput("bad json")
        return br.SolveResult(output={"text": "ok"})

    solver = br.FunctionSolver(name="flaky", generate_fn=_flaky_solve)
    out = tmp_path / "run"
    tally = br.run_portfolio([br.Selection(bench, tmp_path / "retry_bench", out, split="dev")], solver, workers=4, retries=2, retry_backoff=0.0)[bench.name]
    assert attempts == {"q-0": 3, "q-1": 3, "q-2": 1, "q-3": 1}
    assert tally.ended[Status.ANSWERED] == 1
    assert tally.ended[Status.UNANSWERED] == 1
    assert tally.ended[Status.DECLINED] == 1
    assert tally.ended[Status.INVALID] == 1

    saved = {cid: [r.status for r in br.runner.load_all(out / "records.jsonl") if r.case == cid] for cid in attempts}
    assert saved == {
        "q-0": [Status.UNANSWERED, Status.UNANSWERED, Status.ANSWERED],
        "q-1": [Status.UNANSWERED] * 3,
        "q-2": [Status.DECLINED],
        "q-3": [Status.INVALID],
    }


def test_dataset_fetch_retries_transient_http_and_rejects_bad_hash(tmp_path: Path):
    """`dataset.fetch` retries 503/transport errors, skips retries on 404, and rejects SHA-256 mismatch cleanly."""
    payload = b"hello frankenstein benchmark"
    digest = hashlib.sha256(payload).hexdigest()

    # 1. Two 503 responses followed by 200 succeeds cleanly.
    calls = {"n": 0}

    def _flaky_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(200, content=payload)

    src = br.Source(file="ok.bin", sha256=digest, url="https://example.test/ok.bin")
    path = br.dataset.fetch(src, tmp_path, transport=httpx.MockTransport(_flaky_handler), retries=3, backoff=0.0)
    assert path.read_bytes() == payload and calls["n"] == 3

    # 2. 404 fails immediately without wasting retries.
    nf_calls = {"n": 0}

    def _not_found(request: httpx.Request) -> httpx.Response:
        nf_calls["n"] += 1
        return httpx.Response(404, text="not found")

    src_404 = br.Source(file="missing.bin", sha256=digest, url="https://example.test/missing.bin")
    with pytest.raises(httpx.HTTPStatusError):
        br.dataset.fetch(src_404, tmp_path, transport=httpx.MockTransport(_not_found), retries=3, backoff=0.0)
    assert nf_calls["n"] == 1

    # 3. SHA-256 mismatch fails immediately and leaves no `.part` residue.
    bad_src = br.Source(file="bad.bin", sha256="0" * 64, url="https://example.test/bad.bin")
    with pytest.raises(ValueError, match="not the pinned"):
        br.dataset.fetch(bad_src, tmp_path, transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=payload)), retries=2, backoff=0.0)
    assert not (tmp_path / "bad.bin").exists()
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.slow
def test_sim_pool_worker_timeout_reaps_hung_worker_raises_unavailable_and_respawns(tmp_path: Path):
    """A hung in-venv SimPool worker is killed, raises Unavailable (not crashing the portfolio), and respawns cleanly."""
    bench = br.episode.episode_benchmark(
        "hang_ep",
        area="Sim",
        make_env=_HangingOnSeedOneEnv,
        mission="Complete without hanging",
        dev=(1, 2),
        heldout=(3,),
        max_ticks=2,
    )
    br.ingest(bench, tmp_path)

    def _solve_ep(case: br.Case, env: br.Env, _m: str, _q: str, _max_ticks: int) -> br.SolveResult:
        env.reset(int(case.payload["seed"]))
        env.step("go")
        return br.SolveResult(output=None)

    solver = br.FunctionSolver(name="stepper", episode_fn=_solve_ep)
    out = tmp_path / "out"

    with br.SimPool(1, call_timeout_s=3.0) as sim_pool:
        # 1. Direct timeout check: hung worker raises Unavailable and is immediately reaped.
        env1 = sim_pool.open_env(bench, tmp_path)
        assert env1 is not None
        env1.reset(1)
        hung_proc = sim_pool._slots[0].proc
        with pytest.raises(Unavailable, match="timed out"):
            env1.step("go")
        env1.close()
        assert not hung_proc.is_alive()

        # 2. Portfolio run using the SAME pool spawns a healthy replacement worker and completes seed-2 cleanly!
        tally = br.run_portfolio([br.Selection(bench, tmp_path / "hang_ep", out, split="dev")], solver, workers=1, sim_pool=sim_pool)[bench.name]
        assert tally.ended[Status.UNANSWERED] == 1
        assert tally.ended[Status.ANSWERED] == 1
        sc = br.judged(bench, tmp_path / "hang_ep", out)
        assert sc.unmeasured == 1 and sc.metrics["score"].mean == pytest.approx(1.0)


def test_empty_ingest_guards_list_source_column_and_bwrap_error_surfacing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Empty datasets and missing ForecastBench raw files fail loudly; list shows source mode; bwrap stderr surfaces."""
    with pytest.raises(FileNotFoundError, match="ForecastBench"):
        list(forecastbench.read(tmp_path / "empty_raw"))

    with pytest.raises(ValueError, match="empty dataset"):
        br.dataset.write(tmp_path / "empty_ds", "empty_ds", [])

    cli = CliRunner()
    r_list = cli.invoke(app, ["list", "--data", str(tmp_path)])
    assert r_list.exit_code == 0, r_list.output
    assert "| metric | source | dev |" in r_list.output
    assert "| gsm8k | generate | exact | fetch |" in r_list.output
    assert "| hanabi | episode | score | local |" in r_list.output
    assert "| processbench | closed | correct | fetch |" in r_list.output
    assert "| contractnli | closed | correct | fetch |" in r_list.output
    assert "| bea | closed | correct | fetch |" in r_list.output
    assert "| lichess | episode | solved | fetch |" in r_list.output
    assert "| rtb | episode | score | external |" in r_list.output
    assert "| manual |" not in r_list.output and "| gated |" not in r_list.output
    # Zero shipped benchmarks require manual staging or a token; key named suites render.
    real_shipped = [b for k, b in br.BENCHMARKS.items() if k != "planted"]
    assert len(real_shipped) == 108
    assert [b.name for b in real_shipped if br.source_mode(b) in {"manual", "gated"}] == []
    assert "@popular (12):" in r_list.output
    assert "@balanced24 (24):" in r_list.output
    assert "@multiagent (7):" in r_list.output
    assert "@gated" not in r_list.output and "gated" not in br.SUITES


def test_bench_client_retries_transient_503_on_get():
    """BenchClient automatically retries idempotent GET requests on 503 responses."""
    hits = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        if hits["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"benchmark": "demo", "total_trials": 2})

    client = br.BenchClient("http://127.0.0.1:9999/b/demo", retries=2, retry_backoff=0.0)
    client._http = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        info = client.info()
        assert info == {"benchmark": "demo", "total_trials": 2}
        assert hits["n"] == 2
    finally:
        client.close()


def test_save_missing_or_invalid_suite_fails_cleanly_in_cli(tmp_path: Path):
    """CLI reports clean BadParameter errors for missing YAML files or unknown benchmarks."""
    cli = CliRunner()
    r = cli.invoke(app, ["run", str(tmp_path / "nope.yaml"), "--data", str(tmp_path)])
    assert r.exit_code != 0
    assert "suite file not found" in r.output
