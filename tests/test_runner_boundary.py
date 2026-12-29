"""Regression coverage for portfolio selection and exclusive resource ownership."""
from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import engine, plan, runner
from benchrunner.cli import app
from benchrunner.resources import ReplicaPool, ReplicaSpec
from benchrunner.suite import SuiteConfig


def test_do_not_reassign_a_replica_while_an_inflight_operation_can_still_mutate_it(tmp_path: Path) -> None:
    """The next user of the one site must see a clean site after the old operation ends."""
    second_started = threading.Event()
    first_finished = threading.Event()
    events: list[str] = []

    def work(case: br.Case) -> br.SolveResult:
        ctx = br.current_trial_context()
        assert ctx is not None and ctx.lease is not None
        assert ctx.lease.urls["shop"] == "synthetic-site"
        if case.id == "first":
            events.append("first started")
            # Simulate a site request already in progress when the deadline fires.
            # Waiting is bounded so an implementation that keeps the lease can make progress.
            second_started.wait(0.3)
            events.append("first finished")
            first_finished.set()
        else:
            events.append("second started")
            second_started.set()
            first_finished.wait(0.4)
        return br.SolveResult(output=1)

    site = engine.TrialStream(
        "site",
        tmp_path / "site.jsonl",
        work,
        [
            engine.TrialJob("site", br.Case("first", {}), resource_keys=("shop",), wall_timeout_s=0.08),
            engine.TrialJob("site", br.Case("second", {}), resource_keys=("shop",), wall_timeout_s=1.5),
        ],
        max_parallel=1,
    )
    # A second benchmark gives the executor another worker without granting another site slot.
    other = engine.TrialStream(
        "other",
        tmp_path / "other.jsonl",
        lambda _: br.SolveResult(output=1),
        [engine.TrialJob("other", br.Case("unrelated", {}))],
    )
    with ReplicaPool(
        [ReplicaSpec("shop", "synthetic-site")],
        probe_fn=lambda *_: True,
        reset_fn=lambda _: events.append("reset"),
    ) as pool:
        engine.run_trials([site, other], workers=2, resource_pool=pool)
    assert [(r.case, r.status.value) for r in runner.load_all(site.records_path)] == [
        ("first", "truncated"), ("second", "answered"),
    ]
    assert events == ["first started", "first finished", "reset", "second started"], events


def test_check_uses_the_same_filtered_dev_cases_as_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the eight locally unsupported PvZ maps are selected. No SMAC map can make this suite pass."""
    monkeypatch.delenv("LLM_PYSC2_URL", raising=False)
    bench = br.BENCHMARKS["llm_pysc2"]
    br.ingest(bench, tmp_path, write_reliability=False)
    path = tmp_path / "pvz-only.yaml"
    path.write_text(
        "version: 1\nname: pvz-only\nsplit: dev\nlimit: 0\nbenchmarks:\n"
        "  llm_pysc2:\n    filter:\n      id_pattern: '^pvz_task'\n",
        encoding="utf-8",
    )
    (selection,) = SuiteConfig.load(path).to_selections(tmp_path, tmp_path / "out", registry=br.BENCHMARKS)
    # Remove only the container readiness check from the comparison plan. Keep the real map capability check.
    frozen = plan.build_plan([replace(selection, benchmark=replace(bench, check_ready=None))])
    ids = {c.case_id for c in frozen.coordinates}
    assert len(ids) == 8 and all(cid.startswith("pvz_task") for cid in ids)
    assert set(frozen.unplayable[bench.name]) == ids
    checked: set[str] = set()
    assert bench.measurable_here is not None
    can_play = bench.measurable_here

    def tracked(case: br.Case, answer: object) -> bool:
        checked.add(case.id)
        return can_play(case, answer)

    monkeypatch.setitem(br.BENCHMARKS, bench.name, replace(bench, measurable_here=tracked))
    result = CliRunner().invoke(app, ["check", str(path), "--data", str(tmp_path), "--workers", "1"])
    assert checked == ids, result.output
    assert result.exit_code == 1, result.output


def test_explicit_pool_with_no_matching_keys_fails_before_any_work(tmp_path: Path) -> None:
    """An explicitly supplied pool must cover the requested site even when zero keys match."""
    calls: list[str] = []

    def work(case: br.Case) -> br.SolveResult:
        calls.append(case.id)
        return br.SolveResult(output=1)

    site = engine.TrialStream(
        "site",
        tmp_path / "site.jsonl",
        work,
        [engine.TrialJob("site", br.Case("requires-reddit", {}), resource_keys=("reddit",))],
        max_parallel=1,
    )
    with ReplicaPool([ReplicaSpec("shopping", "synthetic-site")], probe_fn=lambda *_: True, reset_fn=lambda _: True) as pool:
        assert pool.preflight(["reddit"], raise_on_error=False).missing_keys == ("reddit",)
        with pytest.raises(br.Misconfigured, match="reddit"):
            engine.run_trials([site], workers=1, resource_pool=pool)
    assert not calls, f"Unleased work was dispatched despite the missing key: {calls}"


def test_filtered_selection_survives_save_resume_and_grading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchrunner import benchmark, evaluate

    monkeypatch.delenv("LLM_PYSC2_URL", raising=False)
    b = replace(br.BENCHMARKS["llm_pysc2"], check_ready=None)
    br.ingest(b, tmp_path, write_reliability=False)
    source = tmp_path / "source.yaml"
    source.write_text(
        "version: 1\nname: filtered\nsplit: dev\nlimit: 3\nsample: random\nseed: 845\n"
        "benchmarks:\n  llm_pysc2:\n    filter: {id_pattern: '^pvz_task'}\n"
    )
    registry = {b.name: b}
    config = SuiteConfig.from_specs(str(source), registry, name="saved")
    saved = tmp_path / "saved.yaml"
    config.save(saved)
    (sel,) = SuiteConfig.load(saved).to_selections(tmp_path, tmp_path / "result", registry=registry)
    expected = [c.id for c in sel.cases()]
    assert len(expected) == 3 and all(cid.startswith("pvz_task") for cid in expected)
    agent = benchmark.uninformed_solver()
    for _ in range(2):
        benchmark.run_portfolio([sel], agent, workers=2, retries=3)
    rows = runner.load_all(sel.out / "records.jsonl")
    assert [(r.case, r.status) for r in rows] == [(cid, br.Status.UNPLAYABLE) for cid in expected]
    assert all("retries" not in r.meta for r in rows)
    grade = evaluate._grade_run(b, sel.directory, sel.out, grade_workers=1)
    assert grade.cases == grade.unmeasured == 3 and not grade.values


def test_live_and_capped_openra_are_distinct() -> None:
    from benchrunner.envs.openra_live import LIVE_SCENARIOS, LiveMatch
    from benchrunner.sets.openra_rl import BENCHMARK, LIVE

    assert len(LIVE_SCENARIOS) == 12
    assert {s.tier for s in LIVE_SCENARIOS} == {"normal", "rush", "turtle"}
    assert {s.map_name for s in LIVE_SCENARIOS} == {"singles.oramap", "ore-lord.oramap", "pitfight.oramap"}
    assert BENCHMARK.max_ticks == 400 and LIVE.max_ticks == 37500
    match = LiveMatch()
    match._scenario = LIVE_SCENARIOS[6]
    for label in ("Ore Lord", "ore-lord.oramap"):
        match._last_obs = {"map_info": {"map_name": label}}
        match._check_map()
    match._last_obs = {"map_info": {"map_name": "Singles"}}
    with pytest.raises(br.Unavailable, match="expected"):
        match._check_map()


def test_failed_cleanup_resets_replica_even_if_answer_is_valid(tmp_path: Path) -> None:
    from benchrunner.types import CleanupStatus

    events = []

    def work(case):
        events.append(case.id)
        return br.SolveResult(output=1, cleanup_status=CleanupStatus.FAILED if case.id == "first" else CleanupStatus.OK)

    stream = engine.TrialStream(
        "site", tmp_path / "records.jsonl", work,
        [engine.TrialJob("site", br.Case(name, {}), resource_keys=("shop",)) for name in ("first", "second")],
    )
    with ReplicaPool([ReplicaSpec("shop", "fixture")], probe_fn=lambda *_: True,
                     reset_fn=lambda _: events.append("reset")) as pool:
        engine.run_trials([stream], workers=2, resource_pool=pool)
    assert events == ["first", "reset", "second"]
    results = runner.load_all(stream.records_path)
    assert [r.status for r in results] == [br.Status.ANSWERED, br.Status.ANSWERED]
    assert [r.cleanup_status for r in results] == [CleanupStatus.FAILED, CleanupStatus.OK]


def test_reset_frees_a_worker_before_an_unrelated_trial_finishes(tmp_path: Path) -> None:
    # The slow trial has no deadline and no heartbeat to wake the dispatcher.
    reset_started = threading.Event()
    release_reset = threading.Event()
    second_started = threading.Event()
    overlapped = []

    def reset(_):
        reset_started.set()
        return release_reset.wait(0.35)

    def work(case):
        if case.id == "first":
            br.current_trial_context().lease.mark_dirty()
        else:
            second_started.set()
        return br.SolveResult(output=1)

    def slow(_):
        assert reset_started.wait(0.35)
        # Give the coordinator time to consume the first result while the site is unavailable.
        second_started.wait(0.04)
        release_reset.set()
        overlapped.append(second_started.wait(0.3))
        return br.SolveResult(output=1)

    streams = [
        engine.TrialStream("site", tmp_path / "site.jsonl", work, [
            engine.TrialJob("site", br.Case(name, {}), resource_keys=("shop",)) for name in ("first", "second")
        ]),
        engine.TrialStream("slow", tmp_path / "slow.jsonl", slow, [engine.TrialJob("slow", br.Case("long", {}))]),
    ]
    with ReplicaPool([ReplicaSpec("shop", "fixture")], probe_fn=lambda *_: True, reset_fn=reset) as pool:
        engine.run_trials(streams, workers=2, resource_pool=pool)
    assert overlapped == [True]


def test_only_a_unique_current_engine_verdict_can_settle_a_lost_openra_stream() -> None:
    from types import SimpleNamespace

    from benchrunner.envs.openra_rl import OpenRARLEnv, _OpenEnvHTTPClient, _StreamEnded
    from benchrunner.sets.openra_rl import grade

    client = _OpenEnvHTTPClient()
    assert client.terminal_result(43) is None  # No authority to read an external host's logs.
    line = "BR-BRIDGE 'Game over at tick 48: lose'"
    for text in ("", "Game over at tick 48: win", line + "\n" + line, line.replace("48", "42")):
        client._container = SimpleNamespace(logs=lambda text=text, **_: text)
        assert client.terminal_result(43) is None
    client._container = SimpleNamespace(logs=lambda **_: line)
    assert client.terminal_result(43) == (48, "lose")

    class Disconnected:
        def start(self, _scenario):
            return {"observation": {"tick": 43, "military": {"kills_cost": 99}}}

        def step(self, _payload):
            raise _StreamEnded("observation stream ended")

        def stop(self):
            pass

        def terminal_result(self, last_tick):
            return client.terminal_result(last_tick)

    env = OpenRARLEnv(client_factory=Disconnected)
    env.reset(0)
    _, outcome = env.step("no_op")
    assert outcome.done and not outcome.success
    assert grade(br.Case("test", {}), {"upstream": env.metrics()}, None) == {"win": 0., "ticks": 48.}
    client._container = None
    env.reset(0)
    with pytest.raises(br.Unavailable, match="stream ended"):
        env.step("no_op")
    env.close()


def test_llm_solver_retains_billed_response_when_action_times_out() -> None:
    from benchrunner import types as t

    class Client:
        model_id = "requested"

        def complete(self, request):
            return t.ModelCompletion(text="a", observed_model="served", usage=t.Usage(requests=1, cost_usd=0.01))

    class Env:
        def reset(self, seed):
            return t.Observation(text="pick", menu=(t.Choice(id="a", text="A"),))

        def step(self, action):
            raise t.Truncated("deadline")

    solver = br.LLMSolver(Client())
    record = runner.attempt(
        br.Case("one", {"seed": 1}), lambda case: solver.solve_episode(case, Env(), mission="", question="", max_ticks=1),
    )
    assert record.status == t.Status.TRUNCATED and record.output is None
    assert (record.requested_model, record.observed_model) == ("requested", "served")
    assert (record.usage.requests, record.usage.cost_usd) == (1, 0.01)


def test_python_llm_solver_cannot_silently_judge_itself(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from benchrunner import benchmark, episode, types

    b = episode.episode_benchmark(
        "independence", "Tests", object, "choose", dev=(1,), heldout=(), max_ticks=1, case_id=str,
        roles=(types.ModelRole(name="judge", grading=True),),
    )
    benchmark.ingest(b, tmp_path, write_reliability=False)
    sel = benchmark.Selection(b, tmp_path / b.name, tmp_path / "run", role_bindings={"judge": "grader"})
    for model in ("grader", "other"):
        run = plan.build_plan([sel], solver=br.LLMSolver(SimpleNamespace(model_id=model)))
        assert run.focal_model == model
        assert bool(run.refusals) == (model == "grader")


def test_cli_rejects_duplicate_solver_arguments() -> None:
    result = CliRunner().invoke(app, ["run", "planted", "--solver", "llm:demo", "--solver-arg", "model=a", "--solver-arg", "model=b"])
    assert result.exit_code == 2 and "duplicate" in result.output
