"""Focused tests for Stage 2B parallel execution engine, explicit FSMs, resource leasing, SimPool 1:1, and CLI/server integration."""

from __future__ import annotations

import json
import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import dataset, engine, episode, pool, resources, server
from benchrunner.cli import app
from benchrunner.types import (
    Choice,
    Observation,
    Outcome,
    SolveResult,
    Status,
    Termination,
    Unavailable,
)


class _DummyTransport:
    proc = None

    def call(self, payload: tuple[Any, ...], timeout_s: float) -> Any:
        return payload

    def shutdown(self, *, force: bool = False) -> None:
        return None


def test_explicit_fsm_transitions_across_engine_pool_and_server() -> None:
    """`RunPhase`, `TrialPhase`, `SlotState`, and `SessionState` accept valid transitions and reject invalid ones."""
    # RunPhase
    p = engine.transition_run(engine.RunPhase.PLANNING, engine.RunPhase.RUNNING)
    p = engine.transition_run(p, engine.RunPhase.DRAINING)
    p = engine.transition_run(p, engine.RunPhase.DONE)
    assert p is engine.RunPhase.DONE
    with pytest.raises(ValueError, match="invalid RunPhase transition"):
        engine.transition_run(engine.RunPhase.DONE, engine.RunPhase.RUNNING)

    # TrialPhase
    job = engine.TrialJob(bench="b", case=br.Case("c-0", {}))
    engine.transition_trial(job, engine.TrialPhase.LEASED)
    engine.transition_trial(job, engine.TrialPhase.RUNNING)
    engine.transition_trial(job, engine.TrialPhase.BACKOFF)
    engine.transition_trial(job, engine.TrialPhase.PENDING)
    engine.transition_trial(job, engine.TrialPhase.LEASED)
    engine.transition_trial(job, engine.TrialPhase.RUNNING)
    engine.transition_trial(job, engine.TrialPhase.RECORDED)
    with pytest.raises(ValueError, match="invalid TrialPhase transition"):
        engine.transition_trial(job, engine.TrialPhase.RUNNING)

    # SlotState (strict 1:1)
    slot = pool.WorkerSlot(0, _DummyTransport())
    assert slot.state is pool.SlotState.SPAWNING and slot.active_sessions == 0
    slot.transition(pool.SlotState.BUSY)
    assert slot.active_sessions == 1
    with pytest.raises(ValueError, match="invalid SlotState transition"):
        slot.transition(pool.SlotState.BUSY)  # cannot double-occupy a BUSY slot!
    slot.transition(pool.SlotState.IDLE)
    assert slot.active_sessions == 0
    slot.transition(pool.SlotState.DEAD)
    assert not slot.alive
    with pytest.raises(ValueError, match="invalid SlotState transition"):
        slot.transition(pool.SlotState.IDLE)

    # SessionState
    sess = SimpleNamespace(session_id="s-0", state=server.SessionState.ACTIVE)
    server._transition_session(sess, server.SessionState.ENDED)
    server._transition_session(sess, server.SessionState.FINALIZED)
    assert sess.state is server.SessionState.FINALIZED
    with pytest.raises(ValueError, match="invalid SessionState transition"):
        server._transition_session(sess, server.SessionState.ACTIVE)


def test_engine_nonblocking_backoff_releases_replica_lease_immediately(tmp_path: Path) -> None:
    """A trial entering long backoff immediately releases BOTH its worker slot AND its single `ReplicaPool` replica (marking dirty on UNANSWERED)."""
    rpool = resources.ReplicaPool(
        [resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:17770", name="shop-0", reset_strategy=resources.ResetStrategy.NOOP)],
        probe_fn=lambda _spec, _t: True,
    )
    c1_done = threading.Event()
    calls: dict[str, int] = {"c-0": 0, "c-1": 0}

    def _work(case: br.Case) -> SolveResult:
        calls[case.id] = calls.get(case.id, 0) + 1
        ctx = br.current_trial_context()
        lease = ctx.lease if ctx is not None else None
        assert lease is not None and lease.urls["shopping"] == "http://127.0.0.1:17770"
        if case.id == "c-0":
            raise Unavailable("transient 503")
        if case.id == "c-1":
            c1_done.set()
            return SolveResult(output={"ok": True})
        raise br.Misconfigured("abort after c-1")

    jobs = [
        engine.TrialJob(bench="wa", case=br.Case("c-0", {}), resource_keys=("shopping",)),
        engine.TrialJob(bench="wa", case=br.Case("c-1", {}), resource_keys=("shopping",)),
        engine.TrialJob(bench="wa", case=br.Case("c-2", {}), resource_keys=("shopping",)),
    ]
    rec_path = tmp_path / "wa.jsonl"
    stream = engine.TrialStream(name="wa", records_path=rec_path, work=_work, jobs=jobs, max_parallel=1)

    t0 = time.monotonic()
    with rpool, pytest.raises(br.Stopped, match="misconfigured"):
        engine.run_trials([stream], workers=2, retries=3, retry_backoff=30.0, resource_pool=rpool)
    dt = time.monotonic() - t0
    assert dt < 1.0, f"backoff blocked worker or replica lease ({dt:.2f}s)"
    assert c1_done.is_set()
    assert calls["c-0"] == 1
    assert rpool.reset_count >= 1, "UNANSWERED trial must trigger conservative dirty reset"
    saved = {r.case: r for r in br.runner.load_all(rec_path)}
    assert saved["c-1"].status is Status.ANSWERED
    assert saved["c-0"].status is Status.UNANSWERED


def test_engine_enforces_wall_timeout_s_with_harness_limit_stop(tmp_path: Path) -> None:
    """Exceeding `wall_seconds` truncates the trial promptly and records `LimitStop(owner='harness', kind='wall_clock')`."""
    unblock = threading.Event()
    saw_cancel = threading.Event()

    def _slow_work(case: br.Case) -> SolveResult:
        ctx = engine.current_trial_context()
        assert ctx is not None and ctx.deadline is not None
        if case.id == "slow":
            if ctx.cancel.wait(timeout=2.0):
                saw_cancel.set()
            unblock.wait(timeout=0.5)
            return SolveResult(output={"text": "too late"})
        return SolveResult(output={"text": "fast"})

    rec_path = tmp_path / "timeout.jsonl"
    t0 = time.monotonic()
    try:
        tally = engine.run_stream(
            [br.Case("slow", {}), br.Case("fast", {})],
            _slow_work,
            rec_path,
            workers=2,
            wall_timeout_s=0.12,
        )
    finally:
        unblock.set()
    dt = time.monotonic() - t0
    assert dt < 1.0, f"wall_timeout_s was not enforced promptly ({dt:.2f}s)"
    assert saw_cancel.wait(timeout=1.0)
    assert tally.ended[Status.TRUNCATED] == 1
    assert tally.ended[Status.ANSWERED] == 1
    saved = {r.case: r for r in br.runner.load_all(rec_path)}
    trunc = saved["slow"]
    assert trunc.status is Status.TRUNCATED
    assert trunc.termination is Termination.HARNESS_LIMIT
    assert trunc.limit_stop is not None
    assert trunc.limit_stop.owner == "harness"
    assert trunc.limit_stop.name == "wall_timeout"
    assert trunc.limit_stop.limit_value == pytest.approx(0.12)


def test_engine_replica_pool_parallelism_dirty_async_reset_and_keyed_quota(tmp_path: Path) -> None:
    """`ReplicaPool` scales `max_parallel=1` benchmarks to N replicas with async reset; `KeyedQuotaPool` parallelizes distinct domains."""
    reset_calls: list[str] = []
    reset_done = threading.Event()

    def _reset_fn(spec: resources.ReplicaSpec) -> None:
        reset_calls.append(spec.name)
        reset_done.set()

    rpool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18001", name="shop-0"),
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18002", name="shop-1"),
        ],
        reset_fn=_reset_fn,
        probe_fn=lambda _spec, _t: True,
    )

    # 1. With 2 replicas, 2 trials run genuinely in parallel (barrier proves overlap) and dirty key resets asynchronously!
    both_entered = threading.Barrier(2, timeout=2.0)
    seen_urls: set[str] = set()
    url_lock = threading.Lock()

    def _wa_work(case: br.Case) -> SolveResult:
        ctx = br.current_trial_context()
        lease = ctx.lease if ctx is not None else None
        assert lease is not None
        with url_lock:
            seen_urls.add(lease.urls["shopping"])
        both_entered.wait()
        if case.id == "wa-0":
            lease.mark_dirty("shopping")
        return SolveResult(output={"url": lease.urls["shopping"]})

    wa_stream = engine.TrialStream(
        name="webarena_verified",
        records_path=tmp_path / "wa_par.jsonl",
        work=_wa_work,
        jobs=[
            engine.TrialJob(bench="webarena_verified", case=br.Case("wa-0", {}), resource_keys=("shopping",)),
            engine.TrialJob(bench="webarena_verified", case=br.Case("wa-1", {}), resource_keys=("shopping",)),
        ],
        max_parallel=1,  # benchmark default is 1, overridden automatically by 2-replica pool!
    )
    with rpool:
        tallies = engine.run_trials([wa_stream], workers=4, resource_pool=rpool)
        assert tallies["webarena_verified"].complete
        assert seen_urls == {"http://127.0.0.1:18001", "http://127.0.0.1:18002"}
        assert reset_done.wait(timeout=2.0)
        assert reset_calls == ["shop-0"] or reset_calls == ["shop-1"]

    # 2. Without a ReplicaPool, max_parallel=1 strictly serializes (max overlap == 1).
    active = 0
    max_overlap = 0
    ov_lock = threading.Lock()

    def _serial_work(_case: br.Case) -> SolveResult:
        nonlocal active, max_overlap
        with ov_lock:
            active += 1
            max_overlap = max(max_overlap, active)
        time.sleep(0.03)
        with ov_lock:
            active -= 1
        return SolveResult(output={"ok": True})

    serial_stream = engine.TrialStream(
        name="wa_serial",
        records_path=tmp_path / "wa_serial.jsonl",
        work=_serial_work,
        jobs=[engine.TrialJob(bench="wa_serial", case=br.Case(f"s-{i}", {}), resource_keys=("shopping",)) for i in range(3)],
        max_parallel=1,
        serial_lock_path=tmp_path / "wa_serial.lock",
    )
    assert engine.run_trials([serial_stream], workers=4)["wa_serial"].complete
    assert max_overlap == 1

    # 3. KeyedQuotaPool runs distinct domains concurrently while serializing same-domain trials.
    dom_barrier = threading.Barrier(2, timeout=2.0)
    dom_active: dict[str, int] = {}
    dom_max: dict[str, int] = {}
    dom_lock = threading.Lock()

    def _om2w_work(case: br.Case) -> SolveResult:
        dom = str(case.payload["domain"])
        with dom_lock:
            dom_active[dom] = dom_active.get(dom, 0) + 1
            dom_max[dom] = max(dom_max.get(dom, 0), dom_active[dom])
        if case.id in ("a-0", "b-0"):
            dom_barrier.wait()  # proves distinct domains overlap concurrently!
        else:
            time.sleep(0.02)
        with dom_lock:
            dom_active[dom] -= 1
        return SolveResult(output={"dom": dom})

    om2w_stream = engine.TrialStream(
        name="online_mind2web",
        records_path=tmp_path / "om2w.jsonl",
        work=_om2w_work,
        jobs=[
            engine.TrialJob(bench="online_mind2web", case=br.Case("a-0", {"domain": "amazon.com"}), quota_key="amazon.com"),
            engine.TrialJob(bench="online_mind2web", case=br.Case("a-1", {"domain": "amazon.com"}), quota_key="amazon.com"),
            engine.TrialJob(bench="online_mind2web", case=br.Case("b-0", {"domain": "github.com"}), quota_key="github.com"),
        ],
        max_parallel=4,
        has_keyed_quota=True,
    )
    assert engine.run_trials([om2w_stream], workers=4)["online_mind2web"].complete
    assert dom_max["amazon.com"] == 1
    assert dom_max["github.com"] == 1


def test_execution_modes_env_passthrough_and_stateful_benchmark_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Browser/container benchmarks declare `execution_mode='inproc'` (skipping SimPool) and `env_passthrough` preserves only declared vars."""
    for bname in ("rtb", "webarena_verified", "visualwebarena", "online_mind2web", "openra_rl", "llm_pysc2", "excytin", "videogamebench_dos"):
        bench = br.BENCHMARKS[bname]
        assert bench.execution_mode == "inproc", bname
        assert pool.resolve_env_spec(bench) is None, f"{bname} should not enter SimPool"

    assert br.BENCHMARKS["webarena_verified"].resource_keys is not None
    assert br.BENCHMARKS["visualwebarena"].resource_keys is not None
    assert br.BENCHMARKS["online_mind2web"].keyed_quota_fn is not None
    assert br.BENCHMARKS["online_mind2web"].max_parallel == 4
    assert br.BENCHMARKS["libero"].execution_mode == "external"
    for bname in ("dm_control", "hanabi", "mt_bench", "tau2_airline", "tau2_retail", "tau2_telecom"):
        assert br.BENCHMARKS[bname].execution_mode == "process", bname

    # env_passthrough keeps declared vars while stripping undeclared secrets.
    monkeypatch.setenv("WEBARENA_SITE_URLS", '{"shopping":"http://127.0.0.1:7770"}')
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-not-pass")
    worker_env_map = pool._prepare_worker_env(passthrough=("WEBARENA_SITE_URLS",))
    assert worker_env_map["WEBARENA_SITE_URLS"] == '{"shopping":"http://127.0.0.1:7770"}'
    assert "OPENAI_API_KEY" not in worker_env_map


def test_dataset_stratify_by_unique_groups_and_suite_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`stratify_by` + `unique_groups=True` delivers DE=1.00 balanced strata and `SuiteConfig.resources` resolves cleanly."""
    pairs = []
    for idx in range(24):
        site = ("shopping", "reddit", "gitlab")[idx % 3]
        # 2 items share every group so unique_groups=True must select at most 1 per group.
        grp = f"{site}-g{idx // 6}"
        pairs.append((br.Case(id=f"c-{idx:02d}", payload={"site": site, "q": idx}, group=grp, split="dev"), {"ok": idx}))
    bdir = tmp_path / "strat_bench"
    dataset.write(bdir, "strat_bench", pairs)

    drawn = dataset.cases(bdir, split="dev", limit=6, sample="stratified", seed=7, stratify_by=("site",), unique_groups=True)
    assert len(drawn) == 6
    assert len({c.group for c in drawn}) == 6, "unique_groups=True must enforce DE=1.00 (no duplicate groups)"
    site_counts: dict[str, int] = {}
    for c in drawn:
        site_counts[c.payload["site"]] = site_counts.get(c.payload["site"], 0) + 1
    assert site_counts == {"shopping": 2, "reddit": 2, "gitlab": 2}

    # SuiteConfig round-trip with max_parallel, stratify_by, unique_groups, and resources.
    pool_file = tmp_path / "pool.json"
    pool_file.write_text(json.dumps({"shopping": [{"id": "s0", "base_url": "http://127.0.0.1:17770"}]}), encoding="utf-8")
    cfg = br.SuiteConfig(
        name="strat-suite",
        resources=str(pool_file),
        benchmarks={
            "planted": br.BenchmarkSlice(limit=6, sample="stratified", stratify_by=("site",), unique_groups=True, max_parallel=2),
        },
    )
    saved_yaml = cfg.save(tmp_path / "suite.yaml")
    reloaded = br.SuiteConfig.load(saved_yaml)
    assert reloaded.benchmarks["planted"].max_parallel == 2
    assert reloaded.benchmarks["planted"].stratify_by == ("site",)
    assert reloaded.benchmarks["planted"].unique_groups is True
    (sel,) = reloaded.resolve(br.BENCHMARKS)
    assert sel.max_parallel == 2 and sel.stratify_by == ("site",) and sel.unique_groups is True

    rpool, owned = reloaded.load_resource_pool(base_dir=tmp_path)
    assert rpool is not None and owned is True
    try:
        assert rpool.effective_max_parallel(("shopping",)) == 1
    finally:
        rpool.close()


class _OneStepEnv:
    def reset(self, seed: int) -> Observation:
        return Observation(text=f"seed={seed}", menu=(Choice(id="go", text="Go"),))

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        return Observation(text="done", menu=()), Outcome(done=True, success=True, reward=1.0)


def test_bench_server_consistent_503_on_episode_and_workspace_slot_timeout(tmp_path: Path) -> None:
    """`BenchServer` enforces `slot_acquire_timeout_s` -> HTTP 503 consistently on BOTH episode and workspace endpoints, and wakes `wait_until_complete` immediately."""
    ep_bench = episode.episode_benchmark("ser_ep", area="Sim", make_env=_OneStepEnv, mission="m", dev=(1, 2), heldout=(3,), max_parallel=1)
    ws_bench = br.workspace.benchmark(
        "ser_ws",
        lambda _r: [
            (br.Case("w-0", {"prompt": "fix 0"}, group="w-0", split="dev"), {"ok": True}),
            (br.Case("w-1", {"prompt": "fix 1"}, group="w-1", split="dev"), {"ok": True}),
        ],
        prepare_workspace=lambda _c, root: (root.workspace / "a.txt").write_text("hi", encoding="utf-8") and None,
        verify_workspace=lambda _c, _root, _ch, _out: {"passed": True, "score": 1.0},
        grade_fn=lambda _c, _o, _a: {"resolved": 1.0},
        area="Code",
        max_parallel=1,
    )
    br.ingest(ep_bench, tmp_path)
    br.ingest(ws_bench, tmp_path)
    sel_ep = br.Selection(ep_bench, tmp_path / "ser_ep", tmp_path / "out_ep", split="dev", limit=2)
    sel_ws = br.Selection(ws_bench, tmp_path / "ser_ws", tmp_path / "out_ws", split="dev", limit=2)

    with br.BenchServer([sel_ep, sel_ws], sample_count=0, sim_workers=0, slot_acquire_timeout_s=0.05) as srv:
        live_ep = srv.served["ser_ep"]
        live_ws = srv.served["ser_ws"]

        # 1. Episode 503 when single slot is busy
        code1, pay1 = live_ep.reset_episode("seed-1", sample=False)
        assert code1 == 200
        code2, pay2 = live_ep.reset_episode("seed-2", sample=False)
        assert code2 == 503 and "busy" in pay2["error"]
        assert live_ep.step_episode("seed-1", {"session_id": pay1["session_id"], "choice": "go"}, sample=False)[0] == 200
        assert live_ep.finish_episode("seed-1", {"session_id": pay1["session_id"]}, sample=False)[0] == 200
        # Released slot is immediately available for seed-2
        code3, pay3 = live_ep.reset_episode("seed-2", sample=False)
        assert code3 == 200
        assert live_ep.step_episode("seed-2", {"session_id": pay3["session_id"], "choice": "go"}, sample=False)[0] == 200
        assert live_ep.finish_episode("seed-2", {"session_id": pay3["session_id"]}, sample=False)[0] == 200

        # 2. Workspace 503 when single slot is busy
        wcode1, wpay1 = live_ws.prepare_workspace("w-0")
        assert wcode1 == 200
        wcode2, wpay2 = live_ws.prepare_workspace("w-1")
        assert wcode2 == 503 and "busy" in wpay2["error"]
        assert live_ws.submit_workspace("w-0", {"session_id": wpay1["session_id"]})[0] == 200

        # 3. Condition-based wait_until_complete wakes immediately when final trial submits
        wcode3, wpay3 = live_ws.prepare_workspace("w-1")
        assert wcode3 == 200

        def _finish_soon() -> None:
            time.sleep(0.03)
            live_ws.submit_workspace("w-1", {"session_id": wpay3["session_id"]})

        t = threading.Thread(target=_finish_soon)
        t.start()
        t0 = time.monotonic()
        assert srv.wait_until_complete(timeout=2.0) is True
        dt = time.monotonic() - t0
        t.join()
        assert dt < 0.4, f"wait_until_complete polled slowly ({dt:.2f}s)"


def test_cli_judge_claude_code_shorthand_zero_api_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`benchrunner run --judge claude-code:sonnet:medium` runs end-to-end with ZERO API keys in env."""
    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()
    fake_bin = fake_bin_dir / "claude"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', 'result': json.dumps({'passed': True, 'score': 1.0, 'reason': 'ok'}), 'usage': {'input_tokens': 5, 'output_tokens': 3}}))\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    # Clear all API keys to prove zero API key requirement!
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "BENCHRUNNER_ROLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", f"{fake_bin_dir}:{os.environ.get('PATH', '')}")

    qa = br.declarative.qa_benchmark(
        "syn_cc_judge",
        lambda _r: [
            br.declarative.QAItem(id="q-0", prompt="Say hello.", answer="hello", rubric="Must say hello.", split="dev")
        ],
        grader="rubric_judge",
        area="QA",
    )
    monkeypatch.setitem(br.BENCHMARKS, qa.name, qa)
    br.ingest(qa, tmp_path)

    pool_file = tmp_path / "cli_pool.json"
    pool_file.write_text(json.dumps({"shopping": [{"name": "s0", "url": "http://127.0.0.1:17770"}]}), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    res = CliRunner().invoke(
        app,
        [
            "run",
            qa.name,
            "--solver",
            "uninformed",
            "--judge",
            "claude-code:sonnet:medium",
            "--resource-pool",
            str(pool_file),
            "--tag",
            "cc-test",
            "--out-dir",
            str(runs_dir),
            "--data",
            str(tmp_path),
            "--workers",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    out_dir = runs_dir / "cc-test" / qa.name
    plan_data = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan_data["role_bindings"]["judge"] == "claude-code:sonnet:medium"
    assert (out_dir / "judge_cache.sqlite").is_file()


def test_engine_preflight_fails_fast_and_runtime_unhealthy_isolates_broken_key(tmp_path: Path) -> None:
    """Preflight fails fast BEFORE Trial #1 on missing keys/bad reset/unreachable hosts; mid-run broken keys isolate cleanly."""
    ran: list[str] = []

    def _never_run(case: br.Case) -> SolveResult:
        ran.append(case.id)
        return SolveResult(output={"case": case.id})

    # 1. Partial pool missing required key `gitlab` fails fast in preflight before Trial #1.
    partial_pool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18101", name="shop-0", reset_strategy=resources.ResetStrategy.NOOP),
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18102", name="shop-1", reset_strategy=resources.ResetStrategy.NOOP),
        ],
        probe_fn=lambda _spec, _t: True,
    )
    partial_stream = engine.TrialStream(
        name="wa_partial",
        records_path=tmp_path / "partial_preflight.jsonl",
        work=_never_run,
        jobs=[
            engine.TrialJob(bench="wa_partial", case=br.Case("shop-a", {}), resource_keys=("shopping",)),
            engine.TrialJob(bench="wa_partial", case=br.Case("gitlab-x", {}), resource_keys=("gitlab",)),
        ],
        max_parallel=1,
    )
    with partial_pool, pytest.raises(br.Misconfigured, match="missing required replica key\\(s\\): gitlab"):
        engine.run_trials([partial_stream], workers=4, resource_pool=partial_pool)
    assert ran == []

    # 2. Missing reset strategy or unreachable replica fails fast in preflight before Trial #1.
    bad_reset_pool = resources.ReplicaPool(
        [resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18101", name="shop-0")],
        probe_fn=lambda _spec, _t: True,
    )
    with bad_reset_pool, pytest.raises(br.Misconfigured, match="reset_strategy='none'"):
        engine.run_trials(
            [
                engine.TrialStream(
                    name="wa_no_reset",
                    records_path=tmp_path / "no_reset.jsonl",
                    work=_never_run,
                    jobs=[engine.TrialJob(bench="wa_no_reset", case=br.Case("shop-a", {}), resource_keys=("shopping",))],
                    max_parallel=1,
                )
            ],
            workers=2,
            resource_pool=bad_reset_pool,
        )
    assert ran == []

    # 3. Runtime resilience: if `gitlab` fails reset permanently mid-run, remaining `gitlab` jobs fail UNANSWERED while `shopping` stays parallel!
    both_entered = threading.Barrier(2, timeout=2.0)

    def _reset_fn(spec: resources.ReplicaSpec) -> bool:
        return spec.key != "gitlab"

    live_pool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18101", name="shop-0"),
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18102", name="shop-1"),
            resources.ReplicaSpec(key="gitlab", url="http://127.0.0.1:18103", name="git-0"),
        ],
        reset_fn=_reset_fn,
        probe_fn=lambda _spec, _t: True,
        retry_unhealthy_after_s=0.0,
    )

    def _work(case: br.Case) -> SolveResult:
        ctx = br.current_trial_context()
        lease = ctx.lease if ctx is not None else None
        assert lease is not None
        if case.id == "gitlab-1":
            raise Unavailable("gitlab crashed")
        both_entered.wait()
        return SolveResult(output={"case": case.id})

    rec_path = tmp_path / "runtime_unhealthy.jsonl"
    stream = engine.TrialStream(
        name="wa_live",
        records_path=rec_path,
        work=_work,
        jobs=[
            engine.TrialJob(bench="wa_live", case=br.Case("gitlab-1", {}), resource_keys=("gitlab",)),
            engine.TrialJob(bench="wa_live", case=br.Case("gitlab-2", {}), resource_keys=("gitlab",)),
            engine.TrialJob(bench="wa_live", case=br.Case("shop-a", {}), resource_keys=("shopping",)),
            engine.TrialJob(bench="wa_live", case=br.Case("shop-b", {}), resource_keys=("shopping",)),
        ],
        max_parallel=1,
    )
    with live_pool:
        tallies = engine.run_trials([stream], workers=4, resource_pool=live_pool)
    assert tallies["wa_live"].ended[Status.ANSWERED] == 2
    assert tallies["wa_live"].ended[Status.UNANSWERED] == 2
    saved = {r.case: r for r in br.runner.load_all(rec_path)}
    assert saved["shop-a"].status is Status.ANSWERED and saved["shop-b"].status is Status.ANSWERED
    assert saved["gitlab-2"].status is Status.UNANSWERED and "no healthy replicas available" in saved["gitlab-2"].error


def test_engine_dirty_on_abnormal_exit_truncated_unanswered_timeout_and_abort(tmp_path: Path) -> None:
    """`TRUNCATED`, `UNANSWERED`, wall timeout, and abort during drain MUST mark all leased ReplicaPool keys dirty."""
    reset_log: list[str] = []
    reset_lock = threading.Lock()
    abort_entered = threading.Event()

    def _record_reset(spec: resources.ReplicaSpec) -> bool:
        with reset_lock:
            reset_log.append(spec.name)
        return True

    rpool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(key="shop", url="http://127.0.0.1:18201", name="shop-0"),
            resources.ReplicaSpec(key="reddit", url="http://127.0.0.1:18202", name="red-0"),
        ],
        reset_fn=_record_reset,
        probe_fn=lambda _spec, _t: True,
    )

    def _work(case: br.Case) -> SolveResult:
        if case.id == "clean":
            return SolveResult(output={"ok": True})
        if case.id == "unanswered":
            raise Unavailable("transient error")
        if case.id == "truncated":
            raise br.Truncated("context cap")
        if case.id == "timeout":
            ctx = engine.current_trial_context()
            assert ctx is not None
            ctx.cancel.wait(timeout=2.0)
            return SolveResult(output={"ok": False})
        if case.id == "in_hand":
            abort_entered.set()
            assert engine.current_trial_context().cancel.wait(timeout=2.0)
            return SolveResult(output={"ok": False})
        if case.id == "trigger_abort":
            assert abort_entered.wait(timeout=2.0)
            raise br.Misconfigured("fatal abort")
        return SolveResult(output={"ok": True})

    with rpool:
        # 1. Clean ANSWERED does NOT trigger reset.
        s_clean = engine.TrialStream(
            name="clean_b",
            records_path=tmp_path / "clean.jsonl",
            work=_work,
            jobs=[engine.TrialJob(bench="clean_b", case=br.Case("clean", {}), resource_keys=("shop", "reddit"))],
        )
        assert engine.run_trials([s_clean], workers=2, resource_pool=rpool)["clean_b"].ended[Status.ANSWERED] == 1
        assert reset_log == [] and rpool.clean_reuse_count == 2

        # 2. UNANSWERED, TRUNCATED, and wall_timeout_s each mark ALL leased keys dirty.
        for cid, wto, expected_status in (
            ("unanswered", None, Status.UNANSWERED),
            ("truncated", None, Status.TRUNCATED),
            ("timeout", 0.06, Status.TRUNCATED),
        ):
            before = len(reset_log)
            st = engine.TrialStream(
                name=f"b_{cid}",
                records_path=tmp_path / f"{cid}.jsonl",
                work=_work,
                jobs=[engine.TrialJob(bench=f"b_{cid}", case=br.Case(cid, {}), wall_timeout_s=wto, resource_keys=("shop", "reddit"))],
            )
            res = engine.run_trials([st], workers=2, resource_pool=rpool)[f"b_{cid}"]
            assert res.ended[expected_status] == 1
            # Wait for both background resets to finish by re-acquiring both keys.
            with rpool.acquire(["shop", "reddit"], timeout_s=2.0):
                pass
            with reset_lock:
                added = sorted(reset_log[before:])
            assert added == ["red-0", "shop-0"], f"{cid} did not dirty all leased keys: {added}"

        # 3. A stop waits for the trial in hand, saves it, and marks its leased keys dirty.
        before = len(reset_log)
        s_in_hand = engine.TrialStream(
            name="b_in_hand",
            records_path=tmp_path / "in_hand.jsonl",
            work=_work,
            jobs=[engine.TrialJob(bench="b_in_hand", case=br.Case("in_hand", {}), resource_keys=("shop", "reddit"))],
        )
        s_abort = engine.TrialStream(
            name="b_abort",
            records_path=tmp_path / "abort.jsonl",
            work=_work,
            jobs=[engine.TrialJob(bench="b_abort", case=br.Case("trigger_abort", {}))],
        )
        with pytest.raises(br.Stopped, match="fatal abort"):
            engine.run_trials([s_in_hand, s_abort], workers=2, resource_pool=rpool)
        assert [rec.status for rec in br.runner.load_all(tmp_path / "in_hand.jsonl")] == [Status.ANSWERED]
        with rpool.acquire(["shop", "reddit"], timeout_s=2.0):
            pass
        with reset_lock:
            added = sorted(reset_log[before:])
        assert added == ["red-0", "shop-0"]


def test_bench_server_unified_leasing_preflight_and_dirty_on_abnormal_exit(tmp_path: Path) -> None:
    """`BenchServer` shares `LeasePolicy`/`TrialLeaseManager`, runs `preflight()`, and marks dirty on abnormal HTTP episode exits."""
    resets: list[str] = []
    reset_lock = threading.Lock()
    fail_next_reset = {"flag": False}

    class _PooledEnv:
        def __init__(self) -> None:
            ctx = br.current_trial_context()
            self._step = 0
            self._lease = ctx.lease if ctx is not None else None

        def reset(self, seed: int) -> Observation:
            if fail_next_reset["flag"]:
                fail_next_reset["flag"] = False
                raise RuntimeError("env reset crashed")
            self._step = 0
            url = self._lease.urls.get("shopping", "") if self._lease else ""
            return Observation(text=f"seed={seed} url={url}", menu=(Choice(id="go", text="Go"),))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            self._step += 1
            done = self._step >= 2
            return Observation(text=f"step={self._step}", menu=() if done else (Choice(id="go", text="Go"),)), Outcome(done=done, success=done, reward=1.0 if done else None)

    bench = episode.episode_benchmark(
        "srv_pooled",
        area="Web",
        make_env=_PooledEnv,
        mission="m",
        dev=(1, 2, 3, 4),
        heldout=(5,),
        max_parallel=1,
    )
    import dataclasses

    bench = dataclasses.replace(bench, resource_keys=lambda case: ("gitlab",) if case.id == "seed-4" else ("shopping",))
    br.ingest(bench, tmp_path)

    # 1. Partial-pool bug fixed: BenchServer detects uses_replica_pool=True and fails fast in preflight on missing `gitlab`.
    partial_pool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18301", name="shop-0", reset_strategy=resources.ResetStrategy.NOOP),
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18302", name="shop-1", reset_strategy=resources.ResetStrategy.NOOP),
        ],
        probe_fn=lambda _spec, _t: True,
    )
    sel_all4 = br.Selection(bench, tmp_path / "srv_pooled", tmp_path / "out_fail", split="dev", limit=4)
    with partial_pool, pytest.raises(br.Misconfigured, match="missing required replica key\\(s\\): gitlab"):
        br.BenchServer([sel_all4], sample_count=0, sim_workers=0, resource_pool=partial_pool)

    # 2. Healthy 2-replica pool overrides benchmark max_parallel=1, runs 2 concurrent sessions, and marks dirty on abnormal exits.
    def _rec_reset(spec: resources.ReplicaSpec) -> bool:
        with reset_lock:
            resets.append(spec.name)
        return True

    rpool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18301", name="shop-0"),
            resources.ReplicaSpec(key="shopping", url="http://127.0.0.1:18302", name="shop-1"),
        ],
        reset_fn=_rec_reset,
        probe_fn=lambda _spec, _t: True,
    )
    def _wait_all_available(pool_obj: resources.ReplicaPool, key: str) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if all(st is resources.ResourceState.AVAILABLE for st in pool_obj.slot_states(key).values()):
                return
            time.sleep(0.005)
        raise AssertionError(f"replicas for {key!r} did not return AVAILABLE: {pool_obj.slot_states(key)}")

    sel3 = br.Selection(bench, tmp_path / "srv_pooled", tmp_path / "out_ok", split="dev", ids=("seed-1", "seed-2", "seed-3"))
    with rpool:
        with br.BenchServer([sel3], sample_count=0, sim_workers=0, resource_pool=rpool, slot_acquire_timeout_s=0.05) as srv:
            live = srv.served["srv_pooled"]
            assert live.info()["max_parallel"] == 2

            # (a) Reset failure marks leased replica dirty.
            fail_next_reset["flag"] = True
            with pytest.raises(RuntimeError, match="env reset crashed"):
                live.reset_episode("seed-1", sample=False)
            _wait_all_available(rpool, "shopping")
            assert len(resets) == 1

            # (b) Two concurrent sessions run on distinct replicas; clean completion does not reset, TRUNCATED does.
            c1, p1 = live.reset_episode("seed-1", sample=False)
            c2, p2 = live.reset_episode("seed-2", sample=False)
            assert c1 == 200 and c2 == 200
            assert p1["observation"]["text"] != p2["observation"]["text"]
            # Third concurrent session gets 503 because both replicas are leased.
            c3_busy, _ = live.reset_episode("seed-3", sample=False)
            assert c3_busy == 503

            # seed-1 completes cleanly -> clean reuse (no reset).
            assert live.step_episode("seed-1", {"session_id": p1["session_id"], "choice": "go"}, sample=False)[0] == 200
            assert live.step_episode("seed-1", {"session_id": p1["session_id"], "choice": "go"}, sample=False)[0] == 200
            assert live.finish_episode("seed-1", {"session_id": p1["session_id"]}, sample=False)[0] == 200
            assert len(resets) == 1 and rpool.clean_reuse_count >= 1

            # seed-2 finishes abnormally with status=truncated before done -> marks replica dirty!
            assert live.finish_episode("seed-2", {"session_id": p2["session_id"], "status": "truncated"}, sample=False)[0] == 200
            _wait_all_available(rpool, "shopping")
            assert len(resets) == 2

            # (c) seed-3 opened and abandoned on server stop -> flush_open_sessions marks replica dirty!
            c3_ok, _ = live.reset_episode("seed-3", sample=False)
            assert c3_ok == 200
        # After server exit, abandoned seed-3 triggered dirty reset.
        _wait_all_available(rpool, "shopping")
        assert len(resets) == 3


def test_plan_playability_disclosures_check_detail_and_check_resource_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_plan` records unplayable cases without opening `key.jsonl` or dropping coordinates; `cmd_run` & `cmd_check` surface them."""
    import dataclasses
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    # 1. Case-only measurable_here (like llm_pysc2): plan discloses unplayable without reading key.jsonl or dropping coordinates.
    gen_bench = br.generate.benchmark(
        "play_bench",
        lambda _raw: [
            br.generate.pair("smac_0", "win", "ok"),
            br.generate.pair("pvz_1", "win", "ok"),
            br.generate.pair("pvz_2", "win", "ok"),
        ],
        grade_fn=lambda _c, out, ans: {"exact": float(str((out or {}).get("text") or "") == ans)},
        metric="exact",
        scale=br.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
    )
    play_bench = dataclasses.replace(
        gen_bench,
        measurable_here=lambda case, _ans: not case.id.startswith("pvz_"),
        resource_keys=lambda _case: ("shopping",),
    )
    br.ingest(play_bench, tmp_path)
    bdir = tmp_path / play_bench.name

    # Prove build_plan NEVER opens key.jsonl!
    orig_key = dataset.key
    monkeypatch.setattr(dataset, "key", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("build_plan must not read key.jsonl")))
    sel = br.Selection(play_bench, bdir, tmp_path / "out_play", split=None, limit=0)
    frozen = br.build_plan([sel], solver_name="test-solver")
    assert {c.case_id for c in frozen.coordinates} == {"smac_0", "pvz_1", "pvz_2"}
    assert set(frozen.unplayable["play_bench"]) == {"pvz_1", "pvz_2"}
    assert any("play_bench: 2/3 case(s) unplayable on this host (" in d for d in frozen.disclosures)

    # verify_matches passes for identical unplayable and detects drift when playability changes.
    frozen.verify_matches(frozen)
    changed = frozen.model_copy(update={"unplayable": {"play_bench": ("pvz_1",)}})
    with pytest.raises(br.plan.Mismatch, match="unplayable cases differ"):
        frozen.verify_matches(changed)

    # 2. Answer-dependent measurable_here (like ds1000/bigcodebench) is skipped cleanly in build_plan.
    ans_bench = dataclasses.replace(gen_bench, name="ans_bench", measurable_here=lambda _c, ans: bool(ans["needed"]))
    br.ingest(ans_bench, tmp_path)
    ans_sel = br.Selection(ans_bench, tmp_path / "ans_bench", tmp_path / "out_ans", split=None, limit=0)
    ans_plan = br.build_plan([ans_sel], solver_name="test-solver")
    assert ans_plan.unplayable == {} and ans_plan.disclosures == ()
    monkeypatch.setattr(dataset, "key", orig_key)

    # 3. `benchmark.check()` populates Check.detail and `benchrunner check` displays it + supports `--resource-pool`.
    checks = {c.impostor: c for c in br.check(play_bench, bdir, tmp_path / "chk", workers=2)}
    um = checks["unmeasurable_here"]
    assert um.passed is True and um.expected == 2.0 and um.got == 2.0
    assert "1/3 playable; 2 unplayable:" in um.detail and "pvz_1" in um.detail and "pvz_2" in um.detail

    monkeypatch.setitem(br.BENCHMARKS, play_bench.name, play_bench)
    cli = CliRunner()

    # `benchrunner run` prints upfront disclosure before Trial #1.
    r_run = cli.invoke(
        app,
        [
            "run",
            play_bench.name,
            "--solver",
            "uninformed",
            "--split",
            "all",
            "--limit",
            "0",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--tag",
            "disc",
            "--workers",
            "1",
        ],
    )
    assert r_run.exit_code == 0, r_run.output
    assert "disclosure: play_bench: 2/3 case(s) unplayable on this host (" in r_run.output

    # `benchrunner check` prints detail and enforces `--resource-pool` preflight!
    bad_pool_file = tmp_path / "bad_pool.json"
    bad_pool_file.write_text(json.dumps({"replicas": [{"key": "other", "url": "http://127.0.0.1:1", "reset_strategy": "noop"}]}), encoding="utf-8")
    r_chk_fail = cli.invoke(app, ["check", play_bench.name, "--data", str(tmp_path), "--resource-pool", str(bad_pool_file)])
    assert r_chk_fail.exit_code == 1
    assert "missing required replica key(s): shopping" in r_chk_fail.output

    class _OkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        good_pool_file = tmp_path / "good_pool.json"
        good_pool_file.write_text(
            json.dumps({"replicas": [{"key": "shopping", "url": f"http://127.0.0.1:{port}", "reset_strategy": "noop"}]}),
            encoding="utf-8",
        )
        r_chk_ok = cli.invoke(app, ["check", play_bench.name, "--data", str(tmp_path), "--resource-pool", str(good_pool_file)])
        assert r_chk_ok.exit_code == 0, r_chk_ok.output
        assert "OK   resource_pool preflight" in r_chk_ok.output
        assert "1/3 playable; 2 unplayable:" in r_chk_ok.output
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)
