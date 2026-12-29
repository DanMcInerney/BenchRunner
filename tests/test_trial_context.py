"""Tests for single-ContextVar `TrialContext`, explicit env/pool propagation, lease isolation, and `EpisodePhase`."""

from __future__ import annotations

import ast
import dataclasses
import os
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import benchrunner as br
from benchrunner import dataset, engine, episode, parallelism, pool, resources, roles, runner
from benchrunner.envs import online_mind2web as om2w_env
from benchrunner.envs import visualwebarena as vwa_env
from benchrunner.envs import webarena_verified as wav_env
from benchrunner.sets import online_mind2web as om2w_set
from benchrunner.sets import visualwebarena as vwa_set
from benchrunner.sets import webarena_verified as wav_set
from benchrunner.types import Choice, FunctionSolver, Observation, Outcome, SolveResult, Status, Truncated, Unavailable

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "benchrunner"


# -- Top-level picklable test fixtures for `SimPool` worker process tests ------------------


class _WorkerCtxEchoEnv:
    """Picklable env capturing explicit `TrialContext` passed inside a `SimPool` worker."""

    def __init__(self, ctx: br.TrialContext) -> None:
        self._init_ctx = ctx
        self._seen: dict[str, Any] = {}

    def reset(self, seed: int) -> Observation:
        active = br.current_trial_context()
        self._seen = {
            "pid": os.getpid(),
            "seed": seed,
            "init_data_dir": str(self._init_ctx.data_dir),
            "init_repeat": self._init_ctx.repeat,
            "active_data_dir": str(active.data_dir) if active is not None else None,
            "active_repeat": active.repeat if active is not None else None,
            "default_data_dir": str(dataset.default_data_dir()),
            "same_ctx_on_open": active is self._init_ctx,
        }
        return Observation(text="ready", menu=(Choice(id="go", text="Go"),), data=dict(self._seen))

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        active = br.current_trial_context()
        step_info = {
            "step_data_dir": str(active.data_dir) if active is not None else None,
            "step_repeat": active.repeat if active is not None else None,
            "choice": choice,
        }
        self._seen.update(step_info)
        return Observation(text="done", menu=(), data=step_info), Outcome(done=True, success=True, reward=1.0)

    def metrics(self) -> dict[str, Any]:
        return dict(self._seen)


def _make_worker_ctx_echo_env() -> _WorkerCtxEchoEnv:
    ctx = br.current_trial_context()
    assert ctx is not None
    return _WorkerCtxEchoEnv(ctx)


def _worker_baseline_work(case: br.Case) -> SolveResult:
    ctx = br.current_trial_context()
    return SolveResult(
        output={
            "case": case.id,
            "data_dir": str(ctx.data_dir) if ctx is not None else None,
            "repeat": ctx.repeat if ctx is not None else None,
            "default_data_dir": str(dataset.default_data_dir()),
        }
    )


class _FakeLease:
    def __init__(self, urls: dict[str, str]) -> None:
        self.urls = dict(urls)
        self.dirty: list[str] = []

    def mark_dirty(self, *keys: str) -> None:
        self.dirty.extend(keys)


# -- 1. AST / structural invariant: strictly ONE ContextVar across src/benchrunner ---------


def test_single_contextvar_invariant_and_removed_legacy_globals() -> None:
    """Exactly ONE `ContextVar` exists across all of `src/benchrunner/` (in `context.py`) and all 6 old globals are gone."""
    calls: list[tuple[Path, int]] = []
    for py_path in sorted(_SRC_ROOT.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        if "ContextVar" not in src:
            continue
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                is_cv = (isinstance(fn, ast.Name) and fn.id == "ContextVar") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "ContextVar"
                )
                if is_cv:
                    calls.append((py_path.relative_to(_SRC_ROOT), node.lineno))

    assert len(calls) == 1, f"expected exactly 1 ContextVar in src/benchrunner/, found: {calls}"
    assert calls[0][0] == Path("context.py")

    # All 6 legacy ambient ContextVar globals / shims must be deleted.
    assert not hasattr(dataset, "_ACTIVE_DATA_DIR")
    assert not hasattr(roles, "_ACTIVE_SCOPE")
    assert not hasattr(parallelism, "current_trial")
    assert not hasattr(runner, "_ACTIVE_REPEAT")
    assert not hasattr(runner, "current_repeat")
    assert not hasattr(engine, "_ACTIVE_TRIAL_CTX")
    assert not hasattr(engine, "_ACTIVE_LEASE")
    assert not hasattr(engine, "current_resource_lease")
    assert not hasattr(engine, "using_resource_lease")
    assert not hasattr(br, "current_resource_lease")
    assert not hasattr(br, "using_resource_lease")

    # Public exports in top-level `benchrunner`.
    for sym in (
        "TrialContext",
        "current_trial_context",
        "using_trial_context",
        "instantiate_env",
        "EpisodePhase",
        "TrialPhase",
        "ContainerState",
        "DockerContainer",
        "docker_cmd",
        "docker_host_env",
        "free_tcp_port",
        "artifacts",
    ):
        assert hasattr(br, sym), f"missing benchrunner.{sym}"


# -- 2. TrialContext immutability, lifecycle methods, composition & thread isolation -------


def test_trial_context_immutability_methods_and_thread_isolation(tmp_path: Path) -> None:
    """`TrialContext` is frozen, composes cleanly with `using_data_dir`/`using_role_clients`, and never leaks across threads."""
    cancel = threading.Event()
    scope_cancel = threading.Event()
    scope = parallelism.TrialScope(scope_cancel)
    lease = _FakeLease({"shopping": "http://10.0.0.1:7770"})
    base = br.TrialContext(
        data_dir=tmp_path / "root_a",
        repeat=2,
        cancel=cancel,
        deadline=time.monotonic() + 5.0,
        lease=lease,
        trial_scope=scope,
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        base.repeat = 99  # type: ignore[misc]

    updated = base.with_updates(repeat=5, data_dir=tmp_path / "root_b")
    assert base.repeat == 2 and base.data_dir == tmp_path / "root_a"
    assert updated.repeat == 5 and updated.data_dir == tmp_path / "root_b"
    assert updated.lease is lease

    assert not base.expired()
    rem = base.remaining_s()
    assert rem is not None and 0.0 < rem <= 5.0
    expired_ctx = base.with_updates(deadline=time.monotonic() - 0.1)
    assert expired_ctx.expired() and expired_ctx.remaining_s() == 0.0

    # `cancelled()` checks BOTH `ctx.cancel` and `ctx.trial_scope.cancel`.
    assert not base.cancelled() and not base.is_cancelled
    assert base.cancel_event is cancel
    scope_cancel.set()
    assert base.cancelled() and base.is_cancelled
    scope_cancel.clear()
    assert not base.cancelled()
    cancel.set()
    assert base.cancelled()

    # Composition: `using_data_dir` + `using_role_clients` + `using_trial_context` share ONE TrialContext.
    assert br.current_trial_context() is None
    stub_client = SimpleNamespace(model_id="judge-test")
    with dataset.using_data_dir(tmp_path / "d1"):
        assert dataset.default_data_dir() == tmp_path / "d1"
        with roles.using_role_clients({"judge": stub_client}):  # type: ignore[dict-item]
            active = br.current_trial_context()
            assert active is not None
            assert active.data_dir == tmp_path / "d1"
            assert roles.role_client("judge") is stub_client
            with br.using_trial_context(repeat=4):
                inner = br.current_trial_context()
                assert inner is not None
                assert inner.repeat == 4 and inner.data_dir == tmp_path / "d1"
                assert roles.role_client("judge") is stub_client
            # Explicit None clears active context cleanly inside nested block.
            with br.using_trial_context(None):
                assert br.current_trial_context() is None
                assert dict(roles.current_role_clients()) == {}
        assert dict(roles.current_role_clients()) == {}
        assert dataset.default_data_dir() == tmp_path / "d1"
    assert br.current_trial_context() is None

    # Concurrent threads have strictly isolated TrialContexts with zero leakage.
    barrier = threading.Barrier(3, timeout=2.0)
    observed: dict[str, Any] = {}

    def _worker(tag: str, ddir: Path, rep: int, url: str) -> None:
        ev = threading.Event()
        ctx = br.TrialContext(data_dir=ddir, repeat=rep, cancel=ev, lease=_FakeLease({"site": url}))
        with br.using_trial_context(ctx):
            barrier.wait()
            cur = br.current_trial_context()
            assert cur is ctx
            observed[tag] = (dataset.default_data_dir(), cur.repeat, cur.lease.urls["site"])  # type: ignore[union-attr]
        assert br.current_trial_context() is None

    def _clean_observer() -> None:
        barrier.wait()
        observed["clean"] = br.current_trial_context()

    threads = [
        threading.Thread(target=_worker, args=("t1", tmp_path / "t1", 1, "http://10.0.0.1:1")),
        threading.Thread(target=_worker, args=("t2", tmp_path / "t2", 2, "http://10.0.0.2:2")),
        threading.Thread(target=_clean_observer),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)
        assert not t.is_alive()

    assert observed["t1"] == (tmp_path / "t1", 1, "http://10.0.0.1:1")
    assert observed["t2"] == (tmp_path / "t2", 2, "http://10.0.0.2:2")
    assert observed["clean"] is None


# -- 4. Explicit `TrialContext` through `engine.run_trials` and `BenchServer` --------------


def test_explicit_trial_context_in_engine_and_bench_server(tmp_path: Path) -> None:
    """Environment construction sees `TrialContext` with `data_dir`, `repeat`, and `lease` in both engine and `BenchServer`."""
    seen_engine: list[dict[str, Any]] = []
    seen_server: list[dict[str, Any]] = []

    class _RecordingEnv:
        def __init__(self, sink: list[dict[str, Any]]) -> None:
            ctx = br.current_trial_context()
            assert ctx is not None
            self._ctx = ctx
            sink.append(
                {
                    "data_dir": ctx.data_dir,
                    "repeat": ctx.repeat,
                    "shop_url": ctx.lease.urls.get("shopping") if ctx.lease is not None else None,
                    "has_cancel": ctx.cancel is not None,
                }
            )

        def reset(self, seed: int) -> Observation:
            url = self._ctx.lease.urls.get("shopping", "") if self._ctx.lease else ""
            return Observation(
                text=f"seed={seed} rep={self._ctx.repeat} url={url}",
                menu=(Choice(id="finish", text="Finish"),),
            )

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            return Observation(text="done", menu=()), Outcome(done=True, success=True, reward=1.0)

    rpool = resources.ReplicaPool(
        [
            resources.ReplicaSpec(
                key="shopping",
                url="http://127.0.0.1:19770",
                name="shop-0",
                reset_strategy=resources.ResetStrategy.NOOP,
            )
        ],
        probe_fn=lambda _spec, _t: True,
    )

    bench_eng = dataclasses.replace(
        episode.episode_benchmark(
            "ctx_eng",
            area="Web",
            make_env=lambda: _RecordingEnv(seen_engine),
            mission="m",
            dev=(1,),
            heldout=(2,),
            max_parallel=1,
            execution_mode="inproc",
        ),
        resource_keys=lambda _c: ("shopping",),
    )
    br.ingest(bench_eng, tmp_path)

    solver = FunctionSolver(
        name="one-step",
        episode_fn=lambda case, trial, _m, _q, _t: (
            trial.reset(int(case.payload["seed"])),
            trial.step("finish"),
            SolveResult(output={}),
        )[-1],
    )

    sel_eng = br.Selection(bench_eng, tmp_path / "ctx_eng", tmp_path / "out_eng", split="dev", repeats=2)
    with rpool:
        tallies = br.run_portfolio([sel_eng], solver, workers=2, resource_pool=rpool)
        assert tallies["ctx_eng"].ended[Status.ANSWERED] == 2
        assert len(seen_engine) == 2
        assert {row["repeat"] for row in seen_engine} == {0, 1}
        assert all(row["data_dir"] == tmp_path for row in seen_engine)
        assert all(row["shop_url"] == "http://127.0.0.1:19770" for row in seen_engine)
        assert all(row["has_cancel"] is True for row in seen_engine)

        # Now verify BenchServer passes explicit TrialContext (data_dir, repeat, lease) too.
        bench_srv = dataclasses.replace(
            episode.episode_benchmark(
                "ctx_srv",
                area="Web",
                make_env=lambda: _RecordingEnv(seen_server),
                mission="m",
                dev=(1,),
                heldout=(2,),
                max_parallel=1,
                execution_mode="inproc",
            ),
            resource_keys=lambda _c: ("shopping",),
        )
        br.ingest(bench_srv, tmp_path)
        sel_srv = br.Selection(bench_srv, tmp_path / "ctx_srv", tmp_path / "out_srv", split="dev", repeats=2)
        with br.BenchServer([sel_srv], sample_count=0, sim_workers=0, resource_pool=rpool) as srv:
            base_url = srv.benchmark_url("ctx_srv")
            for rep in (0, 1):
                r_reset = httpx.post(f"{base_url}/trials/seed-1/reset", json={"repeat": rep}, timeout=5.0)
                assert r_reset.status_code == 200
                body = r_reset.json()
                assert f"rep={rep} url=http://127.0.0.1:19770" in body["observation"]["text"]
                r_step = httpx.post(
                    f"{base_url}/trials/seed-1/step",
                    json={"session_id": body["session_id"], "choice": "finish", "finalize": True},
                    timeout=5.0,
                )
                assert r_step.status_code == 200 and r_step.json()["finalized"] is True

    assert len(seen_server) == 2
    assert [row["repeat"] for row in seen_server] == [0, 1]
    assert all(row["data_dir"] == tmp_path.resolve() for row in seen_server)
    assert all(row["shop_url"] == "http://127.0.0.1:19770" for row in seen_server)


# -- 5. `SimPool` worker process explicit `TrialContext` without cross-trial leakage -------


def test_sim_pool_passes_explicit_trial_context_without_cross_trial_leakage(tmp_path: Path) -> None:
    """`SimPool` constructs a fresh explicit `TrialContext(data_dir, repeat)` per worker op with zero stale state leakage."""
    root_a = (tmp_path / "data_a").resolve()
    root_b = (tmp_path / "data_b").resolve()
    root_a.mkdir()
    root_b.mkdir()

    bench = episode.episode_benchmark(
        "ctx_pool_test",
        area="Control",
        make_env=_make_worker_ctx_echo_env,
        mission="m",
        dev=(1, 2),
        heldout=(3,),
        execution_mode="process",
    )
    bench = dataclasses.replace(bench, baselines={"probe": _worker_baseline_work})

    # Force max_workers=1 so Trial 2 reuses the exact same worker process as Trial 1.
    with pool.SimPool(max_workers=1) as sp:
        env1 = sp.open_env(bench, root_a, repeat=0)
        assert env1 is not None
        try:
            obs1 = env1.reset(1)
            assert obs1.data["init_data_dir"] == str(root_a)
            assert obs1.data["init_repeat"] == 0
            assert obs1.data["active_data_dir"] == str(root_a)
            assert obs1.data["active_repeat"] == 0
            assert obs1.data["default_data_dir"] == str(root_a)
            assert obs1.data["same_ctx_on_open"] is True
            step_obs1, out1 = env1.step("go")
            assert out1.done and step_obs1.data["step_data_dir"] == str(root_a) and step_obs1.data["step_repeat"] == 0
        finally:
            env1.close()

        env2 = sp.open_env(bench, root_b, repeat=3)
        assert env2 is not None
        try:
            obs2 = env2.reset(2)
            assert obs2.data["init_data_dir"] == str(root_b)
            assert obs2.data["init_repeat"] == 3
            assert obs2.data["active_data_dir"] == str(root_b)
            assert obs2.data["active_repeat"] == 3
            assert obs2.data["default_data_dir"] == str(root_b)
            assert obs2.data["same_ctx_on_open"] is True
            assert obs2.data["pid"] == obs1.data["pid"], "expected worker reuse across sequential trials"
            step_obs2, out2 = env2.step("go")
            assert out2.done and step_obs2.data["step_data_dir"] == str(root_b) and step_obs2.data["step_repeat"] == 3
        finally:
            env2.close()

        # Baseline execution inside the same reused worker also receives fresh data_dir + repeat.
        bspec = pool.resolve_baseline_spec(bench, "probe")
        assert bspec is not None
        res_a = sp.run_baseline(bspec, root_a, br.Case("c-a", {"seed": 1}), repeat=1)
        res_b = sp.run_baseline(bspec, root_b, br.Case("c-b", {"seed": 2}), repeat=4)
        assert res_a.output == {"case": "c-a", "data_dir": str(root_a), "repeat": 1, "default_data_dir": str(root_a)}
        assert res_b.output == {"case": "c-b", "data_dir": str(root_b), "repeat": 4, "default_data_dir": str(root_b)}


# -- 6. No silent localhost fallback in WebArena-Verified & VisualWebArena -----------------


def test_webarena_and_vwa_refuse_silent_localhost_fallback_when_lease_misses_site(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a `ResourceLease` is active, missing site keys MUST raise `Unavailable` rather than falling back to localhost."""

    def _forbid_network(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("network/localhost fallback must never occur")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    # 1. WebArenaVerifiedEnv: partial lease missing `reddit` referenced in start_urls.
    wa_task = wav_env.TaskRow(
        task_id=42,
        intent_template_id=1,
        sites=("shopping",),
        start_urls=("__SHOPPING__/cart", "__REDDIT__/f/test"),
        intent="Cross-site task",
        is_hard=False,
        revision=1,
        evaluators=("AgentResponseEvaluator",),
    )
    wa_partial = wav_env.WebArenaVerifiedEnv(
        tasks={42: wa_task},
        lease=_FakeLease({"shopping": "http://10.9.0.1:17770"}),
        backend_factory=lambda: pytest.fail("browser must not start when lease is missing a required site"),
    )
    with pytest.raises(Unavailable, match=r"missing required site key\(s\): reddit"):
        wa_partial.reset(42)

    # Empty lease MUST NOT silently fall through to DEFAULT_SITE_URLS (http://localhost:7770).
    wa_empty = wav_env.WebArenaVerifiedEnv(
        tasks={42: wa_task},
        lease=_FakeLease({}),
        backend_factory=lambda: pytest.fail("browser must not start on empty lease"),
    )
    assert wa_empty._urls() == {}
    with pytest.raises(Unavailable, match=r"missing required site key\(s\): reddit, shopping"):
        wa_empty.reset(42)

    # Explicit `site_urls` may supply an override for a non-leased key without hitting localhost defaults.
    started_urls: list[str] = []

    class _FakeBackend:
        def start(self, url: str, **_kw: Any) -> dict[str, Any]:
            started_urls.append(url)
            return {"url": url, "title": "ok", "text": "body"}

        def close(self) -> None:
            return None

    wa_mixed = wav_env.WebArenaVerifiedEnv(
        tasks={42: wa_task},
        lease=_FakeLease({"shopping": "http://10.9.0.1:17770"}),
        site_urls={"reddit": "http://10.9.0.2:19999"},
        backend_factory=_FakeBackend,
    )
    obs = wa_mixed.reset(42)
    assert obs.data["start_urls"] == ["http://10.9.0.1:17770/cart", "http://10.9.0.2:19999/f/test"]
    assert all("localhost" not in u for u in obs.data["start_urls"])
    wa_mixed.close()

    # 2. VisualWebArenaEnv: partial lease missing `reddit` from cross-site `|AND|` start_url (classifieds-231 pattern).
    vwa_task = vwa_env.TaskRow(
        seed=231,
        suite="classifieds",
        task_id=231,
        intent_template_id=10,
        sites=("classifieds",),
        start_url="__REDDIT__/f/Maine/99914 |AND| __CLASSIFIEDS__",
        intent="Cross-site VWA task",
        input_images=(),
        require_login=False,
        require_reset=False,
        overall_difficulty="medium",
        visual_difficulty="easy",
        reasoning_difficulty="medium",
        eval_spec={"eval_types": ["string_match"], "reference_answers": {"exact_match": "ok"}},
    )
    vwa_partial = vwa_env.VisualWebArenaEnv(
        tasks={231: vwa_task},
        lease=_FakeLease({"classifieds": "http://10.9.0.1:19980"}),
        backend_factory=lambda: pytest.fail("browser must not start when lease is missing reddit"),
    )
    with pytest.raises(Unavailable, match=r"missing required site key\(s\): reddit"):
        vwa_partial.reset(231)

    vwa_empty = vwa_env.VisualWebArenaEnv(
        tasks={231: vwa_task},
        lease=_FakeLease({}),
        backend_factory=lambda: pytest.fail("browser must not start on empty lease"),
    )
    assert vwa_empty._urls() == {}
    with pytest.raises(Unavailable, match=r"missing required site key\(s\): classifieds, reddit"):
        vwa_empty.reset(231)

    # 3. `sets/*.BENCHMARK.make_env` explicitly binds `ctx.lease` and `ctx.data_dir` via `instantiate_env`.
    lease_all = _FakeLease({"shopping": "http://10.9.0.1:17770", "classifieds": "http://10.9.0.1:19980"})
    ctx = br.TrialContext(data_dir=tmp_path, lease=lease_all)

    wa_inst = br.instantiate_env(wav_set.BENCHMARK.make_env, ctx)  # type: ignore[arg-type]
    assert isinstance(wa_inst, wav_env.WebArenaVerifiedEnv)
    assert wa_inst._lease is lease_all
    assert wa_inst._raw_dir == tmp_path / "webarena_verified" / "raw"

    vwa_inst = br.instantiate_env(vwa_set.BENCHMARK.make_env, ctx)  # type: ignore[arg-type]
    assert isinstance(vwa_inst, vwa_env.VisualWebArenaEnv)
    assert vwa_inst._lease is lease_all
    assert vwa_inst._raw_dir == tmp_path / "visualwebarena" / "raw"

    om_inst = br.instantiate_env(om2w_set.BENCHMARK.make_env, ctx)  # type: ignore[arg-type]
    assert isinstance(om_inst, om2w_env.OnlineMind2WebEnv)
    assert om_inst._lease is lease_all
    assert om_inst._raw_dir == tmp_path / "online_mind2web" / "raw"


# -- 7. `episode.EpisodePhase` vs `engine.TrialPhase` collision resolved -------------------


def test_episode_phase_distinct_from_engine_trial_phase_and_explicit_trial_ctx() -> None:
    """`episode.EpisodePhase` and `engine.TrialPhase` are distinct enums, and `Trial(..., ctx=ctx)` enforces deadlines/cancel directly."""
    assert br.EpisodePhase is episode.EpisodePhase
    assert br.TrialPhase is engine.TrialPhase
    assert episode.EpisodePhase is not engine.TrialPhase
    assert not hasattr(episode, "TrialPhase")

    class _MiniEnv:
        def __init__(self, *, fail_reset: bool = False) -> None:
            self._fail_reset = fail_reset

        def reset(self, seed: int) -> Observation:
            if self._fail_reset:
                raise RuntimeError("boom")
            return Observation(text=f"s={seed}", menu=(Choice(id="a", text="A"),))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            return Observation(text="done", menu=()), Outcome(done=True, success=True, reward=1.0)

    # Normal lifecycle NEW -> ACTIVE -> TERMINAL.
    trial = episode.Trial(_MiniEnv(), seed=7, max_ticks=5)
    assert trial.phase is episode.EpisodePhase.NEW and not trial.started and not trial.done
    trial.reset(7)
    assert trial.phase is episode.EpisodePhase.ACTIVE and trial.started and not trial.done
    trial.step("a")
    assert trial.phase is episode.EpisodePhase.TERMINAL and trial.done

    # Failed reset transitions to RESET_FAILED.
    bad = episode.Trial(_MiniEnv(fail_reset=True), seed=1, max_ticks=5)
    with pytest.raises(RuntimeError, match="boom"):
        bad.reset(1)
    assert bad.phase is episode.EpisodePhase.RESET_FAILED

    # Explicit `Trial(..., ctx=ctx)` enforces expiry & cancellation without any ambient ContextVar bound!
    assert br.current_trial_context() is None
    expired_trial = episode.Trial(_MiniEnv(), seed=1, max_ticks=5, ctx=br.TrialContext(deadline=time.monotonic() - 1.0))
    expired_trial.reset(1)
    with pytest.raises(Truncated, match="wall_timeout_s"):
        expired_trial.step("a")

    cancel_ev = threading.Event()
    cancel_ev.set()
    cancelled_trial = episode.Trial(_MiniEnv(), seed=1, max_ticks=5, ctx=br.TrialContext(cancel=cancel_ev))
    cancelled_trial.reset(1)
    with pytest.raises(Unavailable, match="trial cancelled"):
        cancelled_trial.step("a")
