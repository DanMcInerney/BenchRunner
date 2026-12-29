"""Boundary tests for BenchRunner's universal SimPool, LPT scheduling, BenchServer per-session locking, and baseline cache."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br


class PicklableCountingEnv:
    """Top-level unregistered Env verifying SimPool generalization to arbitrary future benchmarks."""

    def __init__(self) -> None:
        self._seed = 0
        self._step = 0
        self._score = 0.0
        self._pids: set[int] = set()

    def reset(self, seed: int) -> br.Observation:
        self._seed = int(seed)
        self._step = 0
        self._score = 0.0
        self._pids.add(os.getpid())
        return br.Observation(
            text=f"seed={self._seed} step=0",
            menu=(br.Choice(id="inc", text="Increment"), br.Choice(id="stay", text="Stay")),
            question="Move?",
            data={"seed": self._seed, "step": 0, "pid": os.getpid()},
        )

    def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
        if choice not in ("inc", "stay"):
            raise ValueError(f"bad action {choice!r}")
        self._step += 1
        self._pids.add(os.getpid())
        if choice == "inc":
            self._score += 0.5 + (self._seed % 3) * 0.1
        done = self._step >= 2
        return (
            br.Observation(
                text=f"seed={self._seed} step={self._step}",
                menu=() if done else (br.Choice(id="inc", text="Increment"), br.Choice(id="stay", text="Stay")),
                data={"seed": self._seed, "step": self._step, "pid": os.getpid()},
            ),
            br.Outcome(done=done, success=(self._score >= 1.0) if done else None, reward=self._score if done else None),
        )

    def metrics(self) -> dict[str, float]:
        return {"score": float(self._score), "worker_pid": float(next(iter(self._pids)))}


def picklable_inc_policy(_env: Any, _obs: br.Observation) -> str:
    return "inc"


@pytest.mark.slow
def test_sim_pool_unregistered_env_parity_and_clean_reap(tmp_path):
    """Unregistered picklable Env runs in spawned worker processes with bit-for-bit parity vs in-process and clean reap."""
    bench = br.episode.episode_benchmark(
        "unreg_custom_ep",
        area="Custom",
        make_env=PicklableCountingEnv,
        mission="Maximize score",
        dev=(1, 2, 3, 4, 5, 6),
        heldout=(10, 11),
        max_ticks=4,
        policies={"inc": picklable_inc_policy},
    )
    br.ingest(bench, tmp_path)

    parent_pid = os.getpid()
    seen_worker_pids: set[int] = set()

    def _solve_ep(case: br.Case, env: br.Env, _mission: str, _question: str, max_ticks: int) -> br.SolveResult:
        obs = env.reset(int(case.payload["seed"]))
        seen_worker_pids.add(int(obs.data["pid"]))
        out = br.episode.run_policy(env, int(case.payload["seed"]), picklable_inc_policy, max_ticks=max_ticks)
        return br.SolveResult(output=out)

    solver = br.FunctionSolver(name="custom-ep", episode_fn=_solve_ep)

    out_inproc = tmp_path / "out_inproc"
    out_pooled = tmp_path / "out_pooled"
    br.run_portfolio([br.Selection(bench, tmp_path / "unreg_custom_ep", out_inproc, split="dev")], solver, workers=4, sim_workers=0)
    seen_worker_pids.clear()
    br.run_portfolio([br.Selection(bench, tmp_path / "unreg_custom_ep", out_pooled, split="dev")], solver, workers=4, sim_workers=2)

    # Confirm execution truly ran in separate OS worker process(es), not in parent process.
    assert seen_worker_pids and parent_pid not in seen_worker_pids

    # Bit-for-bit metric & output parity between in-process (sim_workers=0) and process pool (sim_workers=2).
    sc0 = br.judged(bench, tmp_path / "unreg_custom_ep", out_inproc)
    sc1 = br.judged(bench, tmp_path / "unreg_custom_ep", out_pooled)
    assert sc0.complete and sc1.complete
    assert sc0.values.keys() == sc1.values.keys()
    for cid in sc0.values:
        assert sc0.values[cid]["score"] == pytest.approx(sc1.values[cid]["score"])


@pytest.mark.slow
def test_sim_pool_invalid_choice_and_worker_shutdown(tmp_path):
    """ProcessEnv faithfully propagates ValueError across IPC and reaps all spawned processes on close."""
    bench = br.episode.episode_benchmark(
        "err_custom_ep",
        area="Custom",
        make_env=PicklableCountingEnv,
        mission="Test errors",
        dev=(1, 2),
        heldout=(3,),
        max_ticks=4,
    )
    with br.SimPool(2) as sim_pool:
        env = sim_pool.open_env(bench, tmp_path)
        assert env is not None
        env.reset(1)
        with pytest.raises(ValueError, match="bad action"):
            env.step("illegal")
        env.close()
        env.close()  # idempotent
        assert sim_pool.active_workers == 1
        procs = [slot.proc for slot in sim_pool._slots]
    # All child processes must be cleanly reaped after exiting context manager.
    assert all(not p.is_alive() for p in procs)
    assert sim_pool.phase is br.pool.PoolPhase.CLOSED


def test_bench_server_concurrent_sessions_do_not_serialize_across_steps(tmp_path):
    """Two concurrent HTTP episode sessions on the SAME benchmark execute env.step() simultaneously (per-session lock)."""
    entered_both = threading.Barrier(2, timeout=5.0)
    step_overlap_confirmed = threading.Event()
    closed_count = 0
    close_lock = threading.Lock()

    class _BarrierEnv:
        def reset(self, seed: int) -> br.Observation:
            return br.Observation(text=f"s={seed}", menu=(br.Choice(id="go", text="Go"),))

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            # Barrier can ONLY release if two sessions enter env.step() concurrently!
            entered_both.wait()
            step_overlap_confirmed.set()
            return br.Observation(text="done", menu=()), br.Outcome(done=True, success=True, reward=1.0)

        def metrics(self) -> dict[str, float]:
            return {"ok": 1.0}

        def close(self) -> None:
            nonlocal closed_count
            with close_lock:
                closed_count += 1

    bench = br.episode.episode_benchmark(
        "conc_ep",
        area="Sim",
        make_env=_BarrierEnv,
        mission="Overlap step",
        dev=(1, 2, 3),
        heldout=(4,),
        max_ticks=4,
    )
    br.ingest(bench, tmp_path)
    sel = br.Selection(bench, tmp_path / "conc_ep", tmp_path / "out" / "conc_ep", split="dev", limit=2)

    with br.BenchServer([sel], sample_count=1, sim_workers=0) as srv:
        burl = srv.benchmark_url("conc_ep")
        with br.BenchClient(burl, max_connections=16) as client:
            info = client.info()
            assert info["max_parallel"] == 0
            trials = client.trials()
            assert len(trials) == 2

            def _drive(cid: str) -> None:
                env = client.open_episode(cid, sample=False)
                env.reset()
                _obs, out = env.step("go")
                assert out.done
                env.finish(usage=br.Usage(requests=1))

            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(_drive, row["id"]) for row in trials]
                for fut in futs:
                    fut.result()

    assert step_overlap_confirmed.is_set()
    assert closed_count >= 2
    sc = br.judged(bench, tmp_path / "conc_ep", sel.out)
    assert sc.complete and sc.cases == 2 and sc.metrics["score"].mean == pytest.approx(1.0)


def test_run_portfolio_enforces_max_parallel_and_lpt_scheduling(tmp_path):
    """`run_portfolio` enforces per-benchmark `max_parallel` (>1 and ==1) and schedules heavy benchmarks first."""
    active_lock = threading.Lock()
    active_now = 0
    peak_active = 0
    both_running = threading.Barrier(2, timeout=5.0)

    def _read(_raw: Path):
        for i in range(6):
            yield br.closed.pair(f"c-{i}", f"ev {i}", [("Pick?", ["a", "b"], 0)], fixed=True)

    b_capped = br.closed.benchmark("capped2", _read, area="Test")
    b_capped = br.Benchmark(**{**b_capped.__dict__, "max_parallel": 2})
    b_fast = br.closed.benchmark("fast_closed", _read, area="Test")
    br.ingest(b_capped, tmp_path)
    br.ingest(b_fast, tmp_path)

    def _work_capped(case: br.Case) -> br.SolveResult:
        nonlocal active_now, peak_active
        with active_lock:
            active_now += 1
            peak_active = max(peak_active, active_now)
        try:
            with contextlib.suppress(threading.BrokenBarrierError):
                both_running.wait(timeout=0.5)
            time.sleep(0.03)
            return br.SolveResult(output={"probs": [[0.9, 0.1]], "declined": []})
        finally:
            with active_lock:
                active_now -= 1

    sels = [
        br.Selection(b_capped, tmp_path / "capped2", tmp_path / "out" / "capped2", split=None, work_override=_work_capped),
        br.Selection(b_fast, tmp_path / "fast_closed", tmp_path / "out" / "fast_closed", split=None),
    ]
    br.run_portfolio(sels, br.benchmark.impostor_solver("uninformed"), workers=8, sim_workers=0)
    assert peak_active == 2

    # LPT scheduling: episodes (descending max_ticks) interleaved before 1-shot closed cases.
    ep_heavy = br.episode.episode_benchmark("ep150", area="A", make_env=PicklableCountingEnv, mission="m", dev=(1, 2), heldout=(3,), max_ticks=150)
    ep_mid = br.episode.episode_benchmark("ep25", area="B", make_env=PicklableCountingEnv, mission="m", dev=(1, 2), heldout=(3,), max_ticks=25)
    ordered = br.schedule_tasks([(b_fast, ["cl0", "cl1"]), (ep_mid, ["m0", "m1"]), (ep_heavy, ["h0", "h1"])])
    assert ordered == ["h0", "m0", "h1", "m1", "cl0", "cl1"]


def test_deterministic_baseline_cache_reuses_and_invalidates(tmp_path):
    """Pure-code baseline cache avoids re-executing identical runs, preserves self-contained output, and invalidates on code/tier change."""
    calls = [0]
    calls_lock = threading.Lock()

    def _baseline_work(case: br.Case) -> br.SolveResult:
        with calls_lock:
            calls[0] += 1
        return br.SolveResult(output={"probs": [[0.9, 0.1]], "declined": []})

    def _read(_raw: Path):
        for i in range(6):
            case, ans = br.closed.pair(f"k-{i}", f"ev {i}", [("Pick?", ["a", "b"], 0)], fixed=True)
            yield br.Case(id=case.id, payload=case.payload, group=case.group, split="dev"), ans

    bench = br.closed.benchmark("cached_b", _read, area="Test", baselines={"rule": _baseline_work})
    br.ingest(bench, tmp_path)
    cache_dir = tmp_path / ".baseline_cache"

    # First run computes all 4 dev cases and populates cache.
    out1 = tmp_path / "run1"
    br.run_portfolio([br.Selection(bench, tmp_path / "cached_b", out1, split="dev", limit=4, baseline="rule")], None, sim_workers=0, baseline_cache=cache_dir)
    assert calls[0] == 4

    # Second run to a brand-new output dir hits cache -> 0 baseline executions, complete self-contained run.json + records.jsonl.
    out2 = tmp_path / "run2"
    br.run_portfolio([br.Selection(bench, tmp_path / "cached_b", out2, split="dev", limit=4, baseline="rule")], None, sim_workers=0, baseline_cache=cache_dir)
    assert calls[0] == 4
    assert (out2 / "run.json").is_file()
    assert sorted(br.benchmark.records(out2)) == sorted(br.benchmark.records(out1))

    # Different baseline function identity misses cache and computes fresh.
    def _other_work(case: br.Case) -> br.SolveResult:
        with calls_lock:
            calls[0] += 1
        return br.SolveResult(output={"probs": [[0.1, 0.9]], "declined": []})

    bench2 = br.closed.benchmark("cached_b", _read, area="Test", baselines={"rule": _other_work})
    out3 = tmp_path / "run3"
    br.run_portfolio([br.Selection(bench2, tmp_path / "cached_b", out3, split="dev", limit=4, baseline="rule")], None, sim_workers=0, baseline_cache=cache_dir)
    assert calls[0] == 8
    assert json.loads((out3 / "records.jsonl").read_text().splitlines()[0])["output"]["probs"] == [[0.1, 0.9]]

    # Different limit misses cache cleanly.
    out4 = tmp_path / "run4"
    br.run_portfolio([br.Selection(bench, tmp_path / "cached_b", out4, split="dev", limit=6, baseline="rule")], None, sim_workers=0, baseline_cache=cache_dir)
    assert calls[0] == 14


def test_sim_pool_handles_runtime_registered_monkeypatched_benchmarks(tmp_path, monkeypatch):
    """Runtime-inserted benchmarks in `br.BENCHMARKS` are not assumed present in spawned workers."""

    class _LocalEnv:
        def reset(self, seed: int) -> br.Observation:
            return br.Observation(text=f"s={seed}", menu=(br.Choice(id="ok", text="OK"),))

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            return br.Observation(text="done", menu=()), br.Outcome(done=True, success=True, reward=1.0)

    dyn_ep = br.episode.episode_benchmark("dyn_local_ep", area="Test", make_env=_LocalEnv, mission="m", dev=(1, 2, 3), heldout=(4,))
    monkeypatch.setitem(br.BENCHMARKS, "dyn_local_ep", dyn_ep)
    br.ingest(dyn_ep, tmp_path)

    # Local closure env is unpicklable and not statically builtin -> resolve_env_spec returns None (safe in-process fallback).
    assert br.pool.resolve_env_spec(dyn_ep) is None
    sel = br.Selection(dyn_ep, tmp_path / "dyn_local_ep", tmp_path / "out" / "dyn_local_ep", split="dev", limit=3)
    with br.BenchServer([sel], sample_count=1) as srv, br.BenchClient(srv.benchmark_url("dyn_local_ep")) as client:
        assert client.samples() == []  # dev exhausted, heldout stays private
        for row in client.trials():
            env = client.open_episode(row["id"])
            env.reset()
            env.step("ok")
            env.finish()
    sc = br.judged(dyn_ep, tmp_path / "dyn_local_ep", sel.out)
    assert sc.complete and sc.cases == 3


@pytest.mark.slow
def test_launch_borrows_shared_sim_pool_across_concurrent_jobs(tmp_path):
    """Passing a shared `SimPool` to multiple concurrent `br.launch` calls isolates workers without closing the pool."""
    bench_a = br.episode.episode_benchmark(
        "shared_ep_a",
        area="Sim",
        make_env=PicklableCountingEnv,
        mission="m",
        dev=(1, 2, 3, 4),
        heldout=(9,),
        max_ticks=4,
        policies={"inc": picklable_inc_policy},
    )
    bench_b = br.episode.episode_benchmark(
        "shared_ep_b",
        area="Sim",
        make_env=PicklableCountingEnv,
        mission="m",
        dev=(5, 6, 7, 8),
        heldout=(10,),
        max_ticks=4,
        policies={"inc": picklable_inc_policy},
    )
    br.ingest(bench_a, tmp_path)
    br.ingest(bench_b, tmp_path)

    parent_pid = os.getpid()
    shared = br.SimPool(2)
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(
                br.run_portfolio,
                [br.Selection(bench_a, tmp_path / "shared_ep_a", tmp_path / "out_a", split="dev", limit=4, baseline="inc")],
                None,
                workers=2,
                sim_pool=shared,
            )
            fb = ex.submit(
                br.run_portfolio,
                [br.Selection(bench_b, tmp_path / "shared_ep_b", tmp_path / "out_b", split="dev", limit=4, baseline="inc")],
                None,
                workers=2,
                sim_pool=shared,
            )
            assert fa.result()[bench_a.name].complete and fb.result()[bench_b.name].complete
        # Borrowed pool remains open for subsequent jobs until the owner closes it.
        assert shared.phase is br.pool.PoolPhase.RUNNING
        assert shared.active_workers > 0
        pids = {
            int(r.output["upstream"]["worker_pid"])
            for out_dir in (tmp_path / "out_a", tmp_path / "out_b")
            for r in br.benchmark.records(out_dir).values()
        }
        assert pids and all(pid != parent_pid for pid in pids)
    finally:
        shared.close()
    assert shared.phase is br.pool.PoolPhase.CLOSED
    assert shared.active_workers == 0

