"""Exercise trial admission, provider feedback and cancellation without live model calls."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from email.utils import format_datetime
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import cli, engine, limits, parallelism


@pytest.fixture
def host(monkeypatch):
    machine = SimpleNamespace(cpus=4, start=4, now=0.0, load="")
    machine.pressure = lambda: machine.load
    monkeypatch.setattr(parallelism, "Host", lambda: machine)
    monkeypatch.setattr(parallelism, "time", SimpleNamespace(monotonic=lambda: machine.now))
    return machine


def test_affinity_cgroup_ancestors_pressure_and_unknown_sensors(tmp_path, monkeypatch):
    proc, root = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/slice/work\n")
    (proc / "meminfo").write_text("MemTotal: 10000000 kB\nMemAvailable: 9000000 kB\n")
    group = root / "slice" / "work"
    group.mkdir(parents=True)
    monkeypatch.setattr(parallelism.sys, "platform", "linux")
    monkeypatch.setattr(parallelism, "_PROC", proc)
    monkeypatch.setattr(parallelism, "_CGROUP", root)
    monkeypatch.setattr(parallelism, "_vram", lambda: [])
    monkeypatch.setattr(parallelism.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(parallelism.os, "sched_getaffinity", lambda _: {0, 1, 2}, raising=False)
    assert parallelism.available_cpus() == 3
    (group / "cpu.max").write_text("max 100000")
    (group.parent / "cpu.max").write_text("125000 100000")
    (group.parent / "memory.high").write_text("1000000000")
    (group.parent / "memory.current").write_text("980000000")
    machine = parallelism.Host()
    assert machine.cpus == 2
    assert machine.pressure() == "memory"
    (group.parent / "memory.stat").write_text("inactive_file 400000000\n")
    assert not machine.pressure()
    (proc / "self/status").write_text("VmRSS:\t210000 kB")
    assert parallelism.Host().start == 1
    (group / "cpu.pressure").write_text("some avg10=38.50 avg60=5.80 avg300=1.21 total=999")
    assert machine.pressure() == "CPU contention"
    (group / "cpu.pressure").write_text("unavailable")
    (group / "memory.pressure").write_text("some avg10=2.32 avg60=1.80 avg300=0 total=999")
    assert machine.pressure() == "memory"
    (group / "memory.pressure").write_text("")
    (proc / "meminfo").write_text("MemTotal: 10000000 kB\nMemAvailable: 1000 kB\n")
    assert machine.pressure() == "memory"


def test_gpu_pressure_only_for_new_dedicated_usage(monkeypatch):
    samples = iter([[(50, 8000), (4000, 8000)], [(50, 8000), (300, 8000)], []])
    monkeypatch.setattr(parallelism, "_vram", lambda: next(samples))
    monkeypatch.setattr(parallelism, "_memory", lambda: [])
    monkeypatch.setattr(parallelism, "_stalled", lambda _: 0)
    now = 0.0
    monkeypatch.setattr(parallelism, "time", SimpleNamespace(monotonic=lambda: now))
    machine = parallelism.Host()
    assert not machine.pressure()
    now += 3
    assert machine.pressure() == "GPU memory"
    now += 3
    assert not machine.pressure()


def test_full_waves_only_and_comparable_throughput(host):
    window = parallelism.TrialWindow(None, 80)
    for _ in range(10):
        window.completed(2, "fast", 1, healthy=True)
        window.completed(4, "fast", 1, healthy=False)
    assert window.limit == 4
    for _ in range(4):
        window.completed(4, "fast", 1, healthy=True)
    assert window.limit == 5
    for _ in range(5):
        window.completed(5, "slow", 10, healthy=True)
    assert window.limit == 6
    for _ in range(6):
        window.completed(6, "slow", 20, healthy=True)
    assert window.limit == 5
    host.load = "memory"
    host.now += 1
    window.completed(5, "slow", 1, healthy=True)
    assert window.limit == 2
    host.now += 1
    window.completed(2, "slow", 1, healthy=True)
    assert window.limit == 1
    for _ in range(10):
        window.completed(1, "slow", 1, healthy=True)
    assert window.limit == 1
    host.load = ""
    host.now += 2
    window.completed(1, "slow", 1, healthy=True)
    assert window.limit == 2


def _selection(root, name, work, count=12, cap=0):
    bench = br.closed.benchmark(
        name,
        lambda _: [br.closed.pair(f"{name}-{i}", "?", [("?", ["A", "B"], 0)], split="dev") for i in range(count)],
        area="Reasoning",
    )
    bench = dataclasses.replace(bench, max_parallel=cap)
    br.ingest(bench, root)
    return br.Selection(bench, root / name, root / "out" / name, split="dev", work_override=work, solver_name="test")


def test_mixed_portfolio_shrinks_drains_recovers_and_resumes(tmp_path, host):
    lock = threading.Lock()
    first = threading.Barrier(4, timeout=3)
    active, peak = Counter(), Counter()
    starts = []
    changes = []

    def work(case):
        name = case.id.split("-")[0]
        with lock:
            active[name] += 1
            peak[name] = max(peak[name], active[name])
            starts.append((case.id, sum(active.values())))
            initial = len(starts) <= 4
        if initial:
            first.wait()
        with lock:
            active[name] -= 1
        return br.SolveResult(case.id)

    def done(_name, _record):
        host.now += 1
        host.load = "memory" if host.now <= 5 else ""

    jobs = [_selection(tmp_path, "serial", work, cap=1), _selection(tmp_path, "wide", work, cap=3)]
    results = br.run_portfolio(jobs, None, on_record=done, on_workers=lambda n, reason: changes.append((n, reason)))
    assert all(t.complete and t.ended == {br.Status.ANSWERED: 12} for t in results.values())
    assert peak == {"serial": 1, "wide": 3}
    assert changes[0][0] == 4 and changes[1:3] == [(2, "memory"), (1, "memory")]
    assert changes[-1][0] == 4
    assert len({case for case, _ in starts}) == len(starts) == 24
    assert all(t.resumed == 12 for t in br.run_portfolio(jobs, None, workers=2).values())
    assert len(starts) == 24


def test_fixed_and_auto_cli(tmp_path, host):
    runner_cli = CliRunner()
    data = ["--data", str(tmp_path)]
    assert runner_cli.invoke(cli.app, ["ingest", "planted", *data]).exit_code == 0
    run = ["run", "planted", "--out-dir", str(tmp_path / "out"), "--limit", "12", *data]
    for tag, flags in (("default", []), ("auto", ["--workers", "auto"]), ("fixed", ["--workers", "3"])):
        result = runner_cli.invoke(cli.app, [*run, "--tag", tag, *flags])
        assert result.exit_code == 0, result.output
        assert ("auto workers=4" in result.stderr) == (tag != "fixed")
    for bad in ("-1", "0", "many"):
        assert runner_cli.invoke(cli.app, [*run, "--workers", bad]).exit_code == 2


def _success(headers=None):
    return httpx.Response(
        200,
        headers=headers,
        json={"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
    )


def test_reset_and_retry_formats(monkeypatch):
    now = datetime(2026, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(limits, "time", SimpleNamespace(time=lambda: now.timestamp()))
    assert limits.retry_delay(format_datetime(now.replace(second=7), usegmt=True)) == 7
    assert limits.retry_delay("2026-12-15T00:01:01Z") == 61
    assert limits.retry_delay("1m2s75ms") == pytest.approx(62.075)
    assert limits.retry_delay("0.025") == 0.025
    for invalid in ("", "inf", "nan", "-1", "1s junk", "2030-02-02", "1e5000", "9" * 999):
        assert limits.retry_delay(invalid) is None


@pytest.mark.parametrize(
    ("headers", "delay"),
    [
        ({"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2s"}, 2),
        ({"x-ratelimit-remaining-tokens": "90", "x-ratelimit-reset-tokens": "12s"}, 4),
        ({"anthropic-ratelimit-input-tokens-remaining": "40", "anthropic-ratelimit-input-tokens-reset": "2026-12-15T00:00:12Z"}, 6),
        ({"x-ratelimit-remaining-requests": "0", "x-ratelimit-limit-requests": "10", "x-ratelimit-reset-requests": "60s"}, 6),
    ],
)
def test_proactive_pacing_and_model_isolation(monkeypatch, headers, delay):
    now = 0.0
    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: datetime(2026, 12, 15, tzinfo=UTC).timestamp() + now)
    monkeypatch.setattr(limits, "time", clock)
    arrivals = []

    def respond(_):
        arrivals.append(now)
        return _success(headers)

    request = br.ModelRequest(messages=())
    with br.OpenAICompatibleClient("one", base_url="https://fake.test", transport=httpx.MockTransport(respond), timeout=0.01) as client:
        assert client.complete(request).text == "ok"
        assert client.complete(request.model_copy(update={"model": "two"})).text == "ok"
        now += delay - 0.1
        with pytest.raises(br.Unavailable, match="timeout"):
            client.complete(request)
        now += 0.1
        assert client.complete(request).text == "ok"
    assert arrivals == [0, 0, delay]


def test_rejected_wave_halves_once_then_recovers():
    limit = br.ProviderLimit()
    barrier = threading.Barrier(4, timeout=2)

    def reject():
        barrier.wait()
        return httpx.Response(429, headers={"Retry-After": "0"})

    with ThreadPoolExecutor(4) as executor:
        assert list(executor.map(lambda _: limit.send(reject).status_code, range(4))) == [429] * 4
        entered, release = threading.Barrier(3, timeout=2), threading.Event()

        def hold():
            entered.wait()
            assert release.wait(2)
            return _success()

        busy = [executor.submit(limit.send, hold) for _ in range(2)]
        entered.wait()
        with pytest.raises(br.Unavailable, match="timeout"):
            limit.send(lambda: pytest.fail("sent while busy"), timeout=0.01)
        release.set()
        for future in busy:
            future.result()
        # Hold one active call while a second completes to fill the remaining growth credit.
        entered = threading.Barrier(2, timeout=2)
        release.clear()
        last = executor.submit(limit.send, hold)
        entered.wait()
        limit.send(_success)
        release.set()
        last.result()
        entered = threading.Barrier(3, timeout=2)
        assert all(resp.is_success for resp in executor.map(lambda _: limit.send(hold), range(3)))


def test_repeated_congestion_spaces_out_probes_but_still_recovers():
    limit = br.ProviderLimit()
    for _ in range(2):
        limit.send(lambda: httpx.Response(429, headers={"Retry-After": "0"}))
    for _ in range(4):
        limit.send(_success)

    def overlap():
        entered, release = threading.Event(), threading.Event()

        def hold():
            entered.set()
            assert release.wait(1)
            return _success()

        with ThreadPoolExecutor(1) as pool:
            call = pool.submit(limit.send, hold)
            assert entered.wait(1)
            try:
                return limit.send(_success, timeout=0.01)
            finally:
                release.set()
                call.result()

    with pytest.raises(br.Unavailable):
        overlap()
    for _ in range(64):
        limit.send(_success)
    assert overlap().is_success


def test_provider_delay_covers_siblings_and_preserves_usage():
    calls = []

    def reject(_):
        calls.append(True)
        return httpx.Response(429, headers={"retry-after": "90"}, json={"usage": {"prompt_tokens": 11}})

    with br.OpenAICompatibleClient(
        "model", base_url="https://fake.test", transport=httpx.MockTransport(reject), timeout=0.05, retry_backoff=0
    ) as client:
        with pytest.raises(br.Unavailable) as error:
            client.complete(br.ModelRequest(messages=()))
        assert error.value.usage.input_tokens == 11
        with pytest.raises(br.Unavailable):
            client.complete(br.ModelRequest(messages=()))
    assert len(calls) == 1


def test_retry_after_even_with_zero_backoff_and_prior_usage():
    starts = []

    def endpoint(_):
        starts.append(time.monotonic())
        if len(starts) == 1:
            return httpx.Response(503, headers={"Retry-After": "0.03"}, json={"usage": {"prompt_tokens": 7}})
        return _success()

    with br.OpenAICompatibleClient(
        "model", base_url="https://fake.test", transport=httpx.MockTransport(endpoint), retry_backoff=0
    ) as client:
        result = client.complete(br.ModelRequest(messages=()))
    assert len(starts) == 2 and starts[1] - starts[0] >= 0.03
    assert result.usage.input_tokens == 27


def test_trial_deadline_bounds_admission_and_wire_timeout_without_a_watchdog():
    with br.using_trial_context(deadline=time.monotonic() - 1), pytest.raises(br.Unavailable):
        br.ProviderLimit().send(lambda: pytest.fail("expired trial reached provider"))

    def endpoint(request):
        assert 0 < request.extensions["timeout"]["read"] <= 1
        return _success()

    with (
        br.OpenAICompatibleClient("model", base_url="https://fake.test", transport=httpx.MockTransport(endpoint)) as client,
        br.using_trial_context(deadline=time.monotonic() + 1),
    ):
        client.complete(br.ModelRequest(messages=()))


def test_provider_wait_cancelled_by_sibling_failure(tmp_path):
    gate = br.ProviderLimit()
    gate.send(lambda: httpx.Response(429, headers={"retry-after": "3"}))
    first = threading.Event()

    def work(case):
        if case.id == "0":
            first.set()
            gate.send(lambda: pytest.fail("cancelled call reached provider"))
        assert first.wait(1)
        raise br.Misconfigured("bad key")

    cases = [br.Case(id=str(i), payload={}) for i in range(3)]
    start = time.monotonic()
    with pytest.raises(br.Stopped):
        engine.run_stream(cases, work, tmp_path / "records.jsonl", workers=2)
    assert time.monotonic() - start < 1


def test_backfill_while_another_benchmark_waits_for_a_provider(tmp_path, host, monkeypatch):
    host.cpus = host.start = 2
    limit = br.ProviderLimit()
    entered = threading.Barrier(5, timeout=3)
    release = threading.Event()
    queued = threading.Event()
    wait = limit._condition.wait

    def waiting(timeout):
        queued.set()
        return wait(timeout)

    monkeypatch.setattr(limit._condition, "wait", waiting)

    def occupy():
        entered.wait()
        assert release.wait(3)
        return _success()

    starts = []

    def work(case):
        starts.append(case.id)
        if case.id.startswith("slow"):
            limit.send(_success)
        else:
            assert queued.wait(2)
            if sum(key.startswith("fast-") for key in starts) == 3:
                release.set()
        return br.SolveResult(case.id)

    jobs = [_selection(tmp_path, name, work, count=3) for name in ("slow", "fast")]
    with ThreadPoolExecutor(4) as pool:
        calls = [pool.submit(limit.send, occupy) for _ in range(4)]
        entered.wait()
        try:
            results = br.run_portfolio(jobs, None)
        finally:
            release.set()
        for call in calls:
            call.result()
    assert all(tally.complete for tally in results.values())
    assert sum(key.startswith("fast-") for key in starts[:4]) == 3


def test_exhausted_billing_quota_is_not_transient():
    calls = []

    def endpoint(_):
        calls.append(True)
        return httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "check billing"}})

    with (
        br.OpenAICompatibleClient("model", base_url="https://fake.test", transport=httpx.MockTransport(endpoint)) as client,
        pytest.raises(br.Misconfigured, match="check billing"),
    ):
        client.complete(br.ModelRequest(messages=()))
    assert len(calls) == 1


class _Env:
    def reset(self, seed):
        return br.Observation(text=str(seed), menu=(), data={"pid": os.getpid()})

    def metrics(self):
        return {"score": 1.0}


@pytest.mark.slow
def test_trim_idle_protects_active_simulations(tmp_path):
    benchmark = br.episode.episode_benchmark(
        "autosim",
        area="Sim",
        make_env=_Env,
        mission="test",
        dev=(1, 2),
        heldout=(3,),
        max_ticks=2,
    )
    with br.SimPool(2) as pool:
        first = pool.open_env(benchmark, tmp_path)
        second = pool.open_env(benchmark, tmp_path)
        first.reset(1)
        second.reset(2)
        pool.trim_idle(1)
        assert pool.active_workers == 2
        first.close()
        pool.trim_idle(1)
        assert pool.active_workers == 1
        assert second.metrics() == {"score": 1.0}
        second.close()
        pool.trim_idle(0)
        assert pool.active_workers == 0


def test_attempt_throttled_applies_to_same_quota_immediately(monkeypatch):
    offset = 0.0
    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + offset))
    gate = br.ProviderLimit()
    with gate.attempt() as throttled:
        assert gate.send(_success, timeout=0.01).is_success
        # Two throttle calls during one rejected wave must not double-halve.
        throttled(1.0)
        throttled(1.0)
        with pytest.raises(br.Unavailable):
            gate.send(_success, timeout=0.1)
        assert br.ProviderLimit().send(_success, timeout=0.01).is_success
        offset += 1
        with gate.attempt(timeout=0.1), pytest.raises(br.Unavailable):
            gate.send(_success, timeout=0.01)
    with pytest.raises(RuntimeError, match="finished"):
        throttled(10)
    assert gate.send(_success).is_success


def test_attempt_exceptions_release_permit_without_growth():
    gate = br.ProviderLimit()
    with gate.attempt(), gate.attempt(), gate.attempt():
        for _ in range(5):
            with pytest.raises(ValueError, match="delay"), gate.attempt(timeout=0.1) as throttled:
                throttled(float("nan"))
        with gate.attempt(), pytest.raises(br.Unavailable):
            gate.send(_success, timeout=0.01)


def test_managed_cli_reports_throttle_before_exit_and_preserves_log(tmp_path):
    root = br.ExecutionRoot.create(tmp_path)
    gate = br.ProviderLimit()
    event = json.dumps({"type": "error", "message": "Reconnecting... 1/5 (HTTP 429)"})
    script = f"""
import os, time
print("x" * 65537 + {event!r}, flush=True)
print({event[:10]!r}, end="", flush=True)
time.sleep(0.08)
print({event[10:]!r}, flush=True)
while not os.path.exists("continue"):
    time.sleep(0.01)
print("done", end="")
"""
    lines = []
    with gate.attempt() as throttled:

        def on_line(line):
            lines.append(line)
            if len(lines) == 1:
                throttled(1.0)
                with pytest.raises(br.Unavailable):
                    gate.send(_success, timeout=0.1)
                (root.workspace / "continue").touch()

        run = br.run_managed(
            [sys.executable, "-c", script],
            cwd=root.workspace,
            scratch=root.scratch,
            env=br.clean_env(root),
            hard_timeout_s=3,
            on_stdout_line=on_line,
        )
    assert not run.timed_out and run.returncode == 0 and run.cleanup_status == br.CleanupStatus.OK
    assert lines == [event.encode() + b"\n", b"done"]
    assert run.stdout_path.read_bytes() == b"x" * 65537 + lines[0] * 2 + b"done"


def test_observer_error_reaps_child(tmp_path):
    root = br.ExecutionRoot.create(tmp_path)
    pids = []

    def fail(line):
        pids.append(int(line))
        raise RuntimeError("observer failed")

    with pytest.raises(RuntimeError, match="observer failed"):
        br.run_managed(
            [sys.executable, "-c", "import os,time;print(os.getpid(),flush=True);time.sleep(15)"],
            cwd=root.workspace,
            scratch=root.scratch,
            env=br.clean_env(root),
            hard_timeout_s=3,
            on_stdout_line=fail,
        )
    with pytest.raises(ProcessLookupError):
        os.kill(pids[0], 0)


def test_cli_heartbeat_while_no_trial_completes(tmp_path, monkeypatch):
    monkeypatch.setattr(br.engine, "HEARTBEAT_SECONDS", 0.01)
    br.ingest(br.BENCHMARKS["planted"], tmp_path)
    pulse = threading.Event()
    echo = cli.typer.echo

    def capture(message, **kwargs):
        if "active=1 queued=1" in message:
            pulse.set()
        echo(message, **kwargs)

    def solve(case, directory):
        assert pulse.wait(2)
        return br.benchmark.uninformed_solver().solve_closed(case, data_root=directory)

    monkeypatch.setattr(cli.typer, "echo", capture)
    monkeypatch.setattr(cli, "_load_solver", lambda *_: (br.FunctionSolver(name="test", closed_fn=solve), ""))
    args = ["planted", "--limit", "2", "--workers", "1", "--data", str(tmp_path), "--out-dir", str(tmp_path / "runs")]
    result = CliRunner().invoke(cli.app, ["run", *args])
    assert result.exit_code == 0, result.output
    assert "completed=0 active=1 queued=1 workers=1 (fixed) running=planted" in result.stderr
    assert "elapsed=" not in result.stdout


@pytest.mark.slow
def test_run_agent_heartbeat_counts_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(br.engine, "HEARTBEAT_SECONDS", 0.02)
    br.ingest(br.BENCHMARKS["planted"], tmp_path)
    result = CliRunner().invoke(
        cli.app,
        [
            "run-agent",
            "planted",
            "--limit",
            "2",
            "--workers",
            "3",
            "--allow-incomplete",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--cmd",
            f'{sys.executable} -c "import time; time.sleep(0.1)"',
        ],
    )
    assert result.exit_code == 0, result.output
    assert "completed=0 active=1 queued=0 workers=3 (agents) running=planted" in result.stderr
    assert "elapsed=" not in result.stdout


@pytest.mark.slow
@pytest.mark.parametrize("borrowed", [False, True])
def test_queue_drain_reaps_only_owned_idle_workers(tmp_path, monkeypatch, borrowed):
    monkeypatch.setattr(br.engine, "HEARTBEAT_SECONDS", 0.02)
    bench = br.episode.episode_benchmark("drain", "Sim", _Env, "test", (1, 2), (3,))
    br.ingest(bench, tmp_path)
    selection = br.Selection(bench, tmp_path / "drain", tmp_path / "out", split="dev")
    ready = threading.Barrier(2, timeout=10)
    finish = threading.Event()
    pids = {}

    def solve(case, env, *_):
        seed = case.payload["seed"]
        pids[seed] = env.reset(seed).data["pid"]
        ready.wait()
        if seed == 2:
            assert finish.wait(5)
            assert env.metrics() == {"score": 1.0}
        return br.SolveResult(None)

    def check(active, queued, limit):
        if active == {"drain": 1}:
            try:
                assert queued == 0 and limit == 2
                assert pids[1] != pids[2]
                os.kill(pids[2], 0)
                if borrowed:
                    os.kill(pids[1], 0)
                else:
                    with pytest.raises(ProcessLookupError):
                        os.kill(pids[1], 0)
            finally:
                finish.set()

    with br.SimPool(2) as shared:
        result = br.run_portfolio(
            [selection],
            br.FunctionSolver(name="test", episode_fn=solve),
            workers=2,
            sim_workers=2,
            sim_pool=shared if borrowed else None,
            on_heartbeat=check,
        )
        assert result["drain"].ended == {br.Status.ANSWERED: 2}
        assert shared.active_workers == (2 if borrowed else 0)
    for pid in pids.values():
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
