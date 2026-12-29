"""Fast unit tests for explicit-FSM resource pools, host exec, HAR mutation detection, quotas, LimitPhase, and WindowPhase."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from benchrunner import limits, parallelism, resources
from benchrunner.limits import LimitPhase, ProviderLimit
from benchrunner.parallelism import TrialWindow, WindowPhase
from benchrunner.resources import (
    HostExec,
    HostTelemetry,
    KeyedQuotaPool,
    LeaseMode,
    LeasePolicy,
    PreflightReport,
    ProviderQuotaRegistry,
    QuotaPool,
    ReplicaPool,
    ReplicaSpec,
    ResetStrategy,
    ResourceState,
    TrialLease,
    TrialLeaseManager,
    get_provider_limit,
    hash_api_key,
    is_har_mutating,
    reset_provider_quotas,
)
from benchrunner.types import Misconfigured


def test_resource_state_rejects_invalid_transitions() -> None:
    pool = ReplicaPool([ReplicaSpec(key="shopping", url="http://127.0.0.1:7770", name="shop-0")])
    slot = pool._all_slots[0]
    with pool._cond:
        assert slot.state is ResourceState.AVAILABLE
        with pytest.raises(ValueError, match="invalid ResourceState transition"):
            pool._transition(slot, ResourceState.AVAILABLE)
        pool._transition(slot, ResourceState.LEASED)
        with pytest.raises(ValueError, match="invalid ResourceState transition"):
            pool._transition(slot, ResourceState.LEASED)
        pool._transition(slot, ResourceState.RESETTING)
        with pytest.raises(ValueError, match="invalid ResourceState transition"):
            pool._transition(slot, ResourceState.LEASED)
        pool._transition(slot, ResourceState.UNHEALTHY)
        for bad in (ResourceState.LEASED, ResourceState.AVAILABLE, ResourceState.UNHEALTHY):
            with pytest.raises(ValueError, match="invalid ResourceState transition"):
                pool._transition(slot, bad)
        pool._transition(slot, ResourceState.RESETTING)
        pool._transition(slot, ResourceState.AVAILABLE)
        pool._transition(slot, ResourceState.CLOSED)
        for bad in ResourceState:
            with pytest.raises(ValueError, match="invalid ResourceState transition"):
                pool._transition(slot, bad)
    pool.close()


def test_replica_pool_atomic_multikey_deadlock_freedom() -> None:
    specs = [
        ReplicaSpec(key="alpha", url="http://10.0.0.1:1001", name="a0"),
        ReplicaSpec(key="alpha", url="http://10.0.0.1:1002", name="a1"),
        ReplicaSpec(key="beta", url="http://10.0.0.1:2001", name="b0"),
        ReplicaSpec(key="beta", url="http://10.0.0.1:2002", name="b1"),
        ReplicaSpec(key="gamma", url="http://10.0.0.1:3001", name="c0"),
        ReplicaSpec(key="gamma", url="http://10.0.0.1:3002", name="c1"),
    ]
    active_ids: set[str] = set()
    guard = threading.Lock()
    combos = [("alpha", "beta"), ("beta", "gamma"), ("gamma", "alpha"), ("gamma", "beta", "alpha")]

    with ReplicaPool(specs) as pool:
        assert pool.effective_max_parallel(["alpha", "beta", "gamma"]) == 2
        assert pool.has_keys(["alpha", "gamma"])
        assert not pool.has_keys(["alpha", "missing"])

        def worker(tid: int) -> int:
            rng = random.Random(tid)
            done = 0
            for _ in range(15):
                keys = list(rng.choice(combos))
                rng.shuffle(keys)
                with pool.acquire(keys, timeout_s=3.0) as lease:
                    names = {r.name for r in lease.replicas.values()}
                    with guard:
                        assert active_ids.isdisjoint(names), f"double-leased: {active_ids & names}"
                        active_ids.update(names)
                    time.sleep(0.001)
                    with guard:
                        active_ids.difference_update(names)
                done += 1
            return done

        with ThreadPoolExecutor(max_workers=10) as ex:
            totals = list(ex.map(worker, range(10)))
        assert sum(totals) == 150
        assert all(st is ResourceState.AVAILABLE for st in pool.slot_states().values())
        assert pool.clean_reuse_count > 0


def test_a_restored_replica_needs_a_new_sign_in_and_the_others_keep_theirs(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchrunner.envs import _browser

    shop, forum = ("shopping", "http://10.0.0.2:7770"), ("reddit", "http://10.0.0.2:9999")
    signed_in: dict[tuple[str, str], dict[str, object]] = {shop: {}, forum: {}}
    monkeypatch.setattr(_browser, "_LOGIN_STATE_CACHE", signed_in)
    specs = [ReplicaSpec(key="shopping", url=shop[1] + "/", name="shop-0"), ReplicaSpec(key="reddit", url=forum[1], name="red-0")]
    with ReplicaPool(specs, reset_fn=lambda _: True) as pool:
        lease = pool.acquire(["shopping", "reddit"], timeout_s=1.0)
        lease.mark_dirty("shopping")
        lease.release()
        with pool.acquire(["shopping"], timeout_s=1.0):
            assert list(signed_in) == [forum]


def test_replica_pool_async_reset_off_critical_path_and_idempotent_release() -> None:
    reset_started = threading.Event()
    allow_finish = threading.Event()
    reset_calls: list[str] = []

    def reset_fn(spec: ReplicaSpec) -> bool:
        reset_calls.append(spec.name)
        reset_started.set()
        assert allow_finish.wait(2.0)
        return True

    specs = [
        ReplicaSpec(key="shopping", url="http://10.0.0.2:7770", name="shop-0"),
        ReplicaSpec(key="reddit", url="http://10.0.0.2:9999", name="red-0"),
    ]
    with ReplicaPool(specs, reset_fn=reset_fn) as pool:
        lease = pool.acquire(["shopping", "reddit"], timeout_s=1.0)
        assert lease.urls == {"shopping": "http://10.0.0.2:7770", "reddit": "http://10.0.0.2:9999"}
        lease.mark_dirty("shopping")

        t0 = time.monotonic()
        lease.release()
        lease.release()  # idempotent: must not re-reset or error
        assert time.monotonic() - t0 < 0.2, "dirty release blocked critical path"

        assert reset_started.wait(1.0)
        states = pool.slot_states()
        assert states["shop-0"] is ResourceState.RESETTING
        assert states["red-0"] is ResourceState.AVAILABLE

        # Clean reddit replica is immediately re-acquirable while shopping resets in background.
        with pool.acquire(["reddit"], timeout_s=0.2) as r_lease:
            assert r_lease.urls["reddit"] == "http://10.0.0.2:9999"

        # Shopping cannot be leased while RESETTING.
        with pytest.raises(TimeoutError):
            pool.acquire(["shopping"], timeout_s=0.03)

        allow_finish.set()
        with pool.acquire(["shopping"], timeout_s=2.0) as s_lease:
            assert s_lease.replicas["shopping"].name == "shop-0"
        assert reset_calls == ["shop-0"]
        assert pool.reset_count == 1


def test_replica_pool_unhealthy_skip_and_recovery() -> None:
    should_succeed = {"ok": False}

    def flaky_reset(_spec: ReplicaSpec) -> bool:
        if not should_succeed["ok"]:
            raise RuntimeError("reset boom")
        return True

    specs = [
        ReplicaSpec(key="shop", url="http://10.0.0.1:7770", name="shop-0"),
        ReplicaSpec(key="shop", url="http://10.0.0.2:7770", name="shop-1"),
    ]
    with ReplicaPool(specs, reset_fn=flaky_reset, retry_unhealthy_after_s=0.0) as pool:
        lease0 = pool.acquire(["shop"], timeout_s=1.0)
        first_name = lease0.replicas["shop"].name
        lease0.release(dirty_keys=["shop"])

        deadline = time.monotonic() + 2.0
        while pool.slot_states()[first_name] is not ResourceState.UNHEALTHY and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pool.slot_states()[first_name] is ResourceState.UNHEALTHY
        assert pool.effective_max_parallel(["shop"]) == 1

        # Healthy sibling is leased while first replica is UNHEALTHY.
        with pool.acquire(["shop"], timeout_s=1.0) as lease1:
            assert lease1.replicas["shop"].name != first_name

        # Recover first replica once reset starts succeeding.
        should_succeed["ok"] = True
        assert pool.recover("shop") == 1
        deadline = time.monotonic() + 2.0
        while pool.slot_states()[first_name] is not ResourceState.AVAILABLE and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pool.slot_states()[first_name] is ResourceState.AVAILABLE
        assert pool.effective_max_parallel(["shop"]) == 2


def test_replica_pool_lease_modes_and_url_or_cmd_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. SHARED_RO allows multiple concurrent readers on a single replica without a reset strategy.
    with ReplicaPool([ReplicaSpec(key="wiki", url="http://127.0.0.1:8888", name="wiki-0")], lease_mode=LeaseMode.SHARED_RO) as ro_pool:
        l1 = ro_pool.acquire(["wiki"], timeout_s=0.5)
        l2 = ro_pool.acquire(["wiki"], timeout_s=0.5)
        assert l1.urls["wiki"] == l2.urls["wiki"]
        assert ro_pool.slot_states()["wiki-0"] is ResourceState.LEASED
        l1.release()
        assert ro_pool.slot_states()["wiki-0"] is ResourceState.LEASED
        l2.release()
        assert ro_pool.slot_states()["wiki-0"] is ResourceState.AVAILABLE

    # 2. EPHEMERAL always resets on release; verify explicit reset_url and reset_cmd paths.
    posted: list[str] = []
    monkeypatch.setattr(
        resources.httpx,
        "post",
        lambda url, timeout=120.0: (posted.append(url), httpx.Response(200))[1],
    )
    ran_cmds: list[tuple[str, str]] = []
    monkeypatch.setattr(
        HostExec,
        "run",
        classmethod(lambda cls, host, cmd, timeout_s=60.0: (ran_cmds.append((host, str(cmd))), subprocess.CompletedProcess([str(cmd)], 0, "", ""))[1]),
    )
    specs = [
        ReplicaSpec(key="a", url="http://10.0.0.1:7000", reset_url="http://10.0.0.1:7001/reset", name="a0"),
        ReplicaSpec(key="b", url="http://10.0.0.2:8000", host="node-b", reset_cmd="echo reset", name="b0"),
    ]
    assert specs[0].reset_strategy is ResetStrategy.URL
    assert specs[1].reset_strategy is ResetStrategy.CMD
    with ReplicaPool(specs, lease_mode=LeaseMode.EPHEMERAL) as ep_pool:
        with ep_pool.acquire(["a", "b"], timeout_s=1.0):
            pass
        # Re-acquire waits for background resets to finish and return AVAILABLE.
        with ep_pool.acquire(["a", "b"], timeout_s=2.0):
            pass
        assert posted == ["http://10.0.0.1:7001/reset"]
        assert ran_cmds == [("node-b", "echo reset")]

    # After close(), pool rejects acquire cleanly and close() is idempotent.
    ep_pool.close()
    assert ep_pool.effective_max_parallel(["a"]) == 0
    with pytest.raises(RuntimeError, match="closed"):
        ep_pool.acquire(["a"], timeout_s=0.1)


def test_replica_pool_loads_warm_cluster_json_yaml_env_and_scores_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cluster_payload = {
        "updated_at": "2026-12-20T00:00:00Z",
        "reset_strategy": "noop",
        "telemetry": {
            "node-heavy": {"host": "node-heavy", "cpus": 16, "load1": 14.0, "free_ram_gb": 12.0, "reachable": True},
            "node-idle": {"host": "node-idle", "cpus": 16, "load1": 1.0, "free_ram_gb": 96.0, "reachable": True},
        },
        "replicas": [
            {
                "site": "shopping_admin",
                "host": "node-heavy",
                "ip": "10.0.0.11",
                "slot": 0,
                "port": 21000,
                "health_url": "http://10.0.0.11:21100/health",
                "reset_cmd": "docker restart wa-pool-shopping_admin-heavy-0",
                "container_name": "wa-pool-shopping_admin-heavy-0",
                "ready": True,
                "dirty": False,
                "resetting": False,
            },
            {
                "site": "shopping_admin",
                "host": "node-idle",
                "ip": "10.0.0.12",
                "slot": 0,
                "port": 21010,
                "health_url": "http://10.0.0.12:21110/health",
                "reset_url": "http://10.0.0.12:21110/reset",
                "container_name": "wa-pool-shopping_admin-idle-0",
                "ready": True,
                "dirty": False,
                "resetting": False,
            },
            {
                "site": "reddit",
                "host": "node-idle",
                "ip": "10.0.0.12",
                "slot": 0,
                "port": 23010,
                "container_name": "wa-pool-reddit-idle-0",
                "ready": False,
            },
        ],
    }
    json_path = tmp_path / "instinct_web_cluster.json"
    json_path.write_text(json.dumps(cluster_payload), encoding="utf-8")

    with ReplicaPool.from_file(json_path) as pool:
        assert pool.effective_max_parallel(["shopping_admin"]) == 2
        assert pool.effective_max_parallel(["reddit"]) == 0
        assert pool.slot_states("reddit")["wa-pool-reddit-idle-0"] is ResourceState.UNHEALTHY
        # Reddit inherited top-level reset_strategy="noop", while shopping_admin replicas kept explicit cmd/url.
        assert pool._by_key["reddit"][0].spec.reset_strategy is ResetStrategy.NOOP

        # Telemetry scoring MUST pick lower-load, higher-RAM node-idle first.
        with pool.acquire(["shopping_admin"], timeout_s=1.0) as lease:
            assert lease.replicas["shopping_admin"].host == "node-idle"
            assert lease.urls["shopping_admin"] == "http://10.0.0.12:21010/admin"
            assert lease.replicas["shopping_admin"].health_url == "http://10.0.0.12:21110/health"
            assert lease.replicas["shopping_admin"].reset_url == "http://10.0.0.12:21110/reset"
            assert lease.replicas["shopping_admin"].reset_strategy is ResetStrategy.URL

    # Legacy ctrl_url and allow_noop_reset are rejected loudly (zero compatibility shims).
    with pytest.raises(ValueError, match="ctrl_url was replaced"):
        ReplicaPool.from_config([{"key": "shopping", "url": "http://10.0.0.1:7770", "ctrl_url": "http://10.0.0.1:7771"}])
    with pytest.raises(ValueError, match="allow_noop_reset was replaced"):
        ReplicaPool.from_config({"allow_noop_reset": True, "replicas": []})

    # YAML shorthand config + BENCHRUNNER_RESOURCE_POOL env var (file path & inline JSON).
    yaml_path = tmp_path / "pool.yaml"
    yaml_path.write_text("shopping:\n  - http://127.0.0.1:7770\n  - http://127.0.0.1:7771\nreddit: http://127.0.0.1:9999\n", encoding="utf-8")
    monkeypatch.setenv("BENCHRUNNER_RESOURCE_POOL", str(yaml_path))
    env_pool = ReplicaPool.from_env()
    assert env_pool is not None
    with env_pool:
        assert env_pool.effective_max_parallel(["shopping"]) == 2
        assert env_pool.effective_max_parallel(["shopping", "reddit"]) == 1

    monkeypatch.setenv("BENCHRUNNER_RESOURCE_POOL", json.dumps([{"key": "gitlab", "url": "http://127.0.0.1:8023"}]))
    inline_pool = ReplicaPool.from_env()
    assert inline_pool is not None
    with inline_pool:
        assert inline_pool.has_keys(["gitlab"])

    monkeypatch.delenv("BENCHRUNNER_RESOURCE_POOL", raising=False)
    assert ReplicaPool.from_env() is None


def test_quota_pool_and_cross_process_flock_and_keyed_quota_pool(tmp_path: Path) -> None:
    lock_file = tmp_path / "shared.lock"
    with QuotaPool(cap=1, lock_path=lock_file) as q1, QuotaPool(cap=1, lock_path=lock_file) as q2:
        with q1.acquire(timeout_s=1.0) as lease:
            assert q1.in_use == 1
            # Second QuotaPool on the SAME lock_path sees cross-process/fd flock contention.
            with pytest.raises(TimeoutError):
                q2.acquire(timeout_s=0.05)
            lease.release()
            lease.release()  # idempotent
        assert q1.in_use == 0
        with q2.acquire(timeout_s=0.5):
            assert q2.in_use == 1

    # Real cross-process flock verification with a fast child process holding the lock.
    script = (
        "import fcntl, os, sys, time\n"
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('LOCKED', flush=True)\n"
        "sys.stdin.readline()\n"
        "fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "os.close(fd)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "LOCKED"
        with QuotaPool(cap=1, lock_path=lock_file) as qp:
            with pytest.raises(TimeoutError):
                qp.acquire(timeout_s=0.05)
            assert proc.stdin is not None
            proc.stdin.write("go\n")
            proc.stdin.flush()
            proc.wait(timeout=3.0)
            with qp.acquire(timeout_s=1.0):
                assert qp.in_use == 1
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    # KeyedQuotaPool per-domain caps + atomic rollback on timeout.
    with KeyedQuotaPool(default_cap=1, per_key_caps={"example.com": 2}) as kq:
        assert kq.effective_max_parallel("example.com") == 2
        assert kq.effective_max_parallel("other.org") == 1
        l_other = kq.acquire("other.org", timeout_s=0.5)
        try:
            # Multi-key acquire needing already-held other.org must time out AND roll back example.com!
            with pytest.raises(TimeoutError):
                kq.acquire(["example.com", "other.org"], timeout_s=0.05)
            # Both example.com slots must still be free (zero leak on rollback).
            with kq.acquire("example.com", timeout_s=0.2), kq.acquire("example.com", timeout_s=0.2), pytest.raises(TimeoutError):
                kq.acquire("example.com", timeout_s=0.03)
        finally:
            l_other.release()


def test_host_exec_ssh_docker_labels_and_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        if "ps" in argv:
            return subprocess.CompletedProcess(argv, 0, "cid1\ncid2\n", "")
        if any("MemAvailable" in str(a) for a in argv):
            return subprocess.CompletedProcess(argv, 0, "16 2.50 67108864\n", "")
        return subprocess.CompletedProcess(argv, 0, "ok\n", "")

    monkeypatch.setattr(resources.subprocess, "run", fake_run)

    assert HostExec.is_local("local") and HostExec.is_local("localhost") and not HostExec.is_local("worker-node-7")

    HostExec.docker_run(
        "worker-node-7",
        "nginx:alpine",
        name="demo-1",
        ports={8080: 80},
        env={"FOO": "bar"},
        labels={"benchrunner.owned": "false", "benchrunner.key": "shop"},
    )
    assert calls[-1][:6] == ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", "worker-node-7"]
    # Authority check: benchrunner.owned=true must override caller attempts to set false.
    assert "benchrunner.owned=true" in calls[-1][6]
    assert "benchrunner.key=shop" in calls[-1][6]

    swept = HostExec.sweep_owned_containers("local", label_filter={"benchrunner.key": "shop"})
    assert swept == ["cid1", "cid2"]
    assert any("label=benchrunner.owned=true" in arg for arg in calls[-2])
    assert calls[-1] == ["docker", "rm", "-f", "cid1", "cid2"]

    tel = HostExec.probe_host("worker-node-7")
    assert tel == HostTelemetry(host="worker-node-7", cpus=16, load1=2.5, free_ram_gb=64.0, reachable=True)
    assert tel.load_ratio == pytest.approx(2.5 / 16)


def test_is_har_mutating_filters_readonly_and_detects_writes() -> None:
    site = "http://10.0.0.12:22000"
    readonly_entries = [
        {"request": {"method": "GET", "url": f"{site}/cart/add"}},
        {"request": {"method": "HEAD", "url": f"{site}/checkout"}},
        {"request": {"method": "OPTIONS", "url": f"{site}/api/orders"}},
        {"request": {"method": "POST", "url": "http://other-host:22000/cart/add"}},
        {"request": {"method": "POST", "url": f"{site}/customer/account/loginPost/"}},
        {"request": {"method": "POST", "url": f"{site}/login"}},
        {"request": {"method": "POST", "url": f"{site}/telemetry/events"}},
        {"request": {"method": "POST", "url": f"{site}/heartbeat"}},
        {"request": {"method": "POST", "url": f"{site}/graphql", "postData": {"text": '{"query":"query { viewer { id } }"}'}}},
    ]
    assert not is_har_mutating(readonly_entries, site)

    assert is_har_mutating([{"request": {"method": "POST", "url": f"{site}/checkout/cart/add"}}], site)
    assert is_har_mutating([{"request": {"method": "DELETE", "url": f"{site}/api/v1/posts/42"}}], site)
    assert is_har_mutating(
        [{"request": {"method": "POST", "url": f"{site}/graphql", "postData": {"text": '{"query":"mutation { createItem }"}'}}}],
        site,
    )


def test_provider_quota_registry_sharing_and_isolation() -> None:
    reset_provider_quotas()
    kh = hash_api_key("sk-test-secret-123")
    assert kh and "sk-test" not in kh
    assert hash_api_key("   ") == ""

    lim_a = get_provider_limit("OpenAI", "https://api.example.test/v1/", kh, "gpt-5")
    lim_b = get_provider_limit("openai", "https://api.example.test/v1", kh, "gpt-5")
    lim_other_model = get_provider_limit("openai", "https://api.example.test/v1", kh, "gpt-5-mini")
    lim_other_key = get_provider_limit("openai", "https://api.example.test/v1", hash_api_key("sk-other"), "gpt-5")

    assert lim_a is lim_b
    assert lim_a is not lim_other_model
    assert lim_a is not lim_other_key

    # Standalone registry also works independently and supports reset().
    reg = ProviderQuotaRegistry()
    r1 = reg.get("anthropic", "https://api.anthropic.com", kh, "claude-sonnet", max_limit=32)
    assert len(reg) == 1 and r1.max_limit == 32
    reg.reset()
    assert len(reg) == 0
    reset_provider_quotas()


def test_limit_phase_fsm_and_unbounded_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))

    # 1. Explicit LimitPhase transitions & scaling beyond old hardcoded 64 cap.
    gate = ProviderLimit(initial_limit=64)
    assert gate.phase is LimitPhase.SLOW_START and gate.limit == 64 and gate.max_limit is None

    # Invalid transitions rejected cleanly.
    with gate._condition, pytest.raises(ValueError, match="invalid ProviderLimit transition"):
        gate._transition(LimitPhase.AIMD)

    # Simulate 64 full-window successes in SLOW_START -> doubles 64 -> 128!
    with gate._condition:
        for _ in range(64):
            gate._active = 64
            gate._release(gate._epoch, True)
        assert gate.limit == 128 and gate.phase is LimitPhase.SLOW_START

    # Congestion signal transitions SLOW_START -> COOLDOWN and halves 128 -> 64.
    gate.send(lambda: httpx.Response(429, headers={"Retry-After": "1"}))
    assert gate.phase is LimitPhase.COOLDOWN and gate.limit == 64

    with gate._condition, pytest.raises(ValueError, match="invalid ProviderLimit transition"):
        gate._transition(LimitPhase.SLOW_START)

    # After cooldown elapses, next admitted call transitions COOLDOWN -> AIMD.
    now += 1.0
    assert gate.send(lambda: httpx.Response(200)).is_success
    assert gate.phase is LimitPhase.AIMD

    with gate._condition, pytest.raises(ValueError, match="invalid ProviderLimit transition"):
        gate._transition(LimitPhase.SLOW_START)

    # 2. Explicit max_limit ceiling is respected.
    capped = ProviderLimit(initial_limit=4, max_limit=8)
    with capped._condition:
        for _ in range(4):
            capped._active = 4
            capped._release(capped._epoch, True)
        assert capped.limit == 8
        for _ in range(8):
            capped._active = 8
            capped._release(capped._epoch, True)
        assert capped.limit == 8


def test_window_phase_fsm_and_heterogeneous_frankenstein_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = SimpleNamespace(cpus=8, start=4, now=0.0, load="")
    machine.pressure = lambda: machine.load
    monkeypatch.setattr(parallelism, "Host", lambda: machine)
    monkeypatch.setattr(parallelism, "time", SimpleNamespace(monotonic=lambda: machine.now))

    # 1. FIXED window stays FIXED and rejects transitions.
    fixed = TrialWindow(workers=4, demand=20)
    assert fixed.phase is WindowPhase.FIXED
    with pytest.raises(ValueError, match="invalid TrialWindow transition"):
        fixed._transition(WindowPhase.PROBING)

    # 2. Heterogeneous Frankenstein bug fix:
    #    Intermittent active < limit completions (from capped/slow benches) and unhealthy completions
    #    on another bench MUST NOT wipe accumulated full-wave samples or stall growth at host.start.
    win = TrialWindow(None, 80)
    assert win.phase is WindowPhase.PROBING and win.limit == 4

    # Under-utilized single benchmark alone must NOT grow window.
    for _ in range(6):
        win.completed(2, "fast", 1.0, healthy=True)
    assert win.limit == 4

    # Full-wave samples survive interleaved partial-wave & other-bench unhealthy completions!
    win.completed(4, "fast", 1.0, healthy=True)
    win.completed(4, "fast", 1.0, healthy=True)
    win.completed(3, "capped_web", 8.0, healthy=True)  # previously wiped all samples!
    win.completed(4, "flaky_api", 2.0, healthy=False)  # clears only flaky_api, not fast!
    win.completed(4, "fast", 1.0, healthy=True)
    win.completed(4, "fast", 1.0, healthy=True)
    assert win.limit == 5 and win.phase is WindowPhase.PROBING

    # 3. Throughput regression transitions PROBING -> COOLDOWN -> PROBING.
    for _ in range(5):
        win.completed(5, "slow", 10.0, healthy=True)
    assert win.limit == 6 and win.phase is WindowPhase.PROBING
    for _ in range(6):
        win.completed(6, "slow", 20.0, healthy=True)
    assert win.limit == 5 and win.phase is WindowPhase.COOLDOWN

    with pytest.raises(ValueError, match="invalid TrialWindow transition"):
        win._transition(WindowPhase.FIXED)

    # Host pressure during COOLDOWN transitions COOLDOWN -> BACKPRESSURE.
    machine.load = "memory"
    machine.now += 1.0
    win.completed(5, "slow", 1.0, healthy=True)
    assert win.limit == 2 and win.phase is WindowPhase.BACKPRESSURE

    # Clearing pressure and waiting past cooldown transitions BACKPRESSURE -> PROBING.
    machine.load = ""
    machine.now += 2.0
    win.completed(2, "slow", 1.0, healthy=True)
    assert win.phase is WindowPhase.PROBING

    # Starting under host pressure initializes directly in BACKPRESSURE at limit=1.
    machine.load = "memory"
    pressured = TrialWindow(None, 20)
    assert pressured.phase is WindowPhase.BACKPRESSURE and pressured.limit == 1


def test_replica_pool_auto_recovery_and_quota_close_wakes_waiters() -> None:
    attempts = {"n": 0}

    def recover_on_second(_spec: ReplicaSpec) -> bool:
        attempts["n"] += 1
        return attempts["n"] >= 2

    # Start with ready=False -> UNHEALTHY; acquire() opportunistically triggers recovery once cooldown elapsed.
    spec = ReplicaSpec(key="site", url="http://127.0.0.1:8000", name="s0", meta={"ready": False})
    with ReplicaPool([spec], reset_fn=recover_on_second, retry_unhealthy_after_s=0.0) as pool:
        assert pool.slot_states()["s0"] is ResourceState.UNHEALTHY
        with pool.acquire(["site"], timeout_s=2.0) as lease:
            assert lease.urls["site"] == "http://127.0.0.1:8000"
        assert attempts["n"] >= 2

    # QuotaPool.close() wakes blocked threads promptly with RuntimeError.
    qp = QuotaPool(cap=1)
    held = qp.acquire(timeout_s=1.0)
    errors: list[Exception] = []

    def waiter() -> None:
        try:
            qp.acquire(timeout_s=5.0)
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.02)
    qp.close()
    t.join(timeout=1.0)
    held.release()
    assert not t.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)


def test_replica_spec_reset_strategy_invariants_and_strict_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit `ResetStrategy` rejects ambiguous/invalid configs and never silently succeeds on `NONE`."""
    # Invalid / ambiguous combinations fail at construction time.
    with pytest.raises(ValueError, match="not both"):
        ReplicaSpec(key="s", url="http://10.0.0.1:7770", reset_cmd="echo ok", reset_url="http://10.0.0.1:7771/reset")
    with pytest.raises(ValueError, match="requires non-empty reset_cmd"):
        ReplicaSpec(key="s", url="http://10.0.0.1:7770", reset_strategy=ResetStrategy.CMD)
    with pytest.raises(ValueError, match="requires non-empty reset_url"):
        ReplicaSpec(key="s", url="http://10.0.0.1:7770", reset_strategy=ResetStrategy.URL)
    with pytest.raises(ValueError, match="cannot be combined"):
        ReplicaSpec(key="s", url="http://10.0.0.1:7770", reset_strategy=ResetStrategy.NOOP, reset_cmd="echo ok")
    with pytest.raises(ValueError, match="cannot be combined"):
        ReplicaSpec(key="s", url="http://10.0.0.1:7770", reset_strategy=ResetStrategy.NOOP, reset_url="http://10.0.0.1:7771/reset")

    posted: list[str] = []
    monkeypatch.setattr(
        resources.httpx,
        "post",
        lambda url, timeout=120.0: (posted.append(url), httpx.Response(200))[1],
    )
    ran_cmds: list[tuple[str, str]] = []
    monkeypatch.setattr(
        HostExec,
        "run",
        classmethod(lambda cls, host, cmd, timeout_s=60.0: (ran_cmds.append((host, str(cmd))), subprocess.CompletedProcess([str(cmd)], 0, "", ""))[1]),
    )

    cmd_spec = ReplicaSpec(
        key="shopping",
        url="http://10.0.0.1:21000",
        host="node-2",
        health_url="http://10.0.0.1:21100/health",
        reset_cmd="docker restart shop-0",
        name="shop-0",
    )
    assert cmd_spec.reset_strategy is ResetStrategy.CMD
    bare_spec = ReplicaSpec(key="classifieds", url="http://10.0.0.1:24000", host="node-2", name="cls-0")
    assert bare_spec.reset_strategy is ResetStrategy.NONE
    noop_spec = ReplicaSpec(key="classifieds", url="http://10.0.0.1:24000", host="node-2", name="cls-noop", reset_strategy=ResetStrategy.NOOP)

    with ReplicaPool([cmd_spec, bare_spec]) as pool:
        # 1. Explicit CMD strategy invokes HostExec.run and never posts to health_url.
        with pool.acquire(["shopping"], timeout_s=1.0) as lease:
            lease.mark_dirty("shopping")
        with pool.acquire(["shopping"], timeout_s=2.0):
            pass
        assert posted == []
        assert ran_cmds == [("node-2", "docker restart shop-0")]

        # 2. ResetStrategy.NONE on WARM_RESETTABLE never silently claims success.
        with pool.acquire(["classifieds"], timeout_s=1.0) as lease:
            lease.mark_dirty("classifieds")
        deadline = time.monotonic() + 2.0
        while pool.slot_states()["cls-0"] is not ResourceState.UNHEALTHY and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pool.slot_states()["cls-0"] is ResourceState.UNHEALTHY
        assert pool.recover("classifieds") == 0

    # 3. Explicit ResetStrategy.NOOP restores clean availability cleanly.
    with ReplicaPool([noop_spec]) as noop_pool:
        with noop_pool.acquire(["classifieds"], timeout_s=1.0) as lease:
            lease.mark_dirty("classifieds")
        with noop_pool.acquire(["classifieds"], timeout_s=2.0):
            pass
        assert noop_pool.reset_count == 1


def test_replica_pool_preflight_real_http_and_failure_modes() -> None:
    """`ReplicaPool.preflight()` probes real HTTP endpoints and fails fast on closed, missing keys, bad reset, and unreachable hosts."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _HealthHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/health")
                self.end_headers()
            elif self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"down")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        ok_specs = [
            ReplicaSpec(key="shop", url=f"{base}/app", health_url=f"{base}/health", reset_strategy=ResetStrategy.NOOP, name="shop-0"),
            ReplicaSpec(key="reddit", url=f"{base}/redirect", reset_cmd="true", name="red-0"),
        ]
        with ReplicaPool(ok_specs) as pool:
            rep = pool.preflight(["shop", "reddit"], timeout_s=2.0)
            assert isinstance(rep, PreflightReport)
            assert rep.ok and rep.checked_keys == ("reddit", "shop") and not rep.errors

            # Missing required key fails fast with Misconfigured.
            with pytest.raises(Misconfigured, match="missing required replica key\\(s\\): gitlab"):
                pool.preflight(["shop", "gitlab"], timeout_s=2.0)

        # Closed pool fails preflight.
        closed_rep = pool.preflight(["shop"], raise_on_error=False)
        assert not closed_rep.ok and any("closed" in e for e in closed_rep.errors)

        # Missing reset strategy under WARM_RESETTABLE/EPHEMERAL fails preflight, but SHARED_RO allows NONE.
        no_reset = ReplicaSpec(key="wiki", url=f"{base}/health", name="wiki-0")
        with ReplicaPool([no_reset], lease_mode=LeaseMode.WARM_RESETTABLE) as warm_bad:
            rep_bad = warm_bad.preflight(["wiki"], raise_on_error=False)
            assert not rep_bad.ok and rep_bad.invalid_reset == ("wiki-0",)
            with pytest.raises(Misconfigured, match="reset_strategy='none'"):
                warm_bad.preflight(["wiki"])
        with ReplicaPool([no_reset], lease_mode=LeaseMode.SHARED_RO) as ro_ok:
            assert ro_ok.preflight(["wiki"]).ok

        # Unreachable replica (HTTP 503 and dead port) fails reachability probe; check_reachability=False skips HTTP.
        bad_specs = [
            ReplicaSpec(key="bad_http", url=f"{base}/down", reset_strategy=ResetStrategy.NOOP, name="bad-503"),
            ReplicaSpec(key="dead_port", url="http://127.0.0.1:1", reset_strategy=ResetStrategy.NOOP, name="dead-1"),
        ]
        with ReplicaPool(bad_specs) as bad_pool:
            rep_unreach = bad_pool.preflight(["bad_http", "dead_port"], timeout_s=1.0, raise_on_error=False)
            assert not rep_unreach.ok
            assert rep_unreach.unreachable == ("bad-503", "dead-1")
            assert any("HTTP 503" in e for e in rep_unreach.errors)
            assert bad_pool.preflight(["bad_http", "dead_port"], check_reachability=False).ok
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_lease_policy_and_trial_lease_manager_atomic_rollback_and_dirty_all(tmp_path: Path) -> None:
    """Single-owner `LeasePolicy` & `TrialLeaseManager` share precedence, rollback atomically, and mark dirty safely."""
    resets: list[str] = []
    rpool = ReplicaPool(
        [
            ReplicaSpec(key="shopping", url="http://127.0.0.1:19001", name="shop-0"),
            ReplicaSpec(key="shopping", url="http://127.0.0.1:19002", name="shop-1"),
            ReplicaSpec(key="reddit", url="http://127.0.0.1:19003", name="red-0"),
        ],
        reset_fn=lambda spec: (resets.append(spec.name), True)[1],
        probe_fn=lambda _spec, _t: True,
    )
    with rpool:
        # 1. Precedence: slice override > ReplicaPool > benchmark.max_parallel; partial pool still sets uses_replica_pool=True.
        pol_pool = LeasePolicy.resolve(
            benchmark_max_parallel=1,
            resource_pool=rpool,
            case_resource_keys=[("shopping",), ("gitlab",)],
            serial_lock_path=tmp_path / "wa.lock",
        )
        assert pol_pool.uses_replica_pool is True
        assert pol_pool.matched_keys == ("shopping",)
        assert pol_pool.required_keys == ("gitlab", "shopping")
        assert pol_pool.effective_max_parallel == 2
        assert pol_pool.uses_serial_lock is False

        pol_override = LeasePolicy.resolve(
            benchmark_max_parallel=1,
            max_parallel_override=1,
            resource_pool=rpool,
            case_resource_keys=[("shopping",)],
        )
        assert pol_override.uses_replica_pool is True
        assert pol_override.effective_max_parallel == 1

        pol_serial = LeasePolicy.resolve(
            benchmark_max_parallel=1,
            resource_pool=None,
            serial_lock_path=tmp_path / "serial.lock",
        )
        assert pol_serial.uses_replica_pool is False
        assert pol_serial.effective_max_parallel == 1
        assert pol_serial.uses_serial_lock is True

        # 2. Atomic rollback: when ReplicaPool is exhausted, TrialLeaseManager rolls back QuotaPool & KeyedQuotaPool cleanly.
        with TrialLeaseManager.for_benchmark(
            benchmark_max_parallel=1,
            max_parallel_override=1,
            resource_pool=rpool,
            case_resource_keys=[("reddit",)],
            has_keyed_quota=True,
        ) as mgr:
            held_red = rpool.acquire(["reddit"], timeout_s=0.5)
            try:
                with pytest.raises(TimeoutError):
                    mgr.acquire(resource_keys=("reddit",), quota_key="dom-a", timeout_s=0.0)
                with pytest.raises(TimeoutError):
                    mgr.acquire(resource_keys=("reddit",), quota_key="dom-a", timeout_s=0.03)
                assert mgr._serial_pool is not None and mgr._serial_pool.in_use == 0
                assert mgr._keyed_quota is not None
                with mgr._keyed_quota.acquire("dom-a", timeout_s=0.1):
                    pass  # zero leaked quota slot after rollback
            finally:
                held_red.release()

            # 3. Context-manager abnormal exit & dirty_all=True both mark all leased keys dirty and release idempotently.
            with pytest.raises(RuntimeError, match="boom"), mgr.acquire(resource_keys=("reddit",), quota_key="dom-a", timeout_s=0.5) as tl:
                assert isinstance(tl, TrialLease) and tl.resource_lease is not None
                raise RuntimeError("boom")
            with rpool.acquire(["reddit"], timeout_s=2.0):
                pass
            assert resets == ["red-0"]

            tl2 = mgr.acquire(resource_keys=("reddit",), quota_key="dom-a", timeout_s=1.0)
            tl2.release(dirty_all=True)
            tl2.release(dirty_all=True)  # idempotent
            with rpool.acquire(["reddit"], timeout_s=2.0):
                pass
            assert resets == ["red-0", "red-0"]
