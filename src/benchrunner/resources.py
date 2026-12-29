"""Explicit-FSM resource pools, host execution, HAR mutation detection, and shared provider quotas."""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import hashlib
import json
import os
import shlex
import socket
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml

from .limits import ProviderLimit
from .types import Misconfigured


class ResourceState(StrEnum):
    """Explicit lifecycle state for a managed resource replica."""

    AVAILABLE = "available"
    LEASED = "leased"
    RESETTING = "resetting"
    UNHEALTHY = "unhealthy"
    CLOSED = "closed"


_VALID_RESOURCE_TRANSITIONS: dict[ResourceState, frozenset[ResourceState]] = {
    ResourceState.AVAILABLE: frozenset({ResourceState.LEASED, ResourceState.RESETTING, ResourceState.UNHEALTHY, ResourceState.CLOSED}),
    ResourceState.LEASED: frozenset({ResourceState.AVAILABLE, ResourceState.RESETTING, ResourceState.UNHEALTHY, ResourceState.CLOSED}),
    ResourceState.RESETTING: frozenset({ResourceState.AVAILABLE, ResourceState.UNHEALTHY, ResourceState.CLOSED}),
    ResourceState.UNHEALTHY: frozenset({ResourceState.RESETTING, ResourceState.CLOSED}),
    ResourceState.CLOSED: frozenset(),
}


class LeaseMode(StrEnum):
    """Concurrency and reset semantics for a ReplicaPool."""

    SHARED_RO = "shared_ro"
    EPHEMERAL = "ephemeral"
    WARM_RESETTABLE = "warm_resettable"


class ResetStrategy(StrEnum):
    """Explicit reset mechanism for a managed external resource replica."""

    CMD = "cmd"
    URL = "url"
    NOOP = "noop"
    NONE = "none"


@dataclass(frozen=True)
class HostTelemetry:
    """Host-agnostic CPU load and memory snapshot used for replica placement."""

    host: str
    cpus: int = 1
    load1: float = 0.0
    free_ram_gb: float = 0.0
    reachable: bool = True

    @property
    def load_ratio(self) -> float:
        return self.load1 / max(1, self.cpus)


@dataclass(frozen=True)
class ReplicaSpec:
    """Immutable address, health probe, and explicit reset metadata for one external resource replica."""

    key: str
    url: str
    host: str = "local"
    port: int = 0
    name: str = ""
    health_url: str = ""
    reset_strategy: ResetStrategy = ResetStrategy.NONE
    reset_cmd: str = ""
    reset_url: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        strategy = ResetStrategy(self.reset_strategy)
        cmd = self.reset_cmd.strip()
        rurl = self.reset_url.strip()
        hurl = self.health_url.strip()
        label = self.name or self.key
        if cmd and rurl:
            raise ValueError(f"replica {label!r}: specify either reset_cmd or reset_url, not both")
        if strategy is ResetStrategy.NONE:
            if cmd:
                strategy = ResetStrategy.CMD
            elif rurl:
                strategy = ResetStrategy.URL
        elif strategy is ResetStrategy.CMD and not cmd:
            raise ValueError(f"replica {label!r}: reset_strategy='cmd' requires non-empty reset_cmd")
        elif strategy is ResetStrategy.URL and not rurl:
            raise ValueError(f"replica {label!r}: reset_strategy='url' requires non-empty reset_url")
        elif strategy is ResetStrategy.NOOP and (cmd or rurl):
            raise ValueError(f"replica {label!r}: reset_strategy='noop' cannot be combined with reset_cmd or reset_url")
        object.__setattr__(self, "reset_strategy", strategy)
        object.__setattr__(self, "reset_cmd", cmd)
        object.__setattr__(self, "reset_url", rurl)
        object.__setattr__(self, "health_url", hurl)


@dataclass(frozen=True)
class PreflightReport:
    """Fail-fast validation result for a ReplicaPool before Trial #1."""

    ok: bool
    checked_keys: tuple[str, ...] = ()
    missing_keys: tuple[str, ...] = ()
    invalid_reset: tuple[str, ...] = ()
    unreachable: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def _remaining(deadline: float | None, message: str) -> float | None:
    if deadline is None:
        return None
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError(message)
    return rem


class QuotaLease:
    """Idempotent context-manager lease returned by QuotaPool and KeyedQuotaPool."""

    def __init__(self, release_fn: Callable[[], None]) -> None:
        self._release_fn = release_fn
        self._lock = threading.Lock()
        self.released = False

    def release(self) -> None:
        with self._lock:
            if self.released:
                return
            self.released = True
        self._release_fn()

    def __enter__(self) -> QuotaLease:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class QuotaPool:
    """Thread-safe concurrency pool with optional cross-process `fcntl.flock` enforcement."""

    def __init__(self, cap: int, lock_path: Path | None = None) -> None:
        if cap < 1:
            raise ValueError(f"cap must be >= 1, got {cap}")
        self.cap = int(cap)
        self._lock_path = Path(lock_path) if lock_path is not None else None
        self._cond = threading.Condition()
        self._in_use = 0
        self._closed = False

    @property
    def in_use(self) -> int:
        with self._cond:
            return self._in_use

    def _acquire_flock(self, deadline: float | None) -> int:
        assert self._lock_path is not None
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        paths = [self._lock_path] if self.cap == 1 else [self._lock_path.with_name(f"{self._lock_path.name}.{i}") for i in range(self.cap)]
        while True:
            if self._closed:
                raise RuntimeError("QuotaPool is closed")
            for path in paths:
                fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fd
                except BlockingIOError:
                    os.close(fd)
                except BaseException:
                    os.close(fd)
                    raise
            rem = _remaining(deadline, f"timed out acquiring cross-process lock {self._lock_path}")
            time.sleep(0.02 if rem is None else min(0.02, rem))

    def acquire(self, timeout_s: float | None = None) -> QuotaLease:
        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._in_use >= self.cap and not self._closed:
                self._cond.wait(timeout=_remaining(deadline, f"timed out waiting for QuotaPool(cap={self.cap})"))
            if self._closed:
                raise RuntimeError("QuotaPool is closed")
            self._in_use += 1
        fd: int | None = None
        if self._lock_path is not None:
            try:
                fd = self._acquire_flock(deadline)
            except BaseException:
                self._release_slot(None)
                raise
        return QuotaLease(lambda: self._release_slot(fd))

    def _release_slot(self, fd: int | None) -> None:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        with self._cond:
            self._in_use = max(0, self._in_use - 1)
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def __enter__(self) -> QuotaPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class KeyedQuotaPool:
    """Per-key concurrency limiter (e.g., per-domain live-web caps for online_mind2web)."""

    def __init__(self, default_cap: int = 1, per_key_caps: Mapping[str, int] | None = None, *, lock_dir: Path | None = None) -> None:
        if default_cap < 1:
            raise ValueError(f"default_cap must be >= 1, got {default_cap}")
        self._default_cap = int(default_cap)
        self._per_key_caps = {str(k): int(v) for k, v in (per_key_caps or {}).items()}
        if any(v < 1 for v in self._per_key_caps.values()):
            raise ValueError("per-key caps must all be >= 1")
        self._lock_dir = Path(lock_dir) if lock_dir is not None else None
        self._lock = threading.Lock()
        self._pools: dict[str, QuotaPool] = {}
        self._closed = False

    def cap_for(self, key: str) -> int:
        return self._per_key_caps.get(key, self._default_cap)

    def effective_max_parallel(self, key: str) -> int:
        return self.cap_for(key)

    def _pool_for(self, key: str) -> QuotaPool:
        with self._lock:
            if self._closed:
                raise RuntimeError("KeyedQuotaPool is closed")
            if key not in self._pools:
                lock_path = self._lock_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.lock" if self._lock_dir else None
                self._pools[key] = QuotaPool(self.cap_for(key), lock_path=lock_path)
            return self._pools[key]

    def acquire(self, keys: str | Sequence[str], *, timeout_s: float | None = None) -> QuotaLease:
        ordered = [keys] if isinstance(keys, str) else sorted({k for k in keys if k})
        if not ordered:
            return QuotaLease(lambda: None)
        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))
        held: list[QuotaLease] = []
        try:
            for key in ordered:
                rem = _remaining(deadline, f"timed out acquiring keyed quota {key!r}") if held else (None if deadline is None else max(0.0, deadline - time.monotonic()))
                held.append(self._pool_for(key).acquire(timeout_s=rem))
        except BaseException:
            for lease in reversed(held):
                lease.release()
            raise

        def _release_all() -> None:
            for lease in reversed(held):
                lease.release()

        return held[0] if len(held) == 1 else QuotaLease(_release_all)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pools = list(self._pools.values())
        for pool in pools:
            pool.close()

    def __enter__(self) -> KeyedQuotaPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class HostExec:
    """Thin local / SSH command executor, labeled Docker helpers, and host telemetry probe."""

    OWNED_LABEL_KEY = "benchrunner.owned"
    OWNED_LABEL = "benchrunner.owned=true"
    _LOCAL_HOSTS = frozenset({"", "local", "localhost", "127.0.0.1"})

    @classmethod
    def is_local(cls, host: str) -> bool:
        return host.strip().lower() in cls._LOCAL_HOSTS

    @classmethod
    def run(cls, host: str, cmd: str | Sequence[str], *, timeout_s: float = 60.0) -> subprocess.CompletedProcess[str]:
        if cls.is_local(host):
            argv = ["bash", "-lc", cmd] if isinstance(cmd, str) else list(cmd)
        else:
            argv = ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", host, cmd if isinstance(cmd, str) else shlex.join(cmd)]
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)

    @classmethod
    def docker_run(
        cls, host: str, image: str, *, name: str = "", ports: Mapping[int, int] | None = None,
        env: Mapping[str, str] | None = None, labels: Mapping[str, str] | None = None,
        extra_args: Sequence[str] = (), timeout_s: float = 120.0,
    ) -> subprocess.CompletedProcess[str]:
        argv = ["docker", "run", "-d", *(["--name", name] if name else [])]
        for k, v in {**(labels or {}), cls.OWNED_LABEL_KEY: "true"}.items():
            argv += ["--label", f"{k}={v}"]
        for hp, cp in (ports or {}).items():
            argv += ["-p", f"{hp}:{cp}"]
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        return cls.run(host, [*argv, *extra_args, image], timeout_s=timeout_s)

    @classmethod
    def docker_rm(cls, host: str, *names: str, timeout_s: float = 30.0) -> subprocess.CompletedProcess[str]:
        return cls.run(host, ["docker", "rm", "-f", *names], timeout_s=timeout_s) if names else subprocess.CompletedProcess(["docker", "rm", "-f"], 0, "", "")

    @classmethod
    def sweep_owned_containers(cls, host: str, *, label_filter: Mapping[str, str] | None = None, timeout_s: float = 60.0) -> list[str]:
        filters = ["--filter", f"label={cls.OWNED_LABEL}"]
        for k, v in (label_filter or {}).items():
            filters += ["--filter", f"label={k}={v}"]
        listed = cls.run(host, ["docker", "ps", "-aq", *filters], timeout_s=timeout_s)
        ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()] if listed.returncode == 0 else []
        if ids:
            cls.docker_rm(host, *ids, timeout_s=timeout_s)
        return ids

    @classmethod
    def probe_host(cls, host: str, *, timeout_s: float = 10.0) -> HostTelemetry:
        script = (
            "cpus=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1); "
            "load1=$(awk '{print $1}' /proc/loadavg 2>/dev/null || echo 0); "
            "avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0); "
            'echo "$cpus $load1 $avail_kb"'
        )
        try:
            res = cls.run(host, script, timeout_s=timeout_s)
            parts = res.stdout.strip().split()
            if res.returncode != 0 or len(parts) < 3:
                return HostTelemetry(host=host, reachable=False)
            return HostTelemetry(host=host, cpus=max(1, int(parts[0])), load1=float(parts[1]), free_ram_gb=round(float(parts[2]) / 1048576.0, 2))
        except Exception:
            return HostTelemetry(host=host, reachable=False)


_READONLY_POST_HINTS = (
    "/login", "/sign_in", "/customer/account/loginpost", "/graphql", "/search", "/admin/mui/",
    "/admin/reports/", "/admin/admin/index", "/customer/section/load", "page=login", "page=search",
    "/telemetry", "/heartbeat", "/health",
)


def is_har_mutating(entries: Sequence[Mapping[str, Any]], site_url: str) -> bool:
    """Return True if HAR trace contains a non-readonly request targeting `site_url`."""
    target_host = urlparse(site_url).netloc.lower()
    if not target_host:
        return False
    for entry in entries:
        req = entry.get("request")
        if not isinstance(req, Mapping) or str(req.get("method") or "GET").upper() in ("GET", "HEAD", "OPTIONS"):
            continue
        parsed = urlparse(str(req.get("url") or ""))
        if parsed.netloc.lower() != target_host:
            continue
        path_q = f"{parsed.path}?{parsed.query}".lower() if parsed.query else parsed.path.lower()
        if any(hint in path_q for hint in _READONLY_POST_HINTS):
            if "/graphql" in path_q and "mutation" in str((req.get("postData") or {}).get("text") or "").lower():
                return True
            continue
        return True
    return False


@dataclass
class _Slot:
    slot_id: str
    spec: ReplicaSpec
    state: ResourceState = ResourceState.AVAILABLE
    readers: int = 0
    unhealthy_since: float = 0.0


class ResourceLease:
    """Thread-safe context manager holding atomically acquired replicas from a ReplicaPool."""

    def __init__(self, pool: ReplicaPool, slots: Mapping[str, _Slot]) -> None:
        self._pool = pool
        self._slots = dict(slots)
        self._dirty: set[str] = set()
        self._released = False
        self.replicas: dict[str, ReplicaSpec] = {k: s.spec for k, s in self._slots.items()}
        self.urls: dict[str, str] = {k: s.spec.url for k, s in self._slots.items()}

    @property
    def released(self) -> bool:
        with self._pool._cond:
            return self._released

    @property
    def dirty_keys(self) -> frozenset[str]:
        with self._pool._cond:
            return frozenset(self._dirty)

    def mark_dirty(self, *keys: str) -> None:
        with self._pool._cond:
            for key in (keys or tuple(self._slots)):
                if key in self._slots:
                    self._dirty.add(key)

    def release(self, dirty_keys: Iterable[str] = ()) -> None:
        self._pool.release(self, dirty_keys=dirty_keys)

    def __enter__(self) -> ResourceLease:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


def _parse_spec(
    entry: ReplicaSpec | Mapping[str, Any],
    *,
    default_reset_strategy: ResetStrategy | None = None,
) -> ReplicaSpec:
    if isinstance(entry, ReplicaSpec):
        return entry
    if "ctrl_url" in entry:
        raise ValueError("ctrl_url was replaced by explicit health_url and reset_url/reset_cmd")
    key = str(entry.get("key") or entry.get("site") or "").strip()
    if not key:
        raise ValueError(f"replica entry missing 'key' or 'site': {entry!r}")
    host = str(entry.get("host") or "local").strip() or "local"
    ip = str(entry.get("ip") or ("127.0.0.1" if HostExec.is_local(host) else host)).strip()
    port = int(entry.get("port") or 0)
    url = str(entry.get("url") or entry.get("base_url") or "").strip()
    if not url and port > 0:
        url = f"http://{ip}:{port}{entry.get('path') or ('/admin' if key == 'shopping_admin' else '')}"
    if not url:
        raise ValueError(f"replica entry for {key!r} missing 'url' or 'port': {entry!r}")
    health_url = str(entry.get("health_url") or "").strip()
    reset_cmd = str(entry.get("reset_cmd") or "").strip()
    reset_url = str(entry.get("reset_url") or "").strip()
    raw_strategy = entry.get("reset_strategy")
    if raw_strategy is not None and str(raw_strategy).strip():
        strategy = ResetStrategy(str(raw_strategy).strip())
    elif not reset_cmd and not reset_url and default_reset_strategy is not None:
        strategy = default_reset_strategy
    else:
        strategy = ResetStrategy.NONE
    meta = {
        **{k: entry[k] for k in ("ip", "slot", "ready", "dirty", "resetting") if k in entry},
        **dict(entry.get("meta") or {}),
    }
    return ReplicaSpec(
        key=key,
        url=url,
        host=host,
        port=port,
        name=str(entry.get("name") or entry.get("container_name") or "").strip(),
        health_url=health_url,
        reset_strategy=strategy,
        reset_cmd=reset_cmd,
        reset_url=reset_url,
        meta=meta,
    )


def _default_probe(spec: ReplicaSpec, timeout_s: float) -> tuple[bool, str]:
    target = spec.health_url or spec.url
    try:
        resp = httpx.get(target, timeout=timeout_s, follow_redirects=True)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return (resp.status_code < 400), f"HTTP {resp.status_code}"


# Called with a replica's URL after it was restored and before anyone can lease it, to drop what was remembered about it.
REPLICA_RESET_HOOKS: list[Callable[[str], None]] = []


class ReplicaPool:
    """Host-agnostic replica lease pool with explicit ResourceState FSM, preflight, and async background resets."""

    def __init__(
        self,
        replicas: Sequence[ReplicaSpec | Mapping[str, Any]] = (),
        *,
        lease_mode: LeaseMode = LeaseMode.WARM_RESETTABLE,
        reset_fn: Callable[[ReplicaSpec], Any] | None = None,
        probe_fn: Callable[[ReplicaSpec, float], tuple[bool, str] | bool] | None = None,
        telemetry: Mapping[str, HostTelemetry | Mapping[str, Any]] | None = None,
        max_resets_per_host: int = 2,
        reset_timeout_s: float = 120.0,
        retry_unhealthy_after_s: float = 5.0,
    ) -> None:
        if max_resets_per_host < 1:
            raise ValueError("max_resets_per_host must be >= 1")
        self._cond = threading.Condition()
        self._lease_mode = LeaseMode(lease_mode)
        self._reset_fn = reset_fn
        self._probe_fn = probe_fn
        self._max_resets_per_host = int(max_resets_per_host)
        self._reset_timeout_s = float(reset_timeout_s)
        self._retry_unhealthy_after_s = float(retry_unhealthy_after_s)
        self._host_reset_sems: dict[str, threading.Semaphore] = {}
        self._reset_threads: set[threading.Thread] = set()
        self._telemetry: dict[str, HostTelemetry] = {}
        self._by_key: dict[str, list[_Slot]] = defaultdict(list)
        self._all_slots: list[_Slot] = []
        self._closed = False
        self.reset_count = self.clean_reuse_count = 0

        now = time.monotonic()
        for idx, raw in enumerate(replicas):
            spec = _parse_spec(raw)
            slot_id = spec.name or f"{spec.key}@{spec.host}:{spec.port or idx}#{idx}"
            unready = spec.meta.get("ready") is False or spec.meta.get("dirty") is True or spec.meta.get("resetting") is True
            slot = _Slot(slot_id, spec, ResourceState.UNHEALTHY if unready else ResourceState.AVAILABLE, 0, now if unready else 0.0)
            self._by_key[spec.key].append(slot)
            self._all_slots.append(slot)
        if telemetry:
            self.update_telemetry(telemetry)

    @classmethod
    def from_config(cls, data: Mapping[str, Any] | Sequence[ReplicaSpec | Mapping[str, Any]], **kwargs: Any) -> ReplicaPool:
        telemetry: Mapping[str, Any] | None = kwargs.pop("telemetry", None)
        raw_default_strategy = kwargs.pop("reset_strategy", None)
        default_strategy = ResetStrategy(raw_default_strategy) if raw_default_strategy is not None else None
        specs: list[ReplicaSpec] = []
        if isinstance(data, Mapping) and "allow_noop_reset" in data:
            raise ValueError("allow_noop_reset was replaced by explicit reset_strategy='noop'")
        if isinstance(data, Mapping) and isinstance(data.get("replicas"), Sequence) and not isinstance(data["replicas"], str):
            if default_strategy is None and data.get("reset_strategy") is not None:
                default_strategy = ResetStrategy(str(data["reset_strategy"]).strip())
            specs = [_parse_spec(item, default_reset_strategy=default_strategy) for item in data["replicas"]]
            if telemetry is None and isinstance(data.get("telemetry"), Mapping):
                telemetry = data["telemetry"]
            if "lease_mode" in data and "lease_mode" not in kwargs:
                kwargs["lease_mode"] = LeaseMode(data["lease_mode"])
            if "reset_timeout_s" in data and "reset_timeout_s" not in kwargs:
                kwargs["reset_timeout_s"] = float(data["reset_timeout_s"])
            if "max_resets_per_host" in data and "max_resets_per_host" not in kwargs:
                kwargs["max_resets_per_host"] = int(data["max_resets_per_host"])
        elif isinstance(data, Mapping):
            for key, val in data.items():
                for item in ([val] if isinstance(val, (str, Mapping, ReplicaSpec)) else list(val)):
                    if isinstance(item, str):
                        specs.append(
                            ReplicaSpec(
                                str(key),
                                item,
                                reset_strategy=default_strategy or ResetStrategy.NONE,
                            )
                        )
                    elif isinstance(item, ReplicaSpec):
                        specs.append(item)
                    else:
                        specs.append(_parse_spec({"key": key, **item}, default_reset_strategy=default_strategy))
        else:
            specs = [_parse_spec(item, default_reset_strategy=default_strategy) for item in data]
        return cls(specs, telemetry=telemetry, **kwargs)

    @classmethod
    def from_file(cls, path: Path | str, **kwargs: Any) -> ReplicaPool:
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8")) if src.suffix.lower() == ".json" else yaml.safe_load(src.read_text(encoding="utf-8"))
        return cls((), **kwargs) if raw is None else cls.from_config(raw, **kwargs)

    @classmethod
    def from_env(cls, var: str = "BENCHRUNNER_RESOURCE_POOL", **kwargs: Any) -> ReplicaPool | None:
        raw = os.environ.get(var, "").strip()
        if not raw:
            return None
        return cls.from_config(json.loads(raw), **kwargs) if raw.startswith(("{", "[")) else cls.from_file(Path(raw), **kwargs)

    def _transition(self, slot: _Slot, new_state: ResourceState) -> None:
        """Single guarded FSM transition point; caller must hold `self._cond`."""
        if new_state not in _VALID_RESOURCE_TRANSITIONS[slot.state]:
            raise ValueError(f"invalid ResourceState transition for {slot.slot_id}: {slot.state} -> {new_state}")
        slot.state = new_state

    def update_telemetry(self, telemetry: Mapping[str, HostTelemetry | Mapping[str, Any]]) -> None:
        with self._cond:
            for host, raw in telemetry.items():
                tel = raw if isinstance(raw, HostTelemetry) else HostTelemetry(
                    host=str(raw.get("host") or host), cpus=max(1, int(raw.get("cpus") or 1)),
                    load1=float(raw.get("load1") or 0.0), free_ram_gb=float(raw.get("free_ram_gb") or 0.0),
                    reachable=bool(raw.get("reachable", True)),
                )
                self._telemetry[tel.host] = tel

    def slot_states(self, key: str | None = None) -> dict[str, ResourceState]:
        with self._cond:
            return {s.slot_id: s.state for s in (self._by_key.get(key, ()) if key is not None else self._all_slots)}

    def has_keys(self, keys: Sequence[str]) -> bool:
        with self._cond:
            return all(any(s.state is not ResourceState.CLOSED for s in self._by_key.get(k, ())) for k in keys if k)

    def effective_max_parallel(self, keys: Sequence[str] = ()) -> int:
        needed = sorted({k for k in keys if k})
        with self._cond:
            if self._closed:
                return 0
            if not needed:
                return sum(1 for s in self._all_slots if s.state not in (ResourceState.UNHEALTHY, ResourceState.CLOSED))
            return min(
                sum(1 for s in self._by_key.get(k, ()) if s.state not in (ResourceState.UNHEALTHY, ResourceState.CLOSED))
                for k in needed
            )

    def _slot_score(self, slot: _Slot) -> tuple[int, float, float, str]:
        tel = self._telemetry.get(slot.spec.host)
        return (0, 0.0, 0.0, slot.slot_id) if tel is None else (0 if tel.reachable else 1, tel.load_ratio, -tel.free_ram_gb, slot.slot_id)

    def _can_reset(self, spec: ReplicaSpec) -> bool:
        return self._reset_fn is not None or spec.reset_strategy in (
            ResetStrategy.CMD,
            ResetStrategy.URL,
            ResetStrategy.NOOP,
        )

    def _probe(
        self,
        spec: ReplicaSpec,
        timeout_s: float,
        probe_fn: Callable[[ReplicaSpec, float], tuple[bool, str] | bool] | None = None,
    ) -> tuple[bool, str]:
        fn = probe_fn if probe_fn is not None else (self._probe_fn if self._probe_fn is not None else _default_probe)
        try:
            res = fn(spec, timeout_s)
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if isinstance(res, tuple):
            ok, detail = bool(res[0]), str(res[1])
            return ok, detail or ("ok" if ok else "probe failed")
        ok = bool(res)
        return ok, "ok" if ok else "probe returned False"

    def preflight(
        self,
        required_keys: Sequence[str] = (),
        *,
        check_reachability: bool = True,
        timeout_s: float = 5.0,
        probe_fn: Callable[[ReplicaSpec, float], tuple[bool, str] | bool] | None = None,
        raise_on_error: bool = True,
    ) -> PreflightReport:
        """Fail-fast validation of pool liveness, required keys, reset strategies, and replica reachability."""
        req = tuple(sorted({k for k in required_keys if k}))
        with self._cond:
            closed = self._closed
            checked_keys = req if req else tuple(sorted(self._by_key))
            missing_keys = tuple(
                k for k in req if not any(s.state is not ResourceState.CLOSED for s in self._by_key.get(k, ()))
            )
            slots_to_check = [
                (s.slot_id, s.spec)
                for k in checked_keys
                for s in self._by_key.get(k, ())
                if s.state is not ResourceState.CLOSED
            ]

        errors: list[str] = []
        invalid_reset: list[str] = []
        unreachable: list[str] = []

        if closed:
            errors.append("ReplicaPool is closed")
        if missing_keys:
            errors.append(f"missing required replica key(s): {', '.join(missing_keys)}")
        if self._lease_mode in (LeaseMode.WARM_RESETTABLE, LeaseMode.EPHEMERAL):
            for slot_id, spec in slots_to_check:
                if not self._can_reset(spec):
                    invalid_reset.append(slot_id)
                    errors.append(
                        f"replica {slot_id!r} (key={spec.key!r}) has reset_strategy='none' under "
                        f"lease_mode={self._lease_mode.value!r}; configure reset_cmd, reset_url, reset_strategy='noop', or reset_fn"
                    )
        if check_reachability and not closed and slots_to_check:
            if len(slots_to_check) == 1:
                probe_results = [self._probe(slots_to_check[0][1], timeout_s, probe_fn)]
            else:
                with ThreadPoolExecutor(
                    max_workers=min(16, len(slots_to_check)),
                    thread_name_prefix="br-preflight",
                ) as ex:
                    probe_results = list(ex.map(lambda pair: self._probe(pair[1], timeout_s, probe_fn), slots_to_check))
            for (slot_id, spec), (ok, detail) in zip(slots_to_check, probe_results, strict=True):
                if not ok:
                    unreachable.append(slot_id)
                    target = spec.health_url or spec.url
                    errors.append(f"replica {slot_id!r} (key={spec.key!r}, url={target}) unreachable: {detail}")

        report = PreflightReport(
            ok=not errors,
            checked_keys=checked_keys,
            missing_keys=missing_keys,
            invalid_reset=tuple(invalid_reset),
            unreachable=tuple(unreachable),
            errors=tuple(errors),
        )
        if not report.ok and raise_on_error:
            raise Misconfigured("ReplicaPool preflight failed: " + "; ".join(report.errors))
        return report

    def _choose_locked(self, needed: list[str]) -> dict[str, _Slot] | None:
        allowed = (ResourceState.AVAILABLE, ResourceState.LEASED) if self._lease_mode is LeaseMode.SHARED_RO else (ResourceState.AVAILABLE,)
        chosen: dict[str, _Slot] = {}
        used_ids: set[str] = set()
        for key in needed:
            cands = [s for s in self._by_key[key] if s.slot_id not in used_ids and s.state in allowed]
            if not cands:
                return None
            best = min(cands, key=self._slot_score)
            chosen[key] = best
            used_ids.add(best.slot_id)
        return chosen

    def acquire(self, keys: Sequence[str], *, timeout_s: float | None = None) -> ResourceLease:
        needed = sorted({k for k in keys if k})
        if not needed:
            return ResourceLease(self, {})
        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            if self._closed:
                raise RuntimeError("ReplicaPool is closed")
            if missing := [k for k in needed if not self._by_key.get(k)]:
                raise KeyError(f"no replicas configured for key(s): {missing}")
            while True:
                if self._closed:
                    raise RuntimeError("ReplicaPool is closed")
                if (chosen := self._choose_locked(needed)) is not None:
                    for slot in chosen.values():
                        if self._lease_mode is LeaseMode.SHARED_RO:
                            if slot.state is ResourceState.AVAILABLE:
                                self._transition(slot, ResourceState.LEASED)
                            slot.readers += 1
                        else:
                            self._transition(slot, ResourceState.LEASED)
                    return ResourceLease(self, chosen)
                now = time.monotonic()
                for key in needed:
                    slots = self._by_key[key]
                    if slots and all(s.state is ResourceState.UNHEALTHY for s in slots):
                        for s in slots:
                            if self._can_reset(s.spec) and (now - s.unhealthy_since) >= self._retry_unhealthy_after_s:
                                self._start_reset_locked(s)
                rem = _remaining(deadline, f"timed out acquiring replicas for {needed}")
                self._cond.wait(timeout=0.5 if rem is None else min(0.25, rem))

    def release(self, lease: ResourceLease, dirty_keys: Iterable[str] = ()) -> None:
        extra_dirty = set(dirty_keys)
        with self._cond:
            if lease._released:
                return
            lease._released = True
            dirty = set(lease._dirty) | extra_dirty
            for key, slot in lease._slots.items():
                if slot.state is ResourceState.CLOSED:
                    continue
                if self._lease_mode is LeaseMode.SHARED_RO:
                    slot.readers = max(0, slot.readers - 1)
                    if slot.readers == 0 and slot.state is ResourceState.LEASED:
                        self._transition(slot, ResourceState.AVAILABLE)
                    self.clean_reuse_count += 1
                elif self._lease_mode is LeaseMode.EPHEMERAL or key in dirty:
                    self._start_reset_locked(slot)
                else:
                    self._transition(slot, ResourceState.AVAILABLE)
                    self.clean_reuse_count += 1
            self._cond.notify_all()

    def recover(self, key: str | None = None) -> int:
        """Schedule background recovery (`UNHEALTHY -> RESETTING`) for unhealthy replicas."""
        with self._cond:
            if self._closed:
                return 0
            scheduled = 0
            for slot in (self._by_key.get(key, ()) if key is not None else self._all_slots):
                if slot.state is ResourceState.UNHEALTHY and self._can_reset(slot.spec):
                    self._start_reset_locked(slot)
                    scheduled += 1
            return scheduled

    def _start_reset_locked(self, slot: _Slot) -> None:
        self._transition(slot, ResourceState.RESETTING)
        sem = self._host_reset_sems.setdefault(slot.spec.host, threading.Semaphore(self._max_resets_per_host))
        t = threading.Thread(target=self._run_reset, args=(slot, sem), name=f"br-reset-{slot.slot_id}", daemon=True)
        self._reset_threads.add(t)
        t.start()

    def _execute_reset(self, spec: ReplicaSpec) -> bool:
        if self._reset_fn is not None:
            return self._reset_fn(spec) is not False
        if spec.reset_strategy is ResetStrategy.CMD:
            return HostExec.run(spec.host, spec.reset_cmd, timeout_s=self._reset_timeout_s).returncode == 0
        if spec.reset_strategy is ResetStrategy.URL:
            return httpx.post(spec.reset_url, timeout=self._reset_timeout_s).is_success
        return spec.reset_strategy is ResetStrategy.NOOP

    def _run_reset(self, slot: _Slot, sem: threading.Semaphore) -> None:
        me = threading.current_thread()
        try:
            with sem:
                with self._cond:
                    if slot.state is not ResourceState.RESETTING:
                        return
                try:
                    ok = bool(self._execute_reset(slot.spec))
                except Exception:
                    ok = False
                with self._cond:
                    if slot.state is ResourceState.RESETTING:
                        if ok:
                            for forget in REPLICA_RESET_HOOKS:
                                forget(slot.spec.url)
                            self._transition(slot, ResourceState.AVAILABLE)
                            self.reset_count += 1
                        else:
                            self._transition(slot, ResourceState.UNHEALTHY)
                            slot.unhealthy_since = time.monotonic()
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._reset_threads.discard(me)

    def close(self, *, timeout_s: float | None = None) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
            threads = list(self._reset_threads)
        # Resets queue behind a per-host semaphore. Give each pending reset
        # its normal budget unless the caller requested a shorter shutdown.
        budget = max(10.0, self._reset_timeout_s * len(threads)) if timeout_s is None else max(0.0, timeout_s)
        deadline = time.monotonic() + budget
        for t in threads:
            if (rem := deadline - time.monotonic()) <= 0:
                break
            t.join(timeout=rem)
        with self._cond:
            for slot in self._all_slots:
                if slot.state is not ResourceState.CLOSED:
                    self._transition(slot, ResourceState.CLOSED)

    def __enter__(self) -> ReplicaPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(frozen=True)
class LeasePolicy:
    """Single-owner resolved concurrency and resource-leasing policy shared by `engine.py` and `server.py`."""

    benchmark_max_parallel: int = 0
    max_parallel_override: int | None = None
    uses_replica_pool: bool = False
    effective_max_parallel: int = 0
    has_keyed_quota: bool = False
    uses_serial_lock: bool = False
    serial_lock_path: Path | None = None
    matched_keys: tuple[str, ...] = ()
    required_keys: tuple[str, ...] = ()

    @classmethod
    def resolve(
        cls,
        *,
        benchmark_max_parallel: int = 0,
        max_parallel_override: int | None = None,
        resource_pool: ReplicaPool | None = None,
        case_resource_keys: Sequence[Sequence[str]] = (),
        has_keyed_quota: bool = False,
        serial_lock_path: Path | None = None,
    ) -> LeasePolicy:
        """Resolve ReplicaPool usage and effective_max_parallel (slice override > ReplicaPool > benchmark; a benchmark's own cap can only be lowered)."""
        per_case = [tuple(sorted({k for k in ks if k})) for ks in case_resource_keys]
        all_keys = tuple(sorted({k for ks in per_case for k in ks}))
        matched_keys = (
            tuple(k for k in all_keys if resource_pool.has_keys((k,)))
            if resource_pool is not None
            else ()
        )
        uses_pool = resource_pool is not None and bool(all_keys)
        required_keys = all_keys if uses_pool else ()
        if max_parallel_override is not None:
            eff_mp = max(1, int(max_parallel_override))
            if benchmark_max_parallel > 0 and not uses_pool:
                eff_mp = min(eff_mp, benchmark_max_parallel)
        elif uses_pool and resource_pool is not None:
            distinct = {ks for ks in per_case if ks and resource_pool.has_keys(ks)}
            if len(distinct) == 1:
                cap = resource_pool.effective_max_parallel(next(iter(distinct)))
            else:
                cap = sum(resource_pool.effective_max_parallel((k,)) for k in matched_keys)
            eff_mp = max(1, cap)
        else:
            eff_mp = max(0, int(benchmark_max_parallel))
        uses_serial = eff_mp == 1 and not uses_pool and serial_lock_path is not None
        return cls(
            benchmark_max_parallel=max(0, int(benchmark_max_parallel)),
            max_parallel_override=max(1, int(max_parallel_override)) if max_parallel_override is not None else None,
            uses_replica_pool=uses_pool,
            effective_max_parallel=eff_mp,
            has_keyed_quota=bool(has_keyed_quota),
            uses_serial_lock=uses_serial,
            serial_lock_path=serial_lock_path if uses_serial else None,
            matched_keys=matched_keys,
            required_keys=required_keys,
        )


class TrialLease:
    """Thread-safe, idempotent handle owning `(resource_lease, quota_lease, serial_lease)` for one trial or HTTP session."""

    def __init__(
        self,
        *,
        resource_lease: ResourceLease | None = None,
        quota_lease: QuotaLease | None = None,
        serial_lease: QuotaLease | None = None,
    ) -> None:
        self.resource_lease = resource_lease
        self.quota_lease = quota_lease
        self.serial_lease = serial_lease
        self._lock = threading.Lock()
        self._released = False

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    def mark_dirty(self, *keys: str) -> None:
        if self.resource_lease is not None:
            self.resource_lease.mark_dirty(*keys)

    def mark_dirty_all(self) -> None:
        if self.resource_lease is not None and self.resource_lease.urls:
            self.resource_lease.mark_dirty(*self.resource_lease.urls)

    def release(self, *, dirty_all: bool = False) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            rl, ql, sl = self.resource_lease, self.quota_lease, self.serial_lease
        try:
            if rl is not None:
                if dirty_all and rl.urls:
                    rl.mark_dirty(*rl.urls)
                rl.release()
        finally:
            try:
                if ql is not None:
                    ql.release()
            finally:
                if sl is not None:
                    sl.release()

    def __enter__(self) -> TrialLease:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        self.release(dirty_all=exc_type is not None)


class TrialLeaseManager:
    """Single-owner atomic lease manager shared by `engine.py` and `server.py`."""

    def __init__(self, policy: LeasePolicy, *, resource_pool: ReplicaPool | None = None) -> None:
        self.policy = policy
        self._resource_pool = resource_pool if policy.uses_replica_pool else None
        self._keyed_quota: KeyedQuotaPool | None = KeyedQuotaPool(default_cap=1) if policy.has_keyed_quota else None
        self._serial_pool: QuotaPool | None = None
        if policy.uses_serial_lock and policy.serial_lock_path is not None:
            self._serial_pool = QuotaPool(1, lock_path=policy.serial_lock_path)
        elif policy.uses_replica_pool:
            if policy.max_parallel_override is not None:
                self._serial_pool = QuotaPool(policy.effective_max_parallel)
        elif policy.effective_max_parallel > 0:
            self._serial_pool = QuotaPool(policy.effective_max_parallel)

    @classmethod
    def for_benchmark(
        cls,
        *,
        benchmark_max_parallel: int = 0,
        max_parallel_override: int | None = None,
        resource_pool: ReplicaPool | None = None,
        case_resource_keys: Sequence[Sequence[str]] = (),
        has_keyed_quota: bool = False,
        serial_lock_path: Path | None = None,
    ) -> TrialLeaseManager:
        policy = LeasePolicy.resolve(
            benchmark_max_parallel=benchmark_max_parallel,
            max_parallel_override=max_parallel_override,
            resource_pool=resource_pool,
            case_resource_keys=case_resource_keys,
            has_keyed_quota=has_keyed_quota,
            serial_lock_path=serial_lock_path,
        )
        return cls(policy, resource_pool=resource_pool)

    def acquire(
        self,
        *,
        resource_keys: Sequence[str] = (),
        quota_key: str = "",
        timeout_s: float | None = None,
    ) -> TrialLease:
        """Atomically acquire `(serial_lease, quota_lease, resource_lease)` with full rollback on partial failure."""
        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))

        def _rem(step: str) -> float | None:
            if deadline is None:
                return None
            if timeout_s == 0.0:
                return 0.0
            return _remaining(deadline, f"timed out acquiring {step}")

        serial_lease: QuotaLease | None = None
        quota_lease: QuotaLease | None = None
        resource_lease: ResourceLease | None = None
        try:
            if self._serial_pool is not None:
                serial_lease = self._serial_pool.acquire(timeout_s=_rem("concurrency slot"))
            if self._keyed_quota is not None and quota_key:
                quota_lease = self._keyed_quota.acquire(quota_key, timeout_s=_rem(f"keyed quota {quota_key!r}"))
            rkeys = tuple(k for k in resource_keys if k)
            if self._resource_pool is not None and rkeys:
                resource_lease = self._resource_pool.acquire(rkeys, timeout_s=_rem(f"replicas {list(rkeys)}"))
        except BaseException:
            if resource_lease is not None:
                resource_lease.release()
            if quota_lease is not None:
                quota_lease.release()
            if serial_lease is not None:
                serial_lease.release()
            raise
        return TrialLease(resource_lease=resource_lease, quota_lease=quota_lease, serial_lease=serial_lease)

    def close(self) -> None:
        if self._serial_pool is not None:
            self._serial_pool.close()
        if self._keyed_quota is not None:
            self._keyed_quota.close()

    def __enter__(self) -> TrialLeaseManager:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def hash_api_key(api_key: str) -> str:
    """Return a non-reversible short digest for quota keying without retaining secrets."""
    token = api_key.strip()
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16] if token else ""


class ProviderQuotaRegistry:
    """Process-wide shared ProviderLimit table keyed by (protocol, base_url, key_hash, model)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._limits: dict[tuple[str, str, str, str], ProviderLimit] = {}

    def get(
        self, protocol: str, base_url: str, key_hash: str, model: str, *, initial_limit: int = 4, max_limit: int | None = None
    ) -> ProviderLimit:
        key = (protocol.strip().lower(), base_url.strip().rstrip("/").lower(), key_hash.strip(), model.strip())
        with self._lock:
            if key not in self._limits:
                self._limits[key] = ProviderLimit(initial_limit=initial_limit, max_limit=max_limit)
            return self._limits[key]

    def reset(self) -> None:
        with self._lock:
            self._limits.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._limits)


_DEFAULT_PROVIDER_QUOTAS = ProviderQuotaRegistry()


def get_provider_limit(
    protocol: str, base_url: str, key_hash: str, model: str, *, initial_limit: int = 4, max_limit: int | None = None
) -> ProviderLimit:
    """Return the process-wide shared ProviderLimit for `(protocol, base_url, key_hash, model)`."""
    return _DEFAULT_PROVIDER_QUOTAS.get(protocol, base_url, key_hash, model, initial_limit=initial_limit, max_limit=max_limit)


def reset_provider_quotas() -> None:
    """Clear the process-wide provider quota registry (intended for tests)."""
    _DEFAULT_PROVIDER_QUOTAS.reset()


# ---------------------------------------------------------------------------------------------
# Unified Docker host helpers & explicit-FSM DockerContainer lifecycle
# ---------------------------------------------------------------------------------------------

_DOCKER_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "XDG_RUNTIME_DIR",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_TLS_VERIFY",
    "DOCKER_CERT_PATH",
    "DOCKER_API_VERSION",
    "DOCKER_BUILDKIT",
    "DOCKER_DEFAULT_PLATFORM",
)


def docker_host_env() -> dict[str, str]:
    """Return a deny-by-default environment for invoking the host `docker` CLI without leaking host secrets."""
    env = {key: os.environ[key] for key in _DOCKER_ENV_KEYS if key in os.environ}
    home = Path.home()
    if "DOCKER_CONFIG" not in env and (home / ".docker").is_dir():
        env["DOCKER_CONFIG"] = str(home / ".docker")
    env["HOME"] = str(home)
    return env


def free_tcp_port(host: str = "127.0.0.1") -> int:
    """Reserve and return an unused ephemeral TCP port on `host`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def docker_labels(*, benchmark: str = "", nonce: str = "", extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build exact-value Docker labels, always enforcing `benchrunner.owned=true`."""
    out = {str(k): str(v) for k, v in (extra or {}).items()}
    if benchmark:
        out["benchrunner.benchmark"] = str(benchmark)
    if nonce:
        out["benchrunner.nonce"] = str(nonce)
    out[HostExec.OWNED_LABEL_KEY] = "true"
    return out


def docker_cmd(
    *args: str | bytes,
    timeout_s: float = 60.0,
    text: bool = True,
    stdin: bytes | str | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[Any]:
    """Execute `docker <args>` with a secret-stripped host environment and UTF-8 replacement decoding."""
    run_env = dict(env) if env is not None else docker_host_env()
    kwargs: dict[str, Any] = {
        "env": run_env,
        "input": stdin,
        "capture_output": True,
        "check": False,
        "timeout": timeout_s,
    }
    if text:
        kwargs.update(text=True, encoding="utf-8", errors="replace")
    else:
        kwargs["text"] = False
    return subprocess.run(["docker", *args], **kwargs)


def docker_stream(
    *args: str | bytes,
    env: Mapping[str, str] | None = None,
    stdin: int | None = None,
) -> subprocess.Popen[bytes]:
    """Start a streaming `docker <args>` subprocess with a secret-stripped host environment."""
    run_env = dict(env) if env is not None else docker_host_env()
    return subprocess.Popen(
        ["docker", *args],
        env=run_env,
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def docker_available(timeout_s: float = 10.0) -> tuple[bool, str]:
    """Return `(True, server_version)` when the Docker CLI and daemon answer, else `(False, reason)`."""
    try:
        res = docker_cmd("info", "--format", "{{.ServerVersion}}", timeout_s=timeout_s)
    except FileNotFoundError:
        return False, "docker CLI is not on PATH"
    except subprocess.TimeoutExpired:
        return False, f"docker daemon timed out after {timeout_s:g}s"
    except OSError as exc:
        return False, f"docker CLI failed: {exc}"
    if res.returncode != 0:
        detail = str(res.stderr or res.stdout or "").strip()[:200]
        return False, detail or f"docker info exited {res.returncode}"
    return True, str(res.stdout or "").strip()


def docker_image_exists(image: str, *, timeout_s: float = 15.0) -> bool:
    """Return True iff `image` is present locally in the Docker daemon."""
    ref = image.strip()
    if not ref:
        return False
    try:
        return docker_cmd("image", "inspect", ref, timeout_s=timeout_s).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class ContainerState(StrEnum):
    """Explicit lifecycle state for a managed DockerContainer."""

    CREATED = "created"
    RUNNING = "running"
    STOPPED = "stopped"
    REMOVED = "removed"


_VALID_CONTAINER_TRANSITIONS: dict[ContainerState, frozenset[ContainerState]] = {
    ContainerState.CREATED: frozenset({ContainerState.RUNNING, ContainerState.REMOVED}),
    ContainerState.RUNNING: frozenset({ContainerState.STOPPED, ContainerState.REMOVED}),
    ContainerState.STOPPED: frozenset({ContainerState.REMOVED}),
    ContainerState.REMOVED: frozenset(),
}

_ACTIVE_CONTAINERS_LOCK = threading.Lock()
_ACTIVE_CONTAINERS: dict[str, DockerContainer] = {}


def _register_active_container(container: DockerContainer) -> None:
    if not container._auto_cleanup:
        return
    with _ACTIVE_CONTAINERS_LOCK:
        _ACTIVE_CONTAINERS[container.name] = container


def _unregister_active_container(container: DockerContainer) -> None:
    with _ACTIVE_CONTAINERS_LOCK:
        if _ACTIVE_CONTAINERS.get(container.name) is container:
            _ACTIVE_CONTAINERS.pop(container.name, None)


def active_containers() -> tuple[str, ...]:
    """Return names of currently tracked active owned containers."""
    with _ACTIVE_CONTAINERS_LOCK:
        return tuple(_ACTIVE_CONTAINERS)


def cleanup_active_containers(*, timeout_s: float = 30.0) -> list[str]:
    """Force-remove every active owned DockerContainer tracked in this process (idempotent, atexit-safe)."""
    with _ACTIVE_CONTAINERS_LOCK:
        containers = list(_ACTIVE_CONTAINERS.values())
    cleaned: list[str] = []
    for container in containers:
        with contextlib.suppress(Exception):
            if container.remove(force=True, timeout_s=timeout_s):
                cleaned.append(container.name)
    return cleaned


atexit.register(cleanup_active_containers)


class DockerContainer:
    """Managed Docker container with explicit ContainerState FSM, mandatory ownership labels, and atexit cleanup."""

    def __init__(
        self,
        name: str,
        image: str = "",
        *,
        benchmark: str = "",
        nonce: str = "",
        labels: Mapping[str, str] | None = None,
        auto_cleanup: bool = True,
        remove_volumes: bool = False,
        state: ContainerState = ContainerState.CREATED,
    ) -> None:
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("DockerContainer requires a non-empty container name")
        self.name = cleaned
        self.image = image.strip()
        self.benchmark = benchmark.strip()
        self.nonce = nonce.strip()
        self._labels = docker_labels(benchmark=self.benchmark, nonce=self.nonce, extra=labels)
        self._auto_cleanup = bool(auto_cleanup)
        self._remove_volumes = bool(remove_volumes)
        self._lock = threading.Lock()
        self._state = ContainerState(state)
        self._rm_needed = self._state in (ContainerState.RUNNING, ContainerState.STOPPED)
        self.container_id = ""
        if self._state is ContainerState.RUNNING:
            _register_active_container(self)

    @property
    def state(self) -> ContainerState:
        with self._lock:
            return self._state

    @property
    def labels(self) -> dict[str, str]:
        return dict(self._labels)

    def _transition_locked(self, new_state: ContainerState) -> None:
        if new_state not in _VALID_CONTAINER_TRANSITIONS[self._state]:
            raise ValueError(f"invalid ContainerState transition for {self.name}: {self._state} -> {new_state}")
        self._state = new_state

    def _require_not_removed(self) -> None:
        with self._lock:
            if self._state is ContainerState.REMOVED:
                raise RuntimeError(f"container {self.name} is already removed")

    def start(
        self,
        *,
        image: str = "",
        ports: Mapping[int | str, int | str] | None = None,
        volumes: Mapping[Path | str, str] | Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        network: str = "",
        platform: str = "",
        memory: str = "",
        cpus: float | int | str | None = None,
        pids_limit: int | None = None,
        workdir: str = "",
        auto_rm: bool = False,
        extra_args: Sequence[str] = (),
        command: Sequence[str] = (),
        timeout_s: float = 120.0,
    ) -> DockerContainer:
        """Start this container detached (`docker run -d`), rolling back with `remove()` on any failure."""
        img = image.strip() or self.image
        if not img:
            raise ValueError(f"DockerContainer({self.name!r}).start() requires an image")
        with self._lock:
            if self._state is not ContainerState.CREATED:
                raise ValueError(f"cannot start container {self.name} in state {self._state}")
            self.image = img
            self._rm_needed = True

        argv: list[str] = ["run", "-d"]
        if auto_rm:
            argv.append("--rm")
        argv += ["--name", self.name]
        for k, v in self._labels.items():
            argv += ["--label", f"{k}={v}"]
        if platform:
            argv += ["--platform", platform]
        if cpus is not None:
            argv += ["--cpus", f"{cpus:g}" if isinstance(cpus, float) else str(cpus)]
        if memory:
            argv += ["--memory", str(memory)]
        if pids_limit is not None:
            argv += ["--pids-limit", str(int(pids_limit))]
        if network:
            argv += ["--network", network]
        if workdir:
            argv += ["-w", workdir]
        for host_port, container_port in (ports or {}).items():
            argv += ["-p", f"{host_port}:{container_port}"]
        if isinstance(volumes, Mapping):
            for host_path, container_path in volumes.items():
                argv += ["-v", f"{host_path}:{container_path}"]
        elif volumes is not None:
            for spec in volumes:
                argv += ["-v", str(spec)]
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        argv.extend(extra_args)
        argv.append(img)
        argv.extend(command)

        _register_active_container(self)
        try:
            res = docker_cmd(*argv, timeout_s=timeout_s)
        except subprocess.TimeoutExpired as exc:
            self.remove(force=True)
            raise TimeoutError(f"timed out starting container {self.name} ({img}) after {timeout_s:g}s") from exc
        except BaseException:
            self.remove(force=True)
            raise

        if res.returncode != 0:
            detail = str(res.stderr or res.stdout or "").strip()[-300:]
            if "already in use" in detail.lower():
                with self._lock:
                    self._rm_needed = False
                    if self._state is not ContainerState.REMOVED:
                        self._transition_locked(ContainerState.REMOVED)
                _unregister_active_container(self)
            else:
                self.remove(force=True)
            raise RuntimeError(f"failed to start container {self.name} ({img}): {detail}")

        with self._lock:
            self.container_id = str(res.stdout or "").strip()
            self._transition_locked(ContainerState.RUNNING)
        return self

    def exec(
        self,
        command: Sequence[str] | str,
        *,
        env: Mapping[str, str] | None = None,
        user: str = "",
        workdir: str = "",
        interactive: bool = False,
        stdin: bytes | str | None = None,
        text: bool = True,
        timeout_s: float = 60.0,
    ) -> subprocess.CompletedProcess[Any]:
        """Run `docker exec` inside this container."""
        self._require_not_removed()
        argv: list[str] = ["exec"]
        if interactive:
            argv.append("-i")
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        if user:
            argv += ["-u", user]
        if workdir:
            argv += ["-w", workdir]
        argv.append(self.name)
        if isinstance(command, str):
            argv += ["bash", "-c", command]
        else:
            argv.extend(command)
        return docker_cmd(*argv, timeout_s=timeout_s, text=text, stdin=stdin)

    def cp_to(
        self,
        src: Path | str,
        dst: str,
        *,
        stdin: bytes | None = None,
        timeout_s: float = 60.0,
        text: bool = False,
    ) -> subprocess.CompletedProcess[Any]:
        """Copy a host path or tar stream (`src='-'`, `stdin=...`) into `<container>:<dst>`."""
        self._require_not_removed()
        return docker_cmd("cp", str(src), f"{self.name}:{dst}", timeout_s=timeout_s, text=text, stdin=stdin)

    def cp_from(
        self,
        src: str,
        dst: Path | str,
        *,
        timeout_s: float = 60.0,
        text: bool = False,
    ) -> subprocess.CompletedProcess[Any]:
        """Copy `<container>:<src>` out to host path `dst`."""
        self._require_not_removed()
        return docker_cmd("cp", f"{self.name}:{src}", str(dst), timeout_s=timeout_s, text=text)

    def stream_cp_from(self, src: str) -> subprocess.Popen[bytes]:
        """Stream `<container>:<src>` as a tar archive on stdout (`docker cp <name>:<src> -`)."""
        self._require_not_removed()
        return docker_stream("cp", f"{self.name}:{src}", "-")

    def pause(self, *, timeout_s: float = 30.0) -> subprocess.CompletedProcess[str]:
        """Freeze all processes in this running container (`docker pause`)."""
        with self._lock:
            if self._state is not ContainerState.RUNNING:
                raise ValueError(f"cannot pause container {self.name} in state {self._state}")
        return docker_cmd("pause", self.name, timeout_s=timeout_s)

    def unpause(self, *, timeout_s: float = 30.0) -> subprocess.CompletedProcess[str]:
        """Resume a paused container (`docker unpause`)."""
        with self._lock:
            if self._state is not ContainerState.RUNNING:
                raise ValueError(f"cannot unpause container {self.name} in state {self._state}")
        return docker_cmd("unpause", self.name, timeout_s=timeout_s)

    def inspect(
        self,
        fmt: str = "{{.State.Status}}",
        *,
        timeout_s: float = 15.0,
        text: bool = True,
    ) -> subprocess.CompletedProcess[Any]:
        """Run `docker inspect` for this container."""
        argv = ["inspect", "--format", fmt, self.name] if fmt else ["inspect", self.name]
        return docker_cmd(*argv, timeout_s=timeout_s, text=text)

    def status(self, *, timeout_s: float = 10.0) -> str | None:
        """Return Docker's `.State.Status` (e.g. `'running'`, `'exited'`), `'unknown'` on timeout, or `None` if absent."""
        try:
            res = self.inspect("{{.State.Status}}", timeout_s=timeout_s)
        except subprocess.TimeoutExpired:
            return "unknown"
        except OSError:
            return None
        if res.returncode != 0:
            return None
        return str(res.stdout or "").strip().lower() or None

    def is_running(self, *, timeout_s: float = 10.0) -> bool:
        return self.status(timeout_s=timeout_s) == "running"

    def logs(self, *, tail: int | None = None, timeout_s: float = 15.0) -> str:
        """Fetch combined stdout/stderr logs from this container."""
        argv = ["logs", *(["--tail", str(tail)] if tail is not None else []), self.name]
        res = docker_cmd(*argv, timeout_s=timeout_s, text=True)
        out = str(res.stdout or "")
        err = str(res.stderr or "")
        return f"{out}\n{err}".strip() if (out and err) else (out or err)

    def wait_http(
        self,
        url: str,
        *,
        timeout_s: float = 90.0,
        interval_s: float = 0.5,
        request_timeout_s: float = 5.0,
        check_fn: Callable[[httpx.Response], bool] | None = None,
        client: httpx.Client | None = None,
        remove_on_failure: bool = True,
    ) -> httpx.Response:
        """Poll `url` until `check_fn(resp)` passes (default HTTP 200), failing fast if the container exits early."""
        with self._lock:
            if self._state is not ContainerState.RUNNING:
                raise ValueError(f"cannot wait_http on container {self.name} in state {self._state}")
        predicate = check_fn or (lambda resp: resp.status_code == 200)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        try:
            while True:
                rem = max(0.0, deadline - time.monotonic())
                req_timeout = min(float(request_timeout_s), max(0.1, rem))
                try:
                    resp = client.get(url, timeout=req_timeout) if client is not None else httpx.get(url, timeout=req_timeout)
                    if predicate(resp):
                        return resp
                except (httpx.HTTPError, ValueError):
                    pass

                st = self.status(timeout_s=min(5.0, max(0.5, rem)))
                if st in (None, "exited", "dead", "removing"):
                    tail = ""
                    with contextlib.suppress(Exception):
                        tail = self.logs(tail=30, timeout_s=5.0).strip()[-400:]
                    with self._lock:
                        if self._state is ContainerState.RUNNING:
                            self._transition_locked(ContainerState.STOPPED)
                    msg = f"container {self.name} exited early (status={st or 'gone'}) while waiting for {url}"
                    if tail:
                        msg = f"{msg}: {tail}"
                    raise RuntimeError(msg)

                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"container {self.name} did not become healthy at {url} within {timeout_s:g}s")
                time.sleep(min(float(interval_s), rem))
        except BaseException:
            if remove_on_failure:
                self.remove(force=True)
            raise

    def stop(self, *, timeout_s: float = 10.0) -> bool:
        """Gracefully stop this container (`RUNNING -> STOPPED`). Idempotent."""
        with self._lock:
            if self._state in (ContainerState.CREATED, ContainerState.STOPPED, ContainerState.REMOVED):
                return True
        try:
            res = docker_cmd("stop", "-t", str(max(1, int(timeout_s))), self.name, timeout_s=float(timeout_s) + 15.0)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if res.returncode == 0:
            with self._lock:
                if self._state is ContainerState.RUNNING:
                    self._transition_locked(ContainerState.STOPPED)
            return True
        err = str(res.stderr or res.stdout or "").lower()
        if "no such container" in err:
            with self._lock:
                if self._state is not ContainerState.REMOVED:
                    self._transition_locked(ContainerState.REMOVED)
            _unregister_active_container(self)
            return True
        return False

    def remove(self, *, force: bool = True, volumes: bool | None = None, timeout_s: float = 30.0) -> bool:
        """Idempotently remove this container (`-> REMOVED`) and unregister it from atexit cleanup."""
        with self._lock:
            if self._state is ContainerState.REMOVED:
                _unregister_active_container(self)
                return True
            should_rm = self._rm_needed
            self._rm_needed = False
            self._transition_locked(ContainerState.REMOVED)
        _unregister_active_container(self)
        if not should_rm:
            return True
        use_volumes = self._remove_volumes if volumes is None else bool(volumes)
        argv: list[str] = ["rm"]
        if force:
            argv.append("--force")
        if use_volumes:
            argv.append("--volumes")
        argv.append(self.name)
        try:
            res = docker_cmd(*argv, timeout_s=timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if res.returncode == 0:
            return True
        err = str(res.stderr or res.stdout or "").lower()
        return "no such container" in err or "is already in progress" in err

    def __enter__(self) -> DockerContainer:
        return self

    def __exit__(self, *_: object) -> None:
        self.remove(force=True)
