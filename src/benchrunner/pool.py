"""Process-isolated simulator/baseline worker pool with explicit `SlotState` FSM and 1:1 sessions.

Keeps CPU-bound Python episode simulators (`execution_mode="process"`), external-venv
simulators (`execution_mode="external"`), and pure-code baselines free of GIL and BLAS
oversubscription while keeping live solvers, HTTP pools, and secrets in the coordinator.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import functools
import json
import multiprocessing as mp
import os
import pickle
import secrets
import signal
import subprocess
import sys
import threading
import traceback
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from . import dataset, roles
from .context import TrialContext, current_trial_context, instantiate_env, using_trial_context
from .parallelism import auto_max_trials, available_cpus
from .proxy import LoopbackProxy
from .sandbox import worker_env
from .types import (
    Declined,
    InvalidOutput,
    Misconfigured,
    ModelClient,
    Observation,
    Outcome,
    SolverError,
    SolveResult,
    TaskKind,
    Truncated,
    Unavailable,
    UnsupportedCase,
)

if TYPE_CHECKING:
    from .benchmark import Benchmark

_IPC_PREFIX = "\x02BRIPC "
_SINGLE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
_MUJOCO_GL_BACKENDS = frozenset({"egl", "osmesa", "glfw", "cgl", "disabled"})
_ERROR_CLASSES: dict[str, type[Exception]] = {
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "FileNotFoundError": FileNotFoundError,
    "Declined": Declined,
    "InvalidOutput": InvalidOutput,
    "UnsupportedCase": UnsupportedCase,
    "Truncated": Truncated,
    "Misconfigured": Misconfigured,
    "Unavailable": Unavailable,
}


class PoolPhase(StrEnum):
    """Explicit lifecycle for `SimPool`."""

    IDLE = "idle"
    RUNNING = "running"
    CLOSED = "closed"


class SlotState(StrEnum):
    """Explicit 1:1 lifecycle for one worker process slot (zero session multiplexing)."""

    SPAWNING = "spawning"
    IDLE = "idle"
    BUSY = "busy"
    DEAD = "dead"


_VALID_SLOT_TRANSITIONS: dict[SlotState, frozenset[SlotState]] = {
    SlotState.SPAWNING: frozenset({SlotState.IDLE, SlotState.BUSY, SlotState.DEAD}),
    SlotState.IDLE: frozenset({SlotState.BUSY, SlotState.DEAD}),
    SlotState.BUSY: frozenset({SlotState.IDLE, SlotState.DEAD}),
    SlotState.DEAD: frozenset(),
}


@dataclass(frozen=True)
class EnvSpec:
    """Serializable recipe for constructing an `Env` inside a worker process."""

    registered: str | None = None
    pickled: bytes | None = None
    external_cmd: tuple[str, ...] | None = None
    external_env: tuple[tuple[str, str], ...] = ()
    env_passthrough: tuple[str, ...] = ()
    worker_group: str = "default"


@dataclass(frozen=True)
class BaselineSpec:
    """Serializable recipe for executing a pure-code baseline inside a worker process."""

    bench_name: str
    baseline: str
    registered: str | None = None
    pickled: bytes | None = None


@dataclass(frozen=True)
class SimPoolPlan:
    """Single-owner `SimPool` sizing and group assignment shared by `engine` and `BenchServer`."""

    sim_pool: SimPool | None
    owns_pool: bool
    resolved_sim: int
    group_by_bench: dict[str, str]
    prior_sec_by_group: dict[str, float]


def _is_registered(bench: Benchmark) -> bool:
    from .sets import BUILTIN_BENCHMARKS

    return BUILTIN_BENCHMARKS.get(bench.name) is bench


def resolve_env_spec(bench: Benchmark) -> EnvSpec | None:
    """Return a cross-process `EnvSpec` only when `execution_mode` is `'process'` or `'external'`."""
    if bench.make_env is None or bench.max_parallel == 1 or bench.execution_mode == "inproc":
        return None
    passthrough = tuple(dict.fromkeys(str(k) for k in bench.env_passthrough if k))
    if bench.execution_mode == "external":
        ext_fn = getattr(bench.make_env, "external_worker_spec", None)
        if not callable(ext_fn):
            raise Misconfigured(f"benchmark {bench.name!r} sets execution_mode='external' without external_worker_spec()")
        cmd, env_map, group = ext_fn()
        return EnvSpec(
            external_cmd=tuple(str(x) for x in cmd),
            external_env=tuple(sorted((str(k), str(v)) for k, v in dict(env_map).items())),
            env_passthrough=passthrough,
            worker_group=str(group or bench.name),
        )
    group = f"default:{','.join(sorted(passthrough))}" if passthrough else "default"
    if _is_registered(bench):
        return EnvSpec(registered=bench.name, env_passthrough=passthrough, worker_group=group)
    try:
        payload = pickle.dumps(bench.make_env)
    except Exception:
        return None
    return EnvSpec(pickled=payload, env_passthrough=passthrough, worker_group=group)


def resolve_baseline_spec(bench: Benchmark, baseline: str) -> BaselineSpec | None:
    """Return a cross-process `BaselineSpec` for `(bench, baseline)` if isolatable, else `None`."""
    if not baseline or baseline not in bench.baselines or bench.max_parallel == 1:
        return None
    if bench.task_kind is TaskKind.EPISODE and bench.execution_mode != "process":
        return None
    if _is_registered(bench):
        return BaselineSpec(bench_name=bench.name, baseline=baseline, registered=bench.name)
    try:
        payload = pickle.dumps(bench.baselines[baseline])
    except Exception:
        return None
    return BaselineSpec(bench_name=bench.name, baseline=baseline, pickled=payload)


def recommended_sim_workers(workers: int, eligible_jobs: int, *, cap: int = 0) -> int:
    """Choose worker-process count: `0` for serial/single-job runs, else bounded by cores and job amortization."""
    if workers <= 1 or eligible_jobs < 2:
        return 0
    cpus = max(1, os.cpu_count() or 1)
    amortized = eligible_jobs if eligible_jobs <= 4 else max(4, (eligible_jobs + 1) // 2)
    upper = min(workers, cpus, amortized)
    return min(upper, cap) if cap > 0 else upper


def allocate_group_caps(
    total_workers: int,
    jobs_by_group: Mapping[str, int],
    *,
    weights_by_group: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """Allocate `total_workers` across active worker groups via water-filling + Hamilton largest remainder."""
    active = {g: int(n) for g, n in jobs_by_group.items() if int(n) > 0}
    if not active or total_workers <= 0:
        return {}
    if sum(active.values()) <= total_workers:
        return dict(active)
    if total_workers <= len(active):
        return {g: 1 for g in active}

    weights = {
        g: max(1e-6, float(weights_by_group[g])) if (weights_by_group is not None and g in weights_by_group) else float(n)
        for g, n in active.items()
    }
    caps: dict[str, int] = {}
    remaining_budget = int(total_workers)
    unlocked = dict(active)

    while unlocked:
        total_w = sum(weights[g] for g in unlocked)
        raw = {g: (remaining_budget * weights[g]) / total_w for g in unlocked}
        capped = [g for g, target in raw.items() if target >= unlocked[g] - 1e-12]
        if capped:
            for g in capped:
                caps[g] = unlocked.pop(g)
                remaining_budget -= caps[g]
            continue
        floored = [g for g, target in raw.items() if target < 1.0 and unlocked[g] >= 1]
        if floored and remaining_budget >= len(unlocked):
            for g in floored:
                caps[g] = 1
                unlocked.pop(g)
                remaining_budget -= 1
            continue
        base = {g: min(unlocked[g], max(1, int(raw[g]))) for g in unlocked}
        diff = remaining_budget - sum(base.values())
        if diff > 0:
            order = sorted((g for g in unlocked if base[g] < unlocked[g]), key=lambda g: (-(raw[g] - base[g]), -weights[g], g))
            for g in order[:diff]:
                base[g] += 1
        elif diff < 0:
            order = sorted((g for g in unlocked if base[g] > 1), key=lambda g: (raw[g] - base[g], weights[g], g))
            for g in order[:-diff]:
                base[g] -= 1
        caps.update(base)
        break
    return caps


def estimated_trial_weight(bench: Any) -> int:
    """Intrinsic per-trial work weight derived solely from declarative `Benchmark` metadata."""
    kind = bench.task_kind
    if kind is TaskKind.WORKSPACE:
        return 1000
    if kind is TaskKind.EPISODE:
        if getattr(bench, "own_queue", False):
            return 1000
        base = max(10, int(getattr(bench, "max_ticks", 0) or 60))
        return base * 5 if getattr(bench, "execution_mode", "inproc") == "external" else base
    return 20 if kind is TaskKind.GENERATE else 1


def schedule_tasks[T](grouped: Sequence[tuple[Any, Sequence[T]]]) -> list[T]:
    """Order multi-benchmark tasks Longest-Processing-Time-first with round-robin interleaving."""
    heavy: list[tuple[int, int, deque[T]]] = []
    light: list[tuple[int, deque[T]]] = []
    for idx, (bench, items) in enumerate(grouped):
        if not items:
            continue
        weight = estimated_trial_weight(bench)
        q = deque(items)
        if weight > 1:
            heavy.append((-weight, idx, q))
        else:
            light.append((idx, q))
    heavy.sort(key=lambda row: (row[0], row[1]))
    ordered: list[T] = []
    for queues in ([r[2] for r in heavy], [r[1] for r in light]):
        while queues:
            next_round: list[deque[T]] = []
            for q in queues:
                ordered.append(q.popleft())
                if q:
                    next_round.append(q)
            queues = next_round
    return ordered


@functools.lru_cache(maxsize=1)
def _default_headless_mujoco_gl() -> str | None:
    if sys.platform != "linux":
        return None
    for lib_name, backend in (("libEGL.so.1", "egl"), ("libOSMesa.so.8", "osmesa"), ("libOSMesa.so.6", "osmesa")):
        with contextlib.suppress(OSError):
            ctypes.CDLL(lib_name)
            return backend
    if ctypes.util.find_library("EGL"):
        return "egl"
    return "osmesa" if ctypes.util.find_library("OSMesa") else "disabled"


def _apply_headless_mujoco_gl(env: MutableMapping[str, str], *, explicit_gl: str = "") -> None:
    gl = explicit_gl.strip().lower()
    if gl in _MUJOCO_GL_BACKENDS:
        env.setdefault("MUJOCO_GL", gl)
    elif not env.get("DISPLAY") and (headless_gl := _default_headless_mujoco_gl()):
        env.setdefault("MUJOCO_GL", headless_gl)


def _prepare_worker_env(passthrough: Sequence[str] = (), extra: Sequence[tuple[str, str]] = ()) -> dict[str, str]:
    explicit_gl = os.environ.get("MUJOCO_GL", "")
    env = worker_env()
    for key in passthrough:
        if key in os.environ:
            env[key] = os.environ[key]
    for var in _SINGLE_THREAD_ENV:
        env[var] = "1"
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    _apply_headless_mujoco_gl(env, explicit_gl=explicit_gl)
    for k, v in extra:
        env[k] = v
    return env


def _instantiate_env(spec: EnvSpec, ctx: TrialContext) -> Any:
    if spec.registered is not None:
        from .sets import BENCHMARKS

        bench = BENCHMARKS[spec.registered]
        if bench.make_env is None:
            raise ValueError(f"registered benchmark {spec.registered!r} defines no make_env")
        return instantiate_env(bench.make_env, ctx)
    assert spec.pickled is not None
    return instantiate_env(pickle.loads(spec.pickled), ctx)


def _resolve_baseline_work(spec: BaselineSpec, data_root: Path) -> Callable[[dataset.Case], SolveResult]:
    if spec.registered is not None:
        from .sets import BENCHMARKS

        return BENCHMARKS[spec.registered].work_for(None, data_root=data_root, baseline=spec.baseline)
    assert spec.pickled is not None
    entry = pickle.loads(spec.pickled)
    bound = entry.bind(data_root / spec.bench_name) if hasattr(entry, "bind") else entry

    def _work(case: dataset.Case) -> SolveResult:
        with dataset.using_data_dir(data_root):
            return bound(case)

    return _work


def _close_quietly(env: Any) -> None:
    if callable(close := getattr(env, "close", None)):
        with contextlib.suppress(Exception):
            close()


def _raise_remote_error(exc_name: str, msg: str, tb: str) -> None:
    exc_cls = _ERROR_CLASSES.get(exc_name)
    if exc_cls is KeyError:
        raise KeyError(msg)
    if exc_cls is not None:
        raise exc_cls(msg)
    raise RuntimeError(f"{exc_name}: {msg}" + (f"\n{tb}" if tb else ""))


def _worker_main(
    conn: Connection,
    proxy_url: str = "",
    role_models: tuple[tuple[str, str], ...] = (),
    benchmark_role_models: tuple[tuple[str, str, str, str], ...] = (),
    auth_token: str = "",
    extra_env: tuple[tuple[str, str], ...] = (),
) -> None:
    """Persistent child process serving isolated episode sessions and pure-code baseline trials."""
    with contextlib.suppress(OSError):
        os.setsid()
    allowed = _prepare_worker_env(extra=extra_env)
    os.environ.clear()
    os.environ.update(allowed)

    worker_role_clients: dict[str, roles.ProxyModelClient] = {}
    bench_role_clients: dict[str, dict[str, roles.ProxyModelClient]] = {}
    if proxy_url:
        for role_name, model_id in role_models:
            worker_role_clients[role_name] = roles.ProxyModelClient(proxy_url, role_name, model_id, auth_token=auth_token)
        for bname, role_name, model_id, scoped_token in benchmark_role_models:
            bench_role_clients.setdefault(bname, {})[role_name] = roles.ProxyModelClient(
                proxy_url, role_name, model_id, benchmark=bname, auth_token=scoped_token
            )

    @contextlib.contextmanager
    def _op_context(root: Path, repeat: int, bname: str = "") -> Iterator[TrialContext]:
        scoped = bench_role_clients.get(bname) if bname else None
        role_scope: roles._RoleScope | None = None
        if worker_role_clients or scoped:
            role_scope = roles.make_role_scope({**worker_role_clients, **(scoped or {})})
        ctx = TrialContext(data_dir=root, repeat=int(repeat), role_scope=role_scope)
        try:
            with using_trial_context(ctx):
                yield ctx
        finally:
            if role_scope is not None:
                role_scope.close()

    sessions: dict[str, tuple[Any, Path, str, int]] = {}
    baseline_cache: dict[tuple[str, str, str], Callable[[dataset.Case], SolveResult]] = {}

    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            op = msg[0]
            if op == "shutdown":
                conn.send(("ok", None))
                break
            try:
                if op == "open":
                    _, sid, root_str, spec, seed, bname, repeat = msg
                    root = Path(root_str)
                    rep = int(repeat)
                    with _op_context(root, rep, bname) as ctx:
                        env = _instantiate_env(spec, ctx)
                        try:
                            obs = env.reset(int(seed))
                        except BaseException:
                            _close_quietly(env)
                            raise
                    sessions[sid] = (env, root, bname, rep)
                    conn.send(("ok", obs))
                elif op == "reset":
                    _, sid, seed, repeat = msg
                    env, root, bname, _ = sessions[sid]
                    rep = int(repeat)
                    sessions[sid] = (env, root, bname, rep)
                    with _op_context(root, rep, bname):
                        obs = env.reset(int(seed))
                    conn.send(("ok", obs))
                elif op == "step":
                    _, sid, choice = msg
                    env, root, bname, rep = sessions[sid]
                    with _op_context(root, rep, bname):
                        obs, outcome = env.step(choice)
                    conn.send(("ok", (obs, outcome)))
                elif op == "metrics":
                    _, sid = msg
                    if (entry := sessions.get(sid)) is None:
                        conn.send(("ok", {}))
                    else:
                        env, root, bname, rep = entry
                        with _op_context(root, rep, bname):
                            conn.send(("ok", dict(env.metrics()) if hasattr(env, "metrics") else {}))
                elif op == "close":
                    _, sid = msg
                    if (entry := sessions.pop(sid, None)) is not None:
                        _close_quietly(entry[0])
                    conn.send(("ok", None))
                elif op == "baseline":
                    _, root_str, spec, case, repeat = msg
                    root = Path(root_str)
                    rep = int(repeat)
                    if spec.registered is not None:
                        ckey = (root_str, spec.registered, spec.baseline)
                        work = baseline_cache.get(ckey) or baseline_cache.setdefault(ckey, _resolve_baseline_work(spec, root))
                    else:
                        work = _resolve_baseline_work(spec, root)
                    with _op_context(root, rep, spec.bench_name):
                        conn.send(("ok", work(case)))
                else:
                    conn.send(("err", "ValueError", f"unknown worker op {op!r}", ""))
            except SolverError as exc:
                conn.send(("solver_err", exc))
            except KeyError as exc:
                conn.send(("err", "KeyError", exc.args[0] if exc.args else str(exc), traceback.format_exc()))
            except Exception as exc:
                conn.send(("err", type(exc).__name__, str(exc), traceback.format_exc()))
    finally:
        for env, _, _, _ in list(sessions.values()):
            _close_quietly(env)
        for client in [*worker_role_clients.values(), *(c for m in bench_role_clients.values() for c in m.values())]:
            with contextlib.suppress(Exception):
                client.close()
        with contextlib.suppress(Exception):
            conn.close()


class _Transport(Protocol):
    proc: Any

    def call(self, payload: tuple[Any, ...], timeout_s: float) -> Any: ...
    def shutdown(self, *, force: bool = False) -> None: ...


class PipeTransport:
    """In-venv `multiprocessing.Pipe` worker transport."""

    def __init__(
        self,
        index: int,
        ctx: mp.context.BaseContext,
        *,
        proxy_url: str = "",
        role_models: tuple[tuple[str, str], ...] = (),
        benchmark_role_models: tuple[tuple[str, str, str, str], ...] = (),
        auth_token: str = "",
        extra_env: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.index = index
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._conn: Connection = parent_conn
        self.proc = ctx.Process(
            target=_worker_main,
            args=(child_conn, proxy_url, role_models, benchmark_role_models, auth_token, extra_env),
            name=f"benchrunner-sim-{index}",
            daemon=True,
        )
        self.proc.start()
        child_conn.close()

    def call(self, payload: tuple[Any, ...], timeout_s: float) -> Any:
        try:
            self._conn.send(payload)
            if not self._conn.poll(timeout_s):
                self.shutdown(force=True)
                raise Unavailable(f"simulator worker {self.index} timed out after {timeout_s:g}s")
            reply = self._conn.recv()
        except Unavailable:
            raise
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.shutdown(force=True)
            raise Unavailable(f"simulator worker {self.index} terminated unexpectedly: {exc}") from exc
        tag = reply[0]
        if tag == "ok":
            return reply[1]
        if tag == "solver_err":
            raise reply[1]
        _, exc_name, msg, tb = reply
        _raise_remote_error(exc_name, msg, tb)

    def shutdown(self, *, force: bool = False) -> None:
        if not force:
            with contextlib.suppress(Exception):
                self._conn.send(("shutdown",))
                if self._conn.poll(1.0):
                    self._conn.recv()
        with contextlib.suppress(Exception):
            self._conn.close()
        pid = self.proc.pid
        if not force and self.proc.is_alive():
            self.proc.join(timeout=1.0)
        if self.proc.is_alive():
            if pid:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGTERM)
            self.proc.terminate()
            self.proc.join(timeout=0.5 if force else 2.0)
        if self.proc.is_alive():
            if pid:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGKILL)
            self.proc.kill()
            self.proc.join(timeout=1.0)


class JsonLineTransport:
    """External-venv subprocess worker transport talking prefixed JSON-lines."""

    def __init__(
        self,
        index: int,
        cmd: Sequence[str],
        *,
        env_extra: Sequence[tuple[str, str]] = (),
        env_passthrough: Sequence[str] = (),
        worker_group: str = "external",
    ) -> None:
        self.index = index
        self.worker_group = worker_group
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stdout_noise: deque[str] = deque(maxlen=20)
        child_env = _prepare_worker_env(passthrough=env_passthrough, extra=(("PYTHONUNBUFFERED", "1"), *env_extra))
        self.proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=child_env,
            start_new_session=True,
        )
        threading.Thread(target=self._drain_stderr, name=f"benchrunner-ext-stderr-{worker_group}-{index}", daemon=True).start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        with contextlib.suppress(Exception):
            for line in self.proc.stderr:
                self._stderr_tail.append(line.rstrip("\n"))

    def _diag_tail(self) -> str:
        parts = []
        if self._stderr_tail:
            parts.append("stderr: " + " | ".join(list(self._stderr_tail)[-6:]))
        if self._stdout_noise:
            parts.append("stdout: " + " | ".join(list(self._stdout_noise)[-4:]))
        return "; ".join(parts)

    def call(self, payload: tuple[Any, ...], timeout_s: float) -> Any:
        op = payload[0]
        if op == "open":
            req: dict[str, Any] = {
                "op": "open",
                "sid": payload[1],
                "data_root": payload[2],
                "seed": int(payload[4]),
                "repeat": int(payload[6]) if len(payload) > 6 else 0,
            }
        elif op == "reset":
            req = {"op": "reset", "sid": payload[1], "seed": int(payload[2]), "repeat": int(payload[3]) if len(payload) > 3 else 0}
        elif op == "step":
            req = {"op": "step", "sid": payload[1], "choice": payload[2]}
        elif op in ("metrics", "close"):
            req = {"op": op, "sid": payload[1]}
        else:
            raise ValueError(f"unsupported external worker op {op!r}")

        assert self.proc.stdin is not None and self.proc.stdout is not None
        timed_out = threading.Event()

        def _kill_on_timeout() -> None:
            timed_out.set()
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(self.proc.pid, signal.SIGKILL)

        deadline = threading.Timer(timeout_s, _kill_on_timeout)
        deadline.start()
        try:
            self.proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
            reply: dict[str, Any] | None = None
            while line := self.proc.stdout.readline():
                if line.startswith(_IPC_PREFIX):
                    reply = json.loads(line[len(_IPC_PREFIX) :])
                    break
                if stripped := line.strip():
                    self._stdout_noise.append(stripped)
            if reply is None:
                self.shutdown(force=True)
                reason = f"timed out after {timeout_s:g}s" if timed_out.is_set() else "exited unexpectedly"
                detail = self._diag_tail()
                raise Unavailable(f"external simulator worker {self.worker_group}[{self.index}] {reason}" + (f" ({detail})" if detail else ""))
        except Unavailable:
            raise
        except (BrokenPipeError, OSError, json.JSONDecodeError) as exc:
            self.shutdown(force=True)
            detail = self._diag_tail()
            raise Unavailable(f"external simulator worker {self.worker_group}[{self.index}] IPC error: {exc}" + (f" ({detail})" if detail else "")) from exc
        finally:
            deadline.cancel()

        if not reply.get("ok"):
            _raise_remote_error(str(reply.get("exc", "RuntimeError")), str(reply.get("msg", "")), str(reply.get("tb", "")))
        if op in ("open", "reset"):
            return Observation.from_dict(reply["obs"])
        if op == "step":
            return Observation.from_dict(reply["obs"]), Outcome.from_dict(reply["outcome"])
        return dict(reply.get("metrics") or {}) if op == "metrics" else None

    def shutdown(self, *, force: bool = False) -> None:
        if not force:
            with contextlib.suppress(Exception):
                if self.proc.stdin is not None:
                    self.proc.stdin.write('{"op":"shutdown"}\n')
                    self.proc.stdin.flush()
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
        if not force and self.proc.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=1.0)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if self.proc.poll() is None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(self.proc.pid, sig)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.proc.wait(timeout=0.5 if force else 1.5)


class WorkerSlot:
    """Unified parent handle for one worker process with guarded `SlotState` FSM (strict 1:1 sessions)."""

    def __init__(self, index: int, transport: _Transport, *, worker_group: str = "default", timeout_s: float = 300.0) -> None:
        self.index = index
        self.worker_group = worker_group
        self.timeout_s = max(0.05, float(timeout_s))
        self._transport = transport
        self.state = SlotState.SPAWNING
        self._call_lock = threading.Lock()

    @property
    def proc(self) -> Any:
        return self._transport.proc

    @property
    def alive(self) -> bool:
        return self.state is not SlotState.DEAD

    @property
    def active_sessions(self) -> int:
        return 1 if self.state is SlotState.BUSY else 0

    def transition(self, target: SlotState) -> None:
        if target not in _VALID_SLOT_TRANSITIONS[self.state]:
            raise ValueError(f"invalid SlotState transition for worker {self.index}: {self.state} -> {target}")
        self.state = target

    def call(self, payload: tuple[Any, ...]) -> Any:
        with self._call_lock:
            if self.state is SlotState.DEAD:
                raise Unavailable(f"simulator worker {self.index} is closed")
            try:
                return self._transport.call(payload, self.timeout_s)
            except Unavailable:
                if self.state is not SlotState.DEAD:
                    self.transition(SlotState.DEAD)
                raise

    def shutdown(self, *, force: bool = False) -> None:
        with self._call_lock:
            was_dead = self.state is SlotState.DEAD
            if not was_dead:
                self.transition(SlotState.DEAD)
            if not was_dead or force:
                self._transport.shutdown(force=force)


def _resolve_repeat(repeat: int | None) -> int:
    if repeat is not None:
        return int(repeat)
    ctx = current_trial_context()
    return ctx.repeat if ctx is not None else 0


class ExternalSubprocessEnv:
    """Standalone `Env` proxy backed by one dedicated `WorkerSlot(JsonLineTransport)` when no `SimPool` is supplied."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        env_extra: Mapping[str, str] | Sequence[tuple[str, str]] = (),
        name: str = "external",
        data_root: Path | None = None,
        repeat: int | None = None,
    ) -> None:
        self._cmd = tuple(str(x) for x in cmd)
        self._env_extra = (
            tuple(sorted((str(k), str(v)) for k, v in env_extra.items()))
            if isinstance(env_extra, Mapping)
            else tuple((str(k), str(v)) for k, v in env_extra)
        )
        self.name = name
        self._data_root = data_root
        self._repeat = _resolve_repeat(repeat)
        self._slot: WorkerSlot | None = None
        self._sid = ""

    def reset(self, seed: int = 0) -> Observation:
        root = str((self._data_root or dataset.default_data_dir()).expanduser())
        if self._slot is not None and self._slot.alive and self._sid:
            return self._slot.call(("reset", self._sid, int(seed), self._repeat))
        self.close()
        slot = WorkerSlot(0, JsonLineTransport(0, self._cmd, env_extra=self._env_extra, worker_group=self.name), worker_group=self.name)
        slot.transition(SlotState.BUSY)
        sid = uuid.uuid4().hex
        try:
            obs = slot.call(("open", sid, root, None, int(seed), self.name, self._repeat))
        except BaseException:
            slot.shutdown(force=True)
            raise
        self._slot, self._sid = slot, sid
        return obs

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._slot is None or not self._sid:
            raise RuntimeError(f"{self.name}: step() called before reset()")
        return self._slot.call(("step", self._sid, choice))

    def metrics(self) -> dict[str, Any]:
        return self._slot.call(("metrics", self._sid)) if (self._slot is not None and self._sid) else {}

    def close(self) -> None:
        slot, sid = self._slot, self._sid
        self._slot, self._sid = None, ""
        if slot is None:
            return
        with contextlib.suppress(Exception):
            if slot.alive and sid:
                slot.call(("close", sid))
        slot.shutdown()


class ProcessEnv:
    """`Env` proxy executing `reset`, `step`, `metrics`, and `close` on one exclusive `SimPool` `WorkerSlot`."""

    def __init__(self, pool: SimPool, spec: EnvSpec, data_root: Path, *, name: str = "", repeat: int | None = None) -> None:
        self._pool = pool
        self._spec = spec
        self._data_root = data_root.expanduser()
        self.name = name
        self._repeat = _resolve_repeat(repeat)
        self._slot: WorkerSlot | None = None
        self._sid = ""

    def reset(self, seed: int = 0) -> Observation:
        if self._slot is not None and self._sid:
            return self._slot.call(("reset", self._sid, int(seed), self._repeat))
        slot = self._pool._acquire_slot(spec=self._spec)
        sid = uuid.uuid4().hex
        try:
            obs = slot.call(("open", sid, str(self._data_root), self._spec, int(seed), self.name, self._repeat))
        except BaseException:
            self._pool._release_slot(slot)
            raise
        self._slot, self._sid = slot, sid
        return obs

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._slot is None or not self._sid:
            raise RuntimeError("ProcessEnv.step() called before reset()")
        return self._slot.call(("step", self._sid, choice))

    def metrics(self) -> dict[str, Any]:
        return self._slot.call(("metrics", self._sid)) if (self._slot is not None and self._sid) else {}

    def close(self) -> None:
        slot, sid = self._slot, self._sid
        self._slot, self._sid = None, ""
        if slot is None or not sid:
            return
        try:
            if slot.alive:
                with contextlib.suppress(Exception):
                    slot.call(("close", sid))
        finally:
            self._pool._release_slot(slot)


class SimPool:
    """Lazy multi-process worker pool with explicit `PoolPhase` × `SlotState` FSMs and strict 1:1 sessions."""

    def __init__(
        self,
        max_workers: int,
        *,
        group_caps: Mapping[str, int] | None = None,
        call_timeout_s: float = 300.0,
        role_clients: Mapping[str, ModelClient] | None = None,
        benchmark_role_clients: Mapping[tuple[str, str], ModelClient] | None = None,
    ) -> None:
        self.max_workers = max(0, int(max_workers))
        self.call_timeout_s = max(0.05, float(call_timeout_s))
        self._group_caps: dict[str, int] = {str(k): max(1, int(v)) for k, v in (group_caps or {}).items()}
        self.phase = PoolPhase.IDLE
        self._ctx = mp.get_context("spawn")
        self._meta_lock = threading.Lock()
        self._meta_cond = threading.Condition(self._meta_lock)
        self._proxy_lock = threading.Lock()
        self._slots: list[WorkerSlot] = []
        self._spawning_total = 0
        self._spawning_by_group: Counter[str] = Counter()
        self._next_index = 0
        self._role_clients = dict(role_clients) if role_clients is not None else dict(roles.current_role_clients())
        self._benchmark_role_clients: dict[tuple[str, str], ModelClient] = dict(benchmark_role_clients or {})
        self._role_proxy: LoopbackProxy | None = None
        self._proxy_url = ""
        self._proxy_token = ""
        self._role_models: tuple[tuple[str, str], ...] = ()
        self._bench_role_models: tuple[tuple[str, str, str, str], ...] = ()

    @property
    def role_proxy(self) -> LoopbackProxy | None:
        return self._role_proxy

    @property
    def active_workers(self) -> int:
        with self._meta_lock:
            return sum(1 for s in self._slots if s.alive)

    def _ensure_proxy(self) -> tuple[str, tuple[tuple[str, str], ...], tuple[tuple[str, str, str, str], ...], str]:
        """Start `LoopbackProxy` once outside `_meta_lock` so socket binding never stalls slot acquisition."""
        if not self._role_clients and not self._benchmark_role_clients:
            return "", (), (), ""
        with self._proxy_lock:
            if self._role_proxy is None and self.phase is not PoolPhase.CLOSED:
                self._proxy_token = secrets.token_hex(16)
                bench_tokens: dict[str, str] = {}
                for bname, _ in sorted(self._benchmark_role_clients):
                    bench_tokens.setdefault(bname, secrets.token_hex(16))
                token_scopes = {tok: bname for bname, tok in bench_tokens.items()}
                self._role_proxy = LoopbackProxy(
                    self._role_clients,
                    benchmark_clients=self._benchmark_role_clients,
                    auth_token=self._proxy_token,
                    token_scopes=token_scopes or None,
                ).start()
                self._proxy_url = self._role_proxy.url
                self._role_models = tuple(sorted((r, c.model_id) for r, c in self._role_clients.items()))
                self._bench_role_models = tuple(
                    sorted((b, r, c.model_id, bench_tokens[b]) for (b, r), c in self._benchmark_role_clients.items())
                )
            return self._proxy_url, self._role_models, self._bench_role_models, self._proxy_token

    def set_group_caps(self, group_caps: Mapping[str, int]) -> None:
        with self._meta_lock:
            self._group_caps = {str(k): max(0, int(v)) for k, v in group_caps.items()}
            self._meta_cond.notify_all()

    def trim_idle(self, target: int) -> None:
        """Release excess idle workers without interrupting BUSY sessions."""
        with self._meta_lock:
            excess = len(self._slots) - max(0, target)
            if excess <= 0:
                return
            counts = Counter(s.worker_group for s in self._slots)
            surplus, reserved = [], []
            for slot in self._slots:
                if slot.state is not SlotState.IDLE:
                    continue
                if counts[slot.worker_group] > self._group_caps.get(slot.worker_group, 0):
                    surplus.append(slot)
                    counts[slot.worker_group] -= 1
                else:
                    reserved.append(slot)
            victims = (surplus + reserved)[:excess]
            for slot in victims:
                self._slots.remove(slot)
        self._reap(victims)

    def _acquire_slot(self, *, spec: EnvSpec | None = None) -> WorkerSlot:
        group = spec.worker_group if spec is not None else "default"
        evicted: WorkerSlot | None = None
        spawn_idx: int | None = None
        with self._meta_lock:
            while True:
                if self.phase is PoolPhase.CLOSED:
                    raise RuntimeError("SimPool is closed")
                if self.max_workers <= 0:
                    raise RuntimeError("SimPool has max_workers=0")
                if self.phase is PoolPhase.IDLE:
                    self.phase = PoolPhase.RUNNING
                self._slots = [s for s in self._slots if s.alive]
                group_alive = [s for s in self._slots if s.worker_group == group]
                group_cap = max(1, self._group_caps.get(group, self.max_workers))
                if idle := next((s for s in group_alive if s.state is SlotState.IDLE), None):
                    idle.transition(SlotState.BUSY)
                    return idle

                group_total = len(group_alive) + self._spawning_by_group[group]
                all_total = len(self._slots) + self._spawning_total
                if group_total < group_cap:
                    if all_total >= self.max_workers:
                        counts = Counter(s.worker_group for s in self._slots)
                        victims = [
                            s
                            for s in self._slots
                            if s.worker_group != group
                            and s.state is SlotState.IDLE
                            and counts[s.worker_group] > self._group_caps.get(s.worker_group, 0 if self._group_caps else self.max_workers)
                        ]
                        if victims:
                            victims.sort(key=lambda s: (self._group_caps.get(s.worker_group, 0), s.index))
                            evicted = victims[0]
                            self._slots.remove(evicted)
                            all_total -= 1
                    if all_total < self.max_workers:
                        spawn_idx = self._next_index
                        self._next_index += 1
                        self._spawning_total += 1
                        self._spawning_by_group[group] += 1
                        break
                self._meta_cond.wait(timeout=0.25)

        if evicted is not None:
            evicted.shutdown()

        assert spawn_idx is not None
        proxy_url, role_models, bench_role_models, auth_token = self._ensure_proxy()
        new_slot: WorkerSlot | None = None
        try:
            passthrough = spec.env_passthrough if spec is not None else ()
            if spec is not None and spec.external_cmd is not None:
                ext_env = list(spec.external_env)
                if proxy_url and not any(k == "BENCHRUNNER_PROXY_URL" for k, _ in ext_env):
                    ext_env.append(("BENCHRUNNER_PROXY_URL", proxy_url))
                if auth_token and not any(k == "BENCHRUNNER_PROXY_TOKEN" for k, _ in ext_env):
                    ext_env.append(("BENCHRUNNER_PROXY_TOKEN", auth_token))
                transport: _Transport = JsonLineTransport(
                    spawn_idx, spec.external_cmd, env_extra=tuple(ext_env), env_passthrough=passthrough, worker_group=group
                )
            else:
                passed = tuple((k, os.environ[k]) for k in passthrough if k in os.environ)
                transport = PipeTransport(
                    spawn_idx,
                    self._ctx,
                    proxy_url=proxy_url,
                    role_models=role_models,
                    benchmark_role_models=bench_role_models,
                    auth_token=auth_token,
                    extra_env=passed,
                )
            new_slot = WorkerSlot(spawn_idx, transport, worker_group=group, timeout_s=self.call_timeout_s)
        finally:
            closed_during_spawn = False
            with self._meta_lock:
                self._spawning_total -= 1
                self._spawning_by_group[group] -= 1
                if self._spawning_by_group[group] <= 0:
                    self._spawning_by_group.pop(group, None)
                if new_slot is not None:
                    if self.phase is PoolPhase.CLOSED:
                        closed_during_spawn = True
                    else:
                        new_slot.transition(SlotState.BUSY)
                        self._slots.append(new_slot)
                self._meta_cond.notify_all()
            if closed_during_spawn and new_slot is not None:
                new_slot.shutdown()
                raise RuntimeError("SimPool is closed")
        assert new_slot is not None
        return new_slot

    def _release_slot(self, slot: WorkerSlot) -> None:
        with self._meta_lock:
            if slot.state is SlotState.BUSY:
                slot.transition(SlotState.IDLE)
            elif slot.state is SlotState.DEAD and slot in self._slots:
                self._slots.remove(slot)
            self._meta_cond.notify_all()

    def open_env(self, bench: Benchmark, data_root: Path, *, repeat: int | None = None) -> ProcessEnv | None:
        if self.max_workers <= 0 or self.phase is PoolPhase.CLOSED:
            return None
        spec = resolve_env_spec(bench)
        return ProcessEnv(self, spec, data_root, name=bench.name, repeat=repeat) if spec is not None else None

    def run_baseline(self, spec: BaselineSpec, data_root: Path, case: dataset.Case, *, repeat: int | None = None) -> SolveResult:
        rep = _resolve_repeat(repeat)
        slot = self._acquire_slot()
        try:
            return slot.call(("baseline", str(data_root.expanduser()), spec, case, rep))
        finally:
            self._release_slot(slot)

    @staticmethod
    def _reap(slots: list[WorkerSlot]) -> None:
        if len(slots) <= 1:
            for slot in slots:
                slot.shutdown()
        else:
            with ThreadPoolExecutor(max_workers=len(slots), thread_name_prefix="benchrunner-reap") as ex:
                list(ex.map(lambda s: s.shutdown(), slots))

    def close(self) -> None:
        with self._meta_lock:
            if self.phase is PoolPhase.CLOSED:
                return
            self.phase = PoolPhase.CLOSED
            slots = list(self._slots)
            self._slots.clear()
            self._meta_cond.notify_all()
        with self._proxy_lock:
            proxy, self._role_proxy = self._role_proxy, None
        try:
            self._reap(slots)
        finally:
            if proxy is not None:
                proxy.stop()

    def __enter__(self) -> SimPool:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def build_sim_pool(
    entries: Sequence[tuple[Benchmark, int, str, int]],
    *,
    workers: int | None = None,
    sim_workers: int | None = None,
    existing_pool: SimPool | None = None,
    role_clients: Mapping[str, ModelClient] | None = None,
    benchmark_role_clients: Mapping[tuple[str, str], ModelClient] | None = None,
    has_solver: bool = True,
) -> SimPoolPlan:
    """Single-owner `SimPool` sizing and builder shared by `benchmark.run_portfolio` and `BenchServer`."""
    eligible_jobs = 0
    eligible_conc = 0
    jobs_by_group: Counter[str] = Counter()
    group_by_bench: dict[str, str] = {}
    prior_weight_sum: dict[str, float] = defaultdict(float)
    prior_weight_count: Counter[str] = Counter()
    pooled_benches: list[Benchmark] = []

    for bench, pending_n, baseline, eff_cap in entries:
        if pending_n <= 0:
            continue
        group: str | None = None
        if baseline:
            if resolve_baseline_spec(bench, baseline) is not None:
                group = "default"
            elif bench.task_kind is TaskKind.EPISODE and baseline in bench.baselines and hasattr(bench.baselines[baseline], "policy_fn"):
                espec = resolve_env_spec(bench)
                if espec is not None and espec.external_cmd is not None:
                    group = espec.worker_group
        elif bench.task_kind is TaskKind.EPISODE and has_solver:
            espec = resolve_env_spec(bench)
            if espec is not None:
                group = espec.worker_group
        if group is not None:
            eligible_jobs += pending_n
            eligible_conc += eff_cap
            jobs_by_group[group] += eff_cap
            group_by_bench[bench.name] = group
            pooled_benches.append(bench)
            prior_weight_sum[group] += float(estimated_trial_weight(bench)) * pending_n
            prior_weight_count[group] += pending_n

    prior_sec = {g: max(0.25, (prior_weight_sum[g] / max(1, prior_weight_count[g])) / 100.0) for g in jobs_by_group}
    if eligible_jobs == 0:
        return SimPoolPlan(None, False, 0, group_by_bench, prior_sec)
    if existing_pool is not None:
        return SimPoolPlan(existing_pool, False, existing_pool.max_workers, group_by_bench, prior_sec)
    if sim_workers is None:
        io_bound_pool = bool(pooled_benches) and all(bool(b.roles) for b in pooled_benches)
        auto_cap = available_cpus() * 2 if io_bound_pool else available_cpus()
        resolved = recommended_sim_workers(
            min(auto_max_trials() if workers is None else workers, eligible_conc),
            eligible_jobs,
            cap=auto_cap if workers is None else 0,
        )
    else:
        resolved = max(0, int(sim_workers))
    if resolved <= 0:
        return SimPoolPlan(None, False, 0, group_by_bench, prior_sec)
    init_weights = {g: jobs_by_group[g] * prior_sec[g] for g in jobs_by_group}
    group_caps = allocate_group_caps(resolved, jobs_by_group, weights_by_group=init_weights)
    effective_roles = dict(role_clients) if role_clients is not None else dict(roles.current_role_clients())
    created = SimPool(
        resolved,
        group_caps=group_caps,
        role_clients=effective_roles,
        benchmark_role_clients=benchmark_role_clients or None,
    )
    return SimPoolPlan(created, True, resolved, group_by_bench, prior_sec)


__all__ = [
    "BaselineSpec",
    "EnvSpec",
    "ExternalSubprocessEnv",
    "JsonLineTransport",
    "PipeTransport",
    "PoolPhase",
    "ProcessEnv",
    "SimPool",
    "SimPoolPlan",
    "SlotState",
    "WorkerSlot",
    "allocate_group_caps",
    "build_sim_pool",
    "estimated_trial_weight",
    "recommended_sim_workers",
    "resolve_baseline_spec",
    "resolve_env_spec",
    "schedule_tasks",
]
