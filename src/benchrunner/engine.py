"""Single-owner explicit-FSM parallel trial scheduling and execution engine.

Replaces duplicate runner/portfolio loops with:
- Explicit `RunPhase` and `TrialPhase` StrEnum state machines with guarded transitions.
- O(1)-per-trial LPT-ordered per-benchmark ready queues and non-blocking `backoff_heap`
  (retryable `Unavailable` immediately releases worker threads, `TrialWindow`, and `ResourceLease`s).
- Enforced per-trial `wall_timeout_s` via cancellable `TrialContext` + coordinator deadline checks.
- First-class `ReplicaPool`, `KeyedQuotaPool`, and `QuotaPool` integration.
- Every attempt is saved by the worker that ran it. `SIGINT`/`SIGTERM`/`SIGHUP` start no more trials and wait for those in hand.
"""

from __future__ import annotations

import contextlib
import contextvars
import heapq
import queue
import re
import secrets
import signal
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import pool as pool_mod
from . import roles, runner
from .context import TrialContext, current_trial_context, using_trial_context
from .dataset import Case
from .parallelism import TrialLimit, TrialScope, TrialWindow
from .resources import QuotaPool, ReplicaPool, ResourceState, TrialLease, TrialLeaseManager
from .runner import Record, Stopped, Tally, Work, _mend, append_record, finished_attempts
from .types import CleanupStatus, LimitStop, Misconfigured, ModelClient, Status, Termination

if TYPE_CHECKING:
    from .fleet import Line
    from .pool import SimPool

HEARTBEAT_SECONDS = 10.0


class RunPhase(StrEnum):
    """Explicit lifecycle phase for one coordinator run."""

    PLANNING = "planning"
    RUNNING = "running"
    DRAINING = "draining"
    DONE = "done"
    STOPPED = "stopped"


_VALID_RUN_TRANSITIONS: dict[RunPhase, frozenset[RunPhase]] = {
    RunPhase.PLANNING: frozenset({RunPhase.RUNNING, RunPhase.DONE, RunPhase.STOPPED}),
    RunPhase.RUNNING: frozenset({RunPhase.DRAINING, RunPhase.DONE, RunPhase.STOPPED}),
    RunPhase.DRAINING: frozenset({RunPhase.DONE, RunPhase.STOPPED}),
    RunPhase.DONE: frozenset(),
    RunPhase.STOPPED: frozenset(),
}


def transition_run(current: RunPhase, target: RunPhase) -> RunPhase:
    """Guarded `RunPhase` state transition."""
    if target not in _VALID_RUN_TRANSITIONS[current]:
        raise ValueError(f"invalid RunPhase transition: {current} -> {target}")
    return target


class TrialPhase(StrEnum):
    """Explicit lifecycle phase for one scheduled trial attempt."""

    PENDING = "pending"
    LEASED = "leased"
    RUNNING = "running"
    BACKOFF = "backoff"
    RECORDED = "recorded"
    ELSEWHERE = "elsewhere"
    ABORTED = "aborted"


_VALID_TRIAL_TRANSITIONS: dict[TrialPhase, frozenset[TrialPhase]] = {
    TrialPhase.PENDING: frozenset({TrialPhase.LEASED, TrialPhase.RECORDED}),
    TrialPhase.LEASED: frozenset({TrialPhase.RUNNING}),
    TrialPhase.RUNNING: frozenset({TrialPhase.BACKOFF, TrialPhase.RECORDED, TrialPhase.ELSEWHERE, TrialPhase.ABORTED}),
    TrialPhase.BACKOFF: frozenset({TrialPhase.PENDING}),
    TrialPhase.RECORDED: frozenset(),
    TrialPhase.ELSEWHERE: frozenset({TrialPhase.PENDING}),
    TrialPhase.ABORTED: frozenset(),
}


def transition_trial(job: TrialJob, target: TrialPhase) -> None:
    """Guarded `TrialPhase` state transition."""
    if target not in _VALID_TRIAL_TRANSITIONS[job.phase]:
        raise ValueError(f"invalid TrialPhase transition for {job.bench}/{job.case.id}: {job.phase} -> {target}")
    job.phase = target


def resolve_resource_pool(
    source: ReplicaPool | str | Path | Mapping[str, Any] | None = None,
    *,
    fallback_env: bool = True,
) -> tuple[ReplicaPool | None, bool]:
    """Resolve a `ReplicaPool` from an object, path, JSON string, mapping, or `$BENCHRUNNER_RESOURCE_POOL`."""
    if isinstance(source, ReplicaPool):
        return source, False
    if isinstance(source, Mapping):
        return ReplicaPool.from_config(source), True
    if isinstance(source, Path):
        return ReplicaPool.from_file(source), True
    if isinstance(source, str) and source.strip():
        raw = source.strip()
        if raw.startswith(("{", "[")):
            import json

            return ReplicaPool.from_config(json.loads(raw)), True
        return ReplicaPool.from_file(Path(raw).expanduser()), True
    if fallback_env:
        env_pool = ReplicaPool.from_env("BENCHRUNNER_RESOURCE_POOL")
        if env_pool is not None:
            return env_pool, True
    return None, False


@dataclass
class TrialJob:
    """One scheduled `(benchmark, case, repeat)` execution unit tracked by the engine FSM."""

    bench: str
    case: Case
    repeat: int = 0
    coordinate_id: str = ""
    wall_timeout_s: float | None = None
    resource_keys: tuple[str, ...] = ()
    quota_key: str = ""
    phase: TrialPhase = TrialPhase.PENDING
    retries_done: int = 0
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    started_at: float = 0.0
    deadline: float | None = None
    finished_at: float | None = None
    lease: TrialLease | None = field(default=None, repr=False)
    folder: Path = Path()  # for what the trial leaves behind, if anything
    claimed: bool = False
    refused: bool = False  # the model's provider refused a call that only the solver saw
    freed: bool = False  # the run gave it back to its machines

    @property
    def key(self) -> tuple[str, str, int]:
        return self.bench, self.case.id, self.repeat


@dataclass
class TrialStream:
    """One benchmark's pending trials, work callable, persistence target, and resource policy."""

    name: str
    records_path: Path
    work: Work
    jobs: list[TrialJob]
    ended: Counter[Status] = field(default_factory=Counter)
    resumed: int = 0
    weight: int = 1
    own_queue: bool = False
    max_parallel: int = 0
    max_parallel_override: int | None = None
    pool_group: str | None = None
    has_keyed_quota: bool = False
    serial_lock_path: Path | None = None
    role_clients: Mapping[str, ModelClient] | None = None
    data_dir: Path | None = None


class Elsewhere(BaseException):
    """This trial is not to be played here: another machine of the run has it, or the run has stopped. No solver may catch it."""


class _JobTrialScope:
    """Per-job `TrialScope` sharing parent provider-queue tracking with an isolated cancel event.

    - `claim()`: the trial starts now, here. The engine says so of most trials. An `own_queue` benchmark's environment does.
    - `refused()`: the model's provider refused a call that the solver made by itself.
    - `folder`: where the trial may leave what it wants kept. It is in the run's own folder, wherever the trial was played.
    """

    def __init__(self, parent: TrialScope, cancel: threading.Event, claim: Callable[[], None], refused: Callable[[], None], folder: Path) -> None:
        self._parent = parent
        self.cancel = cancel
        self.claim = claim
        self.refused = refused
        self.folder = folder

    @property
    def blocked(self) -> bool:
        return self._parent.blocked

    def waiting(self) -> contextlib.AbstractContextManager[None]:
        return self._parent.waiting()


_WAKE = object()
_FREE = object()
_CANCELLED = object()


def _release_job_leases(job: TrialJob, *, dirty_all: bool = False) -> None:
    tl = job.lease
    if tl is not None:
        job.lease = None
        tl.release(dirty_all=dirty_all)


def _replica_pool_has_hope(pool: ReplicaPool, keys: Sequence[str], recovered_keys: set[str]) -> bool:
    """True when every key has an available/leased/resetting slot or has not yet attempted recovery."""
    for k in keys:
        if not k:
            continue
        states = pool.slot_states(k)
        if not states or all(st is ResourceState.CLOSED for st in states.values()):
            return False
        if any(st in (ResourceState.AVAILABLE, ResourceState.LEASED) for st in states.values()):
            recovered_keys.discard(k)
            continue
        if all(st in (ResourceState.UNHEALTHY, ResourceState.CLOSED) for st in states.values()):
            if k in recovered_keys or pool.recover(k) == 0:
                return False
            recovered_keys.add(k)
    return True


def run_trials(
    streams: Sequence[TrialStream],
    *,
    workers: int | None = None,
    patience: int = 30,
    retries: int = 0,
    retry_backoff: float = 1.0,
    on_record: Callable[[str, Record], None] | None = None,
    on_workers: Callable[[int, str], None] | None = None,
    on_heartbeat: Callable[[Mapping[str, int], int, int], None] | None = None,
    sim_pool: SimPool | None = None,
    owns_sim_pool: bool = False,
    sim_limit_max: int = 0,
    prior_sec_by_group: Mapping[str, float] | None = None,
    resource_pool: ReplicaPool | None = None,
    teardown_timeout_s: float = 120.0,
    line: Line | None = None,
) -> dict[str, Tally]:
    """Execute trials across one or more `TrialStream`s with explicit FSMs, non-blocking retries, and resource leases.

    With a `line`, this is one machine of a run on several (`fleet`): the run decides who plays a trial, and whether again."""
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    if retry_backoff < 0.0:
        raise ValueError(f"retry_backoff must be >= 0, got {retry_backoff}")

    phase = RunPhase.PLANNING
    by_name = {s.name: s for s in streams}
    tallies: dict[str, Counter[Status]] = {s.name: Counter(s.ended) for s in streams}
    resumed: dict[str, int] = {s.name: s.resumed for s in streams}
    ready: dict[str, deque[TrialJob]] = {s.name: deque(s.jobs) for s in streams}

    lease_managers: dict[str, TrialLeaseManager] = {}
    eff_cap: dict[str, int] = {}
    uses_replica: dict[str, bool] = {}
    required_replica_keys: set[str] = set()
    benches_by_group: dict[str, list[str]] = defaultdict(list)
    # A benchmark that knows best what this machine holds is handed all its trials, and claims each as it starts. An operator's
    # own limit holds for all.
    handed_over = {s.name for s in streams if s.own_queue} if workers is None else set()
    demand = handed = 0
    eligible_sim_conc = 0

    for s in streams:
        lm = TrialLeaseManager.for_benchmark(
            benchmark_max_parallel=s.max_parallel,
            max_parallel_override=s.max_parallel_override,
            resource_pool=resource_pool,
            case_resource_keys=[job.resource_keys for job in s.jobs],
            has_keyed_quota=s.has_keyed_quota,
            serial_lock_path=s.serial_lock_path,
        )
        lease_managers[s.name] = lm
        cap = lm.policy.effective_max_parallel
        is_pooled = lm.policy.uses_replica_pool
        eff_cap[s.name] = cap
        uses_replica[s.name] = is_pooled
        required_replica_keys.update(lm.policy.required_keys)
        n_jobs = len(s.jobs)
        c_eff = min(n_jobs, cap) if cap > 0 else n_jobs
        if s.name in handed_over:
            handed += c_eff
        else:
            demand += c_eff
        if s.pool_group is not None and n_jobs > 0:
            benches_by_group[s.pool_group].append(s.name)
            eligible_sim_conc += c_eff

    if demand + handed == 0:
        phase = transition_run(phase, RunPhase.DONE)
        for lm in lease_managers.values():
            lm.close()
        return {s.name: Tally(dict(tallies[s.name]), resumed[s.name]) for s in streams}

    if resource_pool is not None and required_replica_keys:
        try:
            resource_pool.preflight(sorted(required_replica_keys))
        except BaseException:
            for lm in lease_managers.values():
                lm.close()
            raise

    if sim_pool is not None and sim_limit_max > 0:
        demand = max(1, demand - max(0, eligible_sim_conc - sim_limit_max))
    window = TrialWindow(workers, demand, on_workers)
    if handed and on_workers is not None:
        on_workers(handed, f"handed to {', '.join(sorted(handed_over))}, which starts as many as this machine holds")

    # LPT order: heavy streams (weight > 1) sorted descending by weight, then light streams round-robin.
    heavy_order = [s.name for _, _, s in sorted(((-s.weight, i, s) for i, s in enumerate(streams) if s.weight > 1))]
    light_order = [s.name for i, s in enumerate(streams) if s.weight <= 1]
    all_pool_groups = tuple(sorted(benches_by_group))
    priors = dict(prior_sec_by_group or {})

    in_flight_by_bench: Counter[str] = Counter()
    in_flight_by_group: Counter[str] = Counter()
    done_count_by_group: Counter[str] = Counter()
    done_secs_by_group: dict[str, float] = defaultdict(float)
    backoff_by_bench: Counter[str] = Counter()
    backoff_heap: list[tuple[float, int, TrialJob]] = []
    backoff_seq = 0
    active_jobs: dict[int, TrialJob] = {}
    recovered_keys: set[str] = set()

    arrived: queue.SimpleQueue[tuple[Any, Any]] = queue.SimpleQueue()
    run_cancel = threading.Event()
    scopes = {s.name: TrialScope(run_cancel, on_unblock=lambda: arrived.put((None, _WAKE))) for s in streams}
    signal_hit: list[int] = []
    prev_handlers: dict[int, Any] = {}
    saving = threading.Lock()
    run_over = False
    limits = {s.name: TrialLimit() for s in streams}
    limiting = threading.Lock()  # of `limits`

    def _save(job: TrialJob, rec: Record) -> None:
        with saving:
            if line is not None:
                line.record(job, rec, job.folder)
            elif not run_over:
                append_record(by_name[job.bench].records_path, rec)

    def _claim(job: TrialJob) -> None:
        if line is not None:
            if not line.claim(job):
                raise Elsewhere
        else:
            while not run_cancel.is_set():
                with limiting:
                    if limits[job.bench].room():
                        limits[job.bench].start()
                        break
                run_cancel.wait(0.1)
            else:
                raise Elsewhere
        job.claimed = True
        job.started_at = time.monotonic()
        if job.wall_timeout_s:  # it counts from here, and the loop must know
            job.deadline = job.started_at + job.wall_timeout_s
            arrived.put((None, _WAKE))

    def _refused(job: TrialJob) -> None:
        job.refused = True
        if line is not None:
            line.refused(job)
        else:
            with limiting:
                limits[job.bench].refused()

    if line is not None:
        line.on_free = lambda key: arrived.put((key, _FREE))
        line.on_over = lambda: arrived.put((None, _WAKE))

    if threading.current_thread() is threading.main_thread():
        def _on_signal(signum: int, _frame: Any) -> None:
            if not signal_hit:
                signal_hit.append(signum)
                run_cancel.set()
                arrived.put((None, _WAKE))

        # A closed terminal or a lost SSH line stops the run too, or what it started elsewhere would go on alone. `nohup` ignores it.
        hangup = () if signal.getsignal(signal.SIGHUP) is signal.SIG_IGN else (signal.SIGHUP,)
        for sig in (signal.SIGINT, signal.SIGTERM, *hangup):
            with contextlib.suppress(ValueError, OSError):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)

    def _run_one(job: TrialJob) -> None:
        stream = by_name[job.bench]
        result: Any = _CANCELLED
        owned_role_scope: roles._RoleScope | None = None
        try:
            if job.cancel.is_set() or run_cancel.is_set():
                return
            parent = current_trial_context()
            base_data_dir = stream.data_dir if stream.data_dir is not None else (parent.data_dir if parent is not None else None)
            base_role_scope = parent.role_scope if parent is not None else None
            if stream.role_clients:
                owned_role_scope = roles.make_role_scope(stream.role_clients, merge=True, parent=base_role_scope)
            name = re.sub(r"[^A-Za-z0-9._-]+", "-", job.case.id)
            job.folder = stream.records_path.parent / "trials" / f"{name}.{secrets.token_hex(3)}"
            if not stream.own_queue:
                _claim(job)
            rlease = job.lease.resource_lease if job.lease is not None else None
            ctx = TrialContext(
                data_dir=base_data_dir,
                repeat=job.repeat,
                cancel=job.cancel,
                deadline=job.deadline,
                lease=rlease,
                role_scope=owned_role_scope if owned_role_scope is not None else base_role_scope,
                trial_scope=_JobTrialScope(
                    scopes[job.bench], job.cancel, lambda: _claim(job), lambda: _refused(job), job.folder,
                ),
            )
            with using_trial_context(ctx):
                result = runner.attempt(job.case, stream.work, repeat=job.repeat, coordinate_id=job.coordinate_id, ctx=ctx)
            if not job.claimed:  # it ended before it started, as each machine will find: one says so
                _claim(job)
        except BaseException as exc:
            result = exc
        finally:
            job.finished_at = time.monotonic()
            if job.claimed and line is None:
                with limiting:
                    limits[job.bench].ended(job.refused)
            try:
                if job.deadline is not None and job.finished_at >= job.deadline:
                    result = _timeout_record(job, result)
                if isinstance(result, Record):
                    if stream.own_queue:  # its wait for room is no part of it
                        result = result.model_copy(update={"seconds": job.finished_at - job.started_at})
                    if result.status in (Status.INVALID, Status.DECLINED) and run_cancel.is_set():
                        # Stopping can cut a reply or an episode short, which says nothing about the solver.
                        result = result.model_copy(update={
                            "status": Status.UNANSWERED, "termination": Termination.INFRA_ERROR,
                            "error": f"run stopped: {result.error}", "error_kind": "Unavailable",
                        })
                    # Saved here, by the thread that did the work, so nothing that happens to the run can lose it.
                    _save(job, result)
            except BaseException as exc:
                result = exc
            if owned_role_scope is not None:
                try:
                    owned_role_scope.close()
                except BaseException as exc:
                    result = exc
            abnormal = (
                job.cancel.is_set()
                or run_cancel.is_set()
                or not isinstance(result, Record)
                or result.needs_reset
            )
            try:
                _release_job_leases(job, dirty_all=abnormal)
            except BaseException as exc:
                result = exc
            arrived.put((job, result))

    parent_ctx = contextvars.copy_context()
    exec_pool = ThreadPoolExecutor(max_workers=window.maximum + handed, thread_name_prefix="benchrunner-engine")
    rr_heavy = 0
    rr_light = 0
    in_hand = 0
    streak = 0
    last_hb = time.monotonic()

    def _settle(job: TrialJob, rec: Record) -> None:
        transition_trial(job, TrialPhase.RECORDED)
        tallies[job.bench][rec.status] += 1
        if on_record is not None:
            on_record(job.bench, rec)

    def _acquire_job_for(bname: str) -> TrialJob | None:
        q = ready[bname]
        if not q:
            return None
        lm = lease_managers[bname]
        per_job_keys = lm.policy.uses_replica_pool or lm.policy.has_keyed_quota
        failed_sigs: set[tuple[tuple[str, ...], str]] = set()
        for _ in range(len(q) if per_job_keys else 1):
            cand = q[0]
            sig = (cand.resource_keys, cand.quota_key)
            if sig in failed_sigs:
                q.rotate(-1)
                continue
            try:
                tlease = lm.acquire(
                    resource_keys=cand.resource_keys,
                    quota_key=cand.quota_key,
                    timeout_s=0.0,
                )
            except (TimeoutError, KeyError):
                failed_sigs.add(sig)
                if per_job_keys:
                    q.rotate(-1)
                continue
            q.popleft()
            cand.lease = tlease
            return cand
        return None

    def _windowed() -> int:
        return in_hand - sum(in_flight_by_bench[name] for name in handed_over)

    def _dispatch() -> None:
        nonlocal in_hand, rr_heavy, rr_light
        if phase is not RunPhase.RUNNING or (line is not None and line.over):
            return
        now = time.monotonic()
        while backoff_heap and backoff_heap[0][0] <= now:
            _, _, job = heapq.heappop(backoff_heap)
            backoff_by_bench[job.bench] = max(0, backoff_by_bench[job.bench] - 1)
            transition_trial(job, TrialPhase.PENDING)
            ready[job.bench].appendleft(job)

        sim_limit = min(sim_limit_max, window.limit) if sim_pool is not None else 0
        live_caps: dict[str, int] = {}
        if sim_pool is not None and all_pool_groups:
            rem: dict[str, int] = {}
            capped_rem: dict[str, int] = {}
            for g in all_pool_groups:
                r = cap_r = 0
                for bn in benches_by_group[g]:
                    rem_b = in_flight_by_bench[bn] + len(ready[bn]) + backoff_by_bench[bn]
                    if rem_b > 0:
                        r += rem_b
                        mp_b = eff_cap[bn]
                        cap_r += min(rem_b, mp_b) if mp_b > 0 else rem_b
                if r > 0:
                    rem[g], capped_rem[g] = r, cap_r
            rem_weights = {
                g: rem[g] * ((2.0 * priors.get(g, 0.25) + done_secs_by_group[g]) / (2.0 + done_count_by_group[g]))
                for g in rem
            }
            live_caps = pool_mod.allocate_group_caps(sim_limit, capped_rem, weights_by_group=rem_weights)
            if owns_sim_pool:
                sim_pool.set_group_caps({g: live_caps.get(g, 0) for g in all_pool_groups})

        total_pool_in_flight = sum(in_flight_by_group.values())
        blocked = {name for name, sc in scopes.items() if sc.blocked} if workers is None else set()

        while True:
            full = _windowed() >= window.limit
            picked: TrialJob | None = None
            for tier_idx, order in enumerate((heavy_order, light_order)):
                if not order:
                    continue
                cursor = rr_heavy if tier_idx == 0 else rr_light
                n_b = len(order)
                for offset in range(n_b):
                    idx = (cursor + offset) % n_b
                    bname = order[idx]
                    if not ready[bname] or bname in blocked or (full and bname not in handed_over):
                        continue
                    cap = eff_cap[bname]
                    if cap > 0 and in_flight_by_bench[bname] >= cap:
                        continue
                    grp = by_name[bname].pool_group
                    if sim_pool is not None and grp is not None and (
                        total_pool_in_flight >= sim_limit or in_flight_by_group[grp] >= live_caps.get(grp, 0)
                    ):
                        continue
                    job = _acquire_job_for(bname)
                    if job is None:
                        continue
                    if tier_idx == 0:
                        rr_heavy = (idx + 1) % n_b
                    else:
                        rr_light = (idx + 1) % n_b
                    picked = job
                    break
                if picked is not None:
                    break
            if picked is None:
                break
            transition_trial(picked, TrialPhase.LEASED)
            picked.cancel = threading.Event()
            picked.claimed = picked.refused = picked.freed = False
            picked.finished_at = None
            picked.started_at = time.monotonic()
            picked.deadline = None
            transition_trial(picked, TrialPhase.RUNNING)
            active_jobs[id(picked)] = picked
            in_flight_by_bench[picked.bench] += 1
            grp = by_name[picked.bench].pool_group
            if grp is not None:
                in_flight_by_group[grp] += 1
                total_pool_in_flight += 1
            in_hand += 1
            exec_pool.submit(parent_ctx.copy().run, _run_one, picked)

        if owns_sim_pool and sim_pool is not None:
            sim_pool.trim_idle(min(sim_limit, sum(live_caps.values())))

    def _timeout_record(job: TrialJob, result: Any) -> Record:
        rec = result if isinstance(result, Record) else None
        elapsed = time.monotonic() - job.started_at
        return runner.build_record(
            job.case, status=Status.TRUNCATED, repeat=job.repeat, coordinate_id=job.coordinate_id,
            limit_stop=LimitStop(
                name="wall_timeout", owner="harness", provenance="user",
                limit_value=job.wall_timeout_s, observed_value=round(elapsed, 3),
            ),
            error=f"trial exceeded wall timeout ({job.wall_timeout_s:g}s)", error_kind="TimeoutError",
            seconds=elapsed, cleanup_status=rec.cleanup_status if rec else CleanupStatus.FAILED,
            usage=rec.usage if rec else None, meta=rec.meta if rec else {},
            requested_model=rec.requested_model if rec else "", observed_model=rec.observed_model if rec else "",
        )

    def _sweep_deadlines() -> None:
        # Cancellation is a request. Only the worker can confirm teardown and return its lease.
        for job in active_jobs.values():
            if job.deadline is not None and time.monotonic() >= job.deadline:
                job.cancel.set()
        # A single slow teardown must not cancel independent trials.
        if active_jobs and all(map(_wedged, active_jobs.values())):
            raise Stopped(f"{job.bench}/{job.case.id}: workers failed to drain after timeout; leases retained")

    def _wedged(job: TrialJob) -> bool:
        """True when a timed-out trial has used up its teardown time as well."""
        return job.finished_at is None and job.deadline is not None and time.monotonic() >= job.deadline + teardown_timeout_s

    def _pending_count() -> int:
        return sum(len(q) for q in ready.values()) + len(backoff_heap)

    def _check_unrecoverable_replicas() -> None:
        """Fail pending jobs cleanly as UNANSWERED if all replicas for their keys are permanently unhealthy/closed."""
        if resource_pool is None:
            return
        for bname, q in ready.items():
            if not q or not uses_replica[bname]:
                continue
            for _ in range(len(q)):
                cand = q[0]
                if cand.resource_keys and not _replica_pool_has_hope(resource_pool, cand.resource_keys, recovered_keys):
                    q.popleft()
                    rec = runner.build_record(
                        cand.case,
                        status=Status.UNANSWERED,
                        repeat=cand.repeat,
                        coordinate_id=cand.coordinate_id,
                        error=f"no healthy replicas available for keys {list(cand.resource_keys)}",
                        error_kind="Unavailable",
                    )
                    _save(cand, rec)
                    _settle(cand, rec)
                else:
                    q.rotate(-1)

    def _elsewhere(job: TrialJob) -> None:
        """The run has the trial. It may give it back."""
        transition_trial(job, TrialPhase.ELSEWHERE)
        if job.freed:
            _back(job)

    def _back(job: TrialJob) -> None:
        if job.phase is TrialPhase.ELSEWHERE:
            transition_trial(job, TrialPhase.PENDING)
            ready[job.bench].append(job)
        else:
            job.freed = True  # its own end is still on its way here

    by_key = {job.key: job for s in streams for job in s.jobs} if line is not None else {}
    phase = transition_run(phase, RunPhase.RUNNING)
    aborted_exc: BaseException | None = None
    try:
        _dispatch()
        while in_hand or (backoff_heap or any(ready.values()) if line is None else not line.over):
            if signal_hit:
                break
            _sweep_deadlines()
            if any(ready.values()):
                _check_unrecoverable_replicas()
                _dispatch()
                if not in_hand and not backoff_heap and not any(ready.values()):
                    break

            now = time.monotonic()
            waits: list[float] = []
            if backoff_heap:
                waits.append(max(0.0, backoff_heap[0][0] - now))
            for job in active_jobs.values():
                if job.deadline is not None:
                    waits += [at - now for at in (job.deadline, job.deadline + teardown_timeout_s) if at > now]
            # A reset or provider unblock does not post to the result queue.
            # Refill a free slot even if an unrelated long trial is still running.
            if _windowed() < window.limit and any(ready.values()):
                waits.append(0.05)
            if on_heartbeat is not None:
                waits.append(max(0.05, HEARTBEAT_SECONDS - (now - last_hb)))
            timeout = min(waits) if waits else None

            try:
                job, payload = arrived.get(timeout=timeout)
            except queue.Empty:
                _sweep_deadlines()
                if on_heartbeat is not None and (time.monotonic() - last_hb) >= HEARTBEAT_SECONDS:
                    last_hb = time.monotonic()
                    on_heartbeat(+in_flight_by_bench, _pending_count(), handed + (window.limit if demand else 0))
                _dispatch()
                continue

            if payload is _WAKE:
                if signal_hit:
                    break
                _dispatch()
                continue
            if payload is _FREE:
                _back(by_key[job])
                _dispatch()
                continue

            assert isinstance(job, TrialJob)

            active_jobs.pop(id(job), None)
            in_flight_by_bench[job.bench] = max(0, in_flight_by_bench[job.bench] - 1)
            grp = by_name[job.bench].pool_group
            if grp is not None:
                in_flight_by_group[grp] = max(0, in_flight_by_group[grp] - 1)
            in_hand = max(0, in_hand - 1)

            if payload is _CANCELLED:
                transition_trial(job, TrialPhase.ABORTED)
                continue
            if isinstance(payload, Elsewhere):
                _elsewhere(job)
                _dispatch()
                continue
            if isinstance(payload, BaseException):
                raise payload

            rec: Record = payload
            again = rec.status is Status.UNANSWERED and job.retries_done < retries and line is None
            if again and phase is RunPhase.RUNNING and not signal_hit:
                job.retries_done += 1
                transition_trial(job, TrialPhase.BACKOFF)
                delay = min(30.0, retry_backoff * (2 ** (job.retries_done - 1))) if retry_backoff > 0.0 else 0.0
                backoff_seq += 1
                backoff_by_bench[job.bench] += 1
                heapq.heappush(backoff_heap, (time.monotonic() + delay, backoff_seq, job))
                _dispatch()
                continue

            if grp is not None:
                done_count_by_group[grp] += 1
                done_secs_by_group[grp] += max(0.05, float(rec.seconds))
            if line is None:
                _settle(job, rec)
            else:
                _elsewhere(job)

            streak = 0 if rec.status in (Status.ANSWERED, Status.DECLINED) else streak + 1
            if patience and streak >= patience:
                raise Stopped(f"{streak} trials in a row failed across portfolio; last ({job.bench}/{rec.case}): {rec.error}")

            if _pending_count() > 0 and job.bench not in handed_over:
                window.completed(
                    _windowed() + 1,
                    job.bench,
                    rec.seconds,
                    healthy=not streak and not scopes[job.bench].blocked,
                    saturated=bool(_windowed() + 1 < window.limit and any(eff_cap[b] > 0 for b in ready if ready[b])),
                )
            _dispatch()

        if signal_hit:
            sig = signal_hit[0]
            if sig == signal.SIGINT:
                raise KeyboardInterrupt("interrupted by SIGINT")
            raise Stopped(f"interrupted by signal {sig}")
    except Misconfigured as exc:
        aborted_exc = Stopped(f"misconfigured solver or credentials: {exc}")
        raise aborted_exc from exc
    except BaseException as exc:
        aborted_exc = exc
        raise
    finally:
        if phase is RunPhase.RUNNING:
            phase = transition_run(phase, RunPhase.DRAINING)
        run_cancel.set()
        for job in list(active_jobs.values()):
            if not (by_name[job.bench].own_queue and job.claimed):  # that trial's one step is the whole of it
                job.cancel.set()

        for sig, old_handler in prev_handlers.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, old_handler)
        # Trials in hand are already paid for. Each ends at its next step and is saved by its worker. Ctrl-C again ends the wait.
        try:
            if active_jobs and on_workers is not None:
                on_workers(0, f"stopping: {aborted_exc}; {len(active_jobs)} running trial(s) finish first, Ctrl-C again quits now")
            while not all(map(_wedged, active_jobs.values())):
                with contextlib.suppress(queue.Empty):
                    active_jobs.pop(id(arrived.get(timeout=0.1)[0]), None)
        finally:
            with saving:
                run_over = True  # The records now belong to the next run, so an abandoned trial must not add to them.
            exec_pool.shutdown(wait=False)  # Workers still release their own leases on the way out.
            for lm in lease_managers.values():
                lm.close()
        phase = transition_run(phase, RunPhase.STOPPED if aborted_exc is not None else RunPhase.DONE)

    return {s.name: Tally(dict(tallies[s.name]), resumed[s.name]) for s in streams}


def run_stream(
    cases: Sequence[Case],
    work: Work,
    records: Path,
    *,
    workers: int | None = None,
    patience: int = 20,
    repeats: int = 1,
    retries: int = 0,
    retry_backoff: float = 1.0,
    wall_timeout_s: float | None = None,
    on_record: Callable[[Record], None] | None = None,
) -> Tally:
    """Single-stream convenience wrapper over `run_trials` (used by `check()` and lightweight callers)."""
    with QuotaPool(1, lock_path=records.with_suffix(".lock")).acquire():
        _mend(records)
        done = finished_attempts(records)
        ended: Counter[Status] = Counter()
        jobs: list[TrialJob] = []
        for case in cases:
            for rep in range(repeats):
                key = (case.id, rep)
                if key in done:
                    ended[done[key]] += 1
                else:
                    jobs.append(TrialJob(bench="stream", case=case, repeat=rep, wall_timeout_s=wall_timeout_s))
        stream = TrialStream(
            name="stream",
            records_path=records,
            work=work,
            jobs=jobs,
            ended=ended,
            resumed=sum(ended.values()),
        )
        cb = (lambda _b, rec: on_record(rec)) if on_record is not None else None
        return run_trials(
            [stream],
            workers=workers,
            patience=patience,
            retries=retries,
            retry_backoff=retry_backoff,
            on_record=cb,
        )["stream"]


__all__ = [
    "HEARTBEAT_SECONDS",
    "Elsewhere",
    "RunPhase",
    "TrialContext",
    "TrialJob",
    "TrialPhase",
    "TrialStream",
    "current_trial_context",
    "resolve_resource_pool",
    "run_stream",
    "run_trials",
    "transition_run",
    "transition_trial",
    "using_trial_context",
]
