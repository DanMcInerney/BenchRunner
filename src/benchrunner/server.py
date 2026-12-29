"""Local HTTP/JSON task server with explicit `SessionState` FSM, `Condition` completion wait, and `resources.py` pools."""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import benchmark, closed, dataset, engine, episode, pool, roles, runner
from . import workspace as ws_mod
from .context import TrialContext, instantiate_env, using_trial_context
from .dataset import Case
from .proxy import _read_http_body
from .resources import QuotaPool, ReplicaPool, ResourceLease, TrialLease, TrialLeaseManager
from .sandbox import ExecutionRoot
from .types import FINAL, CleanupStatus, Env, LimitStop, ModelClient, ScoringError, Status, TaskKind, Termination, Unavailable, Usage

_STEP_TELEMETRY_KEYS = frozenset({"finalize", "usage", "meta", "exchanges", "requested_model", "observed_model", "status"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SERVER_SOCKET_TIMEOUT_S = 30.0


class SessionState(StrEnum):
    """Explicit lifecycle state for HTTP episode and workspace sessions."""

    ACTIVE = "active"
    ENDED = "ended"
    FINALIZED = "finalized"


_VALID_SESSION_TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.ACTIVE: frozenset({SessionState.ENDED}),
    SessionState.ENDED: frozenset({SessionState.FINALIZED}),
    SessionState.FINALIZED: frozenset(),
}


def _transition_session(sess: _EpisodeSession | _WorkspaceSession, target: SessionState) -> None:
    if target not in _VALID_SESSION_TRANSITIONS[sess.state]:
        raise ValueError(f"invalid SessionState transition for {sess.session_id}: {sess.state} -> {target}")
    sess.state = target


@dataclass(frozen=True)
class _EpisodeEnd:
    seconds: float
    output: dict[str, Any] | None
    cleanup: CleanupStatus
    metrics_error: str = ""


@dataclass
class _EpisodeSession:
    session_id: str
    case: Case
    repeat: int
    trial: episode.Trial
    sample: bool
    lease: TrialLease = field(repr=False)
    state: SessionState = SessionState.ACTIVE
    end: _EpisodeEnd | None = None
    started: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


@dataclass
class _WorkspaceSession:
    session_id: str
    case: Case
    repeat: int
    root: ExecutionRoot
    baseline: dict[str, str]
    base: str
    lease: TrialLease = field(repr=False)
    state: SessionState = SessionState.ACTIVE
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    started: float = field(default_factory=time.monotonic)


class _ServedBenchmark:
    """Thread-safe server state for one `Selection` using `resources.py` pools and explicit `SessionState`."""

    def __init__(
        self,
        sel: benchmark.Selection,
        *,
        sample_count: int = 2,
        sim_pool: pool.SimPool | None = None,
        role_clients: Mapping[str, ModelClient] | None = None,
        resource_pool: ReplicaPool | None = None,
        workspace_timeout_s: float = 1800.0,
        slot_acquire_timeout_s: float = 5.0,
        on_progress: Callable[[], None] | None = None,
    ) -> None:
        self.sel = sel
        self.bench = sel.benchmark
        self.repeats = max(1, int(sel.repeats))
        self.data_root = sel.directory.parent.resolve()
        self._workspace_timeout_s = max(0.0, float(workspace_timeout_s))
        self._slot_acquire_timeout_s = max(0.05, float(slot_acquire_timeout_s))
        self._on_progress = on_progress
        self.lock = threading.Lock()
        self._closed = False
        self._sim_pool = sim_pool
        self._resource_pool = resource_pool
        merged_roles = {**(dict(role_clients) if role_clients is not None else {}), **(dict(sel.role_clients) if sel.role_clients else {})}
        self._role_clients: dict[str, ModelClient] = dict(merged_roles)
        self.rec_path = benchmark.shard_file(sel.out)
        _, self.cases, self.coordinates = benchmark.prepare_run(sel, None, http=True)
        self.cases_by_id = {c.id: c for c in self.cases}
        self.attempt_keys: list[tuple[str, int]] = [(c.id, r) for c in self.cases for r in range(self.repeats)]
        self.records: dict[tuple[str, int], runner.Record] = {rec.attempt_key: rec for rec in runner.load_all(self.rec_path)}
        self.started_eval: set[tuple[str, int]] = {k for k, rec in self.records.items() if rec.status in FINAL}
        self.sessions: dict[str, _EpisodeSession] = {}
        self.ws_sessions: dict[str, _WorkspaceSession] = {}
        self._ws_tmp_root = Path(tempfile.gettempdir()) / f"benchrunner-http-ws-{self.bench.name}-{uuid.uuid4().hex[:8]}"
        self.sample_count = sample_count
        self.samples = dataset.sample_cases(sel.directory, set(self.cases_by_id), count=sample_count, split="dev")
        self.samples_by_id = {c.id: c for c in self.samples}
        self._cached_samples: list[dict[str, Any]] | None = None
        self.assets = {str(image) for c in self.cases + self.samples for image in c.payload.get("images", ())}

        # Unified concurrency / resource leasing policy from `resources.py` (shared with `engine.py`).
        case_rkeys = [
            tuple(self.bench.resource_keys(c)) if self.bench.resource_keys is not None else ()
            for c in self.cases
        ]
        self._lease_manager = TrialLeaseManager.for_benchmark(
            benchmark_max_parallel=self.bench.max_parallel,
            max_parallel_override=sel.max_parallel,
            resource_pool=resource_pool,
            case_resource_keys=case_rkeys,
            has_keyed_quota=self.bench.keyed_quota_fn is not None,
            serial_lock_path=self.data_root / ".locks" / f"{self.bench.name}.lock",
        )
        self._lease_policy = self._lease_manager.policy

    def _notify_progress(self) -> None:
        if self._on_progress is not None:
            with contextlib.suppress(Exception):
                self._on_progress()

    def _parse_repeat(self, body: Mapping[str, Any] | None = None) -> tuple[int | None, str | None]:
        raw = body.get("repeat", 0) if isinstance(body, Mapping) else 0
        if raw is None:
            return 0, None
        if isinstance(raw, bool) or not isinstance(raw, int):
            return None, f"repeat must be an integer in [0, {self.repeats - 1}]"
        if raw < 0 or raw >= self.repeats:
            return None, f"repeat {raw} out of range [0, {self.repeats - 1}]"
        return raw, None

    def _acquire_slot(self, case: Case | None = None, *, timeout: float | None = None) -> TrialLease | None:
        """Acquire concurrency, keyed-quota, and ReplicaPool leases atomically with consistent timeout -> None (HTTP 503)."""
        eff_timeout = self._slot_acquire_timeout_s if timeout is None else timeout
        rkeys = tuple(self.bench.resource_keys(case)) if (case is not None and self.bench.resource_keys is not None) else ()
        qkey = str(self.bench.keyed_quota_fn(case) or "") if (case is not None and self.bench.keyed_quota_fn is not None) else ""
        try:
            return self._lease_manager.acquire(resource_keys=rkeys, quota_key=qkey, timeout_s=eff_timeout)
        except (TimeoutError, KeyError):
            return None

    def _reap_expired_workspaces(self) -> int:
        if self._workspace_timeout_s <= 0:
            return 0
        now = time.monotonic()
        expired: list[_WorkspaceSession] = []
        with self.lock:
            for sid, ws_sess in list(self.ws_sessions.items()):
                if (now - ws_sess.started) < self._workspace_timeout_s or not ws_sess.lock.acquire(blocking=False):
                    continue
                self.ws_sessions.pop(sid, None)
                self.started_eval.discard((ws_sess.case.id, ws_sess.repeat))
                expired.append(ws_sess)
        for ws_sess in expired:
            try:
                if ws_sess.state is SessionState.ACTIVE:
                    _transition_session(ws_sess, SessionState.ENDED)
                with contextlib.suppress(Exception):
                    ws_sess.root.cleanup()
                ws_sess.lease.release(dirty_all=True)
                if ws_sess.state is SessionState.ENDED:
                    _transition_session(ws_sess, SessionState.FINALIZED)
            finally:
                ws_sess.lock.release()
        return len(expired)

    def info(self) -> dict[str, Any]:
        self._reap_expired_workspaces()
        with self.lock:
            done_n = sum(1 for k in self.attempt_keys if k in self.records and self.records[k].status in FINAL)
            out: dict[str, Any] = {
                "benchmark": self.bench.name,
                "area": self.bench.area,
                "kind": self.bench.kind,
                "metric": self.bench.metric,
                "higher_is_better": self.bench.scale.higher_is_better,
                "mission": self.bench.mission,
                "question": self.bench.question,
                "repeats": self.repeats,
                "total_trials": len(self.attempt_keys),
                "completed_trials": done_n,
                "sample_ids": [s.id for s in self.samples],
                "sample_count_requested": self.sample_count,
                "max_parallel": self._lease_policy.effective_max_parallel,
            }
            if self.bench.scorer_note:
                out["scorer_note"] = self.bench.scorer_note
            if self.bench.task_kind is TaskKind.EPISODE:
                out["max_ticks"] = self.bench.max_ticks
            return out

    def is_complete(self) -> bool:
        with self.lock:
            return all(k in self.records and self.records[k].status in FINAL for k in self.attempt_keys)

    def _decorate_case(self, case: Case) -> dict[str, Any]:
        payload = dict(case.payload)
        if imgs := payload.get("images"):
            payload["image_urls"] = [
                f"/b/{urllib.parse.quote(self.bench.name, safe='')}/assets/{urllib.parse.quote(str(p), safe='/')}" for p in imgs
            ]
        return {"id": case.id, "group": case.group, "payload": payload}

    @contextlib.contextmanager
    def _using_context(self, *, repeat: int = 0, lease: ResourceLease | None = None) -> Iterator[TrialContext]:
        role_scope = roles.make_role_scope(self._role_clients)
        ctx = TrialContext(
            data_dir=self.data_root,
            repeat=repeat,
            lease=lease,
            role_scope=role_scope,
        )
        try:
            with using_trial_context(ctx):
                yield ctx
        finally:
            role_scope.close()

    def _make_episode_env(self, ctx: TrialContext) -> Env:
        if self._sim_pool is not None and (proxied := self._sim_pool.open_env(self.bench, self.data_root, repeat=ctx.repeat)) is not None:
            return proxied
        assert self.bench.make_env is not None
        return instantiate_env(self.bench.make_env, ctx)

    def samples_payload(self) -> list[dict[str, Any]]:
        with self.lock:
            if self._cached_samples is not None:
                return list(self._cached_samples)
        if self.bench.task_kind in (TaskKind.CLOSED, TaskKind.GENERATE, TaskKind.WORKSPACE):
            out = [self._decorate_case(s) for s in self.samples]
        else:
            out = []
            if self.bench.make_env is not None:
                for s in self.samples:
                    tlease = self._acquire_slot(s)
                    if tlease is None:
                        continue
                    with tlease, self._using_context(lease=tlease.resource_lease) as ctx:
                        env = self._make_episode_env(ctx)
                        try:
                            obs = env.reset(int(s.payload["seed"]))
                            out.append({"id": s.id, "seed": int(s.payload["seed"]), "observation": obs.to_dict()})
                        finally:
                            if callable(close := getattr(env, "close", None)):
                                close()
        with self.lock:
            self._cached_samples = out
            return list(out)

    def trials_list(self) -> list[dict[str, Any]]:
        self._reap_expired_workspaces()
        with self.lock:
            rows = []
            for c in self.cases:
                for rep in range(self.repeats):
                    rec = self.records.get((c.id, rep))
                    row: dict[str, Any] = {"id": c.id, "status": rec.status.value if rec is not None else "pending"}
                    if self.repeats > 1:
                        row["repeat"] = rep
                    if self.bench.task_kind is TaskKind.EPISODE and "seed" in c.payload:
                        row["seed"] = int(c.payload["seed"])
                    rows.append(row)
            return rows

    def get_trial(self, case_id: str) -> dict[str, Any] | None:
        case = self.cases_by_id.get(case_id)
        return self._decorate_case(case) if case is not None else None

    def resolve_asset(self, relpath: str) -> Path | None:
        rel = Path(relpath)
        if relpath not in self.assets or rel.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".tif", ".tiff"}:
            return None
        if rel.is_absolute() or ".." in rel.parts:
            return None
        candidate = (self.data_root / rel).resolve()
        try:
            candidate.relative_to(self.sel.directory.resolve())
        except ValueError:
            return None
        if candidate.suffix.lower() in {".jsonl", ".json"} or candidate.name == dataset.KEY:
            return None
        return candidate if candidate.is_file() else None

    def _parse_status(self, body: Mapping[str, Any]) -> tuple[Status | None, str | None]:
        status_str = str(body.get("status", "answered")).lower()
        try:
            return Status(status_str), None
        except ValueError:
            return None, f"invalid status {status_str!r}"

    def _record_from_body(
        self,
        case: Case,
        status: Status,
        body: Mapping[str, Any],
        *,
        output: Any,
        repeat: int = 0,
        default_seconds: float = 0.0,
        cleanup_status: CleanupStatus = CleanupStatus.OK,
    ) -> tuple[runner.Record | None, str | None]:
        raw_term = body.get("termination")
        termination: Termination | None = None
        if raw_term is not None:
            try:
                termination = Termination(str(raw_term).lower())
            except ValueError:
                return None, f"invalid termination {raw_term!r}"
        try:
            limit_stop = LimitStop.model_validate(body["limit_stop"]) if body.get("limit_stop") is not None else None
            usage = Usage.model_validate(body["usage"]) if body.get("usage") is not None else Usage()
            raw_secs = body.get("seconds")
            seconds = float(raw_secs) if raw_secs is not None else default_seconds
            exchanges = body.get("exchanges", ())
            if not isinstance(exchanges, (list, tuple)):
                return None, "expected a list of exchanges"
            for exchange in exchanges:
                reply = exchange.get("reply") or {}
                if not isinstance(reply.get("served", ""), str):
                    return None, "invalid exchange model"
                for answer in reply.get("answers", ()):
                    mass = answer.get("mass", 1.0)
                    if not math.isfinite(mass) or mass < 0:
                        return None, "invalid exchange mass"
            return (
                runner.build_record(
                    case,
                    status=status,
                    repeat=repeat,
                    coordinate_id=self.coordinates[case.id, repeat],
                    output=output if status is Status.ANSWERED else None,
                    error=str(body.get("error", "")),
                    error_kind=str(body.get("error_kind", "")),
                    named_exception=str(body.get("named_exception", "")),
                    termination=termination,
                    limit_stop=limit_stop,
                    cleanup_status=cleanup_status,
                    requested_model=str(body.get("requested_model", "")),
                    observed_model=str(body.get("observed_model", "")),
                    usage=usage,
                    seconds=seconds,
                    exchanges=exchanges,
                    meta=body.get("meta", {}),
                    keep_output_on_truncated=False,
                ),
                None,
            )
        except (TypeError, ValueError, AttributeError, OverflowError):
            return None, "invalid telemetry"

    def _persist_locked(self, rec: runner.Record) -> None:
        runner.append_record(self.rec_path, rec)
        self.records[rec.attempt_key] = rec
        if rec.status not in FINAL:
            self.started_eval.discard(rec.attempt_key)  # broke through no fault of the solver, so it may run again

    def _submit_record(self, rec: runner.Record) -> tuple[int, dict[str, Any]]:
        akey = rec.attempt_key
        with self.lock:
            if self._closed:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "server stopped"}
            existing = self.records.get(akey)
            if existing is not None and existing.status in FINAL:
                return HTTPStatus.CONFLICT, {"error": f"trial {rec.case!r} (repeat={rec.repeat}) already finalized"}
            self._persist_locked(rec)
            remaining = sum(1 for k in self.attempt_keys if k not in self.records or self.records[k].status not in FINAL)
        self._notify_progress()
        return HTTPStatus.OK, {"ok": True, "status": rec.status.value, "repeat": rec.repeat, "remaining": remaining}

    def submit_closed(self, case_id: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.bench.kind != "closed":
            return HTTPStatus.BAD_REQUEST, {"error": "submit is only valid for closed benchmarks"}
        case = self.cases_by_id.get(case_id)
        if case is None:
            return HTTPStatus.NOT_FOUND, {"error": f"unknown trial {case_id!r}"}
        rep, rep_err = self._parse_repeat(body)
        if rep is None:
            return HTTPStatus.BAD_REQUEST, {"error": rep_err}
        status, err = self._parse_status(body)
        if status is None:
            return HTTPStatus.BAD_REQUEST, {"error": err}
        output: dict[str, Any] | None = None
        if status is Status.ANSWERED:
            try:
                recorded = closed.with_probabilities(case, {k: body[k] for k in ("probs", "choices", "choice", "text") if k in body})
            except ScoringError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            declined = body.get("declined", [])
            if not isinstance(declined, list):
                return HTTPStatus.BAD_REQUEST, {"error": "declined must be a list"}
            output = {**recorded, "declined": declined}
        rec, rec_err = self._record_from_body(case, status, body, output=output, repeat=rep)
        return (HTTPStatus.BAD_REQUEST, {"error": rec_err}) if rec is None else self._submit_record(rec)

    def reset_episode(self, case_id: str, *, sample: bool, repeat: int = 0) -> tuple[int, dict[str, Any]]:
        if self.bench.kind != "episode" or self.bench.make_env is None:
            return HTTPStatus.BAD_REQUEST, {"error": "reset is only valid for episode benchmarks"}
        case = (self.samples_by_id if sample else self.cases_by_id).get(case_id)
        if case is None:
            return HTTPStatus.NOT_FOUND, {"error": f"unknown {'sample' if sample else 'trial'} {case_id!r}"}
        if not sample and (repeat < 0 or repeat >= self.repeats):
            return HTTPStatus.BAD_REQUEST, {"error": f"repeat {repeat} out of range [0, {self.repeats - 1}]"}
        akey = (case_id, repeat)
        with self.lock:
            if self._closed:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "server stopped"}
            if not sample and akey in self.started_eval:
                return HTTPStatus.CONFLICT, {"error": f"evaluation trial {case_id!r} (repeat={repeat}) was already started or finalized"}
            if not sample:
                self.started_eval.add(akey)
        tlease = self._acquire_slot(case)
        if tlease is None:
            if not sample:
                with self.lock:
                    self.started_eval.discard(akey)
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "all episode slots are currently busy; retry later"}
        env: Env | None = None
        try:
            with self._using_context(repeat=repeat, lease=tlease.resource_lease) as ctx:
                env = self._make_episode_env(ctx)
                trial = episode.Trial(env, int(case.payload["seed"]), self.bench.max_ticks, ctx=ctx.with_updates(role_scope=None))
                obs = trial.reset(trial.seed)
        except BaseException:
            if env is not None and callable(close := getattr(env, "close", None)):
                with contextlib.suppress(Exception):
                    close()
            tlease.release(dirty_all=True)
            if not sample:
                with self.lock:
                    self.started_eval.discard(akey)
            raise
        sid = uuid.uuid4().hex
        sess = _EpisodeSession(sid, case, repeat, trial, sample, tlease)
        if trial.done:
            self._end_episode(sess)
        with self.lock:
            closed_flag = self._closed
            if not closed_flag and not (sample and trial.done):
                self.sessions[sid] = sess
        if closed_flag:
            self._end_episode(sess, dirty_all=True)
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "server stopped"}
        return HTTPStatus.OK, {
            "session_id": sid,
            "case_id": case.id,
            "repeat": repeat,
            "sample": sample,
            "done": trial.done,
            "observation": obs.to_dict(),
            "mission": self.bench.mission,
            "question": self.bench.question,
            "max_ticks": self.bench.max_ticks,
        }

    def _end_episode(self, sess: _EpisodeSession, *, dirty_all: bool = False) -> _EpisodeEnd:
        if sess.end is not None:
            return sess.end
        seconds = time.monotonic() - sess.started
        output, metrics_error, cleanup = None, "", CleanupStatus.OK
        with self._using_context(repeat=sess.repeat, lease=sess.lease.resource_lease):
            try:
                if sess.trial.done and not sess.sample:
                    output = sess.trial.snapshot_output()
            except Exception as exc:
                metrics_error = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    if callable(close := getattr(sess.trial.env, "close", None)):
                        close()
                except Exception:
                    cleanup = CleanupStatus.FAILED
                finally:
                    abnormal = dirty_all or bool(metrics_error) or cleanup is not CleanupStatus.OK or not sess.trial.done
                    sess.lease.release(dirty_all=abnormal)
        sess.end = _EpisodeEnd(seconds, output, cleanup, metrics_error)
        _transition_session(sess, SessionState.ENDED)
        return sess.end

    def _finalize_session_locked(self, sess: _EpisodeSession, body: Mapping[str, Any]) -> tuple[runner.Record | None, str | None]:
        if sess.sample:
            if sess.state is SessionState.ENDED:
                _transition_session(sess, SessionState.FINALIZED)
            self.sessions.pop(sess.session_id, None)
            return None, None
        assert sess.end is not None
        status, err = self._parse_status(body)
        if status is None:
            return None, err
        if sess.end.metrics_error:
            status = Status.UNANSWERED
            body = {**body, "error_kind": "metrics_error", "error": sess.end.metrics_error}
        elif sess.end.output is not None:
            # The episode ended, so its outcome counts whatever the agent says: otherwise it could replay until it won.
            status = Status.ANSWERED
            body = {k: v for k, v in body.items() if k not in ("error", "error_kind", "named_exception", "termination", "limit_stop")}
        elif status is Status.ANSWERED:
            status = Status.DECLINED
            body = {**body, "error": "agent stopped before terminal state"}
        output = sess.end.output
        meta = body.get("meta")
        confs = meta.get("confidences") if isinstance(meta, Mapping) else None
        if output is not None and isinstance(confs, list):
            trace = [dict(step) for step in output["trace"]]
            for step, conf in zip(trace, confs, strict=False):
                step.setdefault("confidence", conf)
            output = {**output, "trace": trace}
        rec, rec_err = self._record_from_body(
            sess.case, status, body, output=output, repeat=sess.repeat, default_seconds=sess.end.seconds, cleanup_status=sess.end.cleanup
        )
        if rec is None:
            return None, rec_err
        self._persist_locked(rec)
        _transition_session(sess, SessionState.FINALIZED)
        self.sessions.pop(sess.session_id, None)
        return rec, None

    def step_episode(self, case_id: str, body: Mapping[str, Any], *, sample: bool) -> tuple[int, dict[str, Any]]:
        sid, choice = str(body.get("session_id", "")), str(body.get("choice", ""))
        with self.lock:
            sess = self.sessions.get(sid)
        if sess is None or sess.case.id != case_id or sess.sample != sample:
            return HTTPStatus.NOT_FOUND, {"error": f"no active session {sid!r} for {case_id!r}"}
        with sess.lock:
            if sess.state is not SessionState.ACTIVE:
                return HTTPStatus.CONFLICT, {"error": "episode already finished"}
            try:
                with self._using_context(repeat=sess.repeat, lease=sess.lease.resource_lease):
                    obs, outcome = sess.trial.step(choice)
            except (KeyError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"invalid choice {choice!r}: {exc}"}
            except BaseException:
                sess.lease.mark_dirty_all()
                raise
            finalized = False
            if sess.trial.done:
                step_dirty = False
                if not sess.sample and _STEP_TELEMETRY_KEYS.intersection(body.keys()):
                    st, _ = self._parse_status(body)
                    step_dirty = st in (Status.TRUNCATED, Status.UNANSWERED)
                self._end_episode(sess, dirty_all=step_dirty)
                with self.lock:
                    if sess.sample:
                        _transition_session(sess, SessionState.FINALIZED)
                        self.sessions.pop(sid, None)
                    elif _STEP_TELEMETRY_KEYS.intersection(body.keys()):
                        rec, err = self._finalize_session_locked(sess, body)
                        if err is not None:
                            return HTTPStatus.BAD_REQUEST, {"error": err}
                        finalized = rec is not None
                if finalized:
                    self._notify_progress()
            return HTTPStatus.OK, {
                "observation": obs.to_dict(),
                "outcome": outcome.to_dict(),
                "tick": len(sess.trial.trace),
                "done": sess.trial.done,
                "finalized": finalized,
            }

    def finish_episode(self, case_id: str, body: Mapping[str, Any], *, sample: bool) -> tuple[int, dict[str, Any]]:
        sid = str(body.get("session_id", ""))
        rep_opt, _ = self._parse_repeat(body)
        rep_val = rep_opt if rep_opt is not None else 0
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                if sample:
                    return HTTPStatus.OK, {"ok": True, "finalized": False}
                if (case_id, rep_val) in self.records:
                    return HTTPStatus.CONFLICT, {"error": f"trial {case_id!r} already finalized"}
                return HTTPStatus.NOT_FOUND, {"error": f"no session {sid!r} for {case_id!r}"}
        if sess.case.id != case_id or sess.sample != sample:
            return HTTPStatus.NOT_FOUND, {"error": f"no session {sid!r} for {case_id!r}"}
        with sess.lock:
            status, err = self._parse_status(body)
            if status is None:
                return HTTPStatus.BAD_REQUEST, {"error": err}
            if not sample:
                _, err = self._record_from_body(sess.case, status, body, output=None, repeat=sess.repeat)
                if err:
                    return HTTPStatus.BAD_REQUEST, {"error": err}
            self._end_episode(sess, dirty_all=(not sess.trial.done or status in (Status.TRUNCATED, Status.UNANSWERED)))
            with self.lock:
                if sid not in self.sessions:
                    if sample:
                        return HTTPStatus.OK, {"ok": True, "finalized": False}
                    if (case_id, sess.repeat) in self.records:
                        return HTTPStatus.CONFLICT, {"error": f"trial {case_id!r} already finalized"}
                    return HTTPStatus.NOT_FOUND, {"error": f"no session {sid!r} for {case_id!r}"}
                rec, err = self._finalize_session_locked(sess, body)
                if err is not None:
                    return HTTPStatus.BAD_REQUEST, {"error": err}
        if rec is not None:
            self._notify_progress()
        return HTTPStatus.OK, {"ok": True, "finalized": rec is not None, "status": rec.status.value if rec is not None else "sample"}

    def submit_generate(self, case_id: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.bench.task_kind is not TaskKind.GENERATE:
            return HTTPStatus.BAD_REQUEST, {"error": "generate submit is only valid for generate benchmarks"}
        case = self.cases_by_id.get(case_id)
        if case is None:
            return HTTPStatus.NOT_FOUND, {"error": f"unknown trial {case_id!r}"}
        rep, rep_err = self._parse_repeat(body)
        if rep is None:
            return HTTPStatus.BAD_REQUEST, {"error": rep_err}
        status, err = self._parse_status(body)
        if status is None:
            return HTTPStatus.BAD_REQUEST, {"error": err}
        output: dict[str, Any] | None = None
        if status is Status.ANSWERED:
            if "text" not in body and "output" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "expected 'text' or 'output' field"}
            output = dict(body["output"]) if isinstance(body.get("output"), Mapping) else {"text": str(body.get("text", ""))}
        rec, rec_err = self._record_from_body(case, status, body, output=output, repeat=rep)
        return (HTTPStatus.BAD_REQUEST, {"error": rec_err}) if rec is None else self._submit_record(rec)

    def prepare_workspace(self, case_id: str, *, repeat: int = 0) -> tuple[int, dict[str, Any]]:
        if self.bench.task_kind is not TaskKind.WORKSPACE or self.bench.prepare_workspace is None:
            return HTTPStatus.BAD_REQUEST, {"error": "prepare is only valid for workspace benchmarks"}
        case = self.cases_by_id.get(case_id)
        if case is None:
            return HTTPStatus.NOT_FOUND, {"error": f"unknown trial {case_id!r}"}
        if repeat < 0 or repeat >= self.repeats:
            return HTTPStatus.BAD_REQUEST, {"error": f"repeat {repeat} out of range [0, {self.repeats - 1}]"}
        self._reap_expired_workspaces()
        akey = (case_id, repeat)
        with self.lock:
            if self._closed:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "server stopped"}
            if akey in self.started_eval:
                return HTTPStatus.CONFLICT, {"error": f"evaluation trial {case_id!r} (repeat={repeat}) was already started or finalized"}
            self.started_eval.add(akey)
        tlease = self._acquire_slot(case)
        if tlease is None:
            with self.lock:
                self.started_eval.discard(akey)
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "all workspace slots are currently busy; retry later"}
        root = None
        try:
            root = ExecutionRoot.create(self._ws_tmp_root, prefix=self.bench.name)
            with self._using_context(repeat=repeat, lease=tlease.resource_lease):
                self.bench.prepare_workspace(case, root)
            baseline = root.snapshot_files()
            base = ws_mod.git_base(root.workspace)
        except BaseException:
            if root is not None:
                root.cleanup()
            tlease.release(dirty_all=True)
            with self.lock:
                self.started_eval.discard(akey)
            raise
        sid = uuid.uuid4().hex
        ws_sess = _WorkspaceSession(sid, case, repeat, root, baseline, base, tlease)
        with self.lock:
            closed_flag = self._closed
            if not closed_flag:
                self.ws_sessions[sid] = ws_sess
        if closed_flag:
            root.cleanup()
            tlease.release(dirty_all=True)
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "server stopped"}
        return HTTPStatus.OK, {
            "session_id": sid,
            "case_id": case.id,
            "repeat": repeat,
            "workspace": str(root.workspace),
            "mission": self.bench.mission,
            "payload": case.payload,
        }

    def submit_workspace(self, case_id: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.bench.task_kind is not TaskKind.WORKSPACE:
            return HTTPStatus.BAD_REQUEST, {"error": "workspace submit is only valid for workspace benchmarks"}
        sid = str(body.get("session_id", ""))
        with self.lock:
            ws_sess = self.ws_sessions.get(sid)
            if ws_sess is None or ws_sess.case.id != case_id:
                existing0 = self.records.get((case_id, 0))
                if existing0 is not None and existing0.status in FINAL and self.repeats == 1:
                    return HTTPStatus.CONFLICT, {"error": f"trial {case_id!r} already finalized"}
                return HTTPStatus.NOT_FOUND, {"error": "unknown workspace session"}
            akey = (case_id, ws_sess.repeat)
            existing = self.records.get(akey)
            if existing is not None and existing.status in FINAL:
                return HTTPStatus.CONFLICT, {"error": f"trial {case_id!r} (repeat={ws_sess.repeat}) already finalized"}
            if self._closed:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "server stopped"}
            status, err = self._parse_status(body)
            if status is None:
                return HTTPStatus.BAD_REQUEST, {"error": err}
            rec, err = self._record_from_body(
                ws_sess.case, status, body, output=None, repeat=ws_sess.repeat, default_seconds=time.monotonic() - ws_sess.started
            )
            if rec is None:
                return HTTPStatus.BAD_REQUEST, {"error": err}
            if not ws_sess.lock.acquire(blocking=False):
                return HTTPStatus.CONFLICT, {"error": "submission in progress"}
        try:
            output = None
            if rec.status is Status.ANSWERED:
                with self._using_context(repeat=ws_sess.repeat, lease=ws_sess.lease.resource_lease):
                    try:
                        output = ws_mod.capture(
                            ws_sess.case, ws_sess.root, ws_sess.baseline, ws_sess.base, self.bench.verify_workspace, body.get("solver_output")
                        )
                    except Unavailable as exc:
                        rec = rec.model_copy(update={
                            "status": Status.UNANSWERED, "termination": Termination.INFRA_ERROR,
                            "error": str(exc), "error_kind": "Unavailable", "meta": {**rec.meta, **exc.result.meta},
                        })
            _transition_session(ws_sess, SessionState.ENDED)
            rec = rec.model_copy(update={"output": output, "cleanup_status": ws_sess.root.cleanup()})
            ws_sess.lease.release(dirty_all=rec.needs_reset)
            with self.lock:
                self._persist_locked(rec)
                _transition_session(ws_sess, SessionState.FINALIZED)
                del self.ws_sessions[sid]
                remaining = sum(1 for k in self.attempt_keys if k not in self.records or self.records[k].status not in FINAL)
            self._notify_progress()
            return HTTPStatus.OK, {"ok": True, "status": rec.status.value, "repeat": rec.repeat, "remaining": remaining}
        except BaseException:
            ws_sess.root.cleanup()
            ws_sess.lease.release(dirty_all=True)
            with self.lock:
                self.ws_sessions.pop(sid, None)
                self.started_eval.discard(akey)
            raise
        finally:
            ws_sess.lock.release()

    def flush_open_sessions(self) -> None:
        with self.lock:
            self._closed = True
            open_sessions = list(self.sessions.values())
            workspaces = list(self.ws_sessions.values())
        for sess in open_sessions:
            with sess.lock:
                end = self._end_episode(sess, dirty_all=True)
                with self.lock:
                    if sess.session_id in self.sessions:
                        body = {"status": "unanswered", "error": "interrupted on shutdown"} if end.output is None else {}
                        self._finalize_session_locked(sess, body)
        for ws_sess in workspaces:
            with ws_sess.lock:
                with self.lock:
                    abandoned = self.ws_sessions.pop(ws_sess.session_id, None)
                if abandoned is not None:
                    if abandoned.state is SessionState.ACTIVE:
                        _transition_session(abandoned, SessionState.ENDED)
                    abandoned.root.cleanup()
                    abandoned.lease.release(dirty_all=True)
                    if abandoned.state is SessionState.ENDED:
                        _transition_session(abandoned, SessionState.FINALIZED)
        self._lease_manager.close()
        with contextlib.suppress(OSError):
            if self._ws_tmp_root.is_dir() and not any(self._ws_tmp_root.iterdir()):
                self._ws_tmp_root.rmdir()


class _ServerPhase(StrEnum):
    READY = "ready"
    RUNNING = "running"
    STOPPED = "stopped"


class BenchServer:
    """Threaded HTTP/JSON server hosting one or more benchmark selections."""

    def __init__(
        self,
        selections: Sequence[benchmark.Selection],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        sample_count: int = 2,
        sim_workers: int | None = None,
        role_clients: Mapping[str, ModelClient] | None = None,
        resource_pool: ReplicaPool | str | Path | Mapping[str, Any] | None = None,
        auth_token: str = "",
        workspace_timeout_s: float = 1800.0,
        slot_acquire_timeout_s: float = 5.0,
    ) -> None:
        self.host = host
        self._port = port
        self._auth_token = str(auth_token or "")
        if host not in _LOOPBACK_HOSTS and not self._auth_token:
            raise ValueError(f"refusing to bind BenchServer to non-loopback host {host!r} without an explicit auth_token")
        effective_roles = dict(role_clients) if role_clients is not None else dict(roles.current_role_clients())
        resolved_selections = [
            benchmark._merge_role_client_bindings(sel, {**effective_roles, **dict(sel.role_clients or {})})
            for sel in selections
        ]
        seen_names: set[str] = set()
        for sel in resolved_selections:
            if sel.benchmark.name in seen_names:
                raise ValueError(f"duplicate benchmark {sel.benchmark.name!r} in BenchServer selections")
            seen_names.add(sel.benchmark.name)

        self._lifecycle = threading.Lock()
        self._complete_cond = threading.Condition()
        self._phase = _ServerPhase.READY
        self._url = ""

        pool_entries: list[tuple[benchmark.Benchmark, int, str, int]] = []
        total_eligible_conc = 0
        for sel in resolved_selections:
            if sel.benchmark.task_kind is not TaskKind.EPISODE:
                continue
            n_cases = len(sel.cases())
            if n_cases <= 0:
                continue
            n_trials = n_cases * max(1, sel.repeats)
            mp = sel.max_parallel if sel.max_parallel is not None else sel.benchmark.max_parallel
            eff_cap = min(n_trials, mp) if mp > 0 else n_trials
            pool_entries.append((sel.benchmark, n_trials, "", eff_cap))
            total_eligible_conc += eff_cap

        bench_roles: dict[tuple[str, str], ModelClient] = {
            (sel.benchmark.name, rname): client
            for sel in resolved_selections
            if sel.role_clients
            for rname, client in sel.role_clients.items()
        }
        sp_plan = pool.build_sim_pool(
            pool_entries,
            workers=max(1, total_eligible_conc) if total_eligible_conc > 0 else 1,
            sim_workers=sim_workers,
            role_clients=effective_roles,
            benchmark_role_clients=bench_roles or None,
            has_solver=True,
        )
        self._sim_pool: pool.SimPool | None = sp_plan.sim_pool

        with contextlib.ExitStack() as res_stack:
            if self._sim_pool is not None:
                res_stack.callback(self._sim_pool.close)
            rpool, owns_rpool = engine.resolve_resource_pool(resource_pool)
            if owns_rpool and rpool is not None:
                res_stack.callback(rpool.close)
            paths = [benchmark.shard_file(s.out).resolve().with_suffix(".lock") for s in resolved_selections]
            if len(set(paths)) != len(paths):
                raise ValueError("duplicate output directory")
            for path in sorted(paths):
                res_stack.enter_context(QuotaPool(1, lock_path=path).acquire())
            self.served = {
                sel.benchmark.name: _ServedBenchmark(
                    sel,
                    sample_count=sample_count,
                    sim_pool=self._sim_pool,
                    role_clients=effective_roles,
                    resource_pool=rpool,
                    workspace_timeout_s=workspace_timeout_s,
                    slot_acquire_timeout_s=slot_acquire_timeout_s,
                    on_progress=self._notify_complete,
                )
                for sel in resolved_selections
            }
            for sb in self.served.values():
                res_stack.callback(sb.flush_open_sessions)
            required_keys = sorted({k for sb in self.served.values() for k in sb._lease_policy.required_keys})
            if rpool is not None and required_keys:
                rpool.preflight(required_keys)
            self._resources = res_stack.pop_all()

    def _notify_complete(self) -> None:
        with self._complete_cond:
            self._complete_cond.notify_all()

    @property
    def url(self) -> str:
        if self._phase is not _ServerPhase.RUNNING:
            raise RuntimeError("BenchServer is not running")
        return self._url

    def benchmark_url(self, name: str) -> str:
        return f"{self.url}/b/{urllib.parse.quote(name, safe='')}"

    def is_complete(self) -> bool:
        return all(s.is_complete() for s in self.served.values())

    def wait_until_complete(self, timeout: float | None = None) -> bool:
        """Block on a `threading.Condition` (zero busy-polling) until all trials finalize or `timeout` elapses."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._complete_cond:
            while not self.is_complete():
                if self._phase is _ServerPhase.STOPPED:
                    return self.is_complete()
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False
                    self._complete_cond.wait(timeout=rem)
                else:
                    self._complete_cond.wait(timeout=1.0)
            return True

    def start(self) -> BenchServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = _SERVER_SOCKET_TIMEOUT_S

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _authorized(self) -> bool:
                if not parent._auth_token:
                    return True
                auth = self.headers.get("Authorization", "")
                return auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), parent._auth_token)

            def _send_json(self, code: int, data: Any) -> None:
                raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(int(code))
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    if int(code) == int(HTTPStatus.SERVICE_UNAVAILABLE):
                        self.send_header("Retry-After", "5")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            def _send_bytes(self, code: int, raw: bytes, content_type: str = "application/octet-stream") -> None:
                self.send_response(int(code))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                raw_bytes = _read_http_body(self.rfile, self.headers)
                if not raw_bytes:
                    return {}
                body = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
                json.dumps(body, allow_nan=False)
                return body

            def do_GET(self) -> None:
                parts = [urllib.parse.unquote(p) for p in urllib.parse.urlsplit(self.path).path.strip("/").split("/") if p]
                if parts == ["health"]:
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                if parts == ["benchmarks"]:
                    self._send_json(HTTPStatus.OK, [s.info() for s in parent.served.values()])
                    return
                if len(parts) >= 3 and parts[0] == "b" and parts[1] in parent.served:
                    sb, rest = parent.served[parts[1]], parts[2:]
                    if rest == ["info"]:
                        self._send_json(HTTPStatus.OK, sb.info())
                        return
                    if rest == ["samples"]:
                        self._send_json(HTTPStatus.OK, sb.samples_payload())
                        return
                    if rest == ["trials"]:
                        self._send_json(HTTPStatus.OK, sb.trials_list())
                        return
                    if len(rest) >= 2 and rest[0] == "trials":
                        cid = "/".join(rest[1:])
                        case = sb.get_trial(cid)
                        self._send_json(HTTPStatus.OK, case) if case is not None else self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown trial {cid!r}"})
                        return
                    if len(rest) >= 2 and rest[0] == "assets":
                        target = sb.resolve_asset("/".join(rest[1:]))
                        if target is None:
                            self._send_json(HTTPStatus.FORBIDDEN, {"error": "asset not allowed or missing"})
                        else:
                            ctype = "image/png" if target.suffix.lower() == ".png" else "application/octet-stream"
                            self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype)
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {self.path!r}"})

            def do_POST(self) -> None:
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                parts = [urllib.parse.unquote(p) for p in urllib.parse.urlsplit(self.path).path.strip("/").split("/") if p]
                if len(parts) >= 5 and parts[0] == "b" and parts[1] in parent.served:
                    sb, bucket, case_id, action = parent.served[parts[1]], parts[2], "/".join(parts[3:-1]), parts[-1]
                    try:
                        body = self._read_json()
                    except OverflowError as exc:
                        self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                        return
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
                        return
                    if bucket == "trials" and action == "submit":
                        handlers = {
                            TaskKind.CLOSED: sb.submit_closed,
                            TaskKind.GENERATE: sb.submit_generate,
                            TaskKind.WORKSPACE: sb.submit_workspace,
                        }
                        fn = handlers.get(sb.bench.task_kind)
                        code, payload = fn(case_id, body) if fn else (HTTPStatus.BAD_REQUEST, {"error": f"submit not supported for {sb.bench.kind}"})
                        self._send_json(code, payload)
                        return
                    if bucket == "trials" and action == "prepare":
                        rep, rep_err = sb._parse_repeat(body)
                        if rep is None:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"error": rep_err})
                            return
                        self._send_json(*sb.prepare_workspace(case_id, repeat=rep))
                        return
                    if bucket in ("trials", "samples"):
                        is_sample = bucket == "samples"
                        if action == "reset":
                            rep = 0
                            if not is_sample:
                                rep_opt, rep_err = sb._parse_repeat(body)
                                if rep_opt is None:
                                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": rep_err})
                                    return
                                rep = rep_opt
                            self._send_json(*sb.reset_episode(case_id, sample=is_sample, repeat=rep))
                            return
                        if action == "step":
                            self._send_json(*sb.step_episode(case_id, body, sample=is_sample))
                            return
                        if action == "finish":
                            self._send_json(*sb.finish_episode(case_id, body, sample=is_sample))
                            return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {self.path!r}"})

        class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            request_queue_size = 128

        with self._lifecycle:
            if self._phase is _ServerPhase.RUNNING:
                return self
            if self._phase is _ServerPhase.STOPPED:
                raise RuntimeError("BenchServer has stopped; create a new server to reacquire its writer leases")
            try:
                httpd = _ReuseThreadingHTTPServer((self.host, self._port), Handler)
                self._resources.callback(httpd.server_close)
                thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, name="benchrunner-http", daemon=True)
                thread.start()
                self._resources.callback(thread.join)
                self._resources.callback(httpd.shutdown)
                host, port = httpd.server_address[:2]
                self._url = f"http://{host}:{port}"
                self._phase = _ServerPhase.RUNNING
            except BaseException:
                self._phase = _ServerPhase.STOPPED
                self._resources.close()
                raise
        return self

    def stop(self) -> None:
        with self._lifecycle:
            self._phase = _ServerPhase.STOPPED
            self._resources.close()
        self._notify_complete()

    def __enter__(self) -> BenchServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


__all__ = ["BenchServer", "SessionState"]
