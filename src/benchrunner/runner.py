"""Durable trial `Record` schema, attribution-guarded `build_record` / `attempt`, and atomic JSONL storage.

Never opens `key.jsonl`. Strictly separates execution failure, harness-owned truncation,
swallowed inner exceptions, and scoring errors so infra faults never silently collapse into `0.0`.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import artifacts
from .checks import CheckSummary
from .context import TrialContext, current_trial_context, using_trial_context
from .dataset import Case
from .plan import case_digest as compute_case_digest
from .types import (
    FINAL,
    CleanupStatus,
    LimitStop,
    ProvenanceClass,
    ScoringStatus,
    SolverError,
    SolveResult,
    Status,
    Termination,
    Usage,
    model_swapped,
)

Work = Callable[[Case], SolveResult]
"""Turn one case into a `SolveResult`, or raise a `SolverError`."""

_DEFAULT_TERMINATION: dict[Status, Termination] = {
    Status.TRUNCATED: Termination.HARNESS_LIMIT,
    Status.UNANSWERED: Termination.INFRA_ERROR,
    Status.INVALID: Termination.PARSE_FAILURE,
    Status.UNSUPPORTED: Termination.UNKNOWN,
    Status.UNPLAYABLE: Termination.INFRA_ERROR,
}


class Record(BaseModel):
    """Durable, immutable per-attempt outcome carrying all 3 orthogonal axes and provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case: str
    status: Status
    scoring_status: ScoringStatus = ScoringStatus.NONE
    cleanup_status: CleanupStatus = CleanupStatus.OK
    termination: Termination = Termination.AGENT_STOP
    limit_stop: LimitStop | None = None
    repeat: int = 0
    coordinate_id: str = ""
    case_digest: str = ""
    output: Any = None
    error: str = ""
    error_kind: str = ""
    named_exception: str = ""
    requested_model: str = ""
    observed_model: str = ""
    checks: CheckSummary | None = None
    provenance: ProvenanceClass | None = None
    usage: Usage = Usage()
    seconds: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    exchanges: tuple[dict[str, Any], ...] = ()
    meta: dict[str, Any] = {}

    @property
    def attempt_key(self) -> tuple[str, int]:
        return (self.case, self.repeat)

    @property
    def needs_reset(self) -> bool:
        return self.cleanup_status is CleanupStatus.FAILED or self.status in (Status.TRUNCATED, Status.UNANSWERED)

    @property
    def model_downgraded(self) -> bool:
        return model_swapped(self.requested_model, self.observed_model)


@dataclass(frozen=True)
class Tally:
    """Outcome counts across a run, including trials resumed from earlier starts."""

    ended: Mapping[Status, int]
    resumed: int

    @property
    def complete(self) -> bool:
        return all(status in FINAL for status, count in self.ended.items() if count)


class Stopped(RuntimeError):
    """Run halted early (bad credentials, consecutive failures, or signal); re-run to resume."""


def default_termination(status: Status) -> Termination:
    """Map a trial `Status` to its default `Termination` reason."""
    return _DEFAULT_TERMINATION.get(status, Termination.AGENT_STOP)


def build_record(
    case: Case,
    *,
    status: Status,
    repeat: int = 0,
    coordinate_id: str = "",
    output: Any = None,
    error: str = "",
    error_kind: str = "",
    named_exception: str = "",
    termination: Termination | None = None,
    limit_stop: LimitStop | None = None,
    cleanup_status: CleanupStatus = CleanupStatus.OK,
    requested_model: str = "",
    observed_model: str = "",
    usage: Usage | None = None,
    seconds: float = 0.0,
    exchanges: Sequence[dict[str, Any]] = (),
    meta: Mapping[str, Any] = (),
    keep_output_on_truncated: bool = True,
) -> Record:
    """Single-owner `Record` builder enforcing attribution guards across local trials and `BenchServer`."""
    eff_usage = usage if usage is not None else Usage()
    eff_status = status
    eff_term = termination if termination is not None else default_termination(status)
    eff_error, eff_kind, eff_output = error, error_kind, output

    # Attribution guard 1: swallowed inner exception -> NEVER accept as 0.0.
    if named_exception:
        eff_status = Status.UNANSWERED
        eff_term = Termination.INFRA_ERROR
        eff_error = eff_error or f"inner harness reported swallowed exception: {named_exception}"
        eff_kind = eff_kind or named_exception
        eff_output = None
    # Attribution guard 2: harness-owned limit stop is ALWAYS TRUNCATED (never scored 0.0).
    elif limit_stop is not None and limit_stop.owner == "harness":
        eff_status = Status.TRUNCATED
        eff_term = Termination.HARNESS_LIMIT
        if not keep_output_on_truncated:
            eff_output = None

    checks_obj: CheckSummary | None = None
    if eff_status is Status.ANSWERED and isinstance(eff_output, Mapping) and isinstance(eff_output.get("checks"), Mapping):
        try:
            checks_obj = CheckSummary.model_validate(eff_output["checks"])
        except Exception:
            checks_obj = None

    return Record(
        case=case.id,
        repeat=repeat,
        coordinate_id=coordinate_id,
        case_digest=compute_case_digest(case),
        status=eff_status,
        cleanup_status=cleanup_status,
        termination=eff_term,
        limit_stop=limit_stop,
        output=eff_output,
        error=eff_error,
        error_kind=eff_kind,
        named_exception=named_exception,
        requested_model=requested_model,
        observed_model=observed_model,
        checks=checks_obj,
        usage=eff_usage,
        seconds=seconds,
        exchanges=tuple(exchanges),
        meta=dict(meta),
    )


def attempt(
    case: Case,
    work: Work,
    *,
    repeat: int = 0,
    coordinate_id: str = "",
    ctx: TrialContext | None = None,
) -> Record:
    """Run one case through `work`, mapping `SolverError` subclasses to `Record`; bugs re-raise."""
    started = time.monotonic()
    rep = int(repeat)
    active = current_trial_context()
    if ctx is not None:
        eff_ctx = ctx if ctx.repeat == rep else ctx.with_updates(repeat=rep)
        cm: contextlib.AbstractContextManager[TrialContext | None] = (
            contextlib.nullcontext(eff_ctx) if active is eff_ctx else using_trial_context(eff_ctx)
        )
    elif active is not None and active.repeat == rep:
        cm = contextlib.nullcontext(active)
    else:
        cm = using_trial_context(repeat=rep)
    try:
        with cm:
            res = work(case)
    except SolverError as exc:
        if exc.status is None:
            raise
        res = exc.result or SolveResult(None)
        return build_record(
            case, status=exc.status, repeat=repeat, coordinate_id=coordinate_id,
            limit_stop=exc.limit_stop,
            error=str(exc), error_kind=type(exc).__name__, seconds=time.monotonic() - started,
            usage=exc.usage if exc.usage is not None else res.usage, cleanup_status=res.cleanup_status,
            requested_model=res.requested_model, observed_model=res.observed_model,
            exchanges=res.exchanges, meta=res.meta,
        )

    return build_record(
        case, status=Status.ANSWERED, repeat=repeat, coordinate_id=coordinate_id, output=res.output,
        termination=res.termination, limit_stop=res.limit_stop, cleanup_status=res.cleanup_status,
        named_exception=res.named_exception, requested_model=res.requested_model, observed_model=res.observed_model,
        usage=res.usage, seconds=time.monotonic() - started, exchanges=res.exchanges, meta=res.meta,
    )


def load_all(records: Path, *, resolve_artifacts: bool = False) -> list[Record]:
    """Read every valid record in order, ignoring a truncated trailing line."""
    found: list[Record] = []
    if not records.is_file():
        return found
    lines = records.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            found.append(Record.model_validate_json(line))
        except ValueError as exc:
            if index == len(lines) and not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except ValueError:
                    break
            raise ValueError(f"corrupt record {records}:{index}") from exc
    if resolve_artifacts:
        return [artifacts.resolve_record(rec, records.parent) for rec in found]
    return found


def finished_attempts(records: Path) -> dict[tuple[str, int], Status]:
    """`(case_id, repeat)` pairs with a final status."""
    latest: dict[tuple[str, int], Record] = {}
    for rec in load_all(records):
        latest[rec.attempt_key] = rec
    return {key: rec.status for key, rec in latest.items() if rec.status in FINAL}


def append_record(records: Path, record: Record) -> Record:
    """Offload bulky payloads into `artifacts/`, append one compact record atomically, and return it."""
    records.parent.mkdir(parents=True, exist_ok=True)
    compacted = artifacts.offload_record(record, records.parent)
    with open(records, "a", encoding="utf-8") as fh:
        fh.write(compacted.model_dump_json() + "\n")
    return compacted


def _mend(records: Path) -> None:
    if not records.is_file():
        return
    raw = records.read_bytes()
    if raw and not raw.endswith(b"\n"):
        start = raw.rfind(b"\n") + 1
        try:
            json.loads(raw[start:])
        except ValueError:
            with records.open("r+b") as stream:
                stream.truncate(start)
        else:
            Record.model_validate_json(raw[start:])
            with records.open("ab") as stream:
                stream.write(b"\n")
