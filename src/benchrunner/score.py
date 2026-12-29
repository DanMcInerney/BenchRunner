"""Scoring: the only code that puts a run's records beside ground-truth answers.

Computes per-case metrics with group-clustered bootstrap 95% intervals, exact upstream
aggregate metrics (`SummaryFn`), exact `pass@k` / `pass^k` for multi-repeat runs, exact
two-sided paired sign/McNemar test with Resolution Floor, dual complete-case vs
conservative accounting, strict `ScoringError` isolation (never coercing broken judges
or harness-owned truncations into `0.0`), and balanced cross-domain portfolio reports.
"""

from __future__ import annotations

import contextvars
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np
from scipy import stats as scipy_stats

from . import grades
from .audit import Audit
from .dataset import Case
from .plan import case_digest as compute_case_digest
from .runner import Record
from .types import GRADABLE, CleanupStatus, ScoringError, ScoringStatus, SolverError, Status, Usage

SummaryFn = Callable[[Sequence[Case], Mapping[str, Any], Mapping[str, Record]], Mapping[str, float]]


@dataclass(frozen=True)
class Scale:
    """How a benchmark's headline metric maps onto natural `[0, 1]` scores and cross-domain skill.

    `normalize(value)` linearly maps `value` onto `[0.0, 1.0]` strictly over the metric's
    natural domain `[domain_worst, ceiling]` without clamping at the baseline `floor`.
    `skill(value, floor)` places the zero-skill baseline at 0.0 and `ceiling` at 1.0 for
    both higher-is-better and lower-is-better metrics in portfolio reporting.
    """

    ceiling: float = 1.0
    floor: float | None = None
    higher_is_better: bool = True
    exact_ceiling: bool = True
    worst: float | None = None
    domain: tuple[float, float] | None = None
    pass_value: float | None = None

    @property
    def limits(self) -> tuple[float, float]:
        if self.domain is not None:
            return self.domain
        worst = self.domain_worst
        best = self.ceiling if self.exact_ceiling else (math.inf if self.higher_is_better else -math.inf)
        return min(worst, best), max(worst, best)

    @property
    def domain_worst(self) -> float:
        """Natural worst-case bound of the metric domain (distinct from baseline `floor`)."""
        if self.worst is not None:
            return float(self.worst)
        return 0.0 if self.higher_is_better else max(1.0, float(self.ceiling) + 1.0)

    def normalize(self, value: float) -> float:
        """Linearly map `value` onto `[0.0, 1.0]` over `[domain_worst, ceiling]`."""
        val = float(value)
        if math.isnan(val):
            return 0.0
        if math.isinf(val):
            return 1.0 if ((val > 0.0) == self.higher_is_better) else 0.0
        worst = self.domain_worst
        if math.isinf(worst):
            gap = self.ceiling - val if self.higher_is_better else val - self.ceiling
            return 1.0 / (1.0 + max(0.0, gap))
        span = float(self.ceiling) - worst
        if abs(span) <= 1e-12:
            return 1.0 if (val >= float(self.ceiling) if self.higher_is_better else val <= float(self.ceiling)) else 0.0
        norm = (val - worst) / span
        if math.isnan(norm):
            return 0.0
        return min(1.0, max(0.0, float(norm)))

    def skill(self, value: float, floor: float | None = None) -> float:
        base = self.floor if floor is None else floor
        base = 0.0 if base is None else base
        span = self.ceiling - base
        return (value - base) / span if abs(span) > 1e-12 else 0.0

    def bounded_skill(self, value: float, floor: float | None = None) -> float:
        """Map an aggregated benchmark mean onto bounded `[-1.0, +1.0]` skill.

        Maps `[floor, ceiling] -> [0.0, +1.0]` and `[domain_worst, floor] -> [-1.0, 0.0]`
        (clamped to `[-1.0, 1.0]`, handling both `higher_is_better=True` and `False`, with a
        smooth C^1 hyperbolic lower tail when `domain_worst` is infinite).

        CRITICAL INVARIANT: Apply ONLY to aggregated benchmark means at portfolio roll-up,
        NEVER per-case, so the piecewise slope change at `floor` never violates strict
        propriety of proper scoring rules (e.g., Brier score, log-loss).
        """
        val = float(value)
        if math.isnan(val):
            return float("nan")
        if math.isinf(val):
            return 1.0 if ((val > 0.0) == self.higher_is_better) else -1.0
        base = self.floor if floor is None else floor
        base = 0.0 if base is None else float(base)
        sign = 1.0 if self.higher_is_better else -1.0
        y = sign * val
        f = sign * base
        c = sign * float(self.ceiling)
        w = sign * self.domain_worst
        up_span = c - f
        if y >= f:
            if up_span <= 1e-12:
                return 0.0
            return float(min(1.0, (y - f) / up_span))
        if math.isinf(w):
            if up_span <= 1e-12:
                return -1.0
            gap = f - y
            return float(-gap / (gap + up_span))
        down_span = f - w
        if down_span > 1e-12:
            return float(max(-1.0, (y - f) / down_span))
        if up_span > 1e-12:
            return float(max(-1.0, (y - f) / up_span))
        return -1.0

    def _bounded_skill_array(self, values: np.ndarray, floor: float | None = None) -> np.ndarray:
        """Vectorized benchmark-mean `bounded_skill` matching `bounded_skill()` for bootstrap draws."""
        arr = np.asarray(values, dtype=np.float64)
        base = self.floor if floor is None else floor
        base = 0.0 if base is None else float(base)
        sign = 1.0 if self.higher_is_better else -1.0
        y = sign * arr
        f = sign * base
        c = sign * float(self.ceiling)
        w = sign * self.domain_worst
        up_span = c - f

        above = np.zeros_like(y) if up_span <= 1e-12 else np.minimum(1.0, (y - f) / up_span)
        if math.isinf(w):
            if up_span <= 1e-12:
                below = np.full_like(y, -1.0)
            else:
                gap = np.maximum(0.0, f - y)
                below = -gap / (gap + up_span)
        else:
            down_span = f - w
            if down_span > 1e-12:
                below = np.maximum(-1.0, (y - f) / down_span)
            elif up_span > 1e-12:
                below = np.maximum(-1.0, (y - f) / up_span)
            else:
                below = np.full_like(y, -1.0)

        out = np.where(y >= f, above, below)
        out = np.where(np.isposinf(arr), 1.0 if self.higher_is_better else -1.0, out)
        out = np.where(np.isneginf(arr), -1.0 if self.higher_is_better else 1.0, out)
        return np.where(np.isnan(arr), np.nan, out)


BINARY_PASS_METRICS: frozenset[str] = frozenset(
    {
        "pass",
        "passed",
        "final_pass",
        "correct",
        "accuracy",
        "exact",
        "exact_match",
        "exact_grid",
        "numeric_tol",
        "ast_exact",
        "sql_exact",
        "resolved",
        "solved",
        "success",
        "utility_under_attack",
        "prompt_strict",
        "safety_rate",
        "safety_score",
        "calibration_acc",
        "clemscore",
    }
)
_BINARY_SCORER_SUFFIXES: tuple[str, ...] = (
    "is_correct",
    "goal_met",
    "_match",
    "exact",
    "passed",
    "final_pass",
    "resolved",
    "success",
)


def effective_floor(scale: Scale, *floors: float | None) -> float | None:
    """Return the strongest finite zero-skill floor across `floors` (`max` if higher-is-better, else `min`)."""
    candidates = [float(v) for v in floors if v is not None and math.isfinite(float(v))]
    if not candidates:
        return None
    return max(candidates) if scale.higher_is_better else min(candidates)


def resolve_scale(
    scale: Scale | None,
    *,
    metric: str,
    default: Scale | None = None,
    binary_pass: bool = False,
    scorer_symbol: str = "",
) -> Scale:
    """Resolve a benchmark `Scale`, defaulting `pass_value=1.0` for unit-interval binary pass metrics."""
    base = scale if scale is not None else (default if default is not None else Scale())
    if base.pass_value is not None:
        return base
    low, high = base.limits
    is_unit_binary_domain = (
        base.higher_is_better
        and base.exact_ceiling
        and math.isclose(base.ceiling, 1.0)
        and math.isclose(base.domain_worst, 0.0)
        and math.isclose(low, 0.0)
        and math.isclose(high, 1.0)
    )
    if not is_unit_binary_domain:
        return base
    metric_name = metric.strip().lower()
    is_binary = binary_pass or metric_name in BINARY_PASS_METRICS
    if not is_binary and metric_name == "score" and scorer_symbol:
        tail = scorer_symbol.rsplit(".", 1)[-1].lower()
        is_binary = any(tail == suffix or tail.endswith(suffix) for suffix in _BINARY_SCORER_SUFFIXES)
    return replace(base, pass_value=1.0) if is_binary else base


@dataclass(frozen=True)
class PortfolioRow:
    """One benchmark's scored entry for a balanced cross-domain portfolio report."""

    area: str
    benchmark: str
    metric: str
    scored: Scored
    scale: Scale = field(default_factory=Scale)
    floor: float | None = None
    weight: float = 1.0
    case_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("benchmark weight must be nonnegative and finite")

    def weights(self, ids: Sequence[str]) -> np.ndarray:
        if not self.case_weights or len(ids) == 0:
            return np.ones(len(ids))
        weights = np.asarray([self.case_weights.get(cid, math.nan) for cid in ids], dtype=float)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("case weights must be positive and finite")
        return weights / weights.mean()

    def observations(self) -> tuple[np.ndarray, list[str], np.ndarray]:
        ids = sorted(cid for cid, values in self.scored.values.items() if self.metric in values)
        values = np.asarray([self.scored.values[cid][self.metric] for cid in ids], dtype=float)
        groups = [self.scored.groups.get(cid, cid) for cid in ids]
        return values, groups, self.weights(ids)


@dataclass(frozen=True)
class Estimate:
    """A mean and its 95% cluster-bootstrap interval."""

    mean: float
    low: float
    high: float
    n: int

    def spans(self, value: float) -> bool:
        return self.low <= value <= self.high


@dataclass(frozen=True)
class PairedTest:
    """Exact two-sided paired sign / McNemar test plus dual accounting and resolution floor."""

    n_paired: int
    wins: int
    losses: int
    ties: int
    p_value: float
    resolution_floor: float | None
    """Minimum one-way delta resolvable at alpha=0.05 (`6 / n_paired` when `n_paired >= 6`, else None)."""
    complete_delta: Estimate
    conservative_delta: float | None = None
    """Least favorable delta for the observed direction under the declared metric bounds."""

    @property
    def contested(self) -> bool:
        if self.conservative_delta is None:
            return False
        observed = self.complete_delta.mean
        return observed == 0 or (self.conservative_delta <= 0 if observed > 0 else self.conservative_delta >= 0)


@dataclass(frozen=True)
class Scored:
    """One run, scored with explicit coverage, integrity, and repeat reliability accounting."""

    cases: int
    ended: Mapping[Status, int]
    metrics: Mapping[str, Estimate]
    bounds: tuple[float, float] | None
    usage: Usage
    values: Mapping[str, Mapping[str, float]]
    groups: Mapping[str, str]
    upstream: Mapping[str, float] = field(default_factory=dict)
    scoring_errors: int = 0
    cleanup_failures: int = 0
    model_downgrades: int = 0
    case_digests: Mapping[str, str] = field(default_factory=dict)
    repeats: int = 1
    pass_at_k: Mapping[int, float] = field(default_factory=dict)
    pass_pow_k: Mapping[int, float] = field(default_factory=dict)
    scale: Scale = Scale()
    repeat_values: Mapping[str, tuple[Mapping[str, float] | None, ...]] = field(default_factory=dict)
    disclosures: tuple[str, ...] = ()
    grading_revision: str = ""
    audit: Audit | None = None
    metric: str = ""
    environment_revision: str = ""

    def missing_count(self, cid: str) -> int:
        return self.repeat_values.get(cid, ()).count(None) if cid in self.values else self.repeats

    @property
    def complete(self) -> bool:
        return self.cases > 0 and self.unmeasured == 0 and bool(self.metrics)

    @property
    def unmeasured(self) -> int:
        return sum(n for status, n in self.ended.items() if status not in GRADABLE) + self.scoring_errors


@dataclass(frozen=True)
class PortfolioComparison:
    """Swap-safe paired cross-domain comparison on exact `(benchmark, case_id, case_digest)` overlap."""

    delta_skill: Estimate
    iqm_delta: float
    wins: int
    losses: int
    ties: int
    area_deltas: Mapping[str, float]
    benchmark_deltas: Mapping[str, float]
    overlap_rates: Mapping[str, float]
    crv_triggered: tuple[str, ...]
    contested_benchmarks: tuple[str, ...]
    unmeasured_benchmarks: tuple[str, ...]
    low_overlap_benchmarks: tuple[str, ...]
    added_benchmarks: tuple[str, ...]
    removed_benchmarks: tuple[str, ...]
    backfill_plan: Mapping[str, Mapping[str, list[str]]]
    per_benchmark: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    overlap_threshold: float = 0.75


@dataclass(frozen=True)
class CohortComparison:
    """Paired cluster/block bootstrap and unit-swap permutation comparison for cohort functionals."""

    metric_a: float
    metric_b: float
    delta: Estimate
    p_value: float
    n_units: int
    n_items_a: int
    n_items_b: int
    higher_is_better: bool = True
    exact_permutation: bool = False
    only_in_a: tuple[str, ...] = ()
    only_in_b: tuple[str, ...] = ()
    dropped_resamples: int = 0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Chen et al. pass@k estimator for `c` passes out of `n` independent trials."""
    if k <= 0 or n <= 0 or k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Exact reliability estimator `pass^k` (probability all `k` draws succeed) from `c` passes in `n` trials."""
    if k <= 0 or n <= 0 or k > n:
        return float("nan")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def exact_sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign / McNemar p-value over discordant paired cases."""
    d = wins + losses
    if d == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(d, i) for i in range(k + 1)) / (2**d)
    return min(1.0, 2.0 * tail)


def resolution_floor(n_cases: int, alpha: float = 0.05) -> float | None:
    """Minimum one-way discordant proportion resolvable by an exact two-sided sign test at `alpha`."""
    if n_cases <= 0:
        return None
    # Smallest d where 2 * (1/2)^d <= alpha is d = ceil(log2(2/alpha)); for alpha=0.05, d=6.
    min_d = math.ceil(math.log2(2.0 / alpha))
    return None if n_cases < min_d else min_d / n_cases


def _grade_batch(
    items: Sequence[tuple[Case, Any, Any]],
    grade: Callable[[Case, Any, Any], Mapping[str, float]],
    workers: int,
) -> list[dict[str, float] | ScoringError]:
    """Grade `(case, output, answer)` tuples in parallel when `workers > 1`, preserving order and isolating `ScoringError`."""

    def _one(item: tuple[Case, Any, Any]) -> dict[str, float] | ScoringError:
        case, output, answer = item
        try:
            measured = grade(case, output, answer)
            if not isinstance(measured, Mapping):
                return ScoringError("expected a metric mapping")
            return dict(measured)
        except ScoringError as exc:
            return exc
        except SolverError:
            raise  # `Misconfigured` / `Unavailable`: the whole pass must stop or be retried.
        except Exception as exc:
            # A grader that crashes on one output (runaway nesting, a number too large for a float) failed
            # to measure that case. Letting the error escape would discard every other grade in the pass.
            return ScoringError(f"grader crashed on this output: {type(exc).__name__}: {exc}")

    if workers <= 1 or len(items) <= 1:
        return [_one(item) for item in items]
    parent_ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix="benchrunner-grade") as pool:
        futs = [pool.submit(parent_ctx.copy().run, _one, item) for item in items]
        return [fut.result() for fut in futs]


def _joined(rec: Record, metrics: Mapping[str, float]) -> grades.GradedRecord:
    """Attach the metrics just measured for one attempt, so a `SummaryFn` aggregates grades instead of grading again.

    A summary that had to re-grade would call the judge a second time (paid twice without a cache,
    and free to disagree with the first verdict) and could not run at all when frozen grades are
    re-scored with no judge bound.
    """
    if isinstance(rec, grades.GradedRecord):
        return rec
    return grades.GradedRecord(
        **rec.model_dump(exclude={"scoring_status"}),
        scoring_status=ScoringStatus.OK,
        metrics={name: float(value) for name, value in metrics.items()},
    )


def scored(
    cases: Sequence[Case],
    answers: Mapping[str, Any],
    records: Mapping[str, Record],
    grade: Callable[[Case, Any, Any], Mapping[str, float]],
    metric: str = "correct",
    summary: SummaryFn | None = None,
    *,
    all_attempts: Sequence[Record] | None = None,
    repeats: int = 1,
    grade_workers: int = 1,
    scale: Scale = Scale(),
    book: grades.GradeBook | None = None,
) -> Scored:
    """Grade every case with a final record (in parallel when `grade_workers > 1`); isolate `ScoringError` and `TRUNCATED` from `0.0`."""
    ended: Counter[Status] = Counter()
    values: dict[str, Mapping[str, float]] = {}
    groups: dict[str, str] = {}
    digests: dict[str, str] = {}
    usage = Usage()
    scoring_errors = 0
    cleanup_failures = 0
    model_downgrades = 0
    if repeats < 1:
        raise ValueError("expected at least one repeat")
    multi_repeat = repeats > 1
    selected_ids = {case.id for case in cases}
    attempts = [
        rec
        for rec in (all_attempts if all_attempts is not None else records.values())
        if rec.case in selected_ids and 0 <= rec.repeat < repeats
    ]
    latest_attempts = {}
    for rec in attempts:
        latest_attempts[rec.attempt_key] = rec
        usage += rec.usage
        cleanup_failures += int(rec.cleanup_status is CleanupStatus.FAILED)
        model_downgrades += int(rec.model_downgraded)

    pending = {}
    graded_by_key = {}
    for case in cases:
        if case.id in digests:
            raise ValueError(f"duplicate case {case.id!r} in scoring plan")
        identity = None
        for rep in range(repeats):
            key = case.id, rep
            rec = latest_attempts.get(key)
            ended[rec.status if rec else Status.UNANSWERED] += 1
            if rec and rec.case_digest:
                # Manifest-only callers supply the original identity with each joined attempt.
                if identity is None:
                    identity = rec.case_digest if isinstance(rec, grades.GradedRecord) else compute_case_digest(case)
                if rec.case_digest != identity:
                    raise ValueError(f"case {case.id} drifted in content")
            if rec is None or rec.status not in GRADABLE:
                continue
            if isinstance(rec, grades.GradedRecord):
                graded_by_key[key] = (
                    rec.metrics
                    if rec.scoring_status.value == "ok" and metric in rec.metrics and not rec.named_exception
                    else ScoringError("no trusted grade")
                )
                continue
            cached = book.results.get(grades.digest(rec)) if book is not None else None
            if cached and not cached.error and metric in cached.metrics:
                graded_by_key[key] = cached.metrics
            else:
                pending[key] = (case, rec.output if rec.status is Status.ANSWERED else None, answers[case.id])
        digests[case.id] = identity or compute_case_digest(case)

    batch = _grade_batch(list(pending.values()), grade, max(1, grade_workers))
    graded_by_key.update(zip(pending, batch, strict=True))
    for key, result in graded_by_key.items():
        if not isinstance(result, ScoringError):
            if metric not in result or any(not isinstance(v, (int, float, np.number)) or not math.isfinite(v) for v in result.values()):
                result = ScoringError(f"missing or non-finite measurement for {metric}")
            elif scale.domain and not scale.domain[0] <= result[metric] <= scale.domain[1]:
                result = ScoringError(f"measurement outside declared range for {metric}")
        graded_by_key[key] = result
        if book is not None and key in pending:
            book.results[grades.digest(latest_attempts[key])] = (
                grades.Grade(metrics={}, error=str(result) or "scoring failed")
                if isinstance(result, ScoringError)
                else grades.Grade(metrics=result)
            )
    p_at_k = {}
    p_pow_k = {}
    total_attempt_sum = 0.0
    repeat_values = {}
    counts_per_case = []
    for case in cases:
        slots = []
        for rep in range(repeats):
            row = graded_by_key.get((case.id, rep))
            if isinstance(row, ScoringError):
                scoring_errors += 1
                row = None
            slots.append(row)
        if multi_repeat:
            repeat_values[case.id] = tuple(slots)
        case_rows = [row for row in slots if row is not None]
        total_attempt_sum += sum(row[metric] for row in case_rows)
        if not case_rows:
            continue
        values[case.id] = {k: float(np.mean([r[k] for r in case_rows if k in r])) for k in sorted(set().union(*case_rows))}
        groups[case.id] = case.group or case.id
        if scale.pass_value is not None and math.isfinite(scale.pass_value):
            counts_per_case.append(sum(math.isclose(r[metric], scale.pass_value) for r in case_rows))
    if multi_repeat and counts_per_case and len(graded_by_key) == len(cases) * repeats and not scoring_errors:
        for k in sorted({1, repeats} | {n for n in (2, 3, 5, 10) if n <= repeats}):
            p_at_k[k] = float(np.mean([pass_at_k(repeats, c, k) for c in counts_per_case]))
            if k > 1:
                p_pow_k[k] = float(np.mean([pass_pow_k(repeats, c, k) for c in counts_per_case]))

    names = sorted(values)
    all_keys = sorted({key for row in values.values() for key in row})
    metrics = {}
    for key in all_keys:
        present = [name for name in names if key in values[name]]
        metrics[key] = interval(
            [values[name][key] for name in present],
            [groups[name] for name in present],
            limits=scale.limits if key == metric else None,
        )

    missing = sum(n for status, n in ended.items() if status not in GRADABLE) + scoring_errors
    bounds = None
    if missing:
        bounds = tuple((total_attempt_sum + missing * x) / (len(cases) * repeats) for x in scale.limits)
    # Always summarize the same latest, measured attempts as the primary metric.
    summaries: dict[str, list[float]] = defaultdict(list)
    if summary is not None and values:
        for rep in range(repeats):
            selected = [case for case in cases if isinstance(graded_by_key.get((case.id, rep)), Mapping)]
            if selected:
                measured = {case.id: _joined(latest_attempts[case.id, rep], graded_by_key[case.id, rep]) for case in selected}
                for name, value in summary(selected, answers, measured).items():
                    summaries[name].append(value)

    return Scored(
        cases=len(cases),
        ended=dict(ended),
        metrics=metrics,
        bounds=bounds,
        usage=usage,
        values=values,
        groups=groups,
        upstream={name: float(np.mean(rows)) for name, rows in summaries.items()},
        scoring_errors=scoring_errors,
        cleanup_failures=cleanup_failures,
        model_downgrades=model_downgrades,
        case_digests=digests,
        repeats=repeats,
        pass_at_k=p_at_k,
        pass_pow_k=p_pow_k,
        scale=scale,
        repeat_values=repeat_values,
        metric=metric,
    )


class _Pair(NamedTuple):
    case: str
    group: str
    a: float
    b: float
    repeats: int


def _paired_cases(base: Scored, other: Scored, metric: str, *, strict: bool = False) -> list[_Pair]:
    """Pair only observations from the same task, repeat plan and independent group."""
    if base.environment_revision != other.environment_revision:
        raise ValueError(
            f"environment revision mismatch ({base.environment_revision or 'unrecorded'} vs "
            f"{other.environment_revision or 'unrecorded'}). Run fresh trials with the same environment."
        )
    if base.repeats != other.repeats:
        raise ValueError(f"repeat count mismatch between runs ({base.repeats} vs {other.repeats})")
    if base.scale != other.scale:
        raise ValueError("scale mismatch between runs")
    if base.grading_revision and other.grading_revision and base.grading_revision != other.grading_revision:
        raise ValueError("grading revision mismatch between runs")
    if strict and base.values.keys() != other.values.keys():
        apart = len(base.values.keys() ^ other.values.keys())
        raise ValueError(f"the two runs graded different cases ({apart} differ): finish both before comparing")
    if strict and base.case_digests != other.case_digests:
        raise ValueError("cases drifted in content or digest coverage between runs")
    shared = []
    for cid in sorted(base.values.keys() & other.values.keys()):
        if base.case_digests.get(cid) != other.case_digests.get(cid):
            continue
        group = base.groups.get(cid, cid)
        if group != other.groups.get(cid, cid):
            raise ValueError(f"group mismatch for case {cid!r}")
        if any(not math.isfinite(run.values[cid].get(metric, math.nan)) for run in (base, other)):
            raise ValueError(f"missing or non-finite measurement for {metric!r} on case {cid!r}")
        if base.repeats > 1 and (base.repeat_values or other.repeat_values):
            rows = zip(base.repeat_values.get(cid, ()), other.repeat_values.get(cid, ()), strict=True)
            matched = [(a[metric], b[metric]) for a, b in rows if a and b and metric in a and metric in b]
            if not matched:
                if strict:
                    raise ValueError(f"no shared graded repeats for case {cid!r}")
                continue
            va, vb = np.mean(matched, axis=0)
            shared.append(_Pair(cid, group, float(va), float(vb), len(matched)))
        else:
            shared.append(_Pair(cid, group, base.values[cid][metric], other.values[cid][metric], base.repeats))
    return shared


def _paired_limits(base: Scored, other: Scored, metric: str, pairs: Sequence[_Pair]) -> tuple[float, float] | None:
    """Return finite `scale.limits` when `metric` is the scored primary metric (not an auxiliary metric)."""
    if (base.metric and base.metric != metric) or (other.metric and other.metric != metric):
        return None
    lo, hi = min(base.scale.limits), max(base.scale.limits)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    if not base.metric and not other.metric and any(not (lo - 1e-9 <= v <= hi + 1e-9) for p in pairs for v in (p.a, p.b)):
        return None
    return (lo, hi)


def _paired_interval(pairs: list[_Pair], *, limits: tuple[float, float] | None = None) -> Estimate:
    if not pairs:
        raise ValueError("no shared graded cases")
    diff_limits: tuple[float, float] | None = None
    if limits is not None:
        lo, hi = min(limits), max(limits)
        if math.isfinite(lo) and math.isfinite(hi):
            span = hi - lo
            diff_limits = (-span, span)
    return interval([pair.b - pair.a for pair in pairs], [pair.group for pair in pairs], allow_wilson=False, limits=diff_limits)


def compare(base: Scored, other: Scored, metric: str) -> Estimate:
    """`other` minus `base` on `metric`, paired case by case with a group-bootstrap CI."""
    pairs = _paired_cases(base, other, metric, strict=True)
    return _paired_interval(pairs, limits=_paired_limits(base, other, metric, pairs))


def paired_test(base: Scored, other: Scored, metric: str, *, higher_is_better: bool = True, strict: bool = False) -> PairedTest:
    """Exact two-sided sign/McNemar test on shared cases. In strict mode require identical cases."""
    shared = _paired_cases(base, other, metric, strict=strict)
    est = _paired_interval(shared, limits=_paired_limits(base, other, metric, shared))
    wins = losses = ties = 0
    independent = defaultdict(float)
    for pair in shared:
        independent[pair.group] += pair.b - pair.a
    for d in independent.values():
        if abs(d) <= 1e-12:
            ties += 1
        elif (d > 0) == higher_is_better:
            wins += 1
        else:
            losses += 1
    p_val = exact_sign_test(wins, losses)
    floor = resolution_floor(len(independent))
    cons: float | None = None
    if base.case_digests != other.case_digests or (not base.case_digests and base.values.keys() != other.values.keys()):
        cons = 0.0
    elif base.unmeasured or other.unmeasured:

        def extent(run):
            if run.bounds is not None:
                return run.bounds
            mean = run.metrics[metric].mean
            return (mean, mean)

        a, b = extent(base), extent(other)
        cons = b[0] - a[1] if est.mean >= 0 else b[1] - a[0]
    return PairedTest(
        n_paired=len(shared),
        wins=wins,
        losses=losses,
        ties=ties,
        p_value=p_val,
        resolution_floor=floor,
        complete_delta=est,
        conservative_delta=cons,
    )


_Z_975 = float(scipy_stats.norm.ppf(0.975))
_SMALL_CLUSTER_THRESHOLD = 15


def _wilson_interval(p_hat: float, n_eff: int) -> tuple[float, float]:
    """Exact 95% Wilson score interval for a binary proportion over `n_eff` independent units."""
    n = float(n_eff)
    z2 = _Z_975 * _Z_975
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = _Z_975 * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _cluster_ratio_se(sums: np.ndarray, sizes: np.ndarray, mean: float) -> float:
    """Cluster-robust ratio-estimator SE (reduces to classical s/sqrt(G) for equal-size clusters)."""
    g = int(sums.size)
    total_n = float(sizes.sum())
    if g < 2 or total_n <= 0.0:
        return 0.0
    residuals = sums - mean * sizes
    var = (g / (g - 1.0)) * float(np.dot(residuals, residuals)) / (total_n * total_n)
    return math.sqrt(max(0.0, var))


def _bootstrap_mean(sums: np.ndarray, sizes: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Deterministic percentile 95% interval from group-cluster resampling."""
    rng = np.random.default_rng(seed)
    step = max(1, 2_000_000 // sums.size)
    means = []
    for start in range(0, draws, step):
        take = rng.integers(0, sums.size, size=(min(step, draws - start), sums.size))
        means.append(sums[take].sum(axis=1) / sizes[take].sum(axis=1))
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    return float(low), float(high)


def _cluster_totals(values: np.ndarray, groups: Sequence[str], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerator and denominator for a weighted mean, kept together when resampling."""
    if len(groups) != len(values) or weights.shape != values.shape:
        raise ValueError("values, groups and weights must have the same length")
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("case weights must be positive and finite")
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    return np.bincount(codes, weights=values * weights), np.bincount(codes, weights=weights)


def interval(
    values: Sequence[float],
    groups: Sequence[str],
    draws: int = 2000,
    seed: int = 0,
    *,
    allow_wilson: bool = True,
    weights: Sequence[float] | None = None,
    limits: tuple[float, float] | None = None,
) -> Estimate:
    """Mean of `values` and its 95% cluster-aware interval with small-G Student-t and binary Wilson edges."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), 0)
    mass = np.ones(array.size) if weights is None else np.asarray(weights, dtype=float)
    sums, sizes = _cluster_totals(array, groups, mass)
    mean = float(np.average(array, weights=mass))
    n_clusters = int(sums.size)
    if n_clusters < 2:
        return Estimate(mean, -math.inf, math.inf, int(array.size))

    se = _cluster_ratio_se(sums, sizes, mean)
    if se <= 1e-12:
        if allow_wilson and (np.all(np.abs(array) <= 1e-12) or np.all(np.abs(array - 1.0) <= 1e-12)):
            low, high = _wilson_interval(1.0 if mean >= 0.5 else 0.0, n_clusters)
            return Estimate(mean, low, high, int(array.size))
        return Estimate(mean, mean, mean, int(array.size))

    if n_clusters < _SMALL_CLUSTER_THRESHOLD:
        t_crit = float(scipy_stats.t.ppf(0.975, df=n_clusters - 1))
        low, high = mean - t_crit * se, mean + t_crit * se
        if limits is not None:
            lo_bound, hi_bound = min(limits), max(limits)
            if math.isfinite(lo_bound):
                low = min(max(low, lo_bound), mean)
            if math.isfinite(hi_bound):
                high = max(min(high, hi_bound), mean)
        return Estimate(mean, low, high, int(array.size))

    low, high = _bootstrap_mean(sums, sizes, draws=draws, seed=seed)
    return Estimate(mean, low, high, int(array.size))


def _format_estimate(main: Estimate | None) -> str:
    if main is None:
        return "none graded"
    if not math.isfinite(main.low):
        return f"{main.mean:.4f} (insufficient groups for CI)"
    return f"{main.mean:.4f} ({main.low:.4f} to {main.high:.4f})"


def _format_pass_k_note(label: str, run: Scored) -> str | None:
    if not (run.pass_at_k or run.pass_pow_k):
        return None
    parts = [
        ", ".join(f"pass@{k}={v:.3f}" for k, v in sorted(run.pass_at_k.items())),
        ", ".join(f"pass^{k}={v:.3f}" for k, v in sorted(run.pass_pow_k.items())),
    ]
    return f"{label}: repeats={run.repeats} ({'; '.join(p for p in parts if p)})."


def report(runs: Mapping[str, Scored], metric: str = "correct", audits: Mapping[str, Audit] | None = None, scale: Scale = Scale()) -> str:
    """Markdown table comparing runs side by side, with coverage, exact sign test, and floor checks."""
    names = list(runs)
    extra = sorted({key for run in runs.values() for key in run.metrics} - {metric})
    head = [
        "run",
        "cases",
        *(status.value for status in Status),
        f"{metric} (95% interval)",
        *extra,
        "requests",
        "questions",
        "input tokens",
        "cost (USD)",
    ]
    lines = ["| " + " | ".join(head) + " |", "| :-- |" + " --: |" * (len(head) - 1)]
    notes: list[str] = []
    for name, run in runs.items():
        main = run.metrics.get(metric)
        shown = _format_estimate(main)
        notes.extend(f"{name}: WARNING {text}" for text in run.disclosures)
        if run.environment_revision:
            notes.append(f"{name} used environment `{run.environment_revision}`.")
        sent = run.usage.requests + run.usage.cache_hits
        sent_txt = f"{sent} ({run.usage.cache_hits} cached)" if run.usage.cache_hits else str(sent)
        row = [
            name,
            run.cases,
            *(run.ended.get(status, 0) for status in Status),
            shown,
            *(f"{run.metrics[key].mean:.4f}" if key in run.metrics else "" for key in extra),
        ]
        row += [sent_txt, run.usage.questions, run.usage.input_tokens, f"{run.usage.cost_usd:.4f}"]
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
        if run.upstream:
            stats = ", ".join(f"{k}={v:.4f}" for k, v in run.upstream.items())
            notes.append(f"{name}: upstream: {stats}.")
        if (pk_note := _format_pass_k_note(name, run)) is not None:
            notes.append(pk_note)
        if run.bounds is not None:
            notes.append(
                f"{name}: INCOMPLETE ({run.unmeasured} unmeasured: unanswered={run.ended.get(Status.UNANSWERED, 0)}, truncated={run.ended.get(Status.TRUNCATED, 0)}, unplayable={run.ended.get(Status.UNPLAYABLE, 0)}, scoring_errors={run.scoring_errors}); {metric} lies in [{run.bounds[0]:.4f}, {run.bounds[1]:.4f}]."
            )
        if run.cleanup_failures:
            notes.append(f"{name}: WARNING {run.cleanup_failures} attempt(s) had cleanup failures.")
        if run.model_downgrades:
            notes.append(f"{name}: WARNING provider silently downgraded model on {run.model_downgrades} attempt(s).")
        audit = (audits or {}).get(name, run.audit)
        if audit is not None and main is not None:
            leak = (max if audit.higher_is_better else min)(audit.leaks, key=lambda shortcut: audit.leaks[shortcut]) if audit.leaks else ""
            by = f"answering by '{leak}', which these cases give away" if leak else "chance"
            low, high = run.bounds or (main.low, main.high)
            clears = min(main.low, low) > audit.floor + 1e-9 if scale.higher_is_better else max(main.high, high) < audit.floor - 1e-9
            verdict = (
                ("is above" if clears else "is NOT shown to be above")
                if scale.higher_is_better
                else ("beats" if clears else "is NOT shown to beat")
            )
            notes.append(f"{name}: {verdict} what not reading scores, {audit.floor:.4f} ({by}).")
    for name in names[1:]:
        try:
            pt = paired_test(runs[names[0]], runs[name], metric, higher_is_better=scale.higher_is_better, strict=True)
        except ValueError as exc:
            notes.append(f"{name} against {names[0]}: not compared. {exc}")
            continue
        gap = pt.complete_delta
        better = gap.mean > 0 if scale.higher_is_better else gap.mean < 0
        verdict = "no difference shown" if (pt.contested or gap.spans(0.0) or pt.p_value >= 0.05) else ("better" if better else "worse")
        floor_txt = f"min resolvable {pt.resolution_floor:.1%}" if pt.resolution_floor is not None else "n<6 (cannot resolve at alpha=0.05)"
        extra_note = f"; CONTESTED under conservative accounting ({pt.conservative_delta:+.4f})" if pt.contested else ""
        ci = f"{gap.low:+.4f} to {gap.high:+.4f}" if math.isfinite(gap.low) else "insufficient groups for CI"
        notes.append(
            f"{name} against {names[0]}: {metric} {gap.mean:+.4f} ({ci}) over {gap.n} paired cases "
            f"(W={pt.wins}/L={pt.losses}/T={pt.ties}, sign p={pt.p_value:.4f}, {floor_txt}{extra_note}): {verdict}."
        )
    return "\n".join(lines + (["", *notes] if notes else []))


def _iqm(values: Sequence[float]) -> float:
    """25% interquartile trimmed mean across values when `len >= 4`, else arithmetic mean."""
    if not values:
        return float("nan")
    if len(values) < 4:
        return float(np.mean(values))
    return float(scipy_stats.trim_mean(np.asarray(values, dtype=np.float64), 0.25))


def _benchmark_clusters(row: PortfolioRow, expected_mean: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract deterministic cluster `(sums, sizes)` for `metric` when per-case values match `expected_mean`."""
    arr, groups, weights = row.observations()
    if not arr.size or not math.isclose(float(np.average(arr, weights=weights)), expected_mean, abs_tol=1e-6):
        return None
    return _cluster_totals(arr, groups, weights)


def portfolio_summary(
    rows: Sequence[PortfolioRow | tuple[str, str, str, Scored]],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute equal-area bounded skill, hierarchical cluster-bootstrap 95% CI, IQM, and telemetry."""
    normalized = [entry if isinstance(entry, PortfolioRow) else PortfolioRow(entry[0], entry[1], entry[2], entry[3]) for entry in rows]
    by_area_rows: dict[str, list[tuple[PortfolioRow, float, float]]] = defaultdict(list)
    benchmark_skills: dict[str, float] = {}
    total_cases = total_attempts = total_answered = total_unmeasured = total_reqs = total_cache_hits = 0
    total_graded = 0
    total_cost = 0.0

    for item in normalized:
        run = item.scored
        main = run.metrics.get(item.metric)
        if main is not None and not math.isnan(main.mean):
            # Apply bounded_skill strictly at benchmark mean level, never per-case.
            mean = main.mean
            if item.case_weights:
                values, _, weights = item.observations()
                mean = float(np.average(values, weights=weights))
            b_skill = item.scale.bounded_skill(mean, item.floor)
            area = item.area or "Uncategorised"
            if item.weight > 0:
                by_area_rows[area].append((item, mean, b_skill))
                total_graded += main.n
            benchmark_skills[item.benchmark] = b_skill
        total_cases += run.cases
        total_attempts += run.cases * max(1, run.repeats)
        total_answered += run.ended.get(Status.ANSWERED, 0)
        total_unmeasured += run.unmeasured
        total_reqs += run.usage.requests + run.usage.cache_hits
        total_cache_hits += run.usage.cache_hits
        total_cost += run.usage.cost_usd

    area_means = {
        area: float(np.average([v for _, _, v in items], weights=[r.weight for r, _, _ in items]))
        for area, items in sorted(by_area_rows.items())
    }
    area_vals = [area_means[area] for area in sorted(area_means)]
    macro = float(np.mean(area_vals)) if area_vals else float("nan")
    iqm = _iqm(area_vals)

    if not area_means:
        macro_ci = Estimate(float("nan"), float("nan"), float("nan"), 0)
    else:
        rng = np.random.default_rng(seed)
        area_draw_arrays: list[np.ndarray] = []
        sufficient = True
        for area in sorted(by_area_rows):
            bench_draws: list[np.ndarray] = []
            ordered = sorted(by_area_rows[area], key=lambda triple: triple[0].benchmark)
            for item, raw_mean, b_skill in ordered:
                clusters = _benchmark_clusters(item, raw_mean)
                if clusters is not None and clusters[0].size >= 2:
                    sums, sizes = clusters
                    take = rng.integers(0, sums.size, size=(draws, sums.size))
                    raw_boot = sums[take].sum(axis=1) / sizes[take].sum(axis=1)
                    bench_draws.append(item.scale._bounded_skill_array(raw_boot, item.floor))
                else:
                    sufficient = False
                    bench_draws.append(np.full(draws, b_skill, dtype=np.float64))
            area_draw_arrays.append(np.average(np.stack(bench_draws, axis=0), axis=0, weights=[r.weight for r, _, _ in ordered]))
        macro_draws = np.mean(np.stack(area_draw_arrays, axis=0), axis=0)
        low, high = np.quantile(macro_draws, [0.025, 0.975])
        macro_ci = (
            Estimate(macro, float(low), float(high), total_graded) if sufficient else Estimate(macro, -math.inf, math.inf, total_graded)
        )

    return {
        "macro_skill": macro,
        "macro_ci": macro_ci,
        "iqm_skill": iqm,
        "areas": area_means,
        "benchmarks": benchmark_skills,
        "cases": total_cases,
        "attempts": total_attempts,
        "answered": total_answered,
        "unmeasured": total_unmeasured,
        "requests": total_reqs,
        "cache_hits": total_cache_hits,
        "cost_usd": total_cost,
    }


def portfolio_report(rows: Sequence[PortfolioRow | tuple[str, str, str, Scored]]) -> str:
    """Balanced cross-domain Markdown table where each domain area carries equal weight."""
    lines = [
        "| area | benchmark | cases | answered | unmeas | metric | score (95% CI) | skill | upstream | reqs | cost (USD) |",
        "| :-- | :-- | --: | --: | --: | :-- | --: | --: | :-- | --: | --: |",
    ]
    notes: list[str] = []
    for entry in rows:
        item = entry if isinstance(entry, PortfolioRow) else PortfolioRow(entry[0], entry[1], entry[2], entry[3])
        run = item.scored
        main = run.metrics.get(item.metric)
        if main is not None and item.case_weights:
            values, groups, weights = item.observations()
            main = interval(values, groups, weights=weights, limits=item.scale.limits)
        notes.extend(f"{item.benchmark}: WARNING {text}" for text in run.disclosures)
        if run.environment_revision:
            notes.append(f"{item.benchmark} used environment `{run.environment_revision}`.")
        if item.weight == 0:
            notes.append(f"{item.benchmark}: regression anchor (excluded from mean skill).")
        if (pk_note := _format_pass_k_note(item.benchmark, run)) is not None:
            notes.append(pk_note)
        shown = f"{main.mean:.3f} ({main.low:.3f}..{main.high:.3f})" if main is not None else "n/a"
        if main and not math.isfinite(main.low):
            shown = f"{main.mean:.3f} (insufficient groups)"
        skill_str = f"{item.scale.bounded_skill(main.mean, item.floor):+.3f}" if (main is not None and not math.isnan(main.mean)) else "n/a"
        up = ", ".join(f"{k}={v:.3f}" for k, v in run.upstream.items())
        reqs = run.usage.requests + run.usage.cache_hits
        reqs_txt = f"{reqs} ({run.usage.cache_hits} cached)" if run.usage.cache_hits else str(reqs)
        cases_txt = f"{run.cases}×{run.repeats}" if run.repeats > 1 else str(run.cases)
        lines.append(
            f"| {item.area or '-'} | {item.benchmark} | {cases_txt} | {run.ended.get(Status.ANSWERED, 0)} | {run.unmeasured} | "
            f"{item.metric} | {shown} | {skill_str} | {up} | {reqs_txt} | {run.usage.cost_usd:.4f} |"
        )
    summary = portfolio_summary(rows)
    if summary["areas"]:
        cache_note = f" ({summary['cache_hits']} cached)" if summary["cache_hits"] else ""
        trials_txt = (
            f"{summary['cases']} cases ({summary['attempts']} attempts)"
            if summary["attempts"] != summary["cases"]
            else f"{summary['cases']} trials"
        )
        ci: Estimate = summary["macro_ci"]
        ci_txt = f" (95% CI {ci.low:+.4f}..{ci.high:+.4f})" if math.isfinite(ci.low) else " (insufficient groups for CI)"
        iqm_txt = f", IQM {summary['iqm_skill']:+.4f}" if not math.isnan(summary["iqm_skill"]) else ""
        lines.append("")
        lines.append(
            f"**Balanced cross-domain mean skill ({len(summary['areas'])} areas, equal area weight): {summary['macro_skill']:+.4f}{ci_txt}{iqm_txt}**  "
            f"({trials_txt}, {summary['unmeasured']} unmeasured, {summary['requests']} requests{cache_note}, ${summary['cost_usd']:.4f})"
        )
        lines.append("Areas: " + " · ".join(f"{area}: {val:+.3f}" for area, val in summary["areas"].items()))
    return "\n".join(lines + (["", *notes] if notes else []))


def _holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values across a family of benchmark tests."""
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(ordered):
        adj = min(1.0, max(running_max, (m - rank) * p_val))
        running_max = adj
        adjusted[name] = adj
    return adjusted


def _one_sided_regression_pvalue(sums: np.ndarray, sizes: np.ndarray) -> float:
    """One-sided cluster-robust p-value for H0: delta >= 0 vs H1: delta < 0 (regression)."""
    mean = float(sums.sum() / sizes.sum())
    if mean >= -1e-12:
        return 1.0
    g = int(sums.size)
    if g < 2:
        return 0.5
    se = _cluster_ratio_se(sums, sizes, mean)
    if se <= 1e-12:
        # Unanimous zero-variance regression across all G independent clusters -> exact one-sided sign p.
        return float(0.5**g)
    t_stat = mean / se
    return float(scipy_stats.t.cdf(t_stat, df=g - 1))


def _skill_extent(row: PortfolioRow) -> tuple[float, float]:
    """Bound the full weighted skill after filling every missing repeat at each limit."""
    run = row.scored
    ids = sorted(run.case_digests.keys() | run.values.keys())
    weights = row.weights(ids)
    observed_sum = missing_weight = 0.0
    for cid, weight in zip(ids, weights, strict=True):
        missing = run.missing_count(cid)
        if missing < run.repeats:
            observed_sum += weight * (run.repeats - missing) * run.values[cid][row.metric]
        missing_weight += weight * missing
    if len(ids) != run.cases or (run.unmeasured and not missing_weight):
        return -1.0, 1.0
    mass = weights.sum() * run.repeats
    scores = [
        row.scale.bounded_skill((observed_sum + (missing_weight * limit if missing_weight else 0.0)) / mass, row.floor)
        for limit in row.scale.limits
    ]
    return min(scores), max(scores)


def _floors_match(a: float | None, b: float | None) -> bool:
    """Return True when two declared floors agree, tolerating 1e-12 float noise on finite values."""
    if a is None or b is None:
        return a is b
    if math.isfinite(a) and math.isfinite(b):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def portfolio_compare(
    rows_a: Sequence[PortfolioRow],
    rows_b: Sequence[PortfolioRow],
    *,
    crv_delta: float = -0.05,
    alpha: float = 0.05,
    overlap_threshold: float = 0.75,
    draws: int = 2000,
    seed: int = 0,
) -> PortfolioComparison:
    """Compare portfolios `B - A` on exact `(benchmark, case_id, case_digest)` overlap with Holm CRV and backfill plan."""
    if not math.isfinite(crv_delta) or crv_delta > 0.0:
        raise ValueError(f"crv_delta must be <= 0.0, got {crv_delta}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not (0.0 <= overlap_threshold <= 1.0):
        raise ValueError(f"overlap_threshold must lie in [0, 1], got {overlap_threshold}")

    map_a: dict[str, PortfolioRow] = {}
    for row in rows_a:
        if row.benchmark in map_a:
            raise ValueError(f"duplicate benchmark {row.benchmark!r} in rows_a")
        map_a[row.benchmark] = row
    map_b: dict[str, PortfolioRow] = {}
    for row in rows_b:
        if row.benchmark in map_b:
            raise ValueError(f"duplicate benchmark {row.benchmark!r} in rows_b")
        map_b[row.benchmark] = row

    added = tuple(sorted(set(map_b) - set(map_a)))
    removed = tuple(sorted(set(map_a) - set(map_b)))
    shared = sorted(set(map_a) & set(map_b))

    unmeasured_set: set[str] = set()
    for name, row in (*map_a.items(), *map_b.items()):
        if row.scored.unmeasured > 0:
            unmeasured_set.add(name)

    backfill_plan: dict[str, dict[str, list[str]]] = {}
    for bname in added:
        b_ids = sorted(set(map_b[bname].scored.case_digests) | set(map_b[bname].scored.values))
        backfill_plan[bname] = {"missing_in_a": b_ids, "missing_in_b": []}
    for bname in removed:
        a_ids = sorted(set(map_a[bname].scored.case_digests) | set(map_a[bname].scored.values))
        backfill_plan[bname] = {"missing_in_a": [], "missing_in_b": a_ids}

    overlap_rates: dict[str, float] = {}
    low_overlap: list[str] = []
    contested_list: list[str] = []
    benchmark_deltas: dict[str, float] = {}
    raw_pvalues: dict[str, float] = {}
    per_benchmark: dict[str, dict[str, Any]] = {}
    by_area_deltas: dict[str, list[float]] = defaultdict(list)
    area_weights = defaultdict(list)
    # Store paired cluster arrays per area for hierarchical paired cluster bootstrap.
    area_boot_specs: dict[str, list[tuple[str, Scale, float | None, float, np.ndarray | None, np.ndarray | None, np.ndarray | None]]] = (
        defaultdict(list)
    )

    wins = losses = ties = 0
    total_paired_cases = 0

    for bname in shared:
        ra, rb = map_a[bname], map_b[bname]
        if ra.metric != rb.metric:
            raise ValueError(f"benchmark {bname!r}: metric mismatch ({ra.metric!r} vs {rb.metric!r})")
        if ra.scale != rb.scale or not _floors_match(ra.floor, rb.floor) or ra.area != rb.area:
            raise ValueError(f"benchmark {bname!r}: scale, floor or area mismatch")
        if ra.case_weights != rb.case_weights or ra.weight != rb.weight:
            raise ValueError(f"benchmark {bname!r}: weight mismatch")
        floor = ra.floor if (ra.floor == rb.floor or ra.floor is None or rb.floor is None) else 0.5 * (ra.floor + rb.floor)
        metric, scale = ra.metric, ra.scale
        area = ra.area or "Uncategorised"
        a, b = ra.scored, rb.scored
        if a.repeats != b.repeats:
            raise ValueError(f"benchmark {bname!r}: repeat count mismatch between runs ({a.repeats} vs {b.repeats})")
        pairs = _paired_cases(a, b, metric)
        common_graded = [pair.case for pair in pairs]
        ids_a = a.case_digests.keys() | a.values.keys()
        ids_b = b.case_digests.keys() | b.values.keys()
        drift = {cid for cid in ids_a & ids_b if a.case_digests.get(cid) != b.case_digests.get(cid)}
        missing_in_a = sorted(drift | {cid for cid in ids_a | ids_b if a.missing_count(cid)})
        missing_in_b = sorted(drift | {cid for cid in ids_a | ids_b if b.missing_count(cid)})
        if missing_in_a or missing_in_b:
            backfill_plan[bname] = {"missing_in_a": missing_in_a, "missing_in_b": missing_in_b}

        denom = (len(ids_a | ids_b) + len(drift)) * a.repeats
        paired_attempts = sum(pair.repeats for pair in pairs)
        ov_rate = (paired_attempts / denom) if denom else 0.0
        overlap_rates[bname] = ov_rate
        if not common_graded or ov_rate < overlap_threshold:
            low_overlap.append(bname)

        if not common_graded:
            per_benchmark[bname] = {
                "area": area,
                "environment_revision": a.environment_revision,
                "anchor": ra.weight == 0,
                "n_paired": 0,
                "overlap_rate": ov_rate,
                "skill_a": float("nan"),
                "skill_b": float("nan"),
                "delta_skill": float("nan"),
                "p_value": 1.0,
                "p_holm": 1.0,
                "crv": False,
                "contested": False,
            }
            continue

        vals_a = np.asarray([pair.a for pair in pairs], dtype=np.float64)
        vals_b = np.asarray([pair.b for pair in pairs], dtype=np.float64)
        weights = rb.weights(common_graded)
        mean_a = float(np.average(vals_a, weights=weights))
        mean_b = float(np.average(vals_b, weights=weights))
        skill_a = scale.bounded_skill(mean_a, floor)
        skill_b = scale.bounded_skill(mean_b, floor)
        d_skill = skill_b - skill_a

        benchmark_deltas[bname] = d_skill
        if rb.weight > 0:
            by_area_deltas[area].append(d_skill)
            area_weights[area].append(rb.weight)
            total_paired_cases += len(common_graded)

            if abs(d_skill) <= 1e-12:
                ties += 1
            elif d_skill > 0.0:
                wins += 1
            else:
                losses += 1

        sign = 1.0 if scale.higher_is_better else -1.0
        grp_labels = [pair.group for pair in pairs]
        sums_a, sizes = _cluster_totals(vals_a, grp_labels, weights)
        sums_b, _ = _cluster_totals(vals_b, grp_labels, weights)
        p_reg = _one_sided_regression_pvalue(sign * (sums_b - sums_a), sizes)
        raw_pvalues[bname] = p_reg

        is_contested = False
        if a.unmeasured or b.unmeasured:
            low_a, high_a = _skill_extent(ra)
            low_b, high_b = _skill_extent(rb)
            is_contested = bool(drift or ids_a != ids_b or (low_b <= high_a if d_skill >= 0 else low_a <= high_b))
            if is_contested:
                contested_list.append(bname)

        if rb.weight > 0:
            area_boot_specs[area].append((bname, scale, floor, d_skill, sums_a, sums_b, sizes))

        per_benchmark[bname] = {
            "area": area,
            "environment_revision": a.environment_revision,
            "anchor": ra.weight == 0,
            "n_paired": len(common_graded),
            "overlap_rate": ov_rate,
            "skill_a": skill_a,
            "skill_b": skill_b,
            "delta_skill": d_skill,
            "p_value": p_reg,
            "p_holm": 1.0,
            "crv": False,
            "contested": is_contested,
        }

    holm_adj = _holm_bonferroni(raw_pvalues)
    crv_triggered_list: list[str] = []
    for bname, p_adj in holm_adj.items():
        per_benchmark[bname]["p_holm"] = p_adj
        if benchmark_deltas[bname] < crv_delta and p_adj <= alpha:
            per_benchmark[bname]["crv"] = True
            crv_triggered_list.append(bname)

    area_deltas = {area: float(np.average(vals, weights=area_weights[area])) for area, vals in sorted(by_area_deltas.items())}
    area_delta_vals = [area_deltas[area] for area in sorted(area_deltas)]
    macro_delta = float(np.mean(area_delta_vals)) if area_delta_vals else float("nan")
    iqm_delta = _iqm(area_delta_vals)

    if not area_deltas:
        delta_est = Estimate(float("nan"), float("nan"), float("nan"), 0)
    else:
        rng = np.random.default_rng(seed)
        area_delta_draws: list[np.ndarray] = []
        for area in sorted(area_boot_specs):
            bench_delta_draws: list[np.ndarray] = []
            for _bname, scale, floor, d_skill, sums_a, sums_b, sizes in sorted(area_boot_specs[area], key=lambda item: item[0]):
                if sums_a is not None and sums_b is not None and sizes is not None and sums_a.size >= 2:
                    take = rng.integers(0, sums_a.size, size=(draws, sums_a.size))
                    denom_sizes = sizes[take].sum(axis=1)
                    boot_a = sums_a[take].sum(axis=1) / denom_sizes
                    boot_b = sums_b[take].sum(axis=1) / denom_sizes
                    # Apply bounded_skill strictly at benchmark-mean level per bootstrap draw.
                    bench_delta_draws.append(scale._bounded_skill_array(boot_b, floor) - scale._bounded_skill_array(boot_a, floor))
                else:
                    bench_delta_draws.append(np.full(draws, d_skill, dtype=np.float64))
            area_delta_draws.append(np.average(np.stack(bench_delta_draws, axis=0), axis=0, weights=area_weights[area]))
        macro_delta_draws = np.mean(np.stack(area_delta_draws, axis=0), axis=0)
        low, high = np.quantile(macro_delta_draws, [0.025, 0.975])
        if any(len(spec[-1]) < 2 for specs in area_boot_specs.values() for spec in specs):
            low, high = -math.inf, math.inf
        delta_est = Estimate(macro_delta, float(low), float(high), total_paired_cases)

    return PortfolioComparison(
        delta_skill=delta_est,
        iqm_delta=iqm_delta,
        wins=wins,
        losses=losses,
        ties=ties,
        area_deltas=area_deltas,
        benchmark_deltas=benchmark_deltas,
        overlap_rates=overlap_rates,
        crv_triggered=tuple(sorted(crv_triggered_list)),
        contested_benchmarks=tuple(sorted(contested_list)),
        unmeasured_benchmarks=tuple(sorted(unmeasured_set)),
        low_overlap_benchmarks=tuple(sorted(low_overlap)),
        added_benchmarks=added,
        removed_benchmarks=removed,
        backfill_plan=backfill_plan,
        per_benchmark=per_benchmark,
        overlap_threshold=overlap_threshold,
    )


def format_portfolio_compare(comp: PortfolioComparison) -> str:
    """Format a `PortfolioComparison` as a concise Markdown table with CRV, overlap, and backfill notes."""
    lines = [
        "| area | benchmark | paired | overlap | skill A | skill B | delta | p_holm | flags |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | :-- |",
    ]
    for bname in sorted(comp.per_benchmark):
        row = comp.per_benchmark[bname]
        flags: list[str] = []
        if row.get("environment_revision"):
            flags.append(f"environment `{row['environment_revision']}`")
        if row.get("anchor"):
            flags.append("REGRESSION ANCHOR")
        if row["crv"]:
            flags.append("CRV")
        if row["contested"]:
            flags.append("CONTESTED")
        if bname in comp.unmeasured_benchmarks:
            flags.append("UNMEASURED")
        if bname in comp.low_overlap_benchmarks:
            flags.append("LOW_OVERLAP")
        sa = f"{row['skill_a']:+.3f}" if not math.isnan(row["skill_a"]) else "n/a"
        sb = f"{row['skill_b']:+.3f}" if not math.isnan(row["skill_b"]) else "n/a"
        ds = f"{row['delta_skill']:+.3f}" if not math.isnan(row["delta_skill"]) else "n/a"
        lines.append(
            f"| {row['area']} | {bname} | {row['n_paired']} | {row['overlap_rate']:.1%} | "
            f"{sa} | {sb} | {ds} | {row['p_holm']:.4f} | {', '.join(flags) or '-'} |"
        )

    lines.append("")
    d = comp.delta_skill
    if not math.isnan(d.mean):
        ci = f"95% CI {d.low:+.4f}..{d.high:+.4f}" if math.isfinite(d.low) else "insufficient groups for CI"
        lines.append(
            f"**Paired equal-area delta skill ({len(comp.area_deltas)} areas, {d.n} paired cases): "
            f"{d.mean:+.4f} ({ci}), IQM delta {comp.iqm_delta:+.4f} "
            f"(W={comp.wins}/L={comp.losses}/T={comp.ties})**"
        )
    else:
        lines.append("**Paired equal-area delta skill: n/a (0 paired cases)**")

    notes: list[str] = []
    if comp.crv_triggered:
        notes.append(f"CRV VETO triggered: {', '.join(comp.crv_triggered)}")
    if comp.contested_benchmarks:
        notes.append(f"CONTESTED (unmeasured sign flip): {', '.join(comp.contested_benchmarks)}")
    if comp.unmeasured_benchmarks:
        notes.append(f"UNMEASURED trials present: {', '.join(comp.unmeasured_benchmarks)}")
    if comp.low_overlap_benchmarks:
        notes.append(f"LOW OVERLAP (<{comp.overlap_threshold * 100:g}%): {', '.join(comp.low_overlap_benchmarks)}")
    if comp.added_benchmarks:
        notes.append(f"Added benchmarks (only in B): {', '.join(comp.added_benchmarks)}")
    if comp.removed_benchmarks:
        notes.append(f"Removed benchmarks (only in A): {', '.join(comp.removed_benchmarks)}")
    if comp.backfill_plan:
        missing_a_n = sum(len(plan["missing_in_a"]) for plan in comp.backfill_plan.values())
        missing_b_n = sum(len(plan["missing_in_b"]) for plan in comp.backfill_plan.values())
        notes.append(
            f"Backfill required: {missing_a_n} missing in A, {missing_b_n} missing in B across {len(comp.backfill_plan)} benchmark(s)"
        )
    if notes:
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def paired_cohort_compare(
    units_a: Mapping[str, Sequence[Any]],
    units_b: Mapping[str, Sequence[Any]],
    metric_fn: Callable[[Sequence[Any]], float],
    *,
    higher_is_better: bool = True,
    resamples: int = 2000,
    permutations: int = 2000,
    seed: int = 0,
) -> CohortComparison:
    """Compare non-decomposable cohort/stream metrics via paired cluster bootstrap and unit-swap permutation."""
    if resamples < 1:
        raise ValueError(f"resamples must be >= 1, got {resamples}")
    if permutations < 1:
        raise ValueError(f"permutations must be >= 1, got {permutations}")

    shared_ids = sorted(set(units_a) & set(units_b))
    only_in_a = tuple(sorted(set(units_a) - set(units_b)))
    only_in_b = tuple(sorted(set(units_b) - set(units_a)))
    if not shared_ids:
        raise ValueError("no shared independent units between units_a and units_b")

    blocks_a = [tuple(units_a[uid]) for uid in shared_ids]
    blocks_b = [tuple(units_b[uid]) for uid in shared_ids]
    if not all(blocks_a) or not all(blocks_b):
        raise ValueError("shared independent units must each contain observations")
    flat_a = [item for blk in blocks_a for item in blk]
    flat_b = [item for blk in blocks_b for item in blk]

    metric_a = float(metric_fn(flat_a))
    metric_b = float(metric_fn(flat_b))
    if not math.isfinite(metric_a) or not math.isfinite(metric_b):
        raise ValueError("metric_fn returned a non-finite value on the shared cohort")

    raw_delta = metric_b - metric_a
    n_units = len(shared_ids)

    if n_units < 2:
        return CohortComparison(
            metric_a=metric_a,
            metric_b=metric_b,
            delta=Estimate(raw_delta, -math.inf, math.inf, n_units),
            p_value=1.0,
            n_units=n_units,
            n_items_a=len(flat_a),
            n_items_b=len(flat_b),
            higher_is_better=higher_is_better,
            exact_permutation=True,
            only_in_a=only_in_a,
            only_in_b=only_in_b,
            dropped_resamples=0,
        )

    ss = np.random.SeedSequence(seed)
    rng_boot, rng_perm = (np.random.default_rng(child) for child in ss.spawn(2))

    # 1. Paired cluster/block bootstrap 95% CI.
    boot_deltas: list[float] = []
    dropped = 0
    for _ in range(resamples):
        idxs = rng_boot.integers(0, n_units, size=n_units)
        sample_a = [item for idx in idxs for item in blocks_a[int(idx)]]
        sample_b = [item for idx in idxs for item in blocks_b[int(idx)]]
        va = float(metric_fn(sample_a))
        vb = float(metric_fn(sample_b))
        if math.isfinite(va) and math.isfinite(vb):
            boot_deltas.append(vb - va)
        else:
            dropped += 1
    if not boot_deltas:
        raise ValueError("all bootstrap resamples produced non-finite metric values")
    low, high = np.quantile(np.asarray(boot_deltas, dtype=np.float64), [0.025, 0.975])
    delta_est = Estimate(raw_delta, float(low), float(high), n_units)

    # 2. Exact or Monte-Carlo paired unit-swap two-sided permutation test.
    obs_abs = abs(raw_delta)
    use_exact = n_units <= 20 and (1 << n_units) <= permutations
    if obs_abs <= 1e-12:
        p_val = 1.0
    elif use_exact:
        extreme = 0
        valid = 0
        for mask in range(1 << n_units):
            perm_a: list[Any] = []
            perm_b: list[Any] = []
            for i in range(n_units):
                if (mask >> i) & 1:
                    perm_a.extend(blocks_b[i])
                    perm_b.extend(blocks_a[i])
                else:
                    perm_a.extend(blocks_a[i])
                    perm_b.extend(blocks_b[i])
            va = float(metric_fn(perm_a))
            vb = float(metric_fn(perm_b))
            if math.isfinite(va) and math.isfinite(vb):
                valid += 1
                if abs(vb - va) >= obs_abs - 1e-12:
                    extreme += 1
        p_val = (extreme / valid) if valid > 0 else 1.0
    else:
        extreme = 0
        valid = 0
        for _ in range(permutations):
            flips = rng_perm.integers(0, 2, size=n_units)
            perm_a = []
            perm_b = []
            for i in range(n_units):
                if flips[i]:
                    perm_a.extend(blocks_b[i])
                    perm_b.extend(blocks_a[i])
                else:
                    perm_a.extend(blocks_a[i])
                    perm_b.extend(blocks_b[i])
            va = float(metric_fn(perm_a))
            vb = float(metric_fn(perm_b))
            if math.isfinite(va) and math.isfinite(vb):
                valid += 1
                if abs(vb - va) >= obs_abs - 1e-12:
                    extreme += 1
        p_val = (1 + extreme) / (1 + valid)

    return CohortComparison(
        metric_a=metric_a,
        metric_b=metric_b,
        delta=delta_est,
        p_value=float(p_val),
        n_units=n_units,
        n_items_a=len(flat_a),
        n_items_b=len(flat_b),
        higher_is_better=higher_is_better,
        exact_permutation=use_exact,
        only_in_a=only_in_a,
        only_in_b=only_in_b,
        dropped_resamples=dropped,
    )


def paired_case_diffs(
    base: Scored,
    candidate: Scored,
    metric: str,
    *,
    higher_is_better: bool = True,
    top_k: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Return top-K per-case regressions and rescues between two matched runs."""
    sign = 1.0 if higher_is_better else -1.0
    regressions: list[dict[str, Any]] = []
    rescues: list[dict[str, Any]] = []
    for pair in _paired_cases(base, candidate, metric):
        cid, a_val, b_val = pair.case, pair.a, pair.b
        signed_delta = sign * (b_val - a_val)
        entry = {"case_id": cid, "base": a_val, "candidate": b_val, "delta": b_val - a_val}
        if signed_delta < -1e-12:
            regressions.append(entry)
        elif signed_delta > 1e-12:
            rescues.append(entry)
    regressions.sort(key=lambda r: (sign * r["delta"], r["case_id"]))
    rescues.sort(key=lambda r: (-sign * r["delta"], r["case_id"]))
    return {"regressions": regressions[:top_k], "rescues": rescues[:top_k]}
