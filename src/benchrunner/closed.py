"""Closed-question benchmarks: evidence + one or more fixed-menu questions per case."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import audit, dataset, score
from .benchmark import Benchmark
from .dataset import Case, Source
from .runner import Record, Work
from .types import FunctionSolver, ScoringError, Solver, SolveResult, UpstreamPin

YES_NO = ("yes", "no")
Answer = int | Sequence[float]


def pair(
    name: str,
    evidence: str,
    questions: Sequence[tuple[str, Sequence[str], Answer]],
    *,
    group: str = "",
    split: str = "",
    data: Mapping[str, Any] | None = None,
    aux: Mapping[str, Any] | None = None,
    images: Sequence[str] = (),
    band: str = "",
    seed: int = 0,
    fixed: bool = False,
) -> tuple[Case, Any]:
    """Create one closed `(Case, key)` pair with deterministic option shuffling unless `fixed=True`."""
    asked, answers = [], []
    for k, (prompt, options, answer) in enumerate(questions):
        order = list(range(len(options)))
        if not fixed and tuple(option.strip().lower() for option in options) != YES_NO:
            digest = hashlib.blake2b(f"{seed}\x1f{name}\x1f{k}".encode(), digest_size=8).digest()
            # Shuffled from alphabetical order: anyone can redo this shuffle, and the source may list the right answer first.
            by_text = sorted(order, key=lambda i: options[i])
            order = [by_text[i] for i in np.random.default_rng(int.from_bytes(digest, "big")).permutation(len(options))]
        asked.append({"prompt": prompt, "options": [options[i] for i in order]})
        answers.append(order.index(answer) if isinstance(answer, int) else [float(answer[i]) for i in order])
    payload: dict[str, Any] = {"evidence": evidence, "questions": asked}
    if data:
        payload["data"] = dict(data)
    if images:
        payload["images"] = list(images)
    key: Any = {"answers": answers, "band": band} if band else answers
    return Case(id=name, payload=payload, group=group, split=split, aux=dict(aux or {})), key


def answers_of(key: Any) -> Sequence[Answer]:
    return key["answers"] if isinstance(key, Mapping) else key


def worth(answer: Answer, width: int) -> np.ndarray:
    if isinstance(answer, int):
        values = np.zeros(width, dtype=np.float64)
        values[answer] = 1.0
        return values
    values = np.asarray(answer, dtype=np.float64)
    if values.size != width:
        raise ValueError(f"answer has {values.size} values for a question with {width} options")
    return values


def best_index(answer: Answer, width: int) -> int:
    return answer if isinstance(answer, int) else int(np.argmax(worth(answer, width)))


def top_indices(probs: Sequence[float] | np.ndarray | None, *, atol: float = 1e-12) -> np.ndarray:
    """Indices achieving the maximum value in `probs` within `atol`, or empty int64 array if absent."""
    if probs is None:
        return np.empty(0, dtype=np.int64)
    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0 or bool(np.isnan(arr).all()):
        return np.empty(0, dtype=np.int64)
    peak = float(np.nanmax(arr))
    return np.flatnonzero(arr >= peak - atol).astype(np.int64, copy=False)


def tie_weights(probs: Sequence[float] | np.ndarray | None, *, atol: float = 1e-12) -> np.ndarray:
    """Uniform probability mass split evenly across all tied argmax indices in `probs`."""
    if probs is None:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(probs, dtype=np.float64)
    weights = np.zeros(arr.shape, dtype=np.float64)
    top = top_indices(arr, atol=atol)
    if top.size:
        weights[top] = 1.0 / float(top.size)
    return weights


def positive_share(probs: Sequence[float] | np.ndarray | None, positive_index: int = 0, *, atol: float = 1e-12) -> float:
    """Tie-split share of argmax weight placed on `positive_index` (`0.5` on 2-way tie, `0.0` if absent)."""
    weights = tie_weights(probs, atol=atol)
    if positive_index < 0 or positive_index >= weights.size:
        return 0.0
    return float(weights[positive_index])


def weight_row(row: Any, width: int | None = None) -> list[float] | None:
    """One answer row as the solver gave it: finite, nonnegative weights with a positive sum, not yet normalised."""
    if row is None:
        return None
    if isinstance(row, np.ndarray):
        row = row.tolist()
    if not isinstance(row, (tuple, list)) or not row:
        raise ScoringError("expected a non-empty probability row")
    if width is not None and len(row) != width:
        raise ScoringError(f"expected {width} probabilities")
    try:
        values = [float(x) for x in row]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ScoringError("expected numeric probabilities") from exc
    total = sum(values)
    if total <= 0 or not math.isfinite(total) or min(values) < 0:
        raise ScoringError("expected finite, nonnegative probabilities with positive sum")
    return values


def probability_row(row: Any, width: int | None = None) -> list[float] | None:
    """Apply one probability contract to HTTP, local and archived answers."""
    values = weight_row(row, width)
    if values is None:
        return None
    total = sum(values)
    return [v / total for v in values]


def _choice_to_row(choice: Any, options: Sequence[str]) -> list[float] | None:
    """Convert a discrete option choice (int index, option letter A-Z, or exact option text) into a one-hot row."""
    if choice is None:
        return None
    width = len(options)
    if type(choice) is int:
        if 0 <= choice < width:
            return [1.0 if i == choice else 0.0 for i in range(width)]
        raise ScoringError(f"choice index {choice} out of range for {width} options")
    if isinstance(choice, str):
        text = choice.strip()
        if not text:
            raise ScoringError("empty choice string")
        low = text.lower()
        for idx, opt in enumerate(options):
            if opt.strip().lower() == low:
                return [1.0 if i == idx else 0.0 for i in range(width)]
        if len(text) == 1 and "a" <= low <= "z":
            idx = ord(low) - ord("a")
            if 0 <= idx < width:
                return [1.0 if i == idx else 0.0 for i in range(width)]
    raise ScoringError(f"cannot interpret discrete choice {choice!r} for {width} options")


def _rows(case: Case, output: Any, field: str) -> list[Any]:
    questions = case.payload["questions"]
    if not isinstance(output, Mapping):
        raise ScoringError(f"expected {field} list of length {len(questions)}")
    if field in output and output.get(field) is not None:
        rows = output.get(field)
        if isinstance(rows, np.ndarray):
            rows = rows.tolist()
        if not isinstance(rows, (tuple, list)) or len(rows) != len(questions):
            raise ScoringError(f"expected {field} list of length {len(questions)}")
        return list(rows)
    if field == "probs":
        if "choices" in output and output.get("choices") is not None:
            choices = output["choices"]
            if not isinstance(choices, (tuple, list)) or len(choices) != len(questions):
                raise ScoringError(f"expected choices list of length {len(questions)}")
            return [_choice_to_row(c, q["options"]) for c, q in zip(choices, questions, strict=True)]
        if len(questions) == 1 and "choice" in output and output.get("choice") is not None:
            return [_choice_to_row(output["choice"], questions[0]["options"])]
        if len(questions) == 1 and isinstance(output.get("text"), str):
            return [_choice_to_row(output["text"], questions[0]["options"])]
    raise ScoringError(f"expected {field} list of length {len(questions)}")


def probabilities(case: Case, output: Any) -> list[list[float] | None]:
    questions = case.payload["questions"]
    return [probability_row(row, len(q["options"])) for row, q in zip(_rows(case, output, "probs"), questions, strict=True)]


def with_probabilities(case: Case, output: Mapping[str, Any]) -> dict[str, Any]:
    """A solver's closed answer as it is recorded: `probs` normalised, plus `weights` when the solver's rows were not.

    Accepts `probs` (distributions or unnormalised weights), `choices` (per-question index/letter/text),
    or single-question `choice`/`text`, normalizing to canonical `probs`.
    """
    questions = case.payload["questions"]
    raw = [weight_row(row, len(q["options"])) for row, q in zip(_rows(case, output, "probs"), questions, strict=True)]
    probs = [probability_row(row) for row in raw]
    recorded = {key: value for key, value in output.items() if key != "weights"}
    recorded["probs"] = probs
    if raw != probs:
        recorded["weights"] = raw
    return recorded


def weights(case: Case, output: Any) -> list[list[float] | None]:
    """The rows a solver submitted, before normalisation (equal to `probabilities` when it sent a distribution)."""
    field = "weights" if isinstance(output, Mapping) and output.get("weights") is not None else "probs"
    questions = case.payload["questions"]
    return [weight_row(row, len(q["options"])) for row, q in zip(_rows(case, output, field), questions, strict=True)]


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Grade a closed case: tie-split `correct`, `brier`, `bits`, `confidence`, `skipped`."""
    return grade_with_predictions(case, output, answer)[0]


def grade_with_predictions(case: Case, output: Mapping[str, Any] | None, answer: Any) -> tuple[dict[str, float], list[list[float] | None]]:
    """Give task-specific metrics the same validated predictions as the shared metrics."""
    gold = answers_of(answer)
    predictions = probabilities(case, output) if output is not None else [None] * len(case.payload["questions"])
    rows = []
    for k, question in enumerate(case.payload["questions"]):
        width = len(question["options"])
        values = worth(gold[k], width)
        given = predictions[k]
        probs = np.full(width, 1.0 / width) if given is None else np.asarray(given, dtype=np.float64)
        weights = tie_weights(probs)
        accepted = values >= values.max() - 1e-12
        p_right = float(probs[accepted].sum())
        rows.append(
            (
                0.0 if given is None else float(weights @ values),
                (1.0 - p_right) ** 2 + float((probs[~accepted] ** 2).sum()),
                -math.log2(max(p_right, 1e-9)),
                float(probs.max()),
                float(given is None),
            )
        )
    correct, brier, bits, confidence, skipped = (float(np.mean(column)) for column in zip(*rows, strict=True))
    return {"correct": correct, "brier": brier, "bits": bits, "confidence": confidence, "skipped": skipped}, predictions


def audited(
    cases: Sequence[Case],
    answers: Mapping[str, Any],
    *,
    grade_fn: Callable[[Case, Any, Any], Mapping[str, float]] = grade,
    metric: str = "correct",
    higher_is_better: bool = True,
) -> audit.Audit:
    """Compute chance and shortcut leak scores weighted equally per case."""
    asked = [
        audit.Asked(
            tuple(question["options"]),
            best_index(answers_of(answers[case.id])[k], len(question["options"])),
            case.group,
            1.0 / len(case.payload["questions"]),
            tuple(worth(answers_of(answers[case.id])[k], len(question["options"])).tolist())
            if isinstance(answers_of(answers[case.id])[k], Sequence)
            else None,
        )
        for case in cases
        for k, question in enumerate(case.payload["questions"])
    ]
    if grade_fn is grade and metric == "correct" and higher_is_better:
        return audit.audit(asked)
    if not cases:
        raise ValueError("there are no cases to audit")

    def _score_by(probs_fn: Callable[[Case], list[list[float]]]) -> list[float]:
        return [float(grade_fn(case, {"probs": probs_fn(case), "declined": []}, answers[case.id])[metric]) for case in cases]

    chance_vals = _score_by(lambda c: [[1.0 / len(q["options"])] * len(q["options"]) for q in c.payload["questions"]])
    scores: dict[str, float] = {"chance": float(np.mean(chance_vals))}
    for name, shortcut in audit.SHORTCUTS.items():
        scores[name] = float(np.mean(_score_by(lambda c, sc=shortcut: [audit.pick(sc(q["options"])).tolist() for q in c.payload["questions"]])))
    taught = audit.taught_probs(asked)
    for name in ("habit", "words"):
        pos = 0
        vals = []
        probs_all = taught[name]
        for case in cases:
            n_q = len(case.payload["questions"])
            out = {"probs": [probs_all[pos + k].tolist() for k in range(n_q)], "declined": []}
            pos += n_q
            vals.append(float(grade_fn(case, out, answers[case.id])[metric]))
        scores[name] = float(np.mean(vals))
    se = float(np.std(chance_vals, ddof=1) / math.sqrt(len(cases))) if len(cases) > 1 else 0.0
    if se < 1e-12 and len(cases) > 1:
        rng = np.random.default_rng(0)
        rand_vals = _score_by(
            lambda c: [
                [float(i == pick) for i in range(len(q["options"]))]
                for q in c.payload["questions"]
                for pick in (int(rng.integers(0, len(q["options"]))),)
            ]
        )
        se = float(np.std(rand_vals, ddof=1) / math.sqrt(len(cases)))
    return audit.Audit(scores, se, higher_is_better=higher_is_better)


def knowing_solver(answers: Mapping[str, Any]) -> Solver:
    """Self-check solver that reads the key; must hit ceiling on exact-ceiling benchmarks."""

    def _solve(case: Case, _data_root: Path) -> SolveResult:
        gold = answers_of(answers[case.id])
        probs = []
        for k, q in enumerate(case.payload["questions"]):
            width = len(q["options"])
            right = best_index(gold[k], width)
            probs.append([float(i == right) for i in range(width)])
        return SolveResult(output={"probs": probs, "declined": []})

    return FunctionSolver(name="knowing", closed_fn=_solve)


def uninformed_solver() -> Solver:
    """Zero-information closed solver placing uniform mass on every option."""

    def _solve(case: Case, _data_root: Path) -> SolveResult:
        probs = [[1.0 / len(q["options"])] * len(q["options"]) for q in case.payload["questions"]]
        return SolveResult(output={"probs": probs, "declined": []})

    return FunctionSolver(name="uninformed", closed_fn=_solve)


def parrot_solver(name: str) -> Solver:
    """Shortcut solver choosing strictly by option text/position without reading evidence."""
    shortcut = audit.SHORTCUTS[name]

    def _solve(case: Case, _data_root: Path) -> SolveResult:
        probs = [audit.pick(shortcut(q["options"])).tolist() for q in case.payload["questions"]]
        return SolveResult(output={"probs": probs, "declined": []})

    return FunctionSolver(name=name, closed_fn=_solve)


# -- code-only baseline helpers -----------------------------------------------------------
def sure(case: Case, picks: Sequence[int]) -> dict[str, Any]:
    return {"probs": [[float(i == pick) for i in range(len(q["options"]))] for q, pick in zip(case.payload["questions"], picks, strict=True)]}


def leaning(case: Case, scores: Sequence[Sequence[float]]) -> dict[str, Any]:
    return {"probs": [audit.pick(row).tolist() for row in scores]}


def stated(chances: Sequence[float]) -> dict[str, Any]:
    return {"probs": [[float(c), 1.0 - float(c)] for c in chances]}


def code_work(fn: Callable[[Case], Mapping[str, Any]]) -> Work:
    """Wrap a pure-code baseline `case -> output` as zero-cost `Work`."""
    return lambda case: SolveResult(output=dict(fn(case)))


class _AuxWork:
    """Pure-code baseline backed by private `aux.jsonl` sidecar data bound once per directory."""

    def __init__(self, fn: Callable[[Case, Mapping[str, Any]], Mapping[str, Any]]) -> None:
        self._fn = fn

    def __call__(self, case: Case) -> SolveResult:
        return SolveResult(output=dict(self._fn(case, case.aux)))

    def bind(self, directory: Path) -> Work:
        sidecar = dataset.aux(directory)
        return lambda case: SolveResult(output=dict(self._fn(case, sidecar.get(case.id, case.aux))))


def aux_work(fn: Callable[[Case, Mapping[str, Any]], Mapping[str, Any]]) -> Work:
    """Wrap a pure-code baseline `(case, aux) -> output` reading private `aux.jsonl` data."""
    return _AuxWork(fn)


def benchmark(
    name: str,
    read: Callable[[Path], Iterable[tuple[Case, Any]]],
    *,
    area: str = "",
    mission: str = "",
    sources: tuple[Source, ...] = (),
    licence: str = "",
    heldout: float = 0.5,
    placed: Callable[[Case], str | None] | None = None,
    grade_fn: Callable[[Case, Any, Any], Mapping[str, float]] = grade,
    metric: str = "correct",
    baselines: Mapping[str, Work] | None = None,
    summary: Callable[[Sequence[Case], Mapping[str, Any], Mapping[str, Record]], Mapping[str, float]] | None = None,
    scale: score.Scale | None = None,
    upstream: UpstreamPin | None = None,
    scorer_note: str = "",
    preserve_groups: bool = False,
) -> Benchmark:
    """Build a closed-question `Benchmark`."""
    resolved_scale = score.resolve_scale(
        scale,
        metric=metric,
        default=score.Scale(),
        scorer_symbol=upstream.scorer_symbol if upstream else "",
    )
    return Benchmark(
        name=name,
        kind="closed",
        read=read,
        grade=grade_fn,
        metric=metric,
        baselines=dict(baselines or {}),
        audit=lambda cases, answers: audited(
            cases, answers, grade_fn=grade_fn, metric=metric, higher_is_better=resolved_scale.higher_is_better
        ),
        knowing=knowing_solver,
        parrots={shortcut: parrot_solver(shortcut) for shortcut in audit.SHORTCUTS},
        sources=sources,
        licence=licence,
        heldout=heldout,
        area=area,
        mission=mission or f"Answer every question on {name} accurately from the evidence.",
        placed=placed,
        summary=summary,
        scale=resolved_scale,
        upstream=upstream,
        scorer_note=scorer_note,
        preserve_groups=preserve_groups,
    )
