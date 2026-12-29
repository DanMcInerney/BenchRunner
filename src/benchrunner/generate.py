"""Single-turn open-ended generative benchmarks (math, code, SQL, QA, rubric-judged tasks)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import score
from .benchmark import Benchmark
from .dataset import Case, Source
from .runner import Record, Work
from .types import FunctionSolver, ModelRole, Solver, SolveResult, TaskKind, UpstreamPin

_FENCE_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


def pair(
    name: str,
    prompt: str,
    answer: Any,
    *,
    group: str = "",
    split: str = "",
    data: Mapping[str, Any] | None = None,
    aux: Mapping[str, Any] | None = None,
    images: Sequence[str] = (),
) -> tuple[Case, Any]:
    """Create one generative `(Case, key)` pair with zero answer leakage in `Case.payload`."""
    payload: dict[str, Any] = {"prompt": prompt}
    if data:
        payload["data"] = dict(data)
    if images:
        payload["images"] = list(images)
    return Case(id=name, payload=payload, group=group, split=split, aux=dict(aux or {})), answer


def extract_code_block(text: str) -> str:
    """Return the last fenced code block if present, preserving leading indentation of code lines."""
    matches = _FENCE_RE.findall(text)
    raw = matches[-1] if matches else text
    return raw.strip("\r\n")


def exact_match_grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Normalized string exact-match grader (`score` = 1.0 or 0.0)."""
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    pred = " ".join(str(output.get("text", "")).strip().lower().split())
    gold_items = answer if isinstance(answer, list | tuple) else [answer]
    hit = float(any(pred == " ".join(str(g).strip().lower().split()) for g in gold_items))
    return {"score": hit, "exact": hit}


def gold_text_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling-check solver returning each case's reference text answer."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        ans = answers[case.id]
        text = str(ans[0] if isinstance(ans, list | tuple) and ans else ans)
        return SolveResult(output={"text": text})

    return FunctionSolver(name="gold", generate_fn=_solve)


def empty_solver() -> Solver:
    """Floor-check solver returning an empty response (detects structural free points)."""
    return FunctionSolver(name="empty", generate_fn=lambda _c, _r: SolveResult(output={"text": ""}))


def benchmark(
    name: str,
    read: Callable[[Path], Iterable[tuple[Case, Any]]],
    *,
    grade_fn: Callable[[Case, Any, Any], Mapping[str, float]] = exact_match_grade,
    metric: str = "score",
    area: str = "",
    mission: str = "",
    sources: tuple[Source, ...] = (),
    licence: str = "",
    heldout: float = 0.5,
    placed: Callable[[Case], str | None] | None = None,
    baselines: Mapping[str, Work] | None = None,
    summary: Callable[[Sequence[Case], Mapping[str, Any], Mapping[str, Record]], Mapping[str, float]] | None = None,
    scale: score.Scale | None = None,
    upstream: UpstreamPin | None = None,
    roles: tuple[ModelRole, ...] = (),
    gold_solver: Callable[[Mapping[str, Any]], Solver] | None = gold_text_solver,
    scorer_note: str = "",
    grading_revision: str = "",
    check_ready: Callable[[], None] | None = None,
    max_parallel: int = 0,
    uncredited_references: bool = False,
    unscored_when_idle: bool = False,
) -> Benchmark:
    """Build a single-turn generative `Benchmark` (`TaskKind.GENERATE`)."""
    resolved_scale = score.resolve_scale(
        scale,
        metric=metric,
        default=score.Scale(floor=0.0, ceiling=1.0),
        binary_pass=(grade_fn is exact_match_grade),
        scorer_symbol=upstream.scorer_symbol if upstream else "",
    )
    return Benchmark(
        name=name,
        kind=TaskKind.GENERATE,
        read=read,
        grade=grade_fn,
        metric=metric,
        baselines=dict(baselines or {}),
        sources=sources,
        licence=licence,
        heldout=heldout,
        area=area,
        mission=mission or f"Produce an accurate solution for {name}.",
        placed=placed,
        summary=summary,
        scale=resolved_scale,
        upstream=upstream,
        roles=roles,
        gold_solver=gold_solver,
        scorer_note=scorer_note,
        grading_revision=grading_revision,
        check_ready=check_ready,
        max_parallel=max_parallel,
        uncredited_references=uncredited_references,
        unscored_when_idle=unscored_when_idle,
    )
