"""EvalPlus HumanEval+: 164 HumanEval tasks with EvalPlus's expanded differential tests.

Upstream of record: `evalplus/evalplus` @ 26d6d00 (Apache-2.0), Liu et al. 2023; grading pipeline in
`_evalplus.py`. Data: the `HumanEvalPlus.jsonl.gz` v0.1.10 release that EvalPlus itself downloads
(`evalplus/humanevalplus_release`), whose `base_input`/`plus_input` and canonical solutions drive the
differential test; its `test` field (an assertion script) is not what EvalPlus executes and is unused.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import generate, score
from ..dataset import Case, Source
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin
from . import _evalplus

VERSION = "v0.1.10"
SOURCE_FILE = "HumanEvalPlus.jsonl.gz"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://github.com/evalplus/humanevalplus_release/releases/download/{VERSION}/{SOURCE_FILE}",
        sha256="272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    ),
)

# Dev cases as published before this adapter adopted upstream's prompts (the split is a hash of the prompt).
# Pinned so that a prompt change never moves a case developers have already seen into heldout, or back.
_PUBLISHED_DEV = frozenset(
    f"HumanEval/{n}"
    for n in (
        0, 1, 5, 10, 17, 35, 41, 59, 64, 67, 70, 74, 81, 93, 95, 102, 105, 110, 112, 113, 117, 128, 135, 139, 141,
        144, 151
    )
)


def _published_split(case: Case) -> str:
    return "dev" if case.id in _PUBLISHED_DEV else "heldout"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    with gzip.open(raw / SOURCE_FILE, "rt", encoding="utf-8") as fh:
        tasks = [json.loads(line) for line in fh if line.strip()]
    for task in tasks:
        tid = str(task["task_id"])
        yield generate.pair(
            tid,
            _evalplus.chat_prompt(str(task["prompt"])),
            _evalplus.problem_of(task),
            group=tid,
            data={"entry_point": str(task["entry_point"])},
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, float]:
    """sanitize -> ground truth -> base and plus `untrusted_check`; `passed` is HumanEval+, `base_passed` HumanEval."""
    return _evalplus.grade(output, answer, dataset="humaneval", name="humaneval_plus", timeout_s=timeout_s)


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver: the prompt and its canonical solution as one fenced program."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        task = answers[case.id]
        code = (task["prompt"] + task["canonical_solution"]).rstrip("\n")
        return SolveResult(output={"text": f"```python\n{code}\n```"})

    return FunctionSolver(name="humaneval-plus-gold", generate_fn=_solve)


BENCHMARK = dataclasses.replace(
    generate.benchmark(
        "humaneval_plus",
        read,
        grade_fn=grade,
        metric="passed",
        area="Software and digital systems",
        mission="Complete the Python function body so it satisfies the docstring specification and all EvalPlus edge cases.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.8,
        placed=_published_split,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=_evalplus.EVALPLUS_REPO,
            commit=_evalplus.EVALPLUS_COMMIT,
            dataset_revision=VERSION,
            reviewed_at=_evalplus.EVALPLUS_COMMIT,
            scorer_symbol="evalplus/evaluate.py::check_correctness",
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=(
        "Headline `passed` is EvalPlus's HumanEval+ pass@1 (base and plus tests pass); `base_passed` is its HumanEval "
        "figure. Departures: one sample per task unless repeats are requested (greedy decoding upstream); ground truth "
        "is recomputed per grade in the sandbox, so its timings (which set per-input limits) reflect the grading host's "
        "load; upstream's 768-token response cap is not applied; the plus tests are skipped once the base tests fail "
        "(no reported figure depends on them); the sandbox's Python packages stand in for upstream's environment. "
        "HumanEval/32 cannot pass the plus tests: on three plus inputs no float x meets upstream's find_zero oracle "
        "|poly(x)| <= 1e-4, so the reference (and any solution) fails there, as upstream records."
    ),
    uncredited_references=1,  # HumanEval/32: see scorer_note
    check_ready=lambda: _evalplus.check_ready("humaneval_plus"),
    grading_revision=_evalplus.grading_revision(),
)
