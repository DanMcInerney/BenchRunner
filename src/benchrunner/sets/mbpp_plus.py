"""EvalPlus MBPP+: 378 curated MBPP tasks with EvalPlus's expanded differential tests.

Upstream of record: `evalplus/evalplus` @ 26d6d00 (Apache-2.0), Liu et al. 2023; grading pipeline in
`_evalplus.py`. Data: the `MbppPlus.jsonl.gz` v0.2.0 release that EvalPlus itself downloads
(`evalplus/mbppplus_release`). Its `prompt` is the task description with one example assertion in a
docstring; its `base_input`/`plus_input` (deserialized per `data/mbpp.py`) and canonical solutions drive
the differential test, with MBPP+'s special oracles (set equality, not-None, Mbpp/164/295/558/581).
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

VERSION = "v0.2.0"
SOURCE_FILE = "MbppPlus.jsonl.gz"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://github.com/evalplus/mbppplus_release/releases/download/{VERSION}/{SOURCE_FILE}",
        sha256="af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
    ),
)

# Dev cases as published before this adapter adopted upstream's prompts (the split is a hash of the prompt).
# Pinned so that a prompt change never moves a case developers have already seen into heldout, or back.
_PUBLISHED_DEV = frozenset(
    f"Mbpp/{n}"
    for n in (
        7, 20, 56, 57, 61, 62, 64, 68, 75, 84, 92, 94, 113, 120, 127, 128, 130, 137, 138, 168, 170, 222, 230, 259,
        264, 266, 269, 286, 293, 388, 389, 395, 413, 415, 426, 433, 440, 448, 453, 454, 457, 459, 465, 475, 476,
        558, 564, 569, 577, 578, 579, 583, 585, 594, 599, 606, 607, 612, 620, 622, 641, 643, 725, 728, 734, 737,
        744, 752, 754, 765, 778, 784, 790, 801, 806, 808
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
            data={"task_id": int(tid.split("/")[-1]), "entry_point": str(task["entry_point"])},
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, float]:
    """sanitize -> ground truth -> base and plus `untrusted_check`; `passed` is MBPP+, `base_passed` MBPP."""
    return _evalplus.grade(output, answer, dataset="mbpp", name="mbpp_plus", timeout_s=timeout_s)


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver: each task's canonical solution, fenced."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        code = answers[case.id]["canonical_solution"].rstrip("\n")
        return SolveResult(output={"text": f"```python\n{code}\n```"})

    return FunctionSolver(name="mbpp-plus-gold", generate_fn=_solve)


BENCHMARK = dataclasses.replace(
    generate.benchmark(
        "mbpp_plus",
        read,
        grade_fn=grade,
        metric="passed",
        area="Software and digital systems",
        mission="Write a Python function satisfying the problem description, example assertions, and all hidden EvalPlus edge-case tests.",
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
        "Headline `passed` is EvalPlus's MBPP+ pass@1 (base and plus tests pass); `base_passed` is its MBPP figure. "
        "Departures: one sample per task unless repeats are requested (greedy decoding upstream); ground truth is "
        "recomputed per grade in the sandbox, so its timings (which set per-input limits) reflect the grading host's "
        "load; upstream's 768-token response cap is not applied; the plus tests are skipped once the base tests fail "
        "(no reported figure depends on them); the sandbox's Python packages stand in for upstream's environment. "
        "Upstream does not credit Mbpp/630's reference: its helper `adjac` is a generator with no `return`, which "
        "`sanitize` drops (a solution whose helpers return passes)."
    ),
    uncredited_references=1,  # Mbpp/630: see scorer_note
    check_ready=lambda: _evalplus.check_ready("mbpp_plus"),
    grading_revision=_evalplus.grading_revision(),
)
