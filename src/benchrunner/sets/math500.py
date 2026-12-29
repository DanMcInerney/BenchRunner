"""MATH-500: the 500 MATH test problems held out in "Let's Verify Step by Step", graded as PRM800K grades them.

Data: `HuggingFaceH4/MATH-500` (MIT), a mirror of `openai/prm800k` `prm800k/math_splits/test.jsonl`.

Upstream of record: openai/prm800k @ 7ecc794 (MIT), `prm800k/grading/grader.py::grade_answer`. The subset was
defined by Lightman et al. 2023, and the PRM800K README says its `grading/` folder "contains the python grading
logic we used for determining if a model-outputted answer correctly matched the ground truth answer". The other
graders seen with MATH-500 are later re-implementations by third parties: Hendrycks `is_equiv` (the original MATH
string match), lm-eval `minerva_math` (Minerva's sympy check), and simple-evals `math_eval` (an LLM equality
checker over an `Answer:` line). The transcription is in `_math_utils.prm800k_*`.

Executed evidence: OpenAI's released `scored-test-samples.jsonl` (the samples behind the paper's best-of-N curves)
carries a per-sample `is_correct`. Upstream `grade_answer` reproduces it on 5,385 of 5,385 distinct graded answers
when the ground truth is the released `ground_truth_answer`, which equals `math_normalize._strip_string(answer)` on
every problem checked; with the raw `answer` field two verdicts change. The key therefore stores that stripped form.

Run rules: PRM800K's generator writes newline-delimited steps ending `# Answer` + blank line + the final answer,
and the released `answer` field is exactly the text after that marker (5,385 of 5,385). The mission asks for that
format; a response without the marker has no answer and scores 0, as samples without an answer do upstream.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import score
from ..dataset import Case, Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..types import ProvenanceClass, UpstreamPin
from ._math_utils import (
    PRM800K_COMMIT,
    answer_gold_solver,
    call_upstream,
    output_text,
    prm800k_extract_answer,
    prm800k_strip_string,
    scorer_versions,
)
from ._scorer_deps import require_scorer_modules

COMMIT = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
SOURCES = (
    Source(
        file="test.jsonl",
        url=f"https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/{COMMIT}/test.jsonl",
        sha256="35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    ),
)
SCORER_SYMBOL = "prm800k/grading/grader.py::grade_answer"
SCORER_LIBS = ("sympy", "pylatexenc")


def _case_id(row: dict[str, Any], idx: int) -> str:
    raw_id = str(row.get("unique_id") or "").strip()
    if raw_id:
        cleaned = raw_id.removeprefix("test/").removesuffix(".json").replace("/", "-")
        if cleaned:
            return f"math500-{cleaned}"
    return f"math500-{idx:03d}"


def read(raw: Path) -> Iterator[QAItem]:
    rows = read_records(raw, "test.jsonl")
    for idx, row in enumerate(rows):
        problem = str(row.get("problem") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not problem or not answer:
            continue
        subject = str(row.get("subject") or "Unknown").strip()
        level = int(row.get("level") or 0)
        cid = _case_id(row, idx)
        yield QAItem(
            id=cid,
            prompt=problem,
            answer={
                "answer": answer,
                "ground_truth_answer": prm800k_strip_string(answer),
                "subject": subject,
                "level": level,
            },
            group=cid,
            band=f"{subject}: L{level}",
            data={"subject": subject, "level": level},
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """`grade_answer(<text after "# Answer">, ground_truth_answer)`; sympy runs in the bounded worker."""
    given = prm800k_extract_answer(output_text(output))
    if given is None:  # grade_answer(None, ...) is False
        return {"score": 0.0, "exact": 0.0}
    verdict = call_upstream("prm800k_grade_answer", given, str(answer["ground_truth_answer"]))
    hit = float(verdict is True)
    return {"score": hit, "exact": hit}


BENCHMARK = qa_benchmark(
    "math500",
    read,
    grader=grade,
    metric="exact",
    area="Formal systems",
    mission=(
        "Solve the competition mathematics problem step by step. End your solution with a line `# Answer`, "
        "then a blank line, then only the final answer (PRM800K format); the text after the last `# Answer` is graded."
    ),
    sources=SOURCES,
    licence="MIT",
    heldout=0.8,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="openai/prm800k",
        commit=PRM800K_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=PRM800K_COMMIT,
        scorer_symbol=SCORER_SYMBOL,
    ),
    gold_solver=answer_gold_solver(lambda key: f"# Answer\n\n{key['answer']}", name="math500-gold"),
)
BENCHMARK = dataclasses.replace(
    BENCHMARK,
    check_ready=lambda: require_scorer_modules("math500", "sympy", "pylatexenc.latex2text"),
    grading_revision=f"prm800k@{PRM800K_COMMIT};{scorer_versions(*SCORER_LIBS)}",
    scorer_note=(
        "Graded by a transcription of openai/prm800k grader.grade_answer (the grader of the paper that defined "
        "MATH-500). Departures: the generator was fine-tuned to end with '# Answer'; here the mission asks for it. "
        "A sympy call that runs longer than 30 s or past a 2 GiB memory cap is unmeasured (upstream has no limit). Grades depend on the installed sympy "
        "and pylatexenc (folded into grading_revision; released verdicts reproduce on sympy 1.12 and 1.13)."
    ),
)
