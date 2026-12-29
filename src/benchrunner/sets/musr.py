"""MuSR Team Allocation only, from Sprague et al. (ICLR 2024, CC BY 4.0).

Each story asks for one of three assignments under competing skill and teamwork
constraints. The published CSV (row-for-row the repo's `datasets/team_allocation.json`) has no
development split. Split by narrative here.

Evaluator of record: `Zayne-sprague/MuSR` @ `b1f4d416` (MIT), `eval/eval.py::main`: the last
"ANSWER:" line counts when it contains the gold choice number; an answer naming no choice number is
replaced by `random.sample` of one choice; accuracy is correct / total. Closed analogue: the single top
option is the answer; a tie names no single choice and earns that random draw's expected credit, 1 / 3.
"""

from __future__ import annotations

import ast
import csv
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import closed
from ..dataset import Case, Source, public_content, rank
from ..types import ProvenanceClass, UpstreamPin

REVISION = "7c365b439a222150f317764d4f16ae6c96d7d94a"
COMMIT = "b1f4d4168a9cfc6760e8b74d728e4516023dfaa5"
SOURCE = Source(
    file="team_allocation.csv",
    url=f"https://huggingface.co/datasets/TAUR-Lab/MuSR/resolve/{REVISION}/team_allocation.csv",
    sha256="ddbef3bb61857a7cc3b73db62fac4605679e1b7ff4357d57fdfcf91f7caaa1f8",
)


def read(raw: Path) -> Iterator[tuple[Case, list[int]]]:
    with (raw / SOURCE.file).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            story, question = row["narrative"].strip(), row["question"].strip()
            # The CSV encodes each menu as a Python list literal.
            choices = ast.literal_eval(row["choices"])
            answer = int(row["answer_index"])
            if (
                not story
                or not question
                or not isinstance(choices, list)
                or len(choices) != 3
                or not all(isinstance(choice, str) and choice.strip() for choice in choices)
                or len({choice.strip() for choice in choices}) != 3
                or not 0 <= answer < len(choices)
                or choices[answer] != row["answer_choice"]
            ):
                raise ValueError("invalid MuSR Team Allocation question or inconsistent answer")
            group = public_content({"narrative": story})
            case_id = f"team-{rank(question, group):016x}"
            yield closed.pair(case_id, story, [(question, choices, answer)], group=group)


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics; `correct` is 1 for a single top gold option, 1 / n when no single option is chosen."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    width = len(case.payload["questions"][0]["options"])
    top = closed.top_indices(predictions[0])
    # eval.py replaces an answer with no choice number by `random.sample` over all choices: expected credit 1 / n.
    metrics["correct"] = float(int(top[0]) == closed.answers_of(answer)[0]) if top.size == 1 else 1.0 / width
    return metrics


BENCHMARK = closed.benchmark(
    "musr",
    read,
    area="Markets and operations",
    mission="Choose the best team allocation given each person's skills and how well they work together.",
    sources=(SOURCE,),
    heldout=0.82,
    licence="CC BY 4.0",
    grade_fn=grade,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="Zayne-sprague/MuSR",
        commit=COMMIT,
        dataset_revision=REVISION,
        reviewed_at=COMMIT,
        scorer_symbol="eval/eval.py::main",
    ),
    scorer_note=(
        "Team Allocation only; accuracy is the per-case `correct` mean. A unique top choice is the answer; a tie "
        "(no single choice) earns 1/3, the expectation of upstream's random replacement of an answer naming no "
        "choice number. Departures: upstream generates free text from its cot+ prompt (story, hint, numbered "
        "choices, 'ANSWER:' line) and credits any final line that merely contains the gold number; here the "
        "solver picks among the shuffled choices. Self-consistency voting (n=1 by default upstream) is not run."
    ),
)
