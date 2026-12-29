"""AIME 2025: the 30 problems of the 2025 American Invitational Mathematics Examination (I and II).

Upstream of record: EleutherAI/lm-evaluation-harness @ 9da15d3 (MIT), task `aime25` (`lm_eval/tasks/aime/aime25.yaml`,
scorer `lm_eval/tasks/aime/utils.py::process_results`), transcribed in `_math_utils.lm_eval_aime_*`. AIME itself
publishes only answer keys, so the most widely used open harness is the reference: prompt
`Question: {{problem}}\\nAnswer:`, zero-shot, the reply cut at the `until` strings, then the last `\\boxed{}` (else the
first-to-last `$` span, else the whole reply) compared with `str(answer)` by Hendrycks MATH string normalisation.
So `\\boxed{070}`, `\\boxed{70.0}` and an unboxed `the answer is 70` score 0.

Data: `aime25` reads `math-ai/aime25` (Apache-2.0; `test.jsonl` unchanged since its upload), so that file is used,
problem text included. Rows `0`-`14` are AIME I problems 1-15 and `15`-`29` AIME II; case ids are unchanged from the
earlier `opencompass/AIME2025` source, whose 30 answers equal these (its `336^\\circ` is `336` here). Upstream data
quirks are kept: row 18 (II-4) holds a form feed where `\\frac` was meant (`\\x0crac`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

from .. import score
from ..dataset import Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..types import ProvenanceClass, UpstreamPin
from ._math_utils import LM_EVAL_AIME_MISSION, LM_EVAL_AIME_NOTE, LM_EVAL_COMMIT, answer_gold_solver, lm_eval_aime_grade

COMMIT = "563bb8404243c5f09de6ec262f2db674fe5bce9b"
SOURCES = (
    Source(
        file="aime25_test.jsonl",
        url=f"https://huggingface.co/datasets/math-ai/aime25/resolve/{COMMIT}/test.jsonl",
        sha256="b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
    ),
)
PROBLEMS_PER_PART = 15

# Splits are pinned to the ones first ingested: they were derived from the prompt text, which changed to
# lm-eval's `Question: ...\nAnswer:`, and re-deriving them would move cases between dev and heldout.
HELDOUT_IDS = frozenset(
    f"aime-2025-{n}"
    for n in ("I-3", "I-4", "I-5", "I-8", "I-9", "I-11", "I-13", "I-15", "II-2", "II-4", "II-7", "II-8", "II-11", "II-12", "II-14")
)


def read(raw: Path) -> Iterator[QAItem]:
    rows = read_records(raw, "aime25_test.jsonl")
    if [str(row.get("id")) for row in rows] != [str(i) for i in range(2 * PROBLEMS_PER_PART)]:
        raise ValueError("math-ai/aime25 rows are not ids 0-29 in order")
    for row in rows:
        index = int(row["id"])
        part = "I" if index < PROBLEMS_PER_PART else "II"
        num = index % PROBLEMS_PER_PART + 1
        tier = "1-5" if num <= 5 else ("6-10" if num <= 10 else "11-15")
        cid = f"aime-2025-{part}-{num}"
        yield QAItem(
            id=cid,
            prompt=f"Question: {row['problem']}\nAnswer:",  # aime25.yaml doc_to_text
            answer={"answer": str(row["answer"])},  # process_results compares with str(doc["answer"])
            group=cid,
            split="heldout" if cid in HELDOUT_IDS else "dev",
            band=f"part-{part}: {tier}",
            data={"exam": "AIME 2025", "part": part, "number": num},
        )


BENCHMARK = qa_benchmark(
    "aime_2025",
    read,
    grader=lm_eval_aime_grade,
    metric="exact",
    area="Formal systems",
    mission=LM_EVAL_AIME_MISSION,
    sources=SOURCES,
    licence="Apache-2.0",
    heldout=0.5,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="EleutherAI/lm-evaluation-harness",
        commit=LM_EVAL_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=LM_EVAL_COMMIT,
        scorer_symbol="lm_eval/tasks/aime/utils.py::process_results",
    ),
    gold_solver=answer_gold_solver(lambda key: f"$\\boxed{{{key['answer']}}}$", name="aime-gold"),
)
BENCHMARK = dataclasses.replace(BENCHMARK, scorer_note=LM_EVAL_AIME_NOTE)
