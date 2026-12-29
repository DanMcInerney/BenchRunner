"""AIME 2024: the 30 problems of the 2024 American Invitational Mathematics Examination (I and II).

Data: `Maxwell-Jia/AIME_2024` (MIT); the gold is the integer `Answer` field.

Upstream of record: EleutherAI/lm-evaluation-harness @ 9da15d3 (MIT), task `aime24` (`lm_eval/tasks/aime/aime24.yaml`,
scorer `lm_eval/tasks/aime/utils.py::process_results`), transcribed in `_math_utils.lm_eval_aime_*`. AIME itself
publishes only answer keys and the dataset repository ships no evaluator; `aime24` is defined on exactly this
dataset (`dataset_path: Maxwell-Jia/AIME_2024`, target `{{Answer}}`), so its rules are used: prompt
`Question: {{Problem}}\\nAnswer:`, zero-shot, the reply cut at the `until` strings, then the last `\\boxed{}` (else
the first-to-last `$` span, else the whole reply) compared with `str(Answer)` by Hendrycks MATH string
normalisation. So `\\boxed{033}`, `\\boxed{33.0}` and an unboxed `the answer is 33` score 0, `\\boxed{33 \\text{ ways}}` 1.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .. import score
from ..dataset import Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..types import ProvenanceClass, UpstreamPin
from ._math_utils import LM_EVAL_AIME_MISSION, LM_EVAL_AIME_NOTE, LM_EVAL_COMMIT, answer_gold_solver, lm_eval_aime_grade

COMMIT = "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792"
SOURCES = (
    Source(
        file="aime_2024_problems.parquet",
        url=f"https://huggingface.co/datasets/Maxwell-Jia/AIME_2024/resolve/{COMMIT}/aime_2024_problems.parquet",
        sha256="3cb34696a75837f848ea16f15a42f4130be655d5995e8cd24efcc54f4e6e1524",
    ),
)

# Splits are pinned to the ones first ingested: they were derived from the prompt text, which changed to
# lm-eval's `Question: ...\nAnswer:`, and re-deriving them would move cases between dev and heldout.
HELDOUT_IDS = frozenset(
    f"aime-2024-{n}"
    for n in ("I-1", "I-3", "I-4", "I-8", "I-11", "I-13", "I-15", "II-1", "II-3", "II-4", "II-6", "II-7", "II-8", "II-10", "II-11")
)


def _parse_exam_meta(raw_id: str, fallback_num: int) -> tuple[str, int, str]:
    parts = raw_id.strip().split("-")
    part = parts[1] if len(parts) >= 3 else "I"
    try:
        number = int(parts[2]) if len(parts) >= 3 else fallback_num
    except ValueError:
        number = fallback_num
    tier = "1-5" if number <= 5 else ("6-10" if number <= 10 else "11-15")
    return part, number, tier


def read(raw: Path) -> Iterator[QAItem]:
    rows = read_records(raw, "aime_2024_problems.parquet")
    for idx, row in enumerate(rows, start=1):
        problem = str(row.get("Problem") or "")
        raw_ans: Any = row.get("Answer")
        if not problem.strip() or raw_ans is None or str(raw_ans).strip() == "":
            continue
        raw_id = str(row.get("ID") or f"2024-I-{idx}").strip()
        part, number, tier = _parse_exam_meta(raw_id, idx)
        cid = f"aime-{raw_id}"
        yield QAItem(
            id=cid,
            prompt=f"Question: {problem}\nAnswer:",  # aime24.yaml doc_to_text
            answer={"answer": raw_ans},  # process_results compares with str(doc["Answer"])
            group=cid,
            split="heldout" if cid in HELDOUT_IDS else "dev",
            band=f"part-{part}: {tier}",
            data={"exam": "AIME 2024", "part": part, "number": number},
        )


BENCHMARK = qa_benchmark(
    "aime_2024",
    read,
    grader=lm_eval_aime_grade,
    metric="exact",
    area="Formal systems",
    mission=LM_EVAL_AIME_MISSION,
    sources=SOURCES,
    licence="MIT",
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
