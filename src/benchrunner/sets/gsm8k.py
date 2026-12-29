"""OpenAI GSM8K: grade-school math word problems, graded exactly as the GSM8K release grades them.

Data: `openai/gsm8k` (MIT, `main` config). The official 1,319-problem `test` split is `heldout`; 200 problems
drawn deterministically from `train` form `dev`.

Upstream of record: openai/grade-school-math @ 3101c7d (MIT, Copyright (c) 2021 OpenAI),
`grade_school_math/dataset.py::is_correct`, transcribed below: the answer is the first `#### <number>` match
(`ANS_RE = "#### (\\-?[0-9\\.\\,]+)"`, commas removed) and must equal the gold's string exactly, so `#### 18.00`,
`####18`, `#### $18` and an unmarked `18` all score 0 against gold `18`.

Executed evidence: the release's `example_model_solutions.jsonl` (5,276 graded 6B/175B solutions) uses an older
`A: <number>` answer line; with its last `A: ` rewritten to `#### `, upstream `is_correct` reproduces every
released `is_correct` (5,276 of 5,276).

Run rules: upstream's models were fine-tuned to end with `#### <number>`; here the mission asks for it.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import generate, score
from ..dataset import Case, Source, draw
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin
from ._math_utils import output_text

COMMIT = "740312add88f781978c0658806c59bc2815b9866"
UPSTREAM_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
SOURCES = (
    Source(
        file="train.parquet",
        url=f"https://huggingface.co/datasets/openai/gsm8k/resolve/{COMMIT}/main/train-00000-of-00001.parquet",
        sha256="ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    ),
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/openai/gsm8k/resolve/{COMMIT}/main/test-00000-of-00001.parquet",
        sha256="ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ),
)
DEV_COUNT = 200

# grade_school_math/dataset.py
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
INVALID_ANS = "[invalid]"


def extract_answer(completion: str) -> str:
    """`dataset.extract_answer`: first `#### <number>` match, commas removed, else `[invalid]`."""
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    else:
        return INVALID_ANS


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    train_rows = pq.read_table(raw / "train.parquet").to_pylist()
    indexed_train = [(i, r) for i, r in enumerate(train_rows)]
    dev_rows = draw(indexed_train, DEV_COUNT, lambda pair: f"gsm8k-dev-{pair[0]}")
    for i, row in dev_rows:
        gold = extract_answer(str(row["answer"]))
        if gold == INVALID_ANS:
            continue
        yield generate.pair(
            f"gsm8k-dev-{i:04d}",
            str(row["question"]).strip(),
            {"final": gold, "solution": str(row["answer"])},
            group=f"gsm8k-dev-{i:04d}",
            split="dev",
        )

    test_rows = pq.read_table(raw / "test.parquet").to_pylist()
    for i, row in enumerate(test_rows):
        gold = extract_answer(str(row["answer"]))
        if gold == INVALID_ANS:
            continue
        yield generate.pair(
            f"gsm8k-test-{i:04d}",
            str(row["question"]).strip(),
            {"final": gold, "solution": str(row["answer"])},
            group=f"gsm8k-test-{i:04d}",
            split="heldout",
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """`dataset.is_correct`: `extract_answer(completion) == extract_answer(gold solution)` as strings."""
    hit = float(extract_answer(output_text(output)) == str(answer["final"]))
    return {"score": hit, "exact": hit}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    return FunctionSolver(
        name="gsm8k-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": f"#### {answers[case.id]['final']}"}),
    )


BENCHMARK = generate.benchmark(
    "gsm8k",
    read,
    grade_fn=grade,
    metric="exact",
    area="Formal systems",
    mission="Solve the math word problem. End your solution with a line `#### <number>` (GSM8K format); the first `#### ` is graded.",
    sources=SOURCES,
    licence="MIT",
    scale=score.Scale(floor=0.0, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="openai/grade-school-math",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="grade_school_math/dataset.py::is_correct",
    ),
    gold_solver=gold_solver,
)
BENCHMARK = dataclasses.replace(
    BENCHMARK,
    scorer_note=(
        "Graded by a transcription of openai/grade-school-math dataset.is_correct (first '#### <number>', commas "
        "removed, exact string match). Departures: upstream's models were fine-tuned to emit '####' and sampled "
        "with a calculator; here the mission asks for the format. The dev split is drawn from train; the "
        "official test set is heldout."
    ),
)
