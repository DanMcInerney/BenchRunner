"""ARC-Challenge: AI2 Reasoning Challenge hard split (grade-school science and logical MC).

Upstream: Clark et al. 2018, data `allenai/ai2_arc` (CC-BY-SA-4.0); evaluator of record: the ARC leaderboard's
`allenai/aristo-leaderboard` @ `60d5be31b5a7d36f29d13223ece29a8d2bfa8b5f` (Apache-2.0), `arc/evaluator/evaluator.py`
(`calculate_accuracy`: a prediction is a set of labels and earns 1/len(set) when it holds the answer; accuracy is the
mean over the 1,172 test questions of `arc/data-challenge/question-answers.jsonl`, whose ids and answer keys equal the
test parquet's). The official 299-question validation split is `dev`, the test split `heldout`.

How the upstream decision rule maps onto a closed case: options keep upstream's label order (A-E or 1-5) and the
solver's tied top options are the predicted label set, so tie-split `correct` is upstream's per-question credit
exactly. Headline: `summary["accuracy"]`, the plain mean of `correct` (upstream reports test accuracy: run heldout).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, declarative, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "210d026faf9955653af8916fad021475a3f00453"
UPSTREAM_COMMIT = "60d5be31b5a7d36f29d13223ece29a8d2bfa8b5f"
SOURCES = (
    Source(
        file="validation.parquet",
        url=f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{COMMIT}/ARC-Challenge/validation-00000-of-00001.parquet",
        sha256="395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    ),
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{COMMIT}/ARC-Challenge/test-00000-of-00001.parquet",
        sha256="62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    ),
)


def _resolve_answer_index(labels: list[str], answer_key: str) -> int:
    key = answer_key.strip()
    if key in labels:
        return labels.index(key)
    upper_labels = [lbl.upper() for lbl in labels]
    if key.upper() in upper_labels:
        return upper_labels.index(key.upper())
    raise ValueError(f"answerKey {answer_key!r} not found in labels {labels!r}")


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    for split_name, prefix, filename in (
        ("dev", "val", "validation.parquet"),
        ("heldout", "test", "test.parquet"),
    ):
        for row in declarative.read_records(raw, filename):
            raw_id = str(row["id"]).strip()
            question = str(row["question"]).strip()
            choices: dict[str, Any] = row["choices"]
            options = [str(opt).strip() for opt in choices["text"]]
            labels = [str(lbl).strip() for lbl in choices["label"]]
            if not raw_id or not question or len(options) != len(labels) or len(options) < 2:
                raise ValueError(f"invalid ARC-Challenge row {raw_id!r}")
            if any(not opt for opt in options):
                raise ValueError(f"ARC-Challenge row {raw_id!r} contains an empty option")
            answer_idx = _resolve_answer_index(labels, str(row["answerKey"]))
            case_id = f"arc-{prefix}-{raw_id}"
            yield closed.pair(
                case_id,
                question,
                [("Which option is the correct answer?", options, answer_idx)],
                group=case_id,
                split=split_name,
                band=f"{len(options)}opt",
                data={"choice_labels": labels},
                fixed=True,
            )


def upstream_prediction(probs: Sequence[float], labels: Sequence[str]) -> str:
    """The `predictions.csv` cell a closed answer stands for: its tied top options' labels joined by `;`."""
    return ";".join(labels[i] for i in closed.top_indices(probs))


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`calculate_accuracy`: the mean per-question credit."""
    hits = [float(records[case.id].metrics["correct"]) for case in cases if case.id in records]
    return {"accuracy": sum(hits) / len(hits)} if hits else {}


BENCHMARK = closed.benchmark(
    "arc_challenge",
    read,
    area="Physical and earth sciences",
    mission="Select the single correct answer for the grade-school science reasoning question.",
    sources=SOURCES,
    licence="CC-BY-SA-4.0",
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="allenai/aristo-leaderboard",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="arc/evaluator/evaluator.py::calculate_accuracy",
    ),
    scorer_note=(
        "Headline is summary `accuracy` (upstream calculate_accuracy: a question earns 1/len(predicted label set) when "
        "the set holds the answer; the plain mean of tie-split `correct`). Upstream's leaderboard scores the test split, "
        "which is `heldout` here; `dev` is the official validation split. Upstream fixes no prompt or answer format: "
        "options are shown in upstream label order with `data.choice_labels`."
    ),
)
