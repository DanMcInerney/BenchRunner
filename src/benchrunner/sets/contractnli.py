"""ContractNLI: does a non-disclosure agreement entail, contradict or not mention a claim.

Upstream: Koreeda & Manning 2021, data `stanfordnlp/contract-nli` (CC BY 4.0); evaluator of record
`stanfordnlp/contract-nli-bert` @ `058c56fd62d56897bb4fcfbf1be71b17aee3a79c` (Apache-2.0),
`contract_nli/evaluation.py::evaluate_all` on the official test split (123 NDAs x 17 hypotheses): per hypothesis,
`evaluate_class` takes `np.argmax` over the class probabilities in `NLILabel` order (NotMentioned, Entailment,
Contradiction; a tie goes to the earliest) and computes accuracy and the Entailment / Contradiction F1 (NaN when the
hypothesis has no gold of that class); `macro_label_micro_doc` averages them over hypotheses, skipping NaN. The paper
reports these (Acc., F1(C), F1(E)); the repository README selects models by `macro_label_micro_doc.class.accuracy`.

How the upstream decision rule maps onto a closed case: one case per (agreement, hypothesis), options in `NLILabel`
order, `correct` = upstream's argmax (first of tied options) == gold, and per-class prediction indicators for the F1.
The official dev agreements are `dev`, the official test agreements `heldout`; train is not used.
Headline: `summary["macro_label_micro_doc.class.accuracy"]`, with upstream's macro F1(C) and F1(E) beside it.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "eced6528dd3c1d14d73f9a87df8f7bdbc03126f9"
UPSTREAM_COMMIT = "058c56fd62d56897bb4fcfbf1be71b17aee3a79c"
SOURCES = (
    Source(
        file="contract-nli.zip",
        url=f"https://raw.githubusercontent.com/stanfordnlp/contract-nli/{COMMIT}/resources/contract-nli.zip",
        sha256="e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b",
    ),
)

# Upstream `NLILabel` values 0, 1, 2 (the class-probability order `evaluate_class` takes the argmax over).
ANSWERS = {"NotMentioned": "Not mentioned", "Entailment": "Entailed", "Contradiction": "Contradicted"}
CLASSES = tuple(ANSWERS)
SPLITS = {"dev": "dev", "test": "heldout"}


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    with zipfile.ZipFile(raw / "contract-nli.zip") as archive:
        for part, split in SPLITS.items():
            loaded = json.loads(archive.read(f"contract-nli/{part}.json"))
            for document in loaded["documents"]:
                for claim, marked in sorted(document["annotation_sets"][0]["annotations"].items()):
                    hypothesis = loaded["labels"][claim]["hypothesis"]
                    # The hypothesis id stays out of the case id: per-hypothesis label skew would make it an id-level hint.
                    digest = hashlib.blake2b(f"{document['id']}/{claim}".encode(), digest_size=5).hexdigest()
                    case, key = closed.pair(
                        f"{part}-{document['id']}-{digest}",
                        document["text"],
                        [
                            (
                                f'What does the agreement say about this claim: "{hypothesis}"',
                                list(ANSWERS.values()),
                                CLASSES.index(marked["choice"]),
                            )
                        ],
                        group=f"{part}-{document['id']}",
                        split=split,
                        data={"claim": claim, "hypothesis": hypothesis, "spans": document["spans"]},
                        band=f"{claim}: {ANSWERS[marked['choice']]}",
                        fixed=True,
                    )
                    yield case, {**key, "rests_on": marked["spans"]}


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics; `correct` is upstream's `np.argmax` (earliest of tied options) == gold, plus indicators."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    # argmax over the solver's own (validated) values: normalising first could merge two adjacent floats into a tie.
    predicted = int(np.argmax([float(x) for x in output["probs"][0]])) if predictions[0] is not None else None
    metrics["correct"] = float(predicted == closed.answers_of(answer)[0])
    for index, name in enumerate(CLASSES):
        metrics[f"predicted_{name.lower()}"] = float(predicted == index)
    return metrics


def _f1(gold: Sequence[int], predicted: Sequence[int | None], label: int) -> float:
    """sklearn `f1_score` on the one-vs-rest indicators, NaN when the label never occurs in gold (upstream)."""
    tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
    positives = sum(g == label for g in gold)
    if positives == 0:
        return float("nan")
    predicted_positives = sum(p == label for p in predicted)
    return 2.0 * tp / (positives + predicted_positives)


MACRO = "macro_label_micro_doc.class."


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`evaluate_all` class metrics under upstream's names: per-hypothesis values, NaN-skipping mean over hypotheses."""
    gold: dict[str, list[int]] = defaultdict(list)
    predicted: dict[str, list[int | None]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        claim = case.payload["data"]["claim"]
        gold[claim].append(int(closed.answers_of(answers[case.id])[0]))
        picks = [i for i, name in enumerate(CLASSES) if record.metrics[f"predicted_{name.lower()}"] == 1.0]
        predicted[claim].append(picks[0] if picks else None)
    if not gold:
        return {}
    per_label = []
    for claim in sorted(gold):
        g, p = gold[claim], predicted[claim]
        per_label.append(
            {
                "accuracy": sum(a == b for a, b in zip(g, p, strict=True)) / len(g),
                "f1_entailment": _f1(g, p, CLASSES.index("Entailment")),
                "f1_contradiction": _f1(g, p, CLASSES.index("Contradiction")),
            }
        )
    out = {}
    for name in ("accuracy", "f1_contradiction", "f1_entailment"):
        values = [row[name] for row in per_label if not np.isnan(row[name])]
        if values:  # upstream `_macro_average` would divide by zero here
            out[MACRO + name] = sum(values) / len(values)
    hits = sum(sum(a == b for a, b in zip(gold[c], predicted[c], strict=True)) for c in gold)
    out["micro_label_micro_doc.class.accuracy"] = hits / sum(len(g) for g in gold.values())
    return out


BENCHMARK = closed.benchmark(
    "contractnli",
    read,
    area="Law and governance",
    sources=SOURCES,
    licence="CC BY 4.0",
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="stanfordnlp/contract-nli-bert",
        commit=UPSTREAM_COMMIT,
        dataset_revision=f"stanfordnlp/contract-nli@{COMMIT}",
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="contract_nli/evaluation.py::evaluate_all",
    ),
    scorer_note=(
        "Headline is summary `macro_label_micro_doc.class.accuracy` (upstream evaluate_all: per-hypothesis accuracy "
        "averaged over the 17 hypotheses), with upstream's macro Contradiction / Entailment F1 and pooled "
        "`micro_label_micro_doc.class.accuracy` beside it; run `heldout` (the official test split) for upstream's numbers. "
        "`correct` is upstream's np.argmax over (Not mentioned, Entailed, Contradicted): a tie picks the earliest, so a "
        "uniform answer is 'Not mentioned'. A declined answer predicts no class (upstream requires every prediction). "
        "Upstream (a span-NLI BERT baseline) fixes no prompt; its evidence-span metrics are not reproduced."
    ),
)
