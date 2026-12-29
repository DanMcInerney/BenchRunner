"""MAUD: a lawyer's deal-point question about a merger agreement clause.

Upstream: Wang et al. 2023 (CC BY 4.0), data `theatticusproject/maud` MAUD_v1; evaluator of record
`TheAtticusProject/maud` @ `4640316078dcd370debb877f350c39a28b181ffe`, `src/maud/pr_curves.py`
(`MAUDPrecRecallCurve.from_labels_and_logits` with the paper's `key_type="experimental"`, reduced as
`scripts/evaluate_plots.py::make_mean_curve` does). Each of the 144 specs (CSV `id`; multi-label deal points are split
into binary "includes X" specs such as `10-3`) is a classifier over its labels. For every label upstream builds a
one-vs-rest curve with score `2 * p[label] - sum(p)`, flipped to the minority class when the label holds for more than
half the items (`auto_minority`), and takes its average precision; curves are averaged within each of the 92 deal
points (`spec_id.split("-")[0]`) and then over deal points. Upstream evaluates every row of MAUD_test.csv (main and
abridged excerpts); MAUD_test.csv is `heldout`, MAUD_dev.csv's main and abridged rows `dev` (its synthetic
rare_answers rows are training material); train is read only to pin each spec's labels.

How the upstream rule maps onto a closed case: one case per CSV row, options in label order (binary specs read
"Excludes X" / "Includes X"), and the solver's probabilities are upstream's per-label scores.
Headline: `summary["aupr"]`; there is no per-item upstream verdict (`correct` is BenchRunner's tie-split accuracy).
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

DATASET_REVISION = "37d5c3b95d18dcd8404cc5ce3fd5069be062392f"
UPSTREAM_COMMIT = "4640316078dcd370debb877f350c39a28b181ffe"
SOURCES = (
    Source(
        file="MAUD_v1/MAUD_train.csv",
        url=f"https://huggingface.co/datasets/theatticusproject/maud/resolve/{DATASET_REVISION}/MAUD_v1/MAUD_train.csv",
        sha256="bac9f2d034ad487d5398ee2ac1c876679afea509ba8e7f1092112955c6180ff9",
    ),
    Source(
        file="MAUD_v1/MAUD_dev.csv",
        url=f"https://huggingface.co/datasets/theatticusproject/maud/resolve/{DATASET_REVISION}/MAUD_v1/MAUD_dev.csv",
        sha256="e977f99abcfd43f785272c23bcf08f8208579a6458d9088d2d5ba64c67e4cc1f",
    ),
    Source(
        file="MAUD_v1/MAUD_test.csv",
        url=f"https://huggingface.co/datasets/theatticusproject/maud/resolve/{DATASET_REVISION}/MAUD_v1/MAUD_test.csv",
        sha256="afcbc88a4f14e8c14056469446e79f610a6eaf3a1425e61729637bd69251e697",
    ),
)
SPLITS = {"dev": "dev", "test": "heldout"}
MOST_LABELS = 10  # the widest spec; every case reports p0..p9 so the summary can rebuild upstream's score matrix

# The spreadsheet-column tail of a deal-point name: "-Answer", "-Answer (Y/N)", " Answer", or the release's own
# truncated "-Answer (Y/". Solver-facing wording only; upstream's labels and scoring never read it.
_ANSWER_SUFFIX = re.compile(r"[-\s]+Answer(?:\s*\([^)]*\)?)?$")


def _rows(raw: Path, part: str) -> list[dict[str, str]]:
    with open(raw / "MAUD_v1" / f"MAUD_{part}.csv", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def spec_options(rows: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    """Each spec's options in label order: the answer texts, or Excludes / Includes for a binarised multi-label spec."""
    texts: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    subquestion: dict[str, str] = {}
    for row in rows:
        texts[row["id"]][int(row["label"])].add(row["answer"])
        subquestion[row["id"]] = row["subquestion"]
    options = {}
    for spec, by_label in texts.items():
        if sorted(by_label) != list(range(len(by_label))) or len(by_label) < 2:
            raise ValueError(f"MAUD spec {spec}: labels {sorted(by_label)} are not 0..n-1")
        if all(len(answers) == 1 for answers in by_label.values()):
            options[spec] = [next(iter(by_label[label])) for label in range(len(by_label))]
        elif len(by_label) == 2 and subquestion[spec] != "<NONE>":
            options[spec] = [f"Excludes {subquestion[spec]}", f"Includes {subquestion[spec]}"]
        else:
            raise ValueError(f"MAUD spec {spec}: one label carries several answers but the spec is not binary")
    return options


def _name(part: str, row: Mapping[str, str]) -> str:
    """`contract/digest`: the deal point stays out of the id, where its label skew would read as an id-level hint."""
    digest = hashlib.blake2b(f"{part}\x1f{row['id']}\x1f{row['data_type']}\x1f{row['text']}".encode(), digest_size=6).hexdigest()
    return f"{row['contract_name']}/{digest}"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    csv.field_size_limit(1 << 30)
    parts = {part: _rows(raw, part) for part in ("train", "dev", "test")}
    options = spec_options([row for rows in parts.values() for row in rows])
    # Upstream's test file holds main and abridged excerpts only; dev keeps the same make-up (no rare_answers rows).
    parts["dev"] = [row for row in parts["dev"] if row["data_type"] in ("main", "abridged")]
    if {row["data_type"] for row in parts["test"]} - {"main", "abridged"}:
        raise ValueError("MAUD_test.csv holds a data_type other than main / abridged")
    for part, split in SPLITS.items():
        for row in parts[part]:
            case_id = _name(part, row)
            asked = _ANSWER_SUFFIX.sub("", row["question"]).strip()
            if row["subquestion"] != "<NONE>" and not options[row["id"]][0].startswith("Excludes "):
                asked += f" ({row['subquestion']})"
            case, key = closed.pair(
                case_id,
                row["text"].strip(),
                [(f"Deal point: {asked}. Which answer does this clause support?", options[row["id"]], int(row["label"]))],
                group=f"{part}:{row['contract_name']}",
                split=split,
                data={"deal_point": asked, "clause": row["text_type"], "family": row["category"], "excerpt": row["data_type"]},
                band=row["category"],
                fixed=True,
            )
            yield case, {**key, "spec": row["id"], "category": row["category"]}


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics plus the label scores upstream ranks (`p0..p9`; a declined answer scores uniformly)."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    width = len(case.payload["questions"][0]["options"])
    probs = predictions[0] if predictions[0] is not None else [1.0 / width] * width
    for i in range(MOST_LABELS):
        metrics[f"p{i}"] = float(probs[i]) if i < width else 0.0
    return metrics


def average_precision(truth: np.ndarray, scores: np.ndarray) -> float:
    """sklearn `precision_recall_curve` + `pr_curves.avg_prec_from_pr` (tied scores share one threshold)."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    ranked, hits = scores[order], truth[order]
    cut = np.r_[np.where(np.diff(ranked))[0], hits.size - 1]
    tps = np.cumsum(hits, dtype=np.float64)[cut]
    fps = 1 + cut - tps
    precision = np.r_[(tps / (tps + fps))[::-1], 1.0]
    recall = np.r_[(tps / tps[-1])[::-1], 0.0]
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def binarized_aupr(labels: np.ndarray, logits: np.ndarray, label: int) -> float:
    """`MAUDPrecRecallCurve.from_results_binarized(..., auto_minority=True).auprc`."""
    scores = 2 * logits[:, label] - np.sum(logits, axis=1)
    truth = (labels == label).astype(int)
    if np.sum(truth) > len(truth) / 2:  # upstream scores the minority side of every one-vs-rest split
        truth, scores = 1 - truth, -scores
    return average_precision(truth, scores)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Mean over deal points of the mean one-vs-rest AUPR over their specs' labels (upstream `make_mean_curve`)."""
    labels: dict[str, list[int]] = defaultdict(list)
    logits: dict[str, list[list[float]]] = defaultdict(list)
    category: dict[str, str] = {}
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        key = answers[case.id]
        width = len(case.payload["questions"][0]["options"])
        labels[key["spec"]].append(int(closed.answers_of(key)[0]))
        logits[key["spec"]].append([float(record.metrics[f"p{i}"]) for i in range(width)])
        category[key["spec"].split("-")[0]] = key["category"]
    by_point: dict[str, list[float]] = defaultdict(list)
    for spec, golds in labels.items():
        y, scores = np.array(golds), np.array(logits[spec])
        if any(np.sum(y == i) in (0, len(y)) for i in range(scores.shape[1])):
            continue  # upstream raises: a spec needs every label and some other label among its items
        by_point[spec.split("-")[0]] += [binarized_aupr(y, scores, i) for i in range(scores.shape[1])]
    if not by_point:
        return {}
    point_aupr = {point: float(np.mean(values)) for point, values in by_point.items()}
    out = {"aupr": float(np.mean(list(point_aupr.values())))}
    for name in sorted(set(category.values())):
        values = [v for point, v in point_aupr.items() if category[point] == name]
        if values:
            out[f"aupr_{name.replace(' ', '_')}"] = float(np.mean(values))
    return out


BENCHMARK = closed.benchmark(
    "maud",
    read,
    area="Law and governance",
    sources=SOURCES,
    licence="CC BY 4.0",
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="TheAtticusProject/maud",
        commit=UPSTREAM_COMMIT,
        dataset_revision=DATASET_REVISION,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="src/maud/pr_curves.py::MAUDPrecRecallCurve.from_labels_and_logits",
    ),
    scorer_note=(
        "Headline is summary `aupr` (upstream pr_curves.from_labels_and_logits, key_type='experimental', reduced as "
        "evaluate_plots.make_mean_curve: one-vs-rest AUPR per spec label with score 2*p-sum(p) flipped to the minority "
        "class, averaged per deal point, then over the 92 deal points), with per-category means beside it; run `heldout` "
        "(every MAUD_test.csv row) for upstream's number. The solver's probabilities stand in for upstream's logits; a "
        "declined answer scores uniformly. A spec missing a label in the run is skipped (upstream raises). Upstream "
        "fine-tunes a classifier per spec and fixes no prompt. `correct` (tie-split accuracy) is BenchRunner's own."
    ),
)
