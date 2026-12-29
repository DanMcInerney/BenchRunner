"""TabFact: structured tabular fact-checking over Wikipedia relational tables.

Upstream: Chen et al. 2020, `wenhuchen/Table-Fact-Checking` @ `2ab782ba42b5808076ac91fec846473aa5315a79` (CC BY 4.0 /
MIT). Statements are upstream's released evaluation text (`tokenized_data/{val,test}_examples.json`: lower-cased,
lemmatised), tables are `data/all_csv`. Evaluator of record: the Table-BERT baseline's `code/run_BERT.py::evaluate`:
`np.argmax` over the (refuted, entailed) logits (a tie is refuted) and `compute_metrics` -> `acc_and_f1` on each
evaluation file `processed_datasets/tsv_data_horizontal/{dev,test,simple_test,complex_test,small_test}.tsv`; the
README leaderboard reports Val / Test / Test_simple / Test_complex / Test_small accuracy.

Quirk reproduced: `QqpProcessor._create_examples` skips line 0 of every TSV as if it were a header, but the files have
no header, so each set loses its first statement (test 12,778 of 12,779; simple 4,170; complex 8,607; small 1,997; dev
12,791). A statement no set counts is not a case. Official val tables are `dev`, official test tables `heldout`.
Housed in `"Software and digital systems"` to preserve `@balanced24`'s 12x2 equal-area portfolio.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import closed, score
from ..dataset import Case, Source, rank
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "2ab782ba42b5808076ac91fec846473aa5315a79"
SOURCES = (
    Source(
        file="Table-Fact-Checking.zip",
        url=f"https://github.com/wenhuchen/Table-Fact-Checking/archive/{COMMIT}.zip",
        sha256="fa6fd8d612fb447997d13a776dd3a32b31e32c6bd2226ec72dcc87978d4385b5",
    ),
)
ROOT = f"Table-Fact-Checking-{COMMIT}/"
TSV = "processed_datasets/tsv_data_horizontal/{}.tsv"
# Upstream evaluation sets: (examples file, table-id file); upstream's label order is ["0" refuted, "1" entailed].
SETS = {
    "dev": ("val", "val"),
    "test": ("test", "test"),
    "simple_test": ("test", "simple_test"),
    "complex_test": ("test", "complex_test"),
    "small_test": ("test", "small_test"),
}
OPTIONS = ["Refuted", "Entailed"]


def _tsv_lines(archive: zipfile.ZipFile, name: str) -> list[list[str]]:
    """`DataProcessor._read_tsv`: csv.reader with tab delimiter and quotechar=None."""
    text = archive.read(ROOT + TSV.format(name)).decode("utf-8")
    return list(csv.reader(io.StringIO(text, newline=""), delimiter="\t", quotechar=None))


def counted_sets(archive: zipfile.ZipFile, examples: Mapping[str, Mapping[str, Any]]) -> dict[tuple[str, str, int], list[str]]:
    """(examples file, table, statement index) -> the upstream evaluation sets that count it."""
    counted: dict[tuple[str, str, int], list[str]] = {}
    for name, (source, ids) in SETS.items():
        tables = json.loads(archive.read(ROOT + f"data/{ids}_id.json"))
        lines = _tsv_lines(archive, name)
        if len(lines) != sum(len(examples[source][table][0]) for table in tables):
            raise ValueError(f"TabFact {name}.tsv does not hold exactly the statements of data/{ids}_id.json")
        skipped = (lines[0][0], 0)  # `_create_examples` drops line 0 as a header; the file has none
        if int(lines[0][5]) != examples[source][skipped[0]][1][0]:
            raise ValueError(f"TabFact {name}.tsv line 0 is not the first statement of {skipped[0]}")
        for table in tables:
            for k in range(len(examples[source][table][0])):
                if (table, k) != skipped:
                    counted.setdefault((source, table, k), []).append(name)
    return counted


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    with zipfile.ZipFile(raw / "Table-Fact-Checking.zip") as archive:
        examples = {source: json.loads(archive.read(ROOT + f"tokenized_data/{source}_examples.json")) for source in ("val", "test")}
        counted = counted_sets(archive, examples)
        for (source, table, k), sets in sorted(counted.items()):
            statements, labels, caption = examples[source][table]
            statement, label = statements[k], int(labels[k])
            if label not in (0, 1):
                raise ValueError(f"TabFact {table}#{k}: label {label!r} is neither 0 nor 1")
            lines = archive.read(ROOT + "data/all_csv/" + table).decode("utf-8").splitlines()
            header, *body = [line.split("#") for line in lines if line.strip()]
            rendered = "\n".join(" | ".join(cells) for cells in (header, *body))
            case, key = closed.pair(
                f"{table}/{rank(f'{k}:{statement}', 'name'):016x}",
                f"Table: {caption}\n\n{rendered}",
                [(f'Is this statement entailed or refuted by the table? "{statement}"', OPTIONS, label)],
                group=table,
                split="dev" if source == "val" else "heldout",
                data={"caption": caption, "header": header, "rows": body, "statement": statement},
                band=f"{source}: {OPTIONS[label].lower()}",
                fixed=True,
            )
            yield case, {**key, "sets": sets}


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics; `correct` is upstream's `np.argmax` (a tie is refuted) == gold."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    # argmax over the solver's own (validated) values: normalising first could merge two adjacent floats into a tie.
    predicted = int(np.argmax([float(x) for x in output["probs"][0]])) if predictions[0] is not None else None
    metrics["correct"] = float(predicted == closed.answers_of(answer)[0])
    metrics["predicted_entailed"] = float(predicted == 1)
    return metrics


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`compute_metrics("qqp")` = `acc_and_f1` per upstream evaluation set (f1: sklearn binary f1, entailed positive)."""
    tallies: dict[str, list[tuple[int, float, float]]] = {}
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        gold = int(closed.answers_of(answers[case.id])[0])
        for name in answers[case.id]["sets"]:
            tallies.setdefault(name, []).append((gold, float(record.metrics["correct"]), float(record.metrics["predicted_entailed"])))
    out: dict[str, float] = {}
    for name in SETS:
        rows = tallies.get(name)
        if not rows:
            continue
        acc = sum(hit for _, hit, _ in rows) / len(rows)
        tp = sum(1 for gold, _, pos in rows if gold == 1 and pos == 1.0)
        denominator = sum(gold == 1 for gold, _, _ in rows) + sum(pos == 1.0 for _, _, pos in rows)
        f1 = 2.0 * tp / denominator if denominator else 0.0  # sklearn's zero_division="warn" returns 0.0
        out |= {f"{name}.acc": acc, f"{name}.f1": f1, f"{name}.acc_and_f1": (acc + f1) / 2}
    return out


BENCHMARK = closed.benchmark(
    "tabfact",
    read,
    area="Software and digital systems",
    sources=SOURCES,
    licence="CC BY 4.0 / MIT",
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="wenhuchen/Table-Fact-Checking",
        commit=COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=COMMIT,
        scorer_symbol="code/run_BERT.py::evaluate",
    ),
    scorer_note=(
        "Headline is summary `test.acc` (upstream run_BERT.py evaluate -> compute_metrics acc on test.tsv, run "
        "`heldout`), with `simple_test` / `complex_test` / `small_test` and, on `dev`, `dev` accuracy, f1 and acc_and_f1. "
        "`correct` is upstream's np.argmax over (Refuted, Entailed): a tie is Refuted. Each TSV's first statement is not "
        "counted, as upstream's loader skips it as a header; statements no set counts are not cases. Upstream's "
        "Table-BERT input (horizontal-scan table template, masked statement) is model preprocessing and is not "
        "reproduced: the table is shown as rows and the statement is upstream's released tokenized text."
    ),
)
