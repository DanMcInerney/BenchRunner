"""Fast, 100%-offline CI tests for Batch 2c auto-fetch benchmark upgrades.

Covers all 6 upgraded benchmarks:
- `tabfact`, `medcalc`, `contractnli`, `maud`, `forecastbench`, `m5`
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import re
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import conformance, dataset
from benchrunner.sets import (
    contractnli,
    forecastbench,
    m5,
    maud,
    medcalc,
    source_mode,
    tabfact,
)
from benchrunner.types import TaskKind

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ALL_UPGRADED = (
    tabfact.BENCHMARK,
    medcalc.BENCHMARK,
    contractnli.BENCHMARK,
    maud.BENCHMARK,
    forecastbench.BENCHMARK,
    m5.BENCHMARK,
)

EXPECTED_SOURCE_COUNTS = {
    "tabfact": 1,
    "medcalc": 2,
    "contractnli": 1,
    "maud": 3,
    "forecastbench": 12,
    "m5": 1,
}


def _pin_local_sources(bench: br.Benchmark, raw_dir: Path) -> br.Benchmark:
    """Re-pin `bench.sources` SHA-256s to synthetic local fixtures while keeping filenames and URLs intact."""
    pinned = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=pinned)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


# -- 1. Static Metadata, Source Mode & Preserved Contract Tests ---------------------------


@pytest.mark.parametrize("bench", ALL_UPGRADED, ids=lambda b: b.name)
def test_static_metadata_and_fetch_sources(bench: br.Benchmark) -> None:
    issues = conformance.check_metadata(bench)
    assert issues == [], f"{bench.name}: unexpected metadata issues: {issues}"
    assert source_mode(bench) == "fetch"
    # medcalc is free-text: upstream parses the reply's JSON answer (tests/test_upstream_fidelity_numeric.py).
    assert bench.task_kind is (TaskKind.GENERATE if bench is medcalc.BENCHMARK else TaskKind.CLOSED)
    assert len(bench.sources) == EXPECTED_SOURCE_COUNTS[bench.name]
    for src in bench.sources:
        assert src.url.startswith("https://"), f"{bench.name}: non-https URL {src.url!r}"
        assert _SHA256_RE.fullmatch(src.sha256), f"{bench.name}: invalid sha256 {src.sha256!r}"
        assert not src.gated


def test_preserved_contracts_scales_summaries_and_baselines() -> None:
    assert tabfact.BENCHMARK.area == "Software and digital systems"
    assert tabfact.BENCHMARK.metric == "correct"
    assert tabfact.BENCHMARK.scale.pass_value == pytest.approx(1.0)
    assert [s.file for s in tabfact.BENCHMARK.sources] == ["Table-Fact-Checking.zip"]

    assert medcalc.BENCHMARK.area == "Living systems and medicine"
    assert medcalc.BENCHMARK.metric == "correct"
    assert medcalc.BENCHMARK.heldout == pytest.approx(0.9)
    assert medcalc.BENCHMARK.scale.pass_value == pytest.approx(1.0)
    assert [s.file for s in medcalc.BENCHMARK.sources] == ["test_data.csv", "run.py"]

    assert contractnli.BENCHMARK.area == "Law and governance"
    assert contractnli.BENCHMARK.metric == "correct"
    assert contractnli.BENCHMARK.summary is contractnli.summary
    assert contractnli.BENCHMARK.scale.pass_value == pytest.approx(1.0)
    assert [s.file for s in contractnli.BENCHMARK.sources] == ["contract-nli.zip"]

    assert maud.BENCHMARK.area == "Law and governance"
    assert maud.BENCHMARK.metric == "correct"
    assert maud.BENCHMARK.summary is maud.summary
    assert maud.BENCHMARK.scale.pass_value == pytest.approx(1.0)
    assert [s.file for s in maud.BENCHMARK.sources] == [
        "MAUD_v1/MAUD_train.csv",
        "MAUD_v1/MAUD_dev.csv",
        "MAUD_v1/MAUD_test.csv",
    ]

    fb = forecastbench.BENCHMARK
    assert fb.area == "Evidence and foresight"
    assert fb.metric == "brier"
    assert fb.summary is forecastbench.summary
    assert fb.scale.ceiling == pytest.approx(0.0)
    assert fb.scale.floor == pytest.approx(0.25)
    assert fb.scale.domain_worst == pytest.approx(1.0)
    assert fb.scale.higher_is_better is False
    assert fb.scale.pass_value is None
    assert len(fb.sources) == 12
    assert sum(1 for s in fb.sources if s.file.startswith("datasets/resolution_sets/")) == 6
    assert sum(1 for s in fb.sources if s.file.startswith("datasets/question_sets/")) == 6
    # Every upstream dataset source (`DATASET_SOURCE_NAMES` at the pinned commit) is scored.
    assert set(forecastbench.SOURCES) == {"acled", "dbnomics", "fred", "serpapi", "wikipedia", "yfinance"}

    m5_b = m5.BENCHMARK
    assert m5_b.area == "Evidence and foresight"
    assert m5_b.metric == "spl"
    assert m5_b.summary is m5.summary
    assert "empirical" in m5_b.baselines
    assert m5_b.scale.ceiling == pytest.approx(0.0)
    assert m5_b.scale.floor is None
    assert math.isinf(m5_b.scale.domain_worst) and m5_b.scale.domain_worst > 0
    assert m5_b.scale.higher_is_better is False
    assert m5_b.scale.exact_ceiling is False
    assert m5_b.scale.pass_value is None
    assert [s.file for s in m5_b.sources] == ["m5_1d.parquet"]


def test_offline_fetch_transport_verifies_and_rejects_tampered_sha256(tmp_path: Path) -> None:
    payload = b"synthetic-upstream-payload-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    src = dataset.Source(
        file="nested/data.csv",
        url="https://example.test/data.csv",
        sha256=digest,
    )
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=payload))
    fetched = dataset.fetch(src, tmp_path / "raw", transport=transport)
    assert fetched == tmp_path / "raw" / "nested" / "data.csv"
    assert fetched.read_bytes() == payload

    bad_src = src.model_copy(update={"sha256": "0" * 64})
    bad_transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=b"tampered"))
    with pytest.raises(ValueError, match="not the pinned"):
        dataset.fetch(bad_src, tmp_path / "raw_bad", transport=bad_transport)
    assert not (tmp_path / "raw_bad" / "nested" / "data.csv").exists()


# -- 2. Schema-Accurate Synthetic Ingest & Full E2E Conformance Tests ---------------------


def test_tabfact_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "tabfact" / "raw"
    raw.mkdir(parents=True)
    zip_path = raw / "Table-Fact-Checking.zip"
    root_prefix = tabfact.ROOT

    val_tables = [f"1-val-{i}.html.csv" for i in range(4)]
    test_tables = [f"2-test-{i}.html.csv" for i in range(4)]
    examples: dict[str, dict[str, Any]] = {"val": {}, "test": {}}

    with zipfile.ZipFile(zip_path, "w") as zf:
        for source, tables in (("val", val_tables), ("test", test_tables)):
            for idx, table in enumerate(tables, start=0 if source == "val" else 10):
                csv_body = f"team#wins#losses\nclub_{idx}#{10 + idx}#{5 - (idx % 3)}\nclub_{idx}_b#{8 + idx}#{7}\n"
                zf.writestr(root_prefix + f"data/all_csv/{table}", csv_body)
                statements = [
                    f"club_{idx} win {10 + idx} game .",
                    f"club_{idx} win more game than club_{idx}_b .",
                    f"club_{idx} win 99 game .",
                    f"club_{idx}_b win more game than club_{idx} .",
                ]
                examples[source][table] = [statements, [1, 1, 0, 0], f"standings table {idx}"]
            zf.writestr(root_prefix + f"tokenized_data/{source}_examples.json", json.dumps(examples[source]))
        subsets = {
            "dev": ("val", val_tables),
            "test": ("test", test_tables),
            "simple_test": ("test", test_tables[:2]),
            "complex_test": ("test", test_tables[2:]),
            "small_test": ("test", test_tables[1:3]),
        }
        for name, (source, tables) in subsets.items():
            zf.writestr(root_prefix + f"data/{'val' if name == 'dev' else name}_id.json", json.dumps(tables))
            tsv = "".join(
                f"{table}\t1\tteam\trow 1 is : team is club .\t{statement}\t{label}\n"
                for table in tables
                for statement, label in zip(*examples[source][table][:2], strict=True)
            )
            zf.writestr(root_prefix + tabfact.TSV.format(name), tsv)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(tabfact.BENCHMARK, tmp_path)

    bench = _pin_local_sources(tabfact.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    # Upstream's TSV loader skips each file's first line: dev and test each lose one statement.
    assert manifest.cases == 30
    assert manifest.splits == {"dev": 15, "heldout": 15}

    dev_groups = {c.group for c in dataset.cases(tmp_path / "tabfact", split="dev")}
    held_groups = {c.group for c in dataset.cases(tmp_path / "tabfact", split="heldout")}
    assert dev_groups == set(val_tables)
    assert held_groups == set(test_tables)

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_medcalc_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "medcalc" / "raw"
    cols = [
        "Row Number",
        "Calculator ID",
        "Calculator Name",
        "Category",
        "Output Type",
        "Note ID",
        "Note Type",
        "Patient Note",
        "Question",
        "Relevant Entities",
        "Ground Truth Answer",
        "Lower Limit",
        "Upper Limit",
        "Ground Truth Explanation",
    ]
    # One synthetic row per upstream answer type: decimal (2), integer (4), date (13) and weeks/days (69).
    kinds = [
        ("2", "decimal", "lab test", lambda i: (f"{50 + i}.25", f"{(50 + i) * 0.95:.2f}", f"{(50 + i) * 1.05:.2f}")),
        ("4", "integer", "risk", lambda i: (str(i % 6),) * 3),
        ("13", "date", "date", lambda i: (f"0{1 + i % 9}/1{i % 9}/2021",) * 3),
        ("69", "date", "date", lambda i: (f"('{10 + i} weeks', '{i % 7} days')",) * 3),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(32):
        calid, output, category, values = kinds[i % 4]
        gt, lower, upper = values(i)
        rows.append(
            {
                "Row Number": str(i + 1),
                "Calculator ID": calid,
                "Calculator Name": f"Calculator {calid}",
                "Category": category,
                "Output Type": output,
                "Note ID": f"note-{i // 2}",
                "Note Type": "synthetic",
                "Patient Note": f"Synthetic patient {i} with findings.\n",
                "Question": f"What is the value for calculator {calid}?",
                "Relevant Entities": "{}",
                "Ground Truth Answer": gt,
                "Lower Limit": lower,
                "Upper Limit": upper,
                "Ground Truth Explanation": "synthetic",
            }
        )
    _write_csv(raw / "test_data.csv", cols, rows)
    # Stand-in for upstream's run.py (fetched at ingest): the prompt comes from its zero_shot, not from our code.
    (raw / "run.py").write_text(
        "import tqdm\n\n"
        "def zero_shot(note, question):\n"
        "    system_msg = 'SYSTEM stand-in.'\n"
        "    user_temp = f'NOTE:\\n{note}\\nTASK: {question}\\nJSON {{\"answer\": str(...)}}:'\n"
        "    return system_msg, user_temp\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(medcalc.BENCHMARK, tmp_path)

    bench = _pin_local_sources(medcalc.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 32  # date and weeks/days rows are cases too
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    all_cases = dataset.cases(tmp_path / "medcalc", split=None)
    key = dataset.key(tmp_path / "medcalc")
    by_id = {f"note-{r['Row Number']}": r for r in rows}
    for case in all_cases:
        row = by_id[case.id]
        assert case.payload["prompt"] == (
            f"SYSTEM stand-in.\n\nNOTE:\n{row['Patient Note']}\nTASK: {row['Question']}\nJSON {{\"answer\": str(...)}}:"
        )
        assert case.group == row["Note ID"]
        assert set(case.payload) == {"prompt", "data"}  # gold, limits and explanation stay in the key / out
        assert key[case.id]["ground_truth"] == row["Ground Truth Answer"]

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    # A calculator id outside upstream's lists has no upstream verdict: ingest refuses it.
    _write_csv(raw / "test_data.csv", cols, [{**rows[0], "Calculator ID": "999"}])
    with pytest.raises(ValueError, match="calculator 999"):
        list(medcalc.read(raw))


def test_contractnli_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "contractnli" / "raw"
    raw.mkdir(parents=True)
    zip_path = raw / "contract-nli.zip"
    labels = {
        "nda-1": {"hypothesis": "Receiving Party shall not disclose Confidential Information to third parties."},
        "nda-2": {"hypothesis": "Receiving Party may share Confidential Information with its affiliates."},
    }
    choices = ("Entailment", "Contradiction", "NotMentioned")

    def _make_part(part_name: str, count: int, start_id: int) -> dict[str, Any]:
        docs = []
        for idx in range(count):
            doc_id = start_id + idx
            text = (
                f"Non-Disclosure Agreement #{doc_id} ({part_name}). "
                f"Section 1: Confidential Information belongs exclusively to Disclosing Party {doc_id}. "
                f"Section 2: Restrictions apply for {2 + idx} years."
            )
            annotations = {
                claim: {"choice": choices[(doc_id + c_idx) % 3], "spans": [0]}
                for c_idx, claim in enumerate(labels)
            }
            docs.append(
                {
                    "id": doc_id,
                    "text": text,
                    "spans": [[0, 45], [46, len(text)]],
                    "annotation_sets": [{"annotations": annotations}],
                }
            )
        return {"documents": docs, "labels": labels}

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("contract-nli/train.json", json.dumps(_make_part("train", 8, 1)))
        zf.writestr("contract-nli/dev.json", json.dumps(_make_part("dev", 2, 100)))
        zf.writestr("contract-nli/test.json", json.dumps(_make_part("test", 2, 200)))

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(contractnli.BENCHMARK, tmp_path)

    bench = _pin_local_sources(contractnli.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    # Upstream evaluates the official test split (heldout); the official dev split is dev; train is not used.
    assert manifest.cases == 8
    assert manifest.splits == {"dev": 4, "heldout": 4}
    assert all(c.id.startswith("dev-") for c in dataset.cases(tmp_path / "contractnli", split="dev"))
    assert all(c.id.startswith("test-") for c in dataset.cases(tmp_path / "contractnli", split="heldout"))

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_maud_synthetic_ingest_platinum_overlay_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "maud" / "raw"
    cols = [
        "data_type",
        "contract_name",
        "text",
        "answer",
        "label",
        "question",
        "subquestion",
        "text_type",
        "id",
        "category",
    ]
    # Two specs: a yes/no deal point and a binarised multi-label one ("10-k": label 1 = the answer includes the item).
    rows_by_part: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for part in rows_by_part:
        for idx in range(6):
            cname = f"contract_{part}_{idx}"
            for data_type in ("main", "abridged"):
                yes = (idx + (data_type == "abridged")) % 2 == 0
                rows_by_part[part].append(
                    {
                        "data_type": data_type,
                        "contract_name": cname,
                        "text": f"Section 5.3 of {cname} ({data_type}): notice of Acquisition Proposals ({idx}).",
                        "answer": "Yes" if yes else "No",
                        "label": "1" if yes else "0",
                        "question": "Acquisition Proposal required to be publicly disclosed-Answer (Y/N)",
                        "subquestion": "<NONE>",
                        "text_type": "no_shop",
                        "id": "105",
                        "category": "Deal Protection and Related Provisions",
                    }
                )
                rows_by_part[part].append(
                    {
                        "data_type": data_type,
                        "contract_name": cname,
                        "text": f"Section 3.1 of {cname} ({data_type}): fundamental representations ({idx}).",
                        "answer": "Authority, Approval" if yes else f"Tax {idx}",
                        "label": "1" if yes else "0",
                        "question": "Accuracy of Fundamental Target R&Ws-Types of R&Ws",
                        "subquestion": "Approval",
                        "text_type": "fundamental",
                        "id": "10-0",
                        "category": "Conditions to Closing",
                    }
                )
        if part == "dev":
            rows_by_part[part].append({**rows_by_part[part][0], "data_type": "rare_answers", "contract_name": "<RARE_ANSWERS>"})

    for part, part_rows in rows_by_part.items():
        _write_csv(raw / "MAUD_v1" / f"MAUD_{part}.csv", cols, part_rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(maud.BENCHMARK, tmp_path)

    bench = _pin_local_sources(maud.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    # Every main and abridged row of MAUD_dev / MAUD_test is a case (rare_answers rows are not); train is not.
    assert manifest.splits == {"dev": 24, "heldout": 24}

    raw_cases = {c.id: c for c in dataset.cases(tmp_path / "maud", split=None)}
    assert all("-Answer" not in c.payload["questions"][0]["prompt"] for c in raw_cases.values())
    binary = [c for c in raw_cases.values() if c.payload["data"]["clause"] == "fundamental"]
    assert {tuple(c.payload["questions"][0]["options"]) for c in binary} == {("Excludes Approval", "Includes Approval")}
    assert maud._name("dev", rows_by_part["dev"][0]) in raw_cases

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_forecastbench_synthetic_ingest_causal_split_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "forecastbench" / "raw"
    due_dates = ("2026-09-13", "2026-09-27", "2026-10-11", "2026-10-25", "2026-11-08", "2026-11-22")
    valid_sources = ("acled", "dbnomics", "fred", "serpapi", "wikipedia", "yfinance")

    for d_idx, due_str in enumerate(due_dates):
        due = date.fromisoformat(due_str)
        settle_7 = (due + timedelta(days=7)).isoformat()
        settle_21 = (due + timedelta(days=21)).isoformat()
        q_file = f"{due_str}-llm.json"
        questions: list[dict[str, Any]] = []
        resolutions: list[dict[str, Any]] = []

        for s_idx, src_name in enumerate((*valid_sources, "manifold")):
            qid = f"series-{src_name}-{d_idx}"
            questions.append(
                {
                    "id": qid,
                    "source": src_name,
                    "question": f"Will {src_name} indicator {d_idx} exceed baseline on {{resolution_date}} (due {{forecast_due_date}})?",
                    "resolution_criteria": f"Resolves Yes if value on {{resolution_date}} exceeds frozen value for {src_name}.",
                    "background": f"Historical trend for {src_name} series {d_idx}.",
                    "market_info_open_datetime": None,
                    "market_info_close_datetime": None,
                    "market_info_resolution_criteria": None,
                    "url": f"https://example.test/{src_name}/{d_idx}",
                    "freeze_datetime": f"{due_str}T00:00:00+00:00",
                    "freeze_datetime_value": str(100 + 10 * s_idx + d_idx),
                    "freeze_datetime_value_explanation": f"Latest official reading for {src_name}",
                    "source_intro": f"Data series from {src_name}.",
                    "resolution_dates": [settle_7, settle_21],
                }
            )
            for r_idx, r_date in enumerate((settle_7, settle_21)):
                resolutions.append(
                    {
                        "id": qid,
                        "source": src_name,
                        "direction": None,
                        "resolution_date": r_date,
                        "resolved_to": float((d_idx + s_idx + r_idx) % 2),
                        "resolved": True,
                    }
                )

        res_path = raw / "datasets" / "resolution_sets" / f"{due_str}_resolution_set.json"
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(
            json.dumps({"forecast_due_date": due_str, "question_set": q_file, "resolutions": resolutions}),
            encoding="utf-8",
        )
        q_path = raw / "datasets" / "question_sets" / q_file
        q_path.parent.mkdir(parents=True, exist_ok=True)
        q_path.write_text(
            json.dumps({"forecast_due_date": due_str, "question_set": q_file, "questions": questions}),
            encoding="utf-8",
        )

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(forecastbench.BENCHMARK, tmp_path)

    bench = _pin_local_sources(forecastbench.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    dev = dataset.cases(tmp_path / "forecastbench", split="dev")
    held = dataset.cases(tmp_path / "forecastbench", split="heldout")
    assert max(c.payload["data"]["settled"] for c in dev) < min(c.payload["data"]["due"] for c in held)
    # Market questions are not part of the dataset leaderboard column.
    assert {c.payload["data"]["source"] for c in [*dev, *held]} == set(valid_sources)

    # Verify binary Brier grading exact values (0.0 perfect, 0.25 uniform, 1.0 wrong).
    answers = dataset.key(tmp_path / "forecastbench")
    sample = dev[0]
    gold_idx = answers[sample.id]["answers"][0]
    perfect = [1.0, 0.0] if gold_idx == 0 else [0.0, 1.0]
    wrong = [0.0, 1.0] if gold_idx == 0 else [1.0, 0.0]
    assert forecastbench.grade(sample, {"probs": [perfect]}, answers[sample.id])["brier"] == pytest.approx(0.0)
    assert forecastbench.grade(sample, {"probs": [[0.5, 0.5]]}, answers[sample.id])["brier"] == pytest.approx(0.25)
    assert forecastbench.grade(sample, {"probs": [wrong]}, answers[sample.id])["brier"] == pytest.approx(1.0)

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_m5_synthetic_ingest_empirical_baseline_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "m5" / "raw"
    cats = ("FOODS", "HOBBIES", "HOUSEHOLD")
    states = ("CA", "TX", "WI")
    n_days = 420
    rows: list[dict[str, Any]] = []

    for idx in range(12):
        cat = cats[idx % len(cats)]
        state = states[(idx // len(cats)) % len(states)]
        base = 2.0 + (idx % 4)
        # Mildly varying daily demand with predictable 28-day block total so empirical baseline beats uniform.
        target = [float(max(0, round(base + ((d + idx) % 5) * 0.5))) for d in range(n_days)]
        sell_price = [round(2.5 + 0.25 * (idx % 5), 2)] * n_days
        snap_zero = [0] * n_days
        snap_one = [1 if d % 14 == 0 else 0 for d in range(n_days)]
        events = [1 if d % 30 == 0 else 0 for d in range(n_days)]
        rows.append(
            {
                "id": f"{cat}_1_{idx:03d}_{state}_1",
                "timestamp": [f"2015-01-{(d % 28) + 1:02d}" for d in range(n_days)],
                "target": target,
                "sell_price": sell_price,
                "snap_CA": snap_one if state == "CA" else snap_zero,
                "snap_TX": snap_one if state == "TX" else snap_zero,
                "snap_WI": snap_one if state == "WI" else snap_zero,
                "event_Cultural": events,
                "event_National": snap_zero,
                "event_Religious": snap_zero,
                "event_Sporting": snap_zero,
                "item_id": f"{cat}_1_{idx:03d}",
                "dept_id": f"{cat}_1",
                "cat_id": cat,
                "store_id": f"{state}_1",
                "state_id": state,
            }
        )

    _write_parquet(raw / "m5_1d.parquet", rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(m5.BENCHMARK, tmp_path)

    bench = _pin_local_sources(m5.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 12
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    # Verify empirical baseline runs end-to-end and produces finite non-negative SPL.
    out_emp = tmp_path / "m5_emp"
    br.run_portfolio([br.Selection(bench, tmp_path / "m5", out_emp, split="dev", baseline="empirical")], None, workers=1)
    scored = br.judged(bench, tmp_path / "m5", out_emp)
    assert scored.complete and scored.cases == manifest.splits["dev"]
    assert scored.metrics["spl"].mean >= 0.0
