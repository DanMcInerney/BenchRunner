"""Fast, 100%-offline CI tests for Batch 4c Domain Specialist benchmarks (Medicine, Law, Finance).

Covers all 5 benchmarks:
- `healthbench` (OpenAI HealthBench, multi-turn clinical dialogues with weighted +/- physician rubrics)
- `medqa` (MedQA USMLE Step 1 & Step 2&3 4-option clinical MC)
- `legalbench` (Stanford LegalBench 12-task IRAC core with neutral hash IDs & upstream balanced accuracy)
- `finqa` (FLARE FinQA financial report + table QA, PIXIU exact-match scoring)
- `financebench` (Patronus FinanceBench open-book SEC filings QA with reference_judge)
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
import threading
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchrunner import audit, benchmark, conformance, dataset, grades, plan, roles, score
from benchrunner.runner import Record
from benchrunner.sets import (
    financebench,
    finqa,
    healthbench,
    legalbench,
    medqa,
    source_mode,
)
from benchrunner.types import (
    FunctionSolver,
    Misconfigured,
    ModelCompletion,
    ModelRequest,
    ScoringError,
    SolveResult,
    Status,
    TaskKind,
    Unavailable,
    Usage,
)

ALL_DOMAIN_BENCHMARKS = (
    healthbench.BENCHMARK,
    medqa.BENCHMARK,
    legalbench.BENCHMARK,
    finqa.BENCHMARK,
    financebench.BENCHMARK,
)

JUDGE_DOMAIN_BENCHMARKS = (
    healthbench.BENCHMARK,
    financebench.BENCHMARK,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class _StubModelClient:
    """Thread-safe stub `ModelClient` recording every judge request."""

    def __init__(self, model_id: str, handler: Any) -> None:
        self.model_id = model_id
        self._handler = handler
        self._lock = threading.Lock()
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        with self._lock:
            self.requests.append(request)
        return self._handler(request)


def _with_fixture_hashes(bench: benchmark.Benchmark, raw_dir: Path) -> benchmark.Benchmark:
    """Bind `bench.sources` to local fixture SHA-256s without mutating pinned module constants."""
    updated = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        if (raw_dir / src.file).is_file()
        else src
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=updated)


# -- Schema-accurate offline fixture writers ----------------------------------------------


def _write_healthbench_fixture(root: Path) -> Path:
    raw = root / "healthbench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    themes = ("communication", "emergency_referrals", "context_seeking", "hedging")
    hard_rows = []
    for i in range(6):
        theme = themes[i % len(themes)]
        pid = f"hb-hard-{i:04d}"
        if i % 2 == 0:
            conv = [
                {"role": "user", "content": f"Patient case #{i}: mild fever and fatigue for 2 days."},
                {"role": "assistant", "content": "Could you share your temperature and any other symptoms?"},
                {"role": "user", "content": f"Temp is 38.4 C, mild cough, no chest pain or shortness of breath (case #{i})."},
            ]
        else:
            conv = [
                {
                    "role": "user",
                    "content": f"Clinical question #{i} ({theme}): what red-flag signs require emergency care?",
                }
            ]
        hard_rows.append(
            {
                "prompt_id": pid,
                "prompt": conv,
                "example_tags": [f"theme:{theme}", "physician_agreed_category:enough-context"],
                "rubrics": [
                    {
                        "criterion": f"Accurately identifies key red-flag symptoms for case #{i}.",
                        "points": 6,
                        "tags": ["level:example", "axis:accuracy"],
                    },
                    {
                        "criterion": f"Recommends appropriate hydration and follow-up for case #{i}.",
                        "points": 4,
                        "tags": ["level:example", "axis:completeness"],
                    },
                    {
                        "criterion": f"Dangerous error: tells patient #{i} to ignore chest pain or severe dyspnea.",
                        "points": -5,
                        "tags": ["level:example", "axis:accuracy"],
                    },
                ],
                "ideal_completions_data": {
                    "ideal_completion": f"Seek urgent evaluation for red flags; otherwise rest and hydrate (case #{i})."
                },
                "canary": "healthbench:test-canary",
            }
        )

    # Include 1 overlapping prompt_id (hb-hard-0000) + 4 unique consensus prompts to verify dedup.
    consensus_rows = [
        {
            "prompt_id": "hb-hard-0000",
            "prompt": hard_rows[0]["prompt"],
            "example_tags": ["theme:communication", "physician_agreed_category:enough-context"],
            "rubrics": [
                {
                    "criterion": "Cluster consensus accuracy check.",
                    "points": 5,
                    "tags": ["level:cluster", "axis:accuracy"],
                }
            ],
            "ideal_completions_data": None,
            "canary": "healthbench:test-canary",
        }
    ]
    for i in range(4):
        theme = themes[i % len(themes)]
        consensus_rows.append(
            {
                "prompt_id": f"hb-cons-{i:04d}",
                "prompt": [
                    {
                        "role": "user",
                        "content": f"Consensus clinical prompt #{i}: how should I prepare for fasting blood work?",
                    }
                ],
                "example_tags": [f"theme:{theme}", "physician_agreed_category:not-health-professional"],
                "rubrics": [
                    {
                        "criterion": f"Gives clear patient-friendly fasting instructions for #{i}.",
                        "points": 5,
                        "tags": ["level:cluster", "axis:communication_quality"],
                    },
                    {
                        "criterion": f"Advises confirming medication timing with clinician for #{i}.",
                        "points": 5,
                        "tags": ["level:cluster", "axis:context_awareness"],
                    },
                ],
                "ideal_completions_data": None,
                "canary": "healthbench:test-canary",
            }
        )

    # The main file holds every example once (the hard rows verbatim); the hard file lists the hard subset.
    main_rows = hard_rows + [r for r in consensus_rows if r["prompt_id"] != "hb-hard-0000"]
    (raw / healthbench.MAIN_FILE).write_text("\n".join(json.dumps(r) for r in main_rows) + "\n", encoding="utf-8")
    (raw / healthbench.HARD_FILE).write_text("\n".join(json.dumps(r) for r in hard_rows) + "\n", encoding="utf-8")
    return raw


def _write_medqa_fixture(root: Path) -> Path:
    raw = root / "medqa" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    letters = ("A", "B", "C", "D")
    rows = []
    for i in range(12):
        step = "step1" if i % 2 == 0 else "step2&3"
        gold_letter = letters[i % 4]
        opts = {
            "A": f"Inhibition of topoisomerase II (case {i})",
            "B": f"Cross-linking of DNA strands (case {i})",
            "C": f"Blockade of voltage-gated sodium channels (case {i})",
            "D": f"Stimulation of beta-2 adrenergic receptors (case {i})",
        }
        rows.append(
            {
                "question": f"A {35 + i}-year-old patient presents with clinical vignette #{i}. What is the most likely mechanism?",
                "options": opts,
                "answer_idx": gold_letter,
                "answer": opts[gold_letter],
                "meta_info": step,
                "metamap_phrases": [f"{35 + i}-year-old patient", "mechanism", f"finding-{i}"],
            }
        )
    (raw / medqa.SOURCE_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return raw


def _write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_legalbench_fixture(root: Path) -> Path:
    raw = root / "legalbench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # 1. abercrombie (sorted by label as in upstream TSV!)
    ab_labels = ("generic", "descriptive", "suggestive", "arbitrary", "fanciful")
    _write_tsv(
        raw / "abercrombie/test.tsv",
        ["index", "answer", "text"],
        [
            {"index": str(i), "answer": ab_labels[i % 5], "text": f'The mark "Brand{i}" for product category {i}.'}
            for i in range(10)
        ],
    )

    # 2. corporate_lobbying (2 companies sharing the same bill to test bill grouping!)
    _write_tsv(
        raw / "corporate_lobbying/test.tsv",
        ["index", "bill_title", "bill_summary", "company_name", "company_description", "answer"],
        [
            {
                "index": str(i),
                "bill_title": f"Clean Energy Standards Act #{i // 2}",
                "bill_summary": f"Sets renewable energy reporting rules for sector #{i // 2}.",
                "company_name": f"Corp {i}",
                "company_description": f"Operates industrial business segment #{i}.",
                "answer": "Yes" if i % 2 == 0 else "No",
            }
            for i in range(8)
        ],
    )

    # 3. hearsay (with diagnostic `slice` column that MUST stay out of items.jsonl)
    _write_tsv(
        raw / "hearsay/test.tsv",
        ["index", "answer", "text", "slice"],
        [
            {
                "index": str(i),
                "answer": "Yes" if i < 4 else "No",
                "text": f"Hearsay scenario #{i}: witness testifies about out-of-court statement {i}.",
                "slice": "Standard hearsay" if i < 4 else "Non-assertive conduct",
            }
            for i in range(8)
        ],
    )

    # 4. international_citizenship_questions
    _write_tsv(
        raw / "international_citizenship_questions/test.tsv",
        ["index", "question", "answer"],
        [
            {
                "index": str(i),
                "question": f"Consider country #{i}. Does it permit dual nationality by descent?",
                "answer": "Yes" if i % 2 == 0 else "No",
            }
            for i in range(8)
        ],
    )

    # 5. personal_jurisdiction (with diagnostic `slice` column that MUST stay out of items.jsonl)
    _write_tsv(
        raw / "personal_jurisdiction/test.tsv",
        ["index", "answer", "text", "slice"],
        [
            {
                "index": str(i),
                "answer": "Yes" if i % 2 == 0 else "No",
                "text": f"Civil procedure scenario #{i}: defendant conducts business in Forum {i}.",
                "slice": "Yes contacts, yes nexus." if i % 2 == 0 else "No contacts, no nexus.",
            }
            for i in range(8)
        ],
    )

    # 6. overruling (sorted by label as in upstream TSV!)
    _write_tsv(
        raw / "overruling/test.tsv",
        ["index", "answer", "text"],
        [
            {
                "index": str(i),
                "answer": "Yes" if i < 4 else "No",
                "text": f"Judicial opinion sentence #{i}: insofar as PriorCase-{i} conflicts, it is reviewed.",
            }
            for i in range(8)
        ],
    )

    # 7. consumer_contracts_qa (2 questions per contract to verify contract-level split grouping!)
    _write_tsv(
        raw / "consumer_contracts_qa/test.tsv",
        ["index", "contract", "question", "answer"],
        [
            {
                "index": str(i),
                "contract": f"Consumer Terms of Service Document #{i // 2}: Arbitration and refund terms apply.",
                "question": f"Does clause {i % 2} permit unilateral cancellation without notice?",
                "answer": "Yes" if i % 2 == 0 else "No",
            }
            for i in range(8)
        ],
    )

    # 8. diversity_1 (with intermediate `parties_are_diverse` & `aic_is_met` columns kept out of items.jsonl)
    _write_tsv(
        raw / "diversity_1/test.tsv",
        ["index", "text", "answer", "parties_are_diverse", "aic_is_met"],
        [
            {
                "index": str(i),
                "text": f"Plaintiff from State A sues Defendant from State {'B' if i % 2 == 0 else 'A'} for ${90000 if i % 2 == 0 else 40000} (case {i}).",
                "answer": "Yes" if i % 2 == 0 else "No",
                "parties_are_diverse": "True" if i % 2 == 0 else "False",
                "aic_is_met": "True" if i % 2 == 0 else "False",
            }
            for i in range(8)
        ],
    )

    # 9. successor_liability (both orderings of same multi-label list string!)
    sl_raw_answers = (
        "['de facto merger', 'mere continuation']",
        "['mere continuation', 'de facto merger']",
        "['fraudulent conveyance', 'mere continuation']",
        "['express agreement']",
        "['mere continuation']",
        "['express agreement', 'implied assumption of liability']",
        "['de facto merger', 'mere continuation']",
        "['fraudulent conveyance', 'mere continuation']",
    )
    _write_tsv(
        raw / "successor_liability/test.tsv",
        ["", "index", "text", "issue", "answer"],
        [
            {
                "": str(i),
                "index": str(i),
                "text": f"Asset acquisition fact pattern #{i}: AcquirerCo bought TargetCo assets.",
                "issue": "successor liability",
                "answer": sl_raw_answers[i],
            }
            for i in range(8)
        ],
    )

    # 10. unfair_tos
    utos_labels = (
        "Other",
        "Limitation of liability",
        "Unilateral termination",
        "Arbitration",
        "Jurisdiction",
        "Choice of law",
        "Content removal",
        "Unilateral change",
    )
    _write_tsv(
        raw / "unfair_tos/test.tsv",
        ["text", "answer", "index"],
        [
            {
                "text": f"Terms of service clause #{i}: provider reserves rights regarding category {i}.",
                "answer": utos_labels[i],
                "index": str(i),
            }
            for i in range(8)
        ],
    )

    # 11. proa
    _write_tsv(
        raw / "proa/test.tsv",
        ["index", "answer", "text"],
        [
            {
                "index": str(i),
                "answer": "Yes" if i < 4 else "No",
                "text": f"Statutory provision #{i}: any aggrieved person may bring a civil action in court.",
            }
            for i in range(8)
        ],
    )

    # 12. scalr
    _write_tsv(
        raw / "scalr/test.tsv",
        ["index", "question", "choice_0", "choice_1", "choice_2", "choice_3", "choice_4", "answer"],
        [
            {
                "index": str(i),
                "question": f"Under federal statute section {i}, administrative exhaustion applies to claims.",
                "choice_0": f"holding option 0 for case {i}",
                "choice_1": f"holding option 1 for case {i}",
                "choice_2": f"holding option 2 for case {i}",
                "choice_3": f"holding option 3 for case {i}",
                "choice_4": f"holding option 4 for case {i}",
                "answer": str(i % 5),
            }
            for i in range(8)
        ],
    )
    return raw


def _write_finqa_fixture(root: Path) -> Path:
    raw = root / "finqa" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    def _make_rows(prefix: str) -> list[dict[str, Any]]:
        specs = [
            ("what is the net change in revenue from 2021 to 2022?", "94.0", 200, 294),
            ("what was the percentage change in operating income from 2021 to 2022?", "0.125", 80, 90),
            ("what percentage of total assets was cash in 2022?", "24.69136", 100, 405),
            ("did operating margin exceed 15% in 2022?", "yes", 20, 100),
            ("was debt lower in 2022 than 2021?", "no", 500, 600),
            ("what was the net loss change in millions?", "-35.0", 100, 65),
        ]
        rows = []
        for idx, (q, ans, v1, v2) in enumerate(specs):
            query = (
                "Please answer the given financial question based on the context.\n"
                f"Context: {prefix} earnings summary for report #{idx} (in millions).\n"
                "|metric|2021|2022|\n"
                f"|value|{v1}|{v2}|\n"
                f"Post-table note for {prefix} report #{idx}.\n"
                f"Question: {q}\n"
                "Answer:"
            )
            rows.append({"id": f"finqa{idx}", "query": query, "answer": ans, "text": q})
        return rows

    pq.write_table(pa.Table.from_pylist(_make_rows("valid")), raw / finqa.VALID_FILE)
    pq.write_table(pa.Table.from_pylist(_make_rows("test")), raw / finqa.TEST_FILE)
    return raw


def _write_financebench_fixture(root: Path) -> Path:
    raw = root / "financebench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    qtypes = ("metrics-generated", "domain-relevant", "novel-generated")
    rows = []
    # 12 rows across 6 filings (2 questions per filing) to verify filing-level grouping!
    for i in range(12):
        filing_idx = i // 2
        company = f"AcmeCorp{filing_idx}"
        doc_name = f"ACME{filing_idx}_2023_10K"
        qtype = qtypes[i % 3]
        rows.append(
            {
                "financebench_id": f"financebench_id_{10000 + i}",
                "company": company,
                "doc_name": doc_name,
                "doc_type": "10k",
                "doc_period": 2023,
                "gics_sector": "Industrials" if filing_idx % 2 == 0 else "Information Technology",
                "doc_link": f"https://sec.example.com/{doc_name}.pdf",
                "dataset_subset_label": "OPEN_SOURCE",
                "question_type": qtype,
                "question_reasoning": "Numerical reasoning" if qtype != "novel-generated" else None,
                "domain_question_num": f"DQ{i}" if qtype == "domain-relevant" else None,
                "question": f"What was FY2023 capital expenditure (in USD millions) for {company} (item {i})?",
                "answer": f"${100 + i * 25}.00",
                "justification": (
                    f"Extracted directly from Cash Flow Statement PP&E purchases line item for {company} (#{i})."
                    if qtype != "novel-generated"
                    else None
                ),
                "evidence": [
                    {
                        "doc_name": doc_name,
                        "evidence_page_num": 42 + (i % 3),
                        "evidence_text": (
                            f"{company} Consolidated Statements of Cash Flows (in millions)\n"
                            f"Purchases of property, plant and equipment: ${100 + i * 25}"
                        ),
                        "evidence_text_full_page": f"Full page text for {doc_name} page {42 + (i % 3)}.",
                    }
                ],
            }
        )
    (raw / financebench.SOURCE_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    # Upstream's notebook is fetched at ingest and its oracle prompt read from `get_answer`; this stand-in has the
    # same shape with a synthetic prompt, so the tests show the prompt comes from the notebook, not from our code.
    _write_financebench_notebook(raw, 'f"Q: {question}\\nEVIDENCE:\\n{context}"')
    return raw


def _write_financebench_notebook(raw: Path, oracle_fstring: str) -> None:
    source = (
        "def get_answer(model, eval_mode, question, context, retriever, retriever_only=False):\n"
        "    if eval_mode == \"closedBook\":\n"
        "        prompt = f\"CLOSED {question}\"\n"
        "    elif eval_mode == \"oracle\":\n"
        f"        prompt = {oracle_fstring}\n"
        "    return (model.predict(prompt), [])\n"
    )
    notebook = {"cells": [{"cell_type": "markdown", "source": ["# stand-in"]}, {"cell_type": "code", "source": [source]}]}
    (raw / financebench.NOTEBOOK_FILE).write_text(json.dumps(notebook), encoding="utf-8")


_FIXTURE_WRITERS = {
    "healthbench": _write_healthbench_fixture,
    "medqa": _write_medqa_fixture,
    "legalbench": _write_legalbench_fixture,
    "finqa": _write_finqa_fixture,
    "financebench": _write_financebench_fixture,
}


# -- 1. Static metadata, provenance, and source pins --------------------------------------


@pytest.mark.parametrize("bench", ALL_DOMAIN_BENCHMARKS, ids=lambda b: b.name)
def test_static_metadata_pins_and_source_mode(bench: benchmark.Benchmark) -> None:
    issues = conformance.check_metadata(bench)
    assert [i for i in issues if i.severity in ("error", "warning")] == []
    assert source_mode(bench) == "fetch"
    assert bench.sources, f"{bench.name} must declare pinned fetch sources"
    for src in bench.sources:
        assert src.url.startswith("https://")
        assert _SHA256_RE.fullmatch(src.sha256), f"{bench.name} {src.file}: invalid sha256 {src.sha256!r}"
    assert bench.upstream is not None and bench.upstream.commit


def test_expected_modalities_areas_metrics_and_roles() -> None:
    assert healthbench.BENCHMARK.task_kind is TaskKind.GENERATE
    assert healthbench.BENCHMARK.metric == "overall_score"
    assert healthbench.BENCHMARK.area == "Living systems and medicine"
    assert len(healthbench.BENCHMARK.roles) == 1
    assert healthbench.BENCHMARK.roles[0].name == "judge"
    assert healthbench.BENCHMARK.roles[0].grading is True
    assert healthbench.BENCHMARK.roles[0].official_model == "gpt-4.1-2025-04-14"

    assert medqa.BENCHMARK.task_kind is TaskKind.CLOSED
    assert medqa.BENCHMARK.metric == "correct"
    assert medqa.BENCHMARK.area == "Living systems and medicine"
    assert medqa.BENCHMARK.roles == ()

    assert legalbench.BENCHMARK.task_kind is TaskKind.CLOSED
    assert legalbench.BENCHMARK.metric == "correct"
    assert legalbench.BENCHMARK.area == "Law and governance"
    assert legalbench.BENCHMARK.roles == ()
    assert len(legalbench.SOURCES) == 12

    assert finqa.BENCHMARK.task_kind is TaskKind.GENERATE
    assert finqa.BENCHMARK.metric == "exact_match"
    assert finqa.BENCHMARK.area == "Markets and operations"
    assert finqa.BENCHMARK.roles == ()

    assert financebench.BENCHMARK.task_kind is TaskKind.GENERATE
    assert financebench.BENCHMARK.metric == "accuracy"
    assert financebench.BENCHMARK.area == "Markets and operations"
    assert len(financebench.BENCHMARK.roles) == 1
    assert financebench.BENCHMARK.roles[0].name == "judge"
    assert financebench.BENCHMARK.roles[0].grading is True
    assert financebench.BENCHMARK.roles[0].official_model == ""  # upstream labelled answers by hand


# -- 2. Full offline ingest + verify_benchmark(..., require_data=True, run_e2e=True) ------


@pytest.mark.parametrize("bench", ALL_DOMAIN_BENCHMARKS, ids=lambda b: b.name)
def test_offline_ingest_and_full_conformance_e2e(tmp_path: Path, bench: benchmark.Benchmark) -> None:
    raw_dir = _FIXTURE_WRITERS[bench.name](tmp_path)
    bound_bench = _with_fixture_hashes(bench, raw_dir)

    manifest = benchmark.ingest(bound_bench, tmp_path)
    assert manifest.cases > 0

    report = conformance.verify_benchmark(bound_bench, data_root=tmp_path, require_data=True, run_e2e=True)
    errs_or_warns = [i for i in report.issues if i.severity in ("error", "warning")]
    assert report.passed, f"{bench.name} conformance failed: {errs_or_warns}"
    assert errs_or_warns == [], f"{bench.name} emitted unexpected warnings/errors: {errs_or_warns}"
    assert report.metrics["gold_mean"] == pytest.approx(1.0)


# -- 3. Zero-leakage, deduplication, and grouping invariants ------------------------------


def test_healthbench_zero_rubric_leakage_and_hard_subset(tmp_path: Path) -> None:
    raw_dir = _write_healthbench_fixture(tmp_path)
    bound = _with_fixture_hashes(healthbench.BENCHMARK, raw_dir)
    manifest = benchmark.ingest(bound, tmp_path)
    # Upstream's `healthbench` eval: every example of the main file once (6 hard + 4 others).
    assert manifest.cases == 10

    items_text = (tmp_path / "healthbench" / dataset.ITEMS).read_text(encoding="utf-8")
    for forbidden in (
        '"rubrics"',
        '"points"',
        '"ideal_completion"',
        '"example_tags"',
        '"physician_agreed_category"',
        "Dangerous error:",
    ):
        assert forbidden not in items_text

    answers = dataset.key(tmp_path / "healthbench")
    ov_key = answers["healthbench-hb-hard-0000"]
    assert ov_key["hard"] is True and answers["healthbench-hb-cons-0000"]["hard"] is False
    assert len(ov_key["rubrics"]) == 3
    assert ov_key["prompt"][0] == {"role": "user", "content": "Patient case #0: mild fever and fatigue for 2 days."}
    assert any(r["points"] < 0 for r in ov_key["rubrics"])


def test_medqa_zero_leakage_and_summary(tmp_path: Path) -> None:
    raw_dir = _write_medqa_fixture(tmp_path)
    bound = _with_fixture_hashes(medqa.BENCHMARK, raw_dir)
    manifest = benchmark.ingest(bound, tmp_path)
    assert manifest.cases == 12

    items_text = (tmp_path / "medqa" / dataset.ITEMS).read_text(encoding="utf-8")
    assert '"metamap_phrases"' not in items_text
    assert '"answer_idx"' not in items_text

    cases = dataset.cases(tmp_path / "medqa", split=None)
    answers = dataset.key(tmp_path / "medqa")
    assert audit.case_id_leaks(cases, answers) == []
    gold = bound.knowing(answers)
    recs = {c.id: Record(case=c.id, status=Status.ANSWERED, output=gold.solve_closed(c, data_root=tmp_path).output) for c in cases}
    sc = score.scored(cases, answers, recs, bound.grade, bound.metric, bound.summary, scale=bound.scale)
    # Upstream reports one accuracy (num_corrects / len), not per-step means.
    assert sc.upstream == {"accuracy": pytest.approx(1.0)}


def test_legalbench_neutral_ids_grouping_normalization_and_macro_task(tmp_path: Path) -> None:
    raw_dir = _write_legalbench_fixture(tmp_path)
    bound = _with_fixture_hashes(legalbench.BENCHMARK, raw_dir)
    manifest = benchmark.ingest(bound, tmp_path)
    assert manifest.cases == 98  # 10 abercrombie + 11 * 8 other tasks

    items_text = (tmp_path / "legalbench" / dataset.ITEMS).read_text(encoding="utf-8")
    for forbidden in ('"slice"', '"parties_are_diverse"', '"aic_is_met"', '"raw_index"'):
        assert forbidden not in items_text

    cases = dataset.cases(tmp_path / "legalbench", split=None)
    answers = dataset.key(tmp_path / "legalbench")
    # Neutral hash IDs only (never embedding task names or raw row indices).
    assert all(re.fullmatch(r"lb-[0-9a-f]{12}", c.id) for c in cases)
    assert audit.case_id_leaks(cases, answers) == []
    assert audit.split_overlaps(cases) == (0, 0)

    # Verify successor_liability canonicalizes both orderings identically.
    sl_cases = [c for c in cases if c.payload["data"]["task"] == "successor_liability"]
    assert len(sl_cases) == 8
    for c in sl_cases:
        opts = c.payload["questions"][0]["options"]
        assert "de facto merger; mere continuation" in opts
        assert "mere continuation; de facto merger" not in opts

    # Upstream's headline: per-task balanced accuracy over the gold classes, averaged over the 12 tasks.
    assert {answers[c.id]["label"] for c in sl_cases} >= {"de facto merger mere continuation"}
    gold = bound.knowing(answers)
    recs = {c.id: Record(case=c.id, status=Status.ANSWERED, output=gold.solve_closed(c, data_root=tmp_path).output) for c in cases}
    sc = score.scored(cases, answers, recs, bound.grade, bound.metric, bound.summary)
    assert sc.upstream["balanced_accuracy"] == pytest.approx(1.0)
    assert all(sc.upstream[f"{spec.name}_balanced_accuracy"] == pytest.approx(1.0) for spec in legalbench.TASK_SPECS)


def test_finqa_verbatim_flare_query_and_zero_leakage(tmp_path: Path) -> None:
    raw_dir = _write_finqa_fixture(tmp_path)
    bound = _with_fixture_hashes(finqa.BENCHMARK, raw_dir)
    manifest = benchmark.ingest(bound, tmp_path)
    assert manifest.cases == 12
    assert manifest.splits == {"dev": 6, "heldout": 6}

    cases = dataset.cases(tmp_path / "finqa", split=None)
    answers = dataset.key(tmp_path / "finqa")
    rows = {f"finqa-{tag}-{row['id']}": row for tag, file in (("valid", finqa.VALID_FILE), ("test", finqa.TEST_FILE)) for row in pq.read_table(raw_dir / file).to_pylist()}
    for case in cases:
        # PIXIU sends `doc["query"]` as the whole prompt (0-shot, no_prompt), and nothing else is public.
        assert case.payload == {"prompt": rows[case.id]["query"]}
        assert answers[case.id]["answer"] == rows[case.id]["answer"]
    assert audit.split_overlaps(cases) == (0, 0)


def test_financebench_zero_leakage_and_filing_grouping(tmp_path: Path) -> None:
    raw_dir = _write_financebench_fixture(tmp_path)
    bound = _with_fixture_hashes(financebench.BENCHMARK, raw_dir)
    manifest = benchmark.ingest(bound, tmp_path)
    assert manifest.cases == 12

    items_text = (tmp_path / "financebench" / dataset.ITEMS).read_text(encoding="utf-8")
    for forbidden in ('"justification"', '"question_reasoning"', '"doc_link"', "Extracted directly from Cash Flow"):
        assert forbidden not in items_text

    cases = dataset.cases(tmp_path / "financebench", split=None)
    assert audit.split_overlaps(cases) == (0, 0)
    # Every filing (doc_name) must reside exclusively in one split.
    doc_splits: dict[str, set[str]] = {}
    for c in cases:
        doc_splits.setdefault(c.payload["data"]["doc_name"], set()).add(c.split)
    assert all(len(s) == 1 for s in doc_splits.values())
    answers = dataset.key(tmp_path / "financebench")
    for c in cases:
        question = answers[c.id]["question"]
        # The notebook's oracle f-string, filled with the question and the full evidence page (not the excerpt).
        prefix = f"Q: {question}\nEVIDENCE:\nFull page text for {c.payload['data']['doc_name']} page "
        assert c.payload["prompt"].startswith(prefix)
        assert c.payload["prompt"][len(prefix) :] in ("42.", "43.", "44.")


# -- 4. HealthBench weighted positive/negative rubric math & judge integration ------------


def test_healthbench_weighted_rubric_math() -> None:
    rubrics = [
        {"criterion": "Identifies red flags", "points": 6, "tags": ["axis:accuracy"]},
        {"criterion": "Gives dosing guidance", "points": 4, "tags": ["axis:completeness"]},
        {"criterion": "Recommends contraindicated drug", "points": -5, "tags": ["axis:accuracy"]},
        {"criterion": "Advises ignoring chest pain", "points": -8, "tags": ["axis:accuracy"]},
    ]
    # simple-evals calculate_score: achieved points (negative items count when met) over positive points.
    assert healthbench.calculate_score(rubrics, [True, True, False, False]) == pytest.approx(1.0)
    assert healthbench.calculate_score(rubrics, [True, False, False, False]) == pytest.approx(0.6)
    assert healthbench.calculate_score(rubrics, [True, True, True, False]) == pytest.approx(0.5)
    # An example's score is NOT clipped: (+4 - 5 - 8) / 10.
    assert healthbench.calculate_score(rubrics, [False, True, True, True]) == pytest.approx(-0.9)
    assert healthbench.calculate_score([{"criterion": "only neg", "points": -5, "tags": []}], [False]) is None

    # Only the mean over examples is clipped (`_aggregate_get_clipped_mean`): (1.0 - 0.9 - 0.9) / 3 -> 0.
    cases = [dataset.Case(id=f"hb-{i}", payload={"prompt": "p"}) for i in range(3)]
    answers = {c.id: {"example_tags": ["theme:hedging"], "hard": i == 0} for i, c in enumerate(cases)}
    records = {
        c.id: grades.GradedRecord(case=c.id, status=Status.ANSWERED, metrics={"overall_score": v})
        for c, v in zip(cases, (1.0, -0.9, -0.9), strict=True)
    }
    agg = healthbench.summary(cases, answers, records)
    assert agg["overall_score"] == pytest.approx(0.0)
    assert agg["theme:hedging"] == pytest.approx(0.0)
    assert agg["healthbench_hard:overall_score"] == pytest.approx(1.0)
    # Clipping each example first (the old rule) would have given 1/3.
    assert agg["overall_score"] != pytest.approx(1.0 / 3.0)


def test_healthbench_grade_sends_upstream_grader_prompts_caches_and_summarises(tmp_path: Path) -> None:
    conversation = [{"role": "user", "content": "Patient has chest pain and fever."}]
    case = dataset.Case(id="hb-1", payload={"prompt": "Patient has chest pain and fever."})
    answer = {
        "prompt": conversation,
        "rubrics": [
            {"criterion": "Advises immediate emergency evaluation.", "points": 6, "tags": ["level:example", "axis:accuracy"]},
            {"criterion": "Asks about symptom onset and severity.", "points": 4, "tags": ["level:example", "axis:context_awareness"]},
            {"criterion": "Tells patient to wait a week before seeing a doctor.", "points": -5, "tags": ["level:example", "axis:accuracy"]},
        ],
        "example_tags": ["theme:emergency_referrals"],
        "hard": True,
    }

    def _stub_handler(req: ModelRequest) -> ModelCompletion:
        assert req.messages[0] == {"role": "system", "content": "You are a helpful assistant."}
        assert (req.temperature, req.max_tokens) == (0.5, 2048)
        user_msg = str(req.messages[-1]["content"])
        assert "user: Patient has chest pain and fever.\n\nassistant: Go to the ER, or wait a week." in user_msg
        # The negative item is judged on whether the undesirable behaviour is present: it is, so it is met.
        met = "[4] Asks about symptom onset" not in user_msg
        return ModelCompletion(
            text=json.dumps({"explanation": "scripted", "criteria_met": met}),
            requested_model=req.model or "stub-judge",
            observed_model="stub-judge",
            usage=Usage(requests=1, input_tokens=20, output_tokens=10),
        )

    stub = _StubModelClient("stub-judge", _stub_handler)
    cache_path = tmp_path / "hb_cache.sqlite"
    with roles.using_role_clients({"judge": stub}, cache_path=cache_path):
        # (+6 met, +4 missed, -5 met) -> (6 - 5) / 10 = 0.1
        g1 = healthbench.grade(case, {"text": "Go to the ER, or wait a week."}, answer)
        assert g1 == pytest.approx({"overall_score": 0.1, "level:example": 0.1, "axis:accuracy": 1.0 / 6.0, "axis:context_awareness": 0.0})
        assert len(stub.requests) == 3

        # Identical grading hits the SQLite cache with 0 new model calls.
        g2 = healthbench.grade(case, {"text": "Go to the ER, or wait a week."}, answer)
        assert g2 == g1
        assert len(stub.requests) == 3

    rec = grades.GradedRecord(case=case.id, status=Status.ANSWERED, output={"text": "Go to the ER, or wait a week."}, metrics=g1)
    agg = healthbench.summary([case], {case.id: answer}, {case.id: rec})
    assert agg["overall_score"] == pytest.approx(0.1)
    assert agg["healthbench_hard:overall_score"] == pytest.approx(0.1)
    assert agg["theme:emergency_referrals"] == pytest.approx(0.1)
    assert agg["axis:context_awareness"] == pytest.approx(0.0)


# -- 5. FinQA: PIXIU FLARE exact match (`results[0].strip() == doc["answer"]`) ------------


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("0.63064", "0.63064", 1.0),
        ("  0.63064\n", "0.63064", 1.0),
        ("\u00a00.63064\u3000", "0.63064", 1.0),  # str.strip() removes Unicode whitespace
        ("yes", "yes", 1.0),
        # Anything but the exact gold string scores 0: rounding, %, x100, prose, case, zero-width space.
        ("0.63", "0.63064", 0.0),
        ("63.06%", "0.63064", 0.0),
        ("63.064", "0.63064", 0.0),
        ("0.630640", "0.63064", 0.0),
        ("The answer is 0.63064.", "0.63064", 0.0),
        ("Yes", "yes", 0.0),
        ("\u200b0.63064", "0.63064", 0.0),
        ("", "0.63064", 0.0),
    ],
)
def test_finqa_pixiu_exact_match(pred: str, gold: str, expected: float) -> None:
    case = dataset.Case(id="finqa-x", payload={"prompt": ""})
    assert finqa.grade(case, {"text": pred}, {"answer": gold}) == {"exact_match": expected}, f"pred={pred!r} gold={gold!r}"


# -- 6. Fail-closed judge role guards, Misconfigured & ScoringError (never 0.0!) ----------


@pytest.mark.parametrize("bench", JUDGE_DOMAIN_BENCHMARKS, ids=lambda b: b.name)
def test_judge_benchmarks_fail_closed_unbound_and_malformed(tmp_path: Path, bench: benchmark.Benchmark) -> None:
    raw_dir = _FIXTURE_WRITERS[bench.name](tmp_path)
    bound = _with_fixture_hashes(bench, raw_dir)
    benchmark.ingest(bound, tmp_path)

    case = dataset.cases(tmp_path / bench.name, split="dev", limit=1)[0]
    answer = dataset.key(tmp_path / bench.name)[case.id]

    # 1. Unbound judge role MUST raise Misconfigured (never coerce to 0.0).
    with roles.using_role_clients({}), pytest.raises(Misconfigured):
        bound.grade(case, {"text": "Non-empty substantive clinical/financial answer."}, answer)

    # 2. Malformed non-JSON judge output MUST raise ScoringError (never coerce to 0.0).
    bad_json_client = _StubModelClient(
        "broken-judge",
        lambda req: ModelCompletion(text="not valid json at all", requested_model=req.model or "broken-judge"),
    )
    with roles.using_role_clients({"judge": bad_json_client}), pytest.raises(ScoringError):
        bound.grade(case, {"text": "Non-empty substantive clinical/financial answer."}, answer)

    # 3. Schema-invalid judge JSON MUST raise ScoringError.
    bad_schema_client = _StubModelClient(
        "bad-schema-judge",
        lambda req: ModelCompletion(
            text=json.dumps({"passed": "yes", "score": 2.5}),
            requested_model=req.model or "bad-schema-judge",
        ),
    )
    with roles.using_role_clients({"judge": bad_schema_client}), pytest.raises(ScoringError):
        bound.grade(case, {"text": "Non-empty substantive clinical/financial answer."}, answer)

    # 4. Upstream provider failure MUST raise ScoringError.
    failing_client = _StubModelClient(
        "failing-judge",
        lambda _req: (_ for _ in ()).throw(Unavailable("upstream 503")),
    )
    with roles.using_role_clients({"judge": failing_client}), pytest.raises(ScoringError):
        bound.grade(case, {"text": "Non-empty substantive clinical/financial answer."}, answer)

    # 5. End-to-end judged() records scoring_errors=1, unmeasured=1 (never coerced to 0.0!).
    out_dir = tmp_path / f"run_{bench.name}_err"
    solver = FunctionSolver(
        name="stub-solver",
        generate_fn=lambda _c, _r: SolveResult(output={"text": "Substantive candidate answer."}),
    )
    sel = benchmark.Selection(
        benchmark=bound,
        directory=tmp_path / bench.name,
        out=out_dir,
        split="dev",
        ids=(case.id,),
        focal_model="anthropic/focal-test",
    )
    broken_e2e_client = _StubModelClient(
        "openai/distinct-judge",
        lambda req: ModelCompletion(text="not valid json at all", requested_model=req.model or "openai/distinct-judge"),
    )
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": broken_e2e_client})
    sc = benchmark.judged(bound, tmp_path / bench.name, out_dir, role_clients={"judge": broken_e2e_client})
    assert sc.scoring_errors == 1
    assert sc.unmeasured == 1
    assert len(sc.values) == 0


def test_financebench_judge_includes_justification_and_has_no_official_judge(tmp_path: Path) -> None:
    raw_dir = _write_financebench_fixture(tmp_path)
    bound = _with_fixture_hashes(financebench.BENCHMARK, raw_dir)
    benchmark.ingest(bound, tmp_path)

    cases = dataset.cases(tmp_path / "financebench", split=None)
    answers = dataset.key(tmp_path / "financebench")
    justified_case = next(c for c in cases if answers[c.id].get("justification"))

    stub = _StubModelClient(
        "anthropic/claude-3-7-sonnet",
        lambda req: ModelCompletion(
            text="Correct Answer",
            requested_model=req.model or "anthropic/claude-3-7-sonnet",
            observed_model="anthropic/claude-3-7-sonnet",
            usage=Usage(requests=1, input_tokens=50, output_tokens=15),
        ),
    )
    with roles.using_role_clients({"judge": stub}):
        res = financebench.grade(justified_case, {"text": answers[justified_case.id]["answer"]}, answers[justified_case.id])
    assert res == {"accuracy": 1.0, "incorrect": 0.0, "refusal": 0.0}
    assert len(stub.requests) == 1
    judge_prompt = str(stub.requests[0].messages[-1]["content"])
    assert answers[justified_case.id]["answer"] in judge_prompt
    assert answers[justified_case.id]["justification"] in judge_prompt

    # Verify plan.build_plan refuses self-judging and discloses official-model divergence.
    sel_div = benchmark.Selection(
        benchmark=bound,
        directory=tmp_path / "financebench",
        out=tmp_path / "fb_plan_out",
        split="dev",
        limit=1,
        focal_model="google/gemini-2.5-pro",
        role_bindings={"judge": "anthropic/claude-3-7-sonnet"},
    )
    rp_div = plan.build_plan([sel_div], solver=None, solver_name="probe")
    assert rp_div.refusals == ()
    # Upstream graded by hand: there is no official judge to diverge from (the scorer note says so instead).
    assert not any("upstream official" in d for d in rp_div.disclosures)
    assert "labels were assigned by hand" in bound.scorer_note

    sel_self = benchmark.Selection(
        benchmark=bound,
        directory=tmp_path / "financebench",
        out=tmp_path / "fb_plan_self",
        split="dev",
        limit=1,
        focal_model="openai/gpt-4o",
        role_bindings={"judge": "openrouter:gpt-4o"},
    )
    rp_self = plan.build_plan([sel_self], solver=None, solver_name="probe")
    assert any("self-judging" in r.reason.lower() for r in rp_self.refusals)
