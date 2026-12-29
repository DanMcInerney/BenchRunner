"""Offline unit and E2E conformance tests for Batch 1b Reasoning benchmarks.

Covers:
- `arc_challenge` (closed MC via `mc_benchmark`)
- `bbh` (27 BIG-Bench Hard subtasks via `qa_benchmark`)
- `bbeh` (23 BIG-Bench Extra Hard tasks via `qa_benchmark`)
- `livebench_reasoning` (LiveBench reasoning via `qa_benchmark`)
- `arc_agi_2` (ARC-AGI-2 2D grid reasoning, custom `TaskKind.GENERATE`)
"""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from benchrunner import conformance, dataset, score
from benchrunner.dataset import Case
from benchrunner.runner import Record
from benchrunner.sets import arc_agi_2, arc_challenge, bbeh, bbh, livebench_reasoning, source_mode
from benchrunner.types import ScoringError, Status, TaskKind

ALL_BENCHES = (
    arc_challenge.BENCHMARK,
    bbh.BENCHMARK,
    bbeh.BENCHMARK,
    livebench_reasoning.BENCHMARK,
    arc_agi_2.BENCHMARK,
)


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _ingest_from_raw(bench, raw: Path, data_root: Path) -> dataset.Manifest:
    """Ingest a benchmark from synthetic local raw files (bypassing upstream SHA checks)."""
    return dataset.write(
        data_root / bench.name,
        bench.name,
        bench.read(raw),
        heldout=bench.heldout,
        vault=bench.vault,
        sources=bench.sources,
        licence=bench.licence,
        placed=bench.placed,
        preserve_groups=bench.preserve_groups,
    )


# -- 1. Static metadata, provenance, and lazy-import hygiene ------------------------------


@pytest.mark.parametrize("bench", ALL_BENCHES, ids=lambda b: b.name)
def test_static_conformance_and_source_pins(bench):
    report = conformance.verify_benchmark(bench, data_root=None, run_e2e=False)
    errors = [i for i in report.issues if i.severity == "error"]
    warnings = [i for i in report.issues if i.severity == "warning"]
    assert report.passed, f"{bench.name} failed static conformance: {errors}"
    assert errors == []
    assert warnings == []
    assert source_mode(bench) == "fetch"
    assert len(bench.sources) >= 1
    assert all(src.url.startswith("https://") and len(src.sha256) == 64 for src in bench.sources)
    assert bench.roles == ()


@pytest.mark.slow
def test_modules_import_cleanly_without_pyarrow():
    """Importing any Batch 1b benchmark module must not require pyarrow at import time."""
    script = """
import sys
sys.modules["pyarrow"] = None
from benchrunner.sets import arc_challenge, bbh, bbeh, livebench_reasoning, arc_agi_2
assert arc_challenge.BENCHMARK.name == "arc_challenge"
assert bbh.BENCHMARK.name == "bbh"
assert bbeh.BENCHMARK.name == "bbeh"
assert livebench_reasoning.BENCHMARK.name == "livebench_reasoning"
assert arc_agi_2.BENCHMARK.name == "arc_agi_2"
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


# -- 2. Synthetic offline fixture E2E conformance for all 5 benchmarks --------------------


def test_arc_challenge_fixture_e2e(tmp_path: Path):
    raw = tmp_path / "raw"
    val_rows = [
        {
            "id": f"Mercury_V_{i}",
            "question": f"Science validation question {i}: which state of matter has fixed volume?",
            "choices": {
                "text": ["Solid", "Liquid", "Gas", "Plasma"][: (3 if i == 0 else 4)],
                "label": ["A", "B", "C", "D"][: (3 if i == 0 else 4)],
            },
            "answerKey": "B",
        }
        for i in range(4)
    ]
    test_rows = [
        {
            "id": f"NYSED_T_{i}",
            "question": f"Science test question {i}: which planet is closest to the Sun?",
            "choices": {
                "text": ["Mercury", "Venus", "Earth", "Mars"],
                "label": ["1", "2", "3", "4"] if i == 0 else ["A", "B", "C", "D"],
            },
            "answerKey": "1" if i == 0 else "A",
        }
        for i in range(4)
    ]
    _write_parquet(raw / "validation.parquet", val_rows)
    _write_parquet(raw / "test.parquet", test_rows)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(arc_challenge.BENCHMARK, raw, data_root)
    assert manifest.cases == 8
    assert manifest.splits == {"dev": 4, "heldout": 4}

    report = conformance.verify_benchmark(
        arc_challenge.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=4,
    )
    assert report.passed, report.issues
    assert not [i for i in report.issues if i.severity in ("error", "warning")]
    assert report.metrics["gold_mean"] == pytest.approx(1.0)


def _bbh_fewshot_yaml(subtask: str) -> str:
    """A minimal lm-eval `bbh_cot_fewshot` task config (description + 3 exemplars) for a synthetic subtask."""
    return yaml.safe_dump(
        {
            "dataset_name": subtask,
            "description": f"Synthetic {subtask} description.\n\n",
            "doc_to_text": bbh.DOC_TO_TEXT,
            "fewshot_config": {
                "sampler": "first_n",
                "samples": [{"input": f"Exemplar {i}", "target": f"Reasoning {i}. So the answer is x{i}."} for i in range(3)],
            },
            "include": "_cot_fewshot_template_yaml",
            "task": f"bbh_cot_fewshot_{subtask}",
        }
    )


def test_bbh_fixture_e2e(tmp_path: Path):
    raw = tmp_path / "raw"
    sample_by_subtask: dict[str, list[dict[str, str]]] = {
        "boolean_expressions": [
            {"input": "not ( True ) and ( True ) is", "target": "False"},
            {"input": "( True or False ) is", "target": "True"},
        ],
        "causal_judgement": [
            {"input": "Duplicate prompt test: Did wire A cause the spark?\nOptions:\n- Yes\n- No", "target": "Yes"},
            {"input": "Duplicate prompt test: Did wire A cause the spark?\nOptions:\n- Yes\n- No", "target": "Yes"},
            {"input": "Unique causal prompt: Did Bob break the glass?\nOptions:\n- Yes\n- No", "target": "No"},
        ],
        "dyck_languages": [
            {"input": "Complete the sequence: [ ( <", "target": "> ) ]"},
            {"input": "Complete the sequence: { [", "target": "] }"},
        ],
        "formal_fallacies": [
            {"input": "Is the syllogism valid? Case 1", "target": "valid"},
            {"input": "Is the syllogism valid? Case 2", "target": "invalid"},
        ],
        "multistep_arithmetic_two": [
            {"input": "((-1 + 2) - 50) =", "target": "-49"},
            {"input": "((3 * 4) + 5) =", "target": "17"},
        ],
        "object_counting": [
            {"input": "I have 2 apples and 3 pears. How many fruits?", "target": "5"},
            {"input": "I have 4 violins and 6 flutes. How many instruments?", "target": "10"},
        ],
        "word_sorting": [
            {"input": "Sort alphabetically: zebra apple mango", "target": "apple mango zebra"},
            {"input": "Sort alphabetically: delta alpha", "target": "alpha delta"},
        ],
    }
    for subtask, _ in bbh.SUBTASK_SHA256:
        rows = sample_by_subtask.get(
            subtask,
            [
                {"input": f"BBH {subtask} question 1\nOptions:\n(A) foo\n(B) bar", "target": "(A)"},
                {"input": f"BBH {subtask} question 2\nOptions:\n(A) baz\n(B) qux", "target": "(B)"},
            ],
        )
        _write_parquet(raw / f"{subtask}.parquet", rows)
        (raw / f"cot_fewshot_{subtask}.yaml").write_text(_bbh_fewshot_yaml(subtask), encoding="utf-8")

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(bbh.BENCHMARK, raw, data_root)
    assert manifest.cases == 55
    assert manifest.splits["dev"] > 0
    assert manifest.splits["heldout"] > 0

    # Every prompt is the subtask's 3-shot CoT context closed by the question; answers never leak.
    cases = {c.id: c for split in ("dev", "heldout") for c in dataset.cases(data_root / "bbh", split=split)}
    prompt = cases["bbh-boolean_expressions-001"].payload["prompt"]
    assert prompt.startswith("Synthetic boolean_expressions description.\n\nQ: Exemplar 0\nA: Let's think step by step.\n")
    assert prompt.endswith("\n\nQ: ( True or False ) is\nA: Let's think step by step.\n")
    assert prompt.count("So the answer is") == 3
    # The split each item was first published in is kept, whatever its prompt now holds.
    for cid, case in cases.items():
        subtask = case.payload["data"]["subtask"]
        question = case.payload["prompt"].rsplit("Q: ", 1)[1].removesuffix("\nA: Let's think step by step.\n")
        assert case.split == bbh.published_split(subtask, question), cid

    report = conformance.verify_benchmark(
        bbh.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=5,
    )
    assert report.passed, report.issues
    assert not [i for i in report.issues if i.severity in ("error", "warning")]
    assert report.metrics["floor_mean"] == pytest.approx(0.0)
    assert report.metrics["gold_mean"] == pytest.approx(1.0)


def test_bbeh_fixture_e2e_and_adjusted_harmonic_mean(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    fixture_rows = [
        {"task": "boardgame qa", "input": "Rule 1... Prove X.", "target": "disproved", "canary": "GUID-1", "mini": 1},
        {"task": "boolean expressions", "input": "Evaluate expression E.", "target": "(E)", "canary": "GUID-2", "mini": 0},
        {"task": "buggy tables", "input": "Compute median of column A.", "target": "404.0", "canary": "GUID-3", "mini": 1},
        {"task": "hyperbaton", "input": "Choose valid adjective orders.", "target": "C", "canary": "GUID-4", "mini": 0},
        {"task": "linguini", "input": "Translate Guazacapan Xinka verb.", "target": "'Oy abatz'i na.", "canary": "GUID-5", "mini": 1},
        {"task": "multistep arithmetic", "input": "Compute A + B - C.", "target": "-52", "canary": "GUID-6", "mini": 0},
        {"task": "sarc triples", "input": "Classify 3 replies.", "target": "1,1,0", "canary": "GUID-7", "mini": 1},
        {"task": "time arithmetic", "input": "List people meeting condition.", "target": "[emma, lily]", "canary": "GUID-8", "mini": 0},
        {"task": "time arithmetic", "input": "Empty list case.", "target": "[]", "canary": "GUID-9", "mini": 0},
        {"task": "web of lies", "input": "Who tells the truth?", "target": "no, unknown, yes", "canary": "GUID-10", "mini": 1},
    ]
    (raw / "bbeh_data.json").write_text(json.dumps(fixture_rows), encoding="utf-8")

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(bbeh.BENCHMARK, raw, data_root)
    assert manifest.cases == len(fixture_rows)
    assert manifest.splits["dev"] > 0
    assert manifest.splits["heldout"] > 0

    # Every prompt is the question with the paper's answer-format suffix; the split is the bare question's.
    cases = [c for split in ("dev", "heldout") for c in dataset.cases(data_root / "bbeh", split=split)]
    by_input = {row["input"]: row for row in fixture_rows}
    for c in cases:
        question = c.payload["prompt"].removesuffix(bbeh.SEPARATOR + bbeh.SUFFIX)
        assert c.payload["prompt"] == bbeh.render_prompt(question) and question in by_input
        assert c.split == bbeh.published_split(c.payload["data"]["task"], question)

    # Ensure canary and mini are never leaked into items.jsonl.
    items_text = (data_root / "bbeh" / dataset.ITEMS).read_text(encoding="utf-8")
    assert "GUID-1" not in items_text
    assert '"mini"' not in items_text

    report = conformance.verify_benchmark(
        bbeh.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=4,
    )
    assert report.passed, report.issues
    assert not [i for i in report.issues if i.severity in ("error", "warning")]
    assert report.metrics["floor_mean"] == pytest.approx(0.0)
    assert report.metrics["gold_mean"] == pytest.approx(1.0)

    # The paper's adjusted harmonic mean: per-task accuracy in percent, plus 1 (tasks 50% and 100%).
    c1 = Case(id="b1", payload={"prompt": "p1", "data": {"task": "t1"}})
    c2 = Case(id="b2", payload={"prompt": "p2", "data": {"task": "t1"}})
    c3 = Case(id="b3", payload={"prompt": "p3", "data": {"task": "t2"}})
    answers = {"b1": {"final": "-52", "task": "t1"}, "b2": {"final": "404.0", "task": "t1"}, "b3": {"final": "(E)", "task": "t2"}}
    recs = {
        "b1": Record(case="b1", status=Status.ANSWERED, output={"text": "The answer is: -52"}),
        "b2": Record(case="b2", status=Status.ANSWERED, output={"text": "The answer is: 0"}),
        "b3": Record(case="b3", status=Status.ANSWERED, output={"text": "The answer is: E"}),
    }

    def upstream(records: dict[str, Record]) -> dict[str, float]:
        return score.scored([c1, c2, c3], answers, records, bbeh.BENCHMARK.grade, bbeh.BENCHMARK.metric, bbeh.BENCHMARK.summary).upstream

    summ = upstream(recs)
    assert summ["adjusted_harmonic_mean_pct"] == pytest.approx(2 / (1 / 51 + 1 / 101))
    assert summ["micro_average"] == pytest.approx(2 / 3)

    # A task at 0% stays finite and above 0: the +1 is what the paper added for exactly this case.
    recs_zero = {**recs, "b3": Record(case="b3", status=Status.ANSWERED, output={"text": "The answer is: A"})}
    assert upstream(recs_zero)["adjusted_harmonic_mean_pct"] == pytest.approx(2 / (1 / 51 + 1 / 1))


def test_livebench_reasoning_fixture_e2e(tmp_path: Path):
    raw = tmp_path / "raw"
    rows = [
        {
            "question_id": f"{i:064x}",
            "category": "reasoning",
            "ground_truth": gt,
            "turns": [prompt],
            "task": task,
            "livebench_release_date": "2024-11-25",
            "livebench_removal_date": "",
            "level": 12 if task == "zebra_puzzle" else None,
        }
        for i, (task, prompt, gt) in enumerate(
            [
                ("spatial", "How many pieces? Put answer in **bold**.", "3"),
                ("spatial", "What shape is formed? Put answer in **bold**.", "square pyramid"),
                ("web_of_lies_v2", "Three truth-tellers? Put answer in **bold**.", "no, yes, yes"),
                ("web_of_lies_v2", "Three more people? Put answer in **bold**.", "yes, no, no"),
                ("zebra_puzzle", "Return answer in ***X*** format.", "reggae"),
                ("zebra_puzzle", "Return <solution>a, b, c</solution>.\n", "1, filmmaking, police-officer, journalist"),
            ]
        )
    ]
    # Not in release 2024-11-25: removed on that date, and released after it.
    rows.append({**rows[4], "question_id": "f" * 64, "livebench_release_date": "2024-06-24", "livebench_removal_date": "2024-11-25"})
    rows.append({**rows[0], "question_id": "e" * 64, "livebench_release_date": "2025-04-02"})
    _write_parquet(raw / "test.parquet", rows)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(livebench_reasoning.BENCHMARK, raw, data_root)
    assert manifest.cases == 6
    prompts = {c.id: c.payload["prompt"] for split in ("dev", "heldout") for c in dataset.cases(data_root / "livebench_reasoning", split=split)}
    # The prompt is upstream's `turns[0]`, unstripped.
    assert prompts[f"lbr-zebra_puzzle-{5:064x}"] == "Return <solution>a, b, c</solution>.\n"
    assert manifest.splits["dev"] > 0
    assert manifest.splits["heldout"] > 0

    report = conformance.verify_benchmark(
        livebench_reasoning.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=3,
    )
    assert report.passed, report.issues
    assert not [i for i in report.issues if i.severity in ("error", "warning")]
    assert report.metrics["floor_mean"] == pytest.approx(0.0)
    assert report.metrics["gold_mean"] == pytest.approx(1.0)


def test_arc_agi_2_fixture_e2e_multi_test_pairs_and_summary(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    zip_path = raw / arc_agi_2.SOURCE_FILE
    prefix = f"ARC-AGI-2-{arc_agi_2.COMMIT}"

    puzzles = {
        f"{prefix}/data/training/aaaa0001.json": {
            "train": [{"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]}],
            "test": [{"input": [[0, 2], [2, 0]], "output": [[2, 0], [0, 2]]}],
        },
        f"{prefix}/data/training/aaaa0002.json": {
            "train": [{"input": [[1, 1], [0, 0]], "output": [[0, 0], [1, 1]]}],
            "test": [
                {"input": [[2, 2], [0, 0]], "output": [[0, 0], [2, 2]]},
                {"input": [[3, 3], [0, 0]], "output": [[0, 0], [3, 3]]},
            ],
        },
        f"{prefix}/data/evaluation/eeee0001.json": {
            "train": [{"input": [[0, 5], [5, 0]], "output": [[5, 0], [0, 5]]}],
            "test": [
                {"input": [[0, 6], [6, 0]], "output": [[6, 0], [0, 6]]},
                {"input": [[0, 7], [7, 0]], "output": [[7, 0], [0, 7]]},
            ],
        },
        f"{prefix}/data/evaluation/eeee0002.json": {
            "train": [{"input": [[4]], "output": [[9]]}],
            "test": [{"input": [[4, 4]], "output": [[9, 9]]}],
        },
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{prefix}/readme.md", "ARC-AGI-2")
        for member, payload in puzzles.items():
            zf.writestr(member, json.dumps(payload))

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(arc_agi_2.BENCHMARK, raw, data_root)
    assert arc_agi_2.BENCHMARK.task_kind is TaskKind.GENERATE
    # Two attempts per test pair (the ARC Prize harness's default): 6 pairs -> 12 cases.
    assert manifest.cases == 12
    assert manifest.splits == {"dev": 6, "heldout": 6}

    # Verify a puzzle's pairs and attempts share a group and stay adjacent in items.jsonl.
    heldout_cases = dataset.cases(data_root / "arc_agi_2", split="heldout")
    eval_multi = [idx for idx, c in enumerate(heldout_cases) if c.payload["data"]["task_id"] == "eeee0001"]
    assert eval_multi == list(range(eval_multi[0], eval_multi[0] + 4))
    assert len({heldout_cases[i].group for i in eval_multi}) == 1
    by_id = {c.id: c for c in heldout_cases}
    assert by_id["arc2-eval-eeee0001-t1"].payload["prompt"] == by_id["arc2-eval-eeee0001-t1-a2"].payload["prompt"]
    assert by_id["arc2-eval-eeee0001-t1-a2"].payload["data"]["attempt"] == 2

    # Verify test output grids never appear in items.jsonl.
    items_text = (data_root / "arc_agi_2" / dataset.ITEMS).read_text(encoding="utf-8")
    assert "[9, 9]" not in items_text

    report = conformance.verify_benchmark(
        arc_agi_2.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=3,
    )
    assert report.passed, report.issues
    assert not [i for i in report.issues if i.severity in ("error", "warning")]
    assert report.metrics["floor_mean"] == pytest.approx(0.0)
    assert report.metrics["gold_mean"] == pytest.approx(1.0)

    # ARC Prize task score: a pair counts when either attempt solves it.
    answers = dataset.key(data_root / "arc_agi_2")
    wrong = json.dumps([[0, 0], [0, 0]])
    outputs = {
        "arc2-eval-eeee0001-t0": wrong,
        "arc2-eval-eeee0001-t0-a2": wrong,
        "arc2-eval-eeee0001-t1": wrong,
        "arc2-eval-eeee0001-t1-a2": json.dumps(answers["arc2-eval-eeee0001-t1-a2"]["grid"]),
        "arc2-eval-eeee0002-t0": json.dumps(answers["arc2-eval-eeee0002-t0"]["grid"]),
        "arc2-eval-eeee0002-t0-a2": "no grid",
    }
    records = {cid: Record(case=cid, status=Status.ANSWERED, output={"text": text}) for cid, text in outputs.items()}

    def task_score(recs: dict[str, Record]) -> dict[str, float]:
        bench = arc_agi_2.BENCHMARK
        return score.scored(heldout_cases, answers, recs, bench.grade, bench.metric, bench.summary).upstream

    # eeee0001: 1 of 2 pairs solved (by attempt 2) -> 0.5; eeee0002: 1 of 1 -> 1.0; mean over tasks 0.75.
    assert task_score(records) == {"score": pytest.approx(0.75)}
    # A task missing a measured attempt is left out rather than scored low.
    unmeasured = Record(case="arc2-eval-eeee0002-t0-a2", status=Status.UNANSWERED)
    assert task_score({**records, unmeasured.case: unmeasured}) == {"score": pytest.approx(0.5)}


# -- 3. Edge-case parser & grader unit tests ----------------------------------------------


# Each expectation is lm-evaluation-harness's own verdict (stop cut + get-answer filter + exact_match).
@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("So the answer is (A).", "(A)", True),
        ("(A)", "(A)", False),
        ("So the answer is A.", "(A)", False),
        ("**Final Answer:** D", "(D)", False),
        ("So the answer is (C)", "(C)", False),
        ("Step 1.\n\nSo the answer is (C).", "(C)", False),
        ("Queen moves. So the answer is (C).", "(C)", False),
        ("So the answer is (B) or (A).", "(B)", False),
        # The article "a" after the cue is part of the answer text, never choice (A).
        ("So the answer is a purple item, which is option (D).", "(A)", False),
        ("So the answer is a purple item, which is option (D).", "(D)", False),
        ("So the answer is Yes.", "Yes", True),
        ("So the answer is True.", "Yes", False),
        ("So the answer is yes.", "Yes", False),
        ("The answer is Yes.", "Yes", False),
        ("So the answer is invalid.", "invalid", True),
        ("So the answer is invalid.", "valid", False),
        ("So the answer is -97.", "-97", True),
        ("the answer is 1,000.", "1000", False),
        ("So the answer is ] } >.", "] } >", True),
        ("So the answer is ]}>.", "] } >", False),
        ("So the answer is alpha beta gamma.", "alpha beta gamma", True),
        ("So the answer is alpha, beta, gamma.", "alpha beta gamma", False),
        ("So the answer is (A).</s>So the answer is (B).", "(A)", True),
        ("So the answer is (A)\x00.", "(A)", True),
        # The "Q" stop sequence cuts the answer itself: a "(Q)" target can never be matched.
        ("So the answer is (Q).", "(Q)", False),
        ("So the answer is (P).", "(P)", True),
        ("", "(A)", False),
    ],
)
def test_bbh_grade_answer_edge_cases(pred: str, gold: str, expected: bool):
    assert bbh.grade_answer(pred, gold) is expected


# Each expectation is google-deepmind/bbeh evaluate.py's own verdict (evaluate_correctness).
@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("Ok The final answer is: \\boxed{4}.", "4", True),
        ("[Reasoning] The final answer is: \\boxed{4}.", "3", False),
        ("Alright! The final answer is: 2, 3, 4", "2,3,4", True),
        ("Ok The answer is: (A)", "a", True),
        ("Ok The answer is: **25**\nHere's why.", "25.0", True),
        ("The answer is: 24.3600001", "24.36", False),
        ("The answer is: approximately 24.36", "24.36", False),
        ("The answer is: -67,517", "-67517", False),
        ("The answer is: (F) a hexagon", "(F)", False),
        ("So my answer: No", "No", False),
        ("The answer is: [yes, no, no]", "yes, no, no", True),
        ("The answer is: nohaibe", "noha'ibe", True),
        ("No\n\nReasoning: blah", "No", True),
        # Two trailing periods are dropped from the answer and none from the target.
        ("The answer is: He really cried.", "He really cried.", False),
        ("The answer is: He really cried...", "He really cried.", True),
        ("The answer is: E", "(E)", True),
        ("The answer is: (e)", "(E)", True),
        ("", "(A)", False),
        ("The answer is: disproved?", "disproved", True),
        # Every prefix present applies in turn.
        ("The answer is: Yes\nThe final answer is No", "No", True),
        ("The answer is: $\\boxed{\\text{proved}}$", "proved", True),
        ("The answer is: 1e3", "1000", True),
    ],
)
def test_bbeh_evaluate_correctness_edge_cases(pred: str, gold: str, expected: bool):
    assert bbeh.evaluate_correctness(pred, gold) is expected


_ZEBRA_GT = "1, filmmaking, police-officer, journalist"


# Each expectation is LiveBench v1 play_a_match_gt's own score ("error": it records eval_error).
@pytest.mark.parametrize(
    ("task", "gold", "pred", "expected"),
    [
        ("zebra_puzzle", _ZEBRA_GT, f"Reasoning...\n<solution>{_ZEBRA_GT}</solution>", 1.0),
        # Partial credit: half for all right, half for the fraction right.
        ("zebra_puzzle", _ZEBRA_GT, "Reasoning...\n<solution>1, filmmaking, police-officer, chef</solution>", 0.375),
        # A ground-truth word inside the answer word counts ("1" in "10").
        ("zebra_puzzle", _ZEBRA_GT, "<solution>10, filmmaking, police officer, journalists</solution>", 1.0),
        ("zebra_puzzle", _ZEBRA_GT, "<solution>1, filmmaking</solution> <solution>police-officer, journalist</solution>", 1.0),
        ("zebra_puzzle", _ZEBRA_GT, f"<solution>\n{_ZEBRA_GT}\n</solution>", 0.0),
        ("zebra_puzzle", _ZEBRA_GT, _ZEBRA_GT, 1.0),
        ("zebra_puzzle", _ZEBRA_GT, f"<think><solution>2, a, b, c</solution></think>\\boxed{{\\text{{{_ZEBRA_GT}}}}}", 1.0),
        ("zebra_puzzle", _ZEBRA_GT, f"\\boxedx{{{_ZEBRA_GT}}}", "error"),
        ("spatial", "3", "3", 1.0),
        ("spatial", "3", "Step 1...\n**3**", 1.0),
        ("spatial", "3", "**Three**", 1.0),
        ("spatial", "3", "**3** is wrong, it is **4** or **5**", 1.0),
        ("spatial", "3", "**3** **4** **5** **6**", 0.0),
        ("spatial", "square pyramid", "Step 1...\n**square pyramid**", 1.0),
        ("spatial", "triangle", "**equilateral triangle**", 1.0),
        ("spatial", "triangle", "**circle square triangle hexagon**", 0.0),
        ("spatial", "3", "\\boxed{\\textbf{3}}", 1.0),
        ("spatial", "3", "3\n", 0.0),
        ("web_of_lies_v2", "no, yes, yes", "<solution>no, yes, yes</solution>", 1.0),
        ("web_of_lies_v2", "no, yes, yes", "**No**, **Yes**, **Yes**", 1.0),
        ("web_of_lies_v2", "no, yes, yes", "**yes, no, yes**", 0.0),
        ("web_of_lies_v2", "no, yes, yes", "So: no, yes, yes.", 1.0),
        ("web_of_lies_v2", "no, yes, yes", "<solution></solution> \\boxed{no, yes, yes}", 1.0),
        ("web_of_lies_v2", "no, yes, yes", "<solution>unknown, no, yes, yes</solution>", 0.0),
        ("web_of_lies_v2", "no, yes, yes", "<think>**no, yes, yes**</think> **yes, yes, yes**", 0.0),
        ("web_of_lies_v2", "no, yes, yes", "", 0.0),
    ],
)
def test_livebench_reasoning_process_results_edge_cases(task: str, gold: str, pred: str, expected: float | str):
    case = Case(id=f"lbr-{task}-q", payload={"prompt": "p"})
    answer = {"final": gold, "task": task}
    if expected == "error":
        with pytest.raises(ScoringError):
            livebench_reasoning.grade(case, {"text": pred}, answer)
    else:
        assert livebench_reasoning.grade(case, {"text": pred}, answer)["score"] == expected


# Each expectation is the answer arc-agi-benchmarking's own Attempt model stores (None: it raises, null attempt).
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[[0, 1], [2, 3]]", [[0, 1], [2, 3]]),
        ("```json\n[[1, 2], [3, 4]]\n```", [[1, 2], [3, 4]]),
        (
            "Draft:\n```json\n[[9, 9], [9, 9]]\n```\nFinal:\n```json\n[[1, 0], [0, 1]]\n```",
            [[1, 0], [0, 1]],
        ),
        (
            "<think>Maybe [[8, 8], [8, 8]]</think>\nRow [0, 1] maps to [1, 0]. Output:\n[[1, 0], [0, 1]]",
            [[1, 0], [0, 1]],
        ),
        ('{"output": [[5, 6], [7, 8]]}', None),
        # pydantic lax mode coerces booleans and numeric strings to int.
        ("[[true, false], [false, true]]", [[1, 0], [0, 1]]),
        ("[[1.5, 2.0], [3.0, 4.0]]", None),
        ('[[1, "2"], [3, 4]]', [[1, 2], [3, 4]]),
        ("[[1, 2], [3]]", [[1, 2], [3]]),
        ("[[[1, 2], [3, 4]]]", None),
        ("[1, 2, 3]", None),
        ("[]", None),
        ("[[]]", [[]]),
        ("\\boxed{[[1, 2], [3, 4]]} then [[5]]", [[1, 2], [3, 4]]),
        ("\\boxed{x} [[7]]", [[7]]),
        ("[[1, 2], [3, 4]]\n<think>done</think>", [[1, 2], [3, 4]]),
        ("[[1, 2]] [note]", None),
        ("no grid here", None),
        ("", None),
    ],
)
def test_arc_agi_2_parse_grid_edge_cases(text: str, expected: list[list[int]] | None):
    assert arc_agi_2.parse_grid(text) == expected


def test_arc_agi_2_runaway_brackets_score_zero_instead_of_raising():
    """Runaway brackets end the harness's attempt as null (score 0); they must not crash or stall the grader."""
    case = Case(id="arc2-eval-0001-t0", payload={"prompt": "test"})
    answer = {"grid": [[1, 2], [3, 4]], "task_id": "0001", "test_index": 0}
    runaway = "[" * 200_000
    assert arc_agi_2.grade(case, {"text": runaway}, answer)["exact_grid"] == 0.0
    assert arc_agi_2.grade(case, {"text": '{"a":' * 12_000}, answer)["exact_grid"] == 0.0
    # A final answer after the runaway prefix still counts.
    assert arc_agi_2.grade(case, {"text": runaway + "\n[[1, 2], [3, 4]]"}, answer)["exact_grid"] == 1.0


def test_arc_agi_2_grade_exact_and_malformed():
    case = Case(id="arc2-eval-0001-t0", payload={"prompt": "test"})
    answer = {"grid": [[1, 2], [3, 4]], "task_id": "0001", "test_index": 0}
    assert arc_agi_2.grade(case, {"text": "```json\n[[1, 2], [3, 4]]\n```"}, answer) == {
        "exact_grid": 1.0,
        "score": 1.0,
        "valid_grid": 1.0,
    }
    # Valid 2D grid with wrong cell -> exact_grid=0.0, valid_grid=1.0
    assert arc_agi_2.grade(case, {"text": "[[1, 2], [3, 5]]"}, answer) == {
        "exact_grid": 0.0,
        "score": 0.0,
        "valid_grid": 1.0,
    }
    # Wrong dimensions -> exact_grid=0.0, valid_grid=1.0
    assert arc_agi_2.grade(case, {"text": "[[1, 2]]"}, answer) == {
        "exact_grid": 0.0,
        "score": 0.0,
        "valid_grid": 1.0,
    }
    # None / empty / unparseable -> all zeros
    for bad in (None, {}, {"text": ""}, {"unexpected": "garbage"}):
        assert arc_agi_2.grade(case, bad, answer) == {
            "exact_grid": 0.0,
            "score": 0.0,
            "valid_grid": 0.0,
        }
