"""Offline unit, synthetic-ingest, and E2E conformance tests for Batch 1a Math & Verification benchmarks."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import conformance, dataset, roles
from benchrunner.dataset import Case
from benchrunner.sets import (
    _math_utils,
    aime_2024,
    aime_2025,
    gsm8k,
    math500,
    olympiadbench,
    omni_math,
    opc,
    processbench,
    source_mode,
)
from benchrunner.types import ModelCompletion, ModelRequest, TaskKind

ALL_BATCH1_MATH = (
    processbench.BENCHMARK,
    opc.BENCHMARK,
    math500.BENCHMARK,
    aime_2024.BENCHMARK,
    aime_2025.BENCHMARK,
    olympiadbench.BENCHMARK,
    omni_math.BENCHMARK,
)

NEW_GENERATE_MATH = (
    math500.BENCHMARK,
    aime_2024.BENCHMARK,
    aime_2025.BENCHMARK,
    olympiadbench.BENCHMARK,
    omni_math.BENCHMARK,
)


def _pin_local_sources(bench: br.Benchmark, raw_dir: Path) -> br.Benchmark:
    """Re-pin `bench.sources` SHA-256s to synthetic local fixture files while preserving exact filenames and URLs."""
    pinned = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=pinned)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


# -- 1. Static Metadata & Source Mode Contract --------------------------------------------


@pytest.mark.parametrize("bench", ALL_BATCH1_MATH, ids=lambda b: b.name)
def test_static_metadata_and_fetch_sources(bench: br.Benchmark) -> None:
    issues = conformance.check_metadata(bench)
    assert issues == [], f"{bench.name}: unexpected static issues: {issues}"
    assert source_mode(bench) == "fetch"
    assert bench.area == "Formal systems"
    assert len(bench.sources) >= 1
    for src in bench.sources:
        assert src.url.startswith("https://")
        assert len(src.sha256) == 64
        assert not src.gated


@pytest.mark.parametrize("bench", NEW_GENERATE_MATH, ids=lambda b: b.name)
def test_new_math_benchmarks_scale_and_contract(bench: br.Benchmark) -> None:
    assert bench.task_kind is TaskKind.GENERATE
    assert bench.metric == "exact"
    assert bench.scale.floor == 0.0
    assert bench.scale.ceiling == 1.0
    assert bench.scale.exact_ceiling is True
    assert bench.scale.pass_value == 1.0
    assert bench.gold_solver is not None


def test_upgraded_processbench_and_opc_preserve_existing_contracts() -> None:
    pb = processbench.BENCHMARK
    assert pb.name == "processbench"
    assert pb.task_kind is TaskKind.CLOSED
    assert pb.metric == "correct"
    assert pb.heldout == 0.9
    assert pb.summary is processbench.summary
    assert "arithmetic" in pb.baselines
    assert [s.file for s in pb.sources] == ["gsm8k.json", "math.json", "olympiadbench.json", "omnimath.json"]

    op = opc.BENCHMARK
    assert op.name == "opc"
    assert op.task_kind is TaskKind.CLOSED
    assert op.metric == "correct"
    assert op.summary is opc.summary
    assert op.preserve_groups is True
    assert "naive" in op.baselines
    assert [s.file for s in op.sources] == ["data/generic-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]


# -- 2. Upstream scorers stay safe on huge values, malformed outputs and adversarial input -------------
# (Verdict fidelity against the executed upstream evaluators lives in tests/test_upstream_fidelity_math.py.)


def test_math500_huge_values_are_exact_and_bounded() -> None:
    """`2017^{98}` (Omni-MATH's README example) is too large for a float; PRM800K compares it exactly."""
    case = Case(id="m-big", payload={"prompt": "Count."})
    key = {"answer": r"2017^{98}", "ground_truth_answer": _math_utils.prm800k_strip_string(r"2017^{98}")}
    assert math500.grade(case, {"text": "# Answer\n\n2017^{98}"}, key)["exact"] == 1.0
    assert math500.grade(case, {"text": "# Answer\n\n2017^{97}"}, key)["exact"] == 0.0
    assert math500.grade(case, {"text": "# Answer\n\n0"}, key)["exact"] == 0.0
    assert math500.grade(case, {"text": "# Answer\n\n((10^{200})^{200})^{200}"}, {"answer": "1", "ground_truth_answer": "1"})["exact"] == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"unexpected": "garbage"},
        {"text": ""},
        {"text": None},
        {"text": "# Answer\n\n\\boxed{}"},
        {"text": "# Answer\n\n9^{999999999}"},
        {"text": "So the final answer is \\boxed{9^{999999999}}"},
        {"text": "# Answer\n\n1000000!"},
        {"text": "# Answer\n\n1/0"},
        {"text": "# Answer\n\n__import__('os').system('echo pwn')"},
        {"text": "So the final answer is \\boxed{__import__('os').system('echo pwn')}"},
        {"text": "\\boxed{" + "{" * 5000},
    ],
)
def test_upstream_scorers_never_crash_on_malformed_or_adversarial_outputs(payload: Any) -> None:
    case = Case(id="m-bad", payload={"prompt": "Solve."})
    zero = {"score": 0.0, "exact": 0.0}
    assert math500.grade(case, payload, {"answer": r"\frac{1}{2}", "ground_truth_answer": r"\frac{1}{2}"}) == zero
    assert aime_2024.BENCHMARK.grade(case, payload, {"answer": 42}) == zero
    assert gsm8k.grade(case, payload, {"final": "42"}) == zero
    ob = olympiadbench.grade(case, payload, {"final_answer": ["$\\frac{1}{2}$"], "answer_type": "Numerical", "error": None, "subject": "Math"})
    assert ob["exact"] == 0.0


# -- 3. Synthetic Realistic-Schema Ingest & Full E2E Conformance Tests --------------------


def test_processbench_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "processbench" / "raw"
    raw.mkdir(parents=True)
    for subset in ("gsm8k", "math", "olympiadbench", "omnimath"):
        rows = []
        for i in range(6):
            clean = i % 2 == 0
            steps = [f"Compute {i + 2} + 3 = {i + 5}.", f"Double it: {i + 5} * 2 = {2 * (i + 5) if clean else 999}."]
            rows.append(
                {
                    "id": f"{subset}-{i}",
                    "generator": "synth",
                    "problem": f"Synthetic {subset} problem number {i}: find 2 * ({i + 2} + 3).",
                    "steps": steps,
                    "final_answer_correct": clean,
                    "label": -1 if clean else 1,
                }
            )
        (raw / f"{subset}.json").write_text(json.dumps(rows), encoding="utf-8")

    # Verify SHA-256 mismatch is rejected by br.ingest before re-pinning synthetic fixtures.
    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(processbench.BENCHMARK, tmp_path)

    bench = _pin_local_sources(processbench.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 24
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_opc_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "opc" / "raw"
    rows = []
    for p in range(6):
        pid = f"test-P{p}"
        for score, tag in (([1, 1], "Sound"), ([0], "Unsound"), ([0, 1], "Disputed")):
            rows.append(
                {
                    "problem_id": pid,
                    "problem": f"Prove identity {pid} for all positive integers n.",
                    "solution": f"{tag} proof of {pid} by induction on n >= 1.",
                    "score": score,
                    "model_id": f"model-{tag}",
                    "level": "olympiad",
                    "source": f"Olympiad {p % 2}",
                }
            )
    _write_parquet(raw / "data" / "test-00000-of-00001.parquet", rows)
    _write_parquet(raw / "data" / "generic-00000-of-00001.parquet", [{**rows[0], "problem_id": "generic-P0"}])
    bench = _pin_local_sources(opc.BENCHMARK, raw)

    manifest = br.ingest(bench, tmp_path)
    # upstream's judge test: every `test` proof whose grades agree (the disputed ones are dropped), all heldout
    assert manifest.cases == 12
    assert manifest.splits == {"dev": 0, "heldout": 12}

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_math500_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "math500" / "raw"
    rows = [
        {
            "problem": f"Compute problem {i}: evaluate $\\frac{{{2 * i + 1}}}{{2}}$ and simplify.",
            "solution": f"The value is \\boxed{{\\frac{{{2 * i + 1}}}{{2}}}}.",
            "answer": r"\left( 3, \frac{\pi}{2} \right)" if i == 0 else (f"\\frac{{{2 * i + 1}}}{{2}}" if i % 2 else f"p - {i}q"),
            "subject": ("Algebra", "Precalculus", "Number Theory", "Geometry")[i % 4],
            "level": (i % 5) + 1,
            "unique_id": f"test/algebra/{100 + i}.json",
        }
        for i in range(15)
    ]
    _write_jsonl(raw / "test.jsonl", rows)
    bench = _pin_local_sources(math500.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 15
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_aime_2024_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "aime_2024" / "raw"
    rows = [
        {
            "ID": f"2024-{'I' if i <= 6 else 'II'}-{((i - 1) % 6) + 1}",
            "Problem": f"AIME 2024 synthetic problem {i}: find the remainder when {i * 37} is divided by 1000.",
            "Solution": f"Direct calculation gives {i * 37}.",
            "Answer": (i * 37) % 1000,
        }
        for i in range(1, 13)
    ]
    _write_parquet(raw / "aime_2024_problems.parquet", rows)
    bench = _pin_local_sources(aime_2024.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 12
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_aime_2025_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "aime_2025" / "raw"
    # math-ai/aime25 layout: ids 0-14 are AIME I problems 1-15, ids 15-29 AIME II.
    rows = [
        {"problem": f"AIME 2025 synthetic Q{i}: find the integer answer.", "answer": 336 if i == 19 else i * 23, "id": str(i)}
        for i in range(30)
    ]
    _write_jsonl(raw / "aime25_test.jsonl", rows)

    bench = _pin_local_sources(aime_2025.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 30
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    answers = dataset.key(tmp_path / "aime_2025")
    assert answers["aime-2025-II-5"]["answer"] == "336"
    (first,) = dataset.cases(tmp_path / "aime_2025", split=None, ids=["aime-2025-I-1"])
    assert first.payload["prompt"] == "Question: AIME 2025 synthetic Q0: find the integer answer.\nAnswer:"

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


@pytest.mark.slow
def test_olympiadbench_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "olympiadbench" / "raw"
    # Splits of the 910 real ids are pinned (olympiadbench.DEV_IDS); any other id is heldout.
    dev_ids = sorted(olympiadbench.DEV_IDS)
    math_ids = [1000, *dev_ids[:3], 1004, 1005, 1006, 1007]
    phys_ids = [2000, *dev_ids[3:5], 2003, 2004, 2005]
    math_rows = [
        {
            "id": math_ids[i],
            "question": f"Math olympiad problem {i}: find all positive integers satisfying condition {i}.",
            "solution": ["Worked solution."],
            "final_answer": ["$(1,1), (3,2)$"] if i == 0 else ([f"$\\frac{{{i + 1}}}{{2}}$"] if i % 2 else [f"${i}, {i + 2}$"]),
            "context": None,
            "modality": "Text-only",
            "difficulty": "Competition",
            "is_multiple_answer": i % 2 == 0,
            "unit": None,
            "answer_type": "Tuple" if i == 0 else "Numerical",
            "error": None,
            "question_type": "Open-ended",
            "subfield": "Number Theory" if i % 2 else "Algebra",
            "subject": "Math",
            "language": "English",
        }
        for i in range(8)
    ]
    phys_rows = [
        {
            "id": phys_ids[i],
            "question": f"Physics olympiad problem {i}: compute the terminal speed.",
            "solution": ["Worked physics solution."],
            "final_answer": [f"${1.5 + i * 0.25:.2f} \\times 10^{{3}}$", f"${1500 + i * 250}$"] if i == 0 else [f"${2.0 + i:.1f}$"],
            "context": "Constants: g = 9.8 m/s^2.",
            "modality": "Text-only",
            "difficulty": "Competition",
            "is_multiple_answer": False,
            "unit": "$\\mathrm{m}/\\mathrm{s}$",
            "answer_type": "Numerical",
            "error": "1e1" if i == 0 else "1e-1",
            "question_type": "Open-ended",
            "subfield": "Mechanics",
            "subject": "Physics",
            "language": "English",
        }
        for i in range(6)
    ]
    _write_parquet(raw / "OE_TO_maths_en_COMP.parquet", math_rows)
    _write_parquet(raw / "OE_TO_physics_en_COMP.parquet", phys_rows)

    bench = _pin_local_sources(olympiadbench.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 14
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    # Upstream prompt: make_prompt + "\n" + (physics) context + "\n" + question.
    all_cases = {c.id: c for c in dataset.cases(tmp_path / "olympiadbench", split=None)}
    phys_prompt = all_cases["olympiadbench-2000"].payload["prompt"]
    assert phys_prompt.startswith("The following is an open-ended problem from an International Physics competition. ")
    assert phys_prompt.endswith("\nConstants: g = 9.8 m/s^2.\nPhysics olympiad problem 0: compute the terminal speed.")
    assert "note that the unit of the answer should not be included in \\boxed{}" in phys_prompt

    # MathJudger on ingested keys: unordered tuple parts, `error` tolerance, final_answer[0] only.
    answers = dataset.key(tmp_path / "olympiadbench")
    grade = olympiadbench.grade
    assert grade(all_cases["olympiadbench-1000"], {"text": r"So the final answer is \boxed{(3, 2), (1, 1)}"}, answers["olympiadbench-1000"])["exact"] == 1.0
    assert grade(all_cases["olympiadbench-2000"], {"text": r"So the final answer is \boxed{1505}"}, answers["olympiadbench-2000"])["exact"] == 1.0
    assert grade(all_cases["olympiadbench-2000"], {"text": r"So the final answer is \boxed{1600}"}, answers["olympiadbench-2000"])["exact"] == 0.0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_omni_math_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "omni_math" / "raw"
    rows = [
        {
            "domain": ["Mathematics -> Algebra -> Polynomials" if i % 2 == 0 else "Mathematics -> Number Theory -> Primes"],
            "difficulty": float(2 + (i % 7)),
            "problem": f"Omni-MATH problem {i}: compute the minimal integer satisfying property {i}.",
            "solution": "Worked proof.",
            "answer": r"\(\boxed{337}\)" if i == 0 else (r"\frac{5055}{2^{15}" if i == 1 else str(i * 11 + 3)),
            "source": "synthetic_olympiad",
        }
        for i in range(14)
    ]
    # One empty-answer row (like the 9 upstream proof-only rows): upstream judges it, so it is a case.
    rows.append(
        {
            "domain": ["Mathematics -> Geometry -> Plane Geometry"],
            "difficulty": 8.0,
            "problem": "Prove that lines AD, BE, CF are concurrent.",
            "solution": "Geometric proof.",
            "answer": "",
            "source": "synthetic_olympiad",
        }
    )
    _write_jsonl(raw / "test.jsonl", rows)
    # Stand-in for upstream's unlicensed judge template (fetched at ingest in real runs), same slots and tail.
    (raw / omni_math.TEMPLATE_FILE).write_text(
        "Judge.\n<math solution>\n**Question**:\n{{Problem}}\n\n**Reference Answer**\n{{Reference Answer}}\n\n"
        "**Student Solution**:\n{{Solution}}\n\n</math solution>",
        encoding="utf-8",
    )

    bench = _pin_local_sources(omni_math.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 15
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    # Gold replies reach 1.0 on all 15 cases through the offline judge that answers in upstream's report format.
    all_cases = dataset.cases(tmp_path / "omni_math", split=None)
    answers = dataset.key(tmp_path / "omni_math")
    gold = bench.gold_solver(answers)

    class _ConformanceJudge:
        model_id = "offline/omni-judge"

        def complete(self, request: ModelRequest) -> ModelCompletion:
            text = omni_math.conformance_judge(request)
            return ModelCompletion(text=text, requested_model=self.model_id, observed_model=self.model_id)

    with dataset.using_data_dir(tmp_path), roles.using_role_clients({"judge": _ConformanceJudge()}):
        for c in all_cases:
            out = gold.solve_generate(c, data_root=tmp_path).output
            assert omni_math.grade(c, out, answers[c.id])["exact"] == 1.0
            assert omni_math.grade(c, {"text": ""}, answers[c.id])["exact"] == 0.0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
