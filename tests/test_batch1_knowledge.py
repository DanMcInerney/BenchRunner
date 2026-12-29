"""Fast, 100%-offline CI tests for Batch 1c Knowledge & Science benchmarks.

Covers 5 benchmarks, all `fetch`: `supergpqa`, `simpleqa`, `agieval`, `scibench`, `chembench`, plus what a gated
Hugging Face source does without a token.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from benchrunner import benchmark, conformance, dataset, judge, plan, roles
from benchrunner.cli import app
from benchrunner.sets import (
    BENCHMARKS,
    agieval,
    chembench,
    scibench,
    simpleqa,
    source_mode,
    supergpqa,
)
from benchrunner.types import (
    FunctionSolver,
    Misconfigured,
    ModelCompletion,
    ModelRequest,
    SolveResult,
    Usage,
)

ALL_KNOWLEDGE_BENCHMARKS = (
    supergpqa.BENCHMARK,
    simpleqa.BENCHMARK,
    agieval.BENCHMARK,
    scibench.BENCHMARK,
    chembench.BENCHMARK,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _with_fixture_hashes(bench: benchmark.Benchmark, raw_dir: Path) -> benchmark.Benchmark:
    """Bind `bench.sources` to local fixture SHA-256s without mutating module-level pinned constants."""
    updated = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        if (raw_dir / src.file).is_file()
        else src
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=updated)


# -- Fixture writers matching exact upstream file schemas ---------------------------------


def _write_supergpqa_fixture(root: Path) -> Path:
    raw = root / "supergpqa" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    disciplines = ("Science", "Engineering", "Medicine", "Law")
    diffs = ("easy", "middle", "hard")
    rows = []
    for i in range(12):
        opts = [f"Option {chr(ord('A') + k)} for question {i}" for k in range(10 if i % 3 else 4)]
        ans_idx = i % len(opts)
        rows.append(
            {
                "uuid": f"0000000000000000000000000000{i:04x}",
                "question": f"Graduate-level {disciplines[i % 4]} question #{i}?",
                "options": opts,
                "answer": opts[ans_idx],
                "answer_letter": chr(ord("A") + ans_idx),
                "discipline": disciplines[i % 4],
                "field": f"Field-{i % 4}",
                "subfield": f"Subfield-{i % 4}",
                "difficulty": diffs[i % 3],
                "is_calculation": i % 2 == 0,
            }
        )
    # Add a near-duplicate question text with different options to confirm group tying prevents split leakage.
    rows.append(
        {
            "uuid": "0000000000000000000000000000ffff",
            "question": rows[0]["question"],
            "options": [f"Variant opt {k}" for k in range(5)],
            "answer": "Variant opt 2",
            "answer_letter": "C",
            "discipline": "Science",
            "field": "Field-0",
            "subfield": "Subfield-0",
            "difficulty": "hard",
            "is_calculation": False,
        }
    )
    (raw / "SuperGPQA-all.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return raw


def _write_simpleqa_fixture(root: Path) -> Path:
    raw = root / "simpleqa" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    topics = ("Science and technology", "Geography", "History", "Art")
    with open(raw / "simple_qa_test_set.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metadata", "problem", "answer"])
        w.writeheader()
        for i in range(12):
            meta = {"topic": topics[i % 4], "answer_type": "Person" if i % 2 == 0 else "Date", "urls": [f"https://example.org/{i}"]}
            w.writerow(
                {
                    "metadata": repr(meta),
                    "problem": f"Which factual entity corresponds to benchmark record #{i}?",
                    "answer": f"FactAnswer-{i}",
                }
            )
    return raw


def _write_agieval_fixture(root: Path) -> Path:
    raw = root / "agieval" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for exam, _ in agieval.EXAMS:
        rows = []
        n_opts = 4 if exam in ("sat-math", "sat-en", "logiqa-en") else 5
        shared_passage = f"Shared reading passage for {exam} discussing analytical reasoning."
        for i in range(4):
            passage = None if exam == "aqua-rat" else (shared_passage if i < 2 else f"Unique passage {exam}-{i}.")
            if exam == "logiqa-en" and i == 0:
                # Replicate real upstream LogiQA numbering quirks: `(C)` before `(B)`, `A?`, and bare option text.
                opts = ["A? First logic choice", "(C)Second logic choice", "(B)Third logic choice", "Storehouse D.4"]
            else:
                opts = [f"({chr(ord('A') + k)})Choice {k} for {exam} #{i}" for k in range(n_opts)]
            rows.append(
                {
                    "passage": passage,
                    "question": f"Exam {exam} question #{i}?",
                    "options": opts,
                    "label": chr(ord("A") + (i % n_opts)),
                    "other": None,
                }
            )
        if exam == "sat-en-without-passage":
            # Upstream ships the SAT-En questions again without their passage.
            rows = [{**row, "passage": None} for row in json.loads("[" + (raw / "sat-en.jsonl").read_text(encoding="utf-8").strip().replace("\n", ",") + "]")]
        (raw / f"{exam}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    # Upstream few_shot_prompts.csv layout: header, then (context, explanation) rows for up to 5 demonstrations.
    columns = ["", *(exam for exam, _ in agieval.EXAMS if exam != "sat-en-without-passage")]
    table = [columns]
    for row_idx in range(1, 11):
        demo = (row_idx + 1) // 2
        cells = [f"r{row_idx}"]
        for exam in columns[1:]:
            if demo > 2:
                cells.append("")
            elif row_idx % 2:
                cells.append(repr({"passage": None, "question": f"Demo {demo} for {exam}?", "options": ["(A)yes", "(B)no"], "label": "A", "answer": None}))
            else:
                cells.append(f"Explanation {demo}.")
        table.append(cells)
    with open(raw / agieval.PROMPTS_FILE, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(table)
    return raw


def _write_scibench_fixture(root: Path) -> Path:
    raw = root / "scibench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    # Every gold here is a float literal: upstream `equiv` can never credit `89,034.79` or a U+2212 minus.
    special_answers = ["50.7", "0", "-2", "89034.79", "7.25", "-131.1", "0.123", "15.425", "2.14", "1.5e-4"]
    for b_idx, (book, _subj, _) in enumerate(scibench.TEXTBOOKS):
        rows = [
            {
                "problem_text": f"Textbook {book} problem #{j}: compute the equilibrium quantity.",
                "answer_latex": special_answers[(b_idx + j) % len(special_answers)],
                "answer_number": special_answers[(b_idx + j) % len(special_answers)],
                "unit": "$\\mathrm{kJ}$" if j == 0 else ("%" if book == "diff" else ""),
                "source": book,
                "problemid": f"p-{j}",
                "comment": "",
                "solution": "",
            }
            for j in range(2)
        ]
        (raw / f"{book}.json").write_text(json.dumps(rows), encoding="utf-8")
    return raw


def _write_chembench_fixture(root: Path) -> Path:
    raw = root / "chembench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for s_idx, (subfield, _) in enumerate(chembench.SUBFIELDS):
        rows = [
            {
                "canary": "BENCHMARK DATA",
                "description": f"Single-answer chemistry item {s_idx}-{j}",
                "examples": [
                    {
                        "input": f"Chemistry question in {subfield} #{j}: identify the product.",
                        "target": None,
                        "target_scores": json.dumps({f"Species-{k}-{j}": 1 if k == (j % 4) else 0 for k in range(4)}),
                    }
                ],
                "name": f"{subfield}_{j}",
                "metrics": ["multiple_choice_grade"],
                "preferred_score": "multiple_choice_grade",
                "uuid": f"chem-{s_idx:02d}-{j:02d}",
                "subfield": f"topic_{subfield}",
            }
            for j in range(2)
        ]
        # One multi-correct MC row (upstream scores the exact letter set) and one numeric row (upstream's 1% tolerance).
        rows.append(
            {
                "canary": "BENCHMARK DATA",
                "description": "Multi-select item",
                "examples": [
                    {
                        "input": f"Which of these in {subfield} are valid?",
                        "target": None,
                        "target_scores": json.dumps({"Opt1": 1, "Opt2": 1, "Opt3": 0}),
                    }
                ],
                "name": f"{subfield}_multi",
                "metrics": ["multiple_choice_grade"],
                "preferred_score": "multiple_choice_grade",
                "uuid": f"chem-{s_idx:02d}-multi",
                "subfield": f"topic_{subfield}",
            }
        )
        rows.append(
            {
                "canary": "BENCHMARK DATA",
                "description": "Open-ended numeric item",
                "examples": [{"input": f"Compute molar mass in {subfield}.", "target": "18.015", "target_scores": None}],
                "name": f"{subfield}_open",
                "metrics": ["exact_str_match", "mae", "mse"],
                "preferred_score": "mae",
                "uuid": f"chem-{s_idx:02d}-open",
                "subfield": f"topic_{subfield}",
            }
        )
        pq.write_table(pa.Table.from_pylist(rows), raw / f"{subfield}.parquet")
    return raw


# -- 1. Static metadata, source modes, and role guards across all 5 -----------------------


@pytest.mark.parametrize("bench", ALL_KNOWLEDGE_BENCHMARKS, ids=lambda b: b.name)
def test_static_metadata_and_role_guards(bench: benchmark.Benchmark) -> None:
    meta_issues = conformance.check_metadata(bench)
    errors = [i for i in meta_issues if i.severity == "error"]
    assert errors == [], f"{bench.name} metadata errors: {errors}"

    role_issues = conformance.check_role_guards(bench)
    assert role_issues == [], f"{bench.name} role guard issues: {role_issues}"

    assert source_mode(bench) == "fetch"
    warnings = [i for i in meta_issues if i.severity == "warning"]
    assert warnings == [], f"{bench.name} should have 0 warnings (all sha256 pinned): {warnings}"
    assert all(len(s.sha256) == 64 and not s.gated for s in bench.sources)


# -- 2. Full E2E conformance against schema-accurate offline fixtures ---------------------


@pytest.mark.parametrize(
    ("bench", "writer", "expected_cases"),
    [
        (supergpqa.BENCHMARK, _write_supergpqa_fixture, 13),
        # simpleqa grades through upstream's own judge prompt and reply format; `verify` stands in for the judge
        # with the adapter's `conformance_replies`, which answer in that format.
        (simpleqa.BENCHMARK, _write_simpleqa_fixture, 12),
        (agieval.BENCHMARK, _write_agieval_fixture, 32),
        (scibench.BENCHMARK, _write_scibench_fixture, 20),
        (chembench.BENCHMARK, _write_chembench_fixture, 36),
    ],
    ids=["supergpqa", "simpleqa", "agieval", "scibench", "chembench"],
)
def test_offline_fixture_ingest_and_verify_benchmark_e2e(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    writer: Any,
    expected_cases: int,
) -> None:
    raw_dir = writer(tmp_path)
    test_bench = _with_fixture_hashes(bench, raw_dir)

    manifest = benchmark.ingest(test_bench, tmp_path)
    assert manifest.cases == expected_cases
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(test_bench, data_root=tmp_path, require_data=True, run_e2e=True, sample_limit=3, workers=2)
    errors = [i for i in rep.issues if i.severity == "error"]
    assert rep.passed, f"{bench.name} failed conformance: {errors}"
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)
    assert rep.metrics["floor_mean"] < 1.0


# -- 3. Gated HF source guards -----------------------------------------------------------


def test_a_gated_source_requires_hf_token_through_fetch_and_cli_ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No built-in benchmark is gated; a benchmark that declares a gated Hugging Face source still fails closed."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    gated_source = dataset.Source(
        file="SuperGPQA-all.jsonl",
        sha256="",
        url="https://huggingface.co/datasets/example-org/gated-dataset/resolve/main/SuperGPQA-all.jsonl",
        gated=True,
    )
    bench = dataclasses.replace(supergpqa.BENCHMARK, sources=(gated_source,))
    assert source_mode(supergpqa.BENCHMARK) == "fetch"
    assert source_mode(bench) == "gated"

    # 1. Direct fetch fails closed with crisp Misconfigured mentioning HF_TOKEN before hitting network.
    with pytest.raises(Misconfigured, match=r"HF_TOKEN"):
        dataset.fetch(bench.sources[0], tmp_path / bench.name / "raw")

    # 2. CLI ingest (both without and with --fetch) exits non-zero and mentions HF_TOKEN.
    monkeypatch.setitem(BENCHMARKS, bench.name, bench)
    cli = CliRunner()
    r_plain = cli.invoke(app, ["ingest", bench.name, "--data", str(tmp_path)])
    assert r_plain.exit_code == 1
    assert "HF_TOKEN" in _plain(r_plain.output)

    r_fetch = cli.invoke(app, ["ingest", bench.name, "--fetch", "--data", str(tmp_path)])
    assert r_fetch.exit_code == 1
    assert "HF_TOKEN" in _plain(r_fetch.output)


# -- 4. AGIEval prefix stripping & passage grouping --------------------------------------


def test_agieval_prefix_stripping_and_passage_grouping(tmp_path: Path) -> None:
    raw_dir = _write_agieval_fixture(tmp_path)
    bench = _with_fixture_hashes(agieval.BENCHMARK, raw_dir)
    benchmark.ingest(bench, tmp_path)

    all_cases = dataset.cases(tmp_path / "agieval", split=None)
    # No option retains a `(A)`..`(E)` or `A?` prefix after cleaning, and unprefixed text stays intact.
    for case in all_cases:
        for opt in case.payload["questions"][0]["options"]:
            assert not re.match(r"^\([A-E]\)", opt), f"unstripped prefix in {case.id}: {opt!r}"
            assert not opt.startswith("A? "), f"unstripped A? prefix in {case.id}: {opt!r}"
    logiqa0 = next(c for c in all_cases if c.id == "agieval-logiqa-en-0000")
    assert "Storehouse D.4" in logiqa0.payload["questions"][0]["options"]

    # Questions sharing a passage share the exact same `group` and land in the exact same split.
    by_group: dict[str, set[str]] = {}
    for case in all_cases:
        by_group.setdefault(case.group, set()).add(case.split)
    assert all(len(splits) == 1 for splits in by_group.values())


# -- 5. SciBench 5% relative tolerance & scientific notation extraction ------------------


def test_scibench_numeric_tolerance_and_latex_extraction() -> None:
    dummy_case = dataset.Case(id="sb-0", payload={"prompt": "Compute x."})

    def tol(text: str | None, answer_number: str, unit: str = "") -> float:
        output = None if text is None else {"text": text}
        return scibench.grade(dummy_case, output, {"answer_number": answer_number, "unit": unit})["numeric_tol"]

    # Upstream `equiv`: math.isclose(rel_tol=0.05), relative to the larger of the two values.
    assert tol("\\boxed{100}", "100") == 1.0
    assert tol("\\boxed{105.2}", "100") == 1.0
    assert tol("\\boxed{95.0}", "100") == 1.0
    assert tol("\\boxed{105.3}", "100") == 0.0
    assert tol("\\boxed{94.9}", "100") == 0.0

    # A zero gold has no absolute tolerance.
    assert tol("\\boxed{0}", "0") == 1.0
    assert tol("\\boxed{-0.0}", "0") == 1.0
    assert tol("\\boxed{1e-9}", "0") == 0.0

    # Only the last box counts; the text after `=` and the first token of the box are tried.
    assert tol("\\boxed{131 \\mathrm{~J} \\mathrm{mol}^{-1}}", "131") == 1.0
    assert tol("\\boxed{E = 1,310}", "1310") == 1.0
    assert tol("The answer is 131.", "131") == 0.0
    assert tol("\\boxed{\\frac{3}{4}}", "0.75") == 0.0
    assert tol("\\boxed{−2.5}", "-2.5") == 0.0
    assert tol(None, "100") == 0.0

    # Units carrying a power of ten: the prompt hides it, the gold becomes absolute.
    unit = "$10^{-19} \\mathrm{~J}$"
    assert tol("\\boxed{3.52 \\times 10^{-19}}", "3.52", unit) == 1.0
    assert tol("\\boxed{3.52e-19}", "3.52", unit) == 1.0
    assert tol("\\boxed{3.52}", "3.52", unit) == 0.0
    # Upstream quirk: a unit that is only a power of ten is shown unchanged and graded on the mantissa.
    assert tol("\\boxed{4.16}", "4.16", "$10^{42}$") == 1.0


# -- 6. SimpleQA LLM-judge rubric, caching, and fail-closed self-judging ------------------


class _SimpleQALetterJudge:
    """Grader answering in upstream SimpleQA's format: a bare letter A/B/C chosen by the predicted answer."""

    def __init__(self, model_id: str, letters: dict[str, str]) -> None:
        self.model_id = model_id
        self._letters = letters
        self.calls = 0

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.calls += 1
        assert request.messages[0] == {"role": "system", "content": "You are a helpful assistant."}
        user_msg = str(request.messages[-1]["content"])
        predicted = user_msg.split("Predicted answer: ")[-1].split("\n```\n", 1)[0]
        return ModelCompletion(
            text=self._letters[predicted],
            requested_model=request.model or self.model_id,
            observed_model=self.model_id,
            usage=Usage(requests=1, input_tokens=20, output_tokens=1),
        )


def test_simpleqa_three_way_upstream_grades_f1_and_cache(tmp_path: Path) -> None:
    raw_dir = _write_simpleqa_fixture(tmp_path)
    bench = _with_fixture_hashes(simpleqa.BENCHMARK, raw_dir)
    benchmark.ingest(bench, tmp_path)

    cases = dataset.cases(tmp_path / "simpleqa", split=None, limit=4)
    # 2 CORRECT, 1 INCORRECT, 1 NOT_ATTEMPTED (empty) -> acc=0.5, acc_given_attempted=2/3, f1=4/7.
    responses = {cases[0].id: "GOOD", cases[1].id: "GOOD", cases[2].id: "WRONG", cases[3].id: ""}
    solver = FunctionSolver(name="mixed", generate_fn=lambda c, _r: SolveResult(output={"text": responses[c.id]}))
    stub_judge = _SimpleQALetterJudge("anthropic/claude-judge", {"GOOD": "A", "WRONG": "B", "": "C"})

    out_dir = tmp_path / "sq_out"
    sel = benchmark.Selection(
        benchmark=bench,
        directory=tmp_path / "simpleqa",
        out=out_dir,
        split=None,
        ids=tuple(c.id for c in cases),
        focal_model="openai/focal-solver",
    )
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": stub_judge})
    sc = benchmark.judged(bench, tmp_path / "simpleqa", out_dir, grade_workers=1, role_clients={"judge": stub_judge})

    # Upstream grades the empty answer too; `summary()` aggregates those grades without calling the judge again.
    assert stub_judge.calls == 4
    assert sc.metrics["correct"].mean == pytest.approx(0.5)
    assert sc.upstream["accuracy_given_attempted"] == pytest.approx(2.0 / 3.0)
    assert sc.upstream["is_given_attempted"] == pytest.approx(0.75)
    assert sc.upstream["f1"] == pytest.approx(4.0 / 7.0)

    # Grader-reported NOT_ATTEMPTED is separated from INCORRECT.
    abst_judge = _SimpleQALetterJudge("anthropic/claude-judge", {"I am not sure.": "C"})
    with roles.using_role_clients({"judge": abst_judge}):
        g = simpleqa.grade(cases[0], {"text": "I am not sure."}, {"answer": "FactAnswer-0"})
    assert g == {"correct": 0.0, "incorrect": 0.0, "not_attempted": 1.0}


@pytest.mark.parametrize(
    ("bench", "expected_official"),
    [
        (simpleqa.BENCHMARK, simpleqa.OFFICIAL_JUDGE),
    ],
    ids=["simpleqa"],
)
def test_judge_benchmarks_fail_closed_on_self_judging_and_disclose_divergence(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    expected_official: str,
) -> None:
    probe_dir = tmp_path / bench.name
    dataset.write(probe_dir, bench.name, [(dataset.Case(id="p-0", payload={"prompt": "Q"}), {"answer": "A"})])

    # 1. Self-judging (exact and cross-provider normalized) is refused by default.
    for bound in ("openai/test-model", "openrouter:test-model"):
        sel = benchmark.Selection(
            benchmark=bench,
            directory=probe_dir,
            out=tmp_path / "out_self",
            split=None,
            limit=1,
            focal_model="openai/test-model",
            role_bindings={"judge": bound},
            allow_self_judging=False,
        )
        rp = plan.build_plan([sel], solver=None, solver_name="probe")
        assert any("self-judging" in r.reason.lower() for r in rp.refusals)
        with pytest.raises(judge.SelfJudgingError):
            judge.validate_role_bindings(bench.name, "openai/test-model", bench.roles, {"judge": bound})

    # 2. Divergent non-official judge is allowed with explicit comparability disclosure naming official judge.
    sel_div = benchmark.Selection(
        benchmark=bench,
        directory=probe_dir,
        out=tmp_path / "out_div",
        split=None,
        limit=1,
        focal_model="openai/test-model",
        role_bindings={"judge": "anthropic/claude-judge"},
        allow_self_judging=False,
    )
    rp_div = plan.build_plan([sel_div], solver=None, solver_name="probe")
    assert rp_div.refusals == ()
    assert any(expected_official in d for d in rp_div.disclosures)
