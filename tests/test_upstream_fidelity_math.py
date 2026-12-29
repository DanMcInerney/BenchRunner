"""Upstream-fidelity golden vectors for the math group (math500, gsm8k, aime_2025, aime_2024, olympiadbench, omni_math).

Each `tests/fixtures/upstream_fidelity/<benchmark>.jsonl` starts with a header naming the upstream evaluator and
how its verdicts were produced; every later line is one probe with upstream's verdict. These tests require
BenchRunner's grader to return that verdict on every probe.
"""

from __future__ import annotations

import hashlib
import json
import time
import types
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from benchrunner import dataset, roles
from benchrunner.dataset import Case
from benchrunner.sets import _math_utils, aime_2024, aime_2025, gsm8k, math500, olympiadbench, omni_math
from benchrunner.types import ModelCompletion, ModelRequest, ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
HEADER_KEYS = {"benchmark", "upstream_repo", "upstream_commit", "scorer_symbol", "evidence", "produced_by"}


def _load(benchmark: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = (FIXTURES / f"{benchmark}.jsonl").read_text(encoding="utf-8").splitlines()
    header, probes = json.loads(lines[0]), [json.loads(line) for line in lines[1:]]
    assert set(header) == HEADER_KEYS
    assert header["benchmark"] == benchmark
    assert len({p["id"] for p in probes}) == len(probes)
    return header, probes


def _response(probe: Mapping[str, Any]) -> str:
    if "response_parts" in probe:
        return "".join(text * count for text, count in probe["response_parts"])
    return probe["response"]


def _mismatches(probes: list[dict[str, Any]], verdict: Callable[[dict[str, Any]], Any], expected: Callable[[dict[str, Any]], Any]) -> list[Any]:
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(verdict, probes))
    return [(p["id"], p.get("kind"), expected(p), g) for p, g in zip(probes, got, strict=True) if g != expected(p)]


@pytest.fixture
def short_sympy_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Probes upstream never finishes (sympy on 10**10**10) would otherwise take the full 30 s budget each."""
    monkeypatch.setattr(_math_utils, "UPSTREAM_CALL_TIMEOUT_S", 3.0)


# -- math500: openai/prm800k grader.grade_answer ---------------------------------------------


def test_math500_header_matches_upstream_pin() -> None:
    header, _ = _load("math500")
    pin = math500.BENCHMARK.upstream
    assert pin is not None
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    assert header["evidence"] == "executed"


def test_math500_ground_truth_is_upstream_strip_string_of_every_gold() -> None:
    _, probes = _load("math500")
    golds = [p for p in probes if p["kind"] == "gold"]
    assert len(golds) == 500
    assert [p["id"] for p in golds if _math_utils.prm800k_strip_string(p["answer"]) != p["ground_truth_answer"]] == []


@pytest.mark.slow
def test_math500_reproduces_every_upstream_verdict(short_sympy_budget: None) -> None:
    _, probes = _load("math500")
    golds = {p["id"]: p for p in probes if p["kind"] == "gold"}
    rows = [
        {**p, "response": "Step 1.\n\n# Answer\n\n" + p["answer"], "case_id": p["id"]} if p["kind"] == "gold" else p for p in probes
    ]

    def verdict(p: dict[str, Any]) -> float | None:
        gold = golds[p["case_id"]]
        key = {"answer": gold["answer"], "ground_truth_answer": gold["ground_truth_answer"]}
        try:
            return math500.grade(Case(id=p["case_id"], payload={"prompt": "p"}), {"text": _response(p)}, key)["exact"]
        except ScoringError:
            return None

    # Where upstream itself never finished, there is no verdict to give.
    assert _mismatches(rows, verdict, lambda p: None if p.get("upstream_timeout") else float(p["upstream"] is True)) == []
    kinds = {p["kind"] for p in probes}
    assert {"gold", "released", "handwritten", "empty", "refusal", "hostile-power", "hostile-padding"} <= kinds
    assert sum(p["kind"] == "released" for p in probes) > 200


def test_math500_scores_the_reviewed_divergences_as_prm800k_does() -> None:
    """Review findings: 1e-6 tolerance, mixed numbers parsed as products, pmatrix spacing."""
    key = {"answer": r"1\frac{4}{5}", "ground_truth_answer": _math_utils.prm800k_strip_string(r"1\frac{4}{5}")}
    case = Case(id="math500-geometry-826", payload={"prompt": "p"})
    assert math500.grade(case, {"text": "# Answer\n\n\\frac{9}{5}"}, key)["exact"] == 1.0
    assert math500.grade(case, {"text": "# Answer\n\n\\frac{4}{5}"}, key)["exact"] == 0.0
    pi_key = {"answer": r"\pi", "ground_truth_answer": r"\pi"}
    assert math500.grade(case, {"text": "# Answer\n\n3.14159"}, pi_key)["exact"] == 0.0
    pm = r"\begin{pmatrix} -2 \\ -14 \\ -7 \end{pmatrix}"
    pm_key = {"answer": pm, "ground_truth_answer": _math_utils.prm800k_strip_string(pm)}
    assert math500.grade(case, {"text": "# Answer\n\n\\begin{pmatrix}-2\\\\-14\\\\-7\\end{pmatrix}"}, pm_key)["exact"] == 1.0
    # No '# Answer' marker: no answer, whatever the box says.
    assert math500.grade(case, {"text": r"So $\boxed{\frac{9}{5}}$."}, key)["exact"] == 0.0
    assert math500.grade(case, None, key)["exact"] == 0.0


@pytest.mark.slow
def test_math500_hostile_answer_is_bounded_and_left_unmeasured(short_sympy_budget: None) -> None:
    key = {"answer": r"\frac{1}{3}", "ground_truth_answer": r"\frac{1}{3}"}
    case = Case(id="m", payload={"prompt": "p"})
    start = time.monotonic()
    with pytest.raises(ScoringError, match="ran out of time or memory"):
        math500.grade(case, {"text": "# Answer\n\n10**10**10"}, key)
    assert time.monotonic() - start < 20
    # The worker was replaced: the next call still grades.
    assert math500.grade(case, {"text": "# Answer\n\n1/3"}, key)["exact"] == 1.0


def test_math500_declares_scorer_libraries_and_revision() -> None:
    bench = math500.BENCHMARK
    assert bench.check_ready is not None
    bench.check_ready()
    assert "sympy==" in bench.grading_revision and "pylatexenc==" in bench.grading_revision
    assert "# Answer" in bench.mission


# -- gsm8k: openai/grade-school-math dataset.is_correct ---------------------------------------


def test_gsm8k_header_matches_upstream_pin() -> None:
    header, _ = _load("gsm8k")
    pin = gsm8k.BENCHMARK.upstream
    assert pin is not None
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)


def test_gsm8k_reproduces_every_upstream_verdict() -> None:
    _, probes = _load("gsm8k")
    assert [p["id"] for p in probes if "gold_solution" in p and gsm8k.extract_answer(p["gold_solution"]) != p["final"]] == []

    def verdict(p: dict[str, Any]) -> float:
        return gsm8k.grade(Case(id=p["case_id"], payload={"prompt": "q"}), {"text": _response(p)}, {"final": p["final"]})["exact"]

    assert _mismatches(probes, verdict, lambda p: 1.0 if p["upstream"] else 0.0) == []
    kinds = {p["kind"] for p in probes}
    assert {"gold", "released", "decimal-zeros", "no-space", "boxed", "first-wins", "empty", "hostile-padding"} <= kinds


# -- aime_2025 / aime_2024: lm-evaluation-harness aime25 / aime24 process_results -------------


@pytest.mark.parametrize("module", [aime_2025, aime_2024], ids=lambda m: m.BENCHMARK.name)
def test_aime_header_matches_upstream_pin(module: Any) -> None:
    header, _ = _load(module.BENCHMARK.name)
    pin = module.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)


@pytest.mark.parametrize("module", [aime_2025, aime_2024], ids=lambda m: m.BENCHMARK.name)
def test_aime_reproduces_every_upstream_verdict(module: Any) -> None:
    bench = module.BENCHMARK
    _, probes = _load(bench.name)
    assert sum(p["kind"] == "gold" for p in probes) == 30

    def verdict(p: dict[str, Any]) -> float:
        return bench.grade(Case(id=p["case_id"], payload={"prompt": "q"}), {"text": _response(p)}, {"answer": p["gold"]})["exact"]

    assert _mismatches(probes, verdict, lambda p: float(p["upstream"])) == []
    kinds = {p["kind"] for p in probes}
    assert {"gold", "leading-zero", "decimal", "answer-is-unboxed", "text-unit", "stop-before", "eot-after-wrong", "empty", "hostile-braces"} <= kinds


def test_aime_review_findings_follow_lm_eval() -> None:
    """Review: extraction was too lenient. lm-eval takes the last box, else the $-span, else the whole reply."""
    grade = aime_2025.BENCHMARK.grade
    case = Case(id="aime-2025-I-1", payload={"prompt": "q"})
    key = {"answer": "70"}
    assert grade(case, {"text": r"so $\boxed{70}$"}, key)["exact"] == 1.0
    assert grade(case, {"text": r"\boxed{070}"}, key)["exact"] == 0.0
    assert grade(case, {"text": "The answer is 70."}, key)["exact"] == 0.0
    assert grade(case, {"text": "70"}, key)["exact"] == 1.0
    assert grade(case, {"text": r"Question: again \boxed{70}"}, key)["exact"] == 0.0
    assert grade(case, None, key)["exact"] == 0.0


# -- olympiadbench: OpenBMB/OlympiadBench judge.py + MathJudger + calculate_accuracy.py ------------


def _ob_key(gold: Mapping[str, Any]) -> dict[str, Any]:
    return {k: gold[k] for k in ("final_answer", "answer_type", "error", "subject")}


def test_olympiadbench_header_matches_upstream_pin() -> None:
    header, _ = _load("olympiadbench")
    pin = olympiadbench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)


def test_olympiadbench_prompts_are_upstream_eval_dataset_inputs() -> None:
    _, probes = _load("olympiadbench")
    rows = [p for p in probes if p["kind"] == "prompt"]
    assert len(rows) >= 5
    for p in rows:
        assert olympiadbench.make_input(p["row"], p["is_math"]) == p["upstream_input"], p["case_id"]


def test_olympiadbench_ingested_prompts_match_upstream_digest() -> None:
    _, probes = _load("olympiadbench")
    (digest,) = [p for p in probes if p["kind"] == "prompt-digest"]
    raw = dataset.default_data_dir() / "olympiadbench" / "raw"
    if not all((raw / src.file).is_file() for src in olympiadbench.SOURCES):
        pytest.skip("olympiadbench raw data not fetched")
    prompts = {item.id: item.prompt for item in olympiadbench.read(raw)}
    assert len(prompts) == digest["cases"]
    assert hashlib.sha256(json.dumps(sorted(prompts.items()), ensure_ascii=False).encode()).hexdigest() == digest["sha256"]


@pytest.mark.slow
def test_olympiadbench_reproduces_every_upstream_verdict() -> None:
    _, probes = _load("olympiadbench")
    golds = {p["id"]: p for p in probes if p["kind"] == "gold"}
    assert all(g["upstream_raw"] for g in golds.values())
    assert any(not g["upstream_boxed"] for g in golds.values())  # malformed references a boxed copy cannot match
    solver = olympiadbench.BENCHMARK.gold_solver({cid: _ob_key(g) for cid, g in golds.items()})
    rows: list[dict[str, Any]] = []
    for cid, g in golds.items():
        gold_reply = solver.generate_fn(Case(id=cid, payload={"prompt": "q"}), Path("."))
        assert gold_reply.output["text"] == "So the final answer is " + g["final_answer"][0]
        rows.append({"id": cid + "/raw", "case_id": cid, "response": gold_reply.output["text"], "upstream": g["upstream_raw"]})
        boxed = "So the final answer is \\boxed{" + g["final_answer"][0] + "}."
        rows.append({"id": cid + "/boxed", "case_id": cid, "response": boxed, "upstream": g["upstream_boxed"]})
    rows += [p for p in probes if p["kind"] not in ("gold", "prompt", "prompt-digest")]

    def verdict(p: dict[str, Any]) -> float:
        key = _ob_key(golds[p["case_id"]])
        return olympiadbench.grade(Case(id=p["case_id"], payload={"prompt": "q"}), {"text": _response(p)}, key)["exact"]

    assert _mismatches(rows, verdict, lambda p: 1.0 if p["upstream"] else 0.0) == []
    kinds = {p["kind"].split(":")[0] for p in probes}
    assert {"audit-obcross", "audit-approx", "draft-and-final-box", "unit-inside-box", "empty", "hostile-tower"} <= kinds


def test_olympiadbench_summary_leaves_out_unavailable_replies() -> None:
    key = {"final_answer": ["$3$"], "answer_type": "Numerical", "error": None, "subject": "Math"}
    case = Case(id="olympiadbench-1", payload={"prompt": "q"})
    grades = [
        olympiadbench.grade(case, {"text": "So the final answer is $\\boxed{3}$."}, key),
        olympiadbench.grade(case, {"text": "So the final answer is $\\boxed{4}$."}, key),
        olympiadbench.grade(case, {"text": ""}, key),
        olympiadbench.grade(case, {"text": "code: 429 message: rate limited. So the final answer is $\\boxed{3}$."}, key),
    ]
    assert [(g["exact"], g["available"]) for g in grades] == [(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)]
    cases = [Case(id=f"c{i}", payload={"prompt": "q"}) for i in range(4)]
    records = {f"c{i}": types.SimpleNamespace(metrics=g) for i, g in enumerate(grades)}
    out = olympiadbench.summary(cases, {f"c{i}": key for i in range(4)}, records)
    assert out == {"accuracy": 0.5, "available": 0.5, "accuracy_math": 0.5}


# -- omni_math: Omni-MATH GPT-4o evaluation (gpt_evaluation_template.txt + get_result.py) -----------

_SYNTH_TEMPLATE = "Judge this.\n<math solution>\n**Question**:\n{{Problem}}\n\n**Reference Answer**\n{{Reference Answer}}\n\n**Student Solution**:\n{{Solution}}\n\n</math solution>"


class _ReportJudge:
    """Judge client that records each request and answers with a fixed report."""

    model_id = "scripted/omni-judge"

    def __init__(self, report: str) -> None:
        self.report = report
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        return ModelCompletion(text=self.report, requested_model=self.model_id, observed_model=self.model_id)


def test_omni_math_header_matches_upstream_pin() -> None:
    header, _ = _load("omni_math")
    pin = omni_math.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    assert header["evidence"] == "read"  # the GPT-4o judge itself cannot be run here
    assert pin.official_judge == "gpt-4o"
    (template_source,) = [src for src in omni_math.SOURCES if src.file == omni_math.TEMPLATE_FILE]
    assert pin.commit in template_source.url


def test_omni_math_reproduces_every_executed_get_result_verdict() -> None:
    _, probes = _load("omni_math")
    reports = [p for p in probes if p["kind"].startswith("report:")]
    assert len(reports) >= 25 and {p["upstream"] for p in reports} == {True, False, None}
    assert [(p["id"], p["upstream"]) for p in reports if omni_math.report_verdict(p["reply"]) != p["upstream"]] == []


def test_omni_math_grade_sends_the_filled_template_and_applies_the_verdict(tmp_path: Path) -> None:
    raw = tmp_path / "omni_math" / "raw"
    raw.mkdir(parents=True)
    (raw / omni_math.TEMPLATE_FILE).write_text(_SYNTH_TEMPLATE, encoding="utf-8")
    case = Case(id="omni-math-0001", payload={"prompt": "Find {{Solution}} x."})
    key = {"answer": "7", "domain": "Algebra", "difficulty": 3.0}
    true_report = "## Student Final Answer\n7\n\n## Equivalence Judgement\nTRUE\n\n## Justification\nok"
    judge = _ReportJudge(true_report)
    with dataset.using_data_dir(tmp_path), roles.using_role_clients({"judge": judge}):
        assert omni_math.grade(case, {"text": "so \\boxed{7}"}, key) == {"score": 1.0, "exact": 1.0}
        judge.report = true_report.replace("TRUE", "TRUE.")
        assert omni_math.grade(case, {"text": "so \\boxed{7}"}, key)["exact"] == 0.0
        judge.report = "The answer is correct."
        with pytest.raises(ScoringError):
            omni_math.grade(case, {"text": "so \\boxed{7}"}, key)
    (sent, *_) = judge.requests
    # One user message; slots filled in one pass, so the problem's literal "{{Solution}}" stays as written.
    assert [m["role"] for m in sent.messages] == ["user"]
    assert sent.messages[0]["content"] == _SYNTH_TEMPLATE.replace("{{Problem}}", "Find {{Solution}} x.", 1).replace(
        "{{Reference Answer}}", "7"
    ).replace("\n{{Solution}}\n", "\nso \\boxed{7}\n")
    assert sent.temperature == 0.0


def test_omni_math_real_template_renders_the_recorded_prompts() -> None:
    _, probes = _load("omni_math")
    rows = [p for p in probes if p["kind"] == "render"]
    raw = dataset.default_data_dir() / "omni_math" / "raw"
    if not all((raw / src.file).is_file() for src in omni_math.SOURCES):
        pytest.skip("omni_math raw data and judge template not fetched")
    template = (raw / omni_math.TEMPLATE_FILE).read_text(encoding="utf-8")
    assert hashlib.sha256(template.encode()).hexdigest() == rows[0]["template_sha256"]
    items = {item.id: item for item in omni_math.read(raw)}
    for p in rows:
        item = items[p["case_id"]]
        prompt = omni_math.render_judge_prompt(template, item.prompt, item.answer["answer"], p["solution"])
        assert hashlib.sha256(prompt.encode()).hexdigest() == p["prompt_sha256"], p["id"]


def test_omni_math_conformance_judge_favours_only_the_gold_reply(tmp_path: Path) -> None:
    def ask(reference: str, solution: str) -> bool | None:
        content = omni_math.render_judge_prompt(_SYNTH_TEMPLATE, "P", reference, solution)
        request = ModelRequest(messages=[{"role": "user", "content": content}], role="judge")
        return omni_math.report_verdict(omni_math.conformance_judge(request))

    assert ask("\\frac{1}{2}", "\\boxed{\\frac{1}{2}}") is True
    assert ask("", "\\boxed{}") is True  # the 9 rows whose reference answer is empty
    assert ask("3", "") is False
    assert ask("3", "\\boxed{4}") is False
