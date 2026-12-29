"""Upstream-fidelity golden vectors for the judge-graded QA benchmarks: simpleqa, frames, financebench.

Each fixture under `tests/fixtures/upstream_fidelity/` holds probes built from the benchmark's real data: the
inputs, the judge request upstream rendered for them,
a scripted judge reply, and upstream's verdict. The header says whether upstream's own code produced them
(`"evidence": "executed"`) or they were written from upstream's rule as read (`"read"`). The scripted judge
below answers only a request that equals the one upstream rendered, so a probe passes only when our adapter
sends upstream's prompt verbatim with upstream's sampling settings, parses the reply by upstream's rule and
aggregates as upstream does.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import threading
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from benchrunner import benchmark, conformance, dataset, roles
from benchrunner.dataset import Case
from benchrunner.sets import financebench, frames, simpleqa
from benchrunner.types import ModelCompletion, ModelRequest, ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _vectors(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return header, rows


def _sha(messages: Any) -> str:
    return hashlib.sha256(json.dumps(list(messages), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


class _ScriptedJudge:
    """`ModelClient` that answers only requests whose messages hash to a prompt upstream rendered."""

    model_id = "scripted/upstream-judge"

    def __init__(self, replies: Mapping[str, str]) -> None:
        self.replies = dict(replies)
        self.requests: list[ModelRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: ModelRequest) -> ModelCompletion:
        with self._lock:
            self.requests.append(request)
        digest = _sha(request.messages)
        if digest not in self.replies:
            raise RuntimeError("request does not match any prompt upstream rendered")
        return ModelCompletion(text=self.replies[digest], requested_model=self.model_id, observed_model=self.model_id)


class _Outage:
    model_id = "scripted/outage"

    def complete(self, request: ModelRequest) -> ModelCompletion:
        raise ConnectionError("judge endpoint unreachable")


def _graded(metrics: Mapping[str, float]) -> Any:
    return types.SimpleNamespace(metrics=dict(metrics))


def _with_fixture_hashes(bench: Any, raw_dir: Path) -> Any:
    sources = tuple(src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)}) for src in bench.sources)
    return dataclasses.replace(bench, sources=sources)


def _run_arms(bench: Any, root: Path, judge_client: Any) -> dict[str, Any]:
    """Ingested fixture -> gold and empty solvers -> graded through `judge_client`; returns `Scored` per arm."""
    directory = root / bench.name
    answers = dataset.key(directory)
    ids = tuple(case.id for case in dataset.cases(directory, split=None))
    out = {}
    for label, solver in (("gold", bench.gold_solver(answers)), ("empty", benchmark.uninformed_solver())):
        sel = benchmark.Selection(
            benchmark=bench, directory=directory, out=root / f"out_{label}", split=None, ids=ids, focal_model="openai/focal-solver"
        )
        benchmark.run_portfolio([sel], solver, workers=2, role_clients={"judge": judge_client})
        out[label] = benchmark.judged(bench, directory, sel.out, grade_workers=2, role_clients={"judge": judge_client})
    return out


def _assert_header(name: str, header: Mapping[str, Any], bench: Any) -> None:
    assert header["benchmark"] == name
    assert (header["upstream_repo"], header["upstream_commit"]) == (bench.upstream.repo, bench.upstream.commit)


# -- simpleqa -------------------------------------------------------------------------------------

SQ_HEADER, SQ_ROWS = _vectors("simpleqa")
SQ_ITEMS = [row for row in SQ_ROWS if row["kind"] == "item"]
SQ_AGGREGATES = [row for row in SQ_ROWS if row["kind"] == "aggregate"]
SQ_LETTER_METRICS = {
    "A": {"correct": 1.0, "incorrect": 0.0, "not_attempted": 0.0},
    "B": {"correct": 0.0, "incorrect": 1.0, "not_attempted": 0.0},
    "C": {"correct": 0.0, "incorrect": 0.0, "not_attempted": 1.0},
}


def test_simpleqa_vectors_are_tied_to_the_pinned_upstream_and_its_grader_settings():
    _assert_header("simpleqa", SQ_HEADER, simpleqa.BENCHMARK)
    assert SQ_HEADER["evidence"] == "executed"
    assert len(SQ_ITEMS) >= 60 and len(SQ_AGGREGATES) >= 5
    for row in SQ_ITEMS:
        request = row["upstream_request"]
        assert request["model"] == simpleqa.OFFICIAL_JUDGE == simpleqa.BENCHMARK.upstream.official_judge
        assert (request["temperature"], request["max_tokens"]) == (simpleqa.GRADER_TEMPERATURE, simpleqa.GRADER_MAX_TOKENS)
    full = [row for row in SQ_ITEMS if "messages" in row["upstream_request"]]
    assert full, "at least one probe keeps upstream's full request"
    for row in full:
        assert simpleqa.grader_messages(row["question"], row["target"], row["predicted_answer"]) == row["upstream_request"]["messages"]
    # The real CSV's whitespace-padded gold targets reach the grader prompt untouched.
    assert any(row["target"] != row["target"].strip() for row in SQ_ITEMS)


@pytest.mark.parametrize("row", SQ_ITEMS, ids=[row["id"] for row in SQ_ITEMS])
def test_simpleqa_grade_sends_upstreams_request_and_parses_its_letter(row):
    messages = simpleqa.grader_messages(row["question"], row["target"], row["predicted_answer"])
    assert _sha(messages) == row["upstream_request"]["messages_sha256"]
    assert simpleqa.grade_letter(row["judge_reply"]) == row["upstream_letter"]

    client = _ScriptedJudge({row["upstream_request"]["messages_sha256"]: row["judge_reply"]})
    case = Case(id=f"simpleqa-{row['case_index']:04d}", payload={"prompt": row["question"]})
    with roles.using_role_clients({"judge": client}):
        got = simpleqa.grade(case, {"text": row["predicted_answer"]}, {"answer": row["target"], "band": "x"})
    assert got == SQ_LETTER_METRICS[row["upstream_letter"]]
    (sent,) = client.requests
    assert (sent.temperature, sent.max_tokens, sent.role) == (simpleqa.GRADER_TEMPERATURE, simpleqa.GRADER_MAX_TOKENS, "judge")


def test_simpleqa_judge_outage_is_unmeasured_not_upstreams_stand_in_grade():
    (row,) = [row for row in SQ_ROWS if row["kind"] == "transport_failure"]
    assert row["upstream_letter"] == "C"  # upstream grades its "No response (bad request)." stand-in
    case = Case(id="simpleqa-0000", payload={"prompt": "Q?"})
    with roles.using_role_clients({"judge": _Outage()}), pytest.raises(ScoringError):
        simpleqa.grade(case, {"text": "answer"}, {"answer": "gold"})


@pytest.mark.parametrize("row", SQ_AGGREGATES, ids=[row["id"] for row in SQ_AGGREGATES])
def test_simpleqa_summary_reproduces_upstreams_aggregate(row):
    rows = [SQ_LETTER_METRICS[letter] for letter in row["letters"]]
    cases = [Case(id=f"c{i}", payload={"prompt": "q"}) for i in range(len(rows))]
    records = {case.id: _graded(metrics) for case, metrics in zip(cases, rows, strict=True)}
    got = simpleqa.summary(cases, {}, records)

    expected = {**row["upstream_aggregate_metrics"], "f1": row["upstream_output_d"]["f1"]}
    assert got == expected
    assert got["accuracy_given_attempted"] == row["upstream_output_d"]["accuracy_given_attempted"]
    # The headline is the plain mean of per-item `correct`: upstream's EvalResult.score.
    assert sum(r["correct"] for r in rows) / len(rows) == pytest.approx(row["upstream_score"], abs=1e-15)
    for name in ("is_correct", "is_incorrect", "is_not_attempted"):
        assert got[name] == pytest.approx(row["upstream_metrics"][name], abs=1e-15)


def test_simpleqa_solver_sees_only_the_question_and_no_abstention_nudge():
    bench = simpleqa.BENCHMARK
    assert "abstain" not in bench.mission.lower() and "unsure" not in bench.mission.lower()
    assert bench.metric == "correct"
    assert bench.scorer_note.startswith("simpleqa: the headline is the mean of per-item `correct`")


class _SimpleQAFormatJudge:
    """A grader in upstream's format: it reads the rendered GRADER_TEMPLATE back and answers with one letter."""

    model_id = "scripted/simpleqa-grader"

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        user = request.messages[-1]["content"]
        tail = user.split("Here is a new example.", 1)[1]
        question = tail.split("Question: ", 1)[1].split("\nGold target: ", 1)[0]
        target = tail.split("\nGold target: ", 1)[1].split("\nPredicted answer: ", 1)[0]
        predicted = tail.split("\nPredicted answer: ", 1)[1].split("\n```\n", 1)[0]
        assert list(request.messages) == simpleqa.grader_messages(question, target, predicted)
        letter = "C" if not predicted.strip() else ("A" if predicted == target else "B")
        return ModelCompletion(text=letter, requested_model=self.model_id, observed_model=self.model_id)


def test_simpleqa_end_to_end_with_an_upstream_format_grader(tmp_path):
    raw = tmp_path / "simpleqa" / "raw"
    raw.mkdir(parents=True)
    with open(raw / "simple_qa_test_set.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["metadata", "problem", "answer"])
        writer.writeheader()
        for i in range(10):
            meta = {"topic": ("Science", "History")[i % 2], "answer_type": "Person", "urls": [f"https://example.org/{i}"]}
            gold = f" Padded gold {i} " if i == 3 else f"Gold-{i}"
            writer.writerow({"metadata": repr(meta), "problem": f"Which entity is record #{i}?", "answer": gold})
    bench = _with_fixture_hashes(simpleqa.BENCHMARK, raw)
    benchmark.ingest(bench, tmp_path)
    answers = dataset.key(tmp_path / "simpleqa")
    assert " Padded gold 3 " in {a["answer"] for a in answers.values()}  # the CSV's spacing is kept for the grader

    report = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=False)
    assert report.passed, [i for i in report.issues if i.severity == "error"]

    grader = _SimpleQAFormatJudge()
    arms = _run_arms(bench, tmp_path, grader)
    assert arms["gold"].metrics["correct"].mean == pytest.approx(1.0)
    assert arms["gold"].upstream["f1"] == pytest.approx(1.0)
    assert arms["empty"].metrics["correct"].mean == pytest.approx(0.0)
    assert arms["empty"].metrics["not_attempted"].mean == pytest.approx(1.0)
    assert arms["empty"].upstream == {
        "is_correct": 0.0,
        "is_incorrect": 0.0,
        "is_not_attempted": 1.0,
        "is_given_attempted": 0.0,
        "accuracy_given_attempted": 0.0,
        "f1": 0.0,
    }
    assert len(grader.requests) == 20  # every answer, the empty ones included, went to the grader once


# -- frames ---------------------------------------------------------------------------------------

FR_HEADER, FR_ROWS = _vectors("frames")


def test_frames_vectors_follow_the_papers_auto_rater_prompt():
    _assert_header("frames", FR_HEADER, frames.BENCHMARK)
    assert FR_HEADER["evidence"] == "read"  # the paper ships no evaluation code
    full = [row for row in FR_ROWS if "messages" in row]
    assert full
    for row in full:
        assert frames.auto_rater_messages(row["question"], row["response"], row["ground_truth"]) == row["messages"]
    assert {row["decision"] for row in FR_ROWS} == {True, False, None}
    assert "ground truth answer is present in the LLM\u2019s response" in frames.AUTO_RATER_TEMPLATE


@pytest.mark.parametrize("row", FR_ROWS, ids=[row["id"] for row in FR_ROWS])
def test_frames_grade_sends_the_auto_rater_prompt_and_reads_its_decision(row):
    messages = frames.auto_rater_messages(row["question"], row["response"], row["ground_truth"])
    assert _sha(messages) == row["messages_sha256"]
    client = _ScriptedJudge({row["messages_sha256"]: row["judge_reply"]})
    case = Case(id=row["case_id"], payload={"prompt": row["question"]})
    with roles.using_role_clients({"judge": client}):
        if row["decision"] is None:
            with pytest.raises(ScoringError):
                frames.grade(case, {"text": row["response"]}, {"answer": row["ground_truth"]})
        else:
            got = frames.grade(case, {"text": row["response"]}, {"answer": row["ground_truth"]})
            assert got == {"accuracy": 1.0 if row["decision"] else 0.0}
    (sent,) = client.requests
    assert (sent.temperature, sent.max_tokens) == (frames.AUTO_RATER_TEMPERATURE, frames.AUTO_RATER_MAX_TOKENS)


def test_frames_slot_filling_never_re_expands_a_response_that_quotes_a_slot():
    messages = frames.auto_rater_messages("Q?", "see <<ground_truth_answer>>", "GOLD")
    assert "- Predicted Answer: see <<ground_truth_answer>>\n- Ground Truth Answer: GOLD\n" in messages[1]["content"]


def test_frames_decision_parse_is_linear_on_hostile_replies():
    import time

    hostile = "decision " * 200_000 + '"' * 100_000
    start = time.perf_counter()
    with pytest.raises(ScoringError):
        frames.parse_decision(hostile)
    assert time.perf_counter() - start < 2.0


class _FramesFormatJudge:
    """An auto-rater in the paper's format: TRUE when the gold answer is contained in the response."""

    model_id = "scripted/frames-auto-rater"

    def complete(self, request: ModelRequest) -> ModelCompletion:
        user = request.messages[-1]["content"]
        response = user.split("\n- Predicted Answer: ", 1)[1].split("\n- Ground Truth Answer: ", 1)[0]
        gold = user.split("\n- Ground Truth Answer: ", 1)[1].split("\n\n===Output Format===", 1)[0]
        decision = "TRUE" if gold and gold in response else "FALSE"
        return ModelCompletion(
            text=f"Explanation: containment check.\nDecision: {decision}", requested_model=self.model_id, observed_model=self.model_id
        )


def test_frames_end_to_end_with_an_auto_rater_in_the_papers_format(tmp_path):
    raw = tmp_path / "frames" / "raw"
    raw.mkdir(parents=True)
    fieldnames = ["", "Prompt", "Answer", "wikipedia_link_1", "wikipedia_link_2", "reasoning_types", "wiki_links"]
    with open(raw / "test.tsv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for i in range(10):
            links = [f"https://en.wikipedia.org/wiki/A_{i}", f"https://en.wikipedia.org/wiki/B_{i}"]
            writer.writerow(
                {
                    "": str(i),
                    "Prompt": f"Multi-hop question #{i}?",
                    "Answer": f"FramesGold-{i}",
                    "wikipedia_link_1": links[0],
                    "wikipedia_link_2": links[1],
                    "reasoning_types": ("Numerical reasoning", "Temporal reasoning | Multiple constraints")[i % 2],
                    "wiki_links": repr(links),
                }
            )
    bench = _with_fixture_hashes(frames.BENCHMARK, raw)
    benchmark.ingest(bench, tmp_path)
    report = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=False)
    assert report.passed, [i for i in report.issues if i.severity == "error"]
    for case in dataset.cases(tmp_path / "frames", split=None):
        assert set(case.payload) == {"prompt", "data"}  # the solver sees the question only (Naive Prompt)

    arms = _run_arms(bench, tmp_path, _FramesFormatJudge())
    assert arms["gold"].metrics["accuracy"].mean == pytest.approx(1.0)
    assert arms["empty"].metrics["accuracy"].mean == pytest.approx(0.0)
    assert arms["gold"].upstream == {}  # the paper's headline is the plain mean accuracy


# -- financebench ---------------------------------------------------------------------------------

FB_HEADER, FB_ROWS = _vectors("financebench")
FB_PROMPTS = {row["financebench_id"]: row for row in FB_ROWS if row["kind"] == "oracle_prompt"}
FB_LABELS = [row for row in FB_ROWS if row["kind"] == "judge_label"]
REAL_FB_RAW = Path(__file__).resolve().parents[1] / "local" / "data" / "financebench" / "raw"


def _fb_notebook(raw: Path, oracle_fstring: str) -> None:
    source = (
        "def get_answer(model, eval_mode, question, context, retriever, retriever_only=False):\n"
        '    if eval_mode == "closedBook":\n'
        '        prompt = f"CLOSED {question}"\n'
        '    elif eval_mode == "oracle_reverse":\n'
        '        prompt = f"REVERSED {context} {question}"\n'
        '    elif eval_mode == "oracle":\n'
        f"        prompt = {oracle_fstring}\n"
        "    return (model.predict(prompt), [])\n"
    )
    notebook = {"cells": [{"cell_type": "code", "source": ["%%capture\n!pip install x"]}, {"cell_type": "code", "source": [source]}]}
    (raw / financebench.NOTEBOOK_FILE).write_text(json.dumps(notebook), encoding="utf-8")


def _fb_rows(n: int) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        doc = f"ACME{i // 2}_2023_10K"
        rows.append(
            {
                "financebench_id": f"financebench_id_{i:05d}",
                "company": f"Acme{i // 2}",
                "doc_name": doc,
                "question_type": ("metrics-generated", "domain-relevant", "novel-generated")[i % 3],
                "question": f"What was FY2023 capex for Acme{i // 2} (item {i})?",
                "answer": f"${100 + i}.00",
                "justification": "From the cash flow statement." if i % 2 else None,
                "evidence": [
                    {"doc_name": doc, "evidence_page_num": 3, "evidence_text": "excerpt", "evidence_text_full_page": f"Page A of {doc}"},
                    {"doc_name": doc, "evidence_page_num": 4, "evidence_text": "excerpt", "evidence_text_full_page": f"Page B of {doc}"},
                ][: 1 + i % 2],
            }
        )
    return rows


def test_financebench_vectors_record_upstreams_oracle_prompts_for_all_150_questions():
    _assert_header("financebench", FB_HEADER, financebench.BENCHMARK)
    assert FB_HEADER["evidence"] == "executed"
    assert len(FB_PROMPTS) == 150
    assert financebench.BENCHMARK.upstream.official_judge == "" and financebench.BENCHMARK.roles[0].official_model == ""


@pytest.mark.skipif(
    not (REAL_FB_RAW / financebench.NOTEBOOK_FILE).is_file(), reason="needs the fetched FinanceBench sources under local/data"
)
def test_financebench_case_prompts_equal_the_prompts_upstreams_notebook_built():
    items = list(financebench.read(REAL_FB_RAW))
    assert len(items) == 150
    for item in items:
        expected = FB_PROMPTS[item.id]
        assert hashlib.sha256(item.prompt.encode("utf-8")).hexdigest() == expected["prompt_sha256"], item.id
        assert len(item.prompt) == expected["prompt_chars"]


def test_financebench_reads_the_oracle_branch_of_the_fetched_notebook(tmp_path):
    _fb_notebook(tmp_path, 'f"Answer: {question} \\n[CTX] {context} [/CTX]"')
    template = financebench.oracle_prompt_template(tmp_path / financebench.NOTEBOOK_FILE)
    assert template == (("text", "Answer: "), ("field", "question"), ("text", " \n[CTX] "), ("field", "context"), ("text", " [/CTX]"))
    evidence = [{"evidence_text_full_page": "P1"}, {"evidence_text_full_page": "P2"}]
    assert financebench.oracle_context(evidence) == "P1\n\nP2"
    # a slot value is inserted once, never re-read as a template
    assert financebench.render_prompt(template, question="{context}", context="C") == "Answer: {context} \n[CTX] C [/CTX]"

    _fb_notebook(tmp_path, 'f"{question!r}"')
    with pytest.raises(ValueError):
        financebench.oracle_prompt_template(tmp_path / financebench.NOTEBOOK_FILE)
    (tmp_path / financebench.NOTEBOOK_FILE).write_text(json.dumps({"cells": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        financebench.oracle_prompt_template(tmp_path / financebench.NOTEBOOK_FILE)


@pytest.mark.parametrize("row", FB_LABELS, ids=[row["id"] for row in FB_LABELS])
def test_financebench_judge_reply_maps_to_upstreams_three_labels(row):
    case = Case(id="financebench_id_00001", payload={"prompt": "oracle prompt"})
    answer = {"answer": "$1,577", "question": "What was FY2018 capex?", "justification": "Cash flow statement."}
    messages = financebench.judge_messages(answer["question"], answer["answer"], answer["justification"], "1577")
    client = _ScriptedJudge({_sha(messages): row["judge_reply"]})
    with roles.using_role_clients({"judge": client}):
        if row["label"] is None:
            with pytest.raises(ScoringError):
                financebench.grade(case, {"text": "1577"}, answer)
            return
        got = financebench.grade(case, {"text": "1577"}, answer)
    assert financebench.parse_label(row["judge_reply"]) == row["label"]
    assert got == {
        "accuracy": float(row["label"] == "Correct Answer"),
        "incorrect": float(row["label"] == "Incorrect Answer"),
        "refusal": float(row["label"] == "Refusal"),
    }
    (sent,) = client.requests
    assert (sent.temperature, sent.max_tokens) == (financebench.JUDGE_TEMPERATURE, financebench.JUDGE_MAX_TOKENS)


def test_financebench_judge_sees_question_gold_justification_and_answer_but_not_the_oracle_prompt():
    with_j = financebench.judge_messages("Q?", "GOLD", "WHY", "ANS")[0]["content"]
    assert "Question: Q?\n\nGold answer: GOLD\n\nGold justification: WHY\n\nModel answer: ANS\n" in with_j
    without = financebench.judge_messages("Q?", "GOLD", "", "ANS")[0]["content"]
    assert "Gold justification" not in without and "Gold answer: GOLD\n\nModel answer: ANS\n" in without


class _FinanceBenchFormatJudge:
    model_id = "scripted/financebench-labeller"

    def complete(self, request: ModelRequest) -> ModelCompletion:
        user = request.messages[-1]["content"]
        gold = user.split("\nGold answer: ", 1)[1].split("\n", 1)[0]
        response = user.split("\nModel answer: ", 1)[1].split("\n\nReply with the label only", 1)[0]
        label = "Refusal" if not response.strip() else ("Correct Answer" if response == gold else "Incorrect Answer")
        return ModelCompletion(text=label, requested_model=self.model_id, observed_model=self.model_id)


def test_financebench_end_to_end_with_a_judge_answering_in_upstreams_labels(tmp_path):
    raw = tmp_path / "financebench" / "raw"
    raw.mkdir(parents=True)
    (raw / financebench.SOURCE_FILE).write_text("\n".join(json.dumps(r) for r in _fb_rows(10)) + "\n", encoding="utf-8")
    _fb_notebook(raw, 'f"Q={question} CTX={context}"')
    bench = _with_fixture_hashes(financebench.BENCHMARK, raw)
    benchmark.ingest(bench, tmp_path)
    report = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=False)
    assert report.passed, [i for i in report.issues if i.severity == "error"]
    answers = dataset.key(tmp_path / "financebench")
    for case in dataset.cases(tmp_path / "financebench", split=None):
        assert case.payload["prompt"].startswith(f"Q={answers[case.id]['question']} CTX=Page A of ")

    arms = _run_arms(bench, tmp_path, _FinanceBenchFormatJudge())
    assert arms["gold"].metrics["accuracy"].mean == pytest.approx(1.0)
    assert arms["empty"].metrics["accuracy"].mean == pytest.approx(0.0)
    assert arms["empty"].metrics["refusal"].mean == pytest.approx(1.0)


# -- offline conformance judges (`Benchmark.conformance_replies`) --------------------------------


def _conformance_outcome(name: str, answer: str) -> Any:
    """What each adapter's own parser reads from its offline conformance judge for one candidate answer."""
    q, gold = "Which river flows through Paris?", "  the Seine "
    if name == "simpleqa":
        reply = simpleqa.conformance_judge(ModelRequest(messages=tuple(simpleqa.grader_messages(q, gold, answer))))
        return simpleqa.grade_letter(reply)
    if name == "frames":
        reply = frames.conformance_judge(ModelRequest(messages=tuple(frames.auto_rater_messages(q, answer, gold))))
        return frames.parse_decision(reply)
    reply = financebench.conformance_judge(ModelRequest(messages=tuple(financebench.judge_messages(q, gold, "Why.", answer))))
    return financebench.parse_label(reply)


@pytest.mark.parametrize(
    ("name", "best", "empty", "wrong"),
    [
        ("simpleqa", "A", "C", "B"),
        ("frames", True, False, False),
        ("financebench", "Correct Answer", "Refusal", "Incorrect Answer"),
    ],
)
def test_conformance_judges_answer_in_upstreams_format_and_track_the_gold_answer(name, best, empty, wrong):
    bench = {"simpleqa": simpleqa, "frames": frames, "financebench": financebench}[name].BENCHMARK
    assert set(bench.conformance_replies) == {"judge"}
    assert _conformance_outcome(name, "  the Seine ") == best
    assert _conformance_outcome(name, "") == empty
    assert _conformance_outcome(name, "the Loire") == wrong
