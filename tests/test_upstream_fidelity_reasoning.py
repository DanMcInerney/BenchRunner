"""Reasoning group: our graders reproduce the upstream evaluators' verdicts on golden vectors.

The vectors in `tests/fixtures/upstream_fidelity/<benchmark>.jsonl` were produced by running each
upstream's own scorer code (see each file's header) on probes built from the real ingested items:
gold answers, near misses, formatting variants, empty and refused outputs and hostile outputs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchrunner import dataset, declarative, score
from benchrunner.dataset import Case
from benchrunner.runner import Record
from benchrunner.sets import arc_agi_2, bbeh, bbh, livebench_reasoning
from benchrunner.types import ScoringError, Status

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
REPO_DATA = Path(__file__).resolve().parent.parent / "local" / "data"


def _vectors(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return header, rows


def _response(row: dict[str, Any]) -> str:
    """A probe response, expanded from its compact `response_spec` ([text, times] parts) when it is long."""
    if "response_spec" in row:
        return "".join(text * times for text, times in row["response_spec"])
    return row["response"]


# -- bbh: lm-evaluation-harness bbh_cot_fewshot ------------------------------------------------------

BBH_HEADER, BBH_ROWS = _vectors("bbh")
BBH_VERDICTS = [row for row in BBH_ROWS if row["kind"] == "verdict"]


def test_bbh_vectors_cover_every_subtask_and_both_verdicts():
    subtasks = {row["case_id"].removeprefix("bbh-").rsplit("-", 1)[0] for row in BBH_VERDICTS}
    assert subtasks == {name for name, _ in bbh.SUBTASK_SHA256}
    assert {row["upstream_exact_match"] for row in BBH_VERDICTS} == {0.0, 1.0}
    assert BBH_HEADER["upstream_commit"] == bbh.LMEVAL_COMMIT == bbh.BENCHMARK.upstream.commit


@pytest.mark.parametrize("row", BBH_VERDICTS, ids=lambda row: row["id"])
def test_bbh_grade_reproduces_lm_eval_verdict(row):
    response = _response(row)
    case = Case(id=row["case_id"], payload={"prompt": "p"})
    started = time.perf_counter()
    extracted = bbh.extract_answer(response)
    measured = bbh.grade(case, {"text": response}, {"final": row["gold"]})
    assert time.perf_counter() - started < 1.0
    expected = row["upstream_filtered"]
    if isinstance(expected, dict):
        assert len(extracted) == expected["len"]
    else:
        assert extracted == expected
    assert measured == {"exact": row["upstream_exact_match"], "score": row["upstream_exact_match"]}


def test_bbh_renders_lm_eval_fewshot_context():
    (sample,) = [row for row in BBH_ROWS if row["kind"] == "prompt_sample"]
    assert bbh.render_prompt(yaml.safe_load(sample["fewshot_yaml"]), sample["question"]) == sample["prompt"]


def test_bbh_ingested_prompts_equal_lm_eval_rendering():
    """Every rendered prompt of the real data hashes to lm-eval's own `fewshot_context` output."""
    raw = REPO_DATA / "bbh" / "raw"
    if not all((raw / src.file).is_file() for src in bbh.SOURCES):
        pytest.skip("bbh raw sources are not fetched in this checkout")
    import hashlib

    (digests,) = [row["sha256_by_subtask"] for row in BBH_ROWS if row["kind"] == "prompt_digests"]
    ours: dict[str, Any] = {}
    for item in bbh.read(raw):
        ours.setdefault(item.answer["subtask"], hashlib.sha256()).update(item.prompt.encode() + b"\x00")
    assert {name: d.hexdigest() for name, d in ours.items()} == digests


def test_bbh_published_split_is_the_split_dataset_write_assigned_to_the_bare_question(tmp_path):
    """Re-rendering prompts with few-shot context must not move any case between dev and heldout."""
    rows = [(subtask, f"{subtask} question {i}\nOptions:\n(A) x\n(B) y") for subtask in ("navigate", "snarks") for i in range(40)]
    pairs = (
        (Case(id=f"bbh-{subtask}-{i:03d}", payload={"prompt": question, "data": {"subtask": subtask}}), {"final": "(A)"})
        for i, (subtask, question) in enumerate(rows)
    )
    dataset.write(tmp_path / "bbh", "bbh", pairs, heldout=bbh.HELDOUT)
    placed = {c.id: c.split for split in ("dev", "heldout") for c in dataset.cases(tmp_path / "bbh", split=split)}
    for i, (subtask, question) in enumerate(rows):
        assert placed[f"bbh-{subtask}-{i:03d}"] == bbh.published_split(subtask, question)
    assert set(placed.values()) == {"dev", "heldout"}


def test_bbh_gold_solver_earns_the_ceiling_under_the_upstream_rule():
    answers = {"bbh-navigate-000": {"final": "No"}, "bbh-dyck_languages-001": {"final": "] } >"}}
    solver = bbh.BENCHMARK.gold_solver(answers)
    for cid, answer in answers.items():
        case = Case(id=cid, payload={"prompt": "p"})
        output = solver.solve_generate(case, data_root=Path(".")).output
        assert bbh.grade(case, output, answer)["exact"] == 1.0


# -- arc_agi_2: arcprize/arc-agi-benchmarking (Attempt parsing + ARCScorer) ---------------------------

ARC_HEADER, ARC_ROWS = _vectors("arc_agi_2")
ARC_ATTEMPTS = [row for row in ARC_ROWS if row["kind"] == "attempt"]


def _arc_cases(tasks: dict[str, dict[str, Any]]) -> tuple[list[Case], dict[str, Any]]:
    """The cases `arc_agi_2.read` would make for these evaluation tasks, with their answer keys."""
    cases, answers = [], {}
    for task_id, task in tasks.items():
        for i, pair in enumerate(task["test"]):
            for attempt in range(1, arc_agi_2.ATTEMPTS + 1):
                cid = f"arc2-eval-{task_id}-t{i}" + ("" if attempt == 1 else f"-a{attempt}")
                data = {"task_id": task_id, "test_index": i, "attempt": attempt, "num_test_pairs": len(task["test"])}
                cases.append(Case(id=cid, payload={"prompt": "p", "data": data}, group=f"arc2-eval-{task_id}", split="heldout"))
                answers[cid] = {"grid": pair["output"], "task_id": task_id, "test_index": i}
    return cases, answers


def _arc_upstream_score(cases: list[Case], answers: dict[str, Any], responses: dict[str, str]) -> float:
    records = {c.id: Record(case=c.id, status=Status.ANSWERED, output={"text": responses[c.id]}) for c in cases}
    scored = score.scored(cases, answers, records, arc_agi_2.grade, arc_agi_2.BENCHMARK.metric, arc_agi_2.summary)
    return scored.upstream["score"]


def test_arc_vectors_pin_the_benchmarks_upstream():
    assert ARC_HEADER["upstream_repo"] == arc_agi_2.BENCHMARK.upstream.repo
    assert ARC_HEADER["upstream_commit"] == arc_agi_2.HARNESS_COMMIT == arc_agi_2.BENCHMARK.upstream.commit
    assert {row["upstream_correct"] for row in ARC_ATTEMPTS} == {True, False}
    assert {row["upstream_null"] for row in ARC_ATTEMPTS} == {True, False}


@pytest.mark.parametrize("row", ARC_ATTEMPTS, ids=lambda row: row["id"])
def test_arc_grade_reproduces_the_harness_attempt_verdict(row):
    """`exact_grid` is ARCScorer's verdict on the Attempt the harness stores; a null attempt has no grid."""
    case = Case(id="arc2-eval-x-t0", payload={"prompt": "p"})
    started = time.perf_counter()
    measured = arc_agi_2.grade(case, {"text": _response(row)}, {"grid": row["gold"]})
    assert time.perf_counter() - started < 1.0
    assert measured["exact_grid"] == measured["score"] == float(row["upstream_correct"])
    if row["upstream_null"]:
        assert measured["valid_grid"] == 0.0
    else:
        assert measured["valid_grid"] == 1.0


def test_arc_summary_reproduces_score_submission_on_the_synthetic_submission():
    (row,) = [row for row in ARC_ROWS if row["kind"] == "aggregate_synthetic"]
    cases, answers = _arc_cases(row["tasks"])
    responses = {}
    for c in cases:
        d = c.payload["data"]
        responses[c.id] = row["submission"][d["task_id"]][d["test_index"]][d["attempt"] - 1]
    assert _arc_upstream_score(cases, answers, responses) == pytest.approx(row["upstream_score"], abs=1e-12)


def test_arc_summary_leaves_out_a_task_with_an_unmeasured_attempt():
    (row,) = [row for row in ARC_ROWS if row["kind"] == "aggregate_synthetic"]
    cases, answers = _arc_cases(row["tasks"])
    records = {}
    for c in cases:
        d = c.payload["data"]
        records[c.id] = Record(case=c.id, status=Status.ANSWERED, output={"text": row["submission"][d["task_id"]][d["test_index"]][d["attempt"] - 1]})
    records["arc2-eval-syn00002-t1-a2"] = Record(case="arc2-eval-syn00002-t1-a2", status=Status.UNANSWERED)
    scored = score.scored(cases, answers, records, arc_agi_2.grade, arc_agi_2.BENCHMARK.metric, arc_agi_2.summary)
    # syn00001 solves its only pair; syn00003 solves both; syn00002 is not scored low, it is left out.
    assert scored.upstream["score"] == pytest.approx(1.0)


def _arc_real_eval_tasks() -> dict[str, dict[str, Any]]:
    import zipfile

    raw = REPO_DATA / "arc_agi_2" / "raw" / arc_agi_2.SOURCE_FILE
    if not raw.is_file():
        pytest.skip("arc_agi_2 raw source is not fetched in this checkout")
    tasks = {}
    with zipfile.ZipFile(raw) as zf:
        for name in sorted(zf.namelist()):
            parts = Path(name).parts
            if name.endswith(".json") and "data" in parts and parts[parts.index("data") + 1] == "evaluation":
                tasks[Path(name).stem] = json.loads(zf.read(name))
    return tasks


def test_arc_summary_reproduces_score_submission_on_all_evaluation_tasks():
    """The 5 two-attempt predictors the harness scored over all 120 evaluation tasks, rebuilt from their rules."""
    import random

    tasks = _arc_real_eval_tasks()
    rng = random.Random(7)

    def wrong(grid):
        return json.dumps([[(grid[0][0] + 1) % 10, *grid[0][1:]], *grid[1:]])

    rules = {
        "single-pair-tasks-attempt1": lambda i, n, g: (json.dumps(g) if n == 1 else wrong(g), wrong(g)),
        "first-pair-attempt2": lambda i, n, g: (wrong(g), json.dumps(g) if i == 0 else "no grid"),
        "alternating-attempts": lambda i, n, g: (json.dumps(g), wrong(g)) if i % 2 == 0 else (wrong(g), f"\\boxed{{{json.dumps(g)}}}"),
        "seeded-random": lambda i, n, g: tuple(json.dumps(g) if rng.random() < 0.4 else wrong(g) for _ in range(2)),
        "all-unparseable": lambda i, n, g: ("I give up.", ""),
    }
    expected = {row["id"].removeprefix("aggregate-"): row for row in ARC_ROWS if row["kind"] == "aggregate_real"}
    assert set(expected) == set(rules)
    cases, answers = _arc_cases(tasks)
    for name, rule in rules.items():
        picks = {(tid, i): rule(i, len(task["test"]), pair["output"]) for tid, task in tasks.items() for i, pair in enumerate(task["test"])}
        responses = {c.id: picks[c.payload["data"]["task_id"], c.payload["data"]["test_index"]][c.payload["data"]["attempt"] - 1] for c in cases}
        assert expected[name]["upstream_total_tasks"] == len(tasks)
        assert _arc_upstream_score(cases, answers, responses) == pytest.approx(expected[name]["upstream_score"], abs=1e-12), name


def test_arc_prompt_is_the_harness_prompt():
    (row,) = [row for row in ARC_ROWS if row["kind"] == "prompt"]
    task = row["task"]
    assert arc_agi_2.format_prompt(task["train"], task["test"][row["pair_index"]]["input"]) == row["prompt"]


def test_arc_ingested_prompts_equal_the_harness_prompts_and_come_in_two_attempts():
    import hashlib

    raw = REPO_DATA / "arc_agi_2" / "raw"
    if not (raw / arc_agi_2.SOURCE_FILE).is_file():
        pytest.skip("arc_agi_2 raw source is not fetched in this checkout")
    (expected,) = [row for row in ARC_ROWS if row["kind"] == "prompt_digest"]
    by_attempt: dict[int, dict[tuple[str, int], str]] = {1: {}, 2: {}}
    for case, _ in arc_agi_2.read(raw):
        if case.split == "heldout":
            d = case.payload["data"]
            by_attempt[d["attempt"]][d["task_id"], d["test_index"]] = case.payload["prompt"]
    assert by_attempt[1] == by_attempt[2]
    assert len(by_attempt[1]) == expected["pairs"]
    digest = hashlib.sha256()
    for key in sorted(by_attempt[1]):
        digest.update(by_attempt[1][key].encode() + b"\x00")
    assert digest.hexdigest() == expected["sha256"]


# -- livebench_reasoning: LiveBench v1 play_a_match_gt (release 2024-11-25) ---------------------------

LB_HEADER, LB_ROWS = _vectors("livebench_reasoning")
LB_VERDICTS = [row for row in LB_ROWS if "upstream_score" in row]


def test_livebench_vectors_pin_the_benchmarks_upstream():
    assert LB_HEADER["upstream_repo"] == livebench_reasoning.BENCHMARK.upstream.repo
    assert LB_HEADER["upstream_commit"] == livebench_reasoning.LIVEBENCH_COMMIT == livebench_reasoning.BENCHMARK.upstream.commit
    assert {row["task"] for row in LB_VERDICTS} == set(livebench_reasoning.TASKS)
    assert {row["upstream_eval_status"] for row in LB_VERDICTS} == {"", "eval_error"}
    assert {row["upstream_score"] for row in LB_VERDICTS} - {0.0, 1.0}  # partial credit occurs


@pytest.mark.parametrize("row", LB_VERDICTS, ids=lambda row: row["id"])
def test_livebench_grade_reproduces_play_a_match_gt(row):
    response = row["gold"] if row.get("response_is_gold") else _response(row)
    case = Case(id=f"lbr-{row['task']}-q", payload={"prompt": "p"})
    answer = {"final": row["gold"], "task": row["task"]}
    started = time.perf_counter()
    if row["upstream_eval_status"] == "eval_error":
        # Upstream's scorer raised (it stores 0 with eval_status "eval_error"): unmeasured here, never 0.
        with pytest.raises(ScoringError):
            livebench_reasoning.grade(case, {"text": response}, answer)
    else:
        measured = livebench_reasoning.grade(case, {"text": response}, answer)
        assert measured == {"score": row["upstream_score"], "exact": float(row["upstream_score"] == 1.0)}
    assert time.perf_counter() - started < 1.0


def test_livebench_single_pass_regexes_match_upstreams_regexes():
    import random
    import re

    rng = random.Random(0)
    tokens = ["<solution>", "</solution>", "\n", "a", "b,", " ", "**", "*", "<think>", "</think>"]
    for _ in range(20_000):
        text = "".join(rng.choice(tokens) for _ in range(rng.randint(0, 14)))
        for opener, closer in (("<solution>", "</solution>"), ("</solution>", "</solution>"), ("**", "**")):
            expected = re.findall(re.escape(opener) + "(.*?)" + re.escape(closer), text)
            assert livebench_reasoning.findall_on_line(text, opener, closer) == expected
        assert livebench_reasoning.strip_think(text) == re.sub("<think>.*?</think>", "", text, flags=re.DOTALL)


@pytest.mark.parametrize(
    "hostile",
    ["<solution>" * 100_000, "</solution>" * 100_000, "**a" * 300_000, "<think>" * 200_000, "**" + "a" * 1_000_000, "\\boxed{" * 100_000, "{" * 1_000_000],
    ids=["solution", "closing", "bold", "think", "bold-run", "boxed", "braces"],
)
def test_livebench_grader_stays_linear_on_hostile_output(hostile):
    for task, gold in (("zebra_puzzle", "1, a, b"), ("spatial", "3"), ("web_of_lies_v2", "yes, no, yes")):
        started = time.perf_counter()
        assert livebench_reasoning.grade(Case(id="q", payload={"prompt": "p"}), {"text": hostile}, {"final": gold, "task": task})["score"] == 0.0
        assert time.perf_counter() - started < 1.0


def test_livebench_summary_is_the_mean_of_task_means():
    answers = {f"c{i}": {"final": gold, "task": task} for i, (task, gold) in enumerate([("spatial", "3"), ("spatial", "4"), ("zebra_puzzle", "a, b")])}
    cases = [Case(id=cid, payload={"prompt": "p", "data": {"task": a["task"]}}) for cid, a in answers.items()]
    texts = {"c0": "**3**", "c1": "**5**", "c2": "<solution>a, x</solution>"}
    records = {cid: Record(case=cid, status=Status.ANSWERED, output={"text": text}) for cid, text in texts.items()}
    bench = livebench_reasoning.BENCHMARK
    got = score.scored(cases, answers, records, bench.grade, bench.metric, bench.summary).upstream
    # spatial 0.5; zebra (0 + 1/2) / 2 = 0.25; category = (0.5 + 0.25) / 2.
    assert got == {"reasoning": pytest.approx(0.375), "spatial": pytest.approx(0.5), "zebra_puzzle": pytest.approx(0.25)}


def test_livebench_release_filter_and_prompts_match_upstream_load_questions():
    import hashlib

    raw = REPO_DATA / "livebench_reasoning" / "raw"
    if not all((raw / src.file).is_file() for src in livebench_reasoning.SOURCES):
        pytest.skip("livebench_reasoning raw source is not fetched in this checkout")
    (release,) = [row for row in LB_ROWS if row.get("kind") == "release_filter"]
    items = list(livebench_reasoning.read(raw))
    qids = sorted(item.id.removeprefix(f"lbr-{item.answer['task']}-") for item in items)
    assert len(qids) == release["count"]
    assert hashlib.sha256("\n".join(qids).encode()).hexdigest() == release["sha256"]
    turns = {str(row["question_id"]): row["turns"][0] for row in declarative.read_records(raw, "test.parquet")}
    assert all(item.prompt == turns[item.id.removeprefix(f"lbr-{item.answer['task']}-")] for item in items)


# -- bbeh: google-deepmind/bbeh evaluate.py + the paper's adjusted harmonic mean ----------------------

BBEH_HEADER, BBEH_ROWS = _vectors("bbeh")
BBEH_VERDICTS = [row for row in BBEH_ROWS if "upstream_correct" in row]


def test_bbeh_vectors_pin_the_benchmarks_upstream():
    assert BBEH_HEADER["upstream_repo"] == bbeh.BENCHMARK.upstream.repo
    assert BBEH_HEADER["upstream_commit"] == bbeh.BBEH_COMMIT == bbeh.BENCHMARK.upstream.commit
    assert {row["upstream_correct"] for row in BBEH_VERDICTS} == {True, False}
    assert len({row["id"].split("-")[0] for row in BBEH_VERDICTS}) == 23


@pytest.mark.parametrize("row", BBEH_VERDICTS, ids=lambda row: row["id"])
def test_bbeh_grade_reproduces_evaluate_correctness(row):
    response = _response(row)
    started = time.perf_counter()
    prediction = bbeh.preprocess_sample(response)
    measured = bbeh.grade(Case(id="bbeh-x-0000", payload={"prompt": "p"}), {"text": response}, {"final": row["target"], "task": "x"})
    assert time.perf_counter() - started < 1.0
    expected = row["upstream_prediction"]
    assert (prediction if isinstance(expected, str) else {"len": len(prediction)}) == expected
    assert measured == {"exact": float(row["upstream_correct"]), "score": float(row["upstream_correct"])}


@pytest.mark.parametrize("row", [row for row in BBEH_ROWS if row.get("kind") == "paper_harmonic_mean"], ids=lambda row: row["id"])
def test_bbeh_adjusted_harmonic_mean_reproduces_the_papers_table(row):
    """Table 2's BBEH row follows from its per-task accuracies with +1 added (and not subtracted again)."""
    accuracies = [pct / 100 for pct in row["task_accuracy_pct"]]
    assert len(accuracies) == 23
    assert round(bbeh.adjusted_harmonic_mean_pct(accuracies), 1) == row["bbeh_pct"]


def test_bbeh_prompt_carries_the_papers_suffix_and_keeps_the_published_split(tmp_path):
    rows = [(task, f"{task} question {i}?\n") for task in ("hyperbaton", "linguini") for i in range(40)]
    pairs = (
        (Case(id=f"bbeh-{task}-{i:04d}", payload={"prompt": question.strip(), "data": {"task": task}}), {"final": "x", "task": task})
        for i, (task, question) in enumerate(rows)
    )
    dataset.write(tmp_path / "bbeh", "bbeh", pairs, heldout=bbeh.HELDOUT)
    placed = {c.id: c.split for split in ("dev", "heldout") for c in dataset.cases(tmp_path / "bbeh", split=split)}
    for i, (task, question) in enumerate(rows):
        assert placed[f"bbeh-{task}-{i:04d}"] == bbeh.published_split(task, question)
    assert set(placed.values()) == {"dev", "heldout"}
    assert bbeh.render_prompt("Q?\n").endswith('For example, "The answer is: (a)".')


def test_bbeh_gold_solver_earns_the_ceiling_even_on_targets_ending_in_a_period():
    for target in ("He really cried.", "(A)", "yes, no, unknown", "404.0", "[]"):
        assert bbeh.evaluate_correctness(bbeh.gold_answer_text(target), target)
