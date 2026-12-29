"""Closed multiple-choice adapters reproduce their upstream evaluators (group `closed_mc`).

Upstream evaluators read a letter (or a label, a step index, a verdict) out of a free-text generation; a
closed BenchRunner solver returns option probabilities instead. Each adapter therefore exposes upstream's
decision rule as a solver-side helper (`upstream_choice`) and these tests replay golden vectors produced
by upstream's own code (`tests/fixtures/upstream_fidelity/<benchmark>.jsonl`) through that helper, the
adapter's real `grade` and the real `score.scored` pipeline, requiring agreement on every probe.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchrunner import closed, score
from benchrunner.dataset import Case
from benchrunner.runner import Record
from benchrunner.sets import (
    agieval,
    arc_challenge,
    bea,
    chembench,
    contractnli,
    longbench_v2,
    maud,
    medqa,
    medxpert,
    mmlu_pro,
    opc,
    processbench,
    supergpqa,
    tabfact,
)
from benchrunner.types import ScoringError, Status

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _vectors(name: str, bench: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    pin = bench.upstream
    assert (header["benchmark"], header["upstream_repo"], header["upstream_commit"]) == (name, pin.repo, pin.commit)
    assert header["scorer_symbol"] == pin.scorer_symbol
    return header, rows


def _mc_case(cid: str, n_options: int, gold: int, data: dict[str, Any] | None = None) -> tuple[Case, Any]:
    return closed.pair(cid, "", [("q", [f"option {i}" for i in range(n_options)], gold)], group=cid, data=data, fixed=True)


def _scored(bench: Any, cases: list[Case], answers: dict[str, Any], outputs: dict[str, Any]) -> score.Scored:
    records = {
        cid: Record(case=cid, status=Status.ANSWERED, output=out) if out is not None else Record(case=cid, status=Status.DECLINED)
        for cid, out in outputs.items()
    }
    return score.scored(cases, answers, records, bench.grade, bench.metric, bench.summary, scale=bench.scale)


# -- mmlu_pro -------------------------------------------------------------------------------


def test_mmlu_pro_extraction_and_verdicts_match_upstream_evaluate_from_api():
    _, rows = _vectors("mmlu_pro", mmlu_pro.BENCHMARK)
    probes = [row for row in rows if "probe" in row]
    assert len(probes) >= 200 and all(row["prompt_matches_payload"] for row in probes)
    assert {row["probe"] for row in probes} >= {"empty", "refusal", "beyond_options", "hostile_padding", "gold_bold"}
    for row in probes:
        assert mmlu_pro.extract_answer(row["response"].replace("**", "")) == row["upstream_pred"], row["id"]
        case, key = _mc_case(row["id"], row["n_options"], row["gold_index"])
        probs = mmlu_pro.upstream_choice(row["response"], row["n_options"])
        got = mmlu_pro.BENCHMARK.grade(case, None if probs is None else {"probs": [probs]}, key)["correct"]
        assert got == pytest.approx(row["upstream_score"]), row["id"]


def test_mmlu_pro_summary_is_upstream_save_summary():
    _, rows = _vectors("mmlu_pro", mmlu_pro.BENCHMARK)
    want = next(row for row in rows if row["id"] == "aggregate/save_summary")["upstream_summary"]
    cases, answers, outputs = [], {}, {}
    for row in rows:
        if "probe" not in row or row["upstream_pred"] is None:
            continue
        case, key = _mc_case(row["id"], row["n_options"], row["gold_index"], {"category": row["category"]})
        cases.append(case)
        answers[case.id] = key
        probs = mmlu_pro.upstream_choice(row["response"], row["n_options"])
        outputs[case.id] = None if probs is None else {"probs": [probs]}
    sc = _scored(mmlu_pro.BENCHMARK, cases, answers, outputs)
    assert sc.upstream["acc"] == pytest.approx(want["total"]["acc"])
    assert sc.metrics["correct"].mean == pytest.approx(want["total"]["acc"])
    for category, got in want.items():
        if category != "total":
            assert sc.upstream[f"acc_{category.replace(' ', '_')}"] == pytest.approx(got["acc"]), category


def test_mmlu_pro_prompt_is_upstream_single_request_prompt():
    _, rows = _vectors("mmlu_pro", mmlu_pro.BENCHMARK)
    syn = next(row for row in rows if row["id"] == "prompt/synthetic")
    options = mmlu_pro.upstream_options({"options": syn["options"]})
    assert mmlu_pro.upstream_prompt(syn["category"], syn["exemplars"], syn["question"], options) == syn["upstream_prompt"]


def test_mmlu_pro_sample_is_test_only_proportional_and_keeps_earlier_heldout_cases():
    rows = [{"question_id": i, "category": cat} for cat, size in (("law", 1100), ("history", 380), ("math", 1350)) for i in range(size)]
    for k, row in enumerate(rows):
        row["question_id"] = k
    picked = mmlu_pro.chosen(rows)
    held = [row for row, split in picked if split == "heldout"]
    dev = [row for row, split in picked if split == "dev"]
    assert len(held) == mmlu_pro.HELDOUT_TRIALS and len(dev) == mmlu_pro.DEV_TRIALS
    share = {cat: sum(r["category"] == cat for r in held) / len(held) for cat in ("law", "history", "math")}
    assert share == pytest.approx({"law": 1100 / 2830, "history": 380 / 2830, "math": 1350 / 2830}, abs=1e-3)
    assert not {id(r) for r in held} & {id(r) for r in dev}
    # The first 100 ranked questions of each category (the earlier heldout split) never land in dev.
    from benchrunner.dataset import rank

    for cat in ("law", "history", "math"):
        ranked = sorted((r for r in rows if r["category"] == cat), key=lambda r: rank(mmlu_pro._name(r), "draw"))
        assert not {id(r) for r in ranked[:100]} & {id(r) for r in dev}


# -- chembench ------------------------------------------------------------------------------


def _chembench_key(row: dict[str, Any]) -> dict[str, Any]:
    if row["kind"] == "mcq":
        return {"kind": "mcq", "target_scores": row["target_scores"]}
    return {"kind": "numeric", "target": row["target"]}


def _chembench_upstream_metrics(up: dict[str, Any]) -> dict[str, float]:
    """Upstream's verdict for one reply: a refusal leaves `metrics = {}` (counted 0); a crash in `run_regex` is scored 0."""
    if "crash" in up:
        return {"correct": 0.0, "refused": 0.0, "llm_extraction": 1.0}
    if up["triggered_refusal"]:
        return {"correct": 0.0, "refused": 1.0, "llm_extraction": 0.0}
    return {"correct": float(up["all_correct"]), "refused": 0.0, "llm_extraction": float(up["would_extract"])}


def test_chembench_replies_match_upstream_process_single_result():
    _, rows = _vectors("chembench", chembench.BENCHMARK)
    replies = [row for row in rows if row["id"].startswith("reply/")]
    seen: dict[str, int] = {}
    for row in replies:
        up = row["upstream"]
        got = chembench.BENCHMARK.grade(Case(id=row["id"], payload={"prompt": ""}), {"text": row["text"]}, _chembench_key(row))
        assert got == _chembench_upstream_metrics(up), (row["id"], row["text"], up)
        if "crash" in up:
            # prepare_mcq_answer returned None and upstream's run_regex raised; the adapter scores the reply 0.
            assert chembench.mcq_answer(row["text"], len(row["target_scores"]))[0] is None
        elif row["kind"] == "mcq" and not up["triggered_refusal"]:
            assert (chembench.mcq_answer(row["text"], len(row["target_scores"]))[0] or []) == (up["parsed_output"] or []), row["id"]
        outcome = f"{row['kind']}:{up.get('all_correct')}:{up.get('would_extract')}"
        if "crash" in up or up["triggered_refusal"]:
            outcome = "crash" if "crash" in up else "refused"
        seen[outcome] = seen.get(outcome, 0) + 1
        if row["kind"] == "numeric" and isinstance(up.get("parsed_output"), dict) and "float_error" in up["parsed_output"]:
            seen["numeric:unusable"] = seen.get("numeric:unusable", 0) + 1
    assert len(replies) >= 500
    for outcome in (
        "crash",
        "refused",
        "mcq:1:False",
        "mcq:0:True",
        "numeric:1:False",
        "numeric:0:True",
        "numeric:0:False",
        "numeric:unusable",
    ):
        assert seen.get(outcome, 0) >= 3, (outcome, seen)


def test_chembench_reference_replies_credit_every_numeric_target_but_the_non_positive_ones():
    _, rows = _vectors("chembench", chembench.BENCHMARK)
    refs = [row for row in rows if row["id"].startswith("reference/")]
    assert len(refs) == 243
    for row in refs:
        key = _chembench_key(row)
        assert chembench.reference_reply(key) == row["text"]
        got = chembench.BENCHMARK.grade(Case(id=row["id"], payload={"prompt": ""}), {"text": row["text"]}, key)["correct"]
        assert got == row["upstream"]["all_correct"], row["id"]
        assert got == float(float(row["target"]) > 0)  # tolerance 0.01 * target: nothing beats a tolerance <= 0
    assert sum(1 for row in refs if row["upstream"]["all_correct"] == 0) == chembench.BENCHMARK.uncredited_references == 12


def test_chembench_prompts_are_upstream_instruction_prompts_after_post_processing():
    _, rows = _vectors("chembench", chembench.BENCHMARK)
    prompts = [row for row in rows if row["id"].startswith("prompt/")]
    assert {row["kind"] for row in prompts} == {"mcq", "numeric"} and all(row["ingested_prompt_matches"] for row in prompts)
    for row in prompts:
        got = chembench.upstream_prompt(row["input"], row["options"]) if row["kind"] == "mcq" else chembench.numeric_prompt(row["input"])
        assert got == row["upstream_prompt"], row["id"]
    assert any("\\ce{" in row["input"] or "$" in row["input"] for row in prompts if row["kind"] == "numeric")


def test_chembench_summary_is_upstream_save_topic_reports():
    _, rows = _vectors("chembench", chembench.BENCHMARK)
    replies = {row["id"]: row for row in rows if row["id"].startswith("reply/")}
    for group in (row for row in rows if row["id"].startswith("summary/")):
        cases, answers, outputs = [], {}, {}
        for member in group["members"]:
            row = replies[member["reply"]]
            case = Case(id=row["id"], payload={"prompt": "", "data": {"subfield": member["topic"]}})
            cases.append(case)
            answers[case.id] = _chembench_key(row)
            outputs[case.id] = {"text": row["text"]}
        sc = _scored(chembench.BENCHMARK, cases, answers, outputs)
        assert sc.upstream == pytest.approx(group["upstream"]), group["id"]


def test_chembench_grader_stays_linear_on_replies_that_make_upstreams_regexes_backtrack():
    import time

    n = 200_000
    hostile = [
        "1" * n + "a",  # NUM_REGEX: quadratic
        "[ANSWER]" + " " * n + "x",  # FLOATQ_REGEX_TEMPLATE_1: cubic
        "[ANSWER]" + "A, " * (n // 3) + "1",  # MCQ_REGEX_TEMPLATE_1: quadratic
        "[ANSWER]9^99999999x10^99999999[/ANSWER]",  # an integer power upstream would compute
        "[ANSWER]e-" + "9" * 5000 + "[/ANSWER]",
    ]
    case = Case(id="c", payload={"prompt": ""})
    for text in hostile:
        for key in ({"kind": "mcq", "target_scores": {"A": 1, "B": 0}}, {"kind": "numeric", "target": "5"}):
            started = time.perf_counter()
            assert chembench.BENCHMARK.grade(case, {"text": text}, key)["correct"] == 0.0
            assert time.perf_counter() - started < 2.0, text[:40]


def _chembench_rows() -> dict[str, list[dict[str, Any]]]:
    def row(uuid: str, question: str, target_scores: dict[str, int] | None = None, target: str | None = None) -> dict[str, Any]:
        mcq = target_scores is not None
        return {
            "uuid": uuid,
            "name": uuid,
            "description": "",
            "subfield": "topic",
            "metrics": ["multiple_choice_grade"] if mcq else ["exact_str_match", "mae", "mse"],
            "examples": [{"input": question, "target": target, "target_scores": json.dumps(target_scores) if mcq else None}],
        }

    out: dict[str, list[dict[str, Any]]] = {}
    for s, (subfield, _) in enumerate(chembench.SUBFIELDS):
        rows = [row(f"m-{s}-{j}", f"Which $x_{j}$ in {subfield}?", {f"\\ce{{A{j}}}": 1, f"B{j}": 0, f"C{j}": j % 2}) for j in range(12)]
        rows.append(row(f"m-{s}-0", f"A duplicated uuid in {subfield}", {"yes": 1, "no": 0}))  # upstream ID clash: suffixed
        rows += [row(f"n-{s}-{j}", f"Compute $y_{j}$ in {subfield}.", target=str(j - 1)) for j in range(4)]
        out[subfield] = rows
    return out


def test_chembench_keeps_every_earlier_multiple_choice_id_and_split_and_adds_the_numeric_questions(tmp_path: Path):
    import dataclasses

    import pyarrow as pa
    import pyarrow.parquet as pq

    from benchrunner import benchmark, dataset

    raw = tmp_path / "chembench" / "raw"
    raw.mkdir(parents=True)
    tables = _chembench_rows()
    for subfield, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), raw / f"{subfield}.parquet")
    sources = tuple(src.model_copy(update={"sha256": dataset.sha256(raw / src.file)}) for src in chembench.BENCHMARK.sources)
    benchmark.ingest(dataclasses.replace(chembench.BENCHMARK, sources=sources), tmp_path)
    directory = tmp_path / "chembench"
    split_of = {case.id: split for split in ("dev", "heldout") for case in dataset.cases(directory, split=split)}
    key = dataset.key(directory)

    # The closed adapter's cases, rebuilt as it built them: their content hash fixed their split.
    for s, (subfield, rows) in enumerate(tables.items()):
        for idx, r in enumerate(row for row in rows if "multiple_choice_grade" in row["metrics"]):
            cid = r["uuid"] if idx < 12 else f"{r['uuid']}-12"
            ex = r["examples"][0]
            options = list(json.loads(ex["target_scores"]))
            case, _ = closed.pair(
                cid,
                chembench.post_process_prompts(ex["input"]).strip(),
                [
                    (
                        "Which option or options are correct?",
                        [chembench.post_process_prompts(o).strip() for o in options],
                        [0.0] * len(options),
                    )
                ],
                group=cid,
                band=subfield,
                data={"subfield": subfield, "topic": "topic", "upstream_prompt": chembench.upstream_prompt(ex["input"], options)},
                fixed=True,
            )
            content = dataset.public_content(case.payload)
            fraction = int.from_bytes(hashlib.blake2b(content.encode(), digest_size=8).digest(), "big") / 2**64
            assert split_of[cid] == ("heldout" if fraction < 0.75 else "dev"), cid
            assert key[cid]["kind"] == "mcq"
        for j in range(4):
            assert key[f"n-{s}-{j}"] == {"kind": "numeric", "target": str(j - 1), "band": subfield}
    assert len(split_of) == 9 * (13 + 4)
    gold = chembench.BENCHMARK.gold_solver(key)
    credited = [
        chembench.BENCHMARK.grade(case, gold.solve_generate(case, data_root=tmp_path).output, key[case.id])["correct"]
        for split in ("dev", "heldout")
        for case in dataset.cases(directory, split=split)
    ]
    assert credited.count(0.0) == 9 * 2  # targets -1 and 0


# -- agieval --------------------------------------------------------------------------------


def test_agieval_few_shot_parse_and_verdicts_match_upstream_post_process():
    _, rows = _vectors("agieval", agieval.BENCHMARK)
    probes = [row for row in rows if "probe" in row]
    assert len({row["task"] for row in probes}) == 8 and len(probes) >= 250
    for row in probes:
        assert agieval.parse_answer(row["response"]) == row["upstream_parse"], row["id"]
        case, key = _mc_case(row["id"], row["n_options"], row["gold_index"])
        probs = agieval.upstream_choice(row["response"], row["n_options"])
        got = agieval.BENCHMARK.grade(case, None if probs is None else {"probs": [probs]}, key)["correct"]
        assert got == float(row["upstream_correct"]), row["id"]


def test_agieval_summary_is_upstream_english_average_with_rounded_task_accuracies():
    _, rows = _vectors("agieval", agieval.BENCHMARK)
    want = next(row for row in rows if row["id"] == "aggregate/english_average")
    cases, answers, outputs = [], {}, {}
    for row in rows:
        if "probe" not in row:
            continue
        case, key = _mc_case(row["id"], row["n_options"], row["gold_index"], {"exam": row["task"]})
        cases.append(case)
        answers[case.id] = key
        probs = agieval.upstream_choice(row["response"], row["n_options"])
        outputs[case.id] = None if probs is None else {"probs": [probs]}
    sc = _scored(agieval.BENCHMARK, cases, answers, outputs)
    assert sc.upstream["english_qa_average"] == pytest.approx(want["upstream_average"], abs=1e-12)
    for task, text in want["task_accuracy_strings"].items():
        assert f"{sc.upstream[f'{task}_accuracy']:.2%}" == text


def test_agieval_prompts_pin_upstream_few_shot_chat():
    _, rows = _vectors("agieval", agieval.BENCHMARK)
    pinned = next(row for row in rows if row["id"] == "prompts/all_cases")
    assert pinned["cases_compared"] == 2546 and pinned["mismatches"] == 0
    assert {exam for exam, _ in agieval.EXAMS} == set(pinned["n_shot"])


def test_agieval_messages_match_upstream_loader_on_a_synthetic_prompt_file(tmp_path):
    _, rows = _vectors("agieval", agieval.BENCHMARK)
    syn = next(row for row in rows if row["id"] == "prompts/synthetic_csv")
    (tmp_path / "p.csv").write_text(syn["csv"], encoding="utf-8")
    for case in syn["cases"]:
        demos = agieval.demonstrations(tmp_path / "p.csv", case["task"])
        assert agieval.upstream_messages(demos, case["line"]) == case["messages"], case["task"]


# -- longbench_v2 ---------------------------------------------------------------------------


def _longbench_probe_output(row: dict[str, Any]) -> dict[str, Any] | None:
    probs = longbench_v2.upstream_choice(row["response"])
    return None if probs is None else {"probs": [probs]}


def test_longbench_v2_extraction_and_verdicts_match_upstream_get_pred():
    _, rows = _vectors("longbench_v2", longbench_v2.BENCHMARK)
    probes = [row for row in rows if "probe" in row]
    assert len(probes) >= 230
    for row in probes:
        if not row["upstream_scored"]:
            # get_pred skips an empty reply (re-queried on the next run): never a wrong answer.
            with pytest.raises(ValueError):
                longbench_v2.upstream_choice(row["response"])
            continue
        assert longbench_v2.extract_answer(row["response"].strip()) == row["upstream_pred"], row["id"]
        case, key = _mc_case(row["id"], 4, row["gold_index"])
        got = longbench_v2.BENCHMARK.grade(case, _longbench_probe_output(row), key)["correct"]
        assert got == float(row["upstream_judge"]), row["id"]


def test_longbench_v2_summary_is_upstream_result_py():
    _, rows = _vectors("longbench_v2", longbench_v2.BENCHMARK)
    want = next(row for row in rows if row["id"] == "aggregate/result_py")
    cases, answers, outputs = [], {}, {}
    for row in rows:
        if "probe" in row and row["upstream_scored"] and row["in_aggregate"]:
            case, key = _mc_case(row["id"], 4, row["gold_index"], {"difficulty": row["difficulty"], "length": row["length"]})
            cases.append(case)
            answers[case.id] = key
            outputs[case.id] = _longbench_probe_output(row)
    sc = _scored(longbench_v2.BENCHMARK, cases, answers, outputs)
    names = {"Overall": "overall", "Easy": "easy", "Hard": "hard", "Short": "short", "Medium": "medium", "Long": "long"}
    for column, value in zip(want["columns"], want["upstream_values"], strict=True):
        assert round(100 * sc.upstream[names[column]], 1) == value, column


def test_longbench_v2_prompt_is_upstream_0shot_prompt():
    _, rows = _vectors("longbench_v2", longbench_v2.BENCHMARK)
    pinned = next(row for row in rows if row["id"] == "prompts/all_cases")
    assert pinned == {"id": "prompts/all_cases", "cases_compared": 503, "mismatches": 0}
    syn = next(row for row in rows if row["id"] == "prompts/synthetic")
    item = syn["item"]
    choices = [item[f"choice_{letter}"] for letter in "ABCD"]
    assert longbench_v2.upstream_prompt(item["context"], item["question"], choices) == syn["upstream_prompt"]
    # The payload keeps `$DOC$` and stores the stripped context once, as the evidence.
    template = longbench_v2.upstream_prompt("$DOC$", item["question"], choices)
    assert template.replace("$DOC$", item["context"].strip()) == syn["upstream_prompt"]


# -- medqa ----------------------------------------------------------------------------------


def test_medqa_selection_and_verdicts_match_upstream_extract_answers():
    _, rows = _vectors("medqa", medqa.BENCHMARK)
    probes = [row for row in rows if "probe" in row]
    assert len(probes) >= 280
    for row in probes:
        assert medqa.answer_to_selection(row["confidences"]) == row["upstream_selection"], row["id"]
        case, key = _mc_case(row["id"], 4, row["gold_index"])
        output = {"probs": [row["confidences"]]}
        if "crash" in row["upstream"]:
            # Upstream crashes when no confidence is above 0: no verdict, never a 0.
            with pytest.raises(ScoringError):
                medqa.BENCHMARK.grade(case, output, key)
            continue
        assert medqa.BENCHMARK.grade(case, output, key)["correct"] == float(row["upstream"]["num_corrects"]), row["id"]


def test_medqa_summary_is_upstream_accuracy():
    _, rows = _vectors("medqa", medqa.BENCHMARK)
    want = next(row for row in rows if row["id"] == "aggregate/extract_answers")
    cases, answers, outputs = [], {}, {}
    for line, gold, confidences in zip(want["lines"], want["gold_indices"], want["confidences"], strict=True):
        case, key = _mc_case(f"medqa-line{line}", 4, gold)
        cases.append(case)
        answers[case.id] = key
        outputs[case.id] = {"probs": [confidences]}
    sc = _scored(medqa.BENCHMARK, cases, answers, outputs)
    upstream = want["upstream"]
    assert sc.upstream == {"accuracy": pytest.approx(upstream["num_corrects"] / upstream["n"])}
    assert f"{sc.upstream['accuracy'] * 100:.1f}" == upstream["printed"]


# -- medxpert -------------------------------------------------------------------------------


def _medxpert_output(row: dict[str, Any]) -> dict[str, Any] | None:
    probs = medxpert.upstream_choice(row["response"], row["n_options"])
    return None if probs is None else {"probs": [probs]}


def test_medxpert_answer_cleansing_and_verdicts_match_upstream_complete_item():
    _, rows = _vectors("medxpert", medxpert.BENCHMARK)
    probes = [row for row in rows if "probe" in row]
    assert len(probes) >= 380
    for row in probes:
        assert medxpert.answer_cleansing(row["response"].strip(), row["n_options"]) == row["upstream_prediction"], row["id"]
        case, key = _mc_case(row["id"], row["n_options"], row["gold_index"])
        assert medxpert.BENCHMARK.grade(case, _medxpert_output(row), key)["correct"] == float(row["upstream_correct"]), row["id"]


def test_medxpert_summary_is_upstream_eval_notebook_text_split():
    _, rows = _vectors("medxpert", medxpert.BENCHMARK)
    want = next(row for row in rows if row["id"] == "aggregate/eval_ipynb")
    by_id = {row["id"]: row for row in rows if "probe" in row}
    cases, answers, outputs = [], {}, {}
    for probe_id in want["probe_ids"]:
        row = by_id[probe_id]
        case, key = _mc_case(probe_id, row["n_options"], row["gold_index"], {"question_type": row["question_type"]})
        cases.append(case)
        answers[case.id] = key
        outputs[case.id] = _medxpert_output(row)
    sc = _scored(medxpert.BENCHMARK, cases, answers, outputs)
    names = {"overall": "accuracy", "Reasoning": "reasoning_accuracy", "Understanding": "understanding_accuracy"}
    assert set(sc.upstream) == set(names.values())
    for name, (correct, total, printed) in want["upstream"].items():
        assert sc.upstream[names[name]] == pytest.approx(correct / total)
        assert f"{sc.upstream[names[name]]:.2%}" == printed


def test_medxpert_prompts_pin_upstream_zero_shot_cot():
    _, rows = _vectors("medxpert", medxpert.BENCHMARK)
    pinned = next(row for row in rows if row["id"] == "prompts/all_cases")
    assert pinned == {"id": "prompts/all_cases", "cases_compared": 2450, "mismatches": 0}
    assert medxpert.upstream_messages(" Q?\nAnswer Choices: (A) x (B) y ") == [
        {"role": "system", "content": "You are a helpful medical assistant."},
        {"role": "user", "content": "Q: Q?\nAnswer Choices: (A) x (B) y\nA: Let's think step by step."},
    ]
    assert medxpert.trigger(10) == "Therefore, among A through J, the answer is"


# -- supergpqa ------------------------------------------------------------------------------


def _supergpqa_probes() -> tuple[list[dict[str, Any]], dict[str, list[str]], list[dict[str, Any]]]:
    _, rows = _vectors("supergpqa", supergpqa.BENCHMARK)
    options = {row["id"].removeprefix("case/"): row["options"] for row in rows if row["id"].startswith("case/")}
    return [row for row in rows if "probe" in row], options, rows


def test_supergpqa_patterns_are_upstream_eval_py_strings():
    _, _, rows = _supergpqa_probes()
    pinned = next(row for row in rows if row["id"] == "patterns/eval_py")
    assert supergpqa.label_patterns(pinned["placeholder"]) == pinned["extract_option_labels"]
    assert supergpqa.content_patterns(pinned["placeholder"]) == pinned["extract_option_content"]


def test_supergpqa_extraction_and_verdicts_match_upstream_eval_main():
    probes, options, _ = _supergpqa_probes()
    assert len(probes) >= 330
    for row in probes:
        opts = options[row["case_id"]]
        assert supergpqa.upstream_prediction(row["response"], opts) == row["upstream_extracted"], row["id"]
        probs = supergpqa.upstream_choice(row["response"], opts)
        case, key = _mc_case(row["id"], len(opts), row["gold_index"])
        got = supergpqa.BENCHMARK.grade(case, None if probs is None else {"probs": [probs]}, key)["correct"]
        assert got == float(row["upstream_status"] == "correct"), row["id"]


def test_supergpqa_summary_is_upstream_overall_rows():
    probes, options, rows = _supergpqa_probes()
    want = next(row for row in rows if row["id"] == "aggregate/main")
    cases, answers, outputs = [], {}, {}
    for row in probes:
        data = {key: row[key] for key in ("discipline", "field", "subfield", "difficulty")}
        case, key = _mc_case(row["id"], len(options[row["case_id"]]), row["gold_index"], data)
        cases.append(case)
        answers[case.id] = key
        probs = supergpqa.upstream_choice(row["response"], options[row["case_id"]])
        outputs[case.id] = None if probs is None else {"probs": [probs]}
    sc = _scored(supergpqa.BENCHMARK, cases, answers, outputs)
    assert sc.upstream["overall_sample"] == pytest.approx(want["json"]["accuracy"])
    for difficulty in ("easy", "middle", "hard"):
        assert sc.upstream[f"{difficulty}_sample"] == pytest.approx(want["json"][f"accuracy_{difficulty}"])
    excel = want["excel_overall"]
    for level in ("sample", "subfield", "field", "discipline"):
        assert f"{sc.upstream[f'overall_{level}']:.2%}" == excel[f"Accuracy: Overall ({level}-wise)"], level


def test_supergpqa_prompt_is_upstream_zero_shot_prompt():
    _, _, rows = _supergpqa_probes()
    pinned = next(row for row in rows if row["id"] == "prompts/all_cases")
    assert pinned == {"id": "prompts/all_cases", "cases_compared": 26529, "mismatches": 0}


@pytest.mark.slow
def test_supergpqa_extraction_is_bounded_like_upstream_safe_regex_search(monkeypatch):
    import time

    # Upstream's patterns backtrack exponentially on runs like these; upstream gives up after 5 s per search.
    monkeypatch.setattr(supergpqa, "REGEX_TIMEOUT_S", 0.5)
    started = time.monotonic()
    assert supergpqa.upstream_prediction("Answer: " + "(" * 60 + "x", ["p", "q", "r", "s"]) is None
    assert supergpqa.upstream_prediction("The answer is " + "*" * 30 + "B" + "*" * 30, ["p", "q", "r", "s"]) == "B"
    assert time.monotonic() - started < 30


# -- arc_challenge --------------------------------------------------------------------------


def test_arc_challenge_tie_split_credit_matches_upstream_calculate_accuracy():
    _, rows = _vectors("arc_challenge", arc_challenge.BENCHMARK)
    probes = [row for row in rows if "probe" in row]
    assert len(probes) >= 400
    cases, answers, outputs, credits = [], {}, {}, []
    for row in probes:
        assert arc_challenge.upstream_prediction(row["probs"], row["labels"]) == row["prediction"], row["id"]
        case, key = _mc_case(row["id"], len(row["labels"]), row["gold_index"])
        output = {"probs": [row["probs"]]}
        assert arc_challenge.BENCHMARK.grade(case, output, key)["correct"] == pytest.approx(row["upstream_credit"]), row["id"]
        cases.append(case)
        answers[case.id] = key
        outputs[case.id] = output
        credits.append(row["upstream_credit"])
    sc = _scored(arc_challenge.BENCHMARK, cases, answers, outputs)
    assert sc.upstream == {"accuracy": pytest.approx(sum(credits) / len(credits))}
    pinned = next(row for row in rows if row["id"] == "data/question_answers")
    assert pinned["questions"] == 1172 and pinned["equal_to_test_parquet"] is True


# -- contractnli ----------------------------------------------------------------------------


def test_contractnli_option_order_and_argmax_verdicts_match_upstream_evaluate_class():
    _, rows = _vectors("contractnli", contractnli.BENCHMARK)
    order = next(row for row in rows if row["id"] == "data/nli_label")
    assert list(contractnli.CLASSES) == order["class_names"]
    assert {name: contractnli.CLASSES.index(name) for name in contractnli.CLASSES} == order["values"]
    probes = [row for row in rows if row["id"].startswith("item/")]
    assert len(probes) >= 200
    for row in probes:
        case, key = _mc_case(row["id"], 3, row["gold_index"], {"claim": "nda-1"})
        got = contractnli.BENCHMARK.grade(case, {"probs": [row["probs"]]}, key)["correct"]
        assert got == row["upstream_accuracy"], row["id"]


@pytest.mark.slow
def test_contractnli_summary_matches_upstream_evaluate_all():
    _, rows = _vectors("contractnli", contractnli.BENCHMARK)
    items = next(row for row in rows if row["id"] == "data/dev_items")
    runs = [row for row in rows if row["id"].startswith("aggregate/")]
    assert {run["id"] for run in runs} == {"aggregate/gold", "aggregate/uniform", "aggregate/noisy", "aggregate/random"}
    for run in runs:
        cases, answers, outputs = [], {}, {}
        for k, (claim, gold, probs) in enumerate(zip(items["claims"], items["golds"], run["rows"], strict=True)):
            case, key = _mc_case(f"{run['id']}/{k}", 3, gold, {"claim": items["label_ids"][claim]})
            cases.append(case)
            answers[case.id] = key
            outputs[case.id] = {"probs": [probs]}
        sc = _scored(contractnli.BENCHMARK, cases, answers, outputs)
        for name, want in run["macro_label_micro_doc.class"].items():
            assert sc.upstream[f"macro_label_micro_doc.class.{name}"] == pytest.approx(want), (run["id"], name)
        assert sc.upstream["micro_label_micro_doc.class.accuracy"] == pytest.approx(run["micro_label_micro_doc.class.accuracy"])
        assert sc.metrics["correct"].mean == pytest.approx(run["micro_label_micro_doc.class.accuracy"])
    assert next(run for run in runs if run["id"] == "aggregate/gold")["label_wise_f1_contradiction_nan"] > 0  # NaN-skipping exercised


# -- tabfact --------------------------------------------------------------------------------


def test_tabfact_argmax_verdicts_match_upstream_run_bert():
    _, rows = _vectors("tabfact", tabfact.BENCHMARK)
    probes = [row for row in rows if row["id"].startswith("item/")]
    assert len(probes) >= 150
    for row in probes:
        case, key = _mc_case(row["id"], 2, row["gold_index"])
        got = tabfact.BENCHMARK.grade(case, {"probs": [row["probs"]]}, key)["correct"]
        assert got == row["upstream_acc"], row["id"]


def test_tabfact_summary_matches_upstream_compute_metrics_after_the_header_skip():
    _, rows = _vectors("tabfact", tabfact.BENCHMARK)
    runs = [row for row in rows if row["id"].startswith("aggregate/")]
    assert len(runs) == 5
    for run in runs:
        cases, answers, outputs = [], {}, {}
        # upstream's `_create_examples` drops TSV line 0: that statement is not a case
        for k, (label, probs) in enumerate(zip(run["labels"][1:], run["probs"][1:], strict=True)):
            case, key = _mc_case(f"{run['id']}/{k}", 2, label)
            cases.append(case)
            answers[case.id] = {"answers": closed.answers_of(key), "sets": ["test"]}
            outputs[case.id] = {"probs": [probs]}
        assert len(cases) == run["evaluated"]
        sc = _scored(tabfact.BENCHMARK, cases, answers, outputs)
        for name, want in run["upstream_metrics"].items():
            assert sc.upstream[f"test.{name}"] == pytest.approx(want), (run["id"], name)
        assert sc.metrics["correct"].mean == pytest.approx(run["upstream_metrics"]["acc"])


def test_tabfact_counted_sets_drop_each_tsv_first_line(tmp_path):
    import zipfile

    _, rows = _vectors("tabfact", tabfact.BENCHMARK)
    released = next(row for row in rows if row["id"] == "data/evaluated_sets")["sets"]
    assert {name: info["tsv_lines"] - info["evaluated"] for name, info in released.items()} == dict.fromkeys(tabfact.SETS, 1)
    assert {name: info["evaluated"] for name, info in released.items()} == {
        "dev": 12791,
        "test": 12778,
        "simple_test": 4170,
        "complex_test": 8607,
        "small_test": 1997,
    }
    tables = [f"t{i}.csv" for i in range(4)]
    examples = {"val": {"v.csv": [["a", "b"], [1, 0], "c"]}, "test": {t: [[f"{t} s0", f"{t} s1"], [1, 0], "c"] for t in tables}}
    order = {"dev": ["v.csv"], "test": tables, "simple_test": tables[:2], "complex_test": tables[2:], "small_test": tables[1:3]}
    path = tmp_path / "tf.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for name, listed in order.items():
            source = "val" if name == "dev" else "test"
            zf.writestr(tabfact.ROOT + f"data/{'val' if name == 'dev' else name}_id.json", json.dumps(listed))
            body = "".join(f"{t}\t1\tc\tx\t{s}\t{g}\n" for t in listed for s, g in zip(*examples[source][t][:2], strict=True))
            zf.writestr(tabfact.ROOT + tabfact.TSV.format(name), body)
    with zipfile.ZipFile(path) as zf:
        counted = tabfact.counted_sets(zf, examples)
    assert ("val", "v.csv", 0) not in counted and counted[("val", "v.csv", 1)] == ["dev"]
    assert ("test", "t0.csv", 0) not in counted  # first line of test.tsv and of simple_test.tsv
    assert counted[("test", "t1.csv", 0)] == ["test", "simple_test"]  # first line of small_test.tsv
    assert counted[("test", "t2.csv", 0)] == ["test", "small_test"]  # first line of complex_test.tsv
    assert counted[("test", "t2.csv", 1)] == ["test", "complex_test", "small_test"]


# -- maud -----------------------------------------------------------------------------------


def test_maud_binarized_aupr_matches_upstream_from_results_binarized():
    import numpy as np

    _, rows = _vectors("maud", maud.BENCHMARK)
    runs = [row for row in rows if row["id"].startswith("aggregate/")]
    checked = 0
    for run in runs:
        for spec in run["specs"]:
            y = np.array(spec["golds"])
            logits = np.array([[v / sum(r) for v in r] for r in spec["rows"]], dtype=np.float64)
            for label, want in enumerate(spec["upstream_binarized_aupr"]):
                assert maud.binarized_aupr(y, logits, label) == pytest.approx(want, abs=1e-12), (run["id"], spec["spec"], label)
                checked += 1
    assert checked >= 150


def test_maud_summary_matches_upstream_make_mean_curve():
    _, rows = _vectors("maud", maud.BENCHMARK)
    runs = [row for row in rows if row["id"].startswith("aggregate/")]
    assert len(runs) == 5
    for run in runs:
        cases, answers, outputs = [], {}, {}
        for spec in run["specs"]:
            width = len(spec["upstream_binarized_aupr"])
            for k, (gold, row) in enumerate(zip(spec["golds"], spec["rows"], strict=True)):
                case, key = _mc_case(f"{run['id']}/{spec['spec']}/{k}", width, gold)
                cases.append(case)
                answers[case.id] = {"answers": closed.answers_of(key), "spec": spec["spec"], "category": spec["category"]}
                outputs[case.id] = {"probs": [row]}
        sc = _scored(maud.BENCHMARK, cases, answers, outputs)
        assert sc.upstream["aupr"] == pytest.approx(run["upstream_aupr"], abs=1e-9), run["id"]
        for category, want in run["upstream_category_aupr"].items():
            assert sc.upstream[f"aupr_{category.replace(' ', '_')}"] == pytest.approx(want, abs=1e-9), (run["id"], category)


def test_maud_spec_options_follow_upstream_labels():
    rows = [
        {"id": "3", "label": "1", "answer": "All Stock", "subquestion": "<NONE>"},
        {"id": "3", "label": "0", "answer": "All Cash", "subquestion": "<NONE>"},
        {"id": "10-2", "label": "1", "answer": "Authority, Brokers' Fee", "subquestion": "Brokers' Fee"},
        {"id": "10-2", "label": "1", "answer": "Brokers' Fee", "subquestion": "Brokers' Fee"},
        {"id": "10-2", "label": "0", "answer": "Tax", "subquestion": "Brokers' Fee"},
    ]
    assert maud.spec_options(rows) == {"3": ["All Cash", "All Stock"], "10-2": ["Excludes Brokers' Fee", "Includes Brokers' Fee"]}
    with pytest.raises(ValueError, match="are not 0"):
        maud.spec_options([*rows, {"id": "7", "label": "2", "answer": "x", "subquestion": "<NONE>"}])


# -- bea ------------------------------------------------------------------------------------


def test_bea_summary_matches_the_shared_task_exact_and_lenient_metrics():
    header, rows = _vectors("bea", bea.BENCHMARK)
    assert header["evidence"] == "read"  # upstream publishes no scorer
    runs = [row for row in rows if row["id"].startswith("aggregate/")]
    assert len(runs) == 5
    for run in runs:
        cases, answers, outputs = [], {}, {}
        for point in run["points"]:
            for k, (gold, pred) in enumerate(zip(point["gold"], point["pred"], strict=True)):
                case, key = _mc_case(f"{run['id']}/{point['point']}/{k}", 3, bea.MARKS.index(gold), {"point": point["point"]})
                cases.append(case)
                answers[case.id] = key
                outputs[case.id] = {"probs": [[float(mark == pred) for mark in bea.MARKS]]}
        sc = _scored(bea.BENCHMARK, cases, answers, outputs)
        for point in run["points"]:
            for metric in ("exact_macro_f1", "exact_accuracy", "lenient_macro_f1", "lenient_accuracy"):
                assert sc.upstream[f"{point['point']}.{metric}"] == pytest.approx(point[metric]), (run["id"], point["point"], metric)


def test_bea_tied_and_declined_answers_split_or_withhold_the_prediction():
    case, key = _mc_case("tie", 3, 1, {"point": "Actionability"})
    tied = bea.BENCHMARK.grade(case, {"probs": [[0.5, 0.5, 0.0]]}, key)
    assert (tied["pred_yes"], tied["pred_to_some_extent"], tied["pred_no"], tied["correct"]) == (0.5, 0.5, 0.0, 0.5)
    declined = bea.BENCHMARK.grade(case, None, key)
    assert (declined["pred_yes"], declined["pred_to_some_extent"], declined["pred_no"], declined["correct"]) == (0.0, 0.0, 0.0, 0.0)


# -- processbench ---------------------------------------------------------------------------


def test_processbench_parse_and_prompt_match_upstream_run_eval():
    _, rows = _vectors("processbench", processbench.BENCHMARK)
    probes = [row for row in rows if row["id"].startswith("parse/")]
    assert len(probes) >= 40
    for row in probes:
        assert processbench.upstream_prediction(row["critique"]) == row["upstream_pred"], row["id"]
        pred, n = row["upstream_pred"], row["n_steps"]
        for label in range(-1, n):
            case, key = _mc_case(f"{row['id']}/{label}", n + 1, n if label == -1 else label)
            probs = processbench.upstream_choice(row["critique"], n)
            got = processbench.BENCHMARK.grade(case, None if probs is None else {"probs": [probs]}, key)["correct"]
            assert got == float(pred == label), (row["id"], label)
    synthetic = next(row for row in rows if row["id"] == "prompts/synthetic")
    assert processbench.upstream_prompt(synthetic["problem"], synthetic["steps"]) == synthetic["upstream_prompt"]
    released = next(row for row in rows if row["id"] == "prompts/all_cases")
    assert (released["cases_compared"], released["mismatches"]) == (3400, 0)


def test_processbench_summary_matches_upstream_subset_f1():
    _, rows = _vectors("processbench", processbench.BENCHMARK)
    runs = [row for row in rows if row["id"].startswith("aggregate/")]
    assert len(runs) == 4
    for run in runs:
        cases, answers, outputs = [], {}, {}
        for subset, info in run["subsets"].items():
            for k, row in enumerate(info["rows"]):
                n = row["n_steps"]
                case, key = _mc_case(f"{run['id']}/{subset}/{k}", n + 1, n if row["label"] == -1 else row["label"], {"subset": subset})
                cases.append(case)
                answers[case.id] = key
                probs = processbench.upstream_choice(row["critique"], n)
                outputs[case.id] = None if probs is None else {"probs": [probs]}
        sc = _scored(processbench.BENCHMARK, cases, answers, outputs)
        f1s = []
        for subset, info in run["subsets"].items():
            assert sc.upstream[f"{subset}.error_acc"] * 100 == pytest.approx(info["acc1"])
            assert sc.upstream[f"{subset}.correct_acc"] * 100 == pytest.approx(info["acc2"])
            if info["f1"] is None:  # upstream divides 0 by 0
                assert f"{subset}.f1" not in sc.upstream
            else:
                assert sc.upstream[f"{subset}.f1"] * 100 == pytest.approx(info["f1"])
            f1s.append(info["f1"])
        if None in f1s:
            assert "average_f1" not in sc.upstream
        else:
            assert sc.upstream["average_f1"] * 100 == pytest.approx(sum(f1s) / len(f1s))


# -- opc ------------------------------------------------------------------------------------


def _opc_ingest(tmp_path: Path, test_rows: list[dict[str, Any]], generic_rows: list[dict[str, Any]] | None = None) -> Path:
    import dataclasses

    import pyarrow as pa
    import pyarrow.parquet as pq

    from benchrunner import benchmark, dataset

    raw = tmp_path / "opc" / "raw" / "data"
    raw.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(test_rows), raw / "test-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(generic_rows or test_rows[:1]), raw / "generic-00000-of-00001.parquet")
    sources = tuple(src.model_copy(update={"sha256": dataset.sha256(tmp_path / "opc" / "raw" / src.file)}) for src in opc.BENCHMARK.sources)
    benchmark.ingest(dataclasses.replace(opc.BENCHMARK, sources=sources), tmp_path)
    return tmp_path / "opc"


def test_opc_prompt_parse_and_naive_baseline_match_upstream():
    _, rows = _vectors("opc", opc.BENCHMARK)
    seen = {"prompt": 0, "parse": 0, "naive": 0}
    for row in rows:
        kind = row["id"].split("/")[0]
        if kind == "prompt":
            assert opc.upstream_prompt(row["problem"], row["solution"]) == row["upstream_prompt"]
        elif kind == "parse":
            assert opc.extract_solution(row["reply"]) == row["upstream_extract_solution"], row["id"]
            assert opc.extract_judgement(row["reply"]) == row["upstream_judgement"], row["id"]
            case, key = closed.pair("c", "", [("q", list(opc.OPTIONS), 0 if row["gold_judgement"] == 1 else 1)], fixed=True)
            got = opc.BENCHMARK.grade(case, {"probs": [opc.upstream_choice(row["reply"])]}, key)
            assert got["correct"] == float(row["upstream_correct"]), row["id"]
        elif kind == "naive":
            verdict = opc.naive_verdict(row["solution"])
            assert (verdict is None) == row["random"] and (row["random"] or verdict == row["upstream_judgement"]), row["id"]
        else:
            continue
        seen[kind] += 1
    assert min(seen.values()) >= 4, seen


def test_opc_items_verdicts_and_summary_match_upstream_judge_results(tmp_path):
    from benchrunner import dataset

    _, rows = _vectors("opc", opc.BENCHMARK)
    data = next(row for row in rows if row["id"] == "data/test_rows")
    directory = _opc_ingest(tmp_path, data["rows"])
    cases = dataset.cases(directory, split="heldout")
    keys = dataset.key(directory)
    by_solution = {}
    for case in cases:
        prompt = case.payload["data"]["upstream_prompt"]
        by_solution[next(r["solution"] for r in data["rows"] if prompt.endswith("### Model Solution:\n" + r["solution"]))] = case
    # exclude_discrepancy: exactly upstream's judged proofs, with upstream's gold_judgement
    assert sorted(by_solution) == sorted(data["judged_solutions"])
    assert not dataset.cases(directory, split="dev")
    ordered = [by_solution[solution] for solution in data["judged_solutions"]]
    golds = [1 - closed.answers_of(keys[case.id])[0] for case in ordered]
    assert golds == data["gold_judgements"]
    assert all("score" not in json.dumps(case.payload) for case in ordered)
    for run in (row for row in rows if row["id"].startswith("results/")):
        outputs = {case.id: {"probs": [opc.upstream_choice(reply)]} for case, reply in zip(ordered, run["replies"], strict=True)}
        hits = [opc.BENCHMARK.grade(case, outputs[case.id], keys[case.id])["correct"] for case in ordered]
        assert [bool(hit) for hit in hits] == run["upstream_correct"]
        sc = _scored(opc.BENCHMARK, ordered, keys, outputs)
        assert sc.upstream["avg_accuracy"] == pytest.approx(run["upstream_avg_accuracy"])
        for competition, value in run["upstream_avg_accuracy_per_competition"].items():
            assert sc.upstream[f"avg_accuracy_{competition.replace(' ', '_')}"] == pytest.approx(value)
        if all(reply == "" for reply in run["replies"]):
            # upstream has no refusal: a declined case is graded as its empty reply, the verdict `incorrect`
            declined = _scored(opc.BENCHMARK, ordered, keys, dict.fromkeys(outputs))
            assert declined.upstream["avg_accuracy"] == pytest.approx(run["upstream_avg_accuracy"])
            assert all(values["skipped"] == 1.0 for values in declined.values.values())


def test_opc_refuses_two_test_proofs_of_one_problem_by_one_model(tmp_path):
    _, rows = _vectors("opc", opc.BENCHMARK)
    data = next(row for row in rows if row["id"] == "data/test_rows")["rows"]
    twin = {**data[0], "solution": data[0]["solution"] + " (second attempt)"}
    with pytest.raises(ValueError, match="upstream keeps only one"):
        _opc_ingest(tmp_path, [*data, twin])


def test_opc_naive_baseline_is_upstreams_rule_with_the_coin_at_one_half():
    case, key = closed.pair("c", "", [("q", list(opc.OPTIONS), 1)], fixed=True)
    short = opc.naive(case, {"solution": "x" * 199})
    coin = opc.naive(case, {"solution": "y " * 100})
    keyword = opc.naive(case, {"solution": "Thesis: " + "z " * 100})
    assert short == keyword == {"probs": [[0.0, 1.0]]}
    assert coin == {"probs": [[0.5, 0.5]]}
    assert opc.BENCHMARK.grade(case, coin, key)["correct"] == 0.5
