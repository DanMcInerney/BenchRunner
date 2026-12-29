"""Extractive-QA adapters reproduce their upstream evaluators (group `extractive_qa`: DROP, HotpotQA, MuSiQue).

The golden vectors in `tests/fixtures/upstream_fidelity/<benchmark>.jsonl` were produced by running each
benchmark's official scorer (allennlp's `drop_eval.py`, HotpotQA's `hotpot_evaluate_v1.py`, MuSiQue's
`metrics/answer.py`) in an isolated environment on probes drawn from the real dev sets: gold answers,
near misses, formatting variants, empty and refused output, and hostile output. Each probe also records
the prediction string the stated answer format names (the rest of the last line beginning with
`Answer:`, else the whole response; DROP splits spans at `|`), written from that rule rather than by the
adapter, so these tests check the adapter's extraction and its verdict.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

from benchrunner import score
from benchrunner.dataset import Case
from benchrunner.runner import Record
from benchrunner.sets import drop, hotpotqa, musique
from benchrunner.types import Status

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _vectors(name: str, bench: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    pin = bench.upstream
    assert (header["benchmark"], header["upstream_repo"], header["upstream_commit"]) == (name, pin.repo, pin.commit)
    assert header["scorer_symbol"] == pin.scorer_symbol
    assert header["evidence"] == "executed"
    return header, rows


def _expand(spec: Any) -> Any:
    """Probe values may be compact: `{"pieces": [[text, n], ...]}` is a string, `{"list": [[text, n], ...]}` a list."""
    if isinstance(spec, dict) and "pieces" in spec:
        return "".join(text * n for text, n in spec["pieces"])
    if isinstance(spec, dict) and "list" in spec:
        return [text for text, n in spec["list"] for _ in range(n)]
    return spec


def _output(row: dict[str, Any]) -> Any:
    if "output_pieces" in row:
        return {"text": "".join(text * n for text, n in row["output_pieces"])}
    return row["output"]


def _scored(bench: Any, cases: list[Case], answers: dict[str, Any], outputs: dict[str, Any]) -> score.Scored:
    records = {
        cid: Record(case=cid, status=Status.ANSWERED, output=out) if out is not None else Record(case=cid, status=Status.DECLINED)
        for cid, out in outputs.items()
    }
    return score.scored(cases, answers, records, bench.grade, bench.metric, bench.summary, scale=bench.scale)


# -- DROP ---------------------------------------------------------------------------------------------------


def _drop_rows() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    _, rows = _vectors("drop", drop.BENCHMARK)
    keys = {row["case_id"]: row for row in rows if row["kind"] == "key"}
    return keys, [row for row in rows if row["kind"] == "response"]


def test_drop_verdicts_match_upstream_evaluate_json_on_every_probe() -> None:
    keys, probes = _drop_rows()
    assert len(keys) >= 40 and len(probes) >= 400
    labels = {row["id"].split("::")[1] for row in probes}
    assert labels >= {
        "gold_primary",
        "first_span_only",
        "comma_joined",
        "structured_spans",
        "bold_marker",
        "final_answer_marker",
        "empty",
        "refusal",
    }
    for row in probes:
        out = _output(row)
        assert drop.predicted_answer(out) == _expand(row["predicted"]), row["id"]
        case = Case(id=row["case_id"], payload={"prompt": "Q"})
        started = time.perf_counter()
        got = drop.grade(case, out, {"candidates": keys[row["case_id"]]["upstream_candidates"]})
        assert time.perf_counter() - started < 2.0, row["id"]
        assert got == {"exact": row["upstream_em"], "f1": row["upstream_f1"]}, row["id"]


def test_drop_key_is_upstreams_candidate_set(tmp_path: Path) -> None:
    """`read` turns the release's `answer` + `validated_answers` into upstream's whole candidates, in order."""
    keys, _ = _drop_rows()
    sections: dict[str, Any] = {}
    for n, row in enumerate(keys.values()):
        qa = {"query_id": row["query_id"], "question": "Q?", "answer": row["answer"], "validated_answers": row["validated_answers"]}
        sections[f"section_{n}"] = {"passage": f"Passage {n}.", "qa_pairs": [qa]}
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "drop_dataset.zip", "w") as zf:
        zf.writestr("drop_dataset/drop_dataset_dev.json", json.dumps(sections))
    items = list(drop.read(raw))
    assert len(items) == len(keys)
    for item, row in zip(items, keys.values(), strict=True):
        assert item.answer["candidates"] == row["upstream_candidates"], row["id"]
        assert item.answer["types"] == row["upstream_types"], row["id"]
        assert item.band == row["upstream_types"][0]
        # Nothing derived from the answers reaches the solver.
        assert set(item.data or {}) == {"section_id"}
        assert 'final line of the form "Answer: <answer>"' in item.prompt and '" | "' in item.prompt


def test_drop_gold_solver_reaches_the_ceiling_and_the_pipeline_averages_upstream_verdicts() -> None:
    keys, probes = _drop_rows()
    answers = {cid: {"candidates": row["upstream_candidates"]} for cid, row in keys.items()}
    gold = drop.BENCHMARK.gold_solver(answers)
    for cid in keys:
        case = Case(id=cid, payload={"prompt": "Q"})
        assert drop.grade(case, gold.solve_generate(case, data_root=Path(".")).output, answers[cid]) == {"exact": 1.0, "f1": 1.0}

    # One probe per case through the real scoring pipeline; a declined case is upstream's missing prediction.
    chosen = {row["case_id"]: row for row in probes}
    cases = [Case(id=cid, payload={"prompt": "Q"}) for cid in chosen]
    outputs: dict[str, Any] = {cid: _output(row) for cid, row in chosen.items()}
    declined = next(iter(chosen))
    outputs[declined] = None
    got = _scored(drop.BENCHMARK, cases, answers, outputs)
    expected = [0.0 if cid == declined else row["upstream_f1"] for cid, row in chosen.items()]
    assert got.metrics["f1"].mean == pytest.approx(sum(expected) / len(expected))
    assert got.scoring_errors == 0 and not got.upstream


# -- HotpotQA -----------------------------------------------------------------------------------------------


def test_hotpotqa_verdicts_match_upstream_update_answer_on_every_probe() -> None:
    _, probes = _vectors("hotpotqa", hotpotqa.BENCHMARK)
    assert len(probes) >= 400
    labels = {row["id"].split("::")[1] for row in probes}
    assert labels >= {"gold_marker", "bold_marker", "final_answer_marker", "boxed", "yes", "no_period", "empty", "refusal"}
    for row in probes:
        out = _output(row)
        assert hotpotqa.extract_prediction(out) == _expand(row["predicted"]), row["id"]
        case = Case(id=row["case_id"], payload={"prompt": "Q"})
        started = time.perf_counter()
        got = hotpotqa.grade(case, out, {"answer": row["golds"][0]})
        assert time.perf_counter() - started < 2.0, row["id"]
        want = {"f1": row["upstream_f1"], "exact": row["upstream_em"], "precision": row["upstream_prec"], "recall": row["upstream_recall"]}
        assert got == want, row["id"]


def test_hotpotqa_answers_that_normalize_to_nothing_keep_upstreams_quirk() -> None:
    """Gold "The The" and "!!!" normalize to "": upstream's EM accepts any prediction that also does, its F1 accepts none."""
    _, probes = _vectors("hotpotqa", hotpotqa.BENCHMARK)
    quirky = [row for row in probes if row["case_id"] in ("5ae4988655429970de88d9c1", "5a8b3d795542997f31a41cc1")]
    assert {row["id"].split("::")[1] for row in quirky} >= {"gold_marker", "empty"}
    assert all(row["upstream_f1"] == 0.0 for row in quirky)
    assert {row["upstream_em"] for row in quirky} == {0.0, 1.0}
    case = Case(id="5ae4988655429970de88d9c1", payload={"prompt": "Q"})
    # A missing response is upstream's "missing answer" (no credit at all); an empty one is the prediction "".
    assert hotpotqa.grade(case, None, {"answer": "The The"})["exact"] == 0.0
    assert hotpotqa.grade(case, {"text": ""}, {"answer": "The The"})["exact"] == 1.0


def test_hotpotqa_prompt_states_the_answer_format_and_the_pipeline_averages_upstream_verdicts(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = {
        "id": "hp-1",
        "question": "Who?",
        "answer": "Ann",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": {"title": ["A"], "sent_id": [0]},
        "context": {"title": ["A"], "sentences": [["Ann did it."]]},
    }
    pq.write_table(pa.Table.from_pylist([row]), tmp_path / "validation.parquet")
    (item,) = list(hotpotqa.read(tmp_path))
    assert item.prompt.endswith('End your response with a final line of the form "Answer: <answer>".')
    assert "supporting_facts" not in json.dumps(item.data)

    _, probes = _vectors("hotpotqa", hotpotqa.BENCHMARK)
    chosen = {row["case_id"]: row for row in probes}
    cases = [Case(id=cid, payload={"prompt": "Q"}) for cid in chosen]
    answers = {cid: {"answer": row["golds"][0]} for cid, row in chosen.items()}
    got = _scored(hotpotqa.BENCHMARK, cases, answers, {cid: _output(row) for cid, row in chosen.items()})
    for metric, field in (("f1", "upstream_f1"), ("exact", "upstream_em"), ("precision", "upstream_prec"), ("recall", "upstream_recall")):
        assert got.metrics[metric].mean == pytest.approx(sum(row[field] for row in chosen.values()) / len(chosen))
    assert got.scoring_errors == 0 and not got.upstream


# -- MuSiQue ------------------------------------------------------------------------------------------------


def test_musique_verdicts_match_upstream_answer_metric_on_every_probe() -> None:
    _, probes = _vectors("musique", musique.BENCHMARK)
    assert len(probes) >= 400
    labels = {row["id"].split("::")[1] for row in probes}
    assert labels >= {"gold_marker", "alias_marker", "bold_marker", "final_answer_marker", "boxed", "empty", "refusal"}
    assert any(len(row["golds"]) > 2 for row in probes)
    for row in probes:
        out = _output(row)
        assert hotpotqa.extract_prediction(out) == _expand(row["predicted"]), row["id"]
        case = Case(id=row["case_id"], payload={"prompt": "Q"})
        started = time.perf_counter()
        got = musique.grade(case, out, {"answer": row["golds"][0], "answers": row["golds"]})
        assert time.perf_counter() - started < 2.0, row["id"]
        assert got == {"exact": row["upstream_em"], "f1": row["upstream_f1"]}, row["id"]


def test_musique_reads_the_answerable_setting_and_states_the_answer_format(tmp_path: Path) -> None:
    rows = [
        {
            "id": f"2hop__{n}_{n}",
            "paragraphs": [{"idx": 0, "title": "T", "paragraph_text": "Text.", "is_supporting": True}],
            "question": f"Question {n}?",
            "question_decomposition": [],
            "answer": "Ann",
            "answer_aliases": ["Anne"],
            "answerable": n == 0,
        }
        for n in range(2)
    ]
    (tmp_path / "musique_ans_v1.0_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (item,) = list(musique.read(tmp_path))
    assert item.id == "2hop__0_0" and item.answer["answers"] == ["Ann", "Anne"]
    assert item.prompt.endswith('End your response with a final line of the form "Answer: <answer>".')
    assert "is_supporting" not in item.prompt

    _, probes = _vectors("musique", musique.BENCHMARK)
    chosen = {row["case_id"]: row for row in probes}
    cases = [Case(id=cid, payload={"prompt": "Q"}) for cid in chosen]
    answers = {cid: {"answer": row["golds"][0], "answers": row["golds"]} for cid, row in chosen.items()}
    got = _scored(musique.BENCHMARK, cases, answers, {cid: _output(row) for cid, row in chosen.items()})
    for metric, field in (("f1", "upstream_f1"), ("exact", "upstream_em")):
        assert got.metrics[metric].mean == pytest.approx(sum(row[field] for row in chosen.values()) / len(chosen))
    assert got.scoring_errors == 0 and not got.upstream
