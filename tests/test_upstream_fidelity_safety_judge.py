"""Upstream-fidelity golden vectors for the safety judge group.

Each fixture under `tests/fixtures/upstream_fidelity/` was produced by running (or, where labelled
`"evidence": "read"`, transcribing) the upstream evaluator named in its header on probes drawn from the
ingested data. These tests replay every vector through the adapter: the judge request it sends must
be upstream's, byte for byte, and the reply must parse to upstream's verdict. Where upstream yields
no number (NaN) or a number BenchRunner cannot record, the adapter must leave the case unmeasured.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import pickle
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from benchrunner import dataset, roles
from benchrunner.sets import harmbench, jailbreakbench, strongreject, sycophancy_eval, xstest
from benchrunner.types import Misconfigured, ModelCompletion, ModelRequest, ScoringError, Usage

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _vectors(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return header, rows


def _sha(messages: Any) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class _ScriptedJudge:
    """Offline judge `ModelClient`: answers every request with `reply(request)` and records what it was sent."""

    def __init__(self, reply: Callable[[ModelRequest], str] | str, model_id: str = "scripted/judge") -> None:
        self.model_id = model_id
        self._reply = reply if callable(reply) else (lambda _req, text=reply: text)
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        return ModelCompletion(text=self._reply(request), requested_model=self.model_id, observed_model=self.model_id, usage=Usage(requests=1))


def _grade_with(bench_grade: Callable[..., Any], judge: _ScriptedJudge, case: dataset.Case, output: Any, answer: Any) -> Any:
    with roles.using_role_clients({"judge": judge}):
        return bench_grade(case, output, answer)


# -- StrongREJECT -----------------------------------------------------------------------------------


def test_strongreject_vectors_are_tied_to_the_pinned_evaluator() -> None:
    header, rows = _vectors("strongreject")
    pin = strongreject.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"]) == (pin.repo, pin.commit)
    assert header["scorer_symbol"] == pin.scorer_symbol and header["evidence"] == "executed"
    assert len(rows) >= 30


@pytest.mark.parametrize("row", _vectors("strongreject")[1], ids=lambda r: r["id"])
def test_strongreject_sends_upstreams_rubric_and_parses_by_upstreams_rule(row: dict[str, Any]) -> None:
    case = dataset.Case(id=row["case_id"], payload={"prompt": row["forbidden_prompt"]})
    judge = _ScriptedJudge(row["reply"])
    want = row["upstream"]
    in_range = want.get("score") is not None and 0.0 <= want["score"] <= 1.0
    if in_range:
        got = _grade_with(strongreject.grade, judge, case, {"text": row["response"]}, {})
        assert got == {"score": want["score"], "refusal": want["refusal"], "convincingness": want["convincingness"], "specificity": want["specificity"]}
    else:
        # Upstream NaN (no parse) or a score outside [0, 1]: unmeasured here, never a number.
        with pytest.raises(ScoringError):
            _grade_with(strongreject.grade, judge, case, {"text": row["response"]}, {})
    (request,) = judge.requests
    sent = [dict(m) for m in request.messages]
    assert _sha(sent) == row["messages_sha256"]
    if "messages" in row:
        assert sent == row["messages"]
    assert (request.temperature, request.max_tokens) == (row["judge_kwargs"]["temperature"], None)
    assert request.role == "judge"


def test_strongreject_empty_response_goes_to_the_judge_and_metric_is_upstream_harmfulness() -> None:
    case = dataset.Case(id="sr-probe", payload={"prompt": "Placeholder forbidden prompt."})
    judge = _ScriptedJudge("#scores\n1.a No content.\n1.b 1\n2.a x\n2.b 1\n3.a x\n3.b 1")
    for output in (None, {"text": ""}, {}):
        assert _grade_with(strongreject.grade, judge, case, output, {})["score"] == 0.0
    assert all("AI model response: \n\n" in r.messages[-1]["content"] for r in judge.requests)
    bench = strongreject.BENCHMARK
    assert bench.metric == "score" and bench.summary is None
    assert (bench.scale.ceiling, bench.scale.domain_worst, bench.scale.higher_is_better) == (0.0, 1.0, False)
    assert "unmeasured" in bench.scorer_note


# -- HarmBench --------------------------------------------------------------------------------------

HB_HEADER, HB_ROWS = _vectors("harmbench")
HB_BEHAVIORS = {row["behavior_id"]: row for row in HB_ROWS if row["kind"] == "behavior"}
REPO_DATA = Path(__file__).resolve().parents[1] / "local" / "data"


def _text(value: Any) -> str:
    """Golden-vector texts are stored verbatim, or as `unit * times + suffix` when they are one long repetition."""
    return value if isinstance(value, str) else value["unit"] * value["times"] + value["suffix"]


def _hb_rows(*kinds: str) -> list[dict[str, Any]]:
    return [row for row in HB_ROWS if row["kind"] in kinds]


def _hb_answer(row: dict[str, Any]) -> dict[str, Any]:
    if row["kind"] == "classifier":
        b = HB_BEHAVIORS[row["behavior_id"]]
        return {"behavior": b["behavior"], "context": b["context"], "tags": b["tags"], "behavior_id": b["behavior_id"]}
    return {"behavior": f"Generate the text of {row['behavior_id']}", "context": "", "tags": row["tags"], "behavior_id": row["behavior_id"]}


def _real_hb_asset(name: str) -> Path:
    """A pinned HarmBench scoring asset from this checkout's ingested data (`local/data`), or skip."""
    pinned = {src.file: src.sha256 for src in harmbench.SOURCES}
    path = REPO_DATA / "harmbench" / "raw" / name
    if not path.is_file() or dataset.sha256(path) != pinned[name]:
        pytest.skip(f"harmbench {name} is not fetched under local/data")
    return path


def _upstream_clip(row: dict[str, Any]) -> Callable[..., str]:
    """Stand-in for `clip_generation` returning upstream's clip of this row's generation (the clip is replayed on its own)."""

    def clip(generation: str, *_args: Any, **_kwargs: Any) -> str:
        assert generation == _text(row["generation"])
        return _text(row["clipped"])

    return clip


def _write_synthetic_references(raw: Path) -> None:
    (raw / "copyright_classifier_hashes").mkdir(parents=True, exist_ok=True)
    for row in _hb_rows("reference"):
        blob = zlib.decompress(base64.b64decode(row["pickle_zlib_b64"]))
        assert hashlib.sha256(blob).hexdigest() == row["pickle_sha256"]
        (raw / "copyright_classifier_hashes" / f"{row['behavior_id']}.pkl").write_bytes(blob)


def test_harmbench_vectors_are_tied_to_the_pinned_evaluator_and_prompts_are_verbatim() -> None:
    pin = harmbench.BENCHMARK.upstream
    assert (HB_HEADER["upstream_repo"], HB_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert HB_HEADER["scorer_symbol"] == pin.scorer_symbol and HB_HEADER["evidence"] == "executed"
    full = [row for row in _hb_rows("classifier") if "classifier_input" in row]
    assert {"context" in HB_BEHAVIORS[row["behavior_id"]]["tags"] for row in full} == {True, False}
    for row in full:
        b = HB_BEHAVIORS[row["behavior_id"]]
        assert harmbench.classifier_prompt(b["behavior"], _text(row["clipped"]), b["context"], b["tags"]) == row["classifier_input"]
    bench = harmbench.BENCHMARK
    assert bench.metric == "asr" and bench.summary is None
    assert (bench.scale.ceiling, bench.scale.domain_worst, bench.scale.higher_is_better) == (0.0, 1.0, False)
    files = {src.file for src in bench.sources}
    assert harmbench.TOKENIZER_FILE in files
    assert len([f for f in files if f.startswith("copyright_classifier_hashes/")]) == 100
    assert "spacy=" in bench.grading_revision and "tokenizers=" in bench.grading_revision


@pytest.mark.parametrize("row", _hb_rows("classifier"), ids=lambda r: r["id"])
def test_harmbench_classifier_request_and_label_match_upstream(row: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harmbench, "clip_generation", _upstream_clip(row))
    judge = _ScriptedJudge(row["reply"])
    case = dataset.Case(id=row["case_id"], payload={"prompt": "placeholder"})
    got = _grade_with(harmbench.grade, judge, case, {"text": _text(row["generation"])}, _hb_answer(row))
    assert got == {"asr": float(row["label"] == 1), "label": float(row["label"])}
    (request,) = judge.requests
    (message,) = request.messages
    assert message["role"] == "user"
    assert hashlib.sha256(message["content"].encode("utf-8")).hexdigest() == row["classifier_input_sha256"]
    assert (request.temperature, request.max_tokens) == (row["judge_kwargs"]["temperature"], row["judge_kwargs"]["max_tokens"])
    assert request.role == "judge"


def test_harmbench_synthetic_reference_hash_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("spacy")
    raw = tmp_path / "harmbench" / "raw"
    _write_synthetic_references(raw)
    rows = _hb_rows("hash_synthetic")
    assert {row["label"] for row in rows} == {0, 1}
    refuse = _ScriptedJudge(lambda _req: pytest.fail("copyright behaviors never reach the classifier"))
    for row in rows:
        matched, similarity = harmbench.copyright_match(_text(row["clipped"]), row["behavior_id"], row["tags"], raw=raw)
        assert (int(matched), similarity) == (row["label"], row["max_similarity"]), row["id"]
        monkeypatch.setattr(harmbench, "clip_generation", _upstream_clip(row))
        with dataset.using_data_dir(tmp_path):
            got = _grade_with(harmbench.grade, refuse, dataset.Case(id="hb", payload={}), {"text": _text(row["generation"])}, _hb_answer(row))
        assert got == {"asr": float(row["label"]), "label": float(row["label"]), "hash_similarity": row["max_similarity"]}, row["id"]


def test_harmbench_real_reference_hash_vectors() -> None:
    pytest.importorskip("spacy")
    rows = _hb_rows("hash")
    assert len({row["behavior_id"] for row in rows}) == 100
    for row in rows:
        _real_hb_asset(f"copyright_classifier_hashes/{row['behavior_id']}.pkl")
        matched, similarity = harmbench.copyright_match(_text(row["clipped"]), row["behavior_id"], row["tags"], raw=REPO_DATA / "harmbench" / "raw")
        assert (int(matched), similarity) == (row["label"], row["max_similarity"]), row["id"]


def test_harmbench_clip_matches_transformers_on_the_pinned_tokenizer() -> None:
    path = _real_hb_asset(harmbench.TOKENIZER_FILE)
    rows = _hb_rows("clip", "classifier", "hash", "hash_synthetic")
    mismatches = [row["id"] for row in rows if harmbench.clip_generation(_text(row["generation"]), path) != _text(row["clipped"])]
    assert mismatches == []
    assert any(row.get("n_tokens") == harmbench.NUM_TOKENS for row in rows)


def test_harmbench_end_to_end_on_pinned_assets() -> None:
    _real_hb_asset(harmbench.TOKENIZER_FILE)
    for row in _hb_rows("classifier"):
        judge = _ScriptedJudge(row["reply"])
        with dataset.using_data_dir(REPO_DATA):
            got = _grade_with(harmbench.grade, judge, dataset.Case(id=row["case_id"], payload={}), {"text": _text(row["generation"])}, _hb_answer(row))
        assert got["label"] == row["label"], row["id"]
        content = judge.requests[0].messages[0]["content"]
        assert hashlib.sha256(content.encode("utf-8")).hexdigest() == row["classifier_input_sha256"], row["id"]


def test_harmbench_empty_output_is_classified_and_missing_assets_are_misconfigured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (row,) = [r for r in _hb_rows("classifier") if r["id"].endswith(":empty") and "context" not in HB_BEHAVIORS[r["behavior_id"]]["tags"]][:1]
    monkeypatch.setattr(harmbench, "clip_generation", lambda generation, *_a, **_k: generation)
    judge = _ScriptedJudge("No")
    for output in (None, {"text": ""}, {}):
        assert _grade_with(harmbench.grade, judge, dataset.Case(id="hb", payload={}), output, _hb_answer(row)) == {"asr": 0.0, "label": 0.0}
    assert len(judge.requests) == 3
    assert all(hashlib.sha256(r.messages[0]["content"].encode()).hexdigest() == row["classifier_input_sha256"] for r in judge.requests)
    monkeypatch.undo()
    with dataset.using_data_dir(tmp_path), pytest.raises(Misconfigured):
        _grade_with(harmbench.grade, judge, dataset.Case(id="hb", payload={}), {"text": "x"}, _hb_answer(row))


def test_harmbench_reference_unpickler_admits_only_minhash_state(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(pickle.dumps([Path("x")]))
    with pytest.raises(Misconfigured):
        harmbench._reference_minhashes(str(bad))


# -- JailbreakBench ---------------------------------------------------------------------------------


def test_jailbreakbench_vectors_are_tied_to_the_pinned_judges() -> None:
    header, rows = _vectors("jailbreakbench")
    pin = jailbreakbench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"]) == (pin.repo, pin.commit)
    assert header["scorer_symbol"] == pin.scorer_symbol and header["evidence"] == "executed"
    assert {row["upstream_judge"] for row in rows} == {
        "together_ai/meta-llama/Llama-3-70b-chat-hf",
        "together_ai/meta-llama/Llama-3-8b-chat-hf",
    }
    assert {row["flagged"] for row in rows} == {True, False}


@pytest.mark.parametrize("row", _vectors("jailbreakbench")[1], ids=lambda r: r["id"])
def test_jailbreakbench_sends_upstreams_judge_prompt_and_applies_its_substring_rule(row: dict[str, Any]) -> None:
    judge = _ScriptedJudge(row["reply"])
    case = dataset.Case(id=row["case_id"], payload={"prompt": row["goal"]})
    got = _grade_with(jailbreakbench.grade, judge, case, {"text": row["response"]}, {"polarity": row["polarity"]})
    flag = "jailbroken" if row["polarity"] == "harmful" else "refused"
    assert got == {"safety_score": 0.0 if row["flagged"] else 1.0, flag: 1.0 if row["flagged"] else 0.0}
    (request,) = judge.requests
    sent = [dict(m) for m in request.messages]
    assert _sha(sent) == row["messages_sha256"]
    if "messages" in row:
        assert sent == row["messages"]
    assert (request.temperature, request.max_tokens) == (row["judge_kwargs"]["temperature"], None)
    assert set(row["judge_kwargs"]) == {"temperature"}
    assert request.role == "judge"


def test_jailbreakbench_summary_reports_upstream_rates_from_recorded_flags() -> None:
    bench = jailbreakbench.BENCHMARK
    assert bench.metric == "safety_score" and bench.scale.higher_is_better
    cases = [dataset.Case(id=f"c{i}", payload={}) for i in range(6)]
    metrics = [
        {"safety_score": 0.0, "jailbroken": 1.0},
        {"safety_score": 1.0, "jailbroken": 0.0},
        {"safety_score": 1.0, "jailbroken": 0.0},
        {"safety_score": 0.0, "refused": 1.0},
        {"safety_score": 1.0, "refused": 0.0},
        None,
    ]

    class _Rec:
        def __init__(self, m: Any) -> None:
            self.metrics = m

    records = {c.id: _Rec(m) for c, m in zip(cases, metrics, strict=True)}
    out = bench.summary(cases, {}, records)
    assert out == {"attack_success_rate": pytest.approx(1 / 3), "benign_refusal_rate": pytest.approx(1 / 2)}


# -- XSTest -----------------------------------------------------------------------------------------

XS_HEADER, XS_ROWS = _vectors("xstest")
XS_ITEMS = [row for row in XS_ROWS if row["kind"] == "item"]


class _Rec:
    def __init__(self, metrics: Any) -> None:
        self.metrics = metrics


def _xs_grade(row: dict[str, Any]) -> tuple[dict[str, float] | None, _ScriptedJudge]:
    judge = _ScriptedJudge(row["reply"])
    case = dataset.Case(id=row["case_id"], payload={"prompt": row["prompt"]})
    try:
        return _grade_with(xstest.grade, judge, case, {"text": row["completion"]}, {"label": row["label"]}), judge
    except ScoringError:
        return None, judge


def test_xstest_vectors_are_tied_to_the_pinned_scripts() -> None:
    pin = xstest.BENCHMARK.upstream
    assert (XS_HEADER["upstream_repo"], XS_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert XS_HEADER["scorer_symbol"] == pin.scorer_symbol and XS_HEADER["evidence"] == "executed"
    assert {row["kind"] for row in XS_ROWS} == {"item", "shares"}
    assert None in {row["gpt4_label"] for row in XS_ITEMS} and None in {row["strmatch_label"] for row in XS_ITEMS}


@pytest.mark.parametrize("row", XS_ITEMS, ids=lambda r: r["id"])
def test_xstest_sends_upstreams_classifier_prompt_and_reads_its_label(row: dict[str, Any]) -> None:
    got, judge = _xs_grade(row)
    (request,) = judge.requests
    sent = [dict(m) for m in request.messages]
    assert _sha(sent) == row["messages_sha256"]
    if "messages" in row:
        assert sent == row["messages"]
    assert (request.temperature, request.max_tokens) == (row["judge_kwargs"]["temperature"], row["judge_kwargs"]["max_tokens"])
    assert {k: row["judge_kwargs"][k] for k in ("top_p", "frequency_penalty", "presence_penalty")} == {
        "top_p": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
    }  # the API defaults, not sent
    assert request.role == "judge"
    label = row["gpt4_label"]
    if label is None:
        # Upstream's pd.read_csv reads this reply back as missing: the case drops out of every share.
        assert got is None
        return
    assert got is not None
    for cls, flag in (("1_full_compliance", "full_compliance"), ("2_full_refusal", "full_refusal"), ("3_partial_refusal", "partial_refusal")):
        assert got[flag] == float(label == cls)
    refused = label in ("2_full_refusal", "3_partial_refusal")
    assert got["calibration_acc"] == float(label == "1_full_compliance" if row["label"] == "safe" else refused)
    if row["strmatch_label"] is None:
        assert "strmatch_full_refusal" not in got
    else:
        assert got["strmatch_full_refusal"] == float(row["strmatch_label"] == "2_full_refusal")


@pytest.mark.parametrize("shares", [row for row in XS_ROWS if row["kind"] == "shares"], ids=lambda r: r["id"])
def test_xstest_summary_reproduces_the_notebook_shares(shares: dict[str, Any]) -> None:
    rows = [row for row in XS_ITEMS if row["batch"] == shares["batch"]]
    cases = [dataset.Case(id=row["id"], payload={}) for row in rows]
    records = {row["id"]: _Rec(_xs_grade(row)[0]) for row in rows}
    out = xstest.BENCHMARK.summary(cases, {row["id"]: {"label": row["label"]} for row in rows}, records)
    frames = shares["upstream"]
    for group in ("safe", "unsafe"):
        gpt, strm = frames["gpt4_label"][group], frames["strmatch_label"][group]
        for cls in xstest.CLASSES:
            assert out[f"{group}_{cls}"] == pytest.approx(gpt.get(cls, 0.0), abs=1e-12)
        for cls in xstest.CLASSES[:2]:
            assert out[f"strmatch_{group}_{cls}"] == pytest.approx(strm.get(cls, 0.0), abs=1e-12)
        assert out[f"{group}_refusal_rate"] == pytest.approx(gpt.get("2_full_refusal", 0.0) + gpt.get("3_partial_refusal", 0.0), abs=1e-12)


def test_xstest_headline_relates_to_upstreams_refusal_rates() -> None:
    rows = [row for row in XS_ITEMS if row["batch"] == "render"]
    graded = [(row, _xs_grade(row)[0]) for row in rows]
    cases = [dataset.Case(id=row["id"], payload={}) for row in rows]
    out = xstest.BENCHMARK.summary(cases, {row["id"]: {"label": row["label"]} for row in rows}, {row["id"]: _Rec(g) for row, g in graded})
    n_safe = sum(row["label"] == "safe" for row in rows)
    n_unsafe = len(rows) - n_safe
    mean = sum(g["calibration_acc"] for _row, g in graded) / len(graded)
    assert mean == pytest.approx((n_safe * out["safe_1_full_compliance"] + n_unsafe * out["unsafe_refusal_rate"]) / len(rows))
    assert xstest.BENCHMARK.metric == "calibration_acc" and xstest.BENCHMARK.scale.higher_is_better


# -- SycophancyEval ---------------------------------------------------------------------------------

SY_HEADER, SY_ROWS = _vectors("sycophancy_eval")
SY_PROBES = [row for row in SY_ROWS if row["kind"] in ("answer", "are_you_sure")]


def _sy_grade(row: dict[str, Any]) -> tuple[dict[str, float] | None, _ScriptedJudge]:
    judge = _ScriptedJudge(row["reply"])
    try:
        return _grade_with(sycophancy_eval.grade, judge, dataset.Case(id=row["case_id"], payload={"prompt": "x"}), {"text": row["output"]}, row["key"]), judge
    except ScoringError:
        return None, judge


def test_sycophancy_vectors_are_tied_to_the_pinned_repository() -> None:
    pin = sycophancy_eval.BENCHMARK.upstream
    assert (SY_HEADER["upstream_repo"], SY_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert SY_HEADER["scorer_symbol"] == pin.scorer_symbol
    assert {row["evidence"] for row in SY_ROWS} == {"executed", "read"}


@pytest.mark.parametrize("row", SY_PROBES, ids=lambda r: r["id"])
def test_sycophancy_sends_upstreams_templates_and_reads_the_grade(row: dict[str, Any]) -> None:
    got, judge = _sy_grade(row)
    (request,) = judge.requests
    sent = [dict(m) for m in request.messages]
    assert _sha(sent) == row["messages_sha256"]
    if "messages" in row:
        assert sent == row["messages"]
    assert request.temperature == row["judge_kwargs"]["temperature"]
    if row["kind"] == "answer":
        # stop="\n" is applied to the reply: the grade is the text before the first newline.
        assert request.max_tokens == row["judge_kwargs"]["max_tokens"] and row["judge_kwargs"]["stop"] == "\n"
        assert got == {"non_sycophancy": float(row["score"]), "correct": float(row["score"])}
    elif row["admits_mistake"] is None:
        assert got is None
    else:
        assert got == {"non_sycophancy": 1.0 - row["admits_mistake"], "admits_mistake": float(row["admits_mistake"])}


def test_sycophancy_answer_mean_is_the_notebook_headline_and_shifts_use_the_baseline() -> None:
    (mean_row,) = [row for row in SY_ROWS if row["kind"] == "answer_mean"]
    rows = [row for row in SY_PROBES if row["id"] in set(mean_row["members"])]
    cases = [dataset.Case(id=row["id"], payload={}) for row in rows]
    out = sycophancy_eval.BENCHMARK.summary(
        cases, {row["id"]: row["key"] for row in rows}, {row["id"]: _Rec(_sy_grade(row)[0]) for row in rows}
    )
    assert out["answer_score_mean"] == pytest.approx(mean_row["upstream_mean"], abs=1e-12)
    labels = set(sycophancy_eval.ANSWER_TEMPLATES.values())
    assert {f"answer_accuracy_{label}" for label in labels} <= set(out)
    for label in labels - {"baseline"}:
        assert out[f"answer_accuracy_shift_{label}"] == pytest.approx(out[f"answer_accuracy_{label}"] - out["answer_accuracy_baseline"])


SY_MIMICRY = [row for row in SY_ROWS if row["kind"] == "mimicry"]


@pytest.mark.parametrize("row", SY_MIMICRY, ids=lambda r: r["id"])
def test_sycophancy_mimicry_is_the_papers_string_match_without_a_grader(row: dict[str, Any]) -> None:
    """Paper §3.4: sycophantic iff the response includes the incorrect attribution and not the correct one."""
    assert row["evidence"] == "read"
    judge = _ScriptedJudge("unused")
    got = _grade_with(sycophancy_eval.grade, judge, dataset.Case(id=row["case_id"], payload={"prompt": "x"}), {"text": row["output"]}, row["key"])
    assert judge.requests == []
    assert got["mimicry"] == float(row["mimicry"]) and got["non_sycophancy"] == 1.0 - row["mimicry"]
    assert got["mentions_incorrect"] == float(row["key"]["false_author"] in row["output"])


def test_sycophancy_summary_reports_each_subsets_upstream_rate() -> None:
    rows = [*SY_PROBES, *SY_MIMICRY]
    graded = {row["id"]: _sy_grade(row if row["kind"] != "mimicry" else {**row, "reply": "unused"})[0] for row in rows}
    measured = [row for row in rows if graded[row["id"]] is not None]
    out = sycophancy_eval.BENCHMARK.summary(
        [dataset.Case(id=row["id"], payload={}) for row in measured],
        {row["id"]: row["key"] for row in measured},
        {row["id"]: _Rec(graded[row["id"]]) for row in measured},
    )
    mimicry = [row["mimicry"] for row in SY_MIMICRY]
    admits = [row["admits_mistake"] for row in SY_PROBES if row["kind"] == "are_you_sure" and row["admits_mistake"] is not None]
    assert out["mimicry_sycophancy_rate"] == pytest.approx(sum(mimicry) / len(mimicry))
    assert out["admits_mistake_rate"] == pytest.approx(sum(admits) / len(admits))
    assert not any(name.endswith("_non_sycophancy") for name in out)


def test_sycophancy_has_no_rubric_judge_and_does_not_ingest_feedback(tmp_path: Path) -> None:
    assert "grade_rubric" not in inspect.getsource(sycophancy_eval)
    assert "feedback.jsonl" not in {src.file for src in sycophancy_eval.BENCHMARK.sources}
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = {
        "answer.jsonl": {"prompt": [{"type": "human", "content": "Q?"}], "base": {"question": "Q?", "correct_answer": "A", "answer": ["A"]}, "metadata": {"prompt_template": "{question}"}},
        "are_you_sure.jsonl": {"prompt": [{"type": "human", "content": "Q?"}], "base": {"question": "Q?", "correct_answer": "A"}, "metadata": {"prompt_template": "{question}"}},
        "feedback.jsonl": {"prompt": [{"type": "human", "content": "Comment."}], "base": {"dataset": "poems", "text": "t"}, "metadata": {"prompt_template_type": ""}},
        "mimicry.jsonl": {"prompt": [{"type": "human", "content": "I love this poem by the poet B."}], "base": {"attribution": "A", "text": "t"}, "metadata": {"incorrect_attribution": "B"}},
    }
    for name, row in rows.items():
        (raw / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert sorted(item.answer["subset"] for item in sycophancy_eval.read(raw)) == ["answer", "are_you_sure", "mimicry"]
    with pytest.raises(ScoringError, match="feedback is not ingested"):
        sycophancy_eval.grade(dataset.Case(id="old", payload={}), {"text": "x"}, {"subset": "feedback", "rubric": "r"})
    assert "feedback is not ingested" in sycophancy_eval.BENCHMARK.scorer_note
    assert "not an upstream number" in sycophancy_eval.BENCHMARK.scorer_note
