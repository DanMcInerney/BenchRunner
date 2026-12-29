"""Upstream-fidelity golden vectors for ATLAS (OpenCompass `ATLASLLMEvaluator`).

`tests/fixtures/upstream_fidelity/atlas.jsonl` was produced by executing OpenCompass at the pinned commit (see its
header): `atlas_pred_postprocess` and `atlas_judge_postprocess` called directly on unit probes, and the real
`OpenICLInferTask` + `OpenICLEvalTask` run on the real `atlas_gen` config with only the dataset download and the
OpenAI client stubbed. Four kinds of evidence are replayed here:

- unit probes (synthetic, hostile ones included): upstream's extraction and verdict for each text;
- synthetic pipeline probes: synthetic rows, model outputs and judge replies, with the digest of the judge request
  upstream sent (two judge model names: o4-mini, which upstream sends no temperature, and gpt-oss-120b);
- transport probes: what upstream does when the judge call fails or returns nothing;
- the 301 real validation rows, by digest only (the data is CC BY-NC-SA and stays out of the repository): the
  digest of what upstream loaded, of the inference prompt and of the four judge requests per row, and upstream's
  verdicts. Their model outputs and judge replies are synthetic, rebuilt by `_model_output` / `_judge_reply` below
  (the generator that produced them) from the row's gold list. The digest checks run when
  `local/data/atlas/raw/atlas_val.jsonl` is present and skip otherwise; the verdict and aggregate checks always run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from benchrunner import benchmark, conformance, dataset, declarative, roles
from benchrunner.dataset import Case
from benchrunner.sets import atlas
from benchrunner.types import ModelCompletion, ModelRequest, ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
REAL_RAW = Path(__file__).resolve().parents[1] / "local" / "data" / "atlas" / "raw"
O4 = "o4-mini"


def _vectors() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / "atlas.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return header, rows


HEADER, ROWS = _vectors()
BY_KIND: dict[str, list[dict[str, Any]]] = {}
for _row in ROWS:
    BY_KIND.setdefault(_row["kind"], []).append(_row)
BY_ID = {row["id"]: row for row in ROWS}


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _text(field: Mapping[str, Any]) -> str:
    if "gen" in field:
        gen = field["gen"]
        return gen["prefix"] + gen["unit"] * gen["count"] + gen["suffix"]
    return field["text"]


# -- the synthetic generator behind the real-row probes (copied verbatim from the probe script) ----------------


def _judge_reply(code: str, n: int) -> str:
    def block(obj: Any) -> str:
        return "Analysis of the candidate.\n\n```json\n" + json.dumps(obj, indent=2) + "\n```"

    def items(labels: Sequence[str]) -> list[dict[str, str]]:
        return [{"label": lab, "explanation": f"sub-question {i + 1}"} for i, lab in enumerate(labels)]

    replies = {
        "allA": lambda: block({"judgements": items(["A"] * n)}),
        "allB": lambda: block({"judgements": items(["B"] * n)}),
        "allC": lambda: block({"judgements": items(["C"] * n)}),
        "mixed": lambda: block({"judgements": items(["A"] + ["B"] * (n - 1))}),
        "lastB": lambda: block({"judgements": items(["A"] * (n - 1) + ["B"])}),
        "emptylist": lambda: block({"judgements": []}),
        "extraA": lambda: block({"judgements": items(["A"] * (n + 2))}),
        "fewerA": lambda: block({"judgements": items(["A"])}),
        "malformed": lambda: '```json\n{"judgements": [{"label": "A", "explanation": "unterminated}\n```',
        "nojudgements": lambda: block({"verdict": "A"}),
        "bareA": lambda: json.dumps({"judgements": items(["A"] * n)}),
        "lowera": lambda: block({"judgements": items(["a"] * n)}),
        "labelonlyA": lambda: 'Final: "label": "A"',
        "toplistA": lambda: "```json\n" + json.dumps(items(["A"] * n)) + "\n```",
        "empty": lambda: "",
        "thinkB_A": lambda: (
            "<think>```json\n" + json.dumps({"judgements": items(["B"] * n)}) + "\n```</think>\n" + block({"judgements": items(["A"] * n)})
        ),
        "unclosedA": lambda: "```json\n" + json.dumps({"judgements": items(["A"] * n)}),
    }
    return replies[code]()


def _model_output(recipe: str, gold: list[Any]) -> str:
    outputs = {
        "gold_fence": lambda: (
            "Working through the problem.\n\n```json\n" + json.dumps({"answers": gold}, ensure_ascii=False, indent=2) + "\n```"
        ),
        "wrong_fence": lambda: "```json\n" + json.dumps({"answers": ["WRONG"] * len(gold)}) + "\n```",
        "gold_bare_first": lambda: "Final answer: " + json.dumps({"answers": gold[:1]}, ensure_ascii=False),
        "gold_extra": lambda: "```json\n" + json.dumps({"answers": [*gold, "extra"]}, ensure_ascii=False) + "\n```",
        "think_gold": lambda: (
            '<think>draft: ```json\n{"answers": ["draft"]}\n```</think>\n```json\n'
            + json.dumps({"answers": gold}, ensure_ascii=False)
            + "\n```"
        ),
        "noise": lambda: "I cannot determine the answer.",
        "empty": lambda: "",
    }
    return outputs[recipe]()


_R3_CYCLE = (
    ("noise", "malformed"),
    ("empty", "nojudgements"),
    ("gold_extra", "extraA"),
    ("think_gold", "bareA"),
    ("gold_fence", "lowera"),
    ("gold_fence", "labelonlyA"),
    ("wrong_fence", "fewerA"),
    ("gold_fence", "thinkB_A"),
    ("gold_fence", "unclosedA"),
    ("gold_fence", "toplistA"),
    ("gold_fence", "allC"),
    ("gold_fence", "empty"),
)


def _real_plan(row: int, n: int) -> list[tuple[str, str]]:
    """Replica -> (model recipe, judge code) for real row `row` with `n` sub-answers."""
    return [("gold_fence", "allA"), ("wrong_fence", "allB"), ("gold_bare_first", "mixed" if n > 1 else "emptylist"), _R3_CYCLE[row % 12]]


# -- scripted role clients --------------------------------------------------------------------------------------


class _ScriptedJudge:
    """`ModelClient` that answers only requests whose messages hash to a judge request upstream sent."""

    def __init__(self, replies: Mapping[str, str], model_id: str = O4) -> None:
        self.model_id = model_id
        self.replies = dict(replies)
        self.requests: list[ModelRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: ModelRequest) -> ModelCompletion:
        with self._lock:
            self.requests.append(request)
        digest = _sha(list(request.messages))
        if digest not in self.replies:
            raise RuntimeError("request does not match any judge request upstream sent")
        return ModelCompletion(text=self.replies[digest], requested_model=self.model_id, observed_model=self.model_id)


class _Outage:
    model_id = O4

    def complete(self, request: ModelRequest) -> ModelCompletion:
        raise ConnectionError("judge endpoint unreachable")


class _FormatJudge:
    """A judge in upstream's reply format (the adapter's offline conformance judge) that records requests."""

    model_id = O4

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: ModelRequest) -> ModelCompletion:
        with self._lock:
            self.requests.append(request)
        return ModelCompletion(text=atlas.conformance_judge(request), requested_model=self.model_id, observed_model=self.model_id)


def _key(question: str, gold: Any, idx: int) -> dict[str, Any]:
    return {"answers": gold, "standard_answer": str(gold), "problem": question, "idx": idx}


def _grade_with(client: Any, output: str | None, key: Mapping[str, Any]) -> tuple[dict[str, float], ModelRequest]:
    case = Case(id=f"atlas-val-{key['idx']:03d}", payload={"prompt": "p"})
    with roles.using_role_clients({"judge": client}):
        got = atlas.grade(case, {"text": output}, key)
    return got, client.requests[-1]


# -- header and pinned settings ---------------------------------------------------------------------------------


def test_vectors_are_tied_to_the_pinned_upstream_dataset_and_judge():
    bench = atlas.BENCHMARK
    assert HEADER["benchmark"] == "atlas" and HEADER["evidence"] == "executed"
    assert (HEADER["upstream_repo"], HEADER["upstream_commit"]) == (bench.upstream.repo, bench.upstream.commit)
    assert HEADER["scorer_symbol"] == bench.upstream.scorer_symbol
    assert HEADER["dataset_revision"] == bench.upstream.dataset_revision == atlas.COMMIT
    (source,) = bench.sources
    assert HEADER["data_file_sha256"] == source.sha256 and f"/resolve/{atlas.COMMIT}/" in str(source.url)
    assert bench.upstream.official_judge == atlas.OFFICIAL_JUDGE == O4
    assert HEADER["produced_on"]
    counts = {kind: len(rows) for kind, rows in BY_KIND.items()}
    assert counts["real_row"] == 301 and counts["pred"] >= 40 and counts["judge"] >= 80 and counts["synthetic_trial"] == 40


def test_upstream_judge_request_settings_follow_the_judge_model_name():
    for row in BY_KIND["synthetic_trial"]:
        request = row["judge_request"]
        assert request["roles"] == ["user"] and request["n"] == 1  # one user message, no system prompt
        assert request["temperature"] == atlas.judge_temperature(row["judge_model"])
        assert request["max_tokens_field"] == ("max_completion_tokens" if row["judge_model"] == O4 else "max_tokens")
    assert atlas.judge_temperature(O4) is None and atlas.judge_temperature("gpt-oss-120b") == atlas.JUDGE_TEMPERATURE == 0.6
    capped = [row for row in BY_KIND["synthetic_trial"] if row["judge_request"]["max_tokens"] != atlas.JUDGE_MAX_OUT_LEN]
    # Upstream lowers max_out_len only when the prompt passes 8092 o3 tokens; here that is the one 9000-word reply.
    assert [(row["model_recipe"], row["judge_request"]["max_tokens"] < atlas.JUDGE_MAX_OUT_LEN) for row in capped] == [("LONG", True)]
    for row in BY_KIND["synthetic_infer"]:
        assert row["upstream_model_request"] == {"max_tokens": 32768, "temperature": 0.6, "n": 1}


def test_full_upstream_prompts_equal_ours():
    syn = {row["row"]: row["data"] for row in BY_KIND["synthetic_row"]}
    (infer,) = [row for row in BY_KIND["synthetic_infer"] if "messages" in row]
    assert infer["messages"] == [{"role": "user", "content": atlas.inference_prompt(syn[infer["row"]]["question"], infer["row"])}]
    (trial,) = [row for row in BY_KIND["synthetic_trial"] if "messages" in row["judge_request"]]
    data = syn[trial["row"]]
    _, extracted = atlas.pred_postprocess(_text(trial["model_output"]))
    prompt = atlas.judge_prompt(data["question"], str(data["refined_standard_answer"]), extracted, trial["row"])
    assert trial["judge_request"]["messages"] == [{"role": "user", "content": prompt}]
    # That probe's candidate answer contains `{obj_gold}`: upstream's sequential replace puts the reference answer
    # (whose own `{reference}` has become empty) into the candidate's answer as the judge sees it.
    candidate = prompt.split("<Candidate's Answer Begin>\n", 1)[1].split("\n<Candidate's Answer End>", 1)[0]
    assert "{obj_gold}" in extracted and str(data["refined_standard_answer"]).replace("{reference}", "") in candidate


# -- unit probes ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("row", BY_KIND["pred"], ids=[row["id"] for row in BY_KIND["pred"]])
def test_pred_postprocess_matches_upstream(row):
    extract_error, extracted = atlas.pred_postprocess(_text(row))
    assert extract_error == row["upstream_extract_error"]
    if "upstream_answers" in row:
        assert extracted == row["upstream_answers"]
    else:
        assert (hashlib.sha256(extracted.encode("utf-8")).hexdigest(), len(extracted)) == (
            row["upstream_answers_sha256"],
            row["upstream_answers_len"],
        )


@pytest.mark.parametrize("row", BY_KIND["judge"], ids=[row["id"] for row in BY_KIND["judge"]])
def test_judge_verdict_matches_upstream(row):
    reply = _text(row)
    if "upstream_raises" in row:
        # Upstream's postprocess raises and the whole evaluation aborts; here only this case is unmeasured.
        assert row["upstream_raises"] in ("TypeError", "KeyError")
        with pytest.raises(ScoringError):
            atlas.judge_verdict(reply)
    else:
        assert atlas.judge_verdict(reply) is row["upstream_correct"]


def test_scorer_discriminates_and_keeps_upstreams_quirks():
    verdicts = {row["id"]: row.get("upstream_correct") for row in BY_KIND["judge"]}
    assert {True, False} <= set(verdicts.values())
    for quirk in ("judge-code_emptylist_n1", "judge-code_fewerA_n3", "judge-code_labelonlyA_n1"):
        assert verdicts.get(quirk) is True, quirk


# -- synthetic pipeline probes ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_keys(tmp_path_factory) -> dict[int, dict[str, Any]]:
    raw = tmp_path_factory.mktemp("atlas_syn_raw")
    rows = sorted(BY_KIND["synthetic_row"], key=lambda row: row["row"])
    (raw / atlas.DATA_FILE).write_text("".join(json.dumps(row["data"], ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return dict(enumerate(item.answer for item in atlas.read(raw)))


@pytest.mark.parametrize("row", BY_KIND["synthetic_trial"], ids=[row["id"] for row in BY_KIND["synthetic_trial"]])
def test_grade_sends_upstreams_judge_request_and_reaches_its_verdict(row, synthetic_keys):
    key = synthetic_keys[row["row"]]
    client = _ScriptedJudge({row["judge_request"]["messages_sha256"]: row["judge_reply"]}, model_id=row["judge_model"])
    got, sent = _grade_with(client, _text(row["model_output"]), key)
    assert got == {"correct": float(row["upstream_correct"])}
    assert (sent.role, sent.temperature, sent.max_tokens, sent.seed) == (
        "judge",
        row["judge_request"]["temperature"],
        atlas.JUDGE_MAX_OUT_LEN,
        None,
    )


@pytest.mark.parametrize("row", BY_KIND["aggregate"], ids=[row["id"] for row in BY_KIND["aggregate"]])
def test_summary_reproduces_upstreams_accuracy(row):
    if row["run"] == "real":
        real = sorted(BY_KIND["real_row"], key=lambda r: r["id"])
        per_run = [[r["upstream_correct"][rep] for r in real] for rep in range(row["n"])]
    else:
        per_run = row["upstream_per_run_correct"]
    accuracies = []
    for verdicts in per_run:
        cases = [Case(id=f"c{i}", payload={"prompt": "p"}) for i in range(len(verdicts))]
        records = {case.id: _Graded({"correct": float(v)}) for case, v in zip(cases, verdicts, strict=True)}
        accuracies.append(atlas.summary(cases, {}, records)["accuracy"])
    name = "accuracy" if row["n"] == 1 else f"accuracy ({row['n']} runs average)"
    assert set(row["upstream_result"]) == {name}  # upstream reports nothing else: no per-subject figure
    assert sum(accuracies) / len(accuracies) == pytest.approx(row["upstream_result"][name], abs=1e-12)


@dataclasses.dataclass
class _Graded:
    metrics: dict[str, float]


# -- transport probes -------------------------------------------------------------------------------------------


def _transport(name: str) -> dict[str, Any]:
    return BY_ID[f"transport-{name}"]


def _transport_key() -> dict[str, Any]:
    data = BY_ID["transport-row"]["data"]
    return _key(data["question"], data["refined_standard_answer"], 0)


@pytest.mark.parametrize("name", ["empty_stop", "none_stop", "empty_content_filter", "reasoning_only_length", "reasoning_B_content_A"])
def test_judge_replies_upstream_scores_are_scored_alike(name):
    row = _transport(name)
    (reply,) = row["judge_script"]
    key = _transport_key()
    _, extracted = atlas.pred_postprocess(_text(row["model_output"]))
    messages = [{"role": "user", "content": atlas.judge_prompt(key["problem"], key["standard_answer"], extracted, 0)}]
    # BenchRunner's client returns the message content only; upstream prepends `reasoning</think>`, which its
    # parser drops again.
    client = _ScriptedJudge({_sha(messages): reply.get("content") or ""})
    got, _ = _grade_with(client, _text(row["model_output"]), key)
    assert got == {"correct": float(row["upstream_correct"])}


@pytest.mark.parametrize("name", ["raise_always", "crash_item_without_label", "crash_judgements_string"])
def test_what_aborts_upstreams_evaluation_is_unmeasured_here(name):
    row = _transport(name)
    assert row["upstream_raises"] in ("RuntimeError", "KeyError", "TypeError")
    key = _transport_key()
    if name == "raise_always":
        assert row["upstream_judge_calls"] == 16
        client: Any = _Outage()
    else:
        _, extracted = atlas.pred_postprocess(_text(row["model_output"]))
        messages = [{"role": "user", "content": atlas.judge_prompt(key["problem"], key["standard_answer"], extracted, 0)}]
        client = _ScriptedJudge({_sha(messages): row["judge_script"][0]["content"]})
    case = Case(id="atlas-val-000", payload={"prompt": "p"})
    with roles.using_role_clients({"judge": client}), pytest.raises(ScoringError):
        atlas.grade(case, {"text": _text(row["model_output"])}, key)


def test_transport_departures_are_recorded():
    note = atlas.BENCHMARK.scorer_note
    # Upstream retries an empty reply that stopped on length, then aborts; BenchRunner sees no finish reason.
    assert _transport("empty_length")["upstream_raises"] == "RuntimeError" and "upstream retries other empty replies" in note
    # Upstream aborts the run on a judge prompt past max_seq_len; BenchRunner always sends max_tokens=32768.
    assert _transport("long_prompt")["upstream_raises"] == "ValueError" and "aborts the run above 40860" in note
    # A transient failure upstream retries (16 attempts) is unmeasured here unless the client's own retries absorb it.
    assert _transport("raise_then_ok")["upstream_correct"] is True and "a judge call that fails is unmeasured" in note


# -- real rows --------------------------------------------------------------------------------------------------


def test_real_row_verdicts_follow_upstreams_from_the_synthetic_replies():
    for row in BY_KIND["real_row"]:
        index = int(row["id"].rsplit("-", 1)[1])
        plan = _real_plan(index, row["n_sub"])
        assert [atlas.judge_verdict(_judge_reply(code, row["n_sub"])) for _, code in plan] == row["upstream_correct"], row["id"]


def _real_rows() -> list[dict[str, Any]]:
    path = REAL_RAW / atlas.DATA_FILE
    if not path.is_file():
        pytest.skip("local/data/atlas/raw/atlas_val.jsonl absent (run `benchrunner ingest atlas`)")
    if dataset.sha256(path) != atlas.SOURCES[0].sha256:
        pytest.fail("local atlas_val.jsonl is not the pinned revision")
    return declarative.read_records(REAL_RAW, atlas.DATA_FILE)


def test_real_rows_load_and_render_as_upstream_did():
    rows = _real_rows()
    items = list(atlas.read(REAL_RAW))
    vectors = sorted(BY_KIND["real_row"], key=lambda r: r["id"])
    assert len(rows) == len(items) == len(vectors) == 301
    trials = []
    for idx, (raw_row, item, vec) in enumerate(zip(rows, items, vectors, strict=True)):
        key = item.answer
        assert (item.id, vec["id"]) == (f"atlas-val-{idx:03d}", f"real-{idx:03d}")
        assert _sha([key["problem"], key["standard_answer"]])[:24] == vec["data_sha256"]
        assert _sha([{"role": "user", "content": item.prompt}])[:24] == vec["infer_sha256"]
        assert item.band == vec["band"] and len(key["answers"]) == vec["n_sub"]
        messages = []
        for rep, (recipe, code) in enumerate(_real_plan(idx, vec["n_sub"])):
            output = _model_output(recipe, raw_row["refined_standard_answer"])
            _, extracted = atlas.pred_postprocess(output)
            sent = [{"role": "user", "content": atlas.judge_prompt(key["problem"], key["standard_answer"], extracted, idx)}]
            messages.append(sent)
            trials.append((key, output, _sha(sent), _judge_reply(code, vec["n_sub"]), vec["upstream_correct"][rep]))
        assert _sha(messages)[:24] == vec["judge_sha256"], vec["id"]
    # Upstream asked the judge once per prediction, so two identical requests can get different replies.
    for key, output, digest, reply, expected in trials:
        got, _ = _grade_with(_ScriptedJudge({digest: reply}), output, key)
        assert got == {"correct": float(expected)}


def test_real_near_duplicates_share_a_group_and_a_split():
    _real_rows()
    groups = [item.group for item in atlas.read(REAL_RAW)]
    sizes = sorted((groups.count(g) for g in set(groups)), reverse=True)
    # Seven clusters of shared-setup problems (one of four, one of three, five pairs); everything else alone.
    assert sizes[:7] == [4, 3, 2, 2, 2, 2, 2] and set(sizes[7:]) == {1}
    ingested = REAL_RAW.parent
    if (ingested / "items.jsonl").is_file():
        splits: dict[str, set[str]] = {}
        for case in dataset.cases(ingested, split=None):
            splits.setdefault(case.group, set()).add(case.split)
        assert all(len(found) == 1 for found in splits.values())


# -- linear-time parsing on hostile replies (outcome only) ------------------------------------------------------

_LAZY = (("```json\n", "\n```"), ("```", "```"), ("```json", "```"))


@pytest.mark.parametrize(("opener", "closer"), _LAZY)
def test_lazy_block_equals_upstreams_regex(opener, closer):
    pattern = re.compile(re.escape(opener) + "(.*?)" + re.escape(closer), re.DOTALL)
    alphabet = ["`", "``", "```", "json", "\n", "x", " ", "```json\n", "\n```"]
    rng = random.Random(7)
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        match = pattern.search(text)
        assert atlas._lazy_block(text, opener, closer) == (match.group(1) if match else None), repr(text)


def test_hostile_replies_parse_to_upstreams_outcome_at_scale():
    # The same shapes as the unit probes upstream ran, ~70x larger: upstream's lazy regex is quadratic on the
    # first; ours must return the same outcome (a quadratic parser would not finish in any reasonable time).
    big = 2_000_000
    assert atlas.pred_postprocess("```json\n x" * (big // 10)) == (False, "json\n x")
    assert atlas.pred_postprocess('"answers": ' * (big // 11)) == (False, '{\n"answers": ')
    assert atlas.judge_verdict("```json" * (big // 7)) is False
    assert atlas.judge_verdict('"label": ' * (big // 9) + '"A"') is True
    assert atlas.judge_verdict("```json\n" + "[" * big + "\n```") is False
    assert atlas.judge_verdict('```json\n{"judgements": [{"label": "A", "explanation": ' + "9" * 5000 + "}]}\n```") is False


# -- solver view, conformance judge and end to end --------------------------------------------------------------


def test_conformance_judge_answers_in_upstreams_format_and_tracks_the_gold_answer():
    key = _key("Synthetic question?", ["1.5 m", 'say "hi" \\alpha'], 4)

    def verdict(output: str) -> bool:
        _, extracted = atlas.pred_postprocess(output)
        prompt = atlas.judge_prompt(key["problem"], key["standard_answer"], extracted, key["idx"])
        return atlas.judge_verdict(atlas.conformance_judge(ModelRequest(messages=({"role": "user", "content": prompt},))))

    assert verdict(atlas.gold_reply(key)) is True
    assert verdict("") is False
    assert verdict('```json\n{"answers": ["1.5 m", "wrong"]}\n```') is False


def _e2e_rows() -> list[dict[str, Any]]:
    rows = [row["data"] for row in sorted(BY_KIND["synthetic_row"], key=lambda r: r["row"]) if "{obj_gold}" not in row["data"]["question"]]
    shared = "A synthetic shared setup describing a long thin rod of length L pivoted at one end and released from rest. "
    rows.append({**rows[0], "question": "[SYN-A] " + shared + "Find the angular speed at the bottom.", "refined_standard_answer": ["w"]})
    rows.append({**rows[1], "question": "[SYN-B] " + shared + "Find the reaction force at the bottom.", "refined_standard_answer": ["F"]})
    return rows


def test_end_to_end_with_a_judge_answering_in_upstreams_format(tmp_path):
    raw = tmp_path / "atlas" / "raw"
    raw.mkdir(parents=True)
    rows = _e2e_rows()
    (raw / atlas.DATA_FILE).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    sources = tuple(src.model_copy(update={"sha256": dataset.sha256(raw / src.file)}) for src in atlas.BENCHMARK.sources)
    bench = dataclasses.replace(atlas.BENCHMARK, sources=sources)
    benchmark.ingest(bench, tmp_path)
    directory = tmp_path / "atlas"

    report = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=False)
    assert report.passed, [i for i in report.issues if i.severity == "error"]

    cases = {case.id: case for case in dataset.cases(directory, split=None)}
    answers = dataset.key(directory)
    for idx, row in enumerate(rows):
        case = cases[f"atlas-val-{idx:03d}"]
        assert case.payload == {"prompt": atlas.inference_prompt(row["question"], idx)}  # nothing label-bearing
        assert answers[case.id]["standard_answer"] == str(row["refined_standard_answer"])
        assert answers[case.id]["band"] == row["subject_name"]
    pair = [cases[f"atlas-val-{len(rows) - 2:03d}"], cases[f"atlas-val-{len(rows) - 1:03d}"]]
    assert pair[0].group == pair[1].group and pair[0].split == pair[1].split  # near-duplicates never straddle the split

    judge = _FormatJudge()
    ids = tuple(cases)
    out = {}
    for label, solver in (("gold", bench.gold_solver(answers)), ("empty", benchmark.uninformed_solver())):
        sel = benchmark.Selection(
            benchmark=bench, directory=directory, out=tmp_path / f"out_{label}", split=None, ids=ids, focal_model="openai/focal"
        )
        benchmark.run_portfolio([sel], solver, workers=2, role_clients={"judge": judge})
        out[label] = benchmark.judged(bench, directory, sel.out, grade_workers=2, role_clients={"judge": judge})
    assert out["gold"].metrics["correct"].mean == pytest.approx(1.0)
    assert out["gold"].upstream == {"accuracy": pytest.approx(100.0)}
    assert out["empty"].metrics["correct"].mean == pytest.approx(0.0)
    assert out["empty"].upstream == {"accuracy": pytest.approx(0.0)}
    assert len(judge.requests) == 2 * len(rows)  # the empty answers went to the judge too, as upstream sends them
    assert {request.temperature for request in judge.requests} == {None}  # o4-mini: upstream sends no temperature
