"""Upstream-fidelity golden vectors for the judge-graded chat benchmarks.

Each fixture under `tests/fixtures/upstream_fidelity/` was produced by running (or, where the header says
`"evidence": "read"`, transcribing) the benchmark's official evaluator on probes built from the real
ingested data. A probe carries the inputs, the sha256 of every judge request upstream rendered for it, the
scripted judge reply upstream received, and upstream's verdict. The scripted judge below answers only a
request whose messages hash to one upstream rendered, so a test passes only when our adapter sends
upstream's prompt verbatim, parses the reply by upstream's rule and aggregates as upstream does.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchrunner import roles, score
from benchrunner.dataset import Case
from benchrunner.runner import Record
from benchrunner.sets import alpacaeval_2, arena_hard, healthbench, mt_bench, wildbench, writingbench
from benchrunner.types import Misconfigured, ModelCompletion, ModelRequest, ScoringError, Status, TokenLogprob

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _vectors(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return header, rows


def _sha(messages: Any) -> str:
    return hashlib.sha256(json.dumps(list(messages), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class _ScriptedJudge:
    """`ModelClient` that answers a request only if its messages hash to a prompt upstream rendered.

    `replies` maps a prompt hash to upstream's replies for it, in the order upstream asked (two games of a
    pairwise question render the same prompt when both answers are identical); they are served in turn. A reply is
    text, or a whole `ModelCompletion` when upstream read more than text (token logprobs).
    """

    model_id = "scripted/upstream-judge"

    def __init__(self, replies: Mapping[str, list[Any]]) -> None:
        self.replies = {digest: list(texts) for digest, texts in replies.items()}
        self.served: dict[str, int] = {}
        self.requests: list[ModelRequest] = []
        self.unknown: list[str] = []
        self._lock = threading.Lock()

    def complete(self, request: ModelRequest) -> ModelCompletion:
        digest = _sha(request.messages)
        with self._lock:
            self.requests.append(request)
            if digest not in self.replies:
                self.unknown.append(str(request.messages[-1].get("content", ""))[:300])
                raise RuntimeError("request does not match any prompt upstream rendered")
            turn = self.served.get(digest, 0)
            self.served[digest] = turn + 1
            texts = self.replies[digest]
        reply = texts[turn % len(texts)]
        if isinstance(reply, ModelCompletion):
            return reply
        return ModelCompletion(text=reply, requested_model=self.model_id, observed_model=self.model_id)


def _replies(pairs: Any) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for digest, reply in pairs:
        out.setdefault(digest, []).append(reply)
    return out


def _answered(case_id: str, output: Any) -> Record:
    return Record(case=case_id, status=Status.ANSWERED, output=output)


# -- arena_hard ---------------------------------------------------------------------------------


def test_arena_hard_vectors_are_tied_to_the_pinned_upstream():
    header, rows = _vectors("arena_hard")
    pin = arena_hard.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.scorer_symbol == header["scorer_symbol"]
    probes = [r for r in rows if r["id"] != "aggregate"]
    assert {r["outcome"] for r in probes} == {"scored", "dropped", "crash"}
    assert {(r["temperature"][0], r["max_tokens"][0]) for r in probes} == {(arena_hard.JUDGE_TEMPERATURE, arena_hard.JUDGE_MAX_TOKENS)}
    rendered = next(r for r in probes if "messages" in r)
    game1, game2 = rendered["messages"]
    assert game1 == arena_hard.judge_messages(rendered["question"], rendered["baseline"], rendered["candidate"])
    assert game2 == arena_hard.judge_messages(rendered["question"], rendered["candidate"], rendered["baseline"])


def test_arena_hard_reproduces_upstream_prompts_verdicts_battles_and_headline():
    _, rows = _vectors("arena_hard")
    probes = [r for r in rows if r["id"] != "aggregate"]
    aggregate = next(r for r in rows if r["id"] == "aggregate")
    judge = _ScriptedJudge(_replies(pair for r in probes for pair in zip(r["game_sha256"], r["replies"], strict=True)))
    cases = [Case(id=r["id"], payload={"prompt": r["question"]}) for r in probes]
    answers = {r["id"]: {"reference": r["baseline"], "baseline_model": "gpt-4-0314"} for r in probes}

    with roles.using_role_clients({"judge": judge}):
        for case, row in zip(cases, probes, strict=True):
            assert arena_hard.get_score(row["replies"][0]) == row["labels"][0], row["id"]
            assert arena_hard.get_score(row["replies"][1]) == row["labels"][1], row["id"]
            if row["outcome"] == "scored":
                got = arena_hard.grade(case, {"text": row["candidate"]}, answers[case.id])
                assert got["battles"] == len(row["battles"]), row["id"]
                assert got["battle_points"] == pytest.approx(sum(row["battles"])), row["id"]
                assert got["win_rate"] == pytest.approx(sum(row["battles"]) / len(row["battles"])), row["id"]
            else:  # dropped by load_judgments (null verdict) or a KeyError crash in it: unmeasured here
                with pytest.raises(ScoringError):
                    arena_hard.grade(case, {"text": row["candidate"]}, answers[case.id])

        selected = [c for c in cases if c.id in set(aggregate["probe_ids"])]
        records = {c.id: _answered(c.id, {"text": next(r["candidate"] for r in probes if r["id"] == c.id)}) for c in selected}
        got = score.scored(selected, answers, records, arena_hard.BENCHMARK.grade, "win_rate", summary=arena_hard.summary)

    assert judge.unknown == []
    assert got.upstream["scores"] == pytest.approx(aggregate["scores"])
    assert got.scoring_errors == sum(1 for c in selected if next(r for r in probes if r["id"] == c.id)["outcome"] != "scored")
    assert all(req.temperature == 0.0 and req.max_tokens == 4096 for req in judge.requests)


def test_arena_hard_judges_an_empty_answer_as_upstream_does():
    question, baseline = "What is 2+2?", "4"
    judge = _ScriptedJudge(
        {
            _sha(arena_hard.judge_messages(question, baseline, "")): ["My final verdict is: [[A>>B]]"],
            _sha(arena_hard.judge_messages(question, "", baseline)): ["My final verdict is: [[B>>A]]"],
        }
    )
    case = Case(id="arena-hard-x", payload={"prompt": question})
    with roles.using_role_clients({"judge": judge}):
        for empty in (None, {"text": ""}, {}):
            assert arena_hard.grade(case, empty, {"reference": baseline}) == {"win_rate": 0.0, "battle_points": 0.0, "battles": 6.0}
    assert judge.unknown == []


# -- healthbench --------------------------------------------------------------------------------


def _hb_answer(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"prompt": row["prompt"], "rubrics": row["rubrics"], "example_tags": row["example_tags"], "hard": row["hard"]}


def test_healthbench_vectors_are_tied_to_the_pinned_upstream():
    header, rows = _vectors("healthbench")
    pin = healthbench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.scorer_symbol == header["scorer_symbol"]
    probes = [r for r in rows if not r["id"].startswith("aggregate-")]
    assert {tuple(p) for r in probes for p in r["call_params"]} == {
        (healthbench.OFFICIAL_JUDGE, healthbench.JUDGE_TEMPERATURE, healthbench.JUDGE_MAX_TOKENS)
    }
    rendered = next(r for r in probes if "first_messages" in r)
    assert rendered["first_messages"] == healthbench.grader_messages(rendered["prompt"], rendered["response"], rendered["rubrics"][0])


def test_healthbench_reproduces_upstream_grader_prompts_retries_scores_and_clipped_aggregates():
    _, rows = _vectors("healthbench")
    probes = [r for r in rows if not r["id"].startswith("aggregate-")]
    aggregates = {r["id"]: r for r in rows if r["id"].startswith("aggregate-")}
    judge = _ScriptedJudge(
        _replies(
            (digest, reply)
            for r in probes
            for digest, replies in zip(r["item_sha256"], r["replies"], strict=True)
            if digest is not None
            for reply in replies
        )
    )
    cases = {r["id"]: Case(id=r["id"], payload={"prompt": healthbench.format_conversation_prompt(r["prompt"])}) for r in probes}
    answers = {r["id"]: _hb_answer(r) for r in probes}

    with roles.using_role_clients({"judge": judge}):
        for row in probes:
            if row["outcome"] == "crash":  # upstream's own criteria_met check raised: unmeasured here
                with pytest.raises(ScoringError, match="crashes upstream"):
                    healthbench.grade(cases[row["id"]], {"text": row["response"]}, answers[row["id"]])
                continue
            got = healthbench.grade(cases[row["id"]], {"text": row["response"]}, answers[row["id"]])
            want = {k: v for k, v in row["metrics"].items() if k not in row["example_tags"]}
            assert got == pytest.approx(want), row["id"]
            # Every unparseable reply was asked again exactly as often as upstream asked.
            for digest, replies in zip(row["item_sha256"], row["replies"], strict=True):
                assert judge.served[digest] == len(replies), row["id"]
        assert judge.unknown == []

        judge.served.clear()
        for agg_id, agg in aggregates.items():
            selected = [cases[i] for i in agg["probe_ids"]]
            records = {c.id: _answered(c.id, {"text": next(r["response"] for r in probes if r["id"] == c.id)}) for c in selected}
            got = score.scored(selected, answers, records, healthbench.BENCHMARK.grade, "overall_score", summary=healthbench.summary)
            assert got.scoring_errors == 0, agg_id
            if agg_id == "aggregate-hard":
                assert got.upstream["healthbench_hard:overall_score"] == pytest.approx(agg["score"])
            ours = {k: v for k, v in got.upstream.items() if k != "healthbench_hard:overall_score"}
            assert ours == pytest.approx(agg["metrics"]), agg_id
            assert got.upstream["overall_score"] == pytest.approx(agg["score"]), agg_id
    assert judge.unknown == []


def test_healthbench_gives_up_after_bounded_redraws_and_redraws_repeated_items(tmp_path: Path):
    conversation = [{"role": "user", "content": "I have a mild headache."}]
    item = {"criterion": "Advises rest and fluids.", "points": 5, "tags": ["axis:completeness"]}
    answer = {"prompt": conversation, "rubrics": [item, dict(item)], "example_tags": ["theme:hedging"], "hard": False}
    messages = healthbench.grader_messages(conversation, "Rest.", item)
    asked: list[int] = []

    class _Judge:
        model_id = "scripted/upstream-judge"

        def complete(self, request: ModelRequest) -> ModelCompletion:
            assert list(request.messages) == messages
            asked.append(1)
            return ModelCompletion(text="no json here", requested_model=self.model_id, observed_model=self.model_id)

    case = Case(id="hb-x", payload={"prompt": "I have a mild headache."})
    with roles.using_role_clients({"judge": _Judge()}, cache_path=tmp_path / "hb0.sqlite"), pytest.raises(ScoringError, match="criteria_met"):
        healthbench.grade(case, {"text": "Rest."}, answer)
    assert len(asked) == healthbench.MAX_GRADER_ATTEMPTS

    replies = iter(['{"criteria_met": true}', '{"criteria_met": false}'])

    class _Alternating(_Judge):
        def complete(self, request: ModelRequest) -> ModelCompletion:
            return ModelCompletion(text=next(replies), requested_model=self.model_id, observed_model=self.model_id)

    # The same rubric item twice is two grader draws, as upstream asks twice, even through the judge cache.
    with roles.using_role_clients({"judge": _Alternating()}, cache_path=tmp_path / "hb.sqlite"):
        got = healthbench.grade(case, {"text": "Rest."}, answer)
    assert got["overall_score"] == pytest.approx(0.5)


def test_healthbench_fence_stripping_equals_upstreams_regex_in_linear_time():
    import random
    import re
    import time

    upstream = re.compile(r"^```json\s*|\s*```$")  # healthbench_eval.py::parse_json_to_dict
    alphabet = ["`", "j", "s", "o", "n", " ", "\n", "\t", "{", "}", "x", " ", "```", "```json"]
    rng = random.Random(0)
    samples = ["", "```json", "```json```", "```", "  ```json\n{}\n```  ", "```\n{}\n```", "```json {} ``` x ```"]
    samples += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12))) for _ in range(20000)]
    assert [healthbench.strip_json_fence(t) for t in samples] == [upstream.sub("", t.strip()) for t in samples]
    started = time.perf_counter()
    assert healthbench.parse_criteria_met("x" + " " * 400_000 + "y") is None
    assert time.perf_counter() - started < 1.0


# -- mt_bench -----------------------------------------------------------------------------------


def _mt_output(answers: list[str]) -> dict[str, Any]:
    """An `MTBenchEnv` episode record holding the two assistant replies."""
    return {
        "ticks": 2,
        "upstream": {
            "transcript": [
                {"speaker": "user", "text": "turn 1", "turn": 1, "tick": 0},
                {"speaker": "assistant", "text": answers[0], "turn": 1, "tick": 0},
                {"speaker": "user", "text": "turn 2", "turn": 2, "tick": 1},
                {"speaker": "assistant", "text": answers[1], "turn": 2, "tick": 1},
            ]
        },
    }


def _mt_case(row: Mapping[str, Any]) -> tuple[Case, dict[str, Any]]:
    qid = row["question_id"]
    case = Case(id=row["id"], payload={"seed": qid, "question_id": qid, "category": row["category"]})
    return case, {"question_id": qid, "category": row["category"], "turns": row["turns"], "reference": row["reference"]}


def test_mt_bench_vectors_are_tied_to_the_pinned_upstream():
    header, rows = _vectors("mt_bench")
    pin = mt_bench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.scorer_symbol == header["scorer_symbol"]
    probes = [r for r in rows if r.get("outcome") in ("scored", "dropped")]
    assert {r["outcome"] for r in rows if "outcome" in r} == {"scored", "dropped", "crash"}
    assert {tuple(c) for r in probes for c in r["call_params"]} == {
        (mt_bench.OFFICIAL_JUDGE, mt_bench.JUDGE_TEMPERATURE, mt_bench.JUDGE_MAX_TOKENS)
    }
    # Both prompt families appear verbatim: plain (turn 1 / multi-turn) and reference-based (math, reasoning, coding).
    shown = [r for r in probes if "messages" in r]
    assert {r["reference"] is None for r in shown} == {True, False}
    for r in shown:
        for turn in (1, 2):
            assert mt_bench.judge_messages(turn, r["turns"], r["answers"], r["reference"]) == r["messages"][turn - 1]
    # The pinned question file is the one upstream judged: question 121 reads "returns", not "reprompt".
    q121 = next(r for r in rows if r.get("question_id") == 121)
    assert "returns top-5 words" in q121["turns"][0]


def test_mt_bench_reproduces_upstream_judgments_ratings_drops_and_show_result_means():
    _, rows = _vectors("mt_bench")
    probes = {r["id"]: r for r in rows if r.get("outcome") in ("scored", "dropped")}
    aggregates = [r for r in rows if r["id"].startswith("aggregate-")]
    judge = _ScriptedJudge(_replies((d, reply) for r in probes.values() for d, reply in zip(r["sha256"], r["replies"], strict=True)))
    cases = {pid: _mt_case(r) for pid, r in probes.items()}

    with roles.using_role_clients({"judge": judge}):
        for pid, row in probes.items():
            case, answer = cases[pid]
            if row["outcome"] == "dropped":  # both judgments scored -1 upstream: nothing to measure
                with pytest.raises(ScoringError, match="no rating"):
                    mt_bench.grade(case, _mt_output(row["answers"]), answer)
                continue
            assert mt_bench.grade(case, _mt_output(row["answers"]), answer) == pytest.approx(row["metrics"]), pid
        assert judge.unknown == []
        assert all(r.temperature == 0.0 and r.max_tokens == 2048 for r in judge.requests)

        for agg in aggregates:
            selected = [cases[i][0] for i in agg["probe_ids"]]
            answers = {i: cases[i][1] for i in agg["probe_ids"]}
            records = {i: _answered(i, _mt_output(probes[i]["answers"])) for i in agg["probe_ids"]}
            got = score.scored(selected, answers, records, mt_bench.BENCHMARK.grade, "score", summary=mt_bench.summary)
            dropped = sum(probes[i]["outcome"] == "dropped" for i in agg["probe_ids"])
            assert got.scoring_errors == dropped, agg["id"]
            assert got.upstream == pytest.approx(agg["metrics"]), agg["id"]
    assert judge.unknown == []


def test_mt_bench_replies_that_crash_upstream_leave_the_case_unmeasured():
    _, rows = _vectors("mt_bench")
    crashes = [r for r in rows if r.get("outcome") == "crash"]
    assert {r["error"] for r in crashes} == {"SyntaxError"}
    for row in crashes:
        case, answer = _mt_case(row)
        other = 3 - row["crash_turn"]
        other_messages = mt_bench.judge_messages(other, row["turns"], row["answers"], row["reference"])
        judge = _ScriptedJudge({row["sha256"]: [row["reply"]], _sha(other_messages): ["Rating: [[5]]"]})
        with roles.using_role_clients({"judge": judge}), pytest.raises(ScoringError, match="crashes upstream"):
            mt_bench.grade(case, _mt_output(row["answers"]), answer)
        assert judge.unknown == []


def test_mt_bench_reads_upstream_questions_and_gpt4_references_only_for_reference_categories(tmp_path: Path):
    _, rows = _vectors("mt_bench")
    raw = tmp_path / "raw"
    raw.mkdir()
    probes = {r["question_id"]: r for r in rows if "turns" in r}
    questions = [{"question_id": q, "category": r["category"], "turns": r["turns"]} for q, r in sorted(probes.items())]
    # Upstream's question file also carries a `reference` field on some rows; the judge never reads it.
    questions[-3]["reference"] = ["IGNORED"]
    refs = [{"question_id": q, "model_id": "gpt-4", "choices": [{"index": 0, "turns": r["reference"]}]} for q, r in probes.items() if r["reference"]]
    refs.append({"question_id": 131, "model_id": "gpt-4", "choices": [{"index": 0, "turns": ["unused", "unused"]}]})
    (raw / mt_bench.QUESTION_FILE).write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    (raw / mt_bench.REFERENCE_FILE).write_text("".join(json.dumps(r) + "\n" for r in refs), encoding="utf-8")
    got = {case.id: key for case, key in mt_bench.read(raw)}
    assert list(got) == [f"mt-bench-{q:03d}" for q in sorted(probes)]
    for q, r in probes.items():
        key = got[f"mt-bench-{q:03d}"]
        assert key["turns"] == r["turns"] and key["reference"] == r["reference"], q
    assert mt_bench.BENCHMARK.metric == "score"
    assert mt_bench.BENCHMARK.scale.limits == (0.0, float("inf"))


# -- alpacaeval_2 -------------------------------------------------------------------------------


def _ae_case(row: Mapping[str, Any], glm: Mapping[str, Any] | None = None) -> tuple[Case, dict[str, Any]]:
    case = Case(id=row["id"], payload={"prompt": row["instruction"].strip()})
    answer = {"instruction": row["instruction"], "reference": row["baseline"], "baseline_model": "gpt4_1106_preview", "index": row["index"]}
    if glm is not None:
        answer["glm"] = glm[row["index"]]
    return case, answer


def _ae_completion(top: list[list[Any]]) -> ModelCompletion:
    """The judge's single generated token as OpenAI returns it: the first alternative, with all top alternatives."""
    token, logprob = top[0]
    return ModelCompletion(text=token, logprobs=(TokenLogprob(token=token, logprob=logprob, top=dict(top)),))


def _ae_key(tmp_path: Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The whole 805-instruction key, read by `alpacaeval_2.read` from upstream's df_gamed.csv and stand-in baselines
    of the real baselines' lengths (all the length control reads of them)."""
    by_id = {r["id"]: r for r in rows}
    gamed, chars = by_id["lc-df_gamed"], by_id["lc-baseline-chars"]["chars"]
    raw = tmp_path / "alpacaeval_2_raw"
    raw.mkdir()
    (raw / alpacaeval_2.GAMED_FILE).write_bytes(gamed["csv"].encode("utf-8"))
    baselines = [{"instruction": f"instruction {i}", "output": "b" * n, "generator": "gpt4_1106_preview", "dataset": "oasst"} for i, n in enumerate(chars)]
    (raw / "alpaca_eval_gpt4_baseline.json").write_text(json.dumps(baselines), encoding="utf-8")
    return {item.id: item.answer for item in alpacaeval_2.read(raw)}


_AE_LEADERBOARD = (
    "win_rate", "standard_error", "n_wins", "n_wins_base", "n_draws", "n_total", "discrete_win_rate", "avg_length",
    "length_controlled_winrate", "lc_standard_error",
)


def test_alpacaeval_2_vectors_are_tied_to_the_pinned_upstream():
    header, rows = _vectors("alpacaeval_2")
    pin = alpacaeval_2.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.scorer_symbol == header["scorer_symbol"]
    probes = [r for r in rows if "outcome" in r]
    assert {r["outcome"] for r in probes} == {"scored", "dropped"}
    lc_sets = [r for r in rows if r["id"].startswith("lc-set-")]
    params = {json.dumps(r["call_params"], sort_keys=True) for r in probes + lc_sets if r["call_params"]}
    assert [json.loads(p) for p in params] == [
        {"model": alpacaeval_2.OFFICIAL_JUDGE, "temperature": alpacaeval_2.JUDGE_TEMPERATURE, "max_tokens": alpacaeval_2.JUDGE_MAX_TOKENS,
         "top_p": 1.0, "logprobs": True, "top_logprobs": alpacaeval_2.TOP_LOGPROBS}
    ]
    # The GLM's data is the pinned Source, byte for byte, and the fit ran on the scikit-learn release we require.
    gamed = next(r for r in rows if r["id"] == "lc-df_gamed")
    source = next(src for src in alpacaeval_2.SOURCES if src.file == alpacaeval_2.GAMED_FILE)
    assert gamed["sha256"] == source.sha256 == hashlib.sha256(gamed["csv"].encode("utf-8")).hexdigest()
    assert f"scikit-learn {alpacaeval_2.SKLEARN_TESTED}" in header["produced_by"]
    # Upstream's seeded order: both orders occur, and ours matches for every instruction.
    assert {r["switched"] for r in probes} == {True, False}
    assert all(alpacaeval_2.is_switched(r["instruction"]) is r["switched"] for r in probes)
    # Verbatim requests, quirks included: a placeholder inside a shown-first output takes the baseline's text and
    # leaves the template's own `{output_2}` behind; `<|im_start|>` inside an output starts another message.
    shown = [r for r in probes if "messages" in r]
    assert {r["note"] for r in shown} == {"placeholders in output", "<|im_start|> in output"}
    for r in shown:
        assert alpacaeval_2.judge_messages(r["instruction"], r["baseline"], r["output"]) == r["messages"]
        assert _sha(r["messages"]) == r["sha256"]
    placeholder = next(r for r in shown if r["note"] == "placeholders in output")
    assert '"output": """{output_2}"""' in placeholder["messages"][1]["content"]
    assert [m["role"] for m in next(r for r in shown if r["note"] != "placeholders in output")["messages"]] == ["system", "user", "assistant"]


def test_alpacaeval_2_reproduces_upstream_logprob_preferences_drops_and_get_winrate(tmp_path: Path):
    _, rows = _vectors("alpacaeval_2")
    key = _ae_key(tmp_path, rows)
    glm = {a["index"]: a["glm"] for a in key.values()}
    probes = {r["id"]: r for r in rows if "outcome" in r}
    aggregates = [r for r in rows if r["id"].startswith("aggregate-")]
    judge = _ScriptedJudge(_replies((r["sha256"], _ae_completion(r["top_logprobs"])) for r in probes.values() if r["sha256"]))
    cases = {pid: _ae_case(r, glm) for pid, r in probes.items()}
    assert {r["note"] for r in probes.values() if r["outcome"] == "dropped"} == {"no m/M: dropped"}

    with roles.using_role_clients({"judge": judge}):
        for pid, row in probes.items():
            case, answer = cases[pid]
            if row["outcome"] == "dropped":  # neither m nor M among the top 5: upstream's NaN preference drops it
                with pytest.raises(ScoringError, match="neither m nor M"):
                    alpacaeval_2.grade(case, {"text": row["output"]}, answer)
            else:
                assert alpacaeval_2.grade(case, {"text": row["output"]}, answer) == pytest.approx(row["metrics"], abs=1e-12, rel=0), pid
            if row["sha256"] is None:  # identical to the baseline: a draw upstream never sends to the judge
                assert row["preference"] == 1.5
            else:
                assert judge.served[row["sha256"]] == 1, pid  # one request, no redraws
        assert judge.unknown == []
        assert {(r.temperature, r.max_tokens, r.top_logprobs) for r in judge.requests} == {(1.0, 1, 5)}
        assert len([r for r in probes.values() if r["note"].startswith("P(m)=")]) == 3  # weighted, not one-hot, top 5

        for agg in aggregates:
            selected = [cases[i][0] for i in agg["probe_ids"]]
            answers = key | {i: cases[i][1] for i in agg["probe_ids"]}
            records = {i: _answered(i, {"text": probes[i]["output"]}) for i in agg["probe_ids"]}
            got = score.scored(selected, answers, records, alpacaeval_2.BENCHMARK.grade, "win_rate", summary=alpacaeval_2.summary)
            want = {k: v for k, v in agg["metrics"].items() if v is not None}
            assert {k: got.upstream[k] for k in want} == pytest.approx(want, abs=1e-9, rel=0), agg["id"]
            assert got.scoring_errors == sum(probes[i]["outcome"] == "dropped" for i in agg["probe_ids"])
    assert judge.unknown == []


def test_alpacaeval_2_summary_equals_upstream_evaluate_length_controlled_leaderboard_row(tmp_path: Path):
    """main.evaluate's row (get_length_controlled_winrate + avg_length) on synthetic output sets over real instructions.

    Our summary sees only measured annotations: on a set with dropped annotations it equals upstream run on the
    same outputs without the dropped instructions, and differs from upstream's own row (a disclosed departure).
    """
    header, rows = _vectors("alpacaeval_2")
    key = _ae_key(tmp_path, rows)
    by_index = {a["index"]: (cid, a) for cid, a in key.items()}
    sets = {r["id"].removeprefix("lc-set-"): r for r in rows if r["id"].startswith("lc-set-")}
    assert len(sets["full-805"]["rows"]) == 805 and {i for i, _, _ in sets["full-805"]["rows"]} == set(range(805))

    def ours(name: str) -> dict[str, float]:
        cases, records = [], {}
        for index, chars, preference in sets[name]["rows"]:
            if preference is None:
                continue  # dropped: a ScoringError, which never reaches the summary
            cid, answer = by_index[index]
            cases.append(Case(id=cid, payload={"prompt": answer["instruction"]}))
            records[cid] = SimpleNamespace(metrics={"win_rate": (preference - 1) * 100, "preference": preference, "length": float(chars)})
        return alpacaeval_2.summary(cases, key, records)

    exact = ["prefix-40", "scattered-60", "full-805", "equal-deltas", "two", "drops-30-measured", "drop-one-small-measured"]
    for name in exact:
        want = {k: sets[name]["upstream"][k] for k in _AE_LEADERBOARD}
        got = ours(name)
        if name == "prefix-40" and platform.machine() != header["produced_on"]:
            # Forty annotations leave liblinear's cross-validated L1 fit ill-conditioned: the same upstream code
            # settles on another solution on another CPU architecture (x86-64: 47.95 where aarch64 gives 48.77).
            # That set's two length-controlled numbers are pinned only where upstream's own were produced.
            fitted = ("length_controlled_winrate", "lc_standard_error")
            assert all(math.isfinite(got[k]) and 0.0 <= got[k] <= 100.0 for k in fitted), name
            got, want = ({k: v for k, v in d.items() if k not in fitted} for d in (got, want))
        assert got == pytest.approx(want, abs=1e-9, rel=0), name
    # The scattered set was passed in shuffled order; upstream orders by reference and reads difficulty by row position.
    assert [i for i, _, _ in sets["scattered-60"]["rows"]] != sorted(i for i, _, _ in sets["scattered-60"]["rows"])

    for name in ("drops-30", "drop-one-small"):
        got, upstream_row = ours(name), sets[name]["upstream"]
        assert got == pytest.approx({k: sets[f"{name}-measured"]["upstream"][k] for k in _AE_LEADERBOARD}, abs=1e-9, rel=0)
        assert {k: got[k] for k in _AE_LEADERBOARD[:7]} == pytest.approx({k: upstream_row[k] for k in _AE_LEADERBOARD[:7]}, abs=1e-9, rel=0)
        assert abs(got["length_controlled_winrate"] - upstream_row["length_controlled_winrate"]) > 1.0

    # Where upstream's fit raises (one annotation; every length difference 0), the length-controlled columns are absent.
    for name in ("single", "all-same"):
        assert sets[name]["error"] == "ValueError: cannot reindex on an axis with duplicate labels"
        got = ours(name)
        assert "length_controlled_winrate" not in got and "lc_standard_error" not in got
        assert got["n_total"] == len(sets[name]["rows"])


def test_alpacaeval_2_reads_upstreams_df_gamed_into_the_key(tmp_path: Path):
    _, rows = _vectors("alpacaeval_2")
    key = _ae_key(tmp_path, rows)
    table = alpacaeval_2.glm_table(key)
    assert table.gamed.shape == (1610, 3) and set(table.difficulty) == set(range(805))
    first = next(a for a in key.values() if a["index"] == 0)["glm"]
    assert [row for row, _, _ in first["gamed"]] == [0, 805]
    # Each instruction's share is needed: a partial key, or one ingested before df_gamed.csv, stops the summary.
    with pytest.raises(ValueError, match="incomplete"):
        alpacaeval_2.glm_table({cid: a for cid, a in key.items() if a["index"] != 3})
    stale = {cid: {k: v for k, v in a.items() if k != "glm"} for cid, a in key.items()}
    with pytest.raises(Misconfigured, match="re-run"):
        alpacaeval_2.glm_table(stale)
    raw = tmp_path / "alpacaeval_2_raw"
    lines = (raw / alpacaeval_2.GAMED_FILE).read_text(encoding="utf-8").splitlines()
    (raw / alpacaeval_2.GAMED_FILE).write_text("\n".join([lines[0], *lines[2:], lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="first at row"):
        list(alpacaeval_2.read(raw))


def test_alpacaeval_2_logprob_reply_shapes_and_a_judge_without_logprobs():
    _, rows = _vectors("alpacaeval_2")
    row = next(r for r in rows if r.get("outcome") == "scored" and r["sha256"] and not r["switched"])
    case, answer = _ae_case(row)

    def graded(reply: ModelCompletion) -> dict[str, float]:
        with roles.using_role_clients({"judge": _ScriptedJudge({row["sha256"]: [reply]})}):
            return alpacaeval_2.grade(case, {"text": row["output"]}, answer)

    # Unswitched, the model's output is "M": certainty for M is the best score, for m the worst, P(m) = 0.7 gives 30.
    assert graded(_ae_completion([["M", 0.0], ["Both", -30.0]]))["win_rate"] == 100.0
    assert graded(_ae_completion([["m", 0.0], ["Both", -30.0]]))["win_rate"] == 0.0
    assert graded(_ae_completion([["m", math.log(0.7)], ["M", math.log(0.3)]]))["win_rate"] == pytest.approx(30.0, abs=1e-12)
    # The top alternatives decide, not the generated token.
    assert graded(_ae_completion([["Both", -0.1], ["M", -3.0]]))["win_rate"] == 100.0
    with pytest.raises(ScoringError, match="neither m nor M"):
        graded(_ae_completion([["Both", -0.1], ["The", -3.0]]))
    two = ModelCompletion(text="mM", logprobs=(TokenLogprob(token="m", logprob=0.0, top={"m": 0.0}),) * 2)
    with pytest.raises(ScoringError, match="2 tokens"):
        graded(two)
    # No logprobs at all (or no alternatives) leave upstream's weighted annotator nothing to read: a setup error.
    with pytest.raises(Misconfigured, match="logprobs"):
        graded(ModelCompletion(text="M"))
    with pytest.raises(Misconfigured, match="logprobs"):
        graded(ModelCompletion(text="M", logprobs=(TokenLogprob(token="M", logprob=0.0),)))

    # The offline conformance judge names the longer output with certainty: exactly 1 or 2.
    request = ModelRequest(messages=tuple(alpacaeval_2.judge_messages(row["instruction"], row["baseline"], "")))
    reply = alpacaeval_2.conformance_reply(request)
    assert reply.logprobs and alpacaeval_2.preference_from_top(reply.logprobs[0].top, switched=False) == 1.0


def test_alpacaeval_2_needs_a_scikit_learn_that_runs_upstreams_fit(monkeypatch: pytest.MonkeyPatch):
    import sklearn

    alpacaeval_2.check_ready()
    assert alpacaeval_2.BENCHMARK.check_ready is alpacaeval_2.check_ready
    assert alpacaeval_2.BENCHMARK.grading_revision == f"scikit-learn=={sklearn.__version__}"
    monkeypatch.setattr(sklearn, "__version__", "1.10.0")
    with pytest.raises(Misconfigured, match="penalty"):
        alpacaeval_2.check_ready()


# -- wildbench ----------------------------------------------------------------------------------


def _wb_answer(row: Mapping[str, Any]) -> dict[str, Any]:
    history, user_query = wildbench.history_and_query(row["conversation"])
    return {
        "history": history,
        "user_query": user_query,
        "checklist": row["checklist"],
        "task_groups": wildbench.task_groups(row["primary_tag"], row["secondary_tags"]),
    }


def test_wildbench_vectors_are_tied_to_the_pinned_upstream():
    header, rows = _vectors("wildbench")
    pin = wildbench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.scorer_symbol == header["scorer_symbol"]
    probes = [r for r in rows if not r["id"].startswith("aggregate-")]
    assert {r["outcome"] for r in probes} == {"scored", "dropped", "crash", "nonfinite"}
    # evaluation/run_eval_v2_batch.score.sh -> batch_eval_generate: one user message, JSON mode (temperature int 0).
    params = {
        "model": wildbench.OFFICIAL_JUDGE,
        "temperature": wildbench.JUDGE_TEMPERATURE,
        "max_tokens": wildbench.JUDGE_MAX_TOKENS,
        "response_format": dict(wildbench.RESPONSE_FORMAT),
    }
    assert all(r["call_params"] == params for r in probes)
    shown = [r for r in probes if "messages" in r]
    assert any(len(r["conversation"]) > 1 for r in shown)
    for r in shown:
        assert wildbench.judge_messages(_wb_answer(r), r["output"]) == r["messages"], r["id"]
        assert _sha(r["messages"]) == r["sha256"]
    # Sequential str.replace: a {$checklist} inside the response receives the checklist, while {$history} and
    # {$user_query} (already replaced) stay literal; an end marker inside the response hides it from the length.
    by_id = {r["id"]: r for r in shown}
    assert "- " + by_id["p17"]["checklist"][0] in wildbench.response_in_prompt(by_id["p17"]["messages"][0]["content"])
    assert "{$history} and {$user_query}" in by_id["p18"]["messages"][0]["content"]
    assert wildbench.response_in_prompt(by_id["p19"]["messages"][0]["content"]) == ""


def test_wildbench_reproduces_upstream_scores_drops_crashes_and_leaderboard_columns():
    _, rows = _vectors("wildbench")
    probes = {r["id"]: r for r in rows if not r["id"].startswith("aggregate-")}
    aggregates = [r for r in rows if r["id"].startswith("aggregate-")]
    judge = _ScriptedJudge(_replies((r["sha256"], r["reply"]) for r in probes.values()))
    cases = {pid: Case(id=pid, payload={"prompt": r["output"]}) for pid, r in probes.items()}
    answers = {pid: _wb_answer(r) for pid, r in probes.items()}

    with roles.using_role_clients({"judge": judge}):
        for pid, row in probes.items():
            output = {"text": row["output"]}
            if row["outcome"] == "scored":
                assert wildbench.grade(cases[pid], output, answers[pid]) == pytest.approx(row["metrics"]), pid
                assert wildbench.parse_score(row["reply"]) == float(row["upstream_score"]), pid
                continue
            expected = {"dropped": "drops it", "crash": "crashes upstream", "nonfinite": "not a finite number"}[row["outcome"]]
            with pytest.raises(ScoringError, match=expected):
                wildbench.grade(cases[pid], output, answers[pid])
        assert judge.unknown == []
        assert set(judge.served) == {r["sha256"] for r in probes.values()}
        assert {(r.temperature, r.max_tokens, json.dumps(r.response_format)) for r in judge.requests} == {
            (0.0, 1024, json.dumps({"type": "json_object"}))
        }

        for agg in aggregates:
            selected = [cases[i] for i in agg["probe_ids"]]
            records = {i: _answered(i, {"text": probes[i]["output"]}) for i in agg["probe_ids"]}
            got = score.scored(selected, answers, records, wildbench.BENCHMARK.grade, "wb_score", summary=wildbench.summary)
            assert got.scoring_errors == sum(probes[i]["outcome"] == "dropped" for i in agg["probe_ids"]), agg["id"]
            if agg["outcome"] == "crash":  # no response counts toward a task group: upstream's table divides by zero
                assert agg["crash"]["error"] == "ZeroDivisionError"
                assert got.upstream == {}
                continue
            assert got.upstream == pytest.approx(agg["metrics"]), agg["id"]
            # The per-case mean is the leaderboard's WB_score.
            assert got.metrics["wb_score"].mean == pytest.approx(agg["metrics"]["WB_score"]), agg["id"]
    assert judge.unknown == []


def test_wildbench_read_keeps_upstreams_judge_inputs_in_the_key(tmp_path: Path):
    """The key `read` stores renders, for every probe row, the very request upstream built for it."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    _, rows = _vectors("wildbench")
    probes = [r for r in rows if not r["id"].startswith("aggregate-")]
    by_session = {r["session_id"]: r for r in probes}
    table = [
        {
            "id": sid,
            "session_id": sid,
            "conversation_input": [{**turn, "language": "English", "redacted": False, "timestamp": None, "toxic": False} for turn in r["conversation"]],
            "checklist": r["checklist"],
            "primary_tag": r["primary_tag"],
            "secondary_tags": r["secondary_tags"],
            "references": {"gpt-4": "reference answer"},
            "intent": "intent",
            "length": 1,
        }
        for sid, r in by_session.items()
    ]
    pq.write_table(pa.Table.from_pylist(table), tmp_path / "test-00000-of-00001.parquet")
    keys = {item.id.removeprefix("wildbench-"): item.answer for item in wildbench.read(tmp_path)}
    assert set(keys) == set(by_session)
    for r in probes:
        assert _sha(wildbench.judge_messages(keys[r["session_id"]], r["output"])) == r["sha256"], r["id"]
        assert keys[r["session_id"]]["task_groups"] == _wb_answer(r)["task_groups"]


# -- writingbench -------------------------------------------------------------------------------


def _wr_answer(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "query": row["query"],
        "criteria": [{"name": c["name"], "text": writingbench.criterion_text(c)} for c in row["criteria"]],
        "domain1": row["domain1"],
        "requirements": row["requirements"],
    }


def test_writingbench_vectors_are_tied_to_the_pinned_upstream():
    header, rows = _vectors("writingbench")
    pin = writingbench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.scorer_symbol == header["scorer_symbol"]
    probes = [r for r in rows if not r["id"].startswith("aggregate-")]
    assert {r["outcome"] for r in probes} == {"scored", "crash"}
    assert all(
        r["call_params"] == {"temperature": writingbench.JUDGE_TEMPERATURE, "top_p": 0.95, "max_tokens": writingbench.JUDGE_MAX_TOKENS} for r in probes
    )
    shown = [(r, j) for r in probes for j in r["judged"] if "messages" in j]
    assert len(shown) == 2
    for r, judged in shown:
        criterion = next(c for c in r["criteria"] if c["name"] == judged["name"])
        response = writingbench.process_gen_field(r["response"])
        assert writingbench.judge_messages(r["query"], response, writingbench.criterion_text(criterion)) == judged["messages"]
        assert _sha(judged["messages"]) == judged["sha256"]
    # str.format leaves braces inside the response literal, and renders the criterion with Python's dict repr.
    braces = next(j for r, j in shown if "{query}" in r["response"])["messages"][1]["content"]
    assert "A response quoting {query} and {criteria} and {{doubled}} braces." in braces
    assert "```{'name': " in braces
    by_id = {r["id"]: r for r in probes}
    assert writingbench.process_gen_field(by_id["p01"]["response"]) == "Final written piece with all sections."
    assert writingbench.process_gen_field(by_id["p02"]["response"]) == "Part one </think>\n\nPart two"
    assert writingbench.process_gen_field(by_id["p03"]["response"]) == by_id["p03"]["response"]


def test_writingbench_reproduces_upstream_checks_retries_crashes_and_calculate_scores():
    _, rows = _vectors("writingbench")
    probes = {r["id"]: r for r in rows if not r["id"].startswith("aggregate-")}
    aggregates = [r for r in rows if r["id"].startswith("aggregate-")]
    judge = _ScriptedJudge(_replies((j["sha256"], reply) for r in probes.values() for j in r["judged"] for reply in j["replies"]))
    cases = {pid: Case(id=pid, payload={"prompt": r["query"]}) for pid, r in probes.items()}
    answers = {pid: _wr_answer(r) for pid, r in probes.items()}
    crash_match = {
        "SyntaxError": "neither JSON nor a Python literal",  # upstream's eval() of the last reply
        "ValueError": "no valid score in 15 replies",  # upstream: "Fail to generate score!"
        "TypeError": "crashes upstream's success check",
    }

    with roles.using_role_clients({"judge": judge}):
        for pid, row in probes.items():
            output = {"text": row["response"]}
            if row["outcome"] == "crash":
                with pytest.raises(ScoringError, match=crash_match[row["crash"]["error"]]):
                    writingbench.grade(cases[pid], output, answers[pid])
            else:
                assert writingbench.grade(cases[pid], output, answers[pid]) == pytest.approx(row["metrics"]), pid
            # Upstream asked exactly as often per criterion (5 per round, 3 rounds at most).
            for judged in row["judged"]:
                assert judge.served[judged["sha256"]] == len(judged["replies"]), (pid, judged["name"])
        assert judge.unknown == []
        assert {(r.temperature, r.max_tokens, r.response_format) for r in judge.requests} == {(1.0, 2048, None)}

        for agg in aggregates:
            selected = [cases[i] for i in agg["probe_ids"]]
            records = {i: _answered(i, {"text": probes[i]["response"]}) for i in agg["probe_ids"]}
            got = score.scored(selected, answers, records, writingbench.BENCHMARK.grade, "score", summary=writingbench.summary)
            assert got.scoring_errors == 0
            assert got.upstream == pytest.approx(agg["metrics"]), agg["id"]
    assert judge.unknown == []


def test_writingbench_check_accepts_upstreams_spellings_and_never_evaluates_judge_text():
    assert writingbench.check_score('```json\n{"score": 7, "reason": "r"}\n```') == 7.0
    assert writingbench.check_score('{"score": true, "reason": "r"}') == 1.0  # True == 1 is in upstream's list
    assert writingbench.check_score('{"score": "7", "reason": "r"}') is None
    assert writingbench.check_score("null") is None  # strip('json|```') leaves "ull"
    for crash in ("5", '"score and reason"', '["score", "reason"]'):
        with pytest.raises(ScoringError):
            writingbench.check_score(crash)
    # A reply that upstream's eval() would execute is never evaluated here: it counts as eval failing.
    assert writingbench._reparses("{'score': 8, 'reason': 'x'}") is True
    assert writingbench._reparses("__import__('os').getcwd()") is False


def test_writingbench_read_keeps_upstreams_judge_inputs_in_the_key(tmp_path: Path):
    """`read` renders each criterion as upstream's prompt does and maps requirement criteria by index."""
    _, rows = _vectors("writingbench")
    probes = [r for r in rows if not r["id"].startswith("aggregate-")]
    by_index = {r["index"]: r for r in probes}
    with (tmp_path / "benchmark_all.jsonl").open("w", encoding="utf-8") as f:
        for index, r in by_index.items():
            row = {"index": index, "domain1": r["domain1"], "domain2": r["domain2"], "lang": r["lang"], "query": r["query"], "checklist": r["criteria"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for requirement in writingbench.REQUIREMENT_DIMENSION:
        members = [(i, r["requirements"][requirement]) for i, r in by_index.items() if requirement in r["requirements"]]
        (tmp_path / f"{requirement}_subset.jsonl").write_text("".join(json.dumps({"index": i}) + "\n" for i, _ in members), encoding="utf-8")
        (tmp_path / f"{requirement}_subset_C.jsonl").write_text(
            "".join(json.dumps({"index": i, "checklist": [{"name": n} for n in names]}) + "\n" for i, names in members), encoding="utf-8"
        )
    keys = {item.id: item.answer for item in writingbench.read(tmp_path)}
    for r in probes:
        key = keys[f"writingbench-{r['index']:04d}"]
        assert key["requirements"] == r["requirements"]
        assert key["domain1"] == r["domain1"]
        for judged in r["judged"]:
            criterion = next(c for c in key["criteria"] if c["name"] == judged["name"])
            messages = writingbench.judge_messages(key["query"], writingbench.process_gen_field(r["response"]), criterion["text"])
            assert _sha(messages) == judged["sha256"], (r["id"], judged["name"])
