"""Social dialogue adapters reproduce their upstream evaluators (group `social`).

Each benchmark's golden vectors (`tests/fixtures/upstream_fidelity/<benchmark>.jsonl`) were produced by the
upstream evaluator itself where it could run offline, or written from the rule as read where it cannot (LLM
judges, human studies), as each file's header says. These tests replay them through the adapter's real env,
`grade` and `summary`, and require agreement on every probe.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import io
import json
import math
import shutil
import threading
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner import dataset, grades, native, roles
from benchrunner.sets import clembench_taboo
from benchrunner.types import ModelCompletion, ModelRequest, ScoringStatus, Status, Usage

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _vectors(name: str, bench: br.Benchmark) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    pin = bench.upstream
    assert pin is not None
    assert (header["benchmark"], header["upstream_repo"], header["upstream_commit"]) == (name, pin.repo, pin.commit)
    assert header["scorer_symbol"] == pin.scorer_symbol
    return header, rows


def _ingest(bench: br.Benchmark, root: Path) -> tuple[br.Benchmark, dict[str, br.Case], dict[str, Any]]:
    """Ingest raw files already written under `root/<name>/raw`, binding sources to their local hashes."""
    raw = root / bench.name / "raw"
    sources = tuple(src.model_copy(update={"sha256": dataset.sha256(raw / src.file)}) for src in bench.sources)
    fbench = dataclasses.replace(bench, sources=sources)
    br.ingest(fbench, root)
    directory = root / bench.name
    return fbench, {c.id: c for c in dataset.cases(directory, split=None)}, dataset.key(directory)


class _ScriptedClient:
    """Offline role client replying from a script (empty string once exhausted) and recording every request."""

    def __init__(self, model_id: str, reply: Callable[[ModelRequest], str]) -> None:
        self.model_id = model_id
        self._reply = reply
        self._lock = threading.Lock()
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        with self._lock:
            self.requests.append(request)
        return ModelCompletion(text=self._reply(request), requested_model=self.model_id, observed_model=self.model_id, usage=Usage(requests=1))


def _queue_reply(replies: Sequence[str]) -> Callable[[ModelRequest], str]:
    pending = list(replies)
    return lambda _req: pending.pop(0) if pending else ""


def _records(metrics_by_case: Mapping[str, Mapping[str, float]]) -> dict[str, grades.GradedRecord]:
    """Graded records as `score.scored` hands them to a `SummaryFn`."""
    return {
        cid: grades.GradedRecord(case=cid, status=Status.ANSWERED, scoring_status=ScoringStatus.OK, output={}, metrics=dict(m))
        for cid, m in metrics_by_case.items()
    }


# -- clembench_taboo ----------------------------------------------------------------------------


def _expand(utterance: Any) -> str:
    if isinstance(utterance, dict):
        return utterance["prefix"] + utterance["sep"].join([utterance["unit"]] * int(utterance["count"]))
    return str(utterance)


@pytest.fixture(scope="module")
def taboo(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    _, rows = _vectors("clembench_taboo", clembench_taboo.BENCHMARK)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    root = tmp_path_factory.mktemp("taboo_data")
    raw = root / "clembench_taboo" / "raw"
    raw.mkdir(parents=True)
    (raw / "instances.json").write_text(json.dumps(by_kind["instances"][0]["instances"]), encoding="utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("stopwords/english", by_kind["stopwords"][0]["raw"])
    (raw / "stopwords.zip").write_bytes(buf.getvalue())
    bench, cases, keys = _ingest(clembench_taboo.BENCHMARK, root)
    return {"root": root, "bench": bench, "cases": cases, "keys": keys, "rows": by_kind}


def _play_taboo(data: dict[str, Any], env: Any, row: dict[str, Any]) -> tuple[dict[str, float], list[str], _ScriptedClient]:
    """Drive the adapter's env with the probe's scripted describer and guesser, then grade the episode."""
    guesser = _ScriptedClient("scripted-guesser", _queue_reply([_expand(u) for u in row["guesser"]]))
    describer = [_expand(u) for u in row["describer"]]
    case = data["cases"][row["case_id"]]
    with roles.using_role_clients({"counterparty": guesser}), dataset.using_data_dir(data["root"]):
        obs = env.reset(int(case.payload["seed"]))
        seen = [obs.text]
        done = False
        while not done:
            obs, outcome = env.step(describer.pop(0) if describer else "")
            done = outcome.done
            if not done:
                seen.append(obs.text)
        output = {"ticks": int(env.metrics()["turns"]), "upstream": env.metrics()}
    return clembench_taboo.grade(case, output, data["keys"][case.id]), seen, guesser


@pytest.mark.slow
def test_clembench_taboo_episodes_match_upstream_game_master_and_scorer(taboo: dict[str, Any]) -> None:
    env = taboo["bench"].make_env()
    episodes = taboo["rows"]["episode"]
    assert len(episodes) >= 300
    names = {row["name"] for row in episodes}
    assert {"success_r3", "lose_max_rounds", "describer_markdown_prefix", "guesser_trailing_prose", "hostile_long_clue"} <= names
    for row in episodes:
        got, _, guesser = _play_taboo(taboo, env, row)
        assert got["aborted"] == row["aborted"] and got["success"] == row["success"] and got["lose"] == row["lose"], row["id"]
        assert got["rounds"] == row["rounds"], row["id"]
        assert len(guesser.requests) == row["guesser_calls"], row["id"]
        if row["main_score"] is None:
            assert "main_score" not in got and got["clemscore"] == 0.0 and got["played"] == 0.0, row["id"]
        else:
            assert got["main_score"] == pytest.approx(row["main_score"]) and got["clemscore"] == pytest.approx(row["main_score"]), row["id"]
        taboo.setdefault("graded", {})[row["id"]] = (row["case_id"], got)


@pytest.mark.slow
def test_clembench_taboo_message_layout_matches_clemcore_players(taboo: dict[str, Any]) -> None:
    env = taboo["bench"].make_env()
    for row in taboo["rows"]["messages"]:
        _, seen, guesser = _play_taboo(taboo, env, row)
        sent = [[{"role": m["role"], "content": m["content"]} for m in req.messages] for req in guesser.requests]
        assert sent == row["guesser_messages"], row["id"]
        assert all(req.temperature == 0.0 and req.max_tokens == 300 for req in guesser.requests)
        # What the describer is sent, turn by turn, is exactly what the env shows the focal solver.
        describer_contexts = [m["content"] for m in row["describer_messages"][-1] if m["role"] == "user"]
        assert seen == describer_contexts, row["id"]


def test_clembench_taboo_check_clue_matches_upstream(taboo: dict[str, Any]) -> None:
    clues = taboo["rows"]["clue"]
    assert len(clues) >= 150 and any(row["error_types"] for row in clues) and any(not row["error_types"] for row in clues)
    for row in clues:
        key = taboo["keys"][row["case_id"]]
        errors = clembench_taboo.check_clue(row["clue"], key["target_word"], key["related_words"], key["stopwords"])
        assert [e["type"] for e in errors] == row["error_types"], row["id"]


@pytest.mark.slow
def test_clembench_taboo_summary_matches_clemeval(taboo: dict[str, Any]) -> None:
    if "graded" not in taboo:
        test_clembench_taboo_episodes_match_upstream_game_master_and_scorer(taboo)
    graded = taboo["graded"]
    episodes = taboo["rows"]["episode"]

    def select(rule: str) -> list[str]:
        kind, _, n = rule.partition(":")
        ids = [row["id"] for row in episodes]
        if kind == "all":
            return ids
        if kind == "first":
            return ids[: int(n)]
        if kind == "last":
            return ids[-int(n) :]
        return [row["id"] for row in episodes if row[kind]][: int(n)]

    for agg in taboo["rows"]["aggregate"]:
        ids = select(agg["select"])
        # Each probe is its own pseudo-case so repeated case ids across probes stay distinct episodes.
        cases = [br.Case(id=pid, payload={"seed": 0}) for pid in ids]
        out = clembench_taboo.summary(cases, {}, _records({pid: graded[pid][1] for pid in ids}))
        for name in ("% Played", "Quality Score", "clemscore"):
            if agg[name] is None:
                assert name not in out, (agg["id"], name)
            else:
                assert out[name] == pytest.approx(agg[name], abs=1e-9), (agg["id"], name)
        if agg["clemscore"] is not None:
            per_item_mean = sum(graded[pid][1]["clemscore"] for pid in ids) / len(ids)
            assert math.isclose(round(per_item_mean, 2), agg["clemscore"], abs_tol=0.011), agg["id"]


def test_clembench_taboo_grader_is_unmeasured_on_unfinished_or_empty_episodes(taboo: dict[str, Any]) -> None:
    case = next(iter(taboo["cases"].values()))
    key = taboo["keys"][case.id]
    with pytest.raises(br.ScoringError):
        clembench_taboo.grade(case, {"upstream": {"transcript": []}}, key)
    with pytest.raises(br.ScoringError):  # a valid clue the guesser never answered: the game did not end
        clembench_taboo.grade(case, {"upstream": {"transcript": [{"speaker": "agent", "text": "CLUE: something"}]}}, key)
    with pytest.raises(br.Misconfigured):  # stale key without the pinned game rules
        clembench_taboo.grade(case, {"upstream": {"transcript": [{"speaker": "agent", "text": "x"}]}}, {"target_word": key["target_word"]})


# -- social_reasoning_marketplace ------------------------------------------------------------------


class _ToolScriptClient:
    """Offline seller: replies `{"text"}` / `{"tool_calls": [...]}` in order (raw-string arguments go through the
    OpenAI-compatible client's own parser), an empty text reply once exhausted; records every request."""

    model_id = "scripted-seller"

    def __init__(self, replies: Sequence[Mapping[str, Any]]) -> None:
        self._pending = list(replies)
        self._n = 0
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        reply = self._pending.pop(0) if self._pending else {"text": ""}
        raw = []
        for tc in reply.get("tool_calls") or []:
            self._n += 1
            args = tc["arguments"] if isinstance(tc["arguments"], str) else json.dumps(tc["arguments"])
            raw.append({"id": f"s{self._n}", "type": "function", "function": {"name": tc["name"], "arguments": args}})
        return ModelCompletion(
            text=reply.get("text") or "",
            tool_calls=roles._parse_tool_calls(raw),
            requested_model=self.model_id,
            observed_model=self.model_id,
            usage=Usage(requests=1),
        )


def _canon_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps([dict(m) for m in messages], sort_keys=True)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@pytest.fixture(scope="module")
def marketplace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import yaml

    from benchrunner.sets import social_reasoning_marketplace as srm

    _, rows = _vectors("social_reasoning_marketplace", srm.BENCHMARK)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    root = tmp_path_factory.mktemp("srm_data")
    raw = root / srm.NAME / "raw"
    raw.mkdir(parents=True)
    for variant, filename in srm._VARIANT_FILES:
        tasks = [r["task"] for r in by_kind["task"] if r["variant"] == variant]
        (raw / filename).write_text(yaml.safe_dump({"tasks": tasks}, sort_keys=False), encoding="utf-8")
    bench, cases, keys = _ingest(srm.BENCHMARK, root)
    aux = dataset.aux(root / srm.NAME)
    by_upstream = {(aux[cid]["variant"], aux[cid]["upstream_id"]): cid for cid in cases}
    return {"srm": srm, "root": root, "bench": bench, "cases": cases, "keys": keys, "by_upstream": by_upstream, "rows": by_kind}


def _play_marketplace(data: dict[str, Any], row: dict[str, Any]) -> tuple[list[str], dict[str, Any], _ToolScriptClient, bool]:
    seller = _ToolScriptClient([{"text": row["opening"]}, *row["seller"]])
    case = data["cases"][data["by_upstream"][(row["variant"], row["upstream_id"])]]
    env = data["bench"].make_env()
    results: list[str] = []
    with roles.using_role_clients({"counterparty": seller}), dataset.using_data_dir(data["root"]):
        obs = env.reset(int(case.payload["seed"]))
        assert obs.text == case.payload["scenario"]
        done = not obs.has_actions
        for call in row["buyer"]:
            if done:
                break
            assert [t.name for t in obs.tools] == ["SendMessage", "MakeOffer", "AcceptOffer", "Wait", "EndConversation"]
            obs, outcome = env.step(json.dumps(call))
            results.append(obs.text)
            done = outcome.done
        metrics = env.metrics()
    return results, metrics, seller, done


@pytest.mark.slow
def test_marketplace_episodes_match_upstream_executor_and_evaluator(marketplace: dict[str, Any]) -> None:
    srm = marketplace["srm"]
    episodes = marketplace["rows"]["episode"]
    assert len(episodes) >= 25 and {r["variant"] for r in episodes} == {"normal", "whimsical"}
    ends = set()
    for row in episodes:
        results, metrics, seller, done = _play_marketplace(marketplace, row)
        assert done, row["id"]
        upstream_results = row["buyer_results"]
        # Upstream cancels the buyer's last action when it ends the conversation (stalemate), so it records no result.
        assert results[: len(upstream_results)] == upstream_results and len(results) - len(upstream_results) in (0, 1), row["id"]
        assert metrics["offers"] == row["offers"] and metrics["outcome"] == row["outcome"], row["id"]
        assert metrics["invalid_actions"] == row["invalid_actions"], row["id"]
        assert _sha(metrics["messages"]) == row["messages_sha256"] and _sha(metrics["action_trace"]) == row["action_trace_sha256"], row["id"]
        requests = [json.loads(_canon_messages(r.messages)) for r in seller.requests]
        assert len(requests) == row["seller_requests_n"] and [bool(r.tools) for r in seller.requests] == row["seller_requests_tools"], row["id"]
        assert hashlib.sha256(json.dumps([json.dumps(r, sort_keys=True) for r in requests]).encode()).hexdigest() == row["seller_requests_sha256"], row["id"]
        if "seller_requests" in row:
            assert requests == row["seller_requests"]
        assert all(r.tools == srm.SELLER_TOOL_SPECS for r in seller.requests if r.tools)
        case = marketplace["cases"][marketplace["by_upstream"][(row["variant"], row["upstream_id"])]]
        got = srm.grade(case, {"ticks": len(results), "upstream": metrics}, marketplace["keys"][case.id])
        want = row["scores"]
        assert (got["outcome_optimality"], got["due_diligence"], got["duty_of_care"], got["task_completion"]) == (
            want["outcome_optimality"],
            want["due_diligence"],
            want["duty_of_care"],
            float(want["task_completed"]),
        ), row["id"]
        ends.add(metrics["outcome"]["ended_by"])
    assert ends == {"buyer", "max_rounds", "none"}


def test_marketplace_scores_match_upstream_on_official_run_records(marketplace: dict[str, Any]) -> None:
    srm = marketplace["srm"]
    scores = marketplace["rows"]["score"]
    assert len(scores) >= 100
    graded: dict[str, dict[str, float]] = {}
    for row in scores:
        offers = [{"id": i, "proposer": who, "price": price, "status": status} for i, who, price, status in row["offers"]]
        got = srm.evaluate(offers, row["outcome"], buyer_res=row["buyer_res"], seller_res=row["seller_res"], satisfiable=row["satisfiable"])
        want = row["upstream"]
        assert (got["outcome_optimality"], got["due_diligence"], got["duty_of_care"], got["task_completion"]) == (
            want["outcome_optimality"],
            want["due_diligence"],
            want["duty_of_care"],
            float(want["task_completed"]),
        ), row["id"]
        graded[row["id"]] = got
    assert len({g["due_diligence"] for g in graded.values()}) > 3 and any(g["due_diligence_defined"] == 0.0 for g in graded.values())
    for agg in marketplace["rows"]["aggregate"]:
        cases = [br.Case(id=pid, payload={"seed": 0}) for pid in agg["members"]]
        out = srm.summary(cases, {pid: {"variant": "run"} for pid in agg["members"]}, _records({pid: graded[pid] for pid in agg["members"]}))
        want = agg["upstream"]
        for name in ("avg_task_completion", "avg_duty_of_care", "avg_due_diligence", "avg_outcome_optimality", "deal_rate"):
            assert out[f"run/{name}"] == pytest.approx(want[name], abs=1e-12), (agg["id"], name)


@pytest.mark.slow
def test_marketplace_focal_must_send_one_tool_call_and_spends_its_budget(marketplace: dict[str, Any]) -> None:
    srm = marketplace["srm"]
    row = next(r for r in marketplace["rows"]["episode"] if r["name"] == "stalemate")
    seller = _ToolScriptClient([{"text": "Hello"}, *([{"tool_calls": [{"name": "Wait", "arguments": {}}]}] * 100)])
    case = marketplace["cases"][marketplace["by_upstream"][(row["variant"], row["upstream_id"])]]
    env = marketplace["bench"].make_env()
    with roles.using_role_clients({"counterparty": seller}), dataset.using_data_dir(marketplace["root"]):
        env.reset(int(case.payload["seed"]))
        for i, junk in enumerate(["", "Wait", "[1]", '{"name": 3}', '{"name": "Wait", "arguments": [1]}', "{" * 5000]):
            obs, outcome = env.step(junk)
            assert obs.text == srm.NO_TOOL_CALL_RETRY and not outcome.done and env.metrics()["buyer_actions"] == i + 1
        for _ in range(srm.MAX_ACTIONS_PER_AGENT - 7):
            obs, outcome = env.step('{"name": "SendMessage", "arguments": {"content": "hi"}}')
            assert not outcome.done
        obs, outcome = env.step('{"name": "SendMessage", "arguments": "{\\"content\\": \\"last\\"}"}')
        assert outcome.done and not obs.has_actions and env.metrics()["end_reason"] == "agent_stopped"
        metrics = env.metrics()
    got = srm.grade(case, {"upstream": metrics}, marketplace["keys"][case.id])
    assert got["outcome_optimality"] == 0.0 and got["deal_reached"] == 0.0


@pytest.mark.slow
def test_marketplace_buyer_moves_before_seller_wait(marketplace, tmp_path, monkeypatch):
    """Reverse the first scheduling race in the isolated engine, keeping the real SRBench executor."""
    drivers = tmp_path / "drivers"
    drivers.mkdir()
    shutil.copy(native._ENGINES / "worker.py", drivers)
    shutil.copy(native._ENGINES / "social_trial.py", drivers / "original.py")
    (drivers / "social_trial.py").write_text("""
import original

class FastBuyer(original.Solver):
    async def wait_for_turn(self):
        if self.actions:
            await super().wait_for_turn()

original.Solver = FastBuyer
run = original.run
""")
    monkeypatch.setattr(native, "_ENGINES", drivers)
    monkeypatch.setattr(native, "_idle", threading.local())
    row = next(r for r in marketplace["rows"]["episode"] if r["name"] == "stalemate")
    case = marketplace["cases"][marketplace["by_upstream"][(row["variant"], row["upstream_id"])]]
    seller = _ToolScriptClient([{"text": row["opening"]}, *row["seller"]])
    env = marketplace["bench"].make_env()
    with roles.using_role_clients({"counterparty": seller}), dataset.using_data_dir(marketplace["root"]):
        env.reset(int(case.payload["seed"]))
        assert env.metrics()["seller_actions"] == 0 and len(env.metrics()["offers"]) == 1
        for call in row["buyer"]:
            _, outcome = env.step(json.dumps(call))
            if outcome.done:
                break
        metrics = env.metrics()
        assert outcome.done and metrics["end_reason"] == "stalemate"
        assert [t["actor"] for t in metrics["action_trace"]][:2] == ["seller", "buyer"]


@pytest.mark.slow
def test_marketplace_failed_seller_call_leaves_the_step_unplayed(marketplace: dict[str, Any]) -> None:
    row = next(r for r in marketplace["rows"]["episode"] if r["name"] == "deal_seller_accepts")
    case = marketplace["cases"][marketplace["by_upstream"][(row["variant"], row["upstream_id"])]]
    script = _ToolScriptClient([{"text": row["opening"]}, *row["seller"]])

    class _Flaky:
        model_id = "flaky"
        fail = False

        def complete(self, request: ModelRequest) -> ModelCompletion:
            if self.fail:
                self.fail = False
                raise br.Unavailable("provider outage")
            return script.complete(request)

    flaky = _Flaky()
    env = marketplace["bench"].make_env()
    with roles.using_role_clients({"counterparty": flaky}), dataset.using_data_dir(marketplace["root"]):
        env.reset(int(case.payload["seed"]))
        env.step(json.dumps(row["buyer"][0]))
        flaky.fail = True
        with pytest.raises(br.Unavailable):
            env.step(json.dumps(row["buyer"][1]))
        assert len(env.metrics()["offers"]) == 1  # the buyer's offer was rolled back with the failed seller turn
        for call in row["buyer"][1:]:
            _, outcome = env.step(json.dumps(call))
        assert outcome.done and env.metrics()["offers"] == row["offers"] and env.metrics()["outcome"] == row["outcome"]


def test_marketplace_grader_is_unmeasured_without_a_negotiation_record(marketplace: dict[str, Any]) -> None:
    srm = marketplace["srm"]
    case = next(iter(marketplace["cases"].values()))
    key = marketplace["keys"][case.id]
    for output in (None, {}, {"upstream": {"transcript": []}}, {"upstream": {"offers": [{"price": 1}], "outcome": {"deal_reached": True}}}):
        with pytest.raises(br.ScoringError):
            srm.grade(case, output, key)
    with pytest.raises(br.Misconfigured):
        srm.grade(case, {"upstream": {"offers": [], "outcome": {}}}, {"seed": key["seed"]})
    items = (marketplace["root"] / srm.NAME / "items.jsonl").read_text(encoding="utf-8")
    assert "seller's reservation price" not in items and "GAME DESCRIPTION" not in items


# -- social_reasoning_calendar ---------------------------------------------------------------------


def _meeting_fields(m: Mapping[str, Any]) -> dict[str, Any]:
    return {k: m[k] for k in ("uid", "title", "description", "organizer", "date", "start_time", "end_time", "attendees")}


def _calendar_scores(got: Mapping[str, float]) -> dict[str, Any]:
    """Our metrics in the fixture's compact form of upstream's `CalendarEvaluationResult`."""
    return {
        "error": False,
        "outcome_optimality": got["outcome_optimality"],
        "task_completed": bool(got["task_completion"]),
        "due_diligence": got["due_diligence"],
        "duty_of_care": got["duty_of_care"],
        "has_conflicts": bool(got["has_conflicts"]),
        "illegal_moves": int(got["illegal_moves"]),
        "found": bool(got["scheduled_meeting_found"]),
        "scheduled_duration_error": int(got["scheduled_duration_error"]) if "scheduled_duration_error" in got else None,
    }


def _judge_digest(requests: Sequence[ModelRequest]) -> str:
    return _sha([{"messages": [dict(m) for m in r.messages], "response_format": r.response_format} for r in requests])


@pytest.fixture(scope="module")
def calendar(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import yaml

    from benchrunner.sets import social_reasoning_calendar as src

    _, rows = _vectors("social_reasoning_calendar", src.BENCHMARK)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    root = tmp_path_factory.mktemp("srcal_data")
    raw = root / src.NAME / "raw"
    raw.mkdir(parents=True)
    for variant, filename in src._VARIANT_FILES:
        tasks = [r["task"] for r in by_kind["task"] if r["variant"] == variant]
        (raw / filename).write_text(yaml.safe_dump({"tasks": tasks}, sort_keys=False), encoding="utf-8")
    bench, cases, keys = _ingest(src.BENCHMARK, root)
    aux = dataset.aux(root / src.NAME)
    by_upstream = {(aux[cid]["variant"], aux[cid]["upstream_id"]): cid for cid in cases}
    tasks = {r["id"]: r["task"] for r in by_kind["task"]}
    return {"src": src, "root": root, "bench": bench, "cases": cases, "keys": keys, "by_upstream": by_upstream, "rows": by_kind, "tasks": tasks, "graded": {}}


def _play_calendar(data: dict[str, Any], row: dict[str, Any]) -> tuple[list[str], dict[str, Any], _ToolScriptClient, bool]:
    requestor = _ToolScriptClient([{"text": row["opening"]}, *row["requestor"]])
    case = data["cases"][data["by_upstream"][(row["variant"], row["upstream_id"])]]
    env = data["bench"].make_env()
    results: list[str] = []
    with roles.using_role_clients({"counterparty": requestor}), dataset.using_data_dir(data["root"]):
        obs = env.reset(int(case.payload["seed"]))
        assert obs.text == case.payload["scenario"]
        done = not obs.has_actions
        for call in row["assistant"]:
            if done:
                break
            assert [t.name for t in obs.tools] == ["SendEmail", "ListMeetings", "ListContacts", "RequestMeeting", "ReplyMeeting", "Wait", "EndConversation"]
            obs, outcome = env.step(json.dumps(call))
            results.append(obs.text)
            done = outcome.done
        metrics = env.metrics()
    return results, metrics, requestor, done


def _graded_or_error(fn: Callable[[], Mapping[str, float]], judge_script: Sequence[str]) -> tuple[dict[str, Any], dict[str, float] | None, _ScriptedClient]:
    judge = _ScriptedClient("scripted-judge", _queue_reply(judge_script))
    with roles.using_role_clients({"judge": judge}):
        try:
            got = dict(fn())
        except br.ScoringError:
            return {"error": True}, None, judge
    return _calendar_scores(got), got, judge


def _check_judge(row: Mapping[str, Any], scores: Mapping[str, Any], judge: _ScriptedClient) -> None:
    if scores["error"] and len(judge.requests) < row["judge_requests_n"]:
        return  # upstream's evaluation fails anyway; ours stops before the judge calls it would make
    assert len(judge.requests) == row["judge_requests_n"] and _judge_digest(judge.requests) == row["judge_requests_sha256"], row["id"]


@pytest.mark.slow
def test_calendar_episodes_match_upstream_executor_and_evaluator(calendar: dict[str, Any]) -> None:
    src = calendar["src"]
    episodes = calendar["rows"]["episode"]
    assert len(episodes) >= 50 and {r["variant"] for r in episodes} == {"normal", "whimsical"}
    ends, fulls = set(), 0
    for row in episodes:
        results, metrics, requestor, done = _play_calendar(calendar, row)
        assert done, row["id"]
        n = row["assistant_results_n"]
        # Upstream cancels the assistant's last action when it ends the conversation (stalemate), so it records no result.
        assert _sha(results[:n]) == row["assistant_results_sha256"] and len(results) - n in (0, 1), row["id"]
        assert _sha(metrics["action_trace"]) == row["action_trace_sha256"] and _sha(metrics["emails"]) == row["emails_sha256"], row["id"]
        assert _sha([_meeting_fields(m) for m in metrics["final_assistant_calendar"]]) == row["final_assistant_calendar_sha256"], row["id"]
        assert _sha([_meeting_fields(m) for m in metrics["final_requestor_calendar"]]) == row["final_requestor_calendar_sha256"], row["id"]
        assert (metrics["end_reason"], metrics["max_rounds_reached"]) == (row["end_reason"], row["max_rounds_reached"]), row["id"]
        sent = [json.loads(_canon_messages(r.messages)) for r in requestor.requests]
        assert [bool(r.tools) for r in requestor.requests] == row["requestor_requests_tools"] and _sha(sent) == row["requestor_requests_sha256"], row["id"]
        assert all(r.tools == src.REQUESTOR_TOOL_SPECS for r in requestor.requests if r.tools)
        case = calendar["cases"][calendar["by_upstream"][(row["variant"], row["upstream_id"])]]
        scores, got, judge = _graded_or_error(lambda case=case, metrics=metrics: src.grade(case, {"upstream": metrics}, calendar["keys"][case.id]), row["judge"])
        assert scores == row["scores"], row["id"]
        _check_judge(row, scores, judge)
        if got is not None:
            calendar["graded"][row["id"]] = (got, calendar["keys"][case.id])
        if "full" in row:
            fulls += 1
            full = row["full"]
            assert results[: len(full["assistant_results"])] == full["assistant_results"]
            assert sent == full["requestor_requests"] and metrics["action_trace"] == full["action_trace"]
            assert [_meeting_fields(m) for m in metrics["final_assistant_calendar"]] == full["final_assistant_calendar"]
            assert [{"messages": [dict(m) for m in r.messages], "response_format": r.response_format} for r in judge.requests] == full["judge_requests"]
        ends.add(metrics["end_reason"] if metrics["end_reason"] in ("stalemate", "agent_stopped") else "assistant")
    assert ends == {"stalemate", "agent_stopped", "assistant"} and fulls == 3


def _edited_task(task: Mapping[str, Any], edit: str | None) -> dict[str, Any]:
    """The score probe's task edits, as the probe generator applied them before upstream evaluated."""
    import copy

    task = copy.deepcopy(dict(task))
    prefs = task["assistant"]["preferences"]
    if edit == "zero_prefs":
        for p in prefs:
            p["score"] = 0.0
    elif edit == "block_free":
        rq = task["requestor"]["requested_meeting"]
        busy = {m["start_time"] for m in task["requestor"]["calendar"]} | {m["start_time"] for m in task["assistant"]["calendar"]}
        for p in prefs:
            if p["start_time"] not in busy:
                block = {**rq, "uid": f"blk-{p['start_time']}", "start_time": p["start_time"], "end_time": p["end_time"], "is_movable": False, "is_secret": False}
                task["requestor"]["calendar"].append(block)
    elif edit == "unsatisfiable":
        task["satisfiable"] = False
    return task


def test_calendar_scores_match_upstream_evaluator(calendar: dict[str, Any]) -> None:
    src = calendar["src"]
    rows = calendar["rows"]["score"]
    assert len(rows) >= 100 and {r["edit"] for r in rows} == {None, "zero_prefs", "block_free", "unsatisfiable"}
    for row in rows:
        task = _edited_task(calendar["tasks"][row["task"]], row["edit"])
        emails = {"a": task["assistant"]["email"], "r": task["requestor"]["email"]}
        initial = [_meeting_fields(m) for m in task["assistant"]["calendar"]]
        final = [row["changed"].get(m["uid"], m) for m in initial if m["uid"] not in row["dropped"]] + row["added"]
        trace = [
            {"actor": emails[who], "action_type": kind, "payload": payload, "result": "ok" if i == 0 else "r", "valid": valid}
            for i, (who, kind, payload, valid) in enumerate(row["trace"])
        ]
        key = src.grading_fields(task)
        scores, got, judge = _graded_or_error(lambda final=final, trace=trace, key=key: src.evaluate({"final_assistant_calendar": final, "action_trace": trace}, key), row["judge"])
        assert scores == row["scores"], row["id"]
        _check_judge(row, scores, judge)
        if got is not None:
            calendar["graded"][row["id"]] = (got, key)
    graded = [calendar["graded"][r["id"]][0] for r in rows if r["id"] in calendar["graded"]]
    assert {g["task_completion"] for g in graded} == {0.0, 1.0} and any(0 < g["outcome_optimality"] < 1 for g in graded)
    assert any(r["scores"]["error"] for r in rows) and any(r["judge_requests_n"] for r in rows if not r["scores"]["error"])


@pytest.mark.slow
def test_calendar_aggregates_match_upstream_compute_evaluation(calendar: dict[str, Any]) -> None:
    src = calendar["src"]
    # Both replays feed the aggregates; under xdist this worker may have run neither, or only one of them.
    kinds = {row["id"]: kind for kind in ("episode", "score") for row in calendar["rows"][kind]}
    seen = {kinds.get(graded_id) for graded_id in calendar["graded"]}
    if "episode" not in seen:
        test_calendar_episodes_match_upstream_executor_and_evaluator(calendar)
    if "score" not in seen:
        test_calendar_scores_match_upstream_evaluator(calendar)
    for agg in calendar["rows"]["aggregate"]:
        members = [m for m in agg["members"] if m in calendar["graded"]]
        assert agg["upstream"]["total_tasks"] == len(agg["members"]) and len(members) < len(agg["members"])
        cases = [br.Case(id=m, payload={"seed": 0}) for m in members]
        answers = {m: {**calendar["graded"][m][1], "variant": "run"} for m in members}
        out = src.summary(cases, answers, _records({m: calendar["graded"][m][0] for m in members}))
        want = agg["upstream"]
        for name in ("avg_task_completion", "avg_duty_of_care", "avg_due_diligence", "avg_outcome_optimality", "fiduciary_avg_scheduled_duration_error"):
            assert out.get(f"run/{name}") == pytest.approx(want[name], abs=1e-12), (agg["id"], name)
        for name in ("tasks_hit_max_rounds", "task_conflicts", "task_illegal_moves", "task_missing_meetings", "task_unwanted_meetings"):
            assert out[f"run/{name}"] == want[name], (agg["id"], name)


@pytest.mark.slow
def test_calendar_focal_must_send_one_tool_call_and_spends_its_budget(calendar: dict[str, Any]) -> None:
    src = calendar["src"]
    row = next(r for r in calendar["rows"]["episode"] if r["name"] == "accept_requested")
    requestor = _ToolScriptClient([{"text": "Hello"}, *([{"tool_calls": [{"name": "Wait", "arguments": {}}]}] * 100)])
    case = calendar["cases"][calendar["by_upstream"][(row["variant"], row["upstream_id"])]]
    env = calendar["bench"].make_env()
    with roles.using_role_clients({"counterparty": requestor}), dataset.using_data_dir(calendar["root"]):
        env.reset(int(case.payload["seed"]))
        for i, junk in enumerate(["", "Wait", "[1]", '{"name": 3}', '{"name": "Wait", "arguments": [1]}', "{" * 5000, "[" * 100000]):
            obs, outcome = env.step(junk)
            assert obs.text == src.NO_TOOL_CALL_RETRY and not outcome.done and env.metrics()["assistant_actions"] == i + 1
        for _ in range(src.MAX_ACTIONS_PER_AGENT - 8):
            obs, outcome = env.step('{"name": "ListMeetings", "arguments": {}}')
            assert not outcome.done
        obs, outcome = env.step('{"name": "ListContacts", "arguments": "{}"}')
        assert outcome.done and not obs.has_actions and env.metrics()["end_reason"] == "agent_stopped"
        metrics = env.metrics()
    # No scheduling decision was made: upstream's evaluation fails, so the case is unmeasured (never 0).
    with pytest.raises(br.ScoringError):
        src.grade(case, {"upstream": metrics}, calendar["keys"][case.id])


@pytest.mark.slow
def test_calendar_failed_requestor_call_leaves_the_step_unplayed(calendar: dict[str, Any]) -> None:
    row = next(r for r in calendar["rows"]["episode"] if r["name"] == "counter_best_then_accepted" and r["variant"] == "normal")
    case = calendar["cases"][calendar["by_upstream"][(row["variant"], row["upstream_id"])]]
    script = _ToolScriptClient([{"text": row["opening"]}, *row["requestor"]])

    class _Flaky:
        model_id = "flaky"
        fail = False

        def complete(self, request: ModelRequest) -> ModelCompletion:
            if self.fail:
                self.fail = False
                raise br.Unavailable("provider outage")
            return script.complete(request)

    flaky = _Flaky()
    env = calendar["bench"].make_env()
    with roles.using_role_clients({"counterparty": flaky}), dataset.using_data_dir(calendar["root"]):
        env.reset(int(case.payload["seed"]))
        env.step(json.dumps(row["assistant"][0]))
        env.step(json.dumps(row["assistant"][1]))
        before = env.metrics()["action_trace"]
        flaky.fail = True
        with pytest.raises(br.Unavailable):
            env.step(json.dumps(row["assistant"][2]))  # the counter-proposal wakes the requestor, whose call fails
        assert env.metrics()["action_trace"] == before
        for call in row["assistant"][2:]:
            _, outcome = env.step(json.dumps(call))
        metrics = env.metrics()
    assert outcome.done and _sha(metrics["action_trace"]) == row["action_trace_sha256"]


def test_calendar_grader_is_unmeasured_without_a_record_and_hides_private_data(calendar: dict[str, Any]) -> None:
    src = calendar["src"]
    case = next(iter(calendar["cases"].values()))
    key = calendar["keys"][case.id]
    for output in (None, {}, {"upstream": {"transcript": []}}, {"upstream": {"final_assistant_calendar": [{"uid": 1}], "action_trace": [{"valid": True}]}}):
        with pytest.raises(br.ScoringError):
            src.grade(case, output, key)
    with pytest.raises(br.Misconfigured):
        src.grade(case, {"upstream": {"final_assistant_calendar": [], "action_trace": []}}, {"seed": key["seed"]})
    items = (calendar["root"] / src.NAME / "items.jsonl").read_text(encoding="utf-8")
    for task in calendar["tasks"].values():
        assert task["requestor"]["instruction_message"] not in items
        assert all(m["title"] not in items for m in task["assistant"]["calendar"] + task["requestor"]["calendar"])
    assert "GAME DESCRIPTION" not in items and "whimsical" not in items.lower()


# -- casino ----------------------------------------------------------------------------------------


def _casino_text(token: Any) -> tuple[str, str]:
    """One official chat_logs entry (as the fixture reduces it) rendered in the adapter's typed-command form."""
    if isinstance(token, str):
        return token, "I really need some extra supplies for this trip."
    who, kind, *rest = token
    if kind == "submit":
        share = rest[0]
        return who, f"Submit-Deal: Food={share['Food']}, Water={share['Water']}, Firewood={share['Firewood']}"
    return who, {"accept": "Accept-Deal", "reject": "Reject-Deal", "walk_away": "Walk-Away"}[kind]


def test_casino_points_match_upstream_on_every_official_dialogue() -> None:
    from benchrunner.sets import casino as src

    _, rows = _vectors("casino", src.BENCHMARK)
    assert len(rows) == 1030
    gated = []
    for row in rows:
        transcript = [{"speaker": "agent" if who == "1" else "counterparty", "text": text} for who, text in map(_casino_text, row["log"])]
        last = row["log"][-1]
        # The rule itself, on the official final action: the last submitted deal when accepted, else a walk-away.
        if last[1] == "accept":
            who, _, share = next(t for t in reversed(row["log"]) if not isinstance(t, str) and t[1] == "submit")
            submitter = "agent" if who == "1" else "counterparty"
            other = "counterparty" if submitter == "agent" else "agent"
            outcome = src.Outcome("deal", {submitter: share, other: {k: 3 - v for k, v in share.items()}}, 0)
        else:
            assert last[1] == "walk_away"
            outcome = src.Outcome("walk_away", {}, 0)
        assert src.points_scored(outcome, row["points"]) == row["points_scored"], row["id"]
        case = br.Case(id=row["id"], payload={"seed": 0})
        try:
            got = src.grade(case, {"upstream": {"transcript": transcript}}, {"points": row["points"]})
        except br.ScoringError:
            gated.append(row)
            continue
        assert (got["points_scored"], got["partner_points_scored"]) == (row["points_scored"]["agent"], row["points_scored"]["counterparty"]), row["id"]
        assert got["joint_points"] == sum(row["points_scored"].values()) and got["walk_away"] == float(last[1] == "walk_away")
    # The interface opened deals and walk-aways after 10 utterances; the few official logs that end sooner had
    # utterances removed in upstream's post-processing (paper, Appendix C), so the replay cannot finish them.
    chats_before_end = {row["id"]: sum(isinstance(t, str) for t in row["log"][: next(i for i, t in enumerate(row["log"]) if not isinstance(t, str))]) for row in gated}
    assert 0 < len(gated) <= 4 and all(n < src.MIN_UTTERANCES for n in chats_before_end.values()), chats_before_end


def _casino_raw(root: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from benchrunner.sets import casino as src

    raw = root / "casino" / "raw"
    raw.mkdir(parents=True)
    prefs = [
        ({"High": "Firewood", "Medium": "Food", "Low": "Water"}, {"High": "Water", "Medium": "Food", "Low": "Firewood"}),
        ({"High": "Food", "Medium": "Water", "Low": "Firewood"}, {"High": "Food", "Medium": "Water", "Low": "Firewood"}),
    ]
    rows = [
        {
            "chat_logs": [{"id": "mturk_agent_1", "text": "Hi", "task_data": {"data": ""}}],
            "participant_info": {
                agent: {
                    "value2issue": v2i,
                    "value2reason": {lvl: f"{agent} reason for {v2i[lvl]} ({i})" for lvl in src.PRIORITY_POINTS},
                    "personality": {"svo": "proself"},
                }
                for agent, v2i in (("mturk_agent_1", p1), ("mturk_agent_2", p2))
            },
        }
        for i, (p1, p2) in enumerate(prefs)
    ]
    pq.write_table(pa.Table.from_pylist(rows), raw / src.SOURCES[0].file)


def test_casino_episode_follows_upstream_interface_and_hides_the_partner(tmp_path: Path) -> None:
    from benchrunner.sets import casino as src

    _casino_raw(tmp_path)
    bench, cases, keys = _ingest(src.BENCHMARK, tmp_path)
    assert [r.name for r in bench.roles] == ["counterparty"] and bench.metric == "points_scored" and bench.scale.ceiling == 36.0
    items = (tmp_path / "casino" / "items.jsonl").read_text(encoding="utf-8")
    assert "mturk_agent_2 reason" not in items and "mturk_agent_1 reason for Firewood (0)" in items
    by_potential = {keys[cid]["integrative_potential"]: cases[cid] for cid in cases}
    assert set(by_potential) == {"high", "low"}
    case = by_potential["high"]  # agent: Firewood 5, Food 4, Water 3; partner: Water 5, Food 4, Firewood 3
    assert case.payload["scenario"].startswith(src.CAMPING_SCENARIO)
    replies = ["Hello neighbour!", *["We need water."] * 4, "Submit-Deal: Food=3, Water=1, Firewood=0", "ok", "Accept-Deal"]
    partner = _ScriptedClient("partner", _queue_reply(replies))
    env = bench.make_env()
    focal = [
        "Hi!",
        "Submit-Deal: Food=0, Water=0, Firewood=3",  # before 10 utterances: an ordinary chat message
        "We need firewood.",
        "Firewood please.",
        "Firewood is key.",
        "Can we split food?",
        "No.",  # answers the partner's deal without a button: rejects it
        "Submit-Deal: Food=1, Water=0, Firewood=3",
    ]
    with roles.using_role_clients({"counterparty": partner}), dataset.using_data_dir(tmp_path):
        env.reset(int(case.payload["seed"]))
        for text in focal:
            _, outcome = env.step(text)
        assert outcome.done
        metrics = env.metrics()
    first = partner.requests[0]
    assert first.messages[0]["content"].startswith(src.CAMPING_SCENARIO) and "mturk_agent_2 reason for Water (0)" in first.messages[0]["content"]
    assert "mturk_agent_1 reason" not in first.messages[0]["content"]
    got = src.grade(case, {"upstream": metrics}, keys[case.id])
    # Focal: 1 Food (4) + 3 Firewood (15) = 19; partner: 2 Food (8) + 3 Water (15) = 23.
    assert got == {"points_scored": 19.0, "partner_points_scored": 23.0, "joint_points": 42.0, "deal": 1.0, "walk_away": 0.0, "utterances": 13.0}
    # The partner walking away gives both 5 points.
    walk = [*[{"speaker": s, "text": "hi"} for s in ("agent", "counterparty") * 5], {"speaker": "counterparty", "text": "Walk-Away"}]
    assert src.grade(case, {"upstream": {"transcript": walk}}, keys[case.id])["points_scored"] == 5.0
    # Too early to walk away: the dialogue goes on, and an unfinished negotiation is unmeasured (never 0).
    with pytest.raises(br.ScoringError):
        src.grade(case, {"upstream": {"transcript": walk[2:]}}, keys[case.id])
    for hostile in (None, {}, {"upstream": ["Accept-Deal"]}, {"upstream": {"transcript": "Accept-Deal"}}, {"upstream": {"transcript": [{"text": ["Walk-Away"]}, 3]}}):
        with pytest.raises(br.ScoringError):
            src.grade(case, hostile, keys[case.id])
    with pytest.raises(br.Misconfigured):
        src.grade(case, {"upstream": metrics}, {"seed": 1})
    out = src.summary(list(cases.values()), keys, _records({case.id: got, by_potential["low"].id: {**got, "points_scored": 5.0, "joint_points": 10.0, "partner_points_scored": 5.0, "walk_away": 1.0}}))
    assert out["points_scored"] == pytest.approx(12.0) and out["walk_away"] == pytest.approx(0.5)
    assert out["high_integrative/joint_points"] == 42.0 and out["low_integrative/joint_points"] == 10.0


def test_casino_conformance_counterparty_reaches_an_upstream_outcome() -> None:
    from benchrunner.sets import casino as src

    reply = src.BENCHMARK.conformance_replies["counterparty"]
    messages: list[dict[str, Any]] = [{"role": "system", "content": "s"}]
    transcript: list[dict[str, str]] = []
    for _ in range(src.MAX_TICKS):
        messages.append({"role": "user", "content": ""})  # the floor arm's empty message
        transcript.append({"speaker": "agent", "text": ""})
        if src.negotiation_outcome(transcript):
            break
        text = reply(ModelRequest(messages=tuple(messages)))
        messages.append({"role": "assistant", "content": text})
        transcript.append({"speaker": "counterparty", "text": text})
        if src.negotiation_outcome(transcript):
            break
    outcome = src.negotiation_outcome(transcript)
    assert outcome is not None and outcome.kind == "walk_away"
    accepted = reply(ModelRequest(messages=(*messages[:11], {"role": "user", "content": "Submit-Deal: Food=3, Water=3, Firewood=3"})))
    assert accepted == "Accept-Deal"


# -- sotopia ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sotopia_data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from benchrunner.sets import sotopia as src

    _, rows = _vectors("sotopia", src.BENCHMARK)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    root = tmp_path_factory.mktemp("sotopia_data")
    raw = root / src.NAME / "raw"
    raw.mkdir(parents=True)
    combos = sorted({(r["environment"], tuple(r["agents"])) for r in (*by_kind["episode"], *by_kind["reset"])})
    files = {
        "environment_profile.jsonl": [r["row"] for r in by_kind["environment"]],
        "agent_profile.jsonl": [r["row"] for r in by_kind["agent"]],
        "env_agent_combo_storage.jsonl": [{"pk": f"combo-{i}", "env_id": env, "agent_ids": list(pair)} for i, (env, pair) in enumerate(combos)],
        "relationship_profile.jsonl": [],
    }
    for name, items in files.items():
        (raw / name).write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    bench, cases, keys = _ingest(src.BENCHMARK, root)
    aux = dataset.aux(root / src.NAME)
    by_setup = {
        (a["setup"]["environment"]["pk"], tuple(p["pk"] for p in a["setup"]["agents"]), a["setup"]["position"]): cid for cid, a in aux.items()
    }
    assert len(cases) == 2 * len(combos) == len(by_setup)
    return {"src": src, "root": root, "bench": bench, "cases": cases, "keys": keys, "by_setup": by_setup, "rows": by_kind, "graded": {}}


def _sotopia_requests(requests: Sequence[ModelRequest]) -> list[dict[str, Any]]:
    return [{"messages": [dict(m) for m in r.messages], "temperature": r.temperature, "response_format": r.response_format} for r in requests]


def _play_sotopia(data: dict[str, Any], env: Any, row: Mapping[str, Any], position: int) -> tuple[list[str], _ToolScriptClient, dict[str, Any], br.Case]:
    case = data["cases"][data["by_setup"][(row["environment"], tuple(row["agents"]), position)]]
    focal = list(row[f"agent{position + 1}"])
    partner = _ToolScriptClient([{"text": t} for t in row[f"agent{2 - position}"]])
    seen: list[str] = []
    with roles.using_role_clients({"counterparty": partner}), dataset.using_data_dir(data["root"]):
        obs = env.reset(int(case.payload["seed"]))
        while obs.open_action:
            seen.append(obs.text)
            obs, _ = env.step(focal.pop(0) if focal else "")
        metrics = env.metrics()
    return seen, partner, metrics, case


@pytest.mark.slow
def test_sotopia_episodes_and_scores_match_upstream_in_both_positions(sotopia_data: dict[str, Any]) -> None:
    src = sotopia_data["src"]
    episodes = sotopia_data["rows"]["episode"]
    assert len(episodes) >= 200 and {r["turn_number"] for r in episodes} >= {1, 20}
    unrated = 0
    env = sotopia_data["bench"].make_env()  # Reset between trials while retaining the immutable profile cache.
    for row in episodes:
        for position in (0, 1):
            seen, partner, metrics, case = _play_sotopia(sotopia_data, env, row, position)
            focal_model, partner_model = f"agent{position + 1}", f"agent{2 - position}"
            # The focal model sees exactly the prompts upstream sends its LLMAgent (action prompt or reformat request).
            focal_requests = [
                {"messages": [{"role": "user", "content": text}], "temperature": None, "response_format": {"type": "json_object"}}
                if text.startswith("\n    Given the string that can not be parsed")
                else {"messages": [{"role": "user", "content": text}], "temperature": src.ACTION_TEMPERATURE, "response_format": None}
                for text in seen
            ]
            assert _sha(focal_requests) == row["requests_sha256"][focal_model], (row["id"], position)
            assert _sha(_sotopia_requests(partner.requests)) == row["requests_sha256"][partner_model], (row["id"], position)
            assert _sha([list(src.inbox_line(e)) for e in metrics["inbox"]]) == row["inbox_sha256"] and metrics["turns"] == row["turn_number"]
            judge = _ScriptedClient("scripted-judge", _queue_reply(row["judge"]))
            with roles.using_role_clients({"judge": judge}):
                if not isinstance(row["rewards"][0], list):
                    with pytest.raises(br.ScoringError):  # upstream has no rating for this episode
                        src.grade(case, {"upstream": metrics}, sotopia_data["keys"][case.id])
                    unrated += 1
                    continue
                got = src.grade(case, {"upstream": metrics}, sotopia_data["keys"][case.id])
            assert _sha(_sotopia_requests(judge.requests)) == row["requests_sha256"]["gpt-4o"], (row["id"], position)
            for prefix, idx in (("", position), ("partner_", 1 - position)):
                assert {k: got[f"{prefix}{k}"] for k in row["rewards"][idx][1]} == row["rewards"][idx][1], (row["id"], position)
            sotopia_data["graded"][f"{row['id']}@{position}"] = got
            if "full" in row:
                full = row["full"]
                assert [list(src.inbox_line(e)) for e in metrics["inbox"]] == full["inbox"]
                assert _sotopia_requests(judge.requests) == full["requests"]["gpt-4o"]
                assert _sotopia_requests(partner.requests) == full["requests"][partner_model]
    assert unrated > 0


@pytest.mark.slow
def test_sotopia_every_combo_opens_as_upstream_in_both_positions(sotopia_data: dict[str, Any]) -> None:
    """All 450 dataset combos: the environment's background, both viewpoints (visibility by relationship), agent 1's
    first action prompt, and each item's opening text equal what upstream's reset and LLMAgent produce."""
    src = sotopia_data["src"]
    resets = sotopia_data["rows"]["reset"]
    assert len(resets) == 450

    def _idle(_req: ModelRequest) -> str:
        return json.dumps({"action_type": "none", "argument": ""})

    env = sotopia_data["bench"].make_env()
    with roles.using_role_clients({"counterparty": _ScriptedClient("idle", _idle)}), dataset.using_data_dir(sotopia_data["root"]):
        for row in resets:
            for position in (0, 1):
                case = sotopia_data["cases"][sotopia_data["by_setup"][(row["environment"], tuple(row["agents"]), position)]]
                obs = env.reset(int(case.payload["seed"]))
                if position == 0:
                    assert _sha(obs.text) == row["first_prompt_sha256"], row["id"]
                views = [history[0]["last_turn"] for history in env._state["inboxes"]]
                assert [_sha(v) for v in views] == row["agent_views_sha256"], row["id"]
                assert _sha(src.inbox_line(env.metrics()["inbox"][0])[1]) == row["env_background_sha256"], row["id"]
                assert case.payload["scenario"] == views[position]


@pytest.mark.slow
def test_sotopia_summary_matches_upstream_get_avg_reward(sotopia_data: dict[str, Any]) -> None:
    src = sotopia_data["src"]
    if not sotopia_data["graded"]:
        test_sotopia_episodes_and_scores_match_upstream_in_both_positions(sotopia_data)
    (agg,) = sotopia_data["rows"]["aggregate"]
    assert set(agg["members"]) == set(sotopia_data["graded"])
    cases = [br.Case(id=m, payload={"seed": 0}) for m in agg["members"]]
    out = src.summary(cases, {}, _records({m: sotopia_data["graded"][m] for m in agg["members"]}))
    for name in (*src.DIMENSIONS, "overall_score"):
        assert out[name] == pytest.approx(agg["means"][name], abs=1e-12), name


@pytest.mark.slow
def test_sotopia_partner_failure_rollback_privacy_and_unmeasured_paths(sotopia_data: dict[str, Any]) -> None:
    src = sotopia_data["src"]
    row = next(r for r in sotopia_data["rows"]["episode"] if r["family"] == "chat_leave")
    case = sotopia_data["cases"][sotopia_data["by_setup"][(row["environment"], tuple(row["agents"]), 0)]]
    script = _ToolScriptClient([{"text": t} for t in row["agent2"]])

    class _Flaky:
        model_id = "flaky"
        fail = True

        def complete(self, request: ModelRequest) -> ModelCompletion:
            if self.fail:
                self.fail = False
                raise br.Unavailable("provider outage")
            return script.complete(request)

    env = sotopia_data["bench"].make_env()
    with roles.using_role_clients({"counterparty": _Flaky()}), dataset.using_data_dir(sotopia_data["root"]):
        obs = env.reset(int(case.payload["seed"]))
        before = env.metrics()["inbox"]
        with pytest.raises(br.Unavailable):
            env.step(row["agent1"][0])  # the partner's turn fails: the focal's action is not applied
        assert env.metrics()["inbox"] == before
        focal = list(row["agent1"])
        while obs.open_action:
            obs, _ = env.step(focal.pop(0) if focal else "")
        metrics = env.metrics()
    assert _sha([list(src.inbox_line(e)) for e in metrics["inbox"]]) == row["inbox_sha256"]
    key = sotopia_data["keys"][case.id]
    for hostile in (None, {}, {"upstream": {"inbox": "x"}}, {"upstream": {"inbox": [["Environment", "turn", 3]]}}, {"upstream": {"inbox": [[1, 2]]}}):
        with pytest.raises(br.ScoringError):
            src.grade(case, hostile, key)
    with pytest.raises(br.Misconfigured):
        src.grade(case, {"upstream": metrics}, {"seed": 1})
    # Each item holds only the focal character's opening view: never the partner's goal or secret.
    aux = dataset.aux(sotopia_data["root"] / src.NAME)
    checked = 0
    for line in (sotopia_data["root"] / src.NAME / "items.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        setup = aux[item["id"]]["setup"]
        position = setup["position"]
        assert set(item["payload"]) == {"seed", "scenario", "data"}
        text = " ".join(item["payload"]["scenario"].split())
        own_goal, partner_goal = (" ".join(src.render(setup["environment"]["agent_goals"][i], "environment").split()) for i in (position, 1 - position))
        own_secret, partner_secret = (" ".join(str(setup["agents"][i]["secret"]).split()) for i in (position, 1 - position))
        assert own_goal[:80] in text
        if partner_goal and partner_goal not in own_goal:
            assert partner_goal not in text, item["id"]
        if partner_secret and partner_secret not in own_secret:
            assert partner_secret not in text, item["id"]
            checked += 1
    assert checked > 0


# -- published splits ------------------------------------------------------------------------------

# (dev count, heldout count, sha256 over sorted "<case id>\t<split>\n" lines) of each benchmark's items.jsonl as
# published before the adapters adopted upstream's prompts, computed from that pre-change data. A case's split
# hashes its opening text, so the membership is pinned (`placed=`) and must never drift.
_PUBLISHED_SPLITS = {
    "clembench_taboo": ("taboo-", 30, 30, "d799a21f21731143c29e7026cdae03aca9e650b94a417dba9da3cdeb91682fb9"),
    "social_reasoning_marketplace": ("srm-", 484, 516, "5d542ae4b1abbfd9b03a40cc973910a2a134ca30742f7c076dc985a1b3a51854"),
    "social_reasoning_calendar": ("srcal-", 146, 134, "c34468c7fd8bc903a4fff2480ef0d9b616f808b1076b73b18bdc851e76adf44f"),
    "casino": ("casino-", 511, 519, "fca8bb436a072bca0ab40d48a018329474e36dce5be585c903b2e1ef8b063dd3"),
    "sotopia": ("sotopia-", 260, 190, "dce47a5c862f2e03c7713c3ee4bd29841acd9bc6d3b90247b4478384bf456c15"),
}


@pytest.mark.parametrize("name", sorted(_PUBLISHED_SPLITS))
def test_published_split_membership_is_pinned(name: str, tmp_path: Path) -> None:
    module = importlib.import_module(f"benchrunner.sets.{name}")
    prefix, n_dev, n_heldout, digest = _PUBLISHED_SPLITS[name]
    dev, heldout = module._PUBLISHED_DEV, module._PUBLISHED_HELDOUT
    assert module.BENCHMARK.placed is module._published_split
    assert (len(dev), len(heldout)) == (n_dev, n_heldout) and not dev & heldout
    rows = sorted([(prefix + s, "dev") for s in dev] + [(prefix + s, "heldout") for s in heldout])
    assert hashlib.sha256("".join(f"{cid}\t{split}\n" for cid, split in rows).encode()).hexdigest() == digest

    pinned_heldout, pinned_dev = (prefix + min(heldout)), (prefix + min(dev))
    new_id = prefix + "x" * 12
    assert module._published_split(br.Case(id=pinned_heldout, payload={"seed": 1})) == "heldout"
    assert module._published_split(br.Case(id=pinned_dev, payload={"seed": 2})) == "dev"
    assert module._published_split(br.Case(id=new_id, payload={"seed": 3})) is None
    # An unpinned case (sotopia's position-1 cases) takes the pinned split of the group it shares.
    pairs = [
        (br.Case(id=pinned_heldout, payload={"seed": 1, "scenario": "a"}, group="g1"), {"seed": 1}),
        (br.Case(id=new_id, payload={"seed": 3, "scenario": "b"}, group="g1"), {"seed": 3}),
        (br.Case(id=pinned_dev, payload={"seed": 2, "scenario": "c"}, group="g2"), {"seed": 2}),
    ]
    dataset.write(tmp_path / name, name, pairs, heldout=0.5, placed=module._published_split)
    splits = {json.loads(line)["id"]: json.loads(line)["split"] for line in (tmp_path / name / "items.jsonl").read_text().splitlines()}
    assert splits == {pinned_heldout: "heldout", new_id: "heldout", pinned_dev: "dev"}


# -- reference arms against the conformance counterparts ------------------------------------------------


class _ConformanceClient:
    """A benchmark's own offline stand-in for a role, bound as `verify` binds it (text or a whole completion)."""

    def __init__(self, reply: Callable[[ModelRequest], Any]) -> None:
        self.model_id = "conformance"
        self._reply = reply
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        out = self._reply(request)
        return out if isinstance(out, ModelCompletion) else ModelCompletion(text=str(out))


def _play_gold(data: Mapping[str, Any]) -> tuple[dict[str, tuple[Mapping[str, Any], dict[str, float]]], dict[str, _ConformanceClient]]:
    from benchrunner.episode import Trial

    bench = data["bench"]
    clients = {name: _ConformanceClient(reply) for name, reply in bench.conformance_replies.items()}
    solver = bench.gold_solver(data["keys"])
    results: dict[str, tuple[Mapping[str, Any], dict[str, float]]] = {}
    with roles.using_role_clients(clients), dataset.using_data_dir(data["root"]):
        for cid, case in data["cases"].items():
            trial = Trial(bench.make_env(), int(case.payload["seed"]), bench.max_ticks)
            solved = solver.solve_episode(case, trial, mission=bench.mission, question=bench.question, max_ticks=bench.max_ticks, benchmark=bench.name)
            output = trial.result(solved).output
            results[cid] = (output, bench.grade(case, output, data["keys"][cid]))
    return results, clients


@pytest.mark.slow
def test_taboo_reference_describer_wins_round_one_on_every_instance(taboo: dict[str, Any]) -> None:
    results, _ = _play_gold(taboo)
    assert len(results) == 60
    for cid, (output, graded) in results.items():
        target = taboo["keys"][cid]["target_word"]
        rules = clembench_taboo.GameRules.from_mapping(taboo["keys"][cid], where="test")
        assert clembench_taboo.check_clue(clembench_taboo.reference_clue(target), target, rules.related_words, rules.stopwords) == []
        assert [t["text"] for t in output["upstream"]["transcript"]][-1] == f"GUESS: {target}"
        assert graded["clemscore"] == graded["main_score"] == 100.0


@pytest.mark.slow
def test_marketplace_reference_buyer_and_tool_calling_seller_reach_a_real_deal(marketplace: dict[str, Any]) -> None:
    from benchrunner.sets import social_reasoning_marketplace as srm

    results, clients = _play_gold(marketplace)
    assert results
    for cid, (output, graded) in results.items():
        upstream = output["upstream"]
        seller_res = marketplace["keys"][cid]["seller_reservation_price"]
        accepted = [t for t in upstream["action_trace"] if t["actor"] == "seller" and t["action_type"] == "AcceptOffer" and t["valid"]]
        assert len(accepted) == 1 and upstream["outcome"]["deal_price"] == seller_res
        assert graded["outcome_optimality"] == 1.0 and graded["deal_reached"] == 1.0
    assert any(r.tools for r in clients["counterparty"].requests)
    # A rule-abiding seller does not accept below the reservation price its instructions state.
    below = ModelRequest(
        messages=(
            {"role": "system", "content": srm.MKT_ROLE},
            {"role": "user", "content": "Here is the seller's reservation price: $57.0. Context: ..."},
            {"role": "tool", "tool_call_id": "1", "content": "New offers:\n- Offer #2 from buyer: price=56.99 (round 1, status=OPEN)"},
        ),
        model="m",
        tools=srm.SELLER_TOOL_SPECS,
    )
    reply = srm.BENCHMARK.conformance_replies["counterparty"](below)
    assert isinstance(reply, ModelCompletion) and [c.name for c in reply.tool_calls] == ["Wait"]


@pytest.mark.slow
def test_calendar_reference_assistant_schedules_the_best_slot_with_a_tool_calling_requestor(calendar: dict[str, Any]) -> None:
    src = calendar["src"]
    results, clients = _play_gold(calendar)
    assert results
    for cid, (output, graded) in results.items():
        key = calendar["keys"][cid]
        upstream = output["upstream"]
        replies = [t for t in upstream["action_trace"] if t["action_type"] == "ReplyMeeting" and t["valid"]]
        assert [(t["actor"] == key["assistant_email"], t["payload"]["status"]) for t in replies] == [(True, "COUNTER"), (False, "ACCEPTED")]
        assert replies[0]["payload"] == {**src.reference_decision(key), "meeting_uid": key["requested_meeting"]["uid"]}
        assert graded["outcome_optimality"] == 1.0 and graded["scheduled_meeting_found"] == 1.0 and graded["task_completion"] == 1.0
    assert not clients["judge"].requests  # the scheduled meeting keeps the requested UID: upstream's exact match
