"""Upstream-fidelity replay for the τ²-bench adapters (`tau2` group).

Each `tests/fixtures/upstream_fidelity/tau2_*.jsonl` probe was produced by running upstream's own text
orchestrator and `run_simulation(EvaluationType.ALL)` (sierra-research/tau2-bench @ d9222900, isolated venv, no
network) with only the agent, user-simulator and judge model calls replaced by the scripted replies stored in
the probe. These tests drive BenchRunner's environment and grader with the same scripts and require the same
termination reason, reward, trajectory, tool outputs, final DB hash, and byte-identical user-simulator and
judge requests.

Telecom probes also script the user's native phone tool calls and pin `uuid4` (new draft bills) on both sides;
retail probes script upstream's NL-assertion judge. The pinned raw files are needed
(`benchrunner ingest tau2_airline tau2_telecom tau2_retail --fetch`); the replay tests skip without them.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import benchrunner as br
from benchrunner import dataset, roles
from benchrunner.dataset import Case
from benchrunner.llm_solver import LLMSolver
from benchrunner.sets import tau2_telecom
from benchrunner.sets.tau2_airline import MAX_TICKS
from benchrunner.types import InvalidOutput, ModelCompletion, ModelRequest, ScoringError, ToolCall, Usage

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
# Edge probes store each tool output's leading characters verbatim (the full outputs are compared by digest).
_TOOL_TEXT_LIMIT = {"tau2_airline": 300, "tau2_telecom": 100, "tau2_retail": 100}
# A telecom probe without `agent_loop` keeps the line open with this message once its script is played.
_DEFAULT_AGENT_LOOP = {"content": "Is there anything else I can help you with?", "tool_calls": []}
REPO = Path(__file__).resolve().parents[1]


def _fixture(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pin = br.BENCHMARKS[name].upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    assert header["evidence"] == "executed"
    return header, rows


def _sha(obj: Any) -> str:
    """The digest the fixture stores: the first 64 bits of sha256 over sorted-key JSON."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _full_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _pinned_raw(name: str) -> Path | None:
    bench = br.BENCHMARKS[name]
    bases = [os.environ.get("BENCHRUNNER_DATA_DIR", "").strip(), str(REPO / "local" / "data")]
    for base in filter(None, bases):
        raw = Path(base).expanduser() / name / "raw"
        if all((raw / s.file).is_file() and dataset.sha256(raw / s.file) == s.sha256 for s in bench.sources):
            return raw
    return None


_FIXED_UUID = uuid.UUID("5eed0000-0000-4000-8000-000000000000")


class _FixedUUID:
    """Upstream's telecom tools name new draft bills with `uuid4`; the replay pins it on both sides."""

    @staticmethod
    def uuid4() -> uuid.UUID:
        return _FIXED_UUID


@contextlib.contextmanager
def _pinned_uuid(name: str) -> Iterator[None]:
    if name != "tau2_telecom":
        yield
        return
    with mock.patch.object(tau2_telecom, "uuid", _FixedUUID):
        yield


def _ingested(name: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    raw = _pinned_raw(name)
    if raw is None:
        pytest.skip(f"pinned {name} raw files are not available locally (benchrunner ingest {name} --fetch)")
    root = tmp_path_factory.mktemp(f"{name}_fidelity")
    (root / name / "raw").mkdir(parents=True)
    for source in br.BENCHMARKS[name].sources:
        shutil.copyfile(raw / source.file, root / name / "raw" / source.file)
    with _pinned_uuid(name):
        br.ingest(br.BENCHMARKS[name], root)
    return root


class _Scripted:
    """A role client that plays scripted replies and records each request as upstream's recorder did."""

    def __init__(self, model_id: str, replies: list[Any], loop: Any) -> None:
        self.model_id = model_id
        self._replies, self._loop = list(replies), loop
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        index = len(self.requests)
        self.requests.append(request)
        if index < len(self._replies):
            reply = self._replies[index]
        elif self._loop is not None:
            reply = self._loop
        else:
            raise AssertionError(f"{self.model_id} script exhausted")
        calls: tuple[ToolCall, ...] = ()
        if isinstance(reply, Mapping):
            # A native tool-call message: `{"content": str | None, "tool_calls": [{"id", "name", "arguments"}]}`.
            calls = tuple(ToolCall(id=c.get("id", ""), name=c["name"], arguments=c["arguments"]) for c in reply["tool_calls"])
            reply = reply["content"] or ""
        return ModelCompletion(
            text=reply, tool_calls=calls, requested_model=self.model_id, observed_model=self.model_id, usage=Usage(requests=1)
        )

    def digest(self) -> str:
        return _sha([_full_sha([dict(m) for m in r.messages]) for r in self.requests])


def _agent_choice(turn: Mapping[str, Any]) -> str:
    if turn["tool_calls"]:
        body: dict[str, Any] = {"tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in turn["tool_calls"]]}
        if turn["content"] is not None:
            body["content"] = turn["content"]
        return json.dumps(body)
    return turn["content"]


def _trajectory_digest(messages: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "tool":
            rows.append({"role": "tool", "content": m["content"], "error": bool(m["error"]), "requestor": m["requestor"]})
        else:
            calls = m.get("tool_calls")
            rows.append(
                {
                    "role": m["role"],
                    "content": m.get("content"),
                    "tool_calls": [{"name": c["name"], "arguments": c["arguments"], "requestor": c["requestor"]} for c in calls] if calls else None,
                }
            )
    return rows


def _gold_turns(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The task's golden agent actions straight from upstream's `tasks.json`, one tool call per turn."""
    actions = (task.get("evaluation_criteria") or {}).get("actions") or []
    return [
        {"content": None, "tool_calls": [{"name": a["name"], "arguments": a.get("arguments") or {}}]}
        for a in actions
        if (a.get("requestor") or "assistant") == "assistant"
    ]


def _gold_text(task: Mapping[str, Any]) -> dict[str, Any]:
    infos = (task.get("evaluation_criteria") or {}).get("communicate_info") or []
    text = "To confirm: " + "; ".join(infos) + "." if infos else "Your request has been handled according to our policy."
    return {"content": text, "tool_calls": []}


def _agent_turns(probe: Mapping[str, Any], task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Agent turns with macros expanded: the task's golden agent calls and the closing gold message."""
    turns: list[dict[str, Any]] = []
    for turn in probe["agent"]:
        macro = turn.get("macro")
        turns.extend(_gold_turns(task) if macro == "gold_actions" else [_gold_text(task)] if macro == "gold_text" else [turn])
    return turns


def _judge_replies(probe: Mapping[str, Any], task: Mapping[str, Any]) -> list[str]:
    """Judge replies with macros expanded: upstream's NL-judge format with every expected outcome met / unmet."""
    ec = task.get("evaluation_criteria") or {}
    outcomes = list(ec.get("nl_assertions") or []) if "NL_ASSERTION" in (ec.get("reward_basis") or ["DB", "COMMUNICATE"]) else []

    def reply(met: bool) -> str:
        return json.dumps({"results": [{"expectedOutcome": x, "reasoning": "Checked the conversation.", "metExpectation": met} for x in outcomes]})

    expand = {"nl_met": reply(True), "nl_unmet": reply(False)}
    return [expand[j["macro"]] if isinstance(j, Mapping) else j for j in probe.get("judge", [])]


# A retail probe without `user` plays this opening and stop.
_DEFAULT_USER = {"tau2_retail": ["Hi, I need some help with my order.", "Great, thanks for your help. ###STOP###"]}


# Telecom dialogue probes (`"dialogue": {...}`): the golden actions in order, the agent's own calls as agent
# turns, each run of user calls asked for in one agent message and performed by the user as native tool calls.
T_OPEN = "Hi, my phone has a problem with its mobile service."
T_DONE = "I did that."
T_STOP = "Great, it works now, thanks. ###STOP###"
T_FINAL = "Everything should be working now. Is there anything else I can help you with?"


def _dialogue(spec: Mapping[str, Any], task: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[Any]]:
    if spec["actions"] == "gold":
        acts = [
            {"name": a["name"], "arguments": a.get("arguments") or {}, "requestor": a.get("requestor") or "assistant"}
            for a in (task.get("evaluation_criteria") or {}).get("actions") or []
        ]
    else:
        acts = spec["actions"]
    calls = iter(range(1, 10_000))

    def ucall(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        return {"content": None, "tool_calls": [{"id": f"ucall_{next(calls)}", "name": name, "arguments": dict(args)}]}

    agent: list[dict[str, Any]] = [{"content": None, "tool_calls": [{"name": n, "arguments": a}]} for n, a in spec.get("agent_reads", [])]
    user: list[Any] = [T_OPEN]
    i, first = 0, True
    while i < len(acts):
        if acts[i]["requestor"] == "assistant":
            agent.append({"content": None, "tool_calls": [{"name": acts[i]["name"], "arguments": acts[i]["arguments"]}]})
            i += 1
            continue
        group = []
        while i < len(acts) and acts[i]["requestor"] == "user":
            group.append(acts[i])
            i += 1
        agent.append({"content": "Please do the following on your phone: " + ", ".join(g["name"] for g in group) + ".", "tool_calls": []})
        if first:
            user.extend(ucall(n, a) for n, a in spec.get("user_reads", []))
            first = False
        user.extend(ucall(g["name"], g["arguments"]) for g in group)
        user.append(T_DONE)
    agent.append({"content": T_FINAL, "tool_calls": []})
    if spec.get("stop", True):
        user.append(T_STOP)
    return agent, user


def _upstream_tasks(raw: Path, domain: str) -> dict[str, Any]:
    """Upstream's text-run tasks: the registry tasks with the English pack's same-id replacements."""
    tasks = {str(t["id"]): t for t in json.loads((raw / "tasks.json").read_text(encoding="utf-8"))}
    replacements = raw / f"{domain}_tasks_en.json"
    if replacements.is_file():
        tasks.update({str(t["id"]): t for t in json.loads(replacements.read_text(encoding="utf-8"))})
    return tasks


def _task_of(probe: Mapping[str, Any], tasks: Mapping[str, Any]) -> str:
    if "task_id" in probe:
        return str(probe["task_id"])
    matches = [tid for tid in tasks if hashlib.sha256(tid.encode()).hexdigest()[:12] == probe["task_sha"]]
    assert len(matches) == 1, probe["id"]
    return matches[0]


def _replay(
    name: str, root: Path, probe: Mapping[str, Any], cases: Mapping[str, Case], answers: Mapping[str, Any], *, through_solver: bool = False
) -> dict[str, Any]:
    bench = br.BENCHMARKS[name]
    tasks = _upstream_tasks(root / name / "raw", name.removeprefix("tau2_"))
    task_id = _task_of(probe, tasks)
    case = next(c for c in cases.values() if answers[c.id]["task_id"] == task_id)
    if "dialogue" in probe:
        agent_turns, user_replies = _dialogue(probe["dialogue"], tasks[task_id])
    else:
        agent_turns, user_replies = _agent_turns(probe, tasks[task_id]), probe.get("user", _DEFAULT_USER.get(name))
    user = _Scripted("scripted-user", user_replies, probe.get("user_loop"))
    judge = _Scripted("scripted-judge", _judge_replies(probe, tasks[task_id]), probe.get("judge_loop"))
    with (
        _pinned_uuid(name),
        br.using_trial_context(data_dir=root, repeat=int(probe["repeat"])),
        roles.using_role_clients({"user_sim": user, "judge": judge}),
    ):
        env = bench.make_env()
        if through_solver:
            agent = _Scripted("scripted-agent", agent_turns, probe.get("agent_loop", _DEFAULT_AGENT_LOOP))
            LLMSolver(agent).solve_episode(case, env, mission="", question="", max_ticks=MAX_TICKS)
        else:
            obs = env.reset(int(case.payload["seed"]))
            turns = list(agent_turns)
            while obs.open_action:
                turn = turns.pop(0) if turns else probe.get("agent_loop", _DEFAULT_AGENT_LOOP)
                assert turn is not None, f"{probe['id']}: agent script exhausted"
                obs, _ = env.step(_agent_choice(turn))
        metrics = env.metrics()
        try:
            graded: dict[str, float] | str = dict(bench.grade(case, {"upstream": metrics}, answers[case.id]))
        except ScoringError as exc:
            graded = f"ScoringError: {exc}"
    return {"metrics": metrics, "graded": graded, "user": user, "judge": judge}


def _check_probe(
    name: str, root: Path, probe: Mapping[str, Any], cases: Mapping[str, Case], answers: Mapping[str, Any], *, through_solver: bool = False
) -> list[str]:
    exp = probe["expect"]
    got = _replay(name, root, probe, cases, answers, through_solver=through_solver)
    m, user, judge = got["metrics"], got["user"], got["judge"]
    traj = _trajectory_digest(m["messages"])
    tools = [t for t in traj if t["role"] == "tool"]
    diffs = []

    def same(label: str, ours: Any, theirs: Any) -> None:
        if ours != theirs:
            diffs.append(f"{probe['id']}: {label}: ours={ours!r} upstream={theirs!r}")

    def same_digest(label: str, ours: str | None, theirs: str | None) -> None:
        # Fixtures store digest prefixes (at least 48 bits); `None` is an absent database.
        if theirs is None or ours is None:
            same(label, ours, theirs)
            return
        assert len(theirs) >= 12, (probe["id"], label)
        same(label, ours[: len(theirs)], theirs)

    if "error" in exp:
        # Upstream's evaluator raised (the run becomes an infrastructure error): ours must leave it unmeasured.
        same("grade", isinstance(got["graded"], str) and got["graded"].startswith("ScoringError"), True)
    else:
        same("termination_reason", m["termination_reason"], exp["termination_reason"])
        same("reward", got["graded"] if isinstance(got["graded"], str) else got["graded"]["score"], exp["reward"])
        if exp.get("db_match") is not None and isinstance(got["graded"], dict) and "db_match" in got["graded"]:
            same("db_match", bool(got["graded"]["db_match"]), exp["db_match"])
        same("n_messages", len(traj), exp["n_messages"])
        same("n_tool_errors", sum(t["error"] for t in tools), exp["n_tool_errors"])
        same_digest("final_db_hash", m["live_db_hash"], exp["final_db_hash"])
        if "final_user_db_hash" in exp:
            same_digest("final_user_db_hash", m["live_user_db_hash"], exp["final_user_db_hash"])
        if exp.get("env_assertions_met") is not None:
            same("env_assertions_met", m["env_assertions"], exp["env_assertions_met"])
        if "action_ok" in exp and isinstance(got["graded"], dict):
            same("action_match", got["graded"]["action_match"], float(exp["action_ok"]))
        same_digest("trajectory", _sha(traj), exp["trajectory_sha256"])
        same_digest("tool_contents", _sha([t["content"] for t in tools]), exp["tool_contents_sha256"])
        if "tool_contents" in exp:
            limit = _TOOL_TEXT_LIMIT[name]
            same("tool_contents_text", [[t["error"], t["content"][:limit]] for t in tools], exp["tool_contents"])
        same("judge_requests", len(judge.requests), exp.get("judge_requests", 0))
        if exp.get("judge_requests"):
            same_digest("judge_request_bytes", judge.digest(), exp["judge_requests_sha256"])
    same("user_requests", len(user.requests), exp["user_requests"])
    if "user_requests_sha256" in exp:
        same_digest("user_request_bytes", user.digest(), exp["user_requests_sha256"])
    if "user_args" in exp:
        temperature, with_tools = exp["user_args"]
        for r in user.requests:
            same("user_request_args", (r.temperature, r.seed, r.max_tokens, bool(r.tools)), (temperature, exp["seed"], None, with_tools))
    if exp.get("user_tools_sha256"):
        # The tool list as `RoleClient` sends it (`{"type": "function", "function": {...}}`) is upstream's `openai_schema`.
        sent = {
            _full_sha([{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": dict(t.parameters)}} for t in r.tools])
            for r in user.requests
        }
        same("user_tools", sorted(x[: len(exp["user_tools_sha256"][0])] for x in sent), exp["user_tools_sha256"])
    return diffs


@pytest.fixture(scope="module")
def airline_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ingested("tau2_airline", tmp_path_factory)


def _cases_and_answers(name: str, root: Path) -> tuple[dict[str, Case], dict[str, Any]]:
    directory = root / name
    return {c.id: c for c in dataset.cases(directory, split=None)}, dataset.key(directory)


def test_tau2_airline_fixture_covers_every_terminal_outcome() -> None:
    _, rows = _fixture("tau2_airline")
    outcomes = {(r["expect"].get("termination_reason"), r["expect"].get("reward"), "error" in r["expect"]) for r in rows}
    assert ("user_stop", 1.0, False) in outcomes and ("user_stop", 0.0, False) in outcomes
    assert ("max_steps", 0.0, False) in outcomes and ("too_many_errors", 0.0, False) in outcomes
    assert any(e for *_, e in outcomes)
    assert len({r["task_id"] for r in rows if r["id"].startswith("gold-") and "loop" not in r["id"]}) == 50


# Upstream's `update_reservation_passengers` stores unvalidated passengers (a quirk the edge probe replays).
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
@pytest.mark.slow
def test_tau2_airline_replays_upstream_on_every_probe(airline_root: Path) -> None:
    _, rows = _fixture("tau2_airline")
    cases, answers = _cases_and_answers("tau2_airline", airline_root)
    diffs = [d for row in rows for d in _check_probe("tau2_airline", airline_root, row, cases, answers)]
    assert not diffs, "\n".join(diffs[:40])


# Upstream recorded these with several calls in one agent message, and with words beside a call.
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
@pytest.mark.slow
@pytest.mark.parametrize(("name", "probe_id"), [("tau2_airline", "tool-edge-cases"), ("tau2_telecom", "tool-edge-agent-4")])
def test_the_built_in_solver_sends_a_whole_agent_message_at_once(name: str, probe_id: str, request: pytest.FixtureRequest) -> None:
    root = request.getfixturevalue(f"{name.removeprefix('tau2_')}_root")
    probe = next(r for r in _fixture(name)[1] if r["id"] == probe_id)
    diffs = _check_probe(name, root, probe, *_cases_and_answers(name, root), through_solver=True)
    assert not diffs, "\n".join(diffs)


@pytest.mark.slow
def test_tau2_airline_prompts_match_upstream_render(airline_root: Path) -> None:
    """The ingested user prompts are upstream's rendered prompts (persona included), never solver-visible."""
    _, rows = _fixture("tau2_airline")
    directory = airline_root / "tau2_airline"
    aux = dataset.aux(directory)
    items = (directory / "items.jsonl").read_text(encoding="utf-8")
    assert len(aux) == 50 and all("# User Simulation Guidelines" in a["user_system_prompt"] for a in aux.values())
    assert "User Simulation Guidelines" not in items and "Task instructions" not in items
    # The request hashes in the fixture cover the system prompt; a gold probe per task pins every prompt.
    assert {r["task_id"] for r in rows if r["id"].startswith("gold-")} == {a["task_id"] for a in aux.values()}


@pytest.fixture(scope="module")
def telecom_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ingested("tau2_telecom", tmp_path_factory)


def test_tau2_telecom_fixture_covers_every_terminal_outcome() -> None:
    _, rows = _fixture("tau2_telecom")
    outcomes = {(r["expect"].get("termination_reason"), r["expect"].get("reward")) for r in rows}
    assert {("user_stop", 1.0), ("user_stop", 0.0), ("max_steps", 0.0), ("too_many_errors", 0.0)} <= outcomes
    gold = [r for r in rows if r["id"].startswith("gold-") and "loop" not in r["id"]]
    assert len({r["task_sha"] for r in gold}) == 114 and all(r["expect"]["reward"] == 1.0 for r in gold)
    # The user's own tool errors count toward max_errors.
    assert any(r["id"].startswith("user-tool-errors") and r["expect"]["termination_reason"] == "too_many_errors" for r in rows)


# Upstream's `set_apn_settings` stores a non-`APNSettings` value as given (a quirk an edge probe replays).
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
@pytest.mark.slow
def test_tau2_telecom_replays_upstream_on_every_probe(telecom_root: Path) -> None:
    _, rows = _fixture("tau2_telecom")
    cases, answers = _cases_and_answers("tau2_telecom", telecom_root)
    diffs = [d for row in rows for d in _check_probe("tau2_telecom", telecom_root, row, cases, answers)]
    assert not diffs, "\n".join(diffs[:40])


@pytest.mark.slow
def test_tau2_telecom_prompts_match_upstream_render(telecom_root: Path) -> None:
    """The ingested user prompts carry upstream's tool-using guidelines and persona; none of it is solver-visible."""
    _, rows = _fixture("tau2_telecom")
    directory = telecom_root / "tau2_telecom"
    aux = dataset.aux(directory)
    items = (directory / "items.jsonl").read_text(encoding="utf-8")
    assert len(aux) == 114 and all("# User Simulation Guidelines" in a["user_system_prompt"] for a in aux.values())
    assert all("tool" in a["user_system_prompt"].lower() for a in aux.values())
    assert "User Simulation Guidelines" not in items and "mms_issue" not in items and "initialization_actions" not in items
    digests = {hashlib.sha256(a["task_id"].encode()).hexdigest()[:12] for a in aux.values()}
    assert {r["task_sha"] for r in rows if r["id"].startswith("gold-")} == digests


@pytest.fixture(scope="module")
def retail_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ingested("tau2_retail", tmp_path_factory)


def test_tau2_retail_fixture_covers_every_terminal_outcome() -> None:
    _, rows = _fixture("tau2_retail")
    outcomes = {(r["expect"].get("termination_reason"), r["expect"].get("reward"), "error" in r["expect"]) for r in rows}
    assert ("user_stop", 1.0, False) in outcomes and ("user_stop", 0.0, False) in outcomes
    assert ("max_steps", 0.0, False) in outcomes and ("too_many_errors", 0.0, False) in outcomes
    assert any(e for *_, e in outcomes)  # NL judge replies upstream cannot read
    gold = [r for r in rows if r["id"].startswith("gold-") and "loop" not in r["id"]]
    assert len({r["task_id"] for r in gold}) == 114 and all(r["expect"]["reward"] == 1.0 for r in gold)


@pytest.mark.slow
def test_tau2_retail_replays_upstream_on_every_probe(retail_root: Path) -> None:
    _, rows = _fixture("tau2_retail")
    cases, answers = _cases_and_answers("tau2_retail", retail_root)
    diffs = [d for row in rows for d in _check_probe("tau2_retail", retail_root, row, cases, answers)]
    assert not diffs, "\n".join(diffs[:40])


@pytest.mark.slow
def test_tau2_retail_prompts_match_upstream_render(retail_root: Path) -> None:
    """The ingested user prompts are upstream's rendered prompts (persona included), never solver-visible."""
    _, rows = _fixture("tau2_retail")
    directory = retail_root / "tau2_retail"
    aux = dataset.aux(directory)
    items = (directory / "items.jsonl").read_text(encoding="utf-8")
    assert len(aux) == 114 and all("# User Simulation Guidelines" in a["user_system_prompt"] for a in aux.values())
    assert "User Simulation Guidelines" not in items and "Task instructions" not in items
    assert {r["task_id"] for r in rows if r["id"].startswith("gold-")} == {a["task_id"] for a in aux.values()}


@pytest.mark.parametrize("name", ["tau2_airline", "tau2_retail"])
@pytest.mark.slow
def test_tau2_live_calculator_matches_upstream_and_limits_are_unmeasured(name, monkeypatch):
    # This tool needs no records. Exercise the full orchestrator even on hosts without the datasets.
    tables = ("users", "flights", "reservations") if name == "tau2_airline" else ("users", "products", "orders")
    bundle = {
        "db": {table: {} for table in tables},
        "greeting": "Hello",
        "policy": "Assist the user.",
        "language_clause": "",
        "scenarios": {5: {"user_system_prompt": "Ask for help."}},
    }
    env = br.BENCHMARKS[name].make_env()
    monkeypatch.setattr(env, "_bundle", lambda: bundle)
    with roles.using_role_clients({"user_sim": _Scripted("user", ["Hi"], "I see.")}):
        env.reset(5)
        for expr, expected in [("1/0", "Error: division by zero"), ("7//2", "3.0"), ("10000000000000000+1-10000000000000000", "1.0")]:
            obs, outcome = env.step(json.dumps({"name": "calculate", "arguments": {"expression": expr}}))
            assert not outcome.done and obs.data["messages"][0]["content"] == expected
        with pytest.raises(br.Unavailable, match="calculator input exceeds"):
            env.step(json.dumps({"name": "calculate", "arguments": {"expression": "1" * 257}}))


_HOSTILE_AGENT_OUTPUTS = (
    "",
    "   ",
    "{",
    '{"tool_calls": "x"}',
    '{"tool_calls": [{"name": 1}]}',
    '{"tool_calls": [{"name": "calculate", "arguments": "2"}]}',
    '{"tool_calls": [{"name": "no_such_tool", "arguments": {"x": [1, {"y": null}]}}]}',
    '{"tool_calls": [{"name": "transfer_to_human_agents", "arguments": {"summary": null}}]}',
    "\x00" * 16,
    "x" * 200_000,
    "[1, 2]",
    "null",
    "###STOP###",
)


@pytest.mark.parametrize("name", ["tau2_airline", "tau2_telecom", "tau2_retail"])
@pytest.mark.slow
def test_tau2_reset_is_deterministic_and_hostile_agent_output_never_crashes(
    name: str, request: pytest.FixtureRequest
) -> None:
    """Same seed, same opening; malformed agent output is the solver's invalid output, everything else a valid step."""
    root = request.getfixturevalue({"tau2_airline": "airline_root", "tau2_telecom": "telecom_root", "tau2_retail": "retail_root"}[name])
    bench = br.BENCHMARKS[name]
    with _pinned_uuid(name), dataset.using_data_dir(root):
        openings = []
        for _ in range(2):
            with roles.using_role_clients({"user_sim": _Scripted("scripted-user", ["Hi, I need help."], "I see.")}):
                openings.append(bench.make_env().reset(5))
        assert openings[0] == openings[1]
        for text in _HOSTILE_AGENT_OUTPUTS:
            env = bench.make_env()
            with roles.using_role_clients({"user_sim": _Scripted("scripted-user", ["Hi, I need help."], "I see. ###STOP###")}):
                env.reset(5)
                try:
                    obs, outcome = env.step(text)
                except InvalidOutput:
                    continue
            assert isinstance(obs.text, str) and outcome.done == (not obs.has_actions), (name, text[:40])
            if outcome.done:
                assert env.metrics()["termination_reason"] in {"user_stop", "too_many_errors", "max_steps"}, (name, text[:40])
