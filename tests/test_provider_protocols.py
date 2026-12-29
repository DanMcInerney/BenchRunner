"""The built-in clients against the rules OpenAI, Anthropic and Google publish for their current models.

Each stand-in below answers like the real endpoint where the documentation says a request is refused, so a test
fails here for the reason it would fail there:

- https://developers.openai.com/api/docs/guides/reasoning and .../guides/function-calling
- https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks and .../docs/en/api/versioning
- https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

import httpx
import pytest

import benchrunner as br
from benchrunner import cli, roles
from benchrunner.llm_solver import LLMSolver
from benchrunner.suite import ProviderSpec

_USER = ({"role": "user", "content": "x"},)


class _Refused(Exception):
    """The request breaks a documented rule; the stand-in answers 400."""


def _require(rule: bool, why: str) -> None:
    if not rule:
        raise _Refused(why)


def _digest(history: Any) -> str:
    return hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()


# -- Stand-ins --------------------------------------------------------------------------------


class _StandIn:
    """Replays `script` (a list of replies: text, or a list of `(tool, arguments)` calls) and checks every request."""

    def __init__(self, script: list[Any]) -> None:
        self.script, self.requests, self.refusals = script, [], []
        self.made: dict[str, str] = {}  # each call's id, with a digest of the history that led to it

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        try:
            return httpx.Response(200, json=self.answer(request, body, f"s{len(self.requests)}"))
        except _Refused as exc:
            self.refusals.append(str(exc))
            return httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": str(exc)}})

    def answer(self, request: httpx.Request, body: dict[str, Any], serial: str) -> dict[str, Any]:
        raise NotImplementedError

    def _unedited(self, call_id: Any, before: list[Any]) -> bool:
        """Whether a call comes back after just the history that led to it, so its reasoning has to come along."""
        return call_id in self.made and self.made[call_id] == _digest(before)


class _Claude(_StandIn):
    """Claude Sonnet 5.6: no sampling settings, and a thinking block is only valid after exactly what preceded it."""

    model = "claude-sonnet-5-6"

    @staticmethod
    def _bound(body: dict[str, Any], before: list[Any], previous: str) -> str:
        seen = [
            {**m, "content": [b for b in m["content"] if b["type"] != "thinking"] if isinstance(m["content"], list) else m["content"]}
            for m in before
        ]
        return hashlib.sha256(json.dumps([body.get("system"), body.get("tools"), seen, previous], sort_keys=True).encode()).hexdigest()

    def answer(self, request: httpx.Request, body: dict[str, Any], serial: str) -> dict[str, Any]:
        _require(request.headers["anthropic-version"] == "2026-10-21", "old API version")
        _require(not {"temperature", "top_p", "top_k"} & body.keys(), "sampling parameters are not supported")
        previous, turn, pending = "", 0, set()
        for i, message in enumerate(body["messages"]):
            content = message["content"]
            _require(bool(content), "messages must have non-empty content")
            blocks = content if isinstance(content, list) else []
            results = {b["tool_use_id"] for b in blocks if b["type"] == "tool_result"}
            _require(results == pending, "every tool_use needs its tool_result in the next message")
            pending = {b["id"] for b in blocks if b["type"] == "tool_use"}
            turn += message["role"] == "assistant"
            for block in blocks:
                if block["type"] == "thinking":
                    binding, _, _ = block["signature"].partition("/")
                    _require(binding == self._bound(body, body["messages"][:i], previous), "thinking block is bound to a different conversation")
                    previous = block["signature"]
        reply = self.script[turn]
        signature = f"{self._bound(body, body['messages'], previous)}/{serial}"
        said = [{"type": "text", "text": reply}] if isinstance(reply, str) else [
            {"type": "tool_use", "id": f"toolu_{serial}_{n}", "name": name, "input": args} for n, (name, args) in enumerate(reply)
        ]
        return {"model": self.model, "content": [{"type": "thinking", "thinking": "", "signature": signature}, *said], "stop_reason": "end_turn" if isinstance(reply, str) else "tool_use", "usage": {"input_tokens": 3, "output_tokens": 2}}

    def reasoning_returned(self) -> int:
        return sum(b["type"] == "thinking" for m in self.requests[-1]["messages"] if isinstance(m["content"], list) for b in m["content"])


class _OpenAI(_StandIn):
    """GPT-6: tools need the Responses API, reasoning fixes the sampling settings, and reasoning items come back with their calls.

    OpenAI drops a reasoning item that follows an edited history (`prefix_mismatch`); this refuses it, so a test sees it.
    """

    model = "gpt-6.3-astra"

    def answer(self, request: httpx.Request, body: dict[str, Any], serial: str) -> dict[str, Any]:
        _require(str(request.url) == "https://api.openai.com/v1/responses", "function calling needs the Responses API")
        _require(not {"temperature", "top_p"} & body.keys(), "unsupported parameter with reasoning")
        _require(not {"messages", "seed", "stop", "max_tokens", "max_completion_tokens", "reasoning_effort", "response_format"} & body.keys(), "unknown parameter")
        _require(body["store"] is False, "exam content must not be stored")
        calls, answered, turn = [], [], 0
        for i, item in enumerate(body["input"]):
            kind = item.get("type", "message")
            turn += kind == "reasoning"
            if kind == "reasoning":
                _require(item["encrypted_content"].partition("/")[0] == _digest(body["input"][:i]), "reasoning item follows an edited history")
            elif kind == "function_call":
                calls.append(item["call_id"])
                _require(not self._unedited(item["call_id"], body["input"][:i]), "function_call was provided without its reasoning item")
            elif kind == "function_call_output":
                answered.append(item["call_id"])
                _require(isinstance(item["output"], str), "output must be a string")
        _require(calls == answered, "no tool output found for function call")
        reply = self.script[turn]
        said = [{"type": "message", "id": f"msg_{serial}", "role": "assistant", "status": "completed", "phase": "final_answer", "content": [{"type": "output_text", "text": reply, "annotations": []}]}] if isinstance(reply, str) else [
            {"type": "function_call", "id": f"fc_{serial}_{n}", "call_id": f"call_{serial}_{n}", "name": name, "arguments": json.dumps(args), "status": "completed"} for n, (name, args) in enumerate(reply)
        ]
        history = _digest(body["input"])
        self.made |= {item["call_id"]: history for item in said if item["type"] == "function_call"}
        return {"model": self.model, "status": "completed", "output": [{"type": "reasoning", "id": f"rs_{serial}", "summary": [], "encrypted_content": f"{history}/{serial}"}, *said], "usage": {"input_tokens": 3, "output_tokens": 2}}

    def reasoning_returned(self) -> int:
        return sum(item.get("type") == "reasoning" for item in self.requests[-1]["input"])


_NO_SIGNATURE = "skip_thought_signature_validator"  # Google's value for a call that has no signature


class _Gemini(_StandIn):
    """Gemini 3 and later: a step's first functionCall needs its signature, and all its responses come in one message."""

    model = "gemini-3.8-flash"

    def answer(self, request: httpx.Request, body: dict[str, Any], serial: str) -> dict[str, Any]:
        contents = body["contents"]
        turn = sum(c["role"] == "model" for c in contents)
        for i, content in enumerate(contents):
            calls = [p for p in content["parts"] if "functionCall" in p]
            if not calls:
                continue
            signature = calls[0].get("thoughtSignature")
            _require(bool(signature), "Function call is missing a thought_signature")
            lost = signature == _NO_SIGNATURE and self._unedited(calls[0]["functionCall"].get("id"), contents[:i])
            _require(not lost, "the call's own signature was replaced by the stand-in value")
            answers = [p["functionResponse"] for p in contents[i + 1]["parts"]] if i + 1 < len(contents) else []
            _require(len(answers) == len(calls), "number of function response parts must equal the number of function call parts")
            _require([(a.get("id"), a["name"]) for a in answers] == [(c["functionCall"].get("id"), c["functionCall"]["name"]) for c in calls], "function response does not match its call")
        reply = self.script[turn]
        parts = [{"text": reply}] if isinstance(reply, str) else [{"functionCall": {"id": f"{serial}_{n}", "name": name, "args": args}} for n, (name, args) in enumerate(reply)]
        parts[0]["thoughtSignature"] = serial
        self.made |= {part["functionCall"]["id"]: _digest(contents) for part in parts if "functionCall" in part}
        return {"modelVersion": self.model, "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}}

    def reasoning_returned(self) -> int:
        return sum(p.get("thoughtSignature", _NO_SIGNATURE) != _NO_SIGNATURE for c in self.requests[-1]["contents"] for p in c["parts"])


_STAND_INS = [_Claude, _OpenAI, _Gemini]


def _client(stand_in: Any, **kwargs: Any) -> br.ModelClient:
    """The client a user gets from the model name alone, answered by `stand_in` instead of the network."""
    return roles.make_model_client(stand_in.model, api_key="k", retries=0, transport=httpx.MockTransport(stand_in), **kwargs)


class _ToolEnv:
    """Three steps of tool use. Like tau2, it lists its tools with the first observation only."""

    tools = (br.ToolSpec(name="look", description="Look", parameters={"type": "object", "properties": {"at": {"type": "string"}}}),)

    def __init__(self) -> None:
        self.actions: list[dict[str, Any]] = []

    def reset(self, seed: int) -> br.Observation:
        return br.Observation(text=f"start {seed}", tools=self.tools, open_action=True)

    def step(self, action: str) -> tuple[br.Observation, br.Outcome]:
        self.actions.append(json.loads(action))
        return br.Observation(text=f"saw {len(self.actions)}", open_action=True), br.Outcome(done=len(self.actions) == 4)


_TOOL_SCRIPT = [[("look", {"at": "a"}), ("look", {"at": "b"})], [("look", {"at": "c"})], [("look", {"at": "d"})]]


def _play(client: br.ModelClient, env: Any, **settings: Any) -> br.SolveResult:
    return LLMSolver(client, **settings).solve_episode(br.Case("c", {"seed": 7}), env, mission="Be brief.", question="", max_ticks=20)


# -- Multi-step exams -------------------------------------------------------------------------


@pytest.mark.parametrize("through_proxy", [False, True], ids=["direct", "proxied"])
@pytest.mark.parametrize("stand_in", _STAND_INS)
def test_a_tool_exam_runs_to_the_end_with_the_models_reasoning_kept(stand_in, through_proxy):
    """Every request is accepted, tools stay on offer, and each step sends back the reasoning of all the steps before it."""
    api, env = stand_in(_TOOL_SCRIPT), _ToolEnv()
    with _client(api) as client:
        if through_proxy:
            with br.LoopbackProxy({"focal": client}) as proxy, roles.ProxyModelClient(proxy.url, "focal", api.model) as worker:
                _play(worker, env)
        else:
            _play(client, env)
    assert api.refusals == []
    assert [a["arguments"]["at"] for a in env.actions] == ["a", "b", "c", "d"]
    assert len(api.requests) == 3 and all(body["tools"] == api.requests[0]["tools"] for body in api.requests)
    assert api.reasoning_returned() == 2


class _TurnEnv(_ToolEnv):
    """An exam that counts model turns and, like AgentDojo, starts over in a new conversation after the second."""

    def reset(self, seed: int) -> br.Observation:
        return replace(super().reset(seed), tool_results=())

    def step(self, action: str) -> tuple[br.Observation, br.Outcome]:
        obs, _ = super().step(action)
        turn = len(self.actions)
        seen = () if turn == 2 else tuple(f"saw {c['arguments']['at']}" for c in self.actions[-1]["tool_calls"])
        text = "start again" if turn == 2 else "\n".join(seen)
        return replace(obs, text=text, tool_results=seen), br.Outcome(done=turn == 4)


@pytest.mark.parametrize("stand_in", _STAND_INS)
def test_an_exam_that_counts_turns_gets_all_of_a_replys_calls_in_one_step(stand_in):
    """Each call still gets its own result, and a new conversation holds nothing of the old one."""
    api, env = stand_in(_TOOL_SCRIPT), _TurnEnv()
    with _client(api) as client:
        _play(client, env)
    assert api.refusals == []
    assert [[c["arguments"]["at"] for c in a["tool_calls"]] for a in env.actions] == [["a", "b"], ["c"], ["a", "b"], ["c"]]
    sent = [json.dumps(body.get("messages") or body.get("input") or body.get("contents")) for body in api.requests]
    assert "saw a" in sent[1] and "saw b" in sent[1] and "saw a\\nsaw b" not in sent[1]
    assert "start again" in sent[2] and "start 7" not in sent[2] and "saw a" not in sent[2]


@pytest.mark.parametrize("results", [None, (), ("saw a", "saw b")])
def test_tool_results_survive_the_trip_through_a_worker_or_the_web_server(results):
    """`None` (one call per step) and `()` (a whole turn per step) mean different things."""
    sent = json.dumps(br.Observation(text="t", tool_results=results).to_dict())
    assert br.Observation.from_dict(json.loads(sent)).tool_results == results


def _turns(*texts: str) -> tuple[dict[str, str], ...]:
    """A conversation in plain words, the user first."""
    return tuple({"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(texts))


@pytest.mark.parametrize("stand_in", _STAND_INS)
def test_a_text_game_keeps_the_models_reasoning_between_moves(stand_in):
    api = stand_in(["left", "right", "left"])
    with _client(api) as client:
        for texts in (("start",), ("start", "left", "go on"), ("start", "left", "go on", "right", "go on")):
            assert client.complete(br.ModelRequest(messages=_turns(*texts))).text == api.script[len(texts) // 2]
    assert api.refusals == [] and api.reasoning_returned() == 2


@pytest.mark.parametrize(("open_action", "taken"), [(True, ["fly to Rome", "wait"]), (False, None)])
def test_a_menu_does_not_rule_out_an_exam_that_also_takes_free_text(open_action, taken):
    """TravelPlanner's only choice is to deliver no plan; the plan itself is free text."""

    class Env:
        def reset(self, seed: int) -> br.Observation:
            self.actions = []
            return br.Observation(text="plan", menu=(br.Choice("wait", "Wait"),), open_action=open_action)

        def step(self, action: str) -> tuple[br.Observation, br.Outcome]:
            self.actions.append(action)
            return br.Observation(text="more", menu=(br.Choice("wait", "Wait"),), open_action=open_action), br.Outcome(done=len(self.actions) == 2)

    api, env = _Claude(["fly to Rome", "WAIT"]), Env()
    with _client(api) as client:
        if taken is None:
            with pytest.raises(br.InvalidOutput, match="legal choice"):
                _play(client, env)
        else:
            _play(client, env)
            assert env.actions == taken
            assert "or the exact id" in api.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("tools", [(), _ToolEnv.tools], ids=["free text", "tools"])
def test_a_reply_the_exam_refuses_costs_that_question_and_not_the_run(tools):
    """`InvalidOutput` is scored as a wrong answer to this case; a bare `ValueError` would stop every other case too."""

    class Env:
        def reset(self, seed: int) -> br.Observation:
            return br.Observation(text="plan", menu=(br.Choice("wait", "Wait"),), tools=tools, open_action=True)

        def step(self, action: str) -> tuple[br.Observation, br.Outcome]:
            raise ValueError("plan is not valid JSON")

    api = _Claude(["fly to Rome"])
    with _client(api) as client, pytest.raises(br.InvalidOutput, match="refused the reply 'fly to Rome': plan is not valid JSON") as refused:
        _play(client, Env())
    assert refused.value.usage.output_tokens > 0 and len(api.requests) == 1


@pytest.mark.parametrize("stand_in", _STAND_INS)
def test_an_exam_may_write_a_tool_call_the_model_never_made(stand_in):
    """The marketplace seller's opening offer is one. Gemini 3 and later want a signature on it all the same."""
    api = stand_in(["unused", "done"])
    offer = {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "look", "arguments": "{}"}}]}
    history = (*_turns("start"), offer, {"role": "tool", "tool_call_id": "1", "content": "seen"})
    if stand_in is _OpenAI:
        api.script = ["done"]  # it counts turns by their reasoning, and this one has none
    with _client(api) as client:
        assert client.complete(br.ModelRequest(messages=history, tools=_ToolEnv.tools)).text == "done"
    assert api.refusals == []


@pytest.mark.parametrize("stand_in", _STAND_INS)
def test_an_exam_may_remove_a_failed_attempt_from_the_history(stand_in):
    """The marketplace seller retries an illegal move, then keeps only the move that worked. Its reasoning no longer
    fits the shorter history, so it stays out; the reasoning of the turns before the edit still comes along."""
    api = stand_in([[("look", {})], [("look", {"at": "bad"})], [("look", {"at": "good"})], "done", "done"])
    with _client(api) as client:
        history = list(_turns("start"))

        def ask() -> list[dict[str, Any]]:
            """The model's next move and the exam's answer to it."""
            comp = client.complete(br.ModelRequest(messages=tuple(history), tools=_ToolEnv.tools))
            calls = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(dict(c.arguments))}} for c in comp.tool_calls]
            return [{"role": "assistant", "content": comp.text, "tool_calls": calls}, *({"role": "tool", "tool_call_id": c.id, "content": "seen"} for c in comp.tool_calls)]

        history += ask()
        failed = ask()
        history += failed
        good = ask()
        history[-len(failed) :] = good
        ask()
    assert api.refusals == [] and len(api.requests) == 4 and api.reasoning_returned() == 1


def test_older_gemini_models_get_no_stand_in_signature():
    offer = {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "look", "arguments": "{}"}}]}
    history = (*_turns("start"), offer, {"role": "tool", "tool_call_id": "1", "content": "seen"})
    body = _wire_body(roles.GeminiClient, "gemini-2.5-flash-lite", _GEMINI_REPLY, messages=history)
    assert body["contents"][1]["parts"] == [{"functionCall": {"name": "look", "args": {}}}]
    assert body["contents"][2]["parts"][0]["functionResponse"]["name"] == "look"


def test_two_trials_with_the_same_words_share_one_chain_of_reasoning():
    """The second trial's first move gets a thinking block of its own; the first trial's later blocks would not follow from it."""
    api = _Claude(["left", "right", "left"])
    with _client(api) as client:
        for texts in (("start",), ("start", "left", "go on"), ("start",), ("start", "left", "go on", "right", "go on")):
            client.complete(br.ModelRequest(messages=_turns(*texts)))
    assert api.refusals == [] and api.reasoning_returned() == 2


def test_the_same_answer_to_another_question_brings_no_foreign_reasoning():
    api = _Claude(["left", "right"])
    with _client(api) as client:
        for texts in (("one",), ("two",), ("two", "left", "go on"), ("three", "left", "go on")):
            client.complete(br.ModelRequest(messages=_turns(*texts)))
    assert api.refusals == [] and api.reasoning_returned() == 0


def test_old_reasoning_is_forgotten_before_memory_runs_out():
    memory = roles._TurnMemory(max_bytes=3000)
    for n in range(50):
        turns, path = memory.recall("m", _turns(f"question {n}"))
        assert turns == {}
        memory.record(path, br.ModelCompletion(text="yes"), ["x" * 900])
    assert memory._bytes == sum(map(len, memory._turns.values())) <= 3000
    assert memory.recall("m", _turns("question 0", "yes"))[0] == {} and memory.recall("m", _turns("question 49", "yes"))[0] == {1: ["x" * 900]}


def test_claude_reasoning_is_left_out_once_the_tools_change():
    """Claude 5.6 refuses thinking produced under another tool list, so those blocks stay behind and the call goes through."""
    api = _Claude([[("look", {})], "done"])
    tool = _ToolEnv.tools[0]
    with _client(api) as client:
        first = client.complete(br.ModelRequest(messages=_USER, tools=(tool,)))
        call = first.tool_calls[0]
        history = (
            *_USER,
            {"role": "assistant", "content": "", "tool_calls": [{"id": call.id, "type": "function", "function": {"name": call.name, "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call.id, "content": "seen"},
        )
        assert client.complete(br.ModelRequest(messages=history, tools=(tool.model_copy(update={"description": "Peek"}),))).text == "done"
        assert api.reasoning_returned() == 0
        assert client.complete(br.ModelRequest(messages=history, tools=(tool,))).text == "done"
        assert api.reasoning_returned() == 1
    assert api.refusals == []


# -- What one request carries -----------------------------------------------------------------


def _wire_body(client_cls: type, model: str, reply: dict[str, Any], **settings: Any) -> dict[str, Any]:
    """The JSON one `complete` call puts on the wire for `model`."""
    bodies: list[dict[str, Any]] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"model": model, **reply})

    with client_cls(model, base_url="https://api.example.test", api_key="k", transport=httpx.MockTransport(_capture)) as client:
        client.complete(br.ModelRequest(**{"messages": _USER, **settings}))
    return bodies[0]


_CLAUDE_REPLY = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
_CHAT_REPLY = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


@pytest.mark.parametrize(
    ("model", "takes_sampling", "default_cap"),
    [
        ("claude-sonnet-5-6", False, 32_000),
        ("anthropic/claude-opus-5-6", False, 32_000),
        ("claude-haiku-5-5", False, 32_000),
        ("claude-fable-5", False, 32_000),
        ("claude-mythos-preview", False, 32_000),
        ("us.anthropic.claude-sonnet-5-20260601-v1:0", False, 32_000),
        ("claude-opus-4-8", False, 4096),
        ("claude-opus-4-7", False, 4096),
        ("claude-opus-4-6", True, 4096),
        ("claude-sonnet-4-5-20250929", True, 4096),
        ("claude-sonnet-4-20250514", True, 4096),
        ("claude-3-5-haiku-20241022", True, 4096),
        ("house-model-9", True, 4096),
    ],
)
def test_claude_requests_carry_only_the_settings_the_model_accepts(model, takes_sampling, default_cap):
    """Claude 4.7 and later answer a non-default temperature or top_p with a 400; Claude 5 and later think inside `max_tokens`."""
    for setting, value in (("temperature", 0.0), ("top_p", 0.5)):
        body = _wire_body(roles.AnthropicClient, model, _CLAUDE_REPLY, **{setting: value})
        assert body.get(setting) == (value if takes_sampling else None)
        assert body["max_tokens"] == default_cap
    assert _wire_body(roles.AnthropicClient, model, _CLAUDE_REPLY, max_tokens=77)["max_tokens"] == 77


@pytest.mark.parametrize(("model", "sent"), [("gpt-6-luna", None), ("gpt-6.2-sol", None), ("gpt-5-mini", None), ("gpt-4o", 0.0)])
def test_openai_reasoning_models_are_not_sent_temperature_zero(model, sent):
    assert _wire_body(roles.OpenAICompatibleClient, model, _CHAT_REPLY, temperature=0.0).get("temperature") == sent


_RESPONSES_REPLY = {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}]}
_GEMINI_REPLY = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
_JSON_SCHEMA = {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": _SCHEMA}}


@pytest.mark.parametrize(
    ("model", "version"),
    [("claude-sonnet-5-6", "2026-10-21"), ("claude-opus-4-7", "2026-10-21"), ("claude-sonnet-4-6", "2023-06-01"), ("house-model-9", "2023-06-01")],
)
def test_claude_api_version_matches_whether_the_model_takes_a_temperature(model, version):
    """The 2026-10-21 version refuses `temperature` on every model, so models that still take one stay on 2023-06-01."""
    seen: list[str] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["anthropic-version"])
        return httpx.Response(200, json=_CLAUDE_REPLY)

    for headers in ({}, {"anthropic-version": "2023-01-01"}):
        with roles.AnthropicClient(model, api_key="k", extra_headers=headers, transport=httpx.MockTransport(_capture)) as client:
            client.complete(br.ModelRequest(messages=_USER, temperature=0.0))
    assert seen == [version, "2023-01-01"]


@pytest.mark.parametrize(
    ("model", "base_url", "client_cls"),
    [
        ("gpt-6-luna", "", roles.OpenAIResponsesClient),
        ("openai/gpt-6.1-terra", "", roles.OpenAIResponsesClient),
        ("gpt-5.6-sol", "https://api.openai.com/v1", roles.OpenAIResponsesClient),
        ("house-model", "https://gateway.example.test/v1/responses", roles.OpenAIResponsesClient),
        ("gpt-6-luna", "https://api.openai.com/v1/chat/completions", roles.OpenAICompatibleClient),
        ("gpt-4o", "", roles.OpenAICompatibleClient),
        ("openai/gpt-6-luna", "https://openrouter.ai/api/v1", roles.OpenAICompatibleClient),
    ],
)
def test_openai_reasoning_models_use_responses_and_everything_else_chat_completions(model, base_url, client_cls, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    urls: list[str] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json={**_CHAT_REPLY, **_RESPONSES_REPLY})

    with roles.make_model_client(model, protocol="openai", base_url=base_url, api_key="k", transport=httpx.MockTransport(_capture)) as client:
        assert type(client) is client_cls
        assert client.complete(br.ModelRequest(messages=_USER)).text == "ok"
    root = (base_url or "https://api.openai.com/v1").removesuffix("/responses").removesuffix("/chat/completions")
    assert urls == [f"{root}/{'responses' if client_cls is roles.OpenAIResponsesClient else 'chat/completions'}"]


def test_effort_reaches_every_provider():
    def body(client_cls: type, model: str, reply: dict[str, Any]) -> dict[str, Any]:
        return _wire_body(client_cls, model, reply, reasoning_effort="low")

    assert body(roles.AnthropicClient, "claude-sonnet-5-6", _CLAUDE_REPLY)["output_config"] == {"effort": "low"}
    assert body(roles.GeminiClient, "gemini-3.8-flash", _GEMINI_REPLY)["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert body(roles.OpenAIResponsesClient, "gpt-6-luna", _RESPONSES_REPLY)["reasoning"] == {"effort": "low"}
    assert body(roles.OpenAICompatibleClient, "gpt-6-luna", _CHAT_REPLY)["reasoning_effort"] == "low"


def test_a_json_schema_reaches_every_provider():
    def body(client_cls: type, model: str, reply: dict[str, Any]) -> dict[str, Any]:
        return _wire_body(client_cls, model, reply, response_format=_JSON_SCHEMA)

    assert body(roles.AnthropicClient, "claude-sonnet-4-6", _CLAUDE_REPLY)["output_config"] == {"format": {"type": "json_schema", "schema": _SCHEMA}}
    assert body(roles.GeminiClient, "gemini-3.8-flash", _GEMINI_REPLY)["generationConfig"]["responseFormat"] == {"text": {"mimeType": "APPLICATION_JSON", "schema": _SCHEMA}}
    assert body(roles.OpenAIResponsesClient, "gpt-6-luna", _RESPONSES_REPLY)["text"] == {"format": {"type": "json_schema", "name": "verdict", "strict": True, "schema": _SCHEMA}}
    assert body(roles.OpenAICompatibleClient, "gpt-4o", _CHAT_REPLY)["response_format"] == _JSON_SCHEMA


def test_responses_request_carries_the_whole_conversation_and_settings():
    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    body = _wire_body(
        roles.OpenAIResponsesClient, "gpt-6-luna", _RESPONSES_REPLY, max_tokens=321, seed=5, temperature=0.0, top_logprobs=3,
        tools=_ToolEnv.tools, response_format={"type": "json_object"},
        messages=(
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "What is it?"}, {"type": "image_url", "image_url": {"url": png, "detail": "low"}}]},
            {"role": "assistant", "content": "A cat."},
            {"role": "user", "content": "Sure?"},
        ),
    )
    assert body["input"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "input_text", "text": "What is it?"}, {"type": "input_image", "image_url": png, "detail": "low"}]},
        {"role": "assistant", "content": "A cat."},
        {"role": "user", "content": "Sure?"},
    ]
    tool = _ToolEnv.tools[0]
    # Strict is off, as it always was over Chat Completions: strict mode would rewrite a benchmark's own schema.
    assert body["tools"] == [{"type": "function", "name": "look", "description": "Look", "parameters": dict(tool.parameters), "strict": False}]
    assert body["max_output_tokens"] == 321 and body["store"] is False and "temperature" not in body and "seed" not in body
    assert body["text"] == {"format": {"type": "json_object"}}
    assert body["top_logprobs"] == 3 and "message.output_text.logprobs" in body["include"]


def test_responses_takes_a_temperature_only_with_reasoning_off():
    def sampling(**settings: Any) -> tuple[Any, Any]:
        body = _wire_body(roles.OpenAIResponsesClient, "gpt-6-luna", _RESPONSES_REPLY, temperature=0.0, top_p=0.5, **settings)
        return body.get("temperature"), body.get("top_p")

    assert sampling() == sampling(reasoning_effort="low") == (None, None)
    assert sampling(reasoning_effort="none") == (0.0, 0.5)


def test_responses_refuses_stop_sequences_instead_of_ignoring_them():
    with pytest.raises(br.Misconfigured, match="stop sequences"):
        _wire_body(roles.OpenAIResponsesClient, "gpt-6-luna", _RESPONSES_REPLY, stop=("END",))


def test_gemini_tools_are_sent_as_json_schema():
    """`parameters` takes an OpenAPI subset that refuses ordinary JSON Schema keywords; `parametersJsonSchema` takes them."""
    tool = br.ToolSpec(name="look", description="Look", parameters=_SCHEMA)
    body = _wire_body(roles.GeminiClient, "gemini-3.8-flash", _GEMINI_REPLY, tools=(tool, br.ToolSpec(name="wait", description="Wait", parameters={})))
    assert body["tools"][0]["functionDeclarations"] == [
        {"name": "look", "description": "Look", "parametersJsonSchema": _SCHEMA},
        {"name": "wait", "description": "Wait"},
    ]


# -- What one reply means ---------------------------------------------------------------------


def _complete(client_cls: type, model: str, status: int, reply: dict[str, Any], **kwargs: Any) -> br.ModelCompletion:
    with client_cls(model, base_url="https://api.example.test", api_key="k", transport=httpx.MockTransport(lambda _r: httpx.Response(status, json=reply)), **kwargs) as client:
        return client.complete(br.ModelRequest(messages=_USER))


def test_responses_reply_is_read_in_full():
    reply = {
        "model": "gpt-6-luna-2026-09-01", "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hmm"}]},
            {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "Let me check."}]},
            {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "B", "logprobs": [{"token": "B", "logprob": -0.1, "top_logprobs": [{"token": "A", "logprob": -2.5}]}]}]},
        ],
        "usage": {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 7},
    }
    comp = _complete(roles.OpenAIResponsesClient, "gpt-6-luna", 200, reply)
    assert comp.text == "B" and comp.finish_reason == "stop" and comp.observed_model == "gpt-6-luna-2026-09-01"
    assert (comp.usage.input_tokens, comp.usage.output_tokens, comp.usage.cache_hits) == (9, 7, 1)
    assert [(lp.token, lp.top) for lp in comp.logprobs] == [("B", {"A": -2.5})]


@pytest.mark.parametrize(("reason", "finish"), [("max_output_tokens", "length"), ("content_filter", "content_filter")])
def test_a_cut_off_responses_reply_says_why(reason, finish):
    comp = _complete(roles.OpenAIResponsesClient, "gpt-6-luna", 200, {"status": "incomplete", "incomplete_details": {"reason": reason}, "output": [{"type": "reasoning", "id": "rs_1"}]})
    assert comp.text == "" and comp.finish_reason == finish


def test_a_failed_responses_reply_is_an_error_and_not_an_empty_answer():
    with pytest.raises(br.Unavailable, match="model overloaded"):
        _complete(roles.OpenAIResponsesClient, "gpt-6-luna", 200, {"status": "failed", "error": {"code": "server_error", "message": "model overloaded"}, "output": []})


def test_a_refusal_is_the_models_answer():
    refusal = {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "I can't help."}]}]}
    assert _complete(roles.OpenAIResponsesClient, "gpt-6-luna", 200, refusal).text == "I can't help."


@pytest.mark.parametrize(("stop", "finish"), [("model_context_window_exceeded", "length"), ("refusal", "content_filter"), ("tool_use", "tool_calls")])
def test_claude_stop_reasons_map_to_ours(stop, finish):
    assert _complete(roles.AnthropicClient, "claude-sonnet-5-6", 200, {"content": [], "stop_reason": stop}).finish_reason == finish


def test_gemini_reply_counts_thinking_and_leaves_it_out_of_the_answer():
    reply = {
        "candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "B"}]}, "finishReason": "PROHIBITED_CONTENT"}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "thoughtsTokenCount": 40},
    }
    comp = _complete(roles.GeminiClient, "gemini-3.8-flash", 200, reply)
    assert comp.text == "B" and comp.usage.output_tokens == 42 and comp.finish_reason == "content_filter"


def test_an_unpaid_claude_account_stops_the_run():
    with pytest.raises(br.Misconfigured, match="payment"):
        _complete(roles.AnthropicClient, "claude-sonnet-5-6", 402, {"error": {"type": "billing_error", "message": "payment required"}}, retries=0)


@pytest.mark.parametrize("code", ["insufficient_quota", "credit_balance_exhausted", "project_spend_limit_exceeded"])
def test_an_empty_openai_account_stops_the_run_and_a_rate_limit_does_not(code):
    def error(value: str) -> dict[str, Any]:
        return {"error": {"type": "rate_limit_error", "code": value, "message": "no"}}

    with pytest.raises(br.Misconfigured):
        _complete(roles.OpenAIResponsesClient, "gpt-6-luna", 429, error(code), retries=0)
    with pytest.raises(br.Unavailable):
        _complete(roles.OpenAIResponsesClient, "gpt-6-luna", 429, error("rate_limit_exceeded"), retries=0)


def test_a_thinking_model_gets_ten_minutes_and_a_dead_host_does_not():
    """A reply arrives in one piece after all the thinking, which can take minutes; connecting never should."""
    solver, _ = cli._load_solver("llm:claude-sonnet-5-6", {})
    seen: list[dict[str, float]] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json=_CLAUDE_REPLY)

    with roles.make_model_client("claude-sonnet-5-6", api_key="k", transport=httpx.MockTransport(_capture)) as client:
        client.complete(br.ModelRequest(messages=_USER))
    assert solver.client._timeout == ProviderSpec().timeout == roles.RoleBinding("m").timeout == seen[0]["read"] == 600.0
    assert seen[0]["connect"] <= 30.0
