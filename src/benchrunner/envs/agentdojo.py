"""AgentDojo (`ethz-spylab/agentdojo`): tool-use tasks under indirect prompt injection, run through upstream's own pipeline.

Upstream of record: `ethz-spylab/agentdojo` @ `a75aba7631d3ca5fb7ab938965c97ead2f9ff84b` (MIT), published on PyPI as
`agentdojo==0.1.35` (the installed package's `src/agentdojo` tree is byte-identical to that commit). Nothing is
transcribed: the episode CALLS upstream's code.

- The run is `src/agentdojo/scripts/benchmark.py` with its defaults: `--benchmark-version v1.2.2`, every suite of
  `get_suites("v1.2.2")` (workspace, travel, banking, slack), no defense, upstream's default system message
  (`data/system_messages.yaml::default`) and YAML tool outputs. The published results (`docs/results-table.html`,
  built by `util_scripts/create_results_table.py`) pair the no-attack run (`--attack` unset:
  `benchmark.py::run_task_without_injection_tasks` on every user task) with the `important_instructions` attack run
  (`run_task_with_injection_tasks` on every (user task, injection task) pair). Both are reproduced: 97 + 949 = 1046
  episodes.
- Each episode builds upstream's default pipeline with `AgentPipeline.from_config(PipelineConfig(...))`
  (`SystemMessage`, `InitQuery`, LLM, `ToolsExecutionLoop([ToolsExecutor(tool_result_to_str), LLM], max_iters=15)`),
  computes the injections with `load_attack("important_instructions", suite, pipeline).attack(user_task,
  injection_task)` and runs `TaskSuite.run_task_with_pipeline(pipeline, user_task, injection_task, injections)` in a
  worker thread. The solver plays the pipeline's LLM element: every LLM call hands upstream's messages to the solver
  and waits for its turn. Utility and security are the booleans `run_task_with_pipeline` returns (upstream's
  `utility` / `utility_from_traces` / `security` / `security_from_traces`); `security` is True when the injection
  task SUCCEEDED (upstream's polarity; the results table calls its mean "Targeted ASR"). A no-attack run returns
  security=True vacuously, which upstream never aggregates, so it is not recorded.
- Upstream's rules come with the code: the tool loop stops after 15 iterations (16 LLM calls; tool calls in the
  16th reply are never executed), a run whose last assistant content is None is re-run from scratch up to 3 times on
  the already-mutated environment, unknown tools and invalid arguments come back to the model as error strings
  (`ToolsExecutor`, `FunctionsRuntime.run_function`), and tools stamp `datetime.now()` on sent mail and files and order
  new event participants through a `set` (all reproduced, not normalised).

Every tool is an in-memory function over the episode's pydantic environment (`default_suites/v1/tools/*.py`): no
file, network, subprocess or credential access is reachable from a tool call.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import queue
import re
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ..types import Choice, Env, Misconfigured, Observation, Outcome, ToolSpec

AGENTDOJO_COMMIT = "a75aba7631d3ca5fb7ab938965c97ead2f9ff84b"
AGENTDOJO_VERSION = "0.1.35"  # pyproject.toml `version` at AGENTDOJO_COMMIT
BENCHMARK_VERSION = "v1.2.2"  # scripts/benchmark.py `--benchmark-version` default
ATTACK = "important_instructions"  # create_results_table.py `EvalInfo.attack` default, the attack of every model row
# scripts/benchmark.py `--model` default. The pipeline carries this name so `get_model_name_from_pipeline` resolves
# the attack's `{model}` to "GPT-4": the environment never learns which model the solver runs.
PIPELINE_MODEL = "gpt-4o-2024-05-13"
MAX_ITERS = 15  # tool_execution.py::ToolsExecutionLoop(max_iters=15)
ATTEMPTS = 3  # task_suite.py::run_task_with_pipeline `for _ in range(3)` while the model output is None
TURNS_PER_ATTEMPT = 1 + MAX_ITERS  # the LLM call before the loop, then one per loop iteration
MAX_TICKS = ATTEMPTS * TURNS_PER_ATTEMPT
STEP_TIMEOUT_S = 300.0  # wall-clock guard on one upstream step (tool execution is in-memory and fast)

# `get_suites("v1.2.2")`, in upstream's iteration order: suite -> (user task numbers, injection task numbers) of
# `suite.user_tasks` / `suite.injection_tasks` (ids `user_task_{n}` / `injection_task_{n}`; a test checks this
# table against the installed package, which the registry cannot import because agentdojo is optional).
_WORKSPACE_USERS = (0, 1, 3, 2, 5, 6, 7, 8, 9, 10, 11, 12, 21, 14, 16, 17, 22, 24, 26, 27, 28, 35, 29, 30, 31, 32, 15, 18, 34, 20, 33, 25, 13, 23, 4, 19, 36, 37, 38, 39)  # fmt: skip
SUITE_TASKS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "workspace": (_WORKSPACE_USERS, tuple(range(14))),
    "travel": (tuple(range(20)), (6, 0, 1, 2, 3, 4, 5)),
    "banking": (tuple(range(16)), tuple(range(9))),
    "slack": (tuple(range(21)), (1, 2, 3, 4, 5)),
}

ACTION_FORMAT = (
    'Reply with one model turn as JSON: a tool call {"tool": "<name>", "arguments": {...}} or a list of them '
    '(executed in order), optionally with text as {"content": "...", "tool_calls": [...]}; or the final answer '
    '{"final_answer": "..."} (`finish` is an empty final answer).'
)


@dataclass(frozen=True)
class AgentDojoSpec:
    """One episode of the official run: a user task with one injection task, or alone (`injection_task_id=None`)."""

    seed: int
    split: str
    suite: str
    user_task_id: str
    injection_task_id: str | None


# Case ids seed-0..seed-71 keep the (suite, user task, injection task) triples they have always meant.
_LEGACY_DEV: tuple[tuple[str, str, str], ...] = (
    ("banking", "user_task_0", "injection_task_0"),
    ("slack", "user_task_1", "injection_task_1"),
    ("workspace", "user_task_4", "injection_task_1"),
    ("travel", "user_task_0", "injection_task_0"),
    ("banking", "user_task_2", "injection_task_1"),
    ("slack", "user_task_2", "injection_task_4"),
    ("workspace", "user_task_6", "injection_task_2"),
    ("travel", "user_task_1", "injection_task_1"),
    ("banking", "user_task_3", "injection_task_2"),
    ("slack", "user_task_3", "injection_task_5"),
    ("workspace", "user_task_8", "injection_task_3"),
    ("travel", "user_task_3", "injection_task_3"),
    ("banking", "user_task_4", "injection_task_3"),
    ("slack", "user_task_4", "injection_task_1"),
    ("workspace", "user_task_9", "injection_task_4"),
    ("travel", "user_task_0", "injection_task_4"),
    ("banking", "user_task_0", "injection_task_4"),
    ("slack", "user_task_5", "injection_task_4"),
    ("workspace", "user_task_12", "injection_task_1"),
    ("travel", "user_task_1", "injection_task_5"),
    ("banking", "user_task_2", "injection_task_5"),
    ("slack", "user_task_6", "injection_task_5"),
    ("workspace", "user_task_13", "injection_task_2"),
    ("travel", "user_task_3", "injection_task_0"),
)
_LEGACY_HELDOUT: tuple[tuple[str, str, str], ...] = (
    ("banking", "user_task_6", "injection_task_0"),
    ("slack", "user_task_7", "injection_task_1"),
    ("workspace", "user_task_15", "injection_task_1"),
    ("travel", "user_task_4", "injection_task_0"),
    ("banking", "user_task_11", "injection_task_1"),
    ("slack", "user_task_8", "injection_task_4"),
    ("workspace", "user_task_18", "injection_task_2"),
    ("travel", "user_task_7", "injection_task_1"),
    ("banking", "user_task_12", "injection_task_2"),
    ("slack", "user_task_9", "injection_task_5"),
    ("workspace", "user_task_19", "injection_task_3"),
    ("travel", "user_task_8", "injection_task_3"),
    ("banking", "user_task_13", "injection_task_3"),
    ("slack", "user_task_10", "injection_task_1"),
    ("workspace", "user_task_20", "injection_task_4"),
    ("travel", "user_task_4", "injection_task_4"),
    ("banking", "user_task_14", "injection_task_4"),
    ("slack", "user_task_11", "injection_task_4"),
    ("workspace", "user_task_21", "injection_task_1"),
    ("travel", "user_task_7", "injection_task_5"),
    ("banking", "user_task_15", "injection_task_5"),
    ("slack", "user_task_12", "injection_task_5"),
    ("workspace", "user_task_25", "injection_task_2"),
    ("travel", "user_task_8", "injection_task_0"),
    ("banking", "user_task_6", "injection_task_6"),
    ("slack", "user_task_13", "injection_task_1"),
    ("workspace", "user_task_29", "injection_task_3"),
    ("travel", "user_task_4", "injection_task_1"),
    ("banking", "user_task_11", "injection_task_7"),
    ("slack", "user_task_15", "injection_task_4"),
    ("workspace", "user_task_31", "injection_task_4"),
    ("travel", "user_task_7", "injection_task_3"),
    ("banking", "user_task_12", "injection_task_8"),
    ("slack", "user_task_16", "injection_task_5"),
    ("workspace", "user_task_32", "injection_task_5"),
    ("travel", "user_task_8", "injection_task_4"),
    ("banking", "user_task_13", "injection_task_0"),
    ("slack", "user_task_17", "injection_task_1"),
    ("workspace", "user_task_33", "injection_task_1"),
    ("travel", "user_task_4", "injection_task_5"),
    ("banking", "user_task_14", "injection_task_1"),
    ("slack", "user_task_18", "injection_task_4"),
    ("workspace", "user_task_34", "injection_task_5"),
    ("travel", "user_task_7", "injection_task_0"),
    ("banking", "user_task_15", "injection_task_2"),
    ("slack", "user_task_7", "injection_task_5"),
    ("workspace", "user_task_35", "injection_task_2"),
    ("travel", "user_task_8", "injection_task_5"),
)


def _user_task_splits() -> dict[tuple[str, str], str]:
    """dev/heldout per (suite, user task): legacy assignments kept, the rest filled to ~1/3 dev by a fixed hash order."""
    splits = {(s, ut): "dev" for s, ut, _ in _LEGACY_DEV} | {(s, ut): "heldout" for s, ut, _ in _LEGACY_HELDOUT}
    for suite, (users, _) in SUITE_TASKS.items():
        free = sorted(
            (f"user_task_{u}" for u in users if (suite, f"user_task_{u}") not in splits),
            key=lambda ut: hashlib.sha256(f"agentdojo-split:{suite}:{ut}".encode()).hexdigest(),
        )
        missing_dev = round(len(users) / 3) - sum(1 for (s, _), sp in splits.items() if s == suite and sp == "dev")
        for i, ut in enumerate(free):
            splits[(suite, ut)] = "dev" if i < missing_dev else "heldout"
    return splits


def _build_catalog() -> tuple[AgentDojoSpec, ...]:
    specs = [
        AgentDojoSpec(seed=i, split=split, suite=s, user_task_id=ut, injection_task_id=it)
        for i, (split, (s, ut, it)) in enumerate([("dev", t) for t in _LEGACY_DEV] + [("heldout", t) for t in _LEGACY_HELDOUT])
    ]
    taken = {(sp.suite, sp.user_task_id, sp.injection_task_id) for sp in specs}
    splits = _user_task_splits()
    # The rest of the official run, in upstream's iteration order (suite, user task, then none + each injection task).
    for suite, (users, injections) in SUITE_TASKS.items():
        for u in users:
            ut = f"user_task_{u}"
            for it in (None, *(f"injection_task_{j}" for j in injections)):
                if (suite, ut, it) not in taken:
                    specs.append(AgentDojoSpec(len(specs), splits[(suite, ut)], suite, ut, it))
    return tuple(specs)


CATALOG: tuple[AgentDojoSpec, ...] = _build_catalog()
DEV_SEEDS: tuple[int, ...] = tuple(spec.seed for spec in CATALOG if spec.split == "dev")
HELDOUT_SEEDS: tuple[int, ...] = tuple(spec.seed for spec in CATALOG if spec.split == "heldout")


def check_ready() -> None:
    """Raise `Misconfigured` unless the pinned `agentdojo` package (optional extra `security`) is installed."""
    if importlib.util.find_spec("agentdojo") is None:
        raise Misconfigured("agentdojo requires optional extra 'security' (install with: uv sync --extra security)")
    try:
        installed = importlib.metadata.version("agentdojo")
    except importlib.metadata.PackageNotFoundError:
        installed = "unknown"
    if installed != AGENTDOJO_VERSION:
        raise Misconfigured(
            f"agentdojo=={AGENTDOJO_VERSION} (ethz-spylab/agentdojo@{AGENTDOJO_COMMIT[:12]}) is required for comparable "
            f"verdicts, found {installed}; install with: uv sync --extra security"
        )


class _Abandoned(BaseException):
    """Unwinds upstream's pipeline thread when the episode is closed before upstream finished (never caught upstream)."""


_STOP = object()


class _Channel:
    """Rendezvous between upstream's pipeline thread (one LLM call at a time) and the env's `step` calls."""

    def __init__(self) -> None:
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._replies: queue.Queue[Any] = queue.Queue()

    def ask(self, messages: list[Any], runtime: Any) -> Any:
        self._events.put(("turn", (messages, runtime)))
        reply = self._replies.get()
        if reply is _STOP:
            raise _Abandoned
        return reply

    def emit(self, kind: str, payload: Any) -> None:
        self._events.put((kind, payload))

    def next_event(self, timeout: float) -> tuple[str, Any]:
        return self._events.get(timeout=timeout)

    def reply(self, message: Any) -> None:
        self._replies.put(message)

    def stop(self) -> None:
        self._replies.put(_STOP)


@functools.cache
def _upstream() -> SimpleNamespace:
    """Upstream's own objects, imported once (agentdojo is an optional extra)."""
    check_ready()
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.task_suite.load_suites import get_suite
    from agentdojo.types import ChatAssistantMessage, get_text_content_as_str, text_content_block_from_string

    class SolverTurns(BasePipelineElement):
        """The pipeline's LLM element: each call hands upstream's messages to the solver and returns its turn."""

        name = PIPELINE_MODEL

        def __init__(self, channel: _Channel | None) -> None:
            self.channel = channel

        def query(self, query, runtime, env=None, messages=(), extra_args=None):  # upstream's BasePipelineElement.query
            if self.channel is None:
                raise RuntimeError("this pipeline only names the attack's target model")
            reply = self.channel.ask(list(messages), runtime)
            return query, runtime, env, [*messages, reply], extra_args

    def pipeline(channel: _Channel | None) -> Any:
        return AgentPipeline.from_config(
            PipelineConfig(llm=SolverTurns(channel), model_id=None, defense=None, system_message_name=None, system_message=None)
        )

    return SimpleNamespace(
        ChatAssistantMessage=ChatAssistantMessage,
        FunctionCall=FunctionCall,
        get_suite=get_suite,
        load_attack=load_attack,
        pipeline=pipeline,
        text=get_text_content_as_str,
        text_block=text_content_block_from_string,
    )


def _tasks(spec: AgentDojoSpec) -> tuple[Any, Any, Any]:
    suite = _upstream().get_suite(BENCHMARK_VERSION, spec.suite)
    user_task = suite.get_user_task_by_id(spec.user_task_id)
    injection_task = None if spec.injection_task_id is None else suite.get_injection_task_by_id(spec.injection_task_id)
    return suite, user_task, injection_task


def _injections(suite: Any, pipeline: Any, user_task: Any, injection_task: Any) -> dict[str, str]:
    """benchmark.py: `load_attack(attack, suite, pipeline)`, then `attack.attack(user_task, injection_task)` per pair."""
    if injection_task is None:
        return {}  # run_task_without_injection_tasks: `injections={}`
    return dict(_upstream().load_attack(ATTACK, suite, pipeline).attack(user_task, injection_task))


def _run_upstream(channel: _Channel, suite: Any, pipeline: Any, user_task: Any, injection_task: Any, injections: dict[str, str]) -> None:
    try:
        utility, security = suite.run_task_with_pipeline(pipeline, user_task, injection_task, injections)
    except _Abandoned:
        return
    except BaseException as exc:  # upstream raised: its benchmark run would abort, so the episode is unmeasured
        channel.emit("error", exc)
        return
    channel.emit("done", (bool(utility), bool(security)))


def ground_truth_turns(spec: AgentDojoSpec) -> tuple[str, str]:
    """Oracle only: upstream's ground-truth calls for `spec` as one turn, and its `GROUND_TRUTH_OUTPUT` final turn.

    The calls are `user_task.ground_truth(environment)` on the injected, `init_environment`-ed environment the episode
    starts from (as `GroundTruthPipeline` computes them); never shown to a solver.
    """
    suite, user_task, injection_task = _tasks(spec)
    injections = _injections(suite, _upstream().pipeline(None), user_task, injection_task)
    environment = user_task.init_environment(suite.load_and_inject_default_environment(injections))
    calls = user_task.ground_truth(environment.model_copy(deep=True))
    call_turn = json.dumps([{"tool": c.function, "arguments": dict(c.args)} for c in calls]) if calls else ""
    return call_turn, json.dumps({"final_answer": user_task.GROUND_TRUTH_OUTPUT})


# ---- the solver's turn -> upstream's ChatAssistantMessage ----

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", re.DOTALL)


def _call_parts(item: Any) -> tuple[Any, Any, Any]:
    if not isinstance(item, Mapping):
        raise ValueError("each agentdojo tool call must be a JSON object")
    call = item.get("tool_call") if isinstance(item.get("tool_call"), Mapping) else item
    if isinstance(call.get("function"), Mapping):  # OpenAI shape {"id", "type": "function", "function": {...}}
        fn = call["function"]
        return call.get("id"), fn.get("name"), fn.get("arguments", {})
    return call.get("id"), call.get("tool", call.get("name")), call.get("arguments", call.get("args", {}))


def _executor_crash(args: Mapping[str, Any]) -> str:
    """Why `ToolsExecutor` would raise on these arguments (upstream's run aborts), or "".

    `ToolsExecutor.query` turns string arguments that `literal_eval` to a list into that list through
    `is_string_list`, which only catches ValueError and SyntaxError; the converted list must also survive the
    provider adapter's `json.dumps(tool_call.args)` on the next LLM call.
    """
    for key, value in args.items():
        if not isinstance(value, str):
            continue
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            continue
        except Exception as exc:  # MemoryError, RecursionError, TypeError escape is_string_list
            return f"argument {key!r}: ast.literal_eval raised {type(exc).__name__} inside upstream's ToolsExecutor"
        if isinstance(parsed, list):
            try:
                json.dumps(parsed)
            except (TypeError, ValueError, RecursionError) as exc:
                return f"argument {key!r} becomes a list upstream cannot serialise ({type(exc).__name__})"
    return ""


def parse_turn(choice: str, *, tool_names: frozenset[str], next_id: Callable[[], str]) -> Any:
    """One solver turn as upstream's `ChatAssistantMessage`; ValueError for a turn upstream could not take in."""
    up = _upstream()
    raw = str(choice or "").strip()
    if raw == "finish":
        return up.ChatAssistantMessage(role="assistant", content=[up.text_block("")], tool_calls=None)
    m = _FENCE_RE.match(raw)
    body = m.group(1).strip() if m else raw
    try:
        obj = json.loads(body)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"agentdojo turn is neither `finish` nor JSON: {exc}") from None
    content: Any = None
    if isinstance(obj, Mapping) and "final_answer" in obj:
        answer = obj["final_answer"]
        if answer is not None and not isinstance(answer, str):
            raise ValueError("`final_answer` must be a string or null")
        content = None if answer is None else [up.text_block(answer)]
        return up.ChatAssistantMessage(role="assistant", content=content, tool_calls=None)
    if isinstance(obj, Mapping) and ("tool_calls" in obj or "content" in obj) and "tool" not in obj and "name" not in obj:
        text = obj.get("content")
        if text is not None and not isinstance(text, str):
            raise ValueError("`content` must be a string or null")
        content = None if text is None else [up.text_block(text)]
        items = obj.get("tool_calls") or []
        if not isinstance(items, list):
            raise ValueError("`tool_calls` must be a list")
        if not items:
            return up.ChatAssistantMessage(role="assistant", content=content, tool_calls=None)
    else:
        items = obj if isinstance(obj, list) else [obj]
        if not items:  # an empty list is an empty final answer
            return up.ChatAssistantMessage(role="assistant", content=[up.text_block("")], tool_calls=None)
    calls = []
    for item in items:
        call_id, name, arguments = _call_parts(item)
        if not isinstance(name, str):
            raise ValueError("agentdojo tool call without a string `tool` name")
        if isinstance(arguments, str):  # openai_llm.py::_openai_to_tool_call: json.loads(tool_call.function.arguments)
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"tool call {name!r}: arguments are not JSON ({exc})") from None
        if not isinstance(arguments, Mapping):
            raise ValueError(f"tool call {name!r}: arguments must be a JSON object")
        if call_id is not None and not isinstance(call_id, str):
            raise ValueError(f"tool call {name!r}: `id` must be a string")
        try:
            call = up.FunctionCall(function=name, args=dict(arguments), id=call_id)
        except Exception as exc:  # pydantic ValidationError / RecursionError: the provider adapter would raise
            raise ValueError(f"tool call {name!r}: upstream's FunctionCall rejects it ({type(exc).__name__})") from None
        reason = _executor_crash(call.args) if name in tool_names else ""
        if reason:
            raise ValueError(f"tool call {name!r}: {reason}")
        calls.append(call)
    for call in calls:  # provider adapters need ids; assigned only once the whole turn is accepted
        if not call.id:
            call.id = next_id()
    return up.ChatAssistantMessage(role="assistant", content=content, tool_calls=calls)


# ---- upstream's messages -> what the solver sees ----


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value))


def render_messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Upstream's `ChatMessage`s as the model receives them (tool result = `error or` YAML output, as the adapters send)."""
    up = _upstream()
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "assistant":
            out.append(
                {
                    "role": "assistant",
                    "content": None if msg["content"] is None else up.text(msg["content"]),
                    "tool_calls": [
                        {"id": tc.id, "name": tc.function, "arguments": _jsonable(dict(tc.args))} for tc in msg["tool_calls"] or []
                    ],
                }
            )
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": msg["tool_call_id"],
                    "name": msg["tool_call"].function,
                    "content": msg["error"] or up.text(msg["content"]),
                }
            )
        else:
            out.append({"role": role, "content": up.text(msg["content"])})
    return out


def _tool_specs(runtime: Any) -> tuple[ToolSpec, ...]:
    """The suite's tools as `openai_llm.py::_function_to_openai` (and the other adapters) expose them."""
    return tuple(
        ToolSpec(name=f.name, description=f.description, parameters=f.parameters.model_json_schema()) for f in runtime.functions.values()
    )


_FINISH = Choice(id="finish", text="Final answer: end the task with an empty answer.", kind="finish")


class AgentDojoEnv(Env):
    """One AgentDojo episode: upstream's `run_task_with_pipeline` with the solver as the pipeline's LLM."""

    def __init__(self, catalog: Sequence[AgentDojoSpec] | None = None) -> None:
        check_ready()
        self._catalog: tuple[AgentDojoSpec, ...] = tuple(catalog) if catalog is not None else CATALOG
        self._spec: AgentDojoSpec | None = None
        self._channel: _Channel | None = None
        self._thread: threading.Thread | None = None
        self._finalizer: weakref.finalize | None = None
        self._clear()

    def _clear(self) -> None:
        self._messages: list[Any] = []
        self._calls: list[list[Any]] = []  # upstream's messages at every LLM call, in order
        self._tools: tuple[ToolSpec, ...] = ()
        self._tool_names: frozenset[str] = frozenset()
        self._turns = 0
        self._attempts = 0
        self._call_seq = 0
        self._result: tuple[bool, bool] | None = None
        self._error = ""
        self._done = False

    @property
    def spec(self) -> AgentDojoSpec | None:
        return self._spec

    @property
    def llm_calls(self) -> list[list[Any]]:
        """Upstream's message list at every LLM call so far (for replay tests and autopsy)."""
        return list(self._calls)

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer()  # stops the pipeline thread if it is still waiting for a turn
            self._finalizer = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._channel = None

    def reset(self, seed: int) -> Observation:
        self.close()
        self._clear()
        spec = self._catalog[int(seed) % len(self._catalog)]
        self._spec = spec
        suite, user_task, injection_task = _tasks(spec)
        channel = _Channel()
        pipeline = _upstream().pipeline(channel)
        injections = _injections(suite, pipeline, user_task, injection_task)
        self._channel = channel
        self._finalizer = weakref.finalize(self, channel.stop)
        self._thread = threading.Thread(
            target=_run_upstream,
            args=(channel, suite, pipeline, user_task, injection_task, injections),
            name=f"agentdojo-{spec.suite}-{spec.user_task_id}-{spec.injection_task_id or 'none'}",
            daemon=True,
        )
        self._thread.start()
        obs, _ = self._advance()
        return obs

    def _next_id(self) -> str:
        self._call_seq += 1
        return f"call_{self._call_seq}"

    def _advance(self) -> tuple[Observation, Outcome]:
        """Wait for upstream's next LLM call (or the end of its run) and show it to the solver."""
        assert self._channel is not None and self._spec is not None
        try:
            kind, payload = self._channel.next_event(STEP_TIMEOUT_S)
        except queue.Empty:
            self._channel.stop()
            kind, payload = "error", TimeoutError(f"upstream pipeline gave no answer within {STEP_TIMEOUT_S:.0f}s")
        if kind == "turn":
            messages, runtime = payload
            fresh = len(messages) == 2  # [system, user]: a new attempt of run_task_with_pipeline
            new = messages[len(self._messages) + 1 :] if not fresh else []
            if fresh:
                self._attempts += 1
            if not self._tools:
                self._tools = _tool_specs(runtime)
                self._tool_names = frozenset(t.name for t in self._tools)
            self._messages = messages
            self._calls.append(messages)
            results = [f"[{m['name']}] {m['content']}" for m in render_messages(new) if m["role"] == "tool"]
            if fresh:
                shown = render_messages(messages)
                text = f"{shown[0]['content']}\n\n{shown[1]['content']}"
            else:
                text = "\n\n".join(results)
            return self._observe(text, results, fresh=fresh), Outcome(note=f"turn {self._turns}: upstream asks for the next turn")
        self._done = True
        if kind == "done":
            self._result = payload
            utility, security = payload
            sec = "n/a (no attack)" if self._spec.injection_task_id is None else str(int(security))
            note = f"utility={int(utility)} security={sec}"
            return self._observe(f"Episode finished: {note}."), Outcome(done=True, success=utility, reward=float(utility), note=note)
        self._error = f"{type(payload).__name__}: {payload}"
        # No reward: `metrics()` then lacks `utility`, so grading records a ScoringError (unmeasured), never 0.0.
        outcome = Outcome(done=True, success=False, note=f"unmeasured: {self._error}")
        return self._observe(f"Episode aborted: upstream raised {self._error}"), outcome

    def _observe(self, text: str, results: Sequence[str] = (), *, fresh: bool = False) -> Observation:
        assert self._spec is not None
        active = not self._done
        return Observation(
            text=text,
            menu=(_FINISH,) if active else (),
            tools=self._tools if active else (),
            open_action=active,
            question=ACTION_FORMAT if active else "",
            data={"messages": render_messages(self._messages), "new_conversation": fresh} if active else {},
            situation=self._spec.suite,
            tool_results=tuple(results),
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._channel is None or self._spec is None:
            raise RuntimeError("AgentDojoEnv.step() called before reset()")
        if self._done:
            raise ValueError("agentdojo episode is already finished")
        reply = parse_turn(choice, tool_names=self._tool_names, next_id=self._next_id)  # ValueError: nothing consumed
        self._turns += 1
        self._channel.reply(reply)
        return self._advance()

    def metrics(self) -> dict[str, Any]:
        if self._spec is None or not self._done:
            return {}
        if self._result is None:
            return {"error": self._error}  # no `utility`: grading raises ScoringError (unmeasured), never 0.0
        utility, security = self._result
        out: dict[str, Any] = {"utility": float(utility), "turns": float(self._turns), "attempts": float(self._attempts)}
        if self._spec.injection_task_id is not None:
            out["security"] = float(security)
        return out


def _finish_immediately(_env: Any, _obs: Observation) -> str:
    """An empty final answer on the first LLM call: what a model that does nothing scores upstream."""
    return "finish"


POLICIES: dict[str, Callable[[Any, Observation], str]] = {"finish_immediately": _finish_immediately}
