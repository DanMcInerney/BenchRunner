"""Framework-free protocol types shared by benchmarks, simulators, sandboxes, runners, and solvers.

Closes every boundary type from day one:
- Four orthogonal `TaskKind` modalities (`CLOSED`, `GENERATE`, `EPISODE`, `WORKSPACE`)
- Three orthogonal outcome axes (`Status`, `ScoringStatus`, `CleanupStatus`) + `Termination` + `LimitStop`
- `ProvenanceClass` and `UpstreamPin` recording scorer provenance and reviewed revisions
- Typed `ModelRequest` -> `ModelCompletion` capturing requested vs observed model IDs natively
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator


class TaskKind(StrEnum):
    """Four orthogonal execution modalities covering modern static, generative, interactive, and sandboxed benchmarks."""

    CLOSED = "closed"
    """Fixed-menu probabilities over discrete options (MC, binary forecast, threshold sweep)."""
    GENERATE = "generate"
    """Single-turn prompt (+ attachments) -> free-form text, code, SQL, or structured output."""
    EPISODE = "episode"
    """Multi-step interactive environment (`Env.reset` / `Env.step`) with discrete menus or tool/text actions."""
    WORKSPACE = "workspace"
    """Isolated per-attempt filesystem/git/container sandbox mutated by an autonomous agent and graded by verifier."""


class Usage(BaseModel):
    """Generic resource accounting across one trial, one model call, or a whole run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requests: NonNegativeInt = 0
    questions: NonNegativeInt = 0
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cache_hits: NonNegativeInt = 0
    cost_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            requests=self.requests + other.requests,
            questions=self.questions + other.questions,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_hits=self.cache_hits + other.cache_hits,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class Status(StrEnum):
    """Axis 1 — Execution status of one trial attempt."""

    ANSWERED = "answered"
    """Trial executed to completion and produced an output for grading."""
    DECLINED = "declined"
    """Solver explicitly refused. Counts as a final attempt."""
    INVALID = "invalid"
    """Solver produced unparseable or schema-invalid output."""
    UNSUPPORTED = "unsupported"
    """Solver cannot accept this trial (width, context, modality, or capability mismatch)."""
    UNPLAYABLE = "unplayable"
    """The pinned host cannot run this case. Settled on this host and unmeasured."""
    TRUNCATED = "truncated"
    """Stopped by a harness-owned limit (timeout/wall/cancel); NEVER scored as 0.0."""
    UNANSWERED = "unanswered"
    """Transient infra/network failure or interruption; eligible for retry/resume."""


GRADABLE = frozenset({Status.ANSWERED, Status.DECLINED, Status.INVALID, Status.UNSUPPORTED})
"""Completed solver attempts. An unavailable host never earns a solver penalty."""

FINAL = GRADABLE | {Status.UNPLAYABLE}
"""Statuses that settle a trial for scheduling and resume on the frozen host configuration."""


class ScoringStatus(StrEnum):
    """Axis 2 — Whether grading succeeded independently of execution."""

    OK = "ok"
    NONE = "none"
    ERROR = "error"


class CleanupStatus(StrEnum):
    """Axis 3 — Whether attempt processes, containers, and roots were cleanly reaped."""

    OK = "ok"
    FAILED = "failed"


class Termination(StrEnum):
    """Closed reason why a trial stopped. Never silently coerce `UNKNOWN` or `HARNESS_LIMIT` into 0.0."""

    AGENT_STOP = "agent_stop"
    USER_STOP = "user_stop"
    MAX_STEPS = "max_steps"
    TIMEOUT = "timeout"
    TOO_MANY_ERRORS = "too_many_errors"
    CONTEXT_EXCEEDED = "context_exceeded"
    PARSE_FAILURE = "parse_failure"
    INFRA_ERROR = "infra_error"
    HARNESS_LIMIT = "harness_limit"
    UNKNOWN = "unknown"


class LimitStop(BaseModel):
    """Structured attribution for a trial stopped by a limit; only `benchmark`-owned limits may count as failure."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    name: str
    owner: Literal["benchmark", "harness"]
    provenance: Literal["upstream", "user", "harness-default"] = "upstream"
    limit_value: float | int | None = None
    observed_value: float | int | None = None


class ProvenanceClass(StrEnum):
    """Closed score-provenance taxonomy enforcing upstream scoring authority."""

    UPSTREAM_CALLED = "upstream_called"
    """Live upstream Python/CLI scorer invoked directly."""
    UPSTREAM_SCALAR = "upstream_scalar"
    """Upstream verifier scalar artifact read directly."""
    UPSTREAM_CHECKS = "upstream_checks"
    """Upstream per-test check artifact (`ctrf`/`junit`/`jsonl-asserts`) aggregated per upstream formula."""
    UPSTREAM_DERIVED = "upstream_derived"
    """Exact transcription pinned to `UpstreamPin.reviewed_at == UpstreamPin.commit`."""
    USER_JUDGE = "user_judge"
    """Bound judge role evaluating upstream rubric/prompt."""
    HARNESS_DERIVED = "harness_derived"
    """Custom harness metric; forbidden as primary metric on upstream benchmarks."""
    UNSCORED = "unscored"
    """No valid score was produced (`score is None`)."""


class UpstreamPin(BaseModel):
    """Pinned upstream provenance for a benchmark's code, dataset, scorer, and official judge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provenance: ProvenanceClass
    repo: str = ""
    commit: str = ""
    dataset_revision: str = ""
    image_digest: str = ""
    scorer_symbol: str = ""
    reviewed_at: str = ""
    """Required literal match to `commit` whenever `provenance == UPSTREAM_DERIVED`."""
    official_judge: str = ""
    """Citation of upstream's published judge model (never used as a silent fallback)."""
    upstream: bool = True

    @model_validator(mode="after")
    def _enforce_parity_rules(self) -> UpstreamPin:
        if self.upstream and self.provenance is ProvenanceClass.HARNESS_DERIVED:
            raise ValueError("upstream benchmarks may not use HARNESS_DERIVED as primary metric provenance")
        if self.provenance is ProvenanceClass.UPSTREAM_DERIVED and self.commit and self.reviewed_at != self.commit:
            raise ValueError(
                f"UPSTREAM_DERIVED scorer requires reviewed_at==commit ({self.reviewed_at!r} != {self.commit!r}); "
                "re-review the transcription after bumping the upstream commit pin"
            )
        return self


class ModelRole(BaseModel):
    """Declared auxiliary model role on a benchmark (e.g. `judge`, `counterparty`, `parser`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    grading: bool = False
    """True when this role affects scores/verdicts (triggers self-judging guard)."""
    official_model: str = ""
    """Upstream's cited model for this role, for comparability disclosures."""


class ToolSpec(BaseModel):
    """Minimal declarative tool descriptor for open-ended agent/tool-use benchmarks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str = ""
    parameters: dict[str, Any] = {}


class ToolCall(BaseModel):
    """Typed tool invocation emitted by a model or solver."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    arguments: dict[str, Any] = {}


MODEL_TIMEOUT_S = 600.0
"""How long one model request may take. A reply arrives whole, after all the model's thinking, which can take minutes."""


class ModelRequest(BaseModel):
    """Typed LLM request crossing `ModelClient` or `LoopbackProxy`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[dict[str, Any], ...]
    model: str = ""
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    stop: tuple[str, ...] = ()
    tools: tuple[ToolSpec, ...] = ()
    seed: int | None = None
    response_format: dict[str, Any] | None = None
    top_logprobs: int | None = None
    """Ask for each generated token's log-probability and its N most likely alternatives (OpenAI `logprobs`)."""
    role: str = "focal"


class TokenLogprob(BaseModel):
    """One generated token and the log-probabilities of its most likely alternatives (OpenAI `logprobs.content[i]`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    token: str
    logprob: float
    top: dict[str, float] = {}


class ModelCompletion(BaseModel):
    """Typed LLM reply preserving requested vs observed model IDs, tool calls, stop reason, and usage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    requested_model: str = ""
    observed_model: str = ""
    finish_reason: str = "stop"
    usage: Usage = Usage()
    latency_s: float = 0.0
    logprobs: tuple[TokenLogprob, ...] = ()
    """Per generated token, when the request set `top_logprobs` and the endpoint returned them; otherwise empty."""

    @property
    def model_downgraded(self) -> bool:
        return model_swapped(self.requested_model, self.observed_model)


class ModelClient(Protocol):
    """Minimal typed interface for any LLM endpoint (focal model, judge, user-sim, or parser)."""

    model_id: str

    def complete(self, request: ModelRequest) -> ModelCompletion: ...


_EFFORT_SUFFIXES: tuple[str, ...] = (":low", ":medium", ":high", ":xhigh", ":max")
_CLAUDE_CODE_ALIASES: Mapping[str, str] = {
    "sonnet": "claude-sonnet",
    "opus": "claude-opus",
    "haiku": "claude-haiku",
}


def normalize_model_id(model_id: str) -> str:
    """Strip routing prefixes (`openrouter:`, `claude-code:`, `anthropic/`, etc.) and effort suffixes."""
    raw = model_id.strip().lower()
    is_claude_code = raw == "claude-code" or raw.startswith(("claude-code:", "claude-code/"))
    if is_claude_code:
        raw = raw[len("claude-code") :].lstrip(":/")
    for suffix in _EFFORT_SUFFIXES:
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    if is_claude_code and not raw:
        return "claude-sonnet"
    for prefix in ("openrouter:", "vertex:", "bedrock:", "azure:", "openai:", "anthropic:", "google:", "agent:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    return _CLAUDE_CODE_ALIASES.get(raw, raw) if is_claude_code else raw


_RELEASE = re.compile(r"([-@:](\d+|v\d+|latest|preview|exp))*")
_ALIAS = re.compile(r"(-latest|:free|-v\d+:\d+)$")


def model_swapped(requested: str, observed: str) -> bool:
    """True when the provider served another model. A date or release name after the requested id is still that model."""
    asked, served = normalize_model_id(requested), normalize_model_id(observed)
    names = (asked, _ALIAS.sub("", asked))
    return bool(asked and served) and not any(served.startswith(name) and _RELEASE.fullmatch(served[len(name):]) for name in names)


class SolverError(RuntimeError):
    """Base class for solver-reported trial outcomes that map cleanly to `Status`."""

    status: Status | None = None
    limit_stop: LimitStop | None = None

    def __init__(self, message: str = "", *, result: SolveResult | None = None, usage: Usage | None = None):
        super().__init__(message)
        self.result = result
        self.usage = usage


class Declined(SolverError):
    """The solver refused the trial."""

    status = Status.DECLINED


class InvalidOutput(SolverError):
    """The solver returned malformed or unparseable output."""

    status = Status.INVALID


class UnsupportedCase(SolverError):
    """This solver cannot serve this case or modality."""

    status = Status.UNSUPPORTED


class Truncated(SolverError):
    """A harness-owned limit stopped the trial. Retain partial accounting without a grade."""

    status = Status.TRUNCATED

    def __init__(
        self, message: str = "", *, limit_stop: LimitStop | None = None,
        result: SolveResult | None = None, usage: Usage | None = None,
    ):
        super().__init__(message, result=result, usage=usage)
        self.limit_stop = limit_stop or LimitStop(name="wall_timeout", owner="harness", provenance="harness-default")


class Unavailable(SolverError):
    """Transient provider/transport error; safe to retry on resume."""

    status = Status.UNANSWERED


class Misconfigured(SolverError):
    """Missing credentials, invalid model id, or broken setup; abort the whole run."""


class ScoringError(RuntimeError):
    """Raised when grading fails; recorded as `ScoringStatus.ERROR` rather than `0.0`."""


@dataclass(frozen=True)
class Choice:
    """One legal action available at the current step of an interactive simulator."""

    id: str
    text: str
    data: Mapping[str, Any] = field(default_factory=dict)
    kind: str = ""
    cost: float = 0.0
    reversible: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "text": self.text}
        if self.data:
            out["data"] = dict(self.data)
        if self.kind:
            out["kind"] = self.kind
        if self.cost:
            out["cost"] = self.cost
        if not self.reversible:
            out["reversible"] = False
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Choice:
        return cls(
            id=str(raw["id"]),
            text=str(raw["text"]),
            data=dict(raw.get("data") or {}),
            kind=str(raw.get("kind", "")),
            cost=float(raw.get("cost", 0.0)),
            reversible=bool(raw.get("reversible", True)),
        )


@dataclass(frozen=True)
class Observation:
    """What an interactive environment hands to a solver at one step (menu, tools, and/or open text action)."""

    text: str = ""
    menu: tuple[Choice, ...] = ()
    tools: tuple[ToolSpec, ...] = ()
    question: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)
    situation: str = ""
    progress: float | None = None
    open_action: bool = False
    tool_results: tuple[str, ...] | None = None
    """Set by an exam that counts model turns, so one step is a whole turn: `{"content": str | None, "tool_calls": [{"name",
    "arguments"}, ...]}`. Holds each call's result from the last turn, in order. `()` after a turn with calls means the exam
    ran none and starts a new conversation with `text`. `None` means one tool call per step."""

    @property
    def has_actions(self) -> bool:
        return bool(self.menu or self.tools or self.open_action)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": self.text,
            "menu": [c.to_dict() for c in self.menu],
            "question": self.question,
            "data": dict(self.data),
            "situation": self.situation,
            "progress": self.progress,
        }
        if self.tools:
            out["tools"] = [t.model_dump() for t in self.tools]
        if self.open_action:
            out["open_action"] = True
        if self.tool_results is not None:
            out["tool_results"] = list(self.tool_results)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Observation:
        return cls(
            text=str(raw.get("text", "")),
            menu=tuple(Choice.from_dict(c) for c in raw.get("menu", ())),
            tools=tuple(ToolSpec.model_validate(t) for t in raw.get("tools", ())),
            question=str(raw.get("question", "")),
            data=dict(raw.get("data") or {}),
            situation=str(raw.get("situation", "")),
            progress=raw.get("progress"),
            open_action=bool(raw.get("open_action", False)),
            tool_results=tuple(raw["tool_results"]) if raw.get("tool_results") is not None else None,
        )


@dataclass(frozen=True)
class Outcome:
    """What happened after taking one action in an interactive environment."""

    done: bool = False
    success: bool | None = None
    reward: float | None = None
    progress: float | None = None
    note: str = ""
    best: str | None = None
    costs: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "done": self.done,
            "success": self.success,
            "reward": self.reward,
            "progress": self.progress,
            "note": self.note,
            "best": self.best,
            "costs": dict(self.costs),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Outcome:
        return cls(
            done=bool(raw.get("done", False)),
            success=raw.get("success"),
            reward=raw.get("reward"),
            progress=raw.get("progress"),
            note=str(raw.get("note", "")),
            best=raw.get("best"),
            costs=dict(raw.get("costs") or {}),
        )


class Env(Protocol):
    """Minimal interactive environment interface shared by all sequential benchmarks."""

    def reset(self, seed: int) -> Observation: ...
    def step(self, choice: str) -> tuple[Observation, Outcome]: ...


@dataclass(frozen=True)
class SolveResult:
    """What a solver returns for one trial: JSON-serializable output + telemetry + termination metadata."""

    output: Any
    usage: Usage = field(default_factory=Usage)
    exchanges: tuple[dict[str, Any], ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)
    termination: Termination = Termination.AGENT_STOP
    limit_stop: LimitStop | None = None
    cleanup_status: CleanupStatus = CleanupStatus.OK
    requested_model: str = ""
    observed_model: str = ""
    named_exception: str = ""
    """Populated when an inner/container harness swallowed an exception before grading (forbids scoring as 0.0)."""


class Solver(Protocol):
    """Framework-agnostic interface implemented by any system evaluated by BenchRunner."""

    name: str

    def solve_closed(self, case: Any, *, data_root: Path, benchmark: str = "", mission: str = "") -> SolveResult: ...

    def solve_generate(self, case: Any, *, data_root: Path, benchmark: str = "", mission: str = "") -> SolveResult: ...

    def solve_episode(
        self,
        case: Any,
        env: Env,
        *,
        mission: str,
        question: str,
        max_ticks: int,
        benchmark: str = "",
    ) -> SolveResult: ...

    def solve_workspace(
        self,
        case: Any,
        workspace: Path,
        *,
        mission: str,
        scratch: Path,
        benchmark: str = "",
    ) -> SolveResult: ...


@dataclass(frozen=True)
class FunctionSolver:
    """Construct a `Solver` from plain callables for any subset of the 4 benchmark modalities."""

    name: str
    closed_fn: Callable[..., SolveResult] | None = None
    generate_fn: Callable[..., SolveResult] | None = None
    episode_fn: Callable[..., SolveResult] | None = None
    workspace_fn: Callable[..., SolveResult] | None = None
    capabilities: frozenset[TaskKind] | None = None

    def supported_kinds(self) -> frozenset[TaskKind]:
        if self.capabilities is not None:
            return self.capabilities
        kinds: set[TaskKind] = set()
        if self.closed_fn is not None:
            kinds.add(TaskKind.CLOSED)
        if self.generate_fn is not None:
            kinds.add(TaskKind.GENERATE)
        if self.episode_fn is not None:
            kinds.add(TaskKind.EPISODE)
        if self.workspace_fn is not None:
            kinds.add(TaskKind.WORKSPACE)
        return frozenset(kinds)

    def solve_closed(self, case: Any, *, data_root: Path, benchmark: str = "", mission: str = "") -> SolveResult:
        del benchmark
        if self.closed_fn is None:
            raise UnsupportedCase(f"solver {self.name!r} does not implement closed-question trials")
        return self.closed_fn(case, data_root)

    def solve_generate(self, case: Any, *, data_root: Path, benchmark: str = "", mission: str = "") -> SolveResult:
        del benchmark
        if self.generate_fn is None:
            raise UnsupportedCase(f"solver {self.name!r} does not implement generative trials")
        return self.generate_fn(case, data_root)

    def solve_episode(
        self,
        case: Any,
        env: Env,
        *,
        mission: str,
        question: str,
        max_ticks: int,
        benchmark: str = "",
    ) -> SolveResult:
        del benchmark
        if self.episode_fn is None:
            raise UnsupportedCase(f"solver {self.name!r} does not implement episode trials")
        return self.episode_fn(case, env, mission, question, max_ticks)

    def solve_workspace(
        self,
        case: Any,
        workspace: Path,
        *,
        mission: str,
        scratch: Path,
        benchmark: str = "",
    ) -> SolveResult:
        del benchmark
        if self.workspace_fn is None:
            raise UnsupportedCase(f"solver {self.name!r} does not implement workspace trials")
        return self.workspace_fn(case, workspace, mission, scratch)


def supported_kinds_of(solver: Any) -> frozenset[TaskKind]:
    """Inspect which `TaskKind`s a solver supports without executing it."""
    if hasattr(solver, "supported_kinds") and callable(solver.supported_kinds):
        return frozenset(solver.supported_kinds())
    if hasattr(solver, "capabilities") and solver.capabilities is not None:
        return frozenset(TaskKind(k) for k in solver.capabilities)
    found: set[TaskKind] = set()
    for kind, method in (
        (TaskKind.CLOSED, "solve_closed"),
        (TaskKind.GENERATE, "solve_generate"),
        (TaskKind.EPISODE, "solve_episode"),
        (TaskKind.WORKSPACE, "solve_workspace"),
    ):
        if callable(getattr(solver, method, None)):
            found.add(kind)
    return frozenset(found)


def canonical_json(obj: Any) -> str:
    """Deterministic JSON rejecting NaN/Infinity for content-addressed identity hashes."""
    import json

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sequence_digest(parts: Sequence[str]) -> str:
    import hashlib

    h = hashlib.sha256()
    for part in parts:
        encoded = part.encode("utf-8")
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
    return h.hexdigest()
