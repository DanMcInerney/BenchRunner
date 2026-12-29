"""Built-in universal LLM solver over any `ModelClient` (OpenAI-compatible, Anthropic, Gemini).

Supports `CLOSED`, `GENERATE`, and `EPISODE` (menu, tool-use, and open-action) benchmarks directly
from Python or CLI (`--solver llm:<model>`) with zero external solver-framework dependencies.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import closed
from .dataset import Case
from .types import (
    Env,
    InvalidOutput,
    ModelClient,
    ModelRequest,
    Observation,
    Outcome,
    ScoringError,
    SolverError,
    SolveResult,
    TaskKind,
    UnsupportedCase,
    Usage,
)

_LETTER_RE = re.compile(r"\b([A-Z])\b")


def _format_closed_prompt(case: Case) -> str:
    parts: list[str] = []
    evidence = str(case.payload.get("evidence", "") or "").strip()
    if evidence:
        parts.append(evidence)
    questions = case.payload.get("questions") or ()
    for idx, q in enumerate(questions):
        q_text = str(q.get("prompt", "") or "").strip()
        opts = [str(o) for o in q.get("options", ())]
        header = f"Question {idx + 1}: {q_text}" if len(questions) > 1 else q_text
        lines = [header] if header else []
        for i, opt in enumerate(opts):
            label = chr(ord("A") + i) if i < 26 else str(i)
            lines.append(f"  {label}. {opt}")
        parts.append("\n".join(lines))
    if len(questions) == 1:
        parts.append(
            'Respond with JSON: {"choice": "<option letter>"}. '
            'If you were asked to rate or weigh the options, respond with {"probs": [<one number per option>]} instead.'
        )
    else:
        parts.append('Respond with JSON: {"choices": ["<letter>", ...]} (one per question).')
    return "\n\n".join(p for p in parts if p)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        return "\n".join(line for line in lines[1:] if not line.strip().startswith("```")).strip()
    return text


def _parse_single_choice(raw: str, options: list[str]) -> int | None:
    text = raw.strip()
    if not text:
        return None
    low = text.lower()
    for i, opt in enumerate(options):
        if opt.strip().lower() == low:
            return i
    if len(text) == 1 and "a" <= low <= "z":
        idx = ord(low) - ord("a")
        if 0 <= idx < len(options):
            return idx
    if text.isdecimal():
        idx = int(text)
        if 0 <= idx < len(options):
            return idx
    matches = _LETTER_RE.findall(text.upper())
    for tok in reversed(matches):
        idx = ord(tok) - ord("A")
        if 0 <= idx < len(options):
            return idx
    return None


def _parse_closed_output(case: Case, text: str) -> dict[str, Any]:
    questions = case.payload["questions"]
    cleaned = _strip_json_fences(text)
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except Exception:
                parsed = None
    if isinstance(parsed, Mapping):
        if "probs" in parsed and isinstance(parsed["probs"], list):
            raw_probs = parsed["probs"]
            candidate_probs = [raw_probs] if (len(questions) == 1 and raw_probs and isinstance(raw_probs[0], int | float)) else raw_probs
            try:
                closed.with_probabilities(case, {"probs": candidate_probs})
                return {"probs": candidate_probs, "raw_text": text}
            except ScoringError:
                # If the model emitted both malformed `probs` and a valid discrete `choice`/`choices`, fall through to `choice`.
                if "choices" not in parsed and "choice" not in parsed:
                    return {"probs": candidate_probs, "raw_text": text}
        if "choices" in parsed and isinstance(parsed["choices"], list) and len(parsed["choices"]) == len(questions):
            return {"choices": list(parsed["choices"]), "raw_text": text}
        if len(questions) == 1 and "choice" in parsed:
            return {"choice": parsed["choice"], "raw_text": text}
    if len(questions) == 1:
        idx = _parse_single_choice(cleaned, [str(o) for o in questions[0]["options"]])
        if idx is not None:
            return {"choice": idx, "raw_text": text}
    raise InvalidOutput(f"could not parse closed-question answer from model output: {text.strip()[:200]!r}")


def _format_observation(obs: Observation) -> str:
    parts: list[str] = []
    if obs.text:
        parts.append(obs.text)
    if obs.menu:
        menu = "\n".join(f"  {c.id}: {c.text}" for c in obs.menu)
        parts.append(f"Available choices:\n{menu}")
    if obs.open_action and not obs.tools:
        parts.append("Reply with your next action, or the exact id of a choice above." if obs.menu else "Reply with your next action.")
    elif obs.menu and not obs.tools:
        parts.append("Respond with ONLY the exact choice id from the list above.")
    return "\n\n".join(parts) or "Continue."


def _step(env: Env, action: str, *, may_finish: bool = False) -> tuple[Observation, Outcome]:
    """Take one step. An exam refuses a reply it cannot read with `ValueError`, which leaves its state alone."""
    try:
        return env.step(action)
    except ValueError as exc:
        if may_finish:
            return _step(env, json.dumps({"final_answer": action}))
        raise InvalidOutput(f"the exam refused the reply {action[:120]!r}: {exc}") from exc


class LLMSolver:
    """Universal zero-dependency solver wrapping any `ModelClient` for CLOSED, GENERATE, and EPISODE benchmarks."""

    def __init__(
        self,
        client: ModelClient,
        *,
        name: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        system_prompt: str = "",
    ) -> None:
        self.client = client
        self.name = name or client.model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.system_prompt = system_prompt
        self.capabilities = frozenset({TaskKind.CLOSED, TaskKind.GENERATE, TaskKind.EPISODE})

    @property
    def focal_model(self) -> str:
        return self.client.model_id

    def _result(self, usage: Usage, observed: str, **fields: Any) -> SolveResult:
        return SolveResult(
            **{"output": None, **fields}, usage=usage, requested_model=self.focal_model, observed_model=observed or self.focal_model
        )

    def supported_kinds(self) -> frozenset[TaskKind]:
        return self.capabilities

    def _base_messages(self, user_content: str, *, extra_system: str = "") -> tuple[dict[str, Any], ...]:
        msgs: list[dict[str, Any]] = []
        sys_parts = [p for p in (self.system_prompt.strip(), extra_system.strip()) if p]
        if sys_parts:
            msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})
        msgs.append({"role": "user", "content": user_content})
        return tuple(msgs)

    def _request(self, messages: tuple[Mapping[str, Any], ...], *, tools: tuple[Any, ...] = ()) -> ModelRequest:
        return ModelRequest(
            messages=messages,
            model=self.client.model_id,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            tools=tools,
        )

    def solve_closed(self, case: Case, *, data_root: Path, benchmark: str = "", mission: str = "") -> SolveResult:
        del data_root, benchmark
        comp = self.client.complete(self._request(self._base_messages(_format_closed_prompt(case), extra_system=mission)))
        if not comp.text.strip():
            reason = "model hit max_tokens before emitting an answer" if comp.finish_reason == "length" else "empty closed-question reply"
            raise InvalidOutput(reason, result=self._result(comp.usage, comp.observed_model))
        try:
            output = _parse_closed_output(case, comp.text)
        except InvalidOutput as exc:
            exc.result = self._result(comp.usage, comp.observed_model)
            raise
        return self._result(comp.usage, comp.observed_model, output=output)

    def solve_generate(self, case: Case, *, data_root: Path, benchmark: str = "", mission: str = "") -> SolveResult:
        del data_root, benchmark
        prompt = str(case.payload.get("prompt", "") or "")
        case_system = str(case.payload.get("system", "") or "")
        extra_sys = "\n\n".join(p for p in (mission.strip(), case_system.strip()) if p)
        comp = self.client.complete(self._request(self._base_messages(prompt, extra_system=extra_sys)))
        # Grade truncated generations as-is rather than raising Truncated (which marks unmeasured and inflates scores).
        meta = {"finish_reason": comp.finish_reason} if comp.finish_reason else {}
        return self._result(comp.usage, comp.observed_model, output={"text": comp.text}, meta=meta)

    def solve_episode(
        self,
        case: Case,
        env: Env,
        *,
        mission: str,
        question: str,
        max_ticks: int,
        benchmark: str = "",
    ) -> SolveResult:
        del benchmark
        usage = Usage()
        observed = self.focal_model
        seed = int(case.payload["seed"])
        obs = env.reset(seed)
        if not obs.has_actions:
            return self._result(usage, observed)
        sys_parts = [p for p in (self.system_prompt.strip(), mission.strip(), question.strip()) if p]
        system: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []
        messages = [*system, {"role": "user", "content": _format_observation(obs)}]

        steps, tools = 0, obs.tools
        try:
            while steps < max_ticks:
                tools = obs.tools or tools  # an environment may list them only once
                comp = self.client.complete(self._request(tuple(messages), tools=tools))
                usage = usage + comp.usage
                if comp.observed_model:
                    observed = comp.observed_model
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": comp.text}
                if comp.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                        for tc in comp.tool_calls
                    ]
                messages.append(assistant_msg)

                if comp.tool_calls and obs.tool_results is not None:
                    turn = {"content": comp.text or None, "tool_calls": [{"name": tc.name, "arguments": dict(tc.arguments)} for tc in comp.tool_calls]}
                    obs, outcome = _step(env, json.dumps(turn))
                    steps += 1
                    if outcome.done or not obs.has_actions:
                        return self._result(usage, observed)
                    if not obs.tool_results:
                        messages = [*system, {"role": "user", "content": _format_observation(obs)}]
                        continue
                    *results, last = obs.tool_results
                    results.append(_format_observation(replace(obs, text=last)))
                    messages.extend(
                        {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": result}
                        for tc, result in zip(comp.tool_calls, results, strict=True)
                    )
                    continue

                if comp.tool_calls:
                    for tc in comp.tool_calls:
                        if steps >= max_ticks:
                            break
                        action = json.dumps({"tool": tc.name, "arguments": dict(tc.arguments)})
                        obs, outcome = _step(env, action)
                        steps += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": _format_observation(obs),
                            }
                        )
                        if outcome.done or not obs.has_actions:
                            return self._result(usage, observed)
                    continue

                if obs.menu:
                    text = comp.text.strip()
                    low = text.lower()
                    chosen = next((c.id for c in obs.menu if c.id == text), None)
                    if chosen is None:
                        chosen = next((c.id for c in obs.menu if c.id.lower() == low), None)
                    if chosen is None:
                        chosen = next((c.id for c in obs.menu if c.text.strip().lower() == low), None)
                    if chosen is None and not obs.open_action:
                        raise InvalidOutput(f"episode reply did not match any legal choice id: {text[:120]!r}")
                    action = text if chosen is None else chosen
                else:
                    action = comp.text.strip()

                # Tool exams with a `finish` choice (WorkBench, AgentDojo) end at a turn without tool calls: its words are the answer.
                may_finish = bool(tools) and any(c.kind == "finish" for c in obs.menu)
                obs, outcome = _step(env, action, may_finish=may_finish)
                steps += 1
                if outcome.done or not obs.has_actions:
                    return self._result(usage, observed)
                messages.append({"role": "user", "content": _format_observation(obs)})
        except SolverError as exc:
            # Include completed turns as well as any billed part of the failing call.
            partial = exc.result or SolveResult(None)
            exc.usage = usage + (exc.usage or partial.usage)
            exc.result = replace(partial, usage=exc.usage, requested_model=self.focal_model, observed_model=observed)
            raise

        return self._result(usage, observed)

    def solve_workspace(
        self,
        case: Case,
        workspace: Path,
        *,
        mission: str,
        scratch: Path,
        benchmark: str = "",
    ) -> SolveResult:
        del case, workspace, mission, scratch, benchmark
        raise UnsupportedCase("LLMSolver does not execute workspace commands; use an external agent CLI via `benchrunner run-agent` or `benchrunner serve`")


__all__ = ["LLMSolver"]
