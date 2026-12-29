"""Context-scoped auxiliary `ModelClient` runtime (`judge`, `counterparty`, `parser`) and multimodal clients."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.parse
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx

from .context import current_trial_context, using_trial_context
from .judge import RubricJudge, _JudgeCache
from .limits import SHARED_BACKOFF, ProviderLimit, retry_delay
from .resources import get_provider_limit, hash_api_key
from .sandbox import run_managed, scrub_secrets
from .types import (
    MODEL_TIMEOUT_S,
    Misconfigured,
    ModelClient,
    ModelCompletion,
    ModelRequest,
    ScoringError,
    TokenLogprob,
    ToolCall,
    Unavailable,
    Usage,
)

_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_CONFIG_ERROR_STATUS = frozenset({401, 402, 403, 404})  # 400/422 stay per-trial Unavailable
_OFFICIAL_HOSTS: Mapping[str, frozenset[str]] = MappingProxyType(
    {"openai": frozenset({"api.openai.com"}), "anthropic": frozenset({"api.anthropic.com"}), "gemini": frozenset({"generativelanguage.googleapis.com"})}
)
_HTTP_LIMITS = httpx.Limits(max_connections=128, max_keepalive_connections=64)
_CONNECT_TIMEOUT_S = 30.0
_TURN_MEMORY_BYTES = 128 * 2**20
_OPENAI_NO_CREDIT = frozenset(  # 429s that waiting does not fix
    {"insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded", "project_spend_limit_exceeded", "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded"}
)
_EMPTY_CLIENTS: Mapping[str, ModelClient] = MappingProxyType({})
_OPENAI_REASONING_FAMILIES = ("o1", "o3", "o4", "gpt-5", "gpt-6")
_CLAUDE_VERSION = re.compile(r"claude-[a-z]+-(\d+)(?:[-.](\d{1,2}))?(?!\d)")  # a longer second number is a snapshot date
_CLAUDE_CODE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_CLAUDE_CODE_CONFIG_MARKERS = (
    "not logged in", "claude login", "/login", "authentication", "unauthorized", "invalid api key",
    "unknown model", "invalid model", "model not found", "does not exist",
)
_IMAGE_MAGICS = ((b"\xff\xd8\xff", "image/jpeg"), (b"\x89PNG\r\n\x1a\n", "image/png"), (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"))


class RequestState(StrEnum):
    """Explicit finite-state machine for one model completion attempt lifecycle."""

    SENDING = "sending"
    BACKOFF = "backoff"
    SUCCEEDED = "succeeded"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_FATAL = "failed_fatal"


def is_official_endpoint(protocol: str, base_url: str) -> bool:
    """Return True if `base_url` is empty (default) or targets the official HTTPS host for `protocol`."""
    raw = str(base_url or "").strip()
    if not raw:
        return True
    parsed = urllib.parse.urlsplit(raw)
    return parsed.scheme == "https" and (parsed.hostname or "").lower() in _OFFICIAL_HOSTS.get(protocol.strip().lower(), frozenset())


# -- Scoped TrialContext role runtime -----------------------------------------------------


class _RoleScope:
    """One active `using_role_clients` binding scope owning any SQLite judge caches opened within it."""

    def __init__(self, clients: Mapping[str, ModelClient], *, default_cache_path: Path | None = None) -> None:
        self.clients: Mapping[str, ModelClient] = MappingProxyType(dict(clients))
        self.default_cache_path = Path(default_cache_path).expanduser() if default_cache_path is not None else None
        self._lock = threading.Lock()
        self._caches: dict[str, _JudgeCache] = {}
        self._closed = False

    def cache_for(self, path: Path) -> _JudgeCache:
        key = str(path.expanduser().resolve())
        with self._lock:
            if self._closed:
                raise ScoringError("role scope is closed")
            if key not in self._caches:
                self._caches[key] = _JudgeCache(Path(key))
            return self._caches[key]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            caches = list(self._caches.values())
            self._caches.clear()
        for cache in caches:
            with contextlib.suppress(Exception):
                cache.close()


def _active_scope() -> _RoleScope | None:
    ctx = current_trial_context()
    return ctx.role_scope if ctx is not None else None


def make_role_scope(
    clients: Mapping[str, ModelClient] | None,
    *,
    merge: bool = False,
    cache_path: Path | None = None,
    parent: _RoleScope | None = None,
) -> _RoleScope:
    """Build a `_RoleScope` (optionally merging over `parent`); caller owns calling `.close()`."""
    base = parent.clients if parent is not None else {}
    resolved = dict(base) if clients is None else ({**base, **clients} if merge else dict(clients))
    eff_cache = cache_path if cache_path is not None else (parent.default_cache_path if (merge or clients is None) and parent else None)
    return _RoleScope(resolved, default_cache_path=eff_cache)


@contextlib.contextmanager
def using_role_clients(clients: Mapping[str, ModelClient] | None, *, merge: bool = False, cache_path: Path | None = None) -> Iterator[None]:
    """Bind role-named `ModelClient`s within the current execution context and close scoped judge caches on exit."""
    if clients is None and cache_path is None:
        yield
        return
    scope = make_role_scope(clients, merge=merge, cache_path=cache_path, parent=_active_scope())
    try:
        with using_trial_context(role_scope=scope):
            yield
    finally:
        scope.close()


def current_role_clients() -> Mapping[str, ModelClient]:
    """Return an immutable view of the role-bound `ModelClient`s active in this context."""
    scope = _active_scope()
    return scope.clients if scope is not None else _EMPTY_CLIENTS


def role_client(role: str) -> ModelClient:
    """Return the active `ModelClient` bound to `role`, raising `Misconfigured` if unbound."""
    clients = current_role_clients()
    if role not in clients:
        bound = f" (currently bound: {sorted(clients)})" if clients else ""
        raise Misconfigured(f"model role {role!r} is not bound in the current execution context{bound}; bind it with benchrunner.roles.using_role_clients({{...}})")
    return clients[role]


def judge_for_role(role: str = "judge", *, cache_path: Path | None = None, seed: int | None = 0) -> RubricJudge:
    """Build a `RubricJudge` on `role_client(role)` sharing scoped SQLite cache handles without FD leaks."""
    client, scope = role_client(role), _active_scope()
    eff = cache_path if cache_path is not None else (scope.default_cache_path if scope is not None else None)
    if eff is None:
        return RubricJudge(client, cache_path=None, seed=seed, role=role)
    if scope is not None:
        return RubricJudge(client, seed=seed, role=role, _shared_cache=scope.cache_for(eff))
    return RubricJudge(client, cache_path=eff, seed=seed, role=role)


# -- Shared wire, multimodal, usage & pacing helpers --------------------------------------


def _sniff_image_mime(b64_data: str, fallback: str = "image/jpeg") -> str:
    """Detect real image MIME type from base64 magic bytes so providers never reject MIME mismatches."""
    try:
        prefix = b64_data.strip()[:32]
        hdr = base64.b64decode(prefix + "=" * ((4 - len(prefix) % 4) % 4), validate=False)
    except Exception:
        return fallback
    for magic, mime in _IMAGE_MAGICS:
        if hdr.startswith(magic):
            return mime
    return "image/webp" if len(hdr) >= 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WEBP" else fallback


def _iter_content_parts(content: Any) -> Iterator[tuple[str, Any]]:
    """Yield normalized `('text', str) | ('image_b64', (mime, b64)) | ('image_url', url)` parts."""
    if not isinstance(content, list):
        if text := _extract_content_text(content):
            yield ("text", text)
        return
    for item in content:
        if isinstance(item, str):
            yield ("text", item)
        elif isinstance(item, Mapping):
            ptype = str(item.get("type") or "")
            if ptype == "image_url":
                img_obj = item.get("image_url")
                url = str(img_obj.get("url") if isinstance(img_obj, Mapping) else (img_obj or ""))
                low_url = url.lower()
                if low_url.startswith("data:") and ";base64," in low_url:
                    sep_idx = low_url.index(";base64,")
                    declared = url[5:sep_idx].split(";", 1)[0].strip() or "image/jpeg"
                    raw_b64 = url[sep_idx + len(";base64,") :]
                    b64_data = "".join(raw_b64.split()) if ("\n" in raw_b64 or "\r" in raw_b64) else raw_b64.strip()
                    yield ("image_b64", (_sniff_image_mime(b64_data, declared), b64_data))
                elif low_url.startswith(("https://", "http://")):
                    yield ("image_url", url)
            elif ptype == "image" and isinstance(item.get("source"), Mapping):
                src = item["source"]
                if src.get("type") == "base64" and isinstance(src.get("data"), str):
                    raw_b64 = src["data"]
                    b64_data = "".join(raw_b64.split()) if ("\n" in raw_b64 or "\r" in raw_b64) else raw_b64.strip()
                    yield ("image_b64", (_sniff_image_mime(b64_data, str(src.get("media_type") or "image/jpeg")), b64_data))
                elif src.get("type") == "url" and isinstance(src.get("url"), str):
                    yield ("image_url", src["url"])
            elif isinstance(item.get("text"), str):
                yield ("text", item["text"])


def _extract_content_text(content: Any) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):
        return "".join(x if isinstance(x, str) else x["text"] for x in content if isinstance(x, str) or (isinstance(x, Mapping) and isinstance(x.get("text"), str)))
    return str(content)


def _split_system(messages: Sequence[Mapping[str, Any]]) -> tuple[str, list[Mapping[str, Any]]]:
    sys_parts, rest = [], []
    for msg in messages:
        if str(msg.get("role") or "user").strip().lower() == "system":
            if text := _extract_content_text(msg.get("content")).strip():
                sys_parts.append(text)
        else:
            rest.append(msg)
    return "\n\n".join(sys_parts), rest


def _parse_usage(raw: Any, *, default_requests: int = 0) -> Usage:
    if not isinstance(raw, Mapping):
        return Usage(requests=max(0, default_requests))
    req = max(0, int(raw["requests"])) if raw.get("requests") is not None else max(0, default_requests)
    in_tok = max(0, int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0))
    out_tok = max(0, int(raw.get("completion_tokens") or raw.get("output_tokens") or 0))
    cache_hits = max(0, int(raw.get("cache_hits") or 0))
    details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details")
    cached_in = (int(details.get("cached_tokens") or 0) if isinstance(details, Mapping) else 0) + int(raw.get("cache_read_input_tokens") or 0)
    if not cache_hits and cached_in > 0:
        cache_hits = 1
    raw_cost = raw.get("cost_usd") if raw.get("cost_usd") is not None else raw.get("cost")
    cost = 0.0
    if raw_cost is not None:
        with contextlib.suppress(TypeError, ValueError):
            parsed = float(raw_cost)
            cost = parsed if math.isfinite(parsed) and parsed >= 0.0 else 0.0
    return Usage(requests=req, input_tokens=in_tok, output_tokens=out_tok, cache_hits=cache_hits, cost_usd=cost)


def _extract_error_info(resp: httpx.Response) -> tuple[str, str, Usage | None]:
    err_type, err_msg, usage = "", "", None
    with contextlib.suppress(Exception):
        payload = resp.json()
        if isinstance(payload, Mapping):
            err_obj = payload.get("error")
            if isinstance(err_obj, Mapping):
                err_type = "insufficient_quota" if err_obj.get("code") in _OPENAI_NO_CREDIT else str(err_obj.get("type", "") or "")
                err_msg = str(err_obj.get("message", "") or "")
            elif isinstance(err_obj, str):
                err_msg = err_obj
            if isinstance(payload.get("usage"), Mapping):
                usage = _parse_usage(payload["usage"], default_requests=1)
    return err_type, err_msg or resp.text.strip()[:300] or f"HTTP {resp.status_code}", usage


def _parse_tool_calls(raw_calls: Any) -> tuple[ToolCall, ...]:
    if not isinstance(raw_calls, list):
        return ()
    parsed: list[ToolCall] = []
    for idx, raw_tc in enumerate(raw_calls):
        if not isinstance(raw_tc, Mapping):
            continue
        fn = raw_tc["function"] if isinstance(raw_tc.get("function"), Mapping) else raw_tc
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args.strip()) if raw_args.strip() else {}
                args: dict[str, Any] = dict(loaded) if isinstance(loaded, Mapping) else {"_value": loaded}
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
        else:
            args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        parsed.append(ToolCall(id=str(raw_tc.get("id") or f"call_{idx}"), name=str(fn.get("name", "")), arguments=args))
    return tuple(parsed)


def _parse_logprobs(raw: Any) -> tuple[TokenLogprob, ...]:
    content = raw.get("content") if isinstance(raw, Mapping) else None
    if not isinstance(content, list):
        return ()
    out: list[TokenLogprob] = []
    for item in content:
        if not isinstance(item, Mapping) or not isinstance(item.get("token"), str) or not isinstance(item.get("logprob"), int | float):
            continue
        alts = item.get("top_logprobs")
        top = {a["token"]: float(a["logprob"]) for a in (alts if isinstance(alts, list) else ()) if isinstance(a, Mapping) and isinstance(a.get("token"), str) and isinstance(a.get("logprob"), int | float)}
        out.append(TokenLogprob(token=item["token"], logprob=float(item["logprob"]), top=top))
    return tuple(out)


def _retry_wait(delay: float, usage: Usage | None = None) -> None:
    ctx = current_trial_context()
    cancel = ctx.cancel_event if ctx is not None else None
    remaining = ctx.remaining_s() if ctx else None
    if remaining is not None:
        delay = min(delay, remaining)
    if cancel is None:
        time.sleep(delay)
    elif cancel.wait(delay):
        raise Unavailable("cancelled during provider backoff", usage=usage if usage and usage != Usage() else None)


def _is_openai_reasoning_model(model: str) -> bool:
    return model.rsplit("/", 1)[-1].lower().startswith(_OPENAI_REASONING_FAMILIES)


def output_cap_field(model: str) -> str:
    """The Chat Completions field carrying `ModelRequest.max_tokens` for `model` (ignoring provider prefixes)."""
    return "max_completion_tokens" if _is_openai_reasoning_model(model) else "max_tokens"


def _claude_version(model: str) -> tuple[int, int]:
    """(major, minor) of a Claude model ID, or (0, 0) for Claude 3 and earlier and for names that are not Claude's."""
    name = model.lower()
    if "claude-mythos-preview" in name:
        return (5, 0)  # unnumbered, and behaves like Claude 5
    found = _CLAUDE_VERSION.search(name)
    return (int(found[1]), int(found[2] or 0)) if found else (0, 0)


def _validate_retry_params(timeout: float, retries: int, retry_backoff: float) -> None:
    if retries < 0 or not math.isfinite(retry_backoff) or retry_backoff < 0.0 or not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("invalid timeout/retry configuration")


# -- Thin protocol codecs (`openai`, `anthropic`, `gemini`) -------------------------------


class _Codec:
    """Shared metadata/routing base for HTTP wire codecs."""

    name: str = ""
    retryable_status: frozenset[int] = _RETRYABLE_STATUS
    auth_header: tuple[str, str] = ("Authorization", "Bearer ")
    static_headers: Mapping[str, str] = MappingProxyType({})
    strip_prefixes: tuple[str, ...] = ()
    endpoint_suffix: str = ""

    def model_headers(self, wire_model: str) -> Mapping[str, str]:
        """Headers that depend on the model; a user's `extra_headers` win over them."""
        del wire_model
        return {}

    def own_turn(self, data: Mapping[str, Any], comp: ModelCompletion, body: Mapping[str, Any]) -> Any:
        """The reply in the provider's own form, when it holds more than text and tool calls (see `_TurnMemory`)."""
        del data, comp, body
        return None

    def auth_headers(self, api_key: str) -> dict[str, str]:
        hdr, prefix = self.auth_header
        return {**self.static_headers, **({hdr: f"{prefix}{api_key}"} if api_key else {})}

    def wire_model(self, model_id: str) -> str:
        name = model_id
        for pref in self.strip_prefixes:
            name = name.removeprefix(pref)
        return name

    def endpoint(self, base_url: str, wire_model: str) -> str:
        del wire_model
        return base_url if base_url.endswith(self.endpoint_suffix) else f"{base_url}{self.endpoint_suffix}"


class _OpenAICodec(_Codec):
    """Chat Completions: the format every OpenAI-compatible service speaks."""

    name, endpoint_suffix = "openai", "/chat/completions"

    @staticmethod
    def _norm_msg(msg: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(msg)
        if not isinstance(out.get("content"), list):
            return out
        norm: list[Any] = []
        for p in out["content"]:
            hit = next(_iter_content_parts([p]), None) if isinstance(p, Mapping) and p.get("type") == "image_url" else None
            if hit and hit[0] == "image_b64":
                img = dict(p["image_url"]) if isinstance(p.get("image_url"), Mapping) else {}
                img["url"] = f"data:{hit[1][0]};base64,{hit[1][1]}"
                norm.append({**p, "image_url": img})
            else:
                norm.append(p)
        out["content"] = norm
        return out

    def encode(self, req: ModelRequest, wire_model: str, turns: Mapping[int, Any]) -> dict[str, Any]:
        del turns
        reasoning = _is_openai_reasoning_model(wire_model)
        tools = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": dict(t.parameters)}} for t in req.tools]
        opts: dict[str, Any] = {
            "temperature": req.temperature if req.temperature is not None and (not reasoning or req.temperature == 1.0) else None,
            "top_p": req.top_p if req.top_p is not None and not reasoning else None,
            output_cap_field(wire_model): req.max_tokens,
            "reasoning_effort": req.reasoning_effort,
            "stop": list(req.stop) if req.stop else None,
            "seed": req.seed,
            "response_format": dict(req.response_format) if req.response_format is not None else None,
            "logprobs": True if req.top_logprobs is not None else None,
            "top_logprobs": req.top_logprobs,
            "tools": tools or None,
        }
        return {"model": wire_model, "messages": [self._norm_msg(m) for m in req.messages], **{k: v for k, v in opts.items() if v is not None}}

    def decode(self, data: Mapping[str, Any], requested: str, base_url: str, partial: Usage, latency_s: float) -> ModelCompletion:
        usage = partial + _parse_usage(data.get("usage"), default_requests=1)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise Unavailable(f"response from {base_url} for {requested!r} contained no choices", usage=usage)
        c0 = choices[0]
        msg = c0["message"] if isinstance(c0.get("message"), Mapping) else {}
        return ModelCompletion(
            text=_extract_content_text(msg.get("content")), tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            requested_model=requested, observed_model=str(data.get("model") or requested),
            finish_reason=str(c0.get("finish_reason") or "stop"), usage=usage, latency_s=latency_s, logprobs=_parse_logprobs(c0.get("logprobs")),
        )


class _ResponsesCodec(_Codec):
    """OpenAI's Responses API, which its reasoning models need for tool calls and for keeping their reasoning between steps."""

    name, endpoint_suffix = "openai", "/responses"
    _CUT_OFF: Mapping[str, str] = MappingProxyType({"max_output_tokens": "length"})

    @staticmethod
    def _encode_content(content: Any) -> Any:
        if not isinstance(content, list):
            return _extract_content_text(content)
        parts: list[dict[str, Any]] = []
        for item in content:
            detail = item["image_url"].get("detail") if isinstance(item, Mapping) and isinstance(item.get("image_url"), Mapping) else None
            for kind, val in _iter_content_parts([item]):
                if kind == "text":
                    parts.append({"type": "input_text", "text": val})
                else:
                    url = val if kind == "image_url" else f"data:{val[0]};base64,{val[1]}"
                    parts.append({"type": "input_image", "image_url": url, **({"detail": detail} if detail else {})})
        return parts

    def encode(self, req: ModelRequest, wire_model: str, turns: Mapping[int, Any]) -> dict[str, Any]:
        if req.stop:
            raise Misconfigured(f"the Responses API takes no stop sequences, and a request for {wire_model!r} sets {list(req.stop)}")
        items: list[dict[str, Any]] = []
        for i, raw in enumerate(req.messages):
            role, content = str(raw.get("role", "user")), raw.get("content")
            if i in turns:
                items.extend(turns[i])
            elif role == "tool":
                items.append({"type": "function_call_output", "call_id": str(raw.get("tool_call_id") or "call_0"), "output": _extract_content_text(content)})
            elif role == "assistant":
                if text := _extract_content_text(content):
                    items.append({"role": "assistant", "content": text})
                items.extend({"type": "function_call", "call_id": tc.id, "name": tc.name, "arguments": json.dumps(dict(tc.arguments))} for tc in _parse_tool_calls(raw.get("tool_calls")))
            else:
                items.append({"role": role, "content": self._encode_content(content)})
        # Strict tool schemas are Responses' default where they fit, and would rewrite a benchmark's own schema.
        tools = [{"type": "function", "name": t.name, "description": t.description, "parameters": dict(t.parameters), "strict": False} for t in req.tools]
        fmt = dict(req.response_format or {})
        if isinstance(fmt.get("json_schema"), Mapping):
            fmt = {"type": "json_schema", **fmt["json_schema"]}
        # Reasoning fixes the sampling settings, and there is no `seed`.
        sampling = {"temperature": req.temperature, "top_p": req.top_p} if req.reasoning_effort == "none" else {}
        opts: dict[str, Any] = {
            **sampling,
            "max_output_tokens": req.max_tokens,
            "reasoning": {"effort": req.reasoning_effort} if req.reasoning_effort is not None else None,
            "text": {"format": fmt} if fmt else None,
            "top_logprobs": req.top_logprobs,
            "tools": tools or None,
        }
        include = ["reasoning.encrypted_content", *(["message.output_text.logprobs"] if req.top_logprobs is not None else [])]
        return {"model": wire_model, "input": items, "store": False, "include": include, **{k: v for k, v in opts.items() if v is not None}}

    def decode(self, data: Mapping[str, Any], requested: str, base_url: str, partial: Usage, latency_s: float) -> ModelCompletion:
        usage = partial + _parse_usage(data.get("usage"), default_requests=1)
        status, output = str(data.get("status") or "completed"), data.get("output")
        if status not in ("completed", "incomplete") or not isinstance(output, list):
            error = data["error"] if isinstance(data.get("error"), Mapping) else {}
            raise Unavailable(f"response from {base_url} for {requested!r} has status {status!r}: {error.get('message') or 'no output'}", usage=usage)
        items = [item for item in output if isinstance(item, Mapping)]
        said = [m for m in items if m.get("type") == "message"]
        said = [m for m in said if m.get("phase") == "final_answer"] or said  # leaves out remarks made on the way
        parts = [p for m in said for p in (m.get("content") or ()) if isinstance(p, Mapping)]
        calls = _parse_tool_calls([{"id": c.get("call_id"), "name": c.get("name"), "arguments": c.get("arguments")} for c in items if c.get("type") == "function_call"])
        details = data["incomplete_details"] if isinstance(data.get("incomplete_details"), Mapping) else {}
        reason = str(details.get("reason") or "length")
        return ModelCompletion(
            text="".join(str(p.get("text") or p.get("refusal") or "") for p in parts), tool_calls=calls,
            requested_model=requested, observed_model=str(data.get("model") or requested),
            finish_reason=self._CUT_OFF.get(reason, reason) if status == "incomplete" else "tool_calls" if calls else "stop",
            usage=usage, latency_s=latency_s, logprobs=tuple(lp for p in parts for lp in _parse_logprobs({"content": p.get("logprobs")})),
        )

    def own_turn(self, data: Mapping[str, Any], comp: ModelCompletion, body: Mapping[str, Any]) -> Any:
        del comp, body
        return data["output"]


class _AnthropicCodec(_Codec):
    name, retryable_status, ANTHROPIC_VERSION = "anthropic", _RETRYABLE_STATUS | {529}, "2026-10-21"
    auth_header, strip_prefixes, endpoint_suffix = ("x-api-key", ""), ("anthropic/",), "/v1/messages"
    _FINISH: Mapping[str, str] = MappingProxyType(
        {"end_turn": "stop", "max_tokens": "length", "model_context_window_exceeded": "length", "tool_use": "tool_calls", "stop_sequence": "stop", "refusal": "content_filter"}
    )

    @staticmethod
    def _takes_sampling(wire_model: str) -> bool:
        return _claude_version(wire_model) < (4, 7)  # later models answer temperature or top_p with a 400

    def model_headers(self, wire_model: str) -> Mapping[str, str]:
        # The current version refuses temperature and top_p on every model; these models still take them on the last one.
        return {"anthropic-version": "2023-06-01" if self._takes_sampling(wire_model) else self.ANTHROPIC_VERSION}

    @staticmethod
    def _tools_id(body: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body.get("tools"), sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _encode_blocks(content: Any) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for kind, val in _iter_content_parts(content):
            if kind == "text":
                blocks.append({"type": "text", "text": val})
            elif kind == "image_b64":
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": val[0], "data": val[1]}})
            elif kind == "image_url":
                blocks.append({"type": "image", "source": {"type": "url", "url": val}})
        return blocks

    @staticmethod
    def _encode_calls(calls: Sequence[ToolCall]) -> list[dict[str, Any]]:
        return [{"type": "tool_use", "id": tc.id, "name": tc.name, "input": dict(tc.arguments)} for tc in calls]

    def encode(self, req: ModelRequest, wire_model: str, turns: Mapping[int, Any]) -> dict[str, Any]:
        sys_text, _ = _split_system(req.messages)
        tools = [{"name": t.name, "description": t.description, "input_schema": dict(t.parameters) or {"type": "object", "properties": {}}} for t in req.tools]
        tools_id = self._tools_id({"tools": tools} if tools else {})
        encoded: list[dict[str, Any]] = []
        for i, raw in enumerate(req.messages):
            role, content = str(raw.get("role", "user")), raw.get("content")
            if role.strip().lower() == "system":
                continue
            if role == "tool":
                blk = {"type": "tool_result", "tool_use_id": str(raw.get("tool_call_id") or "call_0"), "content": _extract_content_text(content)}
                if encoded and encoded[-1]["role"] == "user" and isinstance(encoded[-1]["content"], list):
                    encoded[-1]["content"].append(blk)
                else:
                    encoded.append({"role": "user", "content": [blk]})
            elif role == "assistant" and i in turns and turns[i]["tools"] == tools_id:
                encoded.append({"role": "assistant", "content": turns[i]["content"]})
            elif role == "assistant" and raw.get("tool_calls"):
                encoded.append({"role": "assistant", "content": self._encode_blocks(content) + self._encode_calls(_parse_tool_calls(raw.get("tool_calls")))})
            else:
                wire_content: Any = self._encode_blocks(content) or "" if isinstance(content, list) else _extract_content_text(content)
                if wire_content or role != "assistant":  # an empty reply cannot be sent back
                    encoded.append({"role": "assistant" if role == "assistant" else "user", "content": wire_content})
        version = _claude_version(wire_model)
        sampling = {"temperature": req.temperature, "top_p": req.top_p} if self._takes_sampling(wire_model) else {}
        default_cap = 4096 if version < (5, 0) else 32_000  # Claude 5 and later think first, inside the same cap
        output: dict[str, Any] = {"effort": req.reasoning_effort} if req.reasoning_effort is not None else {}
        schema = (req.response_format or {}).get("json_schema")
        if isinstance(schema, Mapping) and version >= (4, 5):  # there is no counterpart to a bare `json_object`
            output["format"] = {"type": "json_schema", "schema": schema.get("schema")}
        opts: dict[str, Any] = {"system": sys_text or None, **sampling, "stop_sequences": list(req.stop) if req.stop else None, "tools": tools or None, "output_config": output or None}
        return {"model": wire_model, "messages": encoded or [{"role": "user", "content": ""}], "max_tokens": int(req.max_tokens) if req.max_tokens is not None else default_cap, **{k: v for k, v in opts.items() if v is not None}}

    def decode(self, data: Mapping[str, Any], requested: str, base_url: str, partial: Usage, latency_s: float) -> ModelCompletion:
        del base_url
        usage = partial + _parse_usage(data.get("usage"), default_requests=1)
        blocks = [b for b in (data.get("content") or ()) if isinstance(b, Mapping)]
        text = "".join(b["text"] for b in blocks if b.get("type") == "text" and isinstance(b.get("text"), str))
        calls = tuple(
            ToolCall(id=str(b.get("id") or f"call_{i}"), name=str(b.get("name", "")), arguments=dict(b["input"]) if isinstance(b.get("input"), Mapping) else {})
            for i, b in enumerate(blocks) if b.get("type") == "tool_use"
        )
        stop = str(data.get("stop_reason") or "stop")
        return ModelCompletion(text=text, tool_calls=calls, requested_model=requested, observed_model=str(data.get("model") or requested), finish_reason=self._FINISH.get(stop, stop), usage=usage, latency_s=latency_s)

    def own_turn(self, data: Mapping[str, Any], comp: ModelCompletion, body: Mapping[str, Any]) -> Any:
        """Thinking blocks hold only for the tools they were produced with, so the turn carries which those were."""
        plain = self._encode_blocks(comp.text) + self._encode_calls(comp.tool_calls)
        return {"tools": self._tools_id(body), "content": data["content"]} if data.get("content") and data["content"] != plain else None


class _GeminiCodec(_Codec):
    name, auth_header, strip_prefixes = "gemini", ("x-goog-api-key", ""), ("google/", "gemini/", "models/")
    _FINISH: Mapping[str, str] = MappingProxyType({"STOP": "stop", "MAX_TOKENS": "length", **dict.fromkeys(("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"), "content_filter")})

    # Google's own value for a call the model did not make, such as one a benchmark puts in its history. From Gemini 3 on,
    # the first call of a step is refused without a signature.
    _NO_SIGNATURE = "skip_thought_signature_validator"

    def endpoint(self, base_url: str, wire_model: str) -> str:
        return f"{base_url}/models/{wire_model}:generateContent"

    @staticmethod
    def _encode_parts(content: Any) -> list[dict[str, Any]]:
        return [{"text": val} if kind == "text" else {"inline_data": {"mime_type": val[0], "data": val[1]}} for kind, val in _iter_content_parts(content) if kind in ("text", "image_b64")]

    def encode(self, req: ModelRequest, wire_model: str, turns: Mapping[int, Any]) -> dict[str, Any]:
        sys_text, _ = _split_system(req.messages)
        contents: list[dict[str, Any]] = []
        names: dict[str, str] = {}
        own_ids: set[str] = set()
        for i, raw in enumerate(req.messages):
            role, content = str(raw.get("role", "user")), raw.get("content")
            if role.strip().lower() == "system":
                continue
            if role == "tool":
                call_id = str(raw.get("tool_call_id") or "")
                answer = {"name": str(raw.get("name") or names.get(call_id) or call_id or "tool"), "response": {"result": _extract_content_text(content)}}
                part = {"functionResponse": {**({"id": call_id} if call_id in own_ids else {}), **answer}}
                if contents and "functionResponse" in contents[-1]["parts"][-1]:  # the results of one step come together
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
            elif role == "assistant":
                calls = _parse_tool_calls(raw.get("tool_calls"))
                names.update((tc.id, tc.name) for tc in calls)
                if i in turns:
                    own_ids.update(str(p["functionCall"]["id"]) for p in turns[i] if isinstance(p.get("functionCall"), Mapping) and p["functionCall"].get("id"))
                made: list[dict[str, Any]] = [{"functionCall": {"name": tc.name, "args": dict(tc.arguments)}} for tc in calls]
                if made and not wire_model.startswith(("gemini-1", "gemini-2")):
                    made[0]["thoughtSignature"] = self._NO_SIGNATURE
                parts = turns.get(i) or self._encode_parts(content) + made
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            else:
                contents.append({"role": "user", "parts": self._encode_parts(content) or [{"text": ""}]})
        schema = (req.response_format or {}).get("json_schema")
        raw_cfg = {
            "temperature": req.temperature, "topP": req.top_p,
            "thinkingConfig": {"thinkingLevel": req.reasoning_effort.upper()} if req.reasoning_effort is not None else None,
            "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema.get("schema")}} if isinstance(schema, Mapping) else None,
            "maxOutputTokens": int(req.max_tokens) if req.max_tokens is not None else None,
            "stopSequences": list(req.stop) if req.stop else None,
            "seed": int(req.seed) if req.seed is not None else None,
            "responseMimeType": "application/json" if req.response_format and req.response_format.get("type") == "json_object" else None,
        }
        body: dict[str, Any] = {"contents": contents or [{"role": "user", "parts": [{"text": ""}]}]}
        if sys_text:
            body["systemInstruction"] = {"parts": [{"text": sys_text}]}
        if gen_cfg := {k: v for k, v in raw_cfg.items() if v is not None}:
            body["generationConfig"] = gen_cfg
        if req.tools:
            body["tools"] = [{"functionDeclarations": [{"name": t.name, "description": t.description, **({"parametersJsonSchema": dict(t.parameters)} if t.parameters else {})} for t in req.tools]}]
        return body

    def decode(self, data: Mapping[str, Any], requested: str, base_url: str, partial: Usage, latency_s: float) -> ModelCompletion:
        meta = data["usageMetadata"] if isinstance(data.get("usageMetadata"), Mapping) else {}
        usage = partial + Usage(requests=1, input_tokens=max(0, int(meta.get("promptTokenCount") or 0)), output_tokens=sum(max(0, int(meta.get(k) or 0)) for k in ("candidatesTokenCount", "thoughtsTokenCount")), cache_hits=1 if int(meta.get("cachedContentTokenCount") or 0) > 0 else 0)
        cands = data.get("candidates")
        if not isinstance(cands, list) or not cands or not isinstance(cands[0], Mapping):
            feedback = data["promptFeedback"] if isinstance(data.get("promptFeedback"), Mapping) else {}
            blocked = f" (prompt blocked: {feedback['blockReason']})" if feedback.get("blockReason") else ""
            raise Unavailable(f"response from {base_url} for {requested!r} contained no candidates{blocked}", usage=usage)
        c0 = cands[0]
        parts = [p for p in ((c0["content"].get("parts") or ()) if isinstance(c0.get("content"), Mapping) else ()) if isinstance(p, Mapping)]
        text = "".join(p["text"] for p in parts if isinstance(p.get("text"), str) and not p.get("thought"))
        calls = tuple(
            ToolCall(id=str(p["functionCall"].get("id") or f"call_{i}"), name=str(p["functionCall"].get("name", "")), arguments=dict(p["functionCall"]["args"]) if isinstance(p["functionCall"].get("args"), Mapping) else {})
            for i, p in enumerate(parts) if isinstance(p.get("functionCall"), Mapping)
        )
        raw_fin = str(c0.get("finishReason") or "STOP").upper()
        return ModelCompletion(text=text, tool_calls=calls, requested_model=requested, observed_model=str(data.get("modelVersion") or requested), finish_reason="tool_calls" if calls else self._FINISH.get(raw_fin, raw_fin.lower()), usage=usage, latency_s=latency_s)

    def own_turn(self, data: Mapping[str, Any], comp: ModelCompletion, body: Mapping[str, Any]) -> Any:
        del body
        parts = (data["candidates"][0].get("content") or {}).get("parts")
        return parts if parts and parts != self._encode_parts(comp.text) else None


# -- Reasoning kept between the steps of a conversation -----------------------------------


def _said(text: str, calls: Sequence[ToolCall]) -> str:
    return json.dumps(["assistant", text, [[c.id, c.name, dict(c.arguments)] for c in calls]], sort_keys=True, default=str)


class _TurnMemory:
    """The replies of one client in their provider's own form, to be sent back unchanged with the rest of a conversation.

    Claude, GPT and Gemini put their reasoning in opaque blocks and expect them back; callers keep only text and tool
    calls. A reply is filed under the model and every message that led to it, so its blocks never return to a history
    they were not produced from. The first reply filed there stays: trials that ran word for word alike then share one
    chain of blocks, where mixing two would be refused. The least recently used replies go first when memory runs out.
    """

    def __init__(self, max_bytes: int = _TURN_MEMORY_BYTES) -> None:
        self._max_bytes, self._bytes = max_bytes, 0
        self._turns: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def recall(self, wire_model: str, messages: Sequence[Mapping[str, Any]]) -> tuple[dict[int, Any], Any]:
        """The known replies among `messages` by position, and the path to file the next one under."""
        path, turns = hashlib.sha256(wire_model.encode()), {}
        for i, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                path.update(b"\n" + json.dumps(msg, sort_keys=True, default=str).encode())
                continue
            path.update(b"\n" + _said(_extract_content_text(msg.get("content")), _parse_tool_calls(msg.get("tool_calls"))).encode())
            key = path.hexdigest()
            with self._lock:
                if (stored := self._turns.get(key)) is not None:
                    self._turns.move_to_end(key)
            if stored is not None:
                turns[i] = json.loads(stored)
        return turns, path

    def record(self, path: Any, comp: ModelCompletion, turn: Any) -> None:
        path.update(b"\n" + _said(comp.text, comp.tool_calls).encode())
        key, stored = path.hexdigest(), json.dumps(turn)
        with self._lock:
            if key in self._turns:
                return
            self._turns[key] = stored
            self._bytes += len(stored)
            while self._bytes > self._max_bytes:
                self._bytes -= len(self._turns.popitem(last=False)[1])


# -- Unified HTTP client & thin provider subclasses ---------------------------------------


class _HTTPModelClient:
    """Thread-safe HTTP `ModelClient` driven by a protocol codec, explicit `RequestState` FSM, and shared pacing."""

    DEFAULT_BASE_URL: str = ""
    _CODEC: Any

    def __init__(self, model_id: str, *, base_url: str = "", api_key: str = "", timeout: float = MODEL_TIMEOUT_S, retries: int = 2, retry_backoff: float = 0.5, extra_headers: Mapping[str, str] | None = None, transport: httpx.BaseTransport | None = None) -> None:
        clean_model, clean_base = str(model_id).strip(), str(base_url or self.DEFAULT_BASE_URL).strip().rstrip("/")
        if not clean_model or not clean_base:
            raise Misconfigured(f"{type(self).__name__} requires non-empty model_id and base_url")
        _validate_retry_params(timeout, retries, retry_backoff)
        self.model_id, self._base_url, self._api_key = clean_model, clean_base, str(api_key or "")
        self._key_hash = hash_api_key(self._api_key)
        self._retries, self._retry_backoff, self._timeout = int(retries), float(retry_backoff), float(timeout)
        self._use_limits = True
        self._local_limits: dict[str, ProviderLimit] | None = defaultdict(ProviderLimit) if transport is not None else None
        self._lock = threading.Lock()
        self._memory = _TurnMemory()
        self._headers = {"Content-Type": "application/json", **self._CODEC.auth_headers(self._api_key), **{str(k): str(v) for k, v in (extra_headers or {}).items()}}
        self._http = httpx.Client(timeout=timeout, limits=_HTTP_LIMITS, transport=transport)
        self._finalizer = weakref.finalize(self, self._http.close)

    def _scrub(self, text: str) -> str:
        if not self._api_key:
            return text
        cleaned = scrub_secrets(text, [self._api_key])
        return cleaned.replace(self._api_key, "[REDACTED]") if self._api_key in cleaned else cleaned

    def _limit_for(self, wire_model: str) -> ProviderLimit | None:
        if not self._use_limits:
            return None
        if self._local_limits is not None:
            with self._lock:
                return self._local_limits[wire_model]
        return get_provider_limit(self._CODEC.name, self._base_url, self._key_hash, wire_model)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model_id={self.model_id!r}, base_url={self._base_url!r})"

    def close(self) -> None:
        self._finalizer.detach()
        self._http.close()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def complete(self, request: ModelRequest) -> ModelCompletion:
        requested = request.model or self.model_id
        wire = self._CODEC.wire_model(requested)
        turns, path = self._memory.recall(wire, request.messages)
        endpoint, body, limit = self._CODEC.endpoint(self._base_url, wire), self._CODEC.encode(request, wire, turns), self._limit_for(wire)
        headers = {**self._CODEC.model_headers(wire), **self._headers}
        partial_usage, t0 = Usage(), time.monotonic()

        def _err_u() -> Usage | None:
            return partial_usage if partial_usage != Usage() else None

        def post() -> httpx.Response:
            ctx = current_trial_context()
            remaining = ctx.remaining_s() if ctx else None
            if ctx and (ctx.cancelled() or remaining == 0):
                raise Unavailable("trial stopped before provider request")
            timeout = min(self._timeout, remaining) if remaining is not None else self._timeout
            return self._http.post(endpoint, headers=headers, json=body, timeout=httpx.Timeout(timeout, connect=min(timeout, _CONNECT_TIMEOUT_S)))

        state, attempt = RequestState.SENDING, 0
        while state is RequestState.SENDING:
            backoff = min(30.0, self._retry_backoff * 2**attempt)
            try:
                resp = limit.send(post, timeout=self._timeout, backoff=backoff) if limit else post()
            except Unavailable as exc:
                state = RequestState.FAILED_RETRYABLE
                raise Unavailable(str(exc), usage=_err_u()) from exc
            except httpx.TransportError as exc:
                if attempt < self._retries:
                    state = RequestState.BACKOFF
                    _retry_wait(backoff, partial_usage)
                    attempt, state = attempt + 1, RequestState.SENDING
                    continue
                state = RequestState.FAILED_RETRYABLE
                raise Unavailable(self._scrub(f"transport error calling {requested!r} at {self._base_url}: {exc}"), usage=_err_u()) from exc

            if resp.status_code >= 400:
                code = resp.status_code
                etype, emsg, err_u = _extract_error_info(resp)
                partial_usage = partial_usage + err_u if err_u is not None else partial_usage
                if code in (401, 403):
                    state = RequestState.FAILED_FATAL
                    raise Misconfigured(self._scrub(f"authentication failed (HTTP {code}) for {requested!r} at {self._base_url}: {emsg}"))
                if etype in ("Misconfigured", "insufficient_quota") or code in _CONFIG_ERROR_STATUS:
                    state = RequestState.FAILED_FATAL
                    raise Misconfigured(self._scrub(f"misconfigured {self._CODEC.name} request (HTTP {code}) for {requested!r} at {self._base_url}: {emsg}"))
                if code in self._CODEC.retryable_status and attempt < self._retries:
                    state = RequestState.BACKOFF
                    if limit and code in SHARED_BACKOFF:
                        attempt, state = attempt + 1, RequestState.SENDING
                        continue
                    delay = retry_delay(resp.headers.get("retry-after", ""))
                    if delay is None or delay <= self._timeout:
                        _retry_wait(backoff if delay is None else delay, partial_usage)
                        attempt, state = attempt + 1, RequestState.SENDING
                        continue
                state = RequestState.FAILED_RETRYABLE
                raise Unavailable(self._scrub(f"HTTP {code} calling {requested!r} at {self._base_url}: {emsg}"), usage=_err_u())

            try:
                data = resp.json()
            except Exception as exc:
                state = RequestState.FAILED_RETRYABLE
                raise Unavailable(self._scrub(f"invalid JSON response from {self._base_url} for {requested!r}: {exc}"), usage=_err_u()) from exc
            if not isinstance(data, Mapping):
                state = RequestState.FAILED_RETRYABLE
                raise Unavailable(self._scrub(f"expected JSON object from {self._base_url} for {requested!r}"), usage=_err_u())
            state = RequestState.SUCCEEDED
            comp = self._CODEC.decode(data, requested, self._base_url, partial_usage, time.monotonic() - t0)
            if (turn := self._CODEC.own_turn(data, comp, body)) is not None:
                self._memory.record(path, comp, turn)
            return comp
        raise AssertionError("unreachable")


class OpenAICompatibleClient(_HTTPModelClient):
    """Thread-safe OpenAI-compatible `/chat/completions` `ModelClient` over `httpx`."""

    _CODEC = _OpenAICodec()


class OpenAIResponsesClient(_HTTPModelClient):
    """Thread-safe OpenAI `/responses` `ModelClient`, for OpenAI's own reasoning models."""

    DEFAULT_BASE_URL, _CODEC = "https://api.openai.com/v1", _ResponsesCodec()


class AnthropicClient(_HTTPModelClient):
    """Thread-safe native Anthropic `/v1/messages` `ModelClient` with multimodal image forwarding."""

    DEFAULT_BASE_URL, ANTHROPIC_VERSION, _CODEC = "https://api.anthropic.com", _AnthropicCodec.ANTHROPIC_VERSION, _AnthropicCodec()


class GeminiClient(_HTTPModelClient):
    """Thread-safe native Google Gemini `generateContent` `ModelClient` with multimodal image forwarding."""

    DEFAULT_BASE_URL, _CODEC = "https://generativelanguage.googleapis.com/v1beta", _GeminiCodec()


# -- Native Claude Code CLI multimodal client (`protocol="claude-code"`) ------------------


def parse_claude_code_spec(spec: str, *, default_effort: str = "medium") -> tuple[str, str]:
    """Parse `claude-code[:<model>[:<effort>]]` (or bare `<model>`) into `(cli_model, effort)`."""
    raw = str(spec or "").strip()
    low = raw.lower()
    if low in ("", "claude-code"):
        model, effort = "sonnet", default_effort.strip().lower()
    else:
        rest = raw[len("claude-code") + 1 :].strip() if low.startswith(("claude-code:", "claude-code/")) else raw
        parts = [p.strip() for p in rest.split(":")] if rest else []
        if len(parts) > 2 or any(not p for p in parts):
            raise Misconfigured(f"invalid Claude Code model spec {spec!r}; expected 'claude-code[:model[:effort]]'")
        model, effort = (parts[0] if parts else "sonnet"), (parts[1].lower() if len(parts) == 2 else default_effort.strip().lower())
    if effort not in _CLAUDE_CODE_EFFORTS:
        raise Misconfigured(f"unsupported Claude Code effort {effort!r}; expected one of {sorted(_CLAUDE_CODE_EFFORTS)}")
    return model, effort


def _openai_messages_to_claude_input(messages: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Convert OpenAI-style chat messages (including base64 `image_url` blocks) to Claude Code `stream-json` blocks."""
    sys_prompt, non_sys = _split_system(messages)
    blocks: list[dict[str, Any]] = []
    for msg in non_sys:
        prefix = f"[{str(msg.get('role') or 'user').strip().upper()}]\n" if len(non_sys) > 1 else ""
        content = msg.get("content")
        if isinstance(content, list):
            if prefix:
                blocks.append({"type": "text", "text": prefix.rstrip()})
            blocks.extend(_AnthropicCodec._encode_blocks(content))
        else:
            blocks.append({"type": "text", "text": prefix + _extract_content_text(content)})
    return sys_prompt, blocks or [{"type": "text", "text": ""}]


def _parse_claude_stream_json(stdout: str, *, default_model: str) -> tuple[str, str, Usage]:
    """Extract `(text, observed_model, usage)` from `claude -p --output-format stream-json` NDJSON."""
    result_text, last_parts, observed, raw_usage = None, [], "", None
    for line in (raw.strip() for raw in stdout.splitlines()):
        if not line.startswith("{"):
            continue
        with contextlib.suppress(ValueError):
            obj = json.loads(line)
            if not isinstance(obj, Mapping):
                continue
            ev = obj.get("type")
            if ev == "assistant" and isinstance(obj.get("message"), Mapping):
                msg = obj["message"]
                if isinstance(msg.get("model"), str) and msg["model"].strip():
                    observed = msg["model"].strip()
                if isinstance(msg.get("usage"), Mapping):
                    raw_usage = msg["usage"]
                if parts := [str(b.get("text") or "") for b in (msg.get("content") or ()) if isinstance(b, Mapping) and b.get("type") == "text"]:
                    last_parts = parts
            elif ev == "result":
                if isinstance(obj.get("usage"), Mapping):
                    raw_usage = obj["usage"]
                if not observed and isinstance(obj.get("modelUsage"), Mapping) and obj["modelUsage"]:
                    observed = str(next(iter(obj["modelUsage"])))
                if obj.get("is_error"):
                    detail = str(obj.get("result") or obj.get("error") or obj)[:300]
                    if any(m in detail.lower() for m in _CLAUDE_CODE_CONFIG_MARKERS):
                        raise Misconfigured(f"Claude Code CLI misconfigured: {detail}")
                    raise Unavailable(f"Claude Code CLI returned error: {detail}")
                if isinstance(obj.get("result"), str):
                    result_text = obj["result"]
    text = result_text if (result_text is not None and result_text.strip()) else "".join(last_parts)
    if not text:
        raise Unavailable(f"Claude Code CLI produced no text output: {stdout[:240]!r}")
    return text, observed or default_model, _parse_usage(raw_usage, default_requests=1).model_copy(update={"requests": 1, "cost_usd": 0.0})


class ClaudeCodeClient:
    """Thread-safe multimodal `ModelClient` backed by the local Claude Code CLI subscription (`claude -p`)."""

    def __init__(self, model_id: str = "claude-code:sonnet:medium", *, effort: str = "medium", max_concurrency: int = 4, timeout: float = 180.0, retries: int = 1, retry_backoff: float = 1.0, claude_bin: str | None = None) -> None:
        _validate_retry_params(timeout, retries, retry_backoff)
        clean = str(model_id or "claude-code:sonnet:medium").strip()
        self.cli_model, self.effort = parse_claude_code_spec(clean, default_effort=effort)
        self.model_id = clean if clean.lower().startswith(("claude-code:", "claude-code/")) else f"claude-code:{self.cli_model}:{self.effort}"
        resolved = shutil.which(claude_bin or "claude")
        if not resolved:
            raise Misconfigured(f"Claude Code CLI ({(claude_bin or 'claude')!r}) was not found on PATH; install Claude Code or bind an HTTP model")
        self._claude_bin, self._timeout, self._retries, self._retry_backoff = resolved, float(timeout), int(retries), float(retry_backoff)
        self._sem = threading.Semaphore(max(1, int(max_concurrency)))

    def __repr__(self) -> str:
        return f"ClaudeCodeClient(model_id={self.model_id!r}, cli_model={self.cli_model!r}, effort={self.effort!r})"

    def close(self) -> None:
        return None

    def __enter__(self) -> ClaudeCodeClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _build_argv(self, system_prompt: str) -> list[str]:
        argv = [
            self._claude_bin, "-p", "--model", self.cli_model, "--effort", self.effort,
            "--tools", "", "--disable-slash-commands", "--no-session-persistence",
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        ]
        return [*argv, "--system-prompt", system_prompt] if system_prompt else argv

    def complete(self, request: ModelRequest) -> ModelCompletion:
        sys_prompt, blocks = _openai_messages_to_claude_input(request.messages)
        ndjson_in = (json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}, separators=(",", ":")) + "\n").encode("utf-8")
        argv = self._build_argv(sys_prompt)
        # Strip CLAUDECODE & ANTHROPIC_API_KEY so Claude Code uses subscription auth ($0 API billing) and works when nested.
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")}
        state, attempt, t0 = RequestState.SENDING, 0, time.monotonic()
        while state is RequestState.SENDING:
            if (ctx := current_trial_context()) is not None and ctx.cancelled():
                raise Unavailable("cancelled before Claude Code CLI call")
            try:
                with self._sem, tempfile.TemporaryDirectory(prefix="br-claude-") as tmp_dir:
                    scratch = Path(tmp_dir)
                    run = run_managed(argv, cwd=scratch, env=env, scratch=scratch, hard_timeout_s=self._timeout, stdin_bytes=ndjson_in, name="claude")
                    stdout, stderr = run.stdout_path.read_text(encoding="utf-8", errors="replace"), run.stderr_path.read_text(encoding="utf-8", errors="replace")
            except (FileNotFoundError, PermissionError) as exc:
                state = RequestState.FAILED_FATAL
                raise Misconfigured(f"Claude Code CLI binary {self._claude_bin!r} could not be executed: {exc}") from exc

            err: Unavailable | None = None
            if run.timed_out:
                err = Unavailable(f"Claude Code CLI timed out after {self._timeout:.1f}s")
            elif run.returncode == 0:
                try:
                    text, observed, usage = _parse_claude_stream_json(stdout, default_model=self.model_id)
                    state = RequestState.SUCCEEDED
                    return ModelCompletion(text=text, requested_model=self.model_id, observed_model=observed, finish_reason="stop", usage=usage, latency_s=time.monotonic() - t0)
                except Misconfigured:
                    state = RequestState.FAILED_FATAL
                    raise
                except Unavailable as exc:
                    err = exc
            else:
                detail = (stderr or stdout or "").strip()[:300]
                if any(m in detail.lower() for m in _CLAUDE_CODE_CONFIG_MARKERS):
                    state = RequestState.FAILED_FATAL
                    raise Misconfigured(f"Claude Code CLI exited {run.returncode}: {detail}")
                err = Unavailable(f"Claude Code CLI exited {run.returncode}: {detail}")

            if attempt < self._retries:
                state = RequestState.BACKOFF
                _retry_wait(min(30.0, self._retry_backoff * 2**attempt))
                attempt, state = attempt + 1, RequestState.SENDING
                continue
            state = RequestState.FAILED_RETRYABLE
            assert err is not None
            raise err
        raise AssertionError("unreachable")


# -- Protocol inference, factory, single-owner `open_role_clients`, and proxy client -------


@dataclass(frozen=True)
class RoleBinding:
    """Resolved per-role connection specification consumed by `open_role_clients`."""

    model: str
    protocol: str = "auto"
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = ""
    timeout: float = MODEL_TIMEOUT_S
    retries: int = 2
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    allow_default_key_on_custom_url: bool = False


def infer_protocol(model_id: str, base_url: str = "") -> str:
    """Infer wire protocol (`'claude-code'`, `'anthropic'`, `'gemini'`, or `'openai'`)."""
    m_low = model_id.strip().lower()
    if m_low == "claude-code" or m_low.startswith(("claude-code:", "claude-code/")):
        return "claude-code"
    if url_low := base_url.strip().lower():
        return "anthropic" if "anthropic.com" in url_low else ("gemini" if "generativelanguage.googleapis.com" in url_low else "openai")
    if m_low.startswith(("anthropic/", "claude-")):
        return "anthropic"
    return "gemini" if m_low.startswith(("google/", "gemini/", "gemini-")) else "openai"


def _resolve_http_auth(proto: str, model: str, base_url: str, api_key: str, api_key_env: str, allow_default: bool, *, strict_env: bool) -> tuple[str, str]:
    eff_url, key = base_url.strip(), api_key
    if not key and api_key_env:
        key = os.environ.get(api_key_env, "").strip()
        if strict_env and not key:
            raise Misconfigured(f"role {model!r} requires environment variable {api_key_env!r}, which is not set")
    elif not key and (allow_default or is_official_endpoint(proto, eff_url) or (proto == "openai" and not eff_url)):
        env_names = {"anthropic": ("ANTHROPIC_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "openai": ("OPENAI_API_KEY",)}
        key = next((v for n in env_names.get(proto, ()) if (v := os.environ.get(n, "").strip())), "")
    if proto == "openai" and not eff_url:
        eff_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    return eff_url, key


def make_model_client(model_id: str, *, protocol: str = "auto", base_url: str = "", api_key: str = "", api_key_env: str = "", timeout: float = MODEL_TIMEOUT_S, retries: int = 2, extra_headers: Mapping[str, str] | None = None, transport: httpx.BaseTransport | None = None, allow_default_key_on_custom_url: bool = False, max_concurrency: int = 4, claude_bin: str | None = None) -> ModelClient:
    """Build an OpenAI, Anthropic, Gemini, or Claude Code CLI `ModelClient` with zero extra SDK dependencies."""
    clean_model = str(model_id).strip()
    if not clean_model:
        raise Misconfigured("make_model_client requires a non-empty model_id")
    proto = infer_protocol(clean_model, base_url) if protocol in ("", "auto") else protocol.strip().lower()
    if proto == "claude-code":
        return ClaudeCodeClient(clean_model, timeout=timeout, retries=retries, max_concurrency=max_concurrency, claude_bin=claude_bin)
    if proto not in ("openai", "anthropic", "gemini"):
        raise Misconfigured(f"unsupported model protocol {protocol!r}; expected 'auto', 'openai', 'anthropic', 'gemini', or 'claude-code'")
    eff_url, key = _resolve_http_auth(proto, clean_model, base_url, api_key, api_key_env, allow_default_key_on_custom_url, strict_env=False)
    common = {"api_key": key, "timeout": timeout, "retries": retries, "extra_headers": extra_headers, "transport": transport}
    if proto == "anthropic":
        return AnthropicClient(clean_model, base_url=eff_url or AnthropicClient.DEFAULT_BASE_URL, **common)
    if proto == "gemini":
        return GeminiClient(clean_model, base_url=eff_url or GeminiClient.DEFAULT_BASE_URL, **common)
    eff_base = eff_url or OpenAIResponsesClient.DEFAULT_BASE_URL
    # A URL that names its endpoint is taken at its word. Other services copy Chat Completions, so only OpenAI's own
    # address switches to Responses, and only for the models that need it.
    named = eff_base.rstrip("/").endswith(("/chat/completions", "/responses"))
    responses = eff_base.rstrip("/").endswith("/responses") if named else is_official_endpoint("openai", eff_base) and _is_openai_reasoning_model(clean_model)
    openai_client = OpenAIResponsesClient if responses else OpenAICompatibleClient
    return openai_client(clean_model.removeprefix("openai/") if "api.openai.com" in eff_base.lower() else clean_model, base_url=eff_base, **common)


@contextlib.contextmanager
def open_role_clients(bindings: Mapping[str, str | RoleBinding], *, needed_roles: Iterable[str] | None = None, base_url: str = "", api_key_env: str = "", timeout: float = MODEL_TIMEOUT_S, retries: int = 2, allow_default_key_on_custom_url: bool = False, transport: httpx.BaseTransport | None = None, claude_bin: str | None = None) -> Iterator[dict[str, ModelClient]]:
    """Single-owner factory opening deduplicated, context-managed `ModelClient`s for bound roles."""
    needed = set(needed_roles) if needed_roles is not None else None
    pool: dict[tuple[Any, ...], ModelClient] = {}
    opened: dict[str, ModelClient] = {}
    with contextlib.ExitStack() as stack:
        for role_name, raw in bindings.items():
            if needed is not None and role_name not in needed:
                continue
            spec = raw if isinstance(raw, RoleBinding) else RoleBinding(model=str(raw).strip(), base_url=base_url, api_key_env=api_key_env, timeout=timeout, retries=retries, allow_default_key_on_custom_url=allow_default_key_on_custom_url)
            eff_url_in, eff_env = (spec.base_url or base_url).strip(), (spec.api_key_env or api_key_env).strip()
            proto = infer_protocol(spec.model, eff_url_in) if spec.protocol in ("", "auto") else spec.protocol.strip().lower()
            allow_default = spec.allow_default_key_on_custom_url or allow_default_key_on_custom_url
            if proto == "claude-code":
                eff_url, key = "", ""
            else:
                eff_url, key = _resolve_http_auth(proto, spec.model, eff_url_in, spec.api_key, eff_env, allow_default, strict_env=True)
                if not eff_url and not key:
                    raise Misconfigured(f"role {role_name!r} ({spec.model}) has no API key: set {proto.upper()}_API_KEY, or name another variable with --role-api-key-env")
            hdr_key = tuple(sorted((str(k), str(v)) for k, v in spec.extra_headers.items()))
            ckey = (proto, eff_url, eff_env, hash_api_key(key), spec.model, spec.timeout, spec.retries, hdr_key)
            if ckey not in pool:
                client = make_model_client(spec.model, protocol=proto, base_url=eff_url, api_key=key, timeout=spec.timeout, retries=spec.retries, extra_headers=spec.extra_headers or None, transport=transport, allow_default_key_on_custom_url=allow_default, claude_bin=claude_bin)
                pool[ckey] = stack.enter_context(client)  # type: ignore[arg-type]
            opened[role_name] = pool[ckey]
        yield opened


class ProxyModelClient:
    """Zero-secret `ModelClient` routing completions to a coordinator-hosted `LoopbackProxy` by role header."""

    def __init__(self, proxy_url: str, role: str, model_id: str, *, benchmark: str = "", auth_token: str = "", retries: int = 0, retry_backoff: float = 0.1, **kwargs: Any) -> None:
        clean_role = str(role).strip()
        if not clean_role:
            raise Misconfigured("ProxyModelClient requires a non-empty role name")
        self.proxy_url, self.role, self.benchmark, self.model_id = str(proxy_url).strip().rstrip("/"), clean_role, str(benchmark).strip(), str(model_id).strip()
        extra = {"X-BenchRunner-Role": self.role, **({"X-BenchRunner-Benchmark": self.benchmark} if self.benchmark else {})}
        self._client = OpenAICompatibleClient(self.model_id, base_url=self.proxy_url, api_key=auth_token, retries=retries, retry_backoff=retry_backoff, extra_headers=extra, **kwargs)
        self._client._use_limits = False  # coordinator owns the upstream quota

    def __repr__(self) -> str:
        return f"ProxyModelClient(proxy_url={self.proxy_url!r}, role={self.role!r}, model_id={self.model_id!r})"

    def complete(self, request: ModelRequest) -> ModelCompletion:
        return self._client.complete(request if request.role == self.role else request.model_copy(update={"role": self.role}))

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ProxyModelClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


__all__ = [
    "AnthropicClient", "ClaudeCodeClient", "GeminiClient", "OpenAICompatibleClient", "OpenAIResponsesClient", "ProxyModelClient",
    "RequestState", "RoleBinding", "current_role_clients", "infer_protocol", "is_official_endpoint",
    "judge_for_role", "make_model_client", "open_role_clients", "output_cap_field", "parse_claude_code_spec",
    "role_client", "using_role_clients",
]
