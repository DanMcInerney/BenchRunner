"""Per-trial OpenAI-compatible loopback HTTP proxy for upstream driver-owned loops.

Lets upstream harnesses (`tau-bench`, `AgentDojo`, `AppWorld`, `StateBench`, `DeepResearch`)
run unmodified inside isolated subprocesses pointing `OPENAI_BASE_URL` at `127.0.0.1:<port>`
with ZERO provider credentials in the child environment. Routes requests by
`X-BenchRunner-Role` header (or model alias `role:<name>`) to separate `ModelClient`s
(`focal`, `judge`, `counterparty`, `parser`) and captures typed `ModelCompletion`s.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .types import Misconfigured, ModelClient, ModelCompletion, ModelRequest, ToolSpec, Unavailable, Usage

_MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB request cap
_SOCKET_TIMEOUT_S = 30.0


def _read_http_body(rfile: Any, headers: Mapping[str, str], max_bytes: int = _MAX_BODY_BYTES) -> bytes:
    """Read an HTTP/1.1 request body supporting both Content-Length and Transfer-Encoding: chunked."""
    te = headers.get("Transfer-Encoding", "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = rfile.readline(128)
            if not size_line:
                raise ValueError("unexpected EOF in chunked body")
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size < 0:
                raise ValueError("negative chunk size")
            if chunk_size == 0:
                while True:
                    trailer = rfile.readline(1024)
                    if trailer in (b"", b"\r\n", b"\n"):
                        break
                break
            total += chunk_size
            if total > max_bytes:
                raise OverflowError(f"request body exceeds {max_bytes} bytes")
            data = rfile.read(chunk_size)
            if len(data) != chunk_size:
                raise ValueError("truncated chunk in chunked body")
            rfile.read(2)  # trailing CRLF
            chunks.append(data)
        return b"".join(chunks)
    length = int(headers.get("Content-Length", "0"))
    if length < 0:
        raise ValueError("negative Content-Length")
    if length > max_bytes:
        raise OverflowError(f"request body exceeds {max_bytes} bytes")
    return rfile.read(length) if length > 0 else b""


class LoopbackProxy:
    """Thread-safe OpenAI `/v1/chat/completions` router keeping keys out of benchmark drivers."""

    def __init__(
        self,
        clients: Mapping[str, ModelClient],
        *,
        benchmark_clients: Mapping[tuple[str, str], ModelClient] | None = None,
        default_role: str = "focal",
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str = "",
        token_scopes: Mapping[str, str] | None = None,
        max_history: int = 10_000,
    ) -> None:
        self._clients = dict(clients)
        self._benchmark_clients: dict[tuple[str, str], ModelClient] = dict(benchmark_clients or {})
        self._default_role = default_role
        self._host = host
        self._port = port
        self._auth_token = str(auth_token or "")
        self._token_scopes: dict[str, str] = {str(tok): str(bench) for tok, bench in (token_scopes or {}).items() if tok}
        self._lock = threading.Lock()
        self._history: deque[tuple[str, ModelCompletion]] = deque(maxlen=max(0, int(max_history)))
        self._usage_by_role: dict[str, Usage] = defaultdict(Usage)
        self._downgrades: list[tuple[str, str, str]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def register(self, role: str, client: ModelClient, *, benchmark: str = "") -> None:
        """Dynamically bind a global or per-benchmark role client on a running proxy."""
        with self._lock:
            if benchmark:
                self._benchmark_clients[(benchmark, role)] = client
            else:
                self._clients[role] = client

    def _resolve_client(self, role: str, benchmark: str = "") -> ModelClient | None:
        with self._lock:
            if benchmark:
                scoped = self._benchmark_clients.get((benchmark, role))
                if scoped is not None:
                    return scoped
            return self._clients.get(role)

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("LoopbackProxy is not running")
        h, p = self._httpd.server_address[:2]
        return f"http://{h}:{p}/v1"

    def usage(self, role: str | None = None) -> Usage:
        with self._lock:
            if role is not None:
                return self._usage_by_role.get(role, Usage())
            total = Usage()
            for u in self._usage_by_role.values():
                total = total + u
            return total

    def completions(self, role: str | None = None) -> list[ModelCompletion]:
        with self._lock:
            return [comp for r, comp in self._history if role is None or r == role]

    def downgrades(self) -> list[tuple[str, str, str]]:
        """Return `(role, requested_model, observed_model)` for every call where provider substituted models."""
        with self._lock:
            return list(self._downgrades)

    def start(self) -> LoopbackProxy:
        if self._httpd is not None:
            return self
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = _SOCKET_TIMEOUT_S

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _authenticate(self) -> tuple[bool, str | None]:
                """Return `(authorized, bound_benchmark)`. Scoped tokens enforce their coordinator-assigned benchmark."""
                if not parent._auth_token and not parent._token_scopes:
                    return True, None
                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    return False, None
                presented = auth[7:].strip()
                for tok, scope_bench in parent._token_scopes.items():
                    if hmac.compare_digest(presented, tok):
                        return True, scope_bench
                if parent._auth_token and hmac.compare_digest(presented, parent._auth_token):
                    return True, None
                return False, None

            def _send(self, code: int, payload: Any) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(int(code))
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    self._send(HTTPStatus.OK, {"ok": True})
                    return
                ok, _ = self._authenticate()
                if not ok:
                    self._send(HTTPStatus.UNAUTHORIZED, {"error": {"type": "Misconfigured", "message": "unauthorized"}})
                    return
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    with parent._lock:
                        data = [{"id": f"role:{r}", "object": "model", "owned_by": c.model_id} for r, c in parent._clients.items()]
                    self._send(HTTPStatus.OK, {"object": "list", "data": data})
                    return
                self._send(HTTPStatus.NOT_FOUND, {"error": {"message": f"unknown path {self.path!r}"}})

            def do_POST(self) -> None:
                ok, bound_benchmark = self._authenticate()
                if not ok:
                    self._send(HTTPStatus.UNAUTHORIZED, {"error": {"type": "Misconfigured", "message": "unauthorized"}})
                    return
                if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                    self._send(HTTPStatus.NOT_FOUND, {"error": {"message": f"unknown path {self.path!r}"}})
                    return
                try:
                    raw_body = _read_http_body(self.rfile, self.headers)
                except OverflowError as exc:
                    self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": {"message": str(exc)}})
                    return
                except ValueError as exc:
                    self._send(HTTPStatus.BAD_REQUEST, {"error": {"message": f"invalid request framing: {exc}"}})
                    return
                try:
                    body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception as exc:
                    self._send(HTTPStatus.BAD_REQUEST, {"error": {"message": f"invalid JSON: {exc}"}})
                    return
                if not isinstance(body, dict):
                    self._send(HTTPStatus.BAD_REQUEST, {"error": {"message": "request body must be a JSON object"}})
                    return

                model_field = str(body.get("model", ""))
                role = self.headers.get("X-BenchRunner-Role", "").strip()
                benchmark = bound_benchmark if bound_benchmark is not None else self.headers.get("X-BenchRunner-Benchmark", "").strip()
                if not role and model_field.startswith("role:"):
                    role = model_field.split(":", 1)[1].strip()
                if not role:
                    role = parent._default_role

                client = parent._resolve_client(role, benchmark)
                if client is None:
                    with parent._lock:
                        known = sorted(parent._clients)
                    self._send(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"type": "Misconfigured", "message": f"unbound role {role!r}; known: {known}"}},
                    )
                    return

                try:
                    raw_tools = body.get("tools") or ()
                    if not isinstance(raw_tools, list | tuple):
                        raise ValueError("tools must be a list")
                    tools: list[ToolSpec] = []
                    for raw_tool in raw_tools:
                        if not isinstance(raw_tool, Mapping):
                            raise ValueError("each tool must be a JSON object")
                        fn = raw_tool.get("function") if isinstance(raw_tool.get("function"), Mapping) else raw_tool
                        params = fn.get("parameters") or {}
                        if not isinstance(params, Mapping):
                            raise ValueError("tool parameters must be a JSON object")
                        tools.append(
                            ToolSpec(
                                name=str(fn.get("name", "")),
                                description=str(fn.get("description", "")),
                                parameters=dict(params),
                            )
                        )
                    raw_messages = body.get("messages") or ()
                    if not isinstance(raw_messages, list | tuple):
                        raise ValueError("messages must be a list")
                    raw_stop = body.get("stop")
                    stop_tuple = (
                        (raw_stop,)
                        if isinstance(raw_stop, str)
                        else (tuple(str(s) for s in raw_stop) if isinstance(raw_stop, list | tuple) else ())
                    )
                    req = ModelRequest(
                        messages=tuple(raw_messages),
                        model=client.model_id,
                        temperature=body.get("temperature"),
                        top_p=body.get("top_p"),
                        # A worker's client names the cap by its model's family (`roles.output_cap_field`).
                        max_tokens=body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens"),
                        reasoning_effort=body.get("reasoning_effort"),
                        stop=stop_tuple,
                        tools=tuple(tools),
                        seed=body.get("seed"),
                        response_format=body.get("response_format"),
                        top_logprobs=body.get("top_logprobs") if body.get("logprobs") else None,
                        role=role,
                    )
                except Exception as exc:
                    self._send(HTTPStatus.BAD_REQUEST, {"error": {"message": f"invalid chat completion request: {exc}"}})
                    return
                t0 = time.monotonic()
                try:
                    comp = client.complete(req)
                except Misconfigured as exc:
                    self._send(HTTPStatus.FORBIDDEN, {"error": {"type": "Misconfigured", "message": str(exc)}})
                    return
                except Unavailable as exc:
                    err_body: dict[str, Any] = {"error": {"type": "Unavailable", "message": str(exc)}}
                    if exc.usage is not None:
                        err_body["usage"] = {
                            "prompt_tokens": exc.usage.input_tokens,
                            "completion_tokens": exc.usage.output_tokens,
                            "total_tokens": exc.usage.input_tokens + exc.usage.output_tokens,
                            "requests": exc.usage.requests,
                            "cost_usd": exc.usage.cost_usd,
                            "cache_hits": exc.usage.cache_hits,
                        }
                    self._send(HTTPStatus.BAD_GATEWAY, err_body)
                    return
                except Exception as exc:
                    self._send(HTTPStatus.BAD_GATEWAY, {"error": {"message": f"{type(exc).__name__}: {exc}"}})
                    return
                if comp.latency_s == 0.0:
                    comp = comp.model_copy(update={"latency_s": time.monotonic() - t0})
                with parent._lock:
                    parent._usage_by_role[role] = parent._usage_by_role[role] + comp.usage
                    if comp.model_downgraded:
                        parent._downgrades.append((role, comp.requested_model, comp.observed_model))
                    if parent._history.maxlen:
                        parent._history.append((role, comp))

                message: dict[str, Any] = {"role": "assistant", "content": comp.text}
                if comp.tool_calls:
                    message["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in comp.tool_calls
                    ]
                usage_out: dict[str, Any] = {
                    "prompt_tokens": comp.usage.input_tokens,
                    "completion_tokens": comp.usage.output_tokens,
                    "total_tokens": comp.usage.input_tokens + comp.usage.output_tokens,
                    "requests": comp.usage.requests,
                }
                if comp.usage.cost_usd > 0.0:
                    usage_out["cost_usd"] = comp.usage.cost_usd
                if comp.usage.cache_hits > 0:
                    usage_out["cache_hits"] = comp.usage.cache_hits
                resp = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": comp.observed_model or client.model_id,
                    "choices": [{"index": 0, "message": message, "finish_reason": comp.finish_reason}],
                    "usage": usage_out,
                }
                if comp.logprobs:
                    resp["choices"][0]["logprobs"] = {
                        "content": [
                            {"token": lp.token, "logprob": lp.logprob, "top_logprobs": [{"token": t, "logprob": v} for t, v in lp.top.items()]}
                            for lp in comp.logprobs
                        ]
                    }
                self._send(HTTPStatus.OK, resp)

        class _ReuseServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._httpd = _ReuseServer((self._host, self._port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, name="benchrunner-proxy", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> LoopbackProxy:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()
