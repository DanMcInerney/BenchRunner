"""Thin HTTP client and `RemoteEnv` for solvers connecting to `BenchServer`."""

from __future__ import annotations

import time
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from .types import LimitStop, Observation, Outcome, Usage

_RETRYABLE_GET_STATUS = frozenset({502, 503, 504})


def _telemetry_body(
    *,
    status: str = "answered",
    error: str = "",
    error_kind: str = "",
    usage: Usage | None = None,
    seconds: float | None = None,
    exchanges: Sequence[Mapping[str, Any]] = (),
    requested_model: str = "",
    observed_model: str = "",
    termination: str | None = None,
    limit_stop: LimitStop | None = None,
    named_exception: str = "",
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "status": status,
        "error": error,
        "exchanges": [dict(e) for e in exchanges],
        "meta": dict(meta or {}),
    }
    if error_kind:
        body["error_kind"] = error_kind
    if seconds is not None:
        body["seconds"] = seconds
    if usage is not None:
        body["usage"] = usage.model_dump()
    if requested_model:
        body["requested_model"] = requested_model
    if observed_model:
        body["observed_model"] = observed_model
    if termination is not None:
        body["termination"] = termination
    if limit_stop is not None:
        body["limit_stop"] = limit_stop.model_dump()
    if named_exception:
        body["named_exception"] = named_exception
    return body


class BenchClient:
    """HTTP client targeting one benchmark URL (`http://127.0.0.1:<port>/b/<name>`)."""

    def __init__(
        self,
        benchmark_url: str,
        *,
        timeout: float = 120.0,
        max_connections: int = 100,
        retries: int = 2,
        retry_backoff: float = 0.2,
        auth_token: str = "",
    ) -> None:
        self.benchmark_url = benchmark_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.benchmark_url)
        self.origin = f"{parsed.scheme}://{parsed.netloc}"
        self._retries = max(0, int(retries))
        self._retry_backoff = max(0.0, float(retry_backoff))
        conn_cap = max(16, int(max_connections))
        limits = httpx.Limits(max_connections=conn_cap, max_keepalive_connections=conn_cap)
        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
        self._http = httpx.Client(timeout=timeout, limits=limits, headers=headers)

    def _get(self, url: str) -> httpx.Response:
        for attempt_idx in range(self._retries + 1):
            try:
                r = self._http.get(url)
                if r.status_code in _RETRYABLE_GET_STATUS and attempt_idx < self._retries:
                    if self._retry_backoff > 0:
                        time.sleep(min(5.0, self._retry_backoff * (2**attempt_idx)))
                    continue
                r.raise_for_status()
                return r
            except httpx.TransportError:
                if attempt_idx < self._retries:
                    if self._retry_backoff > 0:
                        time.sleep(min(5.0, self._retry_backoff * (2**attempt_idx)))
                    continue
                raise
        raise AssertionError("unreachable")

    def _post(self, url: str, *, json: Any) -> httpx.Response:
        for attempt_idx in range(self._retries + 1):
            try:
                r = self._http.post(url, json=json)
                r.raise_for_status()
                return r
            except httpx.ConnectError:
                if attempt_idx < self._retries:
                    if self._retry_backoff > 0:
                        time.sleep(min(5.0, self._retry_backoff * (2**attempt_idx)))
                    continue
                raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> BenchClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def info(self) -> dict[str, Any]:
        return self._get(f"{self.benchmark_url}/info").json()

    def samples(self) -> list[dict[str, Any]]:
        return self._get(f"{self.benchmark_url}/samples").json()

    def trials(self) -> list[dict[str, Any]]:
        return self._get(f"{self.benchmark_url}/trials").json()

    def get_trial(self, case_id: str) -> dict[str, Any]:
        return self._get(f"{self.benchmark_url}/trials/{urllib.parse.quote(case_id, safe='')}").json()

    def fetch_asset(self, path_or_url: str) -> bytes:
        url = path_or_url if path_or_url.startswith(("http://", "https://")) else f"{self.origin}{path_or_url}"
        return self._get(url).content

    def submit_closed(
        self,
        case_id: str,
        probs: Sequence[Sequence[float] | None] | None = None,
        *,
        choices: Sequence[Any] | None = None,
        repeat: int = 0,
        declined: Sequence[int] = (),
        status: str = "answered",
        error: str = "",
        error_kind: str = "",
        usage: Usage | None = None,
        seconds: float = 0.0,
        exchanges: Sequence[Mapping[str, Any]] = (),
        requested_model: str = "",
        observed_model: str = "",
        termination: str | None = None,
        limit_stop: LimitStop | None = None,
        named_exception: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "probs": [list(p) if p is not None else None for p in probs] if probs is not None else None,
            "declined": list(declined),
            "repeat": int(repeat),
            **_telemetry_body(
                status=status,
                error=error,
                error_kind=error_kind,
                usage=usage,
                seconds=seconds,
                exchanges=exchanges,
                requested_model=requested_model,
                observed_model=observed_model,
                termination=termination,
                limit_stop=limit_stop,
                named_exception=named_exception,
                meta=meta,
            ),
        }
        if choices is not None:
            body["choices"] = list(choices)
            if probs is None:
                body.pop("probs", None)
        return self._post(f"{self.benchmark_url}/trials/{urllib.parse.quote(case_id, safe='')}/submit", json=body).json()

    def submit_generate(
        self,
        case_id: str,
        text: str,
        *,
        repeat: int = 0,
        status: str = "answered",
        error: str = "",
        error_kind: str = "",
        usage: Usage | None = None,
        seconds: float = 0.0,
        exchanges: Sequence[Mapping[str, Any]] = (),
        requested_model: str = "",
        observed_model: str = "",
        termination: str | None = None,
        limit_stop: LimitStop | None = None,
        named_exception: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "text": text,
            "repeat": int(repeat),
            **_telemetry_body(
                status=status,
                error=error,
                error_kind=error_kind,
                usage=usage,
                seconds=seconds,
                exchanges=exchanges,
                requested_model=requested_model,
                observed_model=observed_model,
                termination=termination,
                limit_stop=limit_stop,
                named_exception=named_exception,
                meta=meta,
            ),
        }
        return self._post(f"{self.benchmark_url}/trials/{urllib.parse.quote(case_id, safe='')}/submit", json=body).json()

    def prepare_workspace(self, case_id: str, *, repeat: int = 0) -> dict[str, Any]:
        return self._post(f"{self.benchmark_url}/trials/{urllib.parse.quote(case_id, safe='')}/prepare", json={"repeat": int(repeat)}).json()

    def submit_workspace(
        self,
        case_id: str,
        session_id: str,
        *,
        solver_output: Any = None,
        status: str = "answered",
        error: str = "",
        error_kind: str = "",
        usage: Usage | None = None,
        seconds: float | None = None,
        exchanges: Sequence[Mapping[str, Any]] = (),
        requested_model: str = "",
        observed_model: str = "",
        termination: str | None = None,
        limit_stop: LimitStop | None = None,
        named_exception: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "session_id": session_id,
            "solver_output": solver_output,
            **_telemetry_body(
                status=status,
                error=error,
                error_kind=error_kind,
                usage=usage,
                seconds=seconds,
                exchanges=exchanges,
                requested_model=requested_model,
                observed_model=observed_model,
                termination=termination,
                limit_stop=limit_stop,
                named_exception=named_exception,
                meta=meta,
            ),
        }
        return self._post(f"{self.benchmark_url}/trials/{urllib.parse.quote(case_id, safe='')}/submit", json=body).json()

    def open_episode(self, case_id: str, *, sample: bool = False, repeat: int = 0) -> RemoteEnv:
        return RemoteEnv(self, case_id, sample=sample, repeat=repeat)


class RemoteEnv:
    """Implements `benchrunner.types.Env` against a `BenchServer` episode trial or sample."""

    def __init__(self, client: BenchClient, case_id: str, *, sample: bool = False, repeat: int = 0) -> None:
        self._client = client
        self.case_id = case_id
        self.sample = sample
        self.repeat = int(repeat)
        self.session_id: str = ""
        self.max_ticks: int = 60
        self.done: bool = False

    def _bucket(self) -> str:
        return "samples" if self.sample else "trials"

    def reset(self, seed: int = 0) -> Observation:
        url = f"{self._client.benchmark_url}/{self._bucket()}/{urllib.parse.quote(self.case_id, safe='')}/reset"
        data = self._client._post(url, json={"seed": seed, "repeat": self.repeat}).json()
        self.session_id = data["session_id"]
        self.max_ticks = int(data.get("max_ticks", 60))
        obs = Observation.from_dict(data["observation"])
        self.done = bool(data.get("done", not obs.has_actions))
        return obs

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        url = f"{self._client.benchmark_url}/{self._bucket()}/{urllib.parse.quote(self.case_id, safe='')}/step"
        data = self._client._post(url, json={"session_id": self.session_id, "choice": choice}).json()
        self.done = bool(data.get("done", False))
        return Observation.from_dict(data["observation"]), Outcome.from_dict(data["outcome"])

    def finish(
        self,
        *,
        status: str = "answered",
        error: str = "",
        error_kind: str = "",
        usage: Usage | None = None,
        seconds: float | None = None,
        exchanges: Sequence[Mapping[str, Any]] = (),
        requested_model: str = "",
        observed_model: str = "",
        termination: str | None = None,
        limit_stop: LimitStop | None = None,
        named_exception: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self._client.benchmark_url}/{self._bucket()}/{urllib.parse.quote(self.case_id, safe='')}/finish"
        body: dict[str, Any] = {
            "session_id": self.session_id,
            **_telemetry_body(
                status=status,
                error=error,
                error_kind=error_kind,
                usage=usage,
                seconds=seconds,
                exchanges=exchanges,
                requested_model=requested_model,
                observed_model=observed_model,
                termination=termination,
                limit_stop=limit_stop,
                named_exception=named_exception,
                meta=meta,
            ),
        }
        data = self._client._post(url, json=body).json()
        self.done = True
        return data
