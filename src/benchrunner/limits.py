"""Admission for a shared provider quota. No credentials, prompts or response objects are retained."""

from __future__ import annotations

import contextlib
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from datetime import datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum

import httpx

from .context import current_trial_context
from .types import Unavailable

_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|[dhms])")
SHARED_BACKOFF = frozenset({408, 429, 503})
_DEFAULT_BACKOFF = 0.5


class LimitPhase(StrEnum):
    """Explicit congestion-control phase for a shared provider quota."""

    SLOW_START = "slow_start"
    AIMD = "aimd"
    COOLDOWN = "cooldown"


_VALID_LIMIT_TRANSITIONS: dict[LimitPhase, frozenset[LimitPhase]] = {
    LimitPhase.SLOW_START: frozenset({LimitPhase.COOLDOWN}),
    LimitPhase.COOLDOWN: frozenset({LimitPhase.AIMD, LimitPhase.COOLDOWN}),
    LimitPhase.AIMD: frozenset({LimitPhase.COOLDOWN}),
}


def retry_delay(value: str) -> float | None:
    """Seconds, OpenAI compound intervals, RFC 3339 reset times or HTTP dates."""
    value = value.strip()
    if not value or len(value) > 100:
        return None
    try:
        if re.fullmatch(r"\d+(?:\.\d+)?", value):
            return float(value)
        if value.endswith(("s", "h", "m", "d")):
            parts = _DURATION.findall(value)
            if "".join(n + unit for n, unit in parts) == value:
                return sum(float(n) * _UNITS[unit] for n, unit in parts)
        stamp = datetime.fromisoformat(value) if "T" in value and value[0].isdigit() else parsedate_to_datetime(value)
        if stamp.tzinfo is not None:
            return max(0.0, stamp.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return None


def _tokens(response: httpx.Response) -> tuple[int, int]:
    try:
        usage = response.json()["usage"]
        incoming = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        outgoing = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        return max(0, incoming), max(0, outgoing)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return 0, 0


def _pacing(
    response: httpx.Response,
    outstanding: int,
    *,
    ema_tokens: tuple[int, int] = (0, 0),
) -> tuple[float, float]:
    """Time to next start and expiry. Reserve a request's observed (or EMA) cost for each outstanding call."""
    headers = response.headers
    interval = expiry = 0.0
    tokens: tuple[int, int] | None = None
    for kind in ("requests", "tokens", "project-tokens", "input-tokens", "output-tokens"):
        for pattern in (f"x-ratelimit-{{}}-{kind}", f"anthropic-ratelimit-{kind}-{{}}"):
            remaining = headers.get(pattern.format("remaining"), "")
            if not remaining.isdecimal() or len(remaining) > 18:
                continue
            reset = retry_delay(headers.get(pattern.format("reset"), ""))
            if not reset:
                continue
            cost = 1
            if kind != "requests":
                if tokens is None:
                    obs = _tokens(response)
                    tokens = obs if (obs[0] or obs[1]) else ema_tokens
                cost = max(1, {"input-tokens": tokens[0], "output-tokens": tokens[1]}.get(kind, sum(tokens)))
            rem_int = int(remaining)
            calls = rem_int // cost - outstanding
            # OpenAI's continuous token-bucket reset can take minutes; estimate per-request refill from capacity.
            # Anthropic's headers report fixed/rolling window remaining directly, so remaining < cost must wait reset.
            capacity = headers.get(pattern.format("limit"), "")
            if not pattern.startswith("anthropic-") and capacity.isdecimal() and len(capacity) <= 18:
                refill = (int(capacity) - rem_int) // cost
                calls = max(calls, refill)
            spacing = reset / max(1, calls)
            if spacing > interval:
                interval, expiry = spacing, reset
    return interval, expiry


class ProviderLimit:
    """Share one instance across threads using the same quota, including HTTP and opaque solver calls."""

    def __init__(self, *, initial_limit: int = 4, max_limit: int | None = None) -> None:
        if initial_limit < 1:
            raise ValueError("initial_limit must be >= 1")
        if max_limit is not None and max_limit < 1:
            raise ValueError("max_limit must be >= 1 or None")
        self._condition = threading.Condition()
        self._queue: deque[object] = deque()
        self._active = self._epoch = self._successes = 0
        self._max_limit = max_limit
        self._limit = min(initial_limit, max_limit) if max_limit is not None else initial_limit
        self._phase = LimitPhase.SLOW_START
        self._rejected = self._probe_every = 0
        self._ready = self._interval = self._expires = 0.0
        self._ema_in = 0.0
        self._ema_out = 0.0

    @property
    def phase(self) -> LimitPhase:
        with self._condition:
            return self._phase

    @property
    def limit(self) -> int:
        with self._condition:
            return self._limit

    @property
    def max_limit(self) -> int | None:
        return self._max_limit

    @property
    def active(self) -> int:
        with self._condition:
            return self._active

    def _cap(self, value: int) -> int:
        return min(self._max_limit, value) if self._max_limit is not None else value

    def _transition(self, new_phase: LimitPhase) -> None:
        if new_phase not in _VALID_LIMIT_TRANSITIONS[self._phase]:
            raise ValueError(f"invalid ProviderLimit transition: {self._phase} -> {new_phase}")
        self._phase = new_phase

    def _admit(self, timeout: float) -> int:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("expected a positive finite timeout")
        ctx = current_trial_context()
        scope = ctx.trial_scope if ctx is not None else None
        cancel = ctx.cancel_event if ctx is not None else None
        ticket = object()
        queued = False
        deadline = time.monotonic() + timeout
        with self._condition, contextlib.ExitStack() as stack:
            self._queue.append(ticket)
            try:
                while True:
                    if ctx is not None and ctx.cancelled():
                        raise Unavailable("cancelled while waiting for provider")
                    now = time.monotonic()
                    if ctx is not None and ctx.expired():
                        raise Unavailable("trial deadline reached while waiting for provider")
                    if now >= deadline or self._ready > deadline:
                        raise Unavailable("provider admission would exceed the request timeout")
                    head = self._queue[0] is ticket and self._active < self._limit
                    if head and now >= self._ready:
                        if self._phase is LimitPhase.COOLDOWN:
                            self._transition(LimitPhase.AIMD)
                        self._active += 1
                        if now < self._expires:
                            self._ready = min(self._expires, now + self._interval)
                        return self._epoch
                    if scope is not None and not queued:
                        stack.enter_context(scope.waiting())
                        queued = True
                    wake = self._ready if head else deadline
                    if ctx is not None and ctx.deadline is not None:
                        wake = min(wake, ctx.deadline)
                    self._condition.wait(min(wake - now, 0.1 if (scope is not None or cancel is not None) else threading.TIMEOUT_MAX))
            finally:
                self._queue.remove(ticket)
                self._condition.notify_all()

    def _reject(self, epoch: int, delay: float) -> None:
        now = time.monotonic()
        self._ready = max(self._ready, now + delay)
        if epoch == self._epoch:
            # A single rejected burst should cause only one multiplicative decrease.
            self._epoch += 1
            # Rebuild normally below the rejected ceiling, then space out probes at the boundary.
            self._probe_every = min(64, 2 * self._probe_every) if self._limit <= self._rejected else 8
            self._rejected = max(2, self._limit)
            self._limit = max(1, self._limit // 2)
            self._successes = 0
            self._transition(LimitPhase.COOLDOWN)
        elif delay > 0:
            self._transition(LimitPhase.COOLDOWN)

    def _release(self, epoch: int, success: bool) -> None:
        if (
            success
            and epoch == self._epoch
            and self._active >= self._limit
            and self._phase in (LimitPhase.SLOW_START, LimitPhase.AIMD)
        ):
            self._successes += 1
            threshold = self._probe_every if self._limit + 1 == self._rejected else 0
            if self._successes >= max(self._limit, threshold):
                # Slow-start before first congestion signal (4 -> 8 -> 16 -> ... up to max_limit),
                # then AIMD (+1) with spaced boundary probes once a ceiling has been observed.
                if self._phase is LimitPhase.SLOW_START:
                    self._limit = self._cap(self._limit * 2)
                else:
                    self._limit = self._cap(self._limit + 1)
                self._successes = 0
        self._active -= 1
        self._condition.notify_all()

    @contextlib.contextmanager
    def attempt(self, *, timeout: float = 120) -> Iterator[Callable[[float], None]]:
        """Admit an SDK or CLI call. Signal throttling immediately, even if the call later succeeds."""
        epoch = self._admit(timeout)
        closed = success = False

        def throttled(retry_after: float = _DEFAULT_BACKOFF) -> None:
            if not math.isfinite(retry_after) or retry_after < 0:
                raise ValueError("expected a nonnegative finite retry delay")
            with self._condition:
                if closed:
                    raise RuntimeError("provider attempt already finished")
                self._reject(epoch, retry_after)
                self._condition.notify_all()

        try:
            yield throttled
            success = True
        finally:
            with self._condition:
                closed = True
                self._release(epoch, success)

    def _observe(self, epoch: int, response: httpx.Response, backoff: float) -> None:
        code = response.status_code
        in_tok, out_tok = _tokens(response)
        if in_tok or out_tok:
            self._ema_in = float(in_tok) if self._ema_in == 0.0 else (0.7 * self._ema_in + 0.3 * in_tok)
            self._ema_out = float(out_tok) if self._ema_out == 0.0 else (0.7 * self._ema_out + 0.3 * out_tok)
        after = retry_delay(response.headers.get("retry-after", "")) if code in SHARED_BACKOFF else None
        if response.is_success or (code == 429 and after is None):
            now = time.monotonic()
            ema = (int(self._ema_in), int(self._ema_out))
            interval, expiry = _pacing(response, self._active - 1, ema_tokens=ema)
            if interval and (interval >= self._interval or now >= self._expires):
                self._interval = interval
                self._expires = now + expiry
                self._ready = max(self._ready, now + interval)
        if code in SHARED_BACKOFF:
            self._reject(epoch, after if after is not None else backoff)

    def send(self, request: Callable[[], httpx.Response], *, timeout: float = 120, backoff: float = _DEFAULT_BACKOFF) -> httpx.Response:
        """Admit one wire attempt. Time spent waiting is bounded separately from the transport timeout."""
        if not math.isfinite(backoff) or backoff < 0:
            raise ValueError("expected a nonnegative finite backoff")
        epoch = self._admit(timeout)
        response = None
        try:
            response = request()
            return response
        finally:
            with self._condition:
                try:
                    if response is None:
                        self._reject(epoch, 0)
                    else:
                        self._observe(epoch, response, backoff)
                finally:
                    self._release(epoch, response is not None and response.is_success)
