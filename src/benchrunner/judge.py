"""Judge & auxiliary-role integrity guards plus deterministic cached rubric/pairwise judging.

Enforces three production invariants:
1. Self-judging is refused by default on any declared `grading=True` role (comparing
   normalized underlying engine identity regardless of provider route).
2. Official-judge divergence and opt-in self-judging ALWAYS produce explicit disclosure
   banners in reports.
3. Native rubric/pairwise judges run at temperature=0, cache by `(model_id, prompt_sha256)`,
   support position-swap tie handling, and raise `ScoringError` on parse failure (never 0.0).

A benchmark whose upstream evaluator defines its own judge prompt uses `RubricJudge.ask`: the adapter
sends that prompt verbatim and parses the reply by upstream's rule, so the JSON envelope of
`grade_rubric` / `grade_pairwise` never stands between the judge and the upstream scoring formula.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from .types import (
    Misconfigured,
    ModelClient,
    ModelRequest,
    ModelRole,
    ScoringError,
    TokenLogprob,
    Usage,
    canonical_json,
    normalize_model_id,
)


class SelfJudgingError(ValueError):
    """Raised at plan time when focal solver and a grading role resolve to the same engine."""


@dataclass(frozen=True)
class JudgeDisclosure:
    """Explicit comparability or self-judging notice surfaced alongside benchmark scores."""

    benchmark: str
    role: str
    kind: str
    """`self_judging` | `judge_diverges_from_official` | `unpinned_focal_model`."""
    message: str


_SNAPSHOT_SUFFIX_RE = re.compile(r"-(?:20\d{2}[-.]?\d{2}[-.]?\d{2}|\d{8}|latest|preview|exp|v\d+(?:\.\d+)?)$")
_CLAUDE_TIER_ALIASES = frozenset({"claude-sonnet", "claude-opus", "claude-haiku"})
_CLAUDE_LEGACY_TIER_RE = re.compile(r"^claude-\d+(?:[.-]\d+)*-(sonnet|opus|haiku)$")


def _base_engine_id(norm_model: str) -> str:
    """Strip trailing dated/alias snapshot suffixes (`gpt-4o-2024-08-06` -> `gpt-4o`) without conflating tiers (`-mini`)."""
    cur = norm_model
    while True:
        nxt = _SNAPSHOT_SUFFIX_RE.sub("", cur)
        if nxt == cur or not nxt:
            return cur
        cur = nxt


def _matches_claude_alias(alias: str, other: str) -> bool:
    if alias not in _CLAUDE_TIER_ALIASES:
        return False
    tier = alias.removeprefix("claude-")
    if other.startswith(f"{alias}-") and other[len(alias) + 1 : len(alias) + 2].isdigit():
        return True
    match = _CLAUDE_LEGACY_TIER_RE.match(other)
    return match is not None and match.group(1) == tier


def _same_underlying_model(focal_norm: str, bound_norm: str) -> bool:
    if focal_norm == bound_norm:
        return True
    base_f = _base_engine_id(focal_norm)
    base_b = _base_engine_id(bound_norm)
    if base_f == base_b:
        return True
    return _matches_claude_alias(base_f, base_b) or _matches_claude_alias(base_b, base_f)


def validate_role_bindings(
    benchmark_name: str,
    focal_model: str,
    roles: Sequence[ModelRole],
    bindings: Mapping[str, str],
    *,
    allow_self_judging: bool = False,
) -> list[JudgeDisclosure]:
    """Validate auxiliary model bindings at plan time, refusing self-judging unless explicitly overridden."""
    disclosures: list[JudgeDisclosure] = []
    focal_norm = normalize_model_id(focal_model) if focal_model else ""
    for role in roles:
        bound = bindings.get(role.name, "")
        if not bound:
            raise ValueError(f"benchmark {benchmark_name!r} requires model role {role.name!r} to be bound explicitly")
        bound_norm = normalize_model_id(bound)
        if role.grading:
            if not focal_norm:
                disclosures.append(
                    JudgeDisclosure(
                        benchmark_name,
                        role.name,
                        "unpinned_focal_model",
                        f"{benchmark_name}: focal model id is unpinned; self-judging check against {role.name}={bound} could not verify independence.",
                    )
                )
            elif _same_underlying_model(focal_norm, bound_norm):
                if not allow_self_judging:
                    raise SelfJudgingError(
                        f"refusing self-judging on {benchmark_name!r}: focal model {focal_model!r} and grading role "
                        f"{role.name}={bound!r} resolve to the same engine ({_base_engine_id(focal_norm)!r}). "
                        "Bind a distinct judge model or pass allow_self_judging=True."
                    )
                disclosures.append(
                    JudgeDisclosure(
                        benchmark_name,
                        role.name,
                        "self_judging",
                        f"WARNING ({benchmark_name}): self-judging enabled ({focal_model} judged by {role.name}={bound}).",
                    )
                )
        if role.official_model and normalize_model_id(role.official_model) != bound_norm:
            disclosures.append(
                JudgeDisclosure(
                    benchmark_name,
                    role.name,
                    "judge_diverges_from_official",
                    f"{benchmark_name}: {role.name} bound to {bound!r} (upstream official: {role.official_model!r}); not directly leaderboard-comparable.",
                )
            )
    return disclosures


class RubricVerdict(BaseModel):
    """Structured output required from a deterministic rubric judge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    score: float
    reason: str = ""
    observed_model: str = ""
    usage: Usage = Usage()


class PairwiseVerdict(BaseModel):
    """Structured output from a position-swap-verified pairwise judge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    winner: str
    """`A`, `B`, or `tie` (always `tie` when swapped presentation disagrees)."""
    score: float
    """1.0 for A, 0.0 for B, 0.5 for tie."""
    swapped_agreed: bool
    usage: Usage = Usage()


class JudgeReply(BaseModel):
    """Raw text returned for an upstream judge prompt, for the adapter to parse by upstream's rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    observed_model: str = ""
    usage: Usage = Usage()
    logprobs: tuple[TokenLogprob, ...] = ()
    """Token log-probabilities, when `ask` set `top_logprobs` and the judge endpoint returned them."""


class _JudgeCache:
    """Thread-safe WAL-mode SQLite content-addressed cache with per-key in-flight deduplication."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        try:
            self._conn: sqlite3.Connection | None = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.execute("CREATE TABLE IF NOT EXISTS judge_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._conn.commit()
        except sqlite3.Error as exc:
            raise ScoringError(f"failed to open judge cache {path}: {exc}") from exc

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if self._conn is None:
                raise ScoringError("judge cache is closed")
            try:
                row = self._conn.execute("SELECT value FROM judge_cache WHERE key = ?", (key,)).fetchone()
            except sqlite3.Error as exc:
                raise ScoringError(f"judge cache read error: {exc}") from exc
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Mapping[str, Any]) -> None:
        with self._lock:
            if self._conn is None:
                raise ScoringError("judge cache is closed")
            try:
                self._conn.execute("INSERT OR REPLACE INTO judge_cache (key, value) VALUES (?, ?)", (key, canonical_json(dict(value))))
                self._conn.commit()
            except sqlite3.Error as exc:
                raise ScoringError(f"judge cache write error: {exc}") from exc

    def get_or_compute(self, key: str, compute: Callable[[], tuple[dict[str, Any], Usage]]) -> tuple[dict[str, Any], Usage]:
        """Return cached entry or compute once across concurrent threads sharing `key`."""
        while True:
            with self._lock:
                if self._conn is None:
                    raise ScoringError("judge cache is closed")
                try:
                    row = self._conn.execute("SELECT value FROM judge_cache WHERE key = ?", (key,)).fetchone()
                except sqlite3.Error as exc:
                    raise ScoringError(f"judge cache read error: {exc}") from exc
                if row is not None:
                    return json.loads(row[0]), Usage(cache_hits=1)
                wait_ev = self._inflight.get(key)
                if wait_ev is None:
                    my_ev = threading.Event()
                    self._inflight[key] = my_ev
                    break
            wait_ev.wait()
        try:
            entry, usage = compute()
            self.put(key, entry)
            return entry, usage
        finally:
            with self._lock:
                ev = self._inflight.pop(key, None)
            if ev is not None:
                ev.set()

    def close(self) -> None:
        with self._lock:
            conn = self._conn
            self._conn = None
            for ev in self._inflight.values():
                ev.set()
            self._inflight.clear()
            if conn is not None:
                conn.close()


class RubricJudge:
    """Deterministic JSON rubric & position-swapped pairwise judge over any `ModelClient`."""

    def __init__(
        self,
        client: ModelClient,
        *,
        cache_path: Path | None = None,
        seed: int | None = 0,
        role: str = "judge",
        _shared_cache: _JudgeCache | None = None,
    ) -> None:
        self.client = client
        self.seed = seed
        self.role = role
        if _shared_cache is not None:
            self._cache: _JudgeCache | None = _shared_cache
            self._owns_cache = False
            self._finalizer: weakref.finalize | None = None
        elif cache_path is not None:
            self._cache = _JudgeCache(cache_path)
            self._owns_cache = True
            self._finalizer = weakref.finalize(self, self._cache.close)
        else:
            self._cache = None
            self._owns_cache = False
            self._finalizer = None

    def close(self) -> None:
        if self._owns_cache and self._cache is not None:
            if self._finalizer is not None:
                self._finalizer.detach()
            self._cache.close()

    def __enter__(self) -> RubricJudge:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @staticmethod
    def _validated(parsed, pairwise):
        if not isinstance(parsed, dict):
            raise ScoringError("expected JSON object")
        if pairwise:
            if parsed.get("winner") not in ("A", "B", "tie"):
                raise ScoringError("invalid pairwise winner")
        else:
            value = parsed.get("score")
            if type(parsed.get("passed")) is not bool or type(value) not in (int, float) or not 0 <= value <= 1:
                raise ScoringError("invalid rubric verdict")
        return parsed

    def _call_json(self, system: str, user: str, *, pairwise: bool = False) -> tuple[dict[str, Any], str, Usage]:
        key_src = canonical_json({"model": self.client.model_id, "system": system, "user": user, "seed": self.seed})
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()

        def _compute() -> tuple[dict[str, Any], Usage]:
            req = ModelRequest(
                messages=({"role": "system", "content": system}, {"role": "user", "content": user}),
                model=self.client.model_id,
                temperature=0.0,
                seed=self.seed,
                role=self.role,
            )
            try:
                comp = self.client.complete(req)
            except (ScoringError, Misconfigured):
                raise
            except Exception as exc:
                raise ScoringError(f"judge {self.client.model_id!r} call failed: {exc}") from exc
            raw = comp.text.strip()
            if raw.startswith("```"):
                lines = raw.splitlines()
                raw = "\n".join(line for line in lines[1:] if not line.strip().startswith("```")).strip()
            try:
                parsed = json.loads(raw)
            except Exception as exc:
                raise ScoringError(f"judge {self.client.model_id!r} returned non-JSON output: {exc}") from exc
            self._validated(parsed, pairwise)
            observed = comp.observed_model or self.client.model_id
            return {"parsed": parsed, "observed_model": observed}, comp.usage

        if self._cache is not None:
            entry, usage = self._cache.get_or_compute(digest, _compute)
            return self._validated(entry["parsed"], pairwise), entry.get("observed_model", self.client.model_id), usage
        entry, usage = _compute()
        return entry["parsed"], entry["observed_model"], usage

    def ask(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        top_logprobs: int | None = None,
        sample: int = 0,
    ) -> JudgeReply:
        """Send an upstream judge prompt exactly as given and return the judge's reply text unparsed.

        The adapter owns the prompt (upstream's template, verbatim) and the parsing (upstream's rule,
        including what upstream does with a reply it cannot parse). `temperature`, `max_tokens` and
        `response_format` (structured outputs) take the upstream evaluator's values; `top_logprobs` asks for
        token log-probabilities, for evaluators that weigh a verdict by them (`JudgeReply.logprobs` stays
        empty when the bound endpoint returns none, and the adapter decides what that means). `sample` separates
        draws of the same prompt in the cache, for evaluators that sample a judge several times or ask
        again after an unparseable reply.
        """
        sent = tuple({str(k): v for k, v in message.items()} for message in messages)
        key_src = canonical_json(
            {
                "kind": "ask",
                "model": self.client.model_id,
                "messages": sent,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": dict(response_format) if response_format is not None else None,
                "top_logprobs": top_logprobs,
                "seed": self.seed,
                "sample": sample,
            }
        )
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()

        def _compute() -> tuple[dict[str, Any], Usage]:
            req = ModelRequest(
                messages=sent,
                model=self.client.model_id,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=self.seed,
                response_format=dict(response_format) if response_format is not None else None,
                top_logprobs=top_logprobs,
                role=self.role,
            )
            try:
                comp = self.client.complete(req)
            except (ScoringError, Misconfigured):
                raise
            except Exception as exc:
                raise ScoringError(f"judge {self.client.model_id!r} call failed: {exc}") from exc
            observed = comp.observed_model or self.client.model_id
            return {"text": comp.text, "observed_model": observed, "logprobs": [lp.model_dump() for lp in comp.logprobs]}, comp.usage

        if self._cache is not None:
            entry, usage = self._cache.get_or_compute(digest, _compute)
        else:
            entry, usage = _compute()
        return JudgeReply(
            text=entry["text"],
            observed_model=entry.get("observed_model", self.client.model_id),
            usage=usage,
            logprobs=tuple(TokenLogprob(**lp) for lp in entry.get("logprobs", ())),
        )

    def grade_rubric(self, prompt: str, response: str, rubric: str) -> RubricVerdict:
        """Grade one candidate response against a rubric; raises `ScoringError` on invalid schema."""
        system = 'You are an impartial benchmark grader. Return ONLY JSON: {"passed": bool, "score": float_0_to_1, "reason": str}.'
        user = f"# Task\n{prompt}\n\n# Rubric\n{rubric}\n\n# Candidate Response\n{response}"
        parsed, observed, usage = self._call_json(system, user)
        score_val = float(parsed["score"])
        return RubricVerdict(
            passed=bool(parsed["passed"]),
            score=score_val,
            reason=str(parsed.get("reason", "")),
            observed_model=observed,
            usage=usage,
        )

    def grade_pairwise(self, prompt: str, candidate_a: str, candidate_b: str, criteria: str, *, swap: bool = True) -> PairwiseVerdict:
        """Compare A vs B with optional position-swap bias neutralization (disagreement -> tie)."""
        system = 'You are an impartial pairwise benchmark grader. Return ONLY JSON: {"winner": "A" | "B" | "tie", "reason": str}.'

        def _one(first: str, second: str) -> tuple[str, Usage]:
            user = f"# Task\n{prompt}\n\n# Criteria\n{criteria}\n\n# Response A\n{first}\n\n# Response B\n{second}"
            parsed, _, usage = self._call_json(system, user, pairwise=True)
            w = str(parsed.get("winner", "")).strip()
            if w not in ("A", "B", "tie"):
                raise ScoringError(f"pairwise judge returned invalid winner {w!r}")
            return w, usage

        w1, u1 = _one(candidate_a, candidate_b)
        if not swap:
            score_val = 1.0 if w1 == "A" else (0.0 if w1 == "B" else 0.5)
            return PairwiseVerdict(winner=w1, score=score_val, swapped_agreed=True, usage=u1)
        w2_raw, u2 = _one(candidate_b, candidate_a)
        w2 = "B" if w2_raw == "A" else ("A" if w2_raw == "B" else "tie")
        agreed = w1 == w2
        final = w1 if agreed else "tie"
        score_val = 1.0 if final == "A" else (0.0 if final == "B" else 0.5)
        return PairwiseVerdict(winner=final, score=score_val, swapped_agreed=agreed, usage=u1 + u2)
