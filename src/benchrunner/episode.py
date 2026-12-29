"""Sequential interactive simulator benchmarks inside the unified runner."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from .benchmark import Benchmark
from .context import TrialContext, current_trial_context, instantiate_env
from .dataset import Case, Source
from .runner import Work
from .score import Scale, SummaryFn, resolve_scale
from .types import (
    Declined,
    Env,
    FunctionSolver,
    InvalidOutput,
    LimitStop,
    ModelRole,
    Observation,
    Outcome,
    ScoringError,
    Solver,
    SolveResult,
    Truncated,
    Unavailable,
    UpstreamPin,
)

PolicyFn = Callable[[Any, Observation], str]
"""`(env, observation) -> choice id` for a pure-code upstream reference baseline."""


class EpisodePhase(StrEnum):
    NEW = "new"
    ACTIVE = "active"
    TERMINAL = "terminal"
    RESET_FAILED = "reset_failed"


class Trial:
    """The runner owns the seed, permitted actions, and reward history."""

    def __init__(self, env: Env, seed: int, max_ticks: int, *, ctx: TrialContext | None = None):
        self.env, self.seed, self.max_ticks = env, seed, max_ticks
        self.ctx = ctx
        self.trace: list[dict[str, Any]] = []
        self.score: float | None = None
        self.success = False
        self.phase = EpisodePhase.NEW

    @property
    def started(self) -> bool:
        return self.phase is not EpisodePhase.NEW

    @property
    def done(self) -> bool:
        return self.phase is EpisodePhase.TERMINAL

    def reset(self, seed: int) -> Observation:
        if self.started or seed != self.seed:
            raise InvalidOutput("episode requires one reset at the assigned seed")
        try:
            obs = self.env.reset(seed)
        except BaseException:
            self.phase = EpisodePhase.RESET_FAILED
            raise
        self.phase = EpisodePhase.ACTIVE if obs.has_actions and self.max_ticks > 0 else EpisodePhase.TERMINAL
        return obs

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self.phase is not EpisodePhase.ACTIVE:
            raise InvalidOutput(f"episode is not active (phase={self.phase.value})")
        ctx = self.ctx or current_trial_context()
        if ctx is not None:
            if ctx.expired():
                raise Truncated(
                    "trial exceeded wall_timeout_s",
                    limit_stop=LimitStop(name="wall_timeout", owner="harness", provenance="user"),
                )
            if ctx.cancelled():
                raise Unavailable("trial cancelled")
        obs, outcome = self.env.step(choice)
        self.trace.append({"tick": len(self.trace), "choice": choice, "note": outcome.note, "reward": outcome.reward, "done": outcome.done})
        if outcome.reward is not None:
            self.score = float(outcome.reward)
        if outcome.done:
            self.success = True if outcome.success is None else bool(outcome.success)
        if outcome.done or not obs.has_actions or len(self.trace) >= self.max_ticks:
            self.phase = EpisodePhase.TERMINAL
        return obs, outcome

    def metrics(self):
        return self.env.metrics() if hasattr(self.env, "metrics") else {}

    @functools.cached_property
    def _terminal_metrics(self) -> dict[str, Any]:
        # A policy and its enclosing solver may both request the same terminal evidence.
        return dict(self.metrics())

    def snapshot_output(self) -> dict[str, Any]:
        """Freeze the runner-owned evidence while the simulator is still open."""
        if self.phase is EpisodePhase.RESET_FAILED:
            raise Unavailable("episode reset failed")
        if not self.done:
            raise Declined("agent stopped before the terminal state")
        return {
            "score": self.score if self.score is not None else float(self.success),
            "success": self.success,
            "ticks": len(self.trace),
            "trace": [dict(step) for step in self.trace],
            "upstream": self._terminal_metrics.copy(),
        }

    def result(self, solved: SolveResult) -> SolveResult:
        if (solved.limit_stop and solved.limit_stop.owner == "harness") or solved.named_exception:
            return solved
        return replace(solved, output=self.snapshot_output())


def run_policy(
    env: Env,
    seed: int,
    policy_fn: PolicyFn,
    *,
    max_ticks: int = 60,
    ctx: TrialContext | None = None,
) -> dict[str, Any]:
    """Drive `env` from `seed` under a synchronous action picker and return canonical episode output."""
    eff_ctx = ctx or getattr(env, "ctx", None) or current_trial_context()
    trial = env if isinstance(env, Trial) and env.max_ticks == max_ticks else Trial(env, seed, max_ticks, ctx=eff_ctx)
    obs = trial.reset(seed)
    while not trial.done:
        obs, _ = trial.step(policy_fn(env, obs))
    return trial.snapshot_output()


@dataclass(frozen=True)
class _PolicyWork:
    """Picklable pure-code episode baseline work wrapper."""

    make_env: Callable[[], Env]
    policy_fn: PolicyFn
    max_ticks: int = 60

    def __call__(self, case: Case) -> SolveResult:
        ctx = current_trial_context() or TrialContext()
        env = instantiate_env(self.make_env, ctx)
        try:
            seed = int(case.payload["seed"])
            return SolveResult(output=run_policy(env, seed, self.policy_fn, max_ticks=self.max_ticks, ctx=ctx))
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()


def policy_work(make_env: Callable[[], Env], policy_fn: PolicyFn, *, max_ticks: int = 60) -> Work:
    """Wrap a pure-code episode policy as zero-cost `Work`."""
    return _PolicyWork(make_env=make_env, policy_fn=policy_fn, max_ticks=max_ticks)


def uninformed_episode_solver() -> Solver:
    """Zero-information episode solver picking uniformly at random from legal choices (seeded by trial seed & repeat)."""

    def _solve(case: Case, env: Env, _mission: str, _question: str, max_ticks: int) -> SolveResult:
        seed = int(case.payload["seed"])
        ctx = getattr(env, "ctx", None) or current_trial_context()
        rep = ctx.repeat if ctx is not None else 0
        rng = np.random.default_rng(seed) if rep == 0 else np.random.default_rng(np.random.SeedSequence([seed, rep]))

        def _pick(_e: Any, obs: Observation) -> str:
            if obs.menu:
                return obs.menu[int(rng.integers(0, len(obs.menu)))].id
            return ""

        return SolveResult(output=run_policy(env, seed, _pick, max_ticks=max_ticks, ctx=ctx))

    return FunctionSolver(name="uninformed", episode_fn=_solve)


def grade_episode(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    metric: str = "score",
    fallback: float = 0.0,
) -> dict[str, float]:
    """Grade one episode record: `score`, `success`, `ticks`, plus numeric upstream metrics."""
    if output is None:
        out = {"score": 0.0, "success": 0.0, "ticks": 0.0}
        out.setdefault(metric, fallback)
        return out
    out = {
        "score": float(output.get("score", 0.0)),
        "success": float(bool(output.get("success", False))),
        "ticks": float(output.get("ticks", 0)),
    }
    for k, v in (output.get("upstream") or {}).items():
        if isinstance(v, int | float):
            out[k] = float(v)
    if metric not in out or (metric == "score" and metric not in output):
        raise ScoringError(f"missing episode metric {metric}")
    return out


def seed_cases(
    dev: Sequence[int],
    heldout: Sequence[int],
    *,
    prefix: str = "seed",
    meta: Callable[[int], dict[str, Any]] | None = None,
    case_id: Callable[[int], str] | None = None,
    band: Callable[[int], str] | None = None,
) -> Iterable[tuple[Case, dict[str, Any]]]:
    """Yield `(Case, key)` pairs for disjoint `dev` and `heldout` episode seeds."""
    for split, seeds in (("dev", dev), ("heldout", heldout)):
        for s in seeds:
            cid = case_id(int(s)) if case_id is not None else f"{prefix}-{s}"
            payload = {"seed": int(s), **(meta(s) if meta else {})}
            ans: dict[str, Any] = {"seed": int(s), "split": split}
            if band is not None:
                bval = band(int(s))
                if bval:
                    ans["band"] = bval
            yield Case(id=cid, payload=payload, group=cid, split=split), ans


def episode_benchmark(
    name: str,
    area: str,
    make_env: Callable[[], Env],
    mission: str,
    dev: Sequence[int],
    heldout: Sequence[int],
    *,
    max_ticks: int = 60,
    environment_revision: str = "",
    question: str = "Which action should you take right now?",
    policies: Mapping[str, PolicyFn] = (),
    metric: str = "score",
    scale: Scale | None = None,
    sources: tuple[Source, ...] = (),
    licence: str = "",
    summary: SummaryFn | None = None,
    meta: Callable[[int], dict[str, Any]] | None = None,
    case_id: Callable[[int], str] | None = None,
    band: Callable[[int], str] | None = None,
    upstream: UpstreamPin | None = None,
    scorer_note: str = "",
    max_parallel: int = 0,
    execution_mode: Literal["inproc", "process", "external"] | None = None,
    resource_keys: Callable[[Case], tuple[str, ...]] | None = None,
    keyed_quota_fn: Callable[[Case], str] | None = None,
    env_passthrough: tuple[str, ...] = (),
    roles: tuple[ModelRole, ...] = (),
    check_ready: Callable[[], None] | None = None,
) -> Benchmark:
    """Wrap any sequential `Env` as a standalone `Benchmark`."""
    resolved_scale = resolve_scale(
        scale,
        metric=metric,
        default=Scale(floor=0.0, ceiling=1.0),
        scorer_symbol=upstream.scorer_symbol if upstream else "",
    )
    fallback = resolved_scale.domain_worst
    baselines = {pname: policy_work(make_env, pfn, max_ticks=max_ticks) for pname, pfn in dict(policies).items()}
    if execution_mode is None:
        eff_mode: Literal["inproc", "process", "external"] = (
            "external"
            if callable(getattr(make_env, "external_worker_spec", None))
            else ("inproc" if max_parallel == 1 else "process")
        )
    else:
        eff_mode = execution_mode
    return Benchmark(
        name=name,
        kind="episode",
        area=area,
        read=lambda raw: seed_cases(dev, heldout, meta=meta, case_id=case_id, band=band),
        grade=functools.partial(grade_episode, metric=metric, fallback=fallback),
        metric=metric,
        baselines=baselines,
        make_env=make_env,
        environment_revision=environment_revision,
        mission=mission,
        question=question,
        max_ticks=max_ticks,
        max_parallel=max_parallel,
        execution_mode=eff_mode,
        resource_keys=resource_keys,
        keyed_quota_fn=keyed_quota_fn,
        env_passthrough=env_passthrough,
        sources=sources,
        licence=licence,
        summary=summary,
        scale=resolved_scale,
        upstream=upstream,
        scorer_note=scorer_note,
        roles=roles,
        check_ready=check_ready,
    )
