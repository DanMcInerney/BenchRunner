"""DeepMind Control Suite (`dm_control.suite.BENCHMARKING`, 28 canonical MuJoCo continuous control tasks).

Upstream: google-deepmind/dm_control (Apache-2.0, Tassa et al. 2018). Evaluates all 28
official benchmarking tasks across 14 articulated locomotion, balance, and manipulation domains
over the exact 1,000-step MuJoCo horizon (`action_repeat=10`, `max_ticks=100`). Primary metric
is normalized episode return `score = episode_return / 1000.0` in `[0.0, 1.0]`, alongside the
official `[0, 1000]` DMC return in `upstream["dmc_return_1000"]`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from ..types import Choice, Misconfigured, Observation, Outcome
from ._robotics import clean_float, clean_vec, fmt_vec, has_module, hold_policy, make_axis_menu, parse_action

# Exact canonical 28-task `dm_control.suite.BENCHMARKING` tuple (Tassa et al. 2018).
TASKS: tuple[tuple[str, str], ...] = (
    ("acrobot", "swingup"),
    ("acrobot", "swingup_sparse"),
    ("ball_in_cup", "catch"),
    ("cartpole", "balance"),
    ("cartpole", "balance_sparse"),
    ("cartpole", "swingup"),
    ("cartpole", "swingup_sparse"),
    ("cheetah", "run"),
    ("finger", "spin"),
    ("finger", "turn_easy"),
    ("finger", "turn_hard"),
    ("fish", "upright"),
    ("fish", "swim"),
    ("hopper", "stand"),
    ("hopper", "hop"),
    ("humanoid", "stand"),
    ("humanoid", "walk"),
    ("humanoid", "run"),
    ("manipulator", "bring_ball"),
    ("pendulum", "swingup"),
    ("point_mass", "easy"),
    ("reacher", "easy"),
    ("reacher", "hard"),
    ("swimmer", "swimmer6"),
    ("swimmer", "swimmer15"),
    ("walker", "stand"),
    ("walker", "walk"),
    ("walker", "run"),
)

HORIZON_STEPS = 1000
ACTION_REPEAT = 10
MAX_TICKS = HORIZON_STEPS // ACTION_REPEAT

DEV_SEEDS: tuple[int, ...] = tuple(range(0, len(TASKS) * 2))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(1000, 1000 + len(TASKS) * 2))


def resolve_seed(seed: int) -> tuple[str, str, int]:
    """Deterministically map a benchmark integer seed to `(domain, task, random_seed)`."""
    idx = int(seed) % len(TASKS)
    domain, task = TASKS[idx]
    return domain, task, int(seed)


def case_id_for_seed(seed: int) -> str:
    domain, task, rseed = resolve_seed(seed)
    return f"{domain}-{task}-s{rseed}"


def band_for_seed(seed: int) -> str:
    domain, _, _ = resolve_seed(seed)
    return domain


def check_ready() -> None:
    """Verify `dm_control` and `mujoco` are installed, else raise `Misconfigured`."""
    missing = [m for m in ("dm_control", "mujoco") if not has_module(m)]
    if missing:
        raise Misconfigured(
            f"dm_control requires optional package(s) {', '.join(missing)}; install with `uv sync --extra robotics`"
        )


class DMControlEnv:
    """BenchRunner `Env` wrapping DeepMind Control Suite's 28 canonical MuJoCo continuous control tasks."""

    name = "dm_control"

    def __init__(self) -> None:
        self._env: Any = None
        self._domain: str = ""
        self._task: str = ""
        self._ticks: int = 0
        self._physics_steps: int = 0
        self._episode_return: float = 0.0
        self._last_ts: Any = None
        self._low: np.ndarray = np.zeros(1, dtype=np.float64)
        self._high: np.ndarray = np.ones(1, dtype=np.float64)
        self._dtype: Any = np.float64
        self._menu: tuple[Choice, ...] = ()
        self._primitives: dict[str, np.ndarray] = {}

    def close(self) -> None:
        if self._env is not None:
            close = getattr(self._env, "close", None)
            if callable(close):
                close()
            self._env = None

    def reset(self, seed: int) -> Observation:
        check_ready()
        from dm_control import suite as dm_suite

        domain, task, rseed = resolve_seed(int(seed))
        self.close()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self._env = dm_suite.load(domain_name=domain, task_name=task, task_kwargs={"random": rseed})
            spec = self._env.action_spec()
            self._domain = domain
            self._task = task
            self._low = np.asarray(spec.minimum, dtype=np.float64).ravel()
            self._high = np.asarray(spec.maximum, dtype=np.float64).ravel()
            self._dtype = spec.dtype
            self._menu, self._primitives = make_axis_menu(self._low, self._high, step_scale=0.6)
            self._last_ts = self._env.reset()
        self._ticks = 0
        self._physics_steps = 0
        self._episode_return = 0.0
        return self._observe(done=False)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._env is None:
            raise RuntimeError("DMControlEnv.step() called before reset()")
        action = parse_action(choice, self._primitives, self._low, self._high, dtype=self._dtype)
        step_rew = 0.0
        ts = self._last_ts
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for _ in range(ACTION_REPEAT):
                ts = self._env.step(action)
                self._physics_steps += 1
                if ts.reward is not None:
                    step_rew += float(ts.reward)
                if ts.last() or self._physics_steps >= HORIZON_STEPS:
                    break
        self._last_ts = ts
        self._ticks += 1
        self._episode_return += step_rew
        done = bool(ts.last() or self._ticks >= MAX_TICKS or self._physics_steps >= HORIZON_STEPS)
        norm_score = float(np.clip(self._episode_return / float(HORIZON_STEPS), 0.0, 1.0))
        note = f"step={self._physics_steps}/{HORIZON_STEPS} tick_rew={step_rew:.3f} return={self._episode_return:.2f}"
        return (
            self._observe(done=done),
            Outcome(
                done=done,
                success=(norm_score >= 0.8) if done else None,
                reward=norm_score if done else None,
                progress=1.0 if done else (self._ticks / float(MAX_TICKS)),
                note=note,
            ),
        )

    def _observe(self, *, done: bool) -> Observation:
        raw_obs = dict(self._last_ts.observation) if self._last_ts is not None else {}
        obs_dict = {k: clean_vec(v) for k, v in sorted(raw_obs.items())}
        flat = [x for vals in obs_dict.values() for x in vals]
        data: dict[str, Any] = {
            "domain": self._domain,
            "task": self._task,
            "tick": self._ticks,
            "max_ticks": MAX_TICKS,
            "physics_steps": self._physics_steps,
            "action_dim": int(self._low.size),
            "action_low": clean_vec(self._low),
            "action_high": clean_vec(self._high),
            "dmc_return_1000": clean_float(self._episode_return, 3),
            "state": flat,
            "observation": obs_dict,
        }
        parts = [f"{k}={fmt_vec(v, max_items=6)}" for k, v in obs_dict.items()]
        text = (
            f"DeepMind Control Suite: {self._domain}/{self._task} (step {self._physics_steps}/{HORIZON_STEPS}, "
            f"return {self._episode_return:.2f}/1000).\n"
            + "\n".join(f"- {p}" for p in parts[:8])
            + f"\nActions: pick a discrete primitive or send continuous 'vec:[...]' ({self._low.size}d)."
        )
        return Observation(
            text=text,
            menu=() if done else self._menu,
            question=f"Choose torque/control command for {self._domain}/{self._task} (dim={self._low.size}).",
            data=data,
            situation=f"{self._domain}/{self._task} tick {self._ticks}/{MAX_TICKS}",
            progress=self._ticks / float(MAX_TICKS),
        )

    def metrics(self) -> dict[str, float]:
        norm = float(np.clip(self._episode_return / float(HORIZON_STEPS), 0.0, 1.0))
        return {
            "score": norm,
            "dmc_return_1000": float(self._episode_return),
            "physics_steps": float(self._physics_steps),
        }


def oscillate_policy(_env: Any, obs: Observation) -> str:
    """Deterministic sinusoidal torque excitation proving dynamic MuJoCo responsiveness."""
    dim = int(obs.data.get("action_dim", 1))
    tick = int(obs.data.get("tick", 0))
    lo = np.asarray(obs.data.get("action_low") or [-1.0] * dim, dtype=np.float64)
    hi = np.asarray(obs.data.get("action_high") or [1.0] * dim, dtype=np.float64)
    vals = [
        clean_float(float(np.clip(0.5 * math.sin(0.6 * tick + 0.7 * i), lo[i], hi[i])), 4)
        for i in range(dim)
    ]
    return "vec:[" + ", ".join(str(v) for v in vals) + "]"


POLICIES = {"hold": hold_policy, "oscillate": oscillate_policy}

__all__ = [
    "ACTION_REPEAT",
    "DEV_SEEDS",
    "HELDOUT_SEEDS",
    "HORIZON_STEPS",
    "MAX_TICKS",
    "POLICIES",
    "TASKS",
    "DMControlEnv",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "hold_policy",
    "oscillate_policy",
    "resolve_seed",
]
