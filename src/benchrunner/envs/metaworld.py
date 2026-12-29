"""Meta-World (MT10 / MT50) Sawyer robotic manipulation benchmark in MuJoCo.

Upstream: Farama-Foundation/Metaworld (MIT, Yu et al. 2019). Covers all 50 canonical
MT50 manipulation tasks (including the 10-task MT10 core) over the official 500-step
horizon (`action_repeat=5`, `max_ticks=100`), with deterministic seeding, discrete motion
primitives plus full 4-DoF continuous `vec:[dx, dy, dz, gripper]` actions, and official
upstream binary episode `success` scoring.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any

import numpy as np

from ..types import Choice, Misconfigured, Observation, Outcome
from ._robotics import clean_float, clean_vec, fmt_vec, has_module, hold_policy, make_axis_menu, parse_action

MT10_TASKS: frozenset[str] = frozenset(
    {
        "button-press-topdown-v3",
        "door-open-v3",
        "drawer-close-v3",
        "drawer-open-v3",
        "peg-insert-side-v3",
        "pick-place-v3",
        "push-v3",
        "reach-v3",
        "window-close-v3",
        "window-open-v3",
    }
)

# Exact sorted 50-task Farama Meta-World MT50 catalog (`metaworld==3.1.2`).
MT50_TASKS: tuple[str, ...] = (
    "assembly-v3",
    "basketball-v3",
    "bin-picking-v3",
    "box-close-v3",
    "button-press-topdown-v3",
    "button-press-topdown-wall-v3",
    "button-press-v3",
    "button-press-wall-v3",
    "coffee-button-v3",
    "coffee-pull-v3",
    "coffee-push-v3",
    "dial-turn-v3",
    "disassemble-v3",
    "door-close-v3",
    "door-lock-v3",
    "door-open-v3",
    "door-unlock-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-close-v3",
    "faucet-open-v3",
    "hammer-v3",
    "hand-insert-v3",
    "handle-press-side-v3",
    "handle-press-v3",
    "handle-pull-side-v3",
    "handle-pull-v3",
    "lever-pull-v3",
    "peg-insert-side-v3",
    "peg-unplug-side-v3",
    "pick-out-of-hole-v3",
    "pick-place-v3",
    "pick-place-wall-v3",
    "plate-slide-back-side-v3",
    "plate-slide-back-v3",
    "plate-slide-side-v3",
    "plate-slide-v3",
    "push-back-v3",
    "push-v3",
    "push-wall-v3",
    "reach-v3",
    "reach-wall-v3",
    "shelf-place-v3",
    "soccer-v3",
    "stick-pull-v3",
    "stick-push-v3",
    "sweep-into-v3",
    "sweep-v3",
    "window-close-v3",
    "window-open-v3",
)

HORIZON_STEPS = 500
ACTION_REPEAT = 5
MAX_TICKS = HORIZON_STEPS // ACTION_REPEAT

DEV_SEEDS: tuple[int, ...] = tuple(range(0, len(MT50_TASKS)))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(1000, 1000 + len(MT50_TASKS) * 2))


def task_family(task_name: str) -> str:
    """Group MT50 tasks into 5 balanced 10-task strata (MT10 core + 4 non-MT10 buckets)."""
    if task_name in MT10_TASKS:
        return "mt10"
    non_mt10 = [t for t in MT50_TASKS if t not in MT10_TASKS]
    pos = non_mt10.index(task_name)
    return f"mt50_g{pos // 10}"


_BUILD_LOCK = threading.Lock()


def resolve_seed(seed: int) -> tuple[str, int]:
    """Deterministically map a benchmark integer seed to `(task_name, env_seed)`."""
    idx = int(seed) % len(MT50_TASKS)
    return MT50_TASKS[idx], int(seed)


def case_id_for_seed(seed: int) -> str:
    task_name, env_seed = resolve_seed(seed)
    return f"{task_name}-s{env_seed}"


def band_for_seed(seed: int) -> str:
    task_name, _ = resolve_seed(seed)
    return task_family(task_name)


def check_ready() -> None:
    """Verify `metaworld`, `gymnasium`, and `mujoco` are installed, else raise `Misconfigured`."""
    missing = [m for m in ("metaworld", "gymnasium", "mujoco") if not has_module(m)]
    if missing:
        raise Misconfigured(
            f"metaworld requires optional package(s) {', '.join(missing)}; install with `uv sync --extra robotics`"
        )


class MetaWorldEnv:
    """BenchRunner `Env` wrapping Farama Meta-World v3 MT50 Sawyer manipulation tasks."""

    name = "metaworld"

    def __init__(self) -> None:
        self._env: Any = None
        self._task_name: str = ""
        self._ticks: int = 0
        self._physics_steps: int = 0
        self._episode_return: float = 0.0
        self._succeeded: bool = False
        self._last_obs: np.ndarray | None = None
        self._last_info: dict[str, Any] = {}
        self._low: np.ndarray = np.full(4, -1.0, dtype=np.float64)
        self._high: np.ndarray = np.full(4, 1.0, dtype=np.float64)
        self._menu: tuple[Choice, ...] = ()
        self._primitives: dict[str, np.ndarray] = {}

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None

    def reset(self, seed: int) -> Observation:
        check_ready()
        import gymnasium
        import metaworld  # noqa: F401

        task_name, env_seed = resolve_seed(int(seed))
        self.close()
        # Meta-World draws a task's goals from numpy's global generator, which it reseeds for the purpose: one build at a time.
        with _BUILD_LOCK, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._env = gymnasium.make("Meta-World/MT1", env_name=task_name, seed=env_seed, disable_env_checker=True)
            obs, info = self._env.reset(seed=env_seed)
        self._task_name = task_name
        self._low = np.asarray(self._env.action_space.low, dtype=np.float64).ravel()
        self._high = np.asarray(self._env.action_space.high, dtype=np.float64).ravel()
        self._menu, self._primitives = make_axis_menu(
            self._low,
            self._high,
            axis_names=("dx", "dy", "dz", "grip"),
            step_scale=0.6,
        )
        self._ticks = 0
        self._physics_steps = 0
        self._episode_return = 0.0
        self._succeeded = False
        self._last_obs = np.asarray(obs, dtype=np.float64).ravel()
        self._last_info = dict(info or {})
        return self._observe(done=False)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._env is None:
            raise RuntimeError("MetaWorldEnv.step() called before reset()")
        action = parse_action(choice, self._primitives, self._low, self._high, dtype=self._env.action_space.dtype)
        step_rew = 0.0
        terminated = False
        truncated = False
        for _ in range(ACTION_REPEAT):
            obs, rew, term, trunc, info = self._env.step(action)
            self._physics_steps += 1
            step_rew += float(rew)
            self._last_obs = np.asarray(obs, dtype=np.float64).ravel()
            self._last_info = dict(info or {})
            if float(self._last_info.get("success", 0.0)) >= 1.0:
                self._succeeded = True
            terminated = bool(term)
            truncated = bool(trunc)
            if self._succeeded or terminated or truncated or self._physics_steps >= HORIZON_STEPS:
                break
        self._ticks += 1
        self._episode_return += step_rew
        done = bool(self._succeeded or terminated or truncated or self._ticks >= MAX_TICKS or self._physics_steps >= HORIZON_STEPS)
        note = (
            f"step={self._physics_steps}/{HORIZON_STEPS} tick_rew={step_rew:.2f} "
            f"success={int(self._succeeded)}"
        )
        return (
            self._observe(done=done),
            Outcome(
                done=done,
                success=self._succeeded if done else None,
                reward=float(self._succeeded) if done else None,
                progress=1.0 if done else (self._ticks / float(MAX_TICKS)),
                note=note,
            ),
        )

    def _observe(self, *, done: bool) -> Observation:
        state = clean_vec(self._last_obs if self._last_obs is not None else np.zeros(39))
        tcp = state[0:3] if len(state) >= 3 else [0.0, 0.0, 0.0]
        gripper = state[3] if len(state) >= 4 else 0.0
        obj = state[4:7] if len(state) >= 7 else [0.0, 0.0, 0.0]
        goal = state[-3:] if len(state) >= 3 else [0.0, 0.0, 0.0]
        data: dict[str, Any] = {
            "task": self._task_name,
            "is_mt10": self._task_name in MT10_TASKS,
            "tick": self._ticks,
            "max_ticks": MAX_TICKS,
            "physics_steps": self._physics_steps,
            "action_dim": int(self._low.size),
            "action_low": clean_vec(self._low),
            "action_high": clean_vec(self._high),
            "tcp_pos": tcp,
            "gripper": gripper,
            "obj_pos": obj,
            "goal_pos": goal,
            "episode_return": clean_float(self._episode_return, 3),
            "state": state,
        }
        text = (
            f"Meta-World Sawyer Task: {self._task_name} (step {self._physics_steps}/{HORIZON_STEPS}).\n"
            f"TCP: {fmt_vec(tcp)} | Gripper: {gripper:.3f} | Object: {fmt_vec(obj)} | Goal: {fmt_vec(goal)}\n"
            f"Actions: pick a discrete Sawyer primitive or send continuous 'vec:[dx, dy, dz, grip]' in [-1, 1]^4."
        )
        return Observation(
            text=text,
            menu=() if done else self._menu,
            question=f"Choose 4-DoF Sawyer command for {self._task_name}.",
            data=data,
            situation=f"{self._task_name} tick {self._ticks}/{MAX_TICKS}",
            progress=self._ticks / float(MAX_TICKS),
        )

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "success": float(self._succeeded),
            "episode_return": float(self._episode_return),
            "physics_steps": float(self._physics_steps),
        }
        for key in ("obj_to_target", "grasp_success", "near_object"):
            val = self._last_info.get(key)
            if isinstance(val, int | float):
                out[key] = float(val)
        return out


def toward_goal_policy(_env: Any, obs: Observation) -> str:
    """Observation-only proportional end-effector controller moving TCP directly toward `goal_pos`."""
    tcp = np.asarray(obs.data.get("tcp_pos") or (0.0, 0.0, 0.0), dtype=np.float64)
    goal = np.asarray(obs.data.get("goal_pos") or (0.0, 0.0, 0.0), dtype=np.float64)
    delta = np.clip(6.0 * (goal - tcp), -1.0, 1.0)
    vec = [clean_float(float(delta[0]), 4), clean_float(float(delta[1]), 4), clean_float(float(delta[2]), 4), 0.0]
    return f"vec:[{vec[0]}, {vec[1]}, {vec[2]}, {vec[3]}]"


POLICIES = {"hold": hold_policy, "toward_goal": toward_goal_policy}

__all__ = [
    "ACTION_REPEAT",
    "DEV_SEEDS",
    "HELDOUT_SEEDS",
    "HORIZON_STEPS",
    "MAX_TICKS",
    "MT10_TASKS",
    "MT50_TASKS",
    "POLICIES",
    "MetaWorldEnv",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "hold_policy",
    "resolve_seed",
    "task_family",
    "toward_goal_policy",
]
