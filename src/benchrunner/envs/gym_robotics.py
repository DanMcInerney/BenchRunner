"""Gymnasium-Robotics MuJoCo manipulation suite (Fetch 7-DoF arm + Adroit 24-DoF Shadow Hand).

Upstream: Farama-Foundation/Gymnasium-Robotics v1.4.2 (`42eae53b2b27321d29090c219ce2f675c596de77`,
MIT). Wraps 8 canonical manipulation environments (4 Fetch arm tasks + 4 Adroit dexterous hand
tasks) built by `gymnasium.make(env_id)` with the registered `max_episode_steps` (Fetch 50,
Adroit 200), discrete motion-primitive menus plus full continuous `vec:[...]` control.

Episode success, per family:
- Fetch: `info["is_success"]` at the episode's final step (`BaseRobotEnv.step`), the multi-goal
  protocol (Plappert et al. 2018; OpenAI baselines HER rollouts read the last step's flag).
- Adroit: Gymnasium-Robotics reports only the per-step `info["success"]` (the original
  `goal_achieved`). The episode-level rule is the Adroit authors' `evaluate_success`, transcribed
  from vikashplus/mj_envs `f786982204e85b79bd921aa54ffebf3a7887de3d`
  (`mj_envs/hand_manipulation_suite/{door,hammer,pen,relocate}_v0.py`, Apache-2.0): an episode
  succeeds when the goal is achieved on more than 25 steps (door, hammer, relocate) or more than 20
  steps (pen).
"""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..types import Choice, Misconfigured, Observation, Outcome
from ._robotics import clean_float, clean_vec, fmt_vec, has_module, hold_policy, make_axis_menu, parse_action


@dataclass(frozen=True)
class GymRoboticsTask:
    """Declarative specification for one Gymnasium-Robotics task."""

    env_id: str
    family: str
    horizon: int
    action_repeat: int
    instruction: str
    axis_names: tuple[str, ...] = ()
    min_goal_steps: int | None = None
    """Adroit `evaluate_success`: the episode succeeds when the goal holds on more than this many steps.

    `None` (Fetch): the episode succeeds when `info["is_success"]` holds at its final step.
    """


TASKS: tuple[GymRoboticsTask, ...] = (
    GymRoboticsTask(
        env_id="FetchReach-v4",
        family="fetch",
        horizon=50,
        action_repeat=1,
        instruction="Move the 7-DoF Fetch end-effector gripper directly to the 3D target position.",
        axis_names=("dx", "dy", "dz", "grip"),
    ),
    GymRoboticsTask(
        env_id="FetchPush-v4",
        family="fetch",
        horizon=50,
        action_repeat=1,
        instruction="Push the tabletop block with the Fetch arm to the target 3D position without grasping.",
        axis_names=("dx", "dy", "dz", "grip"),
    ),
    GymRoboticsTask(
        env_id="FetchSlide-v4",
        family="fetch",
        horizon=50,
        action_repeat=1,
        instruction="Strike and slide the puck across the low-friction table so it comes to rest on the target.",
        axis_names=("dx", "dy", "dz", "grip"),
    ),
    GymRoboticsTask(
        env_id="FetchPickAndPlace-v4",
        family="fetch",
        horizon=50,
        action_repeat=1,
        instruction="Grasp the tabletop block with the Fetch gripper, lift it, and move it to the 3D target position.",
        axis_names=("dx", "dy", "dz", "grip"),
    ),
    GymRoboticsTask(
        env_id="AdroitHandDoor-v1",
        family="adroit",
        horizon=200,
        action_repeat=4,
        instruction="Use the 24-DoF Adroit dexterous hand to undo the latch and swing the door open.",
        min_goal_steps=25,
    ),
    GymRoboticsTask(
        env_id="AdroitHandHammer-v1",
        family="adroit",
        horizon=200,
        action_repeat=4,
        instruction="Grasp the hammer with the Adroit dexterous hand and drive the nail fully into the board.",
        min_goal_steps=25,
    ),
    GymRoboticsTask(
        env_id="AdroitHandPen-v1",
        family="adroit",
        horizon=200,
        action_repeat=4,
        instruction="In-hand manipulate the pen with the Adroit dexterous hand to match the target 3D orientation.",
        min_goal_steps=20,
    ),
    GymRoboticsTask(
        env_id="AdroitHandRelocate-v1",
        family="adroit",
        horizon=200,
        action_repeat=4,
        instruction="Pick up the blue ball with the Adroit dexterous hand and carry it to the target 3D location.",
        min_goal_steps=25,
    ),
)

DEV_SEEDS: tuple[int, ...] = tuple(range(0, len(TASKS) * 5))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(1000, 1000 + len(TASKS) * 10))


def resolve_seed(seed: int) -> tuple[GymRoboticsTask, int]:
    """Deterministically map a benchmark integer seed to `(GymRoboticsTask, env_seed)`."""
    idx = int(seed) % len(TASKS)
    return TASKS[idx], int(seed)


def case_id_for_seed(seed: int) -> str:
    task, env_seed = resolve_seed(seed)
    return f"{task.env_id}-s{env_seed}"


def band_for_seed(seed: int) -> str:
    task, _ = resolve_seed(seed)
    return task.env_id


def check_ready() -> None:
    """Verify `gymnasium_robotics`, `gymnasium`, and `mujoco` are installed, else raise `Misconfigured`."""
    missing = [m for m in ("gymnasium_robotics", "gymnasium", "mujoco") if not has_module(m)]
    if missing:
        raise Misconfigured(
            f"gym_robotics requires optional package(s) {', '.join(missing)}; install with `uv sync --extra robotics`"
        )


_MAKE_LOCK = threading.Lock()
_CONSTRUCTED: set[str] = set()


def _mute_import_notice() -> None:
    """Withdraw the version banner `gymnasium_robotics` prints to stderr on import, leaving the stream untouched."""
    try:
        from farama_notifications import notifications
    except ImportError:
        return
    notifications.pop("gymnasium_robotics", None)


def _make(env_id: str) -> Any:
    """Build one Gymnasium-Robotics env; safe when trial threads reset concurrently in one process.

    Two things here are process-global, so neither may race:
    - Registration and the import notice. Silencing the notice with `contextlib.redirect_stdout` /
      `redirect_stderr` swaps `sys.stdout` / `sys.stderr`; threads interleaving that save/restore
      left both streams on a discarded buffer, so every later report and error vanished. The
      notice is withdrawn at its source instead (`_mute_import_notice`).
    - The first `gymnasium.make` of an env id, which imports that env's module tree. Sibling
      modules imported for the first time from different threads trip Python's import-lock
      deadlock detection (`_DeadlockError`), failing the trial. Later constructions import nothing.
    """
    import gymnasium

    def build() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return gymnasium.make(env_id, disable_env_checker=True)

    with _MAKE_LOCK:
        _mute_import_notice()
        import gymnasium_robotics

        if env_id not in gymnasium.registry:
            gymnasium.register_envs(gymnasium_robotics)
        if env_id not in _CONSTRUCTED:
            env = build()
            _CONSTRUCTED.add(env_id)
            return env
    return build()


class GymRoboticsEnv:
    """BenchRunner `Env` wrapping Farama Gymnasium-Robotics Fetch and Adroit Hand MuJoCo tasks."""

    name = "gym_robotics"

    def __init__(self) -> None:
        self._env: Any = None
        self._task: GymRoboticsTask | None = None
        self._seed: int = 0
        self._ticks: int = 0
        self._physics_steps: int = 0
        self._max_ticks: int = 50
        self._episode_return: float = 0.0
        self._final_success: bool = False
        self._any_success: bool = False
        self._goal_steps: int = 0
        self._goal_distance: float | None = None
        self._last_obs: Any = None
        self._low: np.ndarray = np.zeros(1, dtype=np.float64)
        self._high: np.ndarray = np.ones(1, dtype=np.float64)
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
        task, env_seed = resolve_seed(int(seed))
        if self._env is None or self._task != task:
            self.close()
            self._env = _make(task.env_id)
            self._task = task
            self._low = np.asarray(self._env.action_space.low, dtype=np.float64).ravel()
            self._high = np.asarray(self._env.action_space.high, dtype=np.float64).ravel()
            self._menu, self._primitives = make_axis_menu(
                self._low,
                self._high,
                axis_names=task.axis_names or None,
                step_scale=0.6,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs, _info = self._env.reset(seed=env_seed)
        self._seed = env_seed
        self._ticks = 0
        self._physics_steps = 0
        self._max_ticks = max(1, math.ceil(task.horizon / task.action_repeat))
        self._episode_return = 0.0
        self._final_success = False
        self._any_success = False
        self._goal_steps = 0
        self._last_obs = obs
        self._goal_distance = self._compute_goal_distance(obs)
        return self._observe(done=False)

    @staticmethod
    def _compute_goal_distance(obs: Any) -> float | None:
        if isinstance(obs, Mapping) and "achieved_goal" in obs and "desired_goal" in obs:
            ag = np.asarray(obs["achieved_goal"], dtype=np.float64)
            dg = np.asarray(obs["desired_goal"], dtype=np.float64)
            return float(np.linalg.norm(ag - dg))
        return None

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._env is None or self._task is None:
            raise RuntimeError("GymRoboticsEnv.step() called before reset()")
        action = parse_action(choice, self._primitives, self._low, self._high, dtype=self._env.action_space.dtype)
        step_rew = 0.0
        terminated = False
        truncated = False
        last_info: dict[str, Any] = {}
        for _ in range(self._task.action_repeat):
            obs, rew, term, trunc, info = self._env.step(action)
            self._physics_steps += 1
            step_rew += float(rew)
            self._last_obs = obs
            last_info = dict(info)
            is_succ = bool(last_info.get("is_success", last_info.get("success", False)))
            self._final_success = is_succ
            self._any_success = self._any_success or is_succ
            self._goal_steps += int(is_succ)
            terminated = bool(term)
            truncated = bool(trunc)
            if terminated or truncated or self._physics_steps >= self._task.horizon:
                break
        self._ticks += 1
        self._episode_return += step_rew
        self._goal_distance = self._compute_goal_distance(self._last_obs)
        done = bool(terminated or truncated or self._ticks >= self._max_ticks or self._physics_steps >= self._task.horizon)
        progress = self._ticks / max(1, self._max_ticks)
        note = f"step={self._physics_steps}/{self._task.horizon} rew={step_rew:+.3f} succ={int(self._final_success)}"
        if self._goal_distance is not None:
            note += f" dist={self._goal_distance:.3f}m"
        episode_success = self._episode_success()
        return (
            self._observe(done=done),
            Outcome(
                done=done,
                success=episode_success if done else None,
                reward=float(episode_success) if done else None,
                progress=1.0 if done else progress,
                note=note,
            ),
        )

    def _episode_success(self) -> bool:
        """Upstream's episode-level success: final-step `is_success` (Fetch) or Adroit's `evaluate_success` count."""
        assert self._task is not None
        if self._task.min_goal_steps is None:
            return self._final_success
        return self._goal_steps > self._task.min_goal_steps  # upstream quirk: strictly more, so exactly 25 (pen 20) fails

    def _observe(self, *, done: bool) -> Observation:
        assert self._task is not None
        obs = self._last_obs
        data: dict[str, Any] = {
            "env_id": self._task.env_id,
            "family": self._task.family,
            "instruction": self._task.instruction,
            "tick": self._ticks,
            "max_ticks": self._max_ticks,
            "physics_steps": self._physics_steps,
            "action_dim": int(self._low.size),
            "action_low": clean_vec(self._low),
            "action_high": clean_vec(self._high),
            "episode_return": clean_float(self._episode_return, 4),
        }
        if isinstance(obs, Mapping):
            state_vec = clean_vec(obs["observation"])
            ag = clean_vec(obs["achieved_goal"])
            dg = clean_vec(obs["desired_goal"])
            data["state"] = state_vec
            data["achieved_goal"] = ag
            data["desired_goal"] = dg
            data["goal_distance"] = clean_float(self._goal_distance or 0.0, 4)
            text = (
                f"Task: {self._task.env_id} ({self._task.family}) — {self._task.instruction}\n"
                f"Step {self._physics_steps}/{self._task.horizon} (tick {self._ticks}/{self._max_ticks}).\n"
                f"Achieved goal: {fmt_vec(ag)} | Desired goal: {fmt_vec(dg)} | Distance: {data['goal_distance']:.4f} m\n"
                f"Gripper/state ({len(state_vec)}d): {fmt_vec(state_vec, max_items=10)}\n"
                f"Actions: pick a discrete motion primitive or send continuous 'vec:[...]' ({self._low.size}d)."
            )
        else:
            state_vec = clean_vec(obs)
            data["state"] = state_vec
            text = (
                f"Task: {self._task.env_id} ({self._task.family}) — {self._task.instruction}\n"
                f"Step {self._physics_steps}/{self._task.horizon} (tick {self._ticks}/{self._max_ticks}).\n"
                f"Proprioception/state ({len(state_vec)}d): {fmt_vec(state_vec, max_items=12)}\n"
                f"Actions: pick a discrete synergy primitive or send continuous 'vec:[...]' ({self._low.size}d)."
            )
        return Observation(
            text=text,
            menu=() if done else self._menu,
            question=f"Choose action for {self._task.env_id} (menu ID or vec:[...] dim={self._low.size}).",
            data=data,
            situation=f"{self._task.env_id} tick {self._ticks}/{self._max_ticks}",
            progress=self._ticks / max(1, self._max_ticks),
        )

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "success": float(self._episode_success()) if self._task is not None else 0.0,
            "final_success": float(self._final_success),
            "any_success": float(self._any_success),
            "goal_steps": float(self._goal_steps),
            "episode_return": float(self._episode_return),
            "physics_steps": float(self._physics_steps),
        }
        if self._goal_distance is not None:
            out["goal_distance"] = float(self._goal_distance)
        return out


def reach_goal_policy(_env: Any, obs: Observation) -> str:
    """Observation-only proportional controller toward `desired_goal` on Fetch tasks; holds on Adroit."""
    if obs.data.get("family") != "fetch":
        return "hold"
    ag = np.asarray(obs.data.get("achieved_goal") or (0.0, 0.0, 0.0), dtype=np.float64)
    dg = np.asarray(obs.data.get("desired_goal") or (0.0, 0.0, 0.0), dtype=np.float64)
    delta = np.clip(5.0 * (dg - ag), -1.0, 1.0)
    vec = [clean_float(float(delta[0]), 4), clean_float(float(delta[1]), 4), clean_float(float(delta[2]), 4), 0.0]
    return f"vec:[{vec[0]}, {vec[1]}, {vec[2]}, {vec[3]}]"


POLICIES = {"hold": hold_policy, "reach_goal": reach_goal_policy}

__all__ = [
    "DEV_SEEDS",
    "HELDOUT_SEEDS",
    "POLICIES",
    "TASKS",
    "GymRoboticsEnv",
    "GymRoboticsTask",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "hold_policy",
    "reach_goal_policy",
    "resolve_seed",
]
