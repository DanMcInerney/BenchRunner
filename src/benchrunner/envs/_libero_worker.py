"""Isolated external-venv worker process for LIBERO (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`).

Communicates over dedicated saved fd 1 using prefixed JSON-lines (`\\x02BRIPC <json>\\n`)
while redirecting all upstream robosuite/Gym/LIBERO stdout prints to stderr so IPC framing
cannot be corrupted by third-party logging.

A player gets what LIBERO's own evaluation feeds a policy and nothing else the simulator knows: two camera pictures,
the arm's joint positions and its gripper positions (`PICTURES`, `ARM_STATE`), plus the instruction.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import sys
import traceback
from typing import Any

# Save real IPC stdout fd BEFORE importing robosuite/libero/gym so C/Python prints never corrupt IPC.
_IPC_FD = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
_IPC_OUT = os.fdopen(_IPC_FD, "w", encoding="utf-8", buffering=1)
_IPC_PREFIX = "\x02BRIPC "

# Remove script directory from sys.path so `src/benchrunner/envs/libero.py` never shadows upstream `libero`.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from libero.libero import benchmark as libero_benchmark  # noqa: E402
from libero.libero import get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from PIL import Image  # noqa: E402

SUITES: tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASKS_PER_SUITE = 10
TOTAL_TASKS = len(SUITES) * TASKS_PER_SUITE
ACTION_REPEAT = 5
MAX_TICKS = 120
HORIZON_STEPS = ACTION_REPEAT * MAX_TICKS  # LIBERO's own `eval.max_steps`, 600
SETTLE_STEPS = 5  # zero actions before the first look, outside the 600, as in `evaluate_one_task_success`
AXIS_NAMES = ("dx", "dy", "dz", "rx", "ry", "rz", "grip")
# LIBERO's policy inputs and the simulator fields they come from: `obs.modality` and `obs_key_mapping` in
# libero/configs/data/default.yaml, at its img_h x img_w. Its object sensors cannot be switched off (`use_object_obs=False`
# crashes `BDDLBaseDomain._setup_observables`), so every other field stops here.
PICTURE_SIZE = 128
PICTURES = {"agentview_rgb": "agentview_image", "eye_in_hand_rgb": "robot0_eye_in_hand_image"}
ARM_STATE = {"joint_states": "robot0_joint_pos", "gripper_states": "robot0_gripper_qpos"}


def _send(payload: dict[str, Any]) -> None:
    _IPC_OUT.write(_IPC_PREFIX + json.dumps(payload, separators=(",", ":")) + "\n")
    _IPC_OUT.flush()


def _clean_float(val: float, digits: int = 4) -> float:
    v = round(float(val), digits)
    return 0.0 if abs(v) < 1e-12 else v


def _clean_vec(arr: Any, digits: int = 4) -> list[float]:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    return [_clean_float(float(x), digits) for x in flat]


def _fmt_vec(vals: list[float]) -> str:
    return "[" + ", ".join(f"{v:.3f}" for v in vals) + "]"


def _png_b64(rows: Any) -> str:
    """Encode a picture losslessly. The simulator lists rows from the bottom up; a PNG starts at the top."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rows[::-1])).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_menu() -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    menu: list[dict[str, Any]] = [{"id": "hold", "text": "Hold pose / zero 7-DoF OSC_POSE command"}]
    prims: dict[str, list[float]] = {"hold": [0.0] * 7}
    for i, name in enumerate(AXIS_NAMES):
        scale = 1.0 if name == "grip" else 0.5
        pos = [0.0] * 7
        pos[i] = scale
        neg = [0.0] * 7
        neg[i] = -scale
        menu.append({"id": f"{name}+", "text": f"Positive command on {name} ({scale:+.2f})"})
        prims[f"{name}+"] = pos
        menu.append({"id": f"{name}-", "text": f"Negative command on {name} ({-scale:+.2f})"})
        prims[f"{name}-"] = neg
    return menu, prims


_MENU, _PRIMITIVES = _build_menu()


def _parse_action(choice: str) -> list[float]:
    if not isinstance(choice, str):
        raise ValueError(f"action choice must be a string, got {type(choice).__name__}")
    raw = choice.strip()
    if raw in _PRIMITIVES:
        return list(_PRIMITIVES[raw])
    vec_str = raw[4:].strip() if raw.startswith("vec:") else raw
    if vec_str.startswith("[") and vec_str.endswith("]"):
        try:
            parsed = json.loads(vec_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed continuous action vector {choice!r}: {exc}") from exc
        if not isinstance(parsed, list) or len(parsed) != 7:
            raise ValueError(f"expected 7-DoF continuous action vector, got {choice!r}")
        out: list[float] = []
        for idx, item in enumerate(parsed):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"action index {idx} must be a finite number, got {item!r}")
            fv = float(item)
            if not math.isfinite(fv):
                raise ValueError(f"action index {idx} is non-finite: {fv!r}")
            if fv < -1.0 - 1e-5 or fv > 1.0 + 1e-5:
                raise ValueError(f"action index {idx} value {fv} outside [-1.0, 1.0]")
            out.append(max(-1.0, min(1.0, fv)))
        return out
    raise ValueError(f"unknown choice {choice!r}; legal menu: {sorted(_PRIMITIVES)} or 'vec:[...]' (dim=7)")


class _SuiteCache:
    """Caches LIBERO suite metadata and `.pruned_init` states across trials in one worker."""

    def __init__(self) -> None:
        self._bdict = libero_benchmark.get_benchmark_dict()
        self._suites: dict[str, Any] = {}
        self._init_states: dict[tuple[str, int], Any] = {}

    def get_task_bundle(self, seed: int) -> tuple[tuple[str, int], str, str, Any]:
        task_global = int(seed) % TOTAL_TASKS
        suite_name = SUITES[task_global // TASKS_PER_SUITE]
        task_id = task_global % TASKS_PER_SUITE
        if suite_name not in self._suites:
            self._suites[suite_name] = self._bdict[suite_name]()
        suite = self._suites[suite_name]
        task = suite.get_task(task_id)
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        key = (suite_name, task_id)
        if key not in self._init_states:
            init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
            self._init_states[key] = torch.load(init_path, weights_only=False)
        init_states = self._init_states[key]
        init_idx = (int(seed) // TOTAL_TASKS) % len(init_states)
        return key, str(task.language), bddl_file, init_states[init_idx]


class _LiberoSession:
    def __init__(self, cache: _SuiteCache) -> None:
        self._cache = cache
        self._env: OffScreenRenderEnv | None = None
        self._active_key: tuple[str, int] | None = None
        self._language: str = ""
        self._ticks: int = 0
        self._physics_steps: int = 0
        self._episode_return: float = 0.0
        self._succeeded: bool = False
        self._last_obs: dict[str, Any] = {}

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
                self._active_key = None

    def reset(self, seed: int) -> dict[str, Any]:
        key, language, bddl_file, init_state = self._cache.get_task_bundle(seed)
        if self._env is None or self._active_key != key:
            self.close()
            self._env = OffScreenRenderEnv(
                bddl_file_name=bddl_file,
                camera_heights=PICTURE_SIZE,
                camera_widths=PICTURE_SIZE,
            )
            self._active_key = key
        self._env.seed(int(seed))
        self._env.reset()
        self._env.set_init_state(init_state)
        for _ in range(SETTLE_STEPS):
            obs, _, _, _ = self._env.step([0.0] * 7)
        self._language = language
        self._ticks = 0
        self._physics_steps = 0
        self._episode_return = 0.0
        self._succeeded = False  # upstream counts success from the first action after settling
        self._last_obs = dict(obs)
        return self._observe(done=False)

    def step(self, choice: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._env is None:
            raise RuntimeError("LIBERO step() called before reset()")
        action = _parse_action(choice)
        step_rew = 0.0
        env_done = False
        for _ in range(ACTION_REPEAT):
            obs, rew, done, _info = self._env.step(action)
            self._physics_steps += 1
            step_rew += float(rew)
            self._last_obs = dict(obs)
            if self._env.check_success():
                self._succeeded = True
            env_done = bool(done)
            if self._succeeded or env_done or self._physics_steps >= HORIZON_STEPS:
                break
        self._ticks += 1
        self._episode_return += step_rew
        reached = bool(self._succeeded or env_done or self._ticks >= MAX_TICKS or self._physics_steps >= HORIZON_STEPS)
        outcome = {
            "done": reached,
            "success": self._succeeded if reached else None,
            "reward": float(self._succeeded) if reached else None,
            "progress": 1.0 if reached else (self._ticks / float(MAX_TICKS)),
            "note": f"step={self._physics_steps}/{HORIZON_STEPS}",
            "best": None,
            "costs": {},
        }
        return self._observe(done=reached), outcome

    def _observe(self, *, done: bool) -> dict[str, Any]:
        pictures = {name: _png_b64(self._last_obs[raw]) for name, raw in PICTURES.items()}
        arm = {name: _clean_vec(self._last_obs[raw]) for name, raw in ARM_STATE.items()}
        data: dict[str, Any] = {
            "instruction": self._language,
            "images": pictures,
            **arm,
            "tick": self._ticks,
            "max_ticks": MAX_TICKS,
            "physics_steps": self._physics_steps,
            "action_dim": 7,
            "action_low": [-1.0] * 7,
            "action_high": [1.0] * 7,
        }
        text = (
            f"LIBERO: {self._language}\n"
            f"Step {self._physics_steps}/{HORIZON_STEPS} (tick {self._ticks}/{MAX_TICKS}).\n"
            f"Camera pictures ({PICTURE_SIZE}x{PICTURE_SIZE} PNG, base64) in data.images: {', '.join(pictures)}.\n"
            f"Franka Panda joint positions (rad): {_fmt_vec(arm['joint_states'])} | "
            f"gripper finger positions (m): {_fmt_vec(arm['gripper_states'])}\n"
            "Actions: pick a 7-DoF OSC_POSE primitive or send continuous 'vec:[dx,dy,dz,rx,ry,rz,grip]' in [-1, 1]^7."
        )
        return {
            "text": text,
            "menu": [] if done else _MENU,
            "question": f"Choose 7-DoF Franka Panda OSC_POSE command for: {self._language}",
            "data": data,
            "situation": f"tick {self._ticks}/{MAX_TICKS}",
            "progress": self._ticks / float(MAX_TICKS),
        }

    def metrics(self) -> dict[str, float]:
        return {
            "success": float(self._succeeded),
            "episode_return": float(self._episode_return),
            "physics_steps": float(self._physics_steps),
        }


def main() -> None:
    cache = _SuiteCache()
    sessions: dict[str, _LiberoSession] = {}
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "shutdown":
                    _send({"ok": True})
                    break
                sid = str(req.get("sid", ""))
                if op == "open":
                    sess = _LiberoSession(cache)
                    try:
                        obs = sess.reset(int(req["seed"]))
                    except BaseException:
                        sess.close()
                        raise
                    sessions[sid] = sess
                    _send({"ok": True, "obs": obs})
                elif op == "reset":
                    obs = sessions[sid].reset(int(req["seed"]))
                    _send({"ok": True, "obs": obs})
                elif op == "step":
                    obs, outcome = sessions[sid].step(str(req["choice"]))
                    _send({"ok": True, "obs": obs, "outcome": outcome})
                elif op == "metrics":
                    sess_opt = sessions.get(sid)
                    _send({"ok": True, "metrics": sess_opt.metrics() if sess_opt is not None else {}})
                elif op == "close":
                    sess_opt = sessions.pop(sid, None)
                    if sess_opt is not None:
                        sess_opt.close()
                    _send({"ok": True})
                else:
                    _send({"ok": False, "exc": "ValueError", "msg": f"unknown op {op!r}", "tb": ""})
            except Exception as exc:
                _send({"ok": False, "exc": type(exc).__name__, "msg": str(exc), "tb": traceback.format_exc()})
    finally:
        for sess in list(sessions.values()):
            with contextlib.suppress(Exception):
                sess.close()
        sessions.clear()


if __name__ == "__main__":
    main()
