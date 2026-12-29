"""Driving in traffic: highway-env stepped by upstream's simulator and reward.

Upstream: Farama-Foundation/HighwayEnv v1.12.2 (`a2c7996c50b28cefa9c6b750aad77cf88a5c2c91`,
Leurent 2018, MIT). Five road layouts by `seed % 5`, one `DiscreteMetaAction` per second
(`policy_frequency=1`, upstream's default) among the available manoeuvres. Upstream ships no
evaluator: the episode measure is the undiscounted return of `AbstractEnv.step`'s reward, and an
episode ends when upstream says so (crash, time limit, or merge-v0 passing the ramp at x > 370 m).
Score = return / the layout's normaliser `duration` (the time limit; merge-v0 has none, so 20 s
there only scales), an affine image of upstream's return. Succeeds on ending without a crash.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import sys
import warnings
from typing import Any

import numpy as np

from ..types import Choice, Misconfigured, Observation, Outcome

LAYOUTS = (
    ("highway-v0", {"lanes_count": 4, "duration": 30}, "a four-lane highway"),
    ("highway-v0", {"lanes_count": 3, "vehicles_density": 1.5, "duration": 30}, "a crowded three-lane highway"),
    ("merge-v0", {"duration": 20}, "a highway that a slip road joins from the right"),
    ("roundabout-v0", {"duration": 11}, "a two-lane roundabout"),
    ("u-turn-v0", {"duration": 10}, "a two-lane road that doubles back on itself in a U-turn"),
)
SAID = {"LANE_LEFT": "change to the lane on the left", "IDLE": "hold lane and speed", "LANE_RIGHT": "change to the lane on the right", "FASTER": "speed up", "SLOWER": "slow down"}
NEAR = 80.0


def _has_module(name: str) -> bool:
    if name in sys.modules and sys.modules[name] is None:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def check_ready() -> None:
    """Verify `highway_env` and `gymnasium` are installed, else raise `Misconfigured`."""
    missing = [mod for mod in ("highway_env", "gymnasium") if not _has_module(mod)]
    if missing:
        raise Misconfigured(
            f"driving requires optional package(s) {', '.join(missing)}; install with `uv sync --extra simulators`"
        )


class Driving:
    name = "driving"

    def __init__(self) -> None:
        self.env: Any = None
        self.described = ""
        self.limit = 0
        self.steps = 0
        self.earned = 0.0
        self.crashed = False

    def reset(self, seed: int) -> Observation:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import gymnasium
        import highway_env  # noqa: F401

        layout, settings, self.described = LAYOUTS[seed % len(LAYOUTS)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.env = gymnasium.make(layout, config={**settings, "policy_frequency": 1}).unwrapped
        self.env.reset(seed=seed)
        # merge-v0 ignores `duration` (its `_is_truncated` is False); there it is only the score normaliser.
        self.limit, self.steps, self.earned, self.crashed = int(settings["duration"]), 0, 0.0, False
        return self.observe()

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        names = self.env.action_type.actions
        available = {names[index].lower(): index for index in self.env.action_type.get_available_actions()}
        if choice not in available:
            raise ValueError(f"unknown choice {choice!r}; available: {sorted(available)}")
        _, reward, crashed_or_arrived, out_of_time, info = self.env.step(available[choice])
        self.steps += 1
        self.earned += float(reward)
        if not (crashed_or_arrived or out_of_time):
            return self.observe(), Outcome(progress=self.steps / self.limit, note=f"{SAID[choice.upper()]}; now {info['speed']:.0f} m/s")
        self.crashed = bool(info["crashed"])
        return self.observe(), Outcome(
            reward=self._score(),
            progress=1.0,
            success=not self.crashed,
            done=True,
            note="crashed" if self.crashed else "arrived without a crash",
        )

    def _score(self) -> float:
        """Upstream's episode return over the layout normaliser, floored at 0 (merge-v0 rewards can dip below 0)."""
        return max(0.0, self.earned / max(1, self.limit))

    def metrics(self) -> dict[str, float]:
        return {
            "upstream_reward": self._score(),
            "episode_return": self.earned,
            "episode_length": float(self.steps),
            "crash_free": float(not self.crashed),
        }

    def observe(self) -> Observation:
        env, ego = self.env, self.env.vehicle
        ahead, left = np.array([math.cos(ego.heading), math.sin(ego.heading)]), np.array([math.sin(ego.heading), -math.cos(ego.heading)])
        others = []
        for other in [*env.road.vehicles, *env.road.objects]:
            offset = np.asarray(other.position) - np.asarray(ego.position)
            if other is ego or float(np.hypot(*offset)) > NEAR:
                continue
            velocity = float(getattr(other, "speed", 0.0)) * np.array([math.cos(other.heading), math.sin(other.heading)])
            others.append(
                {
                    "ahead": round(float(offset @ ahead), 1),
                    "left": round(float(offset @ left), 1),
                    "speed": round(float(getattr(other, "speed", 0.0)), 1),
                    "closing": round(float(ego.speed - velocity @ ahead) * (1.0 if offset @ ahead >= 0 else -1.0), 1),
                    "turned": round(math.degrees((other.heading - ego.heading + math.pi) % (2 * math.pi) - math.pi)),
                    "obstacle": not hasattr(other, "lane_index"),
                }
            )
        others.sort(key=lambda other: math.hypot(other["ahead"], other["left"]))
        lanes = len(env.road.network.all_side_lanes(ego.lane_index))
        lines = [
            f"You are driving on {self.described}, at {ego.speed:.0f} m/s in lane {ego.lane_index[2] + 1} of {lanes}, counted from the left.",
            f"Within {NEAR:.0f} m:" if others else f"Nothing is within {NEAR:.0f} m.",
        ]
        for other in others:
            where = f"{abs(other['ahead']):.0f} m {'ahead' if other['ahead'] >= 0 else 'behind'}, " + ("in your lane" if abs(other["left"]) < 2.0 else f"{abs(other['left']):.0f} m to the {'left' if other['left'] > 0 else 'right'}")
            moving = "a fixed obstacle" if other["obstacle"] else f"{other['speed']:.0f} m/s" + (f", heading {abs(other['turned'])}° to the {'left' if other['turned'] < 0 else 'right'} of yours" if abs(other['turned']) >= 15 else "")
            gap = f", the gap closing at {other['closing']:.0f} m/s" if other["closing"] >= 1.0 else ""
            lines.append(f"- {where}: {moving}{gap}")
        names = env.action_type.actions
        menu = tuple(Choice(id=names[index].lower(), text=SAID[names[index]]) for index in sorted(env.action_type.get_available_actions()))
        data = {"layout": self.described, "speed": float(ego.speed), "lane": int(ego.lane_index[2]), "lanes": lanes, "others": others, "second": self.steps, "seconds": self.limit}
        return Observation(text="\n".join(lines), menu=menu, data=data, situation=f"{self.described} second {self.steps}", progress=self.steps / max(self.limit, 1))

    def fork(self) -> Driving:
        return copy.deepcopy(self)


def hold(env: Driving, observation: Observation) -> str:
    return "idle"


def keep_clear(env: Driving, observation: Observation) -> str:
    offered = {choice.id for choice in observation.menu}
    others = observation.data["others"]
    in_path = [other for other in others if abs(other["left"]) < 2.5 and other["ahead"] > 0]
    nearest = min(in_path, key=lambda other: other["ahead"], default=None)
    pressed = nearest is not None and (nearest["ahead"] < 15.0 or (nearest["closing"] > 0 and nearest["ahead"] / nearest["closing"] < 4.0))
    if pressed:
        for side, name in ((1.0, "lane_left"), (-1.0, "lane_right")):
            beside = [other for other in others if 2.5 <= side * other["left"] <= 6.5 and -15.0 < other["ahead"] < 35.0]
            if name in offered and not beside:
                return name
        return "slower" if "slower" in offered else "idle"
    if (nearest is None or nearest["ahead"] > 50.0) and "faster" in offered:
        return "faster"
    return "idle"


POLICIES = {"hold": hold, "keep_clear": keep_clear}
