"""OpenRA-Bench charged clock. Only the isolated Rust interpreter imports the upstream code."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any


class Scenario:
    def __init__(self, packs: dict[str, Any]) -> None:
        self.packs = packs
        self.path: str | None = None

    def close(self) -> None:
        if self.path:
            Path(self.path).unlink(missing_ok=True)
            self.path = None
        self.env = None

    def reset(self, seed: int) -> dict:
        from openra_bench.eval_core import _scenario_to_tmp_yaml
        from openra_bench.rust_adapter import RustObsAdapter
        from openra_bench.scenarios.loader import compile_level
        from openra_train import OpenRAEnv

        self.close()
        name = json.loads(os.environ["OPENRA_PACKS"])[seed]
        self.level = compile_level(self.packs[name], "medium")
        self.path = _scenario_to_tmp_yaml(self.level)
        scenario = self.level.scenario
        limit = getattr(scenario.termination, "max_ticks", 0) or max(1500, self.level.max_turns * 30)
        self.limit = min(15000, limit)
        self.env = OpenRAEnv(self.path, 0, ticks_per_step=2, max_ticks=self.limit)
        self.adapter = RustObsAdapter()
        self.adapter.observe(self.env.reset())
        self.allowed = set(scenario.tools or ())
        self.forbidden = set(self.level.forbidden_tools or ())
        self.done = self.won = False
        self.idle = self.orders = self.warnings = 0
        return self.observe()

    def observe(self) -> dict:
        from openra_bench.agent import build_briefing

        state = self.adapter.render_state()
        objective = self.level.scenario.description or ""
        data = {k: state.get(k) for k in ("units_summary", "enemy_summary", "own_buildings", "production",
                                         "map_width", "map_height", "game_tick", "cash")}
        data.update(objective=objective, allowed=sorted(self.allowed), forbidden=sorted(self.forbidden))
        obs = dict(text=build_briefing(state, objective), data=data,
                   menu=[] if self.done else [{"id": "observe", "text": "Wait for new information"}],
                   open_action=not self.done)
        self.sent = time.monotonic()
        return obs

    def advance(self, commands: list, frames: int) -> None:
        from openra_bench.scenarios.win_conditions import WinContext, evaluate

        raw, _, ended, info, *_ = self.env.step_until_event(commands, frames, frames, [])
        self.adapter.observe(raw, done=ended)
        self.warnings += len((info or {}).get("warnings", []))
        ctx = WinContext(signals=self.adapter.signals, render_state=self.adapter.render_state())
        self.won = bool(evaluate(self.level.win_condition, ctx))
        failed = self.level.fail_condition is not None and evaluate(self.level.fail_condition, ctx)
        self.done = bool(self.won or failed or ended or self.adapter.signals.game_tick >= self.limit)

    def step(self, choice: str) -> tuple[dict, dict]:
        from openra_bench.agent import _to_commands
        from openra_bench.eval_core import _cmd_tool_name
        from openra_train import Command

        delay = round((time.monotonic() - self.sent) * 25 / 3)
        calls = [] if choice == "observe" else json.loads(choice)
        commands = _to_commands(calls, Command)
        if len(commands) != len(calls):
            raise ValueError("Invalid OpenRA-Bench order")
        start = self.adapter.signals.game_tick
        remaining = delay
        while remaining > 0 and not self.done:
            chunk = min(remaining, 2)
            self.advance([Command.observe()], chunk)
            remaining -= chunk
        self.idle += self.adapter.signals.game_tick - start
        if not self.done:
            for cmd in commands:
                name = _cmd_tool_name(cmd)
                if self.allowed and name not in self.allowed:
                    raise ValueError(f"Unavailable order: {name}")
                signals = self.adapter.signals
                signals.tools_called[name] = signals.tools_called.get(name, 0) + 1
                signals.tool_violations += int(name in self.forbidden)
            self.orders += len(commands)
            self.advance(commands or [Command.observe()], max(1, 2 - delay))
        return self.observe(), dict(done=self.done, reward=float(self.won) if self.done else None,
                                    success=self.won if self.done else None, note=f"tick={self.adapter.signals.game_tick}")

    def metrics(self) -> dict:
        if not self.done:
            raise RuntimeError("Scenario ended without a verdict")
        return dict(win=float(self.won), game_ticks=self.adapter.signals.game_tick, idle_ticks=self.idle,
                    orders=self.orders, warnings=self.warnings, tool_violations=self.adapter.signals.tool_violations)


def prepare() -> Any:
    sys.path.insert(0, os.environ["OPENRA_ROOT"])
    from openra_bench.scenarios.loader import discover_packs

    packs = {p.meta.id: p for p in discover_packs() if p.meta.status not in ("quarantine", "archive")}
    return lambda: Scenario(packs)


if __name__ == "__main__":
    from _worker_ipc import serve

    serve(prepare)
