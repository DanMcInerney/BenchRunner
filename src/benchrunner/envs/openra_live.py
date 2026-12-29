"""Live OpenRA-RL skirmishes using the original three-map development preset."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from ..types import Observation, Outcome, Unavailable
from .openra_rl import IMAGE_REF, OpenRARLEnv, Scenario

LIVE_SCENARIOS = tuple(
    Scenario(bot, seed, name + ".oramap")
    for name in ("singles", "ore-lord", "pitfight")
    for bot in ("turtle", "normal", "rush")
    for seed in ((101, 102) if name == "singles" else (101,))
)


def live_case_id(index: int) -> str:
    sc = LIVE_SCENARIOS[index]
    return f"{sc.map_name.removesuffix('.oramap')}:{sc.tier}:s{sc.match_seed}"


def live_meta(index: int) -> dict[str, Any]:
    sc = LIVE_SCENARIOS[index]
    return dict(map_name=sc.map_name, tier=sc.tier, match_seed=sc.match_seed, image=IMAGE_REF)


def _activity_signature(obs: Mapping[str, Any]) -> tuple[Any, ...]:
    """Summarize observable battlefield, production, and exploration state for stalemate detection."""
    mil = obs.get("military") if isinstance(obs.get("military"), Mapping) else {}
    units = obs.get("units") if isinstance(obs.get("units"), list) else []
    buildings = obs.get("buildings") if isinstance(obs.get("buildings"), list) else []
    vis_enemies = obs.get("visible_enemies") if isinstance(obs.get("visible_enemies"), list) else []
    vis_eb = obs.get("visible_enemy_buildings") if isinstance(obs.get("visible_enemy_buildings"), list) else []
    prod = obs.get("production") if isinstance(obs.get("production"), list) else []

    own_hp = sum(float(a.get("hp_percent", 1.0) or 0.0) for a in units if isinstance(a, Mapping)) + sum(
        float(b.get("hp_percent", 1.0) or 0.0) for b in buildings if isinstance(b, Mapping)
    )
    enemy_hp = sum(float(e.get("hp_percent", 1.0) or 0.0) for e in vis_enemies if isinstance(e, Mapping)) + sum(
        float(eb.get("hp_percent", 1.0) or 0.0) for eb in vis_eb if isinstance(eb, Mapping)
    )

    prod_buckets: list[tuple[str, int]] = []
    for item in prod:
        if isinstance(item, Mapping):
            name = str(item.get("item", item.get("item_type", ""))).lower()
            raw_prog = float(item.get("progress", 0.0) or 0.0)
            norm_prog = (raw_prog / 100.0) if raw_prog > 1.05 else raw_prog
            if name:
                prod_buckets.append((name, round(norm_prog * 10)))
        elif isinstance(item, str) and item:
            prod_buckets.append((item.lower(), 0))
    prod_buckets.sort()

    return (
        int(mil.get("kills_cost", 0) or 0),
        int(mil.get("deaths_cost", 0) or 0),
        int(mil.get("assets_value", 0) or 0),
        len(units),
        len(buildings),
        len(vis_enemies),
        len(vis_eb),
        round(own_hp, 1),
        round(enemy_hp, 1),
        tuple(prod_buckets),
        round(float(obs.get("explored_percent", 0.0) or 0.0), 1),
    )


class LiveMatch(OpenRARLEnv):
    name = "openra_live"

    def __init__(self) -> None:
        super().__init__(scenario=LIVE_SCENARIOS.__getitem__, max_steps=37500, step_stride=1)

    def reset(self, seed: int) -> Observation:
        self._last_activity = 0
        self._signature = ()
        self._next = time.monotonic()
        self._reason = ""
        obs = super().reset(seed)
        self._check_map()
        return obs

    def _check_map(self) -> None:
        name = (self._last_obs.get("map_info") or {}).get("map_name", "")
        if name and self._scenario:
            expected = self._scenario.map_name.removesuffix(".oramap")
            if name.lower().removesuffix(".oramap").replace(" ", "-") != expected:
                raise Unavailable(f"OpenRA loaded {name!r}, expected {expected!r}")

    def step(self, action: str) -> tuple[Observation, Outcome]:
        time.sleep(max(0.0, self._next - time.monotonic()))
        self._next = time.monotonic() + 0.25
        return super().step(action)

    def _stop_reason(self) -> str:
        self._check_map()
        tick = int(self._last_obs.get("tick") or 0)
        signature = _activity_signature(self._last_obs)
        if signature != self._signature:
            self._last_activity, self._signature = tick, signature
        if tick >= 37500:
            self._reason = "game_tick_limit"
        elif tick - self._last_activity >= 5250:
            self._reason = "stalemate"
        return self._reason

    def metrics(self) -> dict[str, Any]:
        return {**super().metrics(), "stop_reason": self._last_obs.get("result") or self._reason}
