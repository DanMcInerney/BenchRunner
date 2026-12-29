"""Ego-centric 2D partially-observable survival & crafting via Crafter.

Upstream: danijar/crafter v1.8.3 (`29507ba8455903d236aa80305c5805911c8d7bed`, MIT; Hafner 2021,
*Benchmarking the Spectrum of Agent Capabilities*). Episodes are upstream's own `crafter.Env` with
its defaults (64x64 area, 9x9 view, `length=10000`): an episode ends when the player dies or after
10,000 steps, exactly when upstream's `step()` returns `done`. The world for case seed `s` is
upstream's `crafter.Env(seed=s)` first episode (world seed `hash((s, 1)) % (2**31 - 1)`).

One change to upstream's engine, for reproducibility only: `World._chunks` holds each chunk's
objects in a Python `set` hashed by memory address, so which creature `Env._balance_object`
despawns depends on heap layout and differs between runs of the same seed. Here each chunk keeps
its objects in insertion order instead. Every creature stays equally likely to be chosen, so the
dynamics are distributed exactly as upstream's; only the run-to-run irreproducibility is removed.

The agent observes a BenchRunner text rendering (in the spirit of BALROG's language wrapper, not
its prompts) of the local `9x7` ego-centric semantic viewport (`+-4` horizontally, `+-3`
vertically), vitals, inventory, facing tile, unlocked achievements, and the 17 upstream actions --
never the full 64x64 map or global coordinates.
"""

from __future__ import annotations

import importlib.util
from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Any

import numpy as np

from ..types import Choice, Misconfigured, Observation, Outcome

VIEW_W = 9
VIEW_H = 7
HALF_W = VIEW_W // 2  # 4 -> dx in [-4, +4]
HALF_H = VIEW_H // 2  # 3 -> dy in [-3, +3]

ACHIEVEMENTS: tuple[str, ...] = (
    "collect_coal",
    "collect_diamond",
    "collect_drink",
    "collect_iron",
    "collect_sapling",
    "collect_stone",
    "collect_wood",
    "defeat_skeleton",
    "defeat_zombie",
    "eat_cow",
    "eat_plant",
    "make_iron_pickaxe",
    "make_iron_sword",
    "make_stone_pickaxe",
    "make_stone_sword",
    "make_wood_pickaxe",
    "make_wood_sword",
    "place_furnace",
    "place_plant",
    "place_stone",
    "place_table",
    "wake_up",
)

VITAL_KEYS: tuple[str, ...] = ("health", "food", "drink", "energy")
ITEM_KEYS: tuple[str, ...] = (
    "sapling",
    "wood",
    "stone",
    "coal",
    "iron",
    "diamond",
    "wood_pickaxe",
    "stone_pickaxe",
    "iron_pickaxe",
    "wood_sword",
    "stone_sword",
    "iron_sword",
)

ACTION_SPECS: tuple[tuple[str, str], ...] = (
    ("noop", "Do nothing for one step"),
    ("move_left", "Move or face left (west)"),
    ("move_right", "Move or face right (east)"),
    ("move_up", "Move or face up (north)"),
    ("move_down", "Move or face down (south)"),
    ("do", "Interact with tile or creature ahead (chop tree, drink water, mine, attack, eat ripe plant)"),
    ("sleep", "Sleep to recover energy until full or disturbed"),
    ("place_stone", "Place stone block ahead (uses 1 stone)"),
    ("place_table", "Place crafting table ahead on grass/sand/path (uses 2 wood)"),
    ("place_furnace", "Place furnace ahead on grass/sand/path (uses 4 stone)"),
    ("place_plant", "Plant sapling ahead on grass (uses 1 sapling)"),
    ("make_wood_pickaxe", "Craft wood pickaxe while adjacent to a table (uses 1 wood)"),
    ("make_stone_pickaxe", "Craft stone pickaxe while adjacent to a table (uses 1 wood, 1 stone)"),
    ("make_iron_pickaxe", "Craft iron pickaxe while adjacent to table and furnace (uses 1 wood, 1 coal, 1 iron)"),
    ("make_wood_sword", "Craft wood sword while adjacent to a table (uses 1 wood)"),
    ("make_stone_sword", "Craft stone sword while adjacent to a table (uses 1 wood, 1 stone)"),
    ("make_iron_sword", "Craft iron sword while adjacent to table and furnace (uses 1 wood, 1 coal, 1 iron)"),
)
ACTION_TO_INDEX: dict[str, int] = {aid: i for i, (aid, _txt) in enumerate(ACTION_SPECS)}
MENU: tuple[Choice, ...] = tuple(Choice(id=aid, text=txt) for aid, txt in ACTION_SPECS)

FACING_NAMES: dict[tuple[int, int], str] = {
    (-1, 0): "left",
    (1, 0): "right",
    (0, -1): "up",
    (0, 1): "down",
}
DIRECTION_TO_ACTION: dict[tuple[int, int], str] = {
    (-1, 0): "move_left",
    (1, 0): "move_right",
    (0, -1): "move_up",
    (0, 1): "move_down",
}

ASCII_GLYPHS: dict[str, str] = {
    "player": "@",
    "grass": ".",
    "path": ",",
    "sand": ":",
    "water": "~",
    "lava": "!",
    "tree": "T",
    "stone": "#",
    "coal": "c",
    "iron": "i",
    "diamond": "D",
    "table": "B",
    "furnace": "F",
    "plant": "P",
    "cow": "C",
    "zombie": "Z",
    "skeleton": "S",
    "arrow": ">",
    "void": " ",
}
BACKGROUND_TILES = frozenset({"grass", "path", "sand", "player", "void"})
WALKABLE_TILES = frozenset({"grass", "path", "sand"})


def check_ready() -> None:
    """Verify the optional `crafter` dependency is installed."""
    if importlib.util.find_spec("crafter") is None:
        raise Misconfigured("crafter requires optional extra 'games' (install with: uv sync --extra games)")


def _format_relative_direction(dx: int, dy: int) -> str:
    parts: list[str] = []
    if dy != 0:
        parts.append(f"{abs(dy)} step{'s' if abs(dy) != 1 else ''} {'down' if dy > 0 else 'up'}")
    if dx != 0:
        parts.append(f"{abs(dx)} step{'s' if abs(dx) != 1 else ''} {'right' if dx > 0 else 'left'}")
    return ", ".join(parts) if parts else "here"


def _build_id_map(env: Any) -> dict[int, str]:
    id_to_name: dict[int, str] = {}
    for mat_id, name in env._world._mat_names.items():
        id_to_name[int(mat_id)] = "void" if name is None else str(name)
    for cls, obj_id in env._sem_view._obj_ids.items():
        id_to_name[int(obj_id)] = cls.__name__.lower()
    return id_to_name


class _OrderedObjectSet:
    """Insertion-ordered set replacing `set` in `crafter.engine.World._chunks`.

    Upstream Crafter stores chunk occupants in a Python `set` of `Object` instances whose
    default `object.__hash__` depends on heap addresses (ASLR), causing `_balance_object`
    to despawn different creatures across processes and `PYTHONHASHSEED` runs.
    """

    __slots__ = ("_items",)

    def __init__(self) -> None:
        self._items: dict[Any, None] = {}

    def add(self, item: Any) -> None:
        self._items[item] = None

    def remove(self, item: Any) -> None:
        del self._items[item]

    def discard(self, item: Any) -> None:
        self._items.pop(item, None)

    def copy(self) -> _OrderedObjectSet:
        cloned = _OrderedObjectSet()
        cloned._items = self._items.copy()
        return cloned

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, item: Any) -> bool:
        return item in self._items


def _make_deterministic_crafter(seed: int) -> Any:
    """Upstream `crafter.Env(seed=seed)` whose chunks iterate their objects in insertion order."""
    import crafter
    from crafter import engine, objects

    class _DeterministicWorld(engine.World):
        def reset(self, seed: int | None = None) -> None:
            super().reset(seed=seed)
            self._chunks = defaultdict(_OrderedObjectSet)

    class _DeterministicEnv(crafter.Env):
        def __init__(self, seed: int) -> None:
            super().__init__(seed=seed)
            self._world = _DeterministicWorld(self._area, crafter.constants.materials, (12, 12))
            item_rows = int(np.ceil(len(crafter.constants.items) / self._view[0]))
            self._local_view = engine.LocalView(self._world, self._textures, [self._view[0], self._view[1] - item_rows])
            self._sem_view = engine.SemanticView(
                self._world,
                [objects.Player, objects.Cow, objects.Zombie, objects.Skeleton, objects.Arrow, objects.Plant],
            )

    return _DeterministicEnv(seed=seed)


def _slice_local_view(semantic: np.ndarray, player_pos: tuple[int, int], id_to_name: dict[int, str]) -> list[list[str]]:
    """Extract strictly the ego-centric `9×7` (`7 rows × 9 cols`) patch around `player_pos`."""
    px, py = player_pos
    max_x, max_y = int(semantic.shape[0]), int(semantic.shape[1])
    grid: list[list[str]] = []
    for dy in range(-HALF_H, HALF_H + 1):
        row: list[str] = []
        wy = py + dy
        for dx in range(-HALF_W, HALF_W + 1):
            wx = px + dx
            if 0 <= wx < max_x and 0 <= wy < max_y:
                row.append(id_to_name.get(int(semantic[wx, wy]), "unknown"))
            else:
                row.append("void")
        grid.append(row)
    return grid


class CrafterEnv:
    """BALROG-style ego-centric 9×7 partially-observable Crafter survival environment."""

    name = "crafter"

    def __init__(self) -> None:
        check_ready()
        self._env: Any = None
        self._id_to_name: dict[int, str] = {}
        self._steps: int = 0
        self._return: float = 0.0
        self._done: bool = False
        self._last_note: str = ""
        self._inventory: dict[str, int] = {}
        self._achievements: dict[str, int] = {}
        self._semantic: np.ndarray | None = None
        self._player_pos: tuple[int, int] = (0, 0)
        self._facing: tuple[int, int] = (0, 1)
        self._sleeping: bool = False

    def reset(self, seed: int) -> Observation:
        self._env = _make_deterministic_crafter(int(seed))
        self._env.reset()
        self._id_to_name = _build_id_map(self._env)
        self._steps = 0
        self._return = 0.0
        self._done = False
        self._last_note = "Episode started."
        self._sync_snapshot(
            semantic=self._env._sem_view(),
            player_pos=tuple(int(v) for v in self._env._player.pos),
            inventory=self._env._player.inventory,
            achievements=self._env._player.achievements,
        )
        return self._observe()

    def _sync_snapshot(
        self,
        *,
        semantic: np.ndarray,
        player_pos: tuple[int, int],
        inventory: dict[str, Any],
        achievements: dict[str, Any],
    ) -> None:
        self._semantic = semantic
        self._player_pos = player_pos
        self._inventory = {k: int(v) for k, v in inventory.items()}
        self._achievements = {k: int(v) for k, v in achievements.items()}
        self._facing = (int(self._env._player.facing[0]), int(self._env._player.facing[1]))
        self._sleeping = bool(self._env._player.sleeping)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._env is None:
            raise RuntimeError("CrafterEnv.step() called before reset()")
        if self._done or choice not in ACTION_TO_INDEX:
            raise ValueError(f"unknown choice {choice!r}")

        prev_unlocked = {k for k, v in self._achievements.items() if v > 0}
        prev_inv = dict(self._inventory)

        idx = ACTION_TO_INDEX[choice]
        _, reward, done, info = self._env.step(idx)
        self._steps += 1
        self._return += float(reward)
        self._done = bool(done)
        self._sync_snapshot(
            semantic=info["semantic"],
            player_pos=tuple(int(v) for v in info["player_pos"]),
            inventory=info["inventory"],
            achievements=info["achievements"],
        )

        new_unlocked = sorted(k for k, v in self._achievements.items() if v > 0 and k not in prev_unlocked)
        inv_deltas = [
            f"{k} {'+' if self._inventory[k] > prev_inv.get(k, 0) else ''}{self._inventory[k] - prev_inv.get(k, 0)}"
            for k in (*VITAL_KEYS, *ITEM_KEYS)
            if self._inventory.get(k, 0) != prev_inv.get(k, 0)
        ]
        note_parts = [f"action={choice}"]
        if new_unlocked:
            note_parts.append(f"unlocked={','.join(new_unlocked)}")
        if inv_deltas:
            note_parts.append("changes: " + ", ".join(inv_deltas))
        if self._done and self._inventory.get("health", 0) <= 0:
            note_parts.append("player died")
        self._last_note = "; ".join(note_parts)

        obs = self._observe()
        n_ach = sum(1 for v in self._achievements.values() if v > 0)
        progress = n_ach / float(len(ACHIEVEMENTS))
        health = self._inventory.get("health", 0)

        if self._done:
            return obs, Outcome(
                done=True,
                reward=progress,
                success=(n_ach >= 5 and health > 0),
                progress=progress,
                note=self._last_note,
            )
        return obs, Outcome(
            done=False,
            success=None,
            reward=progress,
            progress=progress,
            note=self._last_note,
        )

    def metrics(self) -> dict[str, float]:
        """Per-episode upstream statistics: unlocked achievements (`ach_*`), return, length, health."""
        n_ach = sum(1 for v in self._achievements.values() if v > 0)
        out: dict[str, float] = {
            "progress": n_ach / float(len(ACHIEVEMENTS)),
            "achievements": float(n_ach),
            "return": self._return,
            "length": float(self._steps),
            "survived_steps": float(self._steps),
            "health": float(self._inventory.get("health", 0)),
        }
        for name in ACHIEVEMENTS:
            out[f"ach_{name}"] = float(self._achievements.get(name, 0) > 0)
        return out

    def _observe(self) -> Observation:
        assert self._semantic is not None
        local_grid = _slice_local_view(self._semantic, self._player_pos, self._id_to_name)
        fx, fy = self._facing
        facing_name = FACING_NAMES.get(self._facing, "down")
        ahead_tile = local_grid[HALF_H + fy][HALF_W + fx]

        nearby: list[dict[str, Any]] = []
        for row_idx, row in enumerate(local_grid):
            dy = row_idx - HALF_H
            for col_idx, tile in enumerate(row):
                dx = col_idx - HALF_W
                if (dx == 0 and dy == 0) or tile in BACKGROUND_TILES:
                    continue
                dist = abs(dx) + abs(dy)
                nearby.append(
                    {
                        "kind": tile,
                        "dx": dx,
                        "dy": dy,
                        "dist": dist,
                        "direction": _format_relative_direction(dx, dy),
                    }
                )
        nearby.sort(key=lambda item: (item["dist"], abs(item["dy"]), abs(item["dx"]), item["dy"], item["dx"], item["kind"]))

        unlocked = sorted(k for k, v in self._achievements.items() if v > 0)
        vitals = {k: self._inventory.get(k, 0) for k in VITAL_KEYS}
        items = {k: self._inventory.get(k, 0) for k in ITEM_KEYS}
        daylight = round(float(self._env._world.daylight), 2)

        ascii_rows = ["".join(ASCII_GLYPHS.get(tile, "?") for tile in row) for row in local_grid]
        inv_held = [f"{k}={v}" for k, v in items.items() if v > 0]
        nearby_lines = [
            f"  - {item['kind']}: {item['direction']} (dx={item['dx']:+d}, dy={item['dy']:+d}, dist={item['dist']})"
            for item in nearby[:12]
        ]

        lines = [
            f"Step {self._steps} | Status: {'sleeping' if self._sleeping else 'awake'} | Daylight: {daylight:.2f}",
            f"Vitals: health={vitals['health']}/9, food={vitals['food']}/9, drink={vitals['drink']}/9, energy={vitals['energy']}/9",
            f"Facing: {facing_name} | Tile directly ahead: {ahead_tile}",
            f"Inventory: {', '.join(inv_held) if inv_held else '(empty)'}",
            f"Achievements ({len(unlocked)}/{len(ACHIEVEMENTS)}): {', '.join(unlocked) if unlocked else '(none)'}",
            f"Last step: {self._last_note}",
            "Local 9x7 ego-centric map (@ = you, up = north, right = east):",
            *ascii_rows,
            "Legend: @ player, . grass, , path, : sand, ~ water, ! lava, T tree, # stone, c coal, i iron, D diamond, B table, F furnace, P plant, C cow, Z zombie, S skeleton",
            "Nearby visible objects/resources (within 9x7 view):" if nearby_lines else "Nearby visible objects/resources: none in 9x7 view.",
            *nearby_lines,
        ]

        data: dict[str, Any] = {
            "vitals": vitals,
            "inventory": items,
            "facing": facing_name,
            "facing_delta": [fx, fy],
            "ahead": ahead_tile,
            "sleeping": self._sleeping,
            "daylight": daylight,
            "local_view": local_grid,
            "nearby": nearby,
            "achievements_unlocked": unlocked,
            "achievements_count": len(unlocked),
            "step": self._steps,
            "last_note": self._last_note,
        }
        situation = (
            f"step={self._steps} ach={len(unlocked)}/{len(ACHIEVEMENTS)} "
            f"hp={vitals['health']} food={vitals['food']} drink={vitals['drink']} energy={vitals['energy']} ahead={ahead_tile}"
        )
        return Observation(
            text="\n".join(lines),
            menu=() if self._done else MENU,
            data=data,
            situation=situation,
            progress=len(unlocked) / float(len(ACHIEVEMENTS)),
        )


def _step_toward_targets(local_view: list[list[str]], targets: set[str], facing: tuple[int, int]) -> str | None:
    """Ego-centric BFS strictly inside the 9×7 `local_view` to face/interact with or step toward `targets`."""
    # Check adjacent targets first: if already facing one, `do`; else turn to face it.
    fx, fy = facing
    ahead = local_view[HALF_H + fy][HALF_W + fx]
    if ahead in targets:
        return "do"
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        if local_view[HALF_H + dy][HALF_W + dx] in targets:
            return DIRECTION_TO_ACTION[(dx, dy)]

    # Local 9x7 BFS through walkable tiles only (never stepping into lava/water/obstacles).
    start = (HALF_W, HALF_H)
    queue: deque[tuple[int, int, tuple[int, int] | None]] = deque([(start[0], start[1], None)])
    visited: set[tuple[int, int]] = {start}
    while queue:
        cx, cy, first_dir = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < VIEW_W and 0 <= ny < VIEW_H) or (nx, ny) in visited:
                continue
            tile = local_view[ny][nx]
            step_dir = first_dir if first_dir is not None else (dx, dy)
            if tile in targets:
                return DIRECTION_TO_ACTION[step_dir]
            if tile in WALKABLE_TILES:
                visited.add((nx, ny))
                queue.append((nx, ny, step_dir))
    return None


def _has_adjacent_tile(local_view: list[list[str]], tile_name: str) -> bool:
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            if local_view[HALF_H + dy][HALF_W + dx] == tile_name:
                return True
    return False


def forage(_env: Any, observation: Observation) -> str:
    """Ego-centric reactive survival & crafting baseline reading ONLY `Observation.data`."""
    data = observation.data
    vitals: dict[str, int] = data["vitals"]
    inv: dict[str, int] = data["inventory"]
    local_view: list[list[str]] = data["local_view"]
    facing = (int(data["facing_delta"][0]), int(data["facing_delta"][1]))
    ahead: str = data["ahead"]
    unlocked: set[str] = set(data["achievements_unlocked"])
    step: int = int(data["step"])

    if data["sleeping"]:
        return "noop"

    # 1. Self-defense against immediately adjacent hostiles.
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        if local_view[HALF_H + dy][HALF_W + dx] in ("zombie", "skeleton"):
            return "do" if (dx, dy) == facing else DIRECTION_TO_ACTION[(dx, dy)]

    # 2. Sleep when low on energy (or once safely to unlock `wake_up`).
    hostile_near = any(item["kind"] in ("zombie", "skeleton") and item["dist"] <= 3 for item in data["nearby"])
    if vitals["energy"] <= 2 or (vitals["energy"] <= 6 and "wake_up" not in unlocked and not hostile_near):
        return "sleep"

    # 3. Urgent thirst or first drink achievement.
    if vitals["drink"] <= 4 or "collect_drink" not in unlocked:
        act = _step_toward_targets(local_view, {"water"}, facing)
        if act is not None:
            return act

    # 4. Craft at an adjacent crafting table.
    near_table = _has_adjacent_tile(local_view, "table")
    if near_table:
        if "make_wood_pickaxe" not in unlocked and inv["wood"] >= 1:
            return "make_wood_pickaxe"
        if "make_stone_pickaxe" not in unlocked and inv["wood"] >= 1 and inv["stone"] >= 1:
            return "make_stone_pickaxe"
        if "make_wood_sword" not in unlocked and inv["wood"] >= 1:
            return "make_wood_sword"
        if "make_stone_sword" not in unlocked and inv["wood"] >= 1 and inv["stone"] >= 1:
            return "make_stone_sword"

    # 5. Place table once we have enough wood (2 wood to place + 1 wood to craft wood pickaxe).
    if "place_table" not in unlocked and inv["wood"] >= 3 and ahead in WALKABLE_TILES:
        return "place_table"

    # 6. Place plant or stone when ready.
    if "place_plant" not in unlocked and inv["sapling"] >= 1 and ahead == "grass":
        return "place_plant"
    if "place_stone" not in unlocked and inv["stone"] >= 1 and ahead in WALKABLE_TILES and ("make_stone_pickaxe" in unlocked or inv["stone"] >= 2):
        return "place_stone"

    # 7. Walk back to a visible table if ready to craft a missing tool.
    can_craft_at_table = (
        ("make_wood_pickaxe" not in unlocked and inv["wood"] >= 1)
        or ("make_stone_pickaxe" not in unlocked and inv["wood"] >= 1 and inv["stone"] >= 1)
        or ("make_wood_sword" not in unlocked and inv["wood"] >= 1)
    )
    if can_craft_at_table and not near_table:
        act = _step_toward_targets(local_view, {"table"}, facing)
        if act is not None and act != "do":
            return act

    # 8. Resource gathering priorities based on current tools and missing achievements.
    want_targets: list[set[str]] = []
    if inv["wood"] < 4 or "collect_wood" not in unlocked:
        want_targets.append({"tree"})
    if inv["wood_pickaxe"] >= 1 and ("collect_stone" not in unlocked or inv["stone"] < 2):
        want_targets.append({"stone"})
    if inv["wood_pickaxe"] >= 1 and "collect_coal" not in unlocked:
        want_targets.append({"coal"})
    if inv["stone_pickaxe"] >= 1 and "collect_iron" not in unlocked:
        want_targets.append({"iron"})
    if vitals["food"] <= 5 or "eat_cow" not in unlocked:
        want_targets.append({"cow"})
    want_targets.append({"tree", "cow", "water"})

    for target_set in want_targets:
        act = _step_toward_targets(local_view, target_set, facing)
        if act is not None:
            return act

    # 9. Opportunistically collect sapling from grass if still needed.
    if "collect_sapling" not in unlocked and ahead == "grass" and step % 2 == 0:
        return "do"

    # 10. Deterministic safe exploration (avoiding lava & blocked tiles).
    dirs = ((0, -1), (1, 0), (0, 1), (-1, 0))
    offset = (step // 10) % 4
    for i in range(4):
        dx, dy = dirs[(offset + i) % 4]
        if local_view[HALF_H + dy][HALF_W + dx] in WALKABLE_TILES:
            return DIRECTION_TO_ACTION[(dx, dy)]
    return "noop"


POLICIES = {"forage": forage}
