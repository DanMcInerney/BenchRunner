"""ALFWorld evaluation games executed by the pinned TextWorld PDDL environment."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

from .. import native
from ..dataset import default_data_dir
from ..types import Choice, Misconfigured, Observation, Outcome

ZIP_NAME = "json_2.1.3_tw-pddl.zip"
UPSTREAM_COMMIT = "1558ba46d078279ecb4c5d33a6cdffc96714a2d2"
MAX_STEPS = 50  # configs/base_config.yaml: dagger.training.max_nb_steps_per_episode (textworld `Limit` wrapper)
NOTHING_HAPPENS = "Nothing happens."  # textworld/envs/pddl/pddl.py::PddlEnv.step on an inadmissible command
SPLITS = {"dev": "valid_seen", "heldout": "valid_unseen"}
# sha256 of the `pddl_domain` every evaluation game embeds, and of its `grammar` with the task sentence replaced by
# "TASK": verify these inputs before handing them to TextWorld.
DOMAIN_SHA256 = "0af55e7f92d12b09d28515aa730e4d03fddd17228ef1fd7b18a3ee8ba49b27b9"
GRAMMAR_SHA256 = "c26b5b68247e86d4f38d9f6b1dd84759930880d415127641cf3084bedcbe5b0f"
_TASK_RULE = re.compile(r'"task": \[\s*\{\s*"rhs": "((?:[^"\\]|\\.)*)"\s*\}\s*\]')


def list_games(root: Path | None = None) -> dict[str, list[str]]:
    """Sorted upstream game paths for `valid_seen` (dev) and `valid_unseen` (heldout)."""
    zpath = (root or default_data_dir() / "alfworld").expanduser() / "raw" / ZIP_NAME
    with zipfile.ZipFile(zpath) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith("game.tw-pddl"))
    return {split: [n for n in names if f"/{folder}/" in n] for split, folder in SPLITS.items()}


def check_ready(root: Path | None = None) -> None:
    """Verify the ingested `game.tw-pddl` archive holds dev/heldout games, else raise `Misconfigured`."""
    base = (root or default_data_dir() / "alfworld").expanduser()
    try:
        games = list_games(base)
    except (FileNotFoundError, zipfile.BadZipFile, OSError) as exc:
        raise Misconfigured(f"alfworld games archive missing or unreadable under {base / 'raw'}: {exc}") from exc
    if not games.get("dev") or not games.get("heldout"):
        raise Misconfigured(f"alfworld games archive under {base / 'raw'} has no dev/heldout games")


class ALFWorld:
    """One ALFWorld text game per episode, as upstream's `AlfredTWEnv` evaluation plays it."""

    name = "alfworld"

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or default_data_dir() / "alfworld").expanduser()
        self.games = list_games(self.root)
        self.game_path = ""
        self.task = ""
        self.walkthrough: list[str] = []
        self.steps = 0
        self.won = False
        self.done = True
        self.feedback = ""
        self._engine = native.Episode("alfworld")
        self._commands: list[str] = []

    def reset(self, seed: int) -> Observation:
        split = "dev" if seed < 1000 else "heldout"
        pool = self.games[split]
        index = seed % 1000
        if not 0 <= index < len(pool):
            raise ValueError(f"unknown alfworld seed {seed}: {split} has {len(pool)} games")
        return self.load_game(pool[index])

    def load_game(self, game_path: str) -> Observation:
        with zipfile.ZipFile(self.root / "raw" / ZIP_NAME) as zf:
            data = json.loads(zf.read(game_path))
        if hashlib.sha256(data["pddl_domain"].encode()).hexdigest() != DOMAIN_SHA256:
            raise Misconfigured(f"alfworld {game_path}: PDDL domain differs from the pinned alfred.pddl")
        task = _TASK_RULE.search(data["grammar"])
        blank = data["grammar"][: task.start(1)] + "TASK" + data["grammar"][task.end(1) :] if task else ""
        if hashlib.sha256(blank.encode()).hexdigest() != GRAMMAR_SHA256:
            raise Misconfigured(f"alfworld {game_path}: grammar differs from the pinned alfred.twl2")
        self.game_path = game_path
        self.task = json.loads(f'"{task.group(1)}"')
        self.walkthrough = list(data.get("walkthrough") or [])
        self.steps = 0
        self._update(self._engine.start({"game": data, "max_steps": MAX_STEPS}))
        return self.observe()

    def _update(self, state: dict) -> None:
        self.feedback, self.won, self.done = state["text"], state["won"], state["done"]
        self._commands = state["commands"]

    def admissible(self) -> list[str]:
        return self._commands.copy()

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self.done:
            raise ValueError("alfworld episode is already finished")
        self._update(self._engine.advance(str(choice).strip()))
        self.steps += 1
        outcome = Outcome(
            done=self.done,
            success=self.won if self.done else None,
            reward=1.0 if self.won else (0.0 if self.done else None),
            note=self.feedback,
        )
        return self.observe(), outcome

    def observe(self) -> Observation:
        return Observation(
            text=self.feedback,
            menu=() if self.done else tuple(Choice(id=c, text=c) for c in self.admissible()),
            open_action=not self.done,
            data={"won": self.won, "step": self.steps},
            situation=hashlib.sha256(repr((self.feedback, self._commands)).encode()).hexdigest()[:16],
        )


def cycle_policy(env: ALFWorld, observation: Observation) -> str:
    return observation.menu[env.steps % len(observation.menu)].id


def walkthrough_policy(env: ALFWorld, observation: Observation) -> str:
    """Upstream's expert walkthrough stored in the game file (`PddlEnv.walkthrough`), then `look`."""
    return env.walkthrough[env.steps] if env.steps < len(env.walkthrough) else "look"


POLICIES = {"cycle": cycle_policy}
