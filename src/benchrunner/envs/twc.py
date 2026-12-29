"""TextWorld Commonsense (`twc`) run under TextWorldExpress's own environment API.

Upstream of record: `cognitiveailab/TextWorldExpress` @ `db0e6c09802a9e66ed535fc81155f27b4cd3cbac` ("Release 1.1.0",
Apache-2.0). The `textworld-express==1.1.0` wheel we execute is byte-identical to that commit (`textworld_express.py`
and `textworld-express.jar`); the `1.1.0` git tag points one commit earlier, at a different jar.

Every reset and step goes through upstream's `textworld_express.py::TextWorldExpressEnv` (subclassed here only to
launch the JVM without host credentials), so these upstream rules hold unchanged:

* Game: `twc` with upstream's default generation parameters (`GameGenerator.scala::mkTWC`: `numLocations=3`,
  `numItemsToPutAway=4`, `includeDoors=0`, `limitInventorySize=0`). TextWorldExpress publishes no other TWC setting.
* Folds: `PythonInterface.scala::getSeedsDev` / `getSeedsTest` (seeds 10000-10999 / 20000-20999).
* Score: `TWCGame.scala::TWCGameScoring.doScoring`, 1 point per task item in the inventory and 2 per item in one of
  its canonical containers, normalised by `2 * items` (`info['score']`); `tasksuccess` once every item is placed.
* Termination: `TextWorldExpressEnv.step` sets `done` when `numMoves > envStepLimit` (default 100, so the 101st command
  is the last), when the normalised score reaches 1, or when the game reports success or failure.
* Commands: free text. A command not among `validActions` returns "Unknown action: I'm not sure what you mean." and
  still counts as a move; `help` returns the task description and costs nothing.
* The agent sees what `step` returns: the observation, `look`, `inventory`, `taskDescription`, `score`, `scoreRaw`,
  `numMoves`, and `validActions` (offered as the menu, in upstream's shuffled order).
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from .. import dataset
from ..sandbox import worker_env
from ..types import Choice, Misconfigured, Observation, Outcome

ENV_STEP_LIMIT = 100
"""`TextWorldExpressEnv(envStepLimit=100)` default."""
MAX_TICKS = 2 * ENV_STEP_LIMIT
"""Agent turns per episode. Upstream's wrapper ends the game after 101 counted commands; only `help` is uncounted, so
this cap binds only an agent that asks for help 100 times."""
GAME = "twc"
GAME_PARAMS = ""
"""Upstream's defaults; the generation properties are checked against `DEFAULT_PROPERTIES` at every reset."""
DEFAULT_PROPERTIES = {"numLocations": 3, "numItemsToPutAway": 4, "includeDoors": 0, "limitInventorySize": 0}
RUNTIME = "textworld-express==1.1.0"
DEV = range(10000, 10036)
"""The first 36 seeds of upstream's dev fold (10000-10999)."""
TEST = range(20000, 21000)
"""Upstream's whole test fold."""
# The wheel and the `1.1.0` git tag have different JAR digests. Pin the distribution we execute.
_ASSETS = {
    "textworld-express.jar": "23da9ab053dde2de003b4556a2734af3225dc3a0ef8af7354df53aafb5c77d99",
    "twc_objects.folds.json": "261888d423668bdfcd81c49bba51d9f84b1d55c9aa12e1ca16fa6a7cf2469729",
}


def _runtime() -> Path:
    spec = importlib.util.find_spec("textworld_express")
    if not spec or not spec.origin or not importlib.util.find_spec("py4j"):
        raise Misconfigured("twc needs textworld-express==1.1.0 (install the science extra)")
    if not shutil.which("java"):
        raise Misconfigured("twc needs a Java runtime on PATH (Java 8 or newer)")
    root = Path(spec.origin).resolve().parent
    for name, digest in _ASSETS.items():
        if not (root / name).is_file() or dataset.sha256(root / name) != digest:
            raise Misconfigured(f"twc: {name} differs from textworld-express==1.1.0")
    return root


def check_ready() -> None:
    _runtime()


@contextmanager
def _simulator() -> Iterator[Any]:
    """Use the native JSON API in an authenticated, credential-free, episode-owned JVM."""
    root = _runtime()
    from py4j.java_gateway import GatewayParameters, JavaGateway, find_jar_path

    # The upstream Python launcher inherits credentials and enables an unauthenticated callback server.
    classpath = os.pathsep.join((find_jar_path(), str(root / "textworld-express.jar")))
    cmd = [
        "java",
        "-Xmx96m",
        "-XX:+UseSerialGC",
        "-XX:TieredStopAtLevel=1",
        "-cp",
        classpath,
        "py4j.GatewayServer",
        "--die-on-broken-pipe",
        "--enable-auth",
        "0",
    ]
    with subprocess.Popen(cmd, env=worker_env(), cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            port = int(proc.stdout.readline())
            token = proc.stdout.readline().decode().strip()
            if not token:
                raise Misconfigured("twc: JVM gateway did not enable authentication")
            # Keep draining the JVM's stdout (upstream's gold agent prints there) so the simulator never blocks on a full pipe.
            threading.Thread(target=_drain, args=(proc.stdout,), daemon=True).start()
            gateway = JavaGateway(gateway_parameters=GatewayParameters(port=port, auth_token=token, read_timeout=10))
            try:
                yield gateway.jvm.textworldexpress.runtime.PythonInterface()
            finally:
                # Mark disconnected before closing sockets and stopping the JVM so Py4J's weakref
                # finalizers on JavaObjects skip remote GC commands instead of logging ConnectionRefusedError.
                client = getattr(gateway, "_gateway_client", None)
                if client is not None:
                    client.is_connected = False
                gateway.close(keep_callback_server=True)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


def _drain(stream: Any) -> None:
    with contextlib.suppress(Exception):
        while stream.read(65536):
            pass


@functools.cache
def _upstream_class() -> type:
    """`textworld_express.TextWorldExpressEnv` with its JVM launcher replaced; load/reset/step are upstream's code."""
    from textworld_express import TextWorldExpressEnv

    class _Upstream(TextWorldExpressEnv):
        def __init__(self, server: Any, envStepLimit: int) -> None:
            # Mirrors TextWorldExpressEnv.__init__ after the gateway is up.
            self.server = server
            self.lastStepScore = 0
            self.envStepLimit = envStepLimit
            self.runHistory = []
            self.clearRunHistory()
            self.seed = None
            self.gameName = None
            self.gameParams = ""
            self.gameFold = "train"
            self.generateGoldPath = False

        def close(self) -> None:  # `_simulator` owns the JVM
            pass

        def __del__(self) -> None:
            pass

    return _Upstream


def fold(seed: int) -> str:
    """Upstream fold of a BenchRunner case seed."""
    if seed in DEV:
        return "dev"
    if seed in TEST:
        return "test"
    raise ValueError(f"unknown twc scenario {seed}")


def _reset(env: Any, seed: int, *, gold: bool = False) -> tuple[str, dict[str, Any]]:
    obs, info = env.reset(seed=seed, gameFold=fold(seed), gameName=GAME, gameParams=GAME_PARAMS, generateGoldPath=gold)
    props = env.getGenerationProperties()
    expected = {**DEFAULT_PROPERTIES, "seed": seed, "gameSet": 2 if fold(seed) == "dev" else 3}
    if props != expected or info["score"] != 0 or info["tasksuccess"] or info["taskfailure"]:
        raise Misconfigured(f"twc: unexpected starting state for seed {seed}: {props}")
    return obs, info


def scenarios() -> Iterator[tuple[int, str]]:
    """Ingestion only. Group by initial room, room set and item placements, ignoring compass rotations."""
    with _simulator() as server:
        env = _upstream_class()(server, ENV_STEP_LIMIT)
        for seed in (*DEV, *TEST):
            _reset(env, seed)
            game = server.game()
            rooms = sorted(room.name() for room in game.locations())
            objects = game.scorer().taskObjects()
            placements = sorted((obj.name(), obj.currentContainer().name()) for obj in map(objects.apply, range(objects.size())))
            key = json.dumps([rooms, game.agentLocation().name(), placements])
            yield seed, f"house-{dataset.rank(key, 'twc'):016x}"


def gold_action_sequence(seed: int) -> list[str]:
    """Upstream's gold path (`reset(generateGoldPath=True)`; `getGoldActionSequence()`), from a JVM of its own.

    Upstream's gold agent is an unseeded random walk (`TWCGame.scala::mkGameWithGoldPath` retries it up to 50 times),
    so the path varies between calls. It begins with the `look around` that `reset` already performs.
    """
    with _simulator() as server:
        env = _upstream_class()(server, ENV_STEP_LIMIT)
        _reset(env, seed, gold=True)
        path = [str(action) for action in env.getGoldActionSequence()]
    if not path or path[0].startswith("ERROR"):
        raise Misconfigured(f"twc: upstream's gold agent found no path for seed {seed}")
    return path


class TWC:
    """One TWC game per reset through upstream's `TextWorldExpressEnv` (the JVM is reused across resets)."""

    name = "twc"

    def __init__(self) -> None:
        self._resources = ExitStack()
        self._env: Any = None
        self._info: dict[str, Any] = {}
        self._observation = ""
        self._valid: tuple[str, ...] = ()
        self._ticks = 0
        self._done = True

    def close(self) -> None:
        self._valid = ()
        self._done = True
        try:
            self._resources.close()
        finally:
            self._env = None

    def _upstream(self) -> Any:
        if self._env is None:
            self._env = _upstream_class()(self._resources.enter_context(_simulator()), ENV_STEP_LIMIT)
        return self._env

    def reset(self, seed: int) -> Observation:
        fold(seed)  # ValueError for a seed outside the case set
        obs, info = _reset(self._upstream(), seed)
        self._ticks = 0
        return self._record(obs, info)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._env is None or self._done:
            raise ValueError("twc episode is not active")
        if not isinstance(choice, str):
            raise ValueError(f"twc commands are text, got {type(choice).__name__}")
        obs, _reward, _done, info = self._env.step(choice)
        self._ticks += 1
        if info["taskfailure"] or not 0 <= info["score"] <= 1:
            raise Misconfigured(f"twc: simulator error: {info['observation']!r}")
        observation = self._record(obs, info)
        score = float(info["score"])
        return observation, Outcome(
            done=self._done,
            success=bool(info["tasksuccess"]) if self._done else None,
            reward=score,
            progress=score,
            note=" ".join(str(obs).split())[:240],
        )

    def _record(self, obs: str, info: dict[str, Any]) -> Observation:
        self._observation = str(obs)
        self._info = {k: v for k, v in info.items() if k != "validActions"}
        self._done = bool(info["done"])
        self._valid = tuple(str(a) for a in info["validActions"])
        if not self._done and (not self._valid or len(set(self._valid)) != len(self._valid) or "" in self._valid):
            raise Misconfigured("twc: missing or ambiguous valid actions")
        return self._observe()

    def _observe(self) -> Observation:
        info = self._info
        sections = (
            str(info["taskDescription"]).rstrip(),
            f"Observation:\n{self._observation.rstrip()}",
            f"Look:\n{str(info['look']).rstrip()}",
            str(info["inventory"]).rstrip(),
            f"Score: {info['score']} ({info['scoreRaw']} points). Moves: {info['numMoves']} of {ENV_STEP_LIMIT}.",
        )
        active = not self._done
        return Observation(
            text="\n\n".join(sections),
            menu=tuple(Choice(a, a, kind=a.split()[0]) for a in self._valid) if active else (),
            open_action=active,
            data={**info, "observation": self._observation, "env_step_limit": ENV_STEP_LIMIT, "step": self._ticks},
            progress=float(info["score"]),
        )

    def valid_actions(self) -> tuple[str, ...]:
        """Upstream's `validActions` for the current state, in upstream's order."""
        return self._valid

    def metrics(self) -> dict[str, float]:
        if not self._info:
            return {}
        return {
            "score": float(self._info["score"]),
            "score_raw": float(self._info["scoreRaw"]),
            "success": float(bool(self._info["tasksuccess"])),
            "moves": float(self._info["numMoves"]),
        }


def tidy(_env, obs: Observation) -> str:
    """Try common household associations and alternate routes using only visible text."""
    actions = [c.id for c in obs.menu]
    look = obs.data["look"]
    for action in actions:
        if action.startswith("take ") and any(f"{prefix} {action[5:]}." in look for prefix in ("see a", "see an", "also a", "also an")):
            return action
    for line in str(obs.data["inventory"]).splitlines()[1:]:
        item = line.strip().partition(" ")[2]
        if item.startswith(("rotten ", "used ")):
            destination = "trash can"
        elif item.startswith(("dirty ", "clean ")):
            clothing = item.endswith(("dress", "shirt", "socks", "coat", "pants", "skirt"))
            if item.startswith("dirty "):
                destination = "washing machine" if clothing else "dishwasher"
            else:
                destination = "wardrobe" if clothing else "cutlery drawer"
        else:
            continue
        for command in (f"put {item} in {destination}", f"open {destination}"):
            if command in actions:
                return command
    moves = sorted(a for a in actions if a.startswith("move "))
    move = moves[(obs.data["step"] // 2) % len(moves)]
    direction = move.split()[-1]
    door = f"open door to {direction}"
    return door if door in actions and f"To the {direction.title()} you see a closed" in look else move
