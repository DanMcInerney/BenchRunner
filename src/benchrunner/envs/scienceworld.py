"""ScienceWorld run under upstream's own environment API and evaluation protocol.

Upstream of record: `allenai/ScienceWorld` @ `5d569f9e4ff43ab6242a3622f7e25f9bc367ccd1` (release 1.2.3, Apache-2.0;
the `scienceworld==1.2.3` wheel we execute is byte-identical: same `scienceworld.py` and `scienceworld.jar`).
Paper: Wang et al., "ScienceWorld: Is your Agent Smarter than a 5th Grader?", EMNLP 2022 (arXiv:2203.07540).

Every step goes through upstream's `scienceworld.py::ScienceWorldEnv.step` (subclassed here only to launch the JVM
without host credentials). The protocol is the one behind the paper's Table 2 ("Zero-shot performance of the agents on
test variations"), as fixed by the paper and the official baseline agents it cites:

* `envStepLimit=100` (`ScienceWorldEnv` default; paper Sec. 4 "we used 100 in all experiments"). Upstream completes
  the episode when `numMoves > envStepLimit`, when the score is negative (task failure), or when the task is done.
* Simplifications `"easy"`: the `--simplification_str` of `cognitiveailab/drrn-scienceworld` (README) and the default of
  `cognitiveailab/t5-scienceworld` `main.py`. Upstream's README warns the preset differs from paper App. B.5 (it omits
  `openContainers`); we follow the code that produced the reported numbers.
* Test split: every variation in `get_variations_test()`, one episode each (paper App. C.2, `t5-scienceworld main.py`).
* Episode score: the last `info['score']` (0-100), with the failure sentinel (negative) counted as 0
  (`examples/random_agent.py`, `t5-scienceworld main.py`), reported on the paper's 0-1 scale.
* The agent sees upstream's step output: the observation, `info['look']`, `info['inv']`, `info['taskDesc']`, the score
  and move count, and may send any text (`step(input_str)` parses free text; unparseable input returns "No known action
  matches that input." and costs no move). `info['valid']` (`get_valid_action_object_combinations()`, the valid-action
  detection aid used by Random-Valid, DRRN, BC-T5 and TDT-T5) is offered as the menu, in upstream's order.
* Agent turns are capped at `2 * envStepLimit` (`t5-scienceworld main.py`: `max_steps = env_step_limit * 2`), because
  free actions (look, inventory, task, invalid input) do not advance upstream's move counter.

Each episode runs in a freshly launched JVM, so a case never depends on the cases a worker ran before (upstream's
scripts reuse one JVM across variations). Upstream is still not reproducible across launches, and that quirk is kept:
object sets iterate in identity-hash order and the shared `scala.util.Random` is drawn in that order (animals, weather,
books, pictures, the oracle), so two runs of one variation can differ from the first observation on. Launched with
`-XX:hashCode=2` (`jvm_options`; every identity hash equal) upstream and this adapter both become deterministic, which
is how the golden vectors compare them step by step; production runs use the JVM's defaults, as upstream does.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import importlib.util
import os
import random
import shutil
import subprocess
import threading
import weakref
from collections.abc import Sequence
from typing import Any

from ..sandbox import worker_env
from ..types import Choice, Misconfigured, Observation, Outcome

ENV_STEP_LIMIT = 100
"""`ScienceWorldEnv(envStepLimit=100)`: upstream completes the episode once `numMoves > envStepLimit`."""
SIMPLIFICATIONS = "easy"
"""`--simplification_str easy` of the official DRRN and T5 baseline scripts (teleport, open doors, self-watering pots,
and no electrical actions outside the electrical tasks)."""
MAX_TICKS = 2 * ENV_STEP_LIMIT
"""Agent turns per episode: `t5-scienceworld main.py` caps its loop at `env_step_limit * 2` because free actions do not
count as moves."""
RUNTIME = "scienceworld==1.2.3"
JAR_SHA256 = "f4e1fdce0cdabe1bab7128a7e78ea820210d9db3c28d7272bcbbc3f3a1c5f0d7"

# (task, first dev variation, first test variation, number of variations) at the pinned commit:
# `get_variations_dev()[0]`, and `get_variations_test() == range(test_first, max_variations)` (verified live in tests).
TASKS: tuple[tuple[str, int, int, int], ...] = (
    ("boil", 14, 21, 30),
    ("change-the-state-of-matter-of", 14, 21, 30),
    ("chemistry-mix", 16, 24, 32),
    ("chemistry-mix-paint-secondary-color", 18, 27, 36),
    ("chemistry-mix-paint-tertiary-color", 18, 27, 36),
    ("find-animal", 150, 225, 300),
    ("find-living-thing", 150, 225, 300),
    ("find-non-living-thing", 150, 225, 300),
    ("find-plant", 150, 225, 300),
    ("freeze", 14, 21, 30),
    ("grow-fruit", 62, 93, 126),
    ("grow-plant", 62, 93, 126),
    ("identify-life-stages-1", 6, 9, 14),
    ("identify-life-stages-2", 4, 6, 10),
    ("inclined-plane-determine-angle", 84, 126, 168),
    ("inclined-plane-friction-named-surfaces", 692, 1038, 1386),
    ("inclined-plane-friction-unnamed-surfaces", 80, 120, 162),
    ("lifespan-longest-lived", 62, 93, 125),
    ("lifespan-longest-lived-then-shortest-lived", 62, 93, 125),
    ("lifespan-shortest-lived", 62, 93, 125),
    ("measure-melting-point-known-substance", 218, 327, 436),
    ("measure-melting-point-unknown-substance", 150, 225, 300),
    ("melt", 14, 21, 30),
    ("mendelian-genetics-known-plant", 60, 90, 120),
    ("mendelian-genetics-unknown-plant", 240, 360, 480),
    ("power-component", 10, 15, 20),
    ("power-component-renewable-vs-nonrenewable-energy", 10, 15, 20),
    ("test-conductivity", 450, 675, 900),
    ("test-conductivity-of-unknown-substances", 300, 450, 600),
    ("use-thermometer", 270, 405, 540),
)
TASK_NAMES: tuple[str, ...] = tuple(task for task, *_ in TASKS)

# Development: the first dev variation of each task (a fixed subset of upstream's dev fold).
DEV_CATALOG: tuple[tuple[str, int], ...] = tuple((task, dev) for task, dev, _, _ in TASKS)
# Held out: every test variation of every task (1,819). Seeds 1000-1059 keep their earlier meaning (the first two test
# variations of each task, round-major); seeds from 1060 enumerate the remaining test variations task by task.
HELDOUT_CATALOG: tuple[tuple[str, int], ...] = (
    *((task, first + r) for r in (0, 1) for task, _, first, _ in TASKS),
    *((task, var) for task, _, first, end in TASKS for var in range(first + 2, end)),
)
DEV_SEEDS: tuple[int, ...] = tuple(range(len(DEV_CATALOG)))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(1000, 1000 + len(HELDOUT_CATALOG)))

SEED_CATALOG: dict[int, tuple[str, int]] = {
    **dict(zip(DEV_SEEDS, DEV_CATALOG, strict=True)),
    **dict(zip(HELDOUT_SEEDS, HELDOUT_CATALOG, strict=True)),
}
_ALL_CATALOG: tuple[tuple[str, int], ...] = DEV_CATALOG + HELDOUT_CATALOG
_LIVE_INSTANCES: weakref.WeakSet[ScienceWorld] = weakref.WeakSet()


def check_ready() -> None:
    """Verify both the `scienceworld` Python package and a `java` runtime are available."""
    if importlib.util.find_spec("scienceworld") is None:
        raise Misconfigured("scienceworld is not installed; install with `uv sync --extra science` (requires Java >= 8)")
    if shutil.which("java") is None:
        raise Misconfigured("java executable not found on PATH; ScienceWorld requires a Java runtime (JDK/JRE >= 8)")


def resolve_seed(seed: int) -> tuple[str, int]:
    """Deterministically map any integer seed to `(task_name, variation_idx)`."""
    if seed in SEED_CATALOG:
        return SEED_CATALOG[seed]
    return _ALL_CATALOG[seed % len(_ALL_CATALOG)]


def episode_score(raw_score: float) -> float:
    """Upstream's per-episode score on the paper's 0-1 scale: last `info['score']`, failure (negative) counted as 0."""
    # examples/random_agent.py: `avg = sum(x for x in finalScores if x >= 0) / len(finalScores)`;
    # t5-scienceworld main.py: `if score < 0: done = True; score = 0`.
    return 0.0 if raw_score < 0 else float(raw_score) / 100.0


@functools.cache
def _upstream_class() -> type:
    """`scienceworld.ScienceWorldEnv` with its JVM launcher replaced; load/reset/step are upstream's code."""
    from scienceworld import ScienceWorldEnv

    class _Upstream(ScienceWorldEnv):
        def __init__(self, gateway: Any, envStepLimit: int) -> None:
            # Mirrors ScienceWorldEnv.__init__ after the gateway is up (taskName="" loads nothing).
            self._gateway = gateway
            self.server = gateway.jvm.scienceworld.runtime.pythonapi.PythonInterface()
            self.lastStepScore = 0
            self.taskName = ""
            self.envStepLimit = envStepLimit
            self.clear_run_histories()
            self.goldPathGenerated = False

        def close(self) -> None:  # the owning `_Jvm` reaps the process
            pass

        def __del__(self) -> None:
            pass

    return _Upstream


class _Jvm:
    """One credential-free, authenticated Py4J JVM running upstream's jar (what `ScienceWorldEnv.__init__` launches)."""

    def __init__(self, env_step_limit: int, jvm_options: Sequence[str] = ()) -> None:
        check_ready()
        from py4j.java_gateway import GatewayParameters, JavaGateway, find_jar_path
        from scienceworld.constants import BASEPATH, JAR_PATH

        java = shutil.which("java")
        if java is None:
            raise Misconfigured("java executable not found on PATH; ScienceWorld requires a Java runtime (JDK/JRE >= 8)")
        # Upstream calls py4j's launch_gateway(classpath=jar, die_on_exit=True, cwd=BASEPATH), which hands the JVM
        # every host variable and opens an unauthenticated callback server; this launch differs only in those.
        cmd = [java, *jvm_options, "-classpath", os.pathsep.join((find_jar_path(), JAR_PATH)), "py4j.GatewayServer"]
        cmd += ["--die-on-broken-pipe", "--enable-auth", "0"]
        self.proc = subprocess.Popen(
            cmd, env=worker_env(), cwd=BASEPATH, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self.gateway: Any = None
        try:
            assert self.proc.stdout is not None
            try:
                port = int(self.proc.stdout.readline())
            except ValueError as exc:
                raise Misconfigured("scienceworld: the JVM gateway did not start") from exc
            token = self.proc.stdout.readline().decode().strip()
            if not token:
                raise Misconfigured("scienceworld: JVM gateway did not enable authentication")
            # py4j drains the JVM's stdout (as launch_gateway's OutputConsumer does) so the simulator never blocks.
            threading.Thread(target=_drain, args=(self.proc.stdout,), daemon=True).start()
            self.gateway = JavaGateway(gateway_parameters=GatewayParameters(port=port, auth_token=token, auto_field=True, read_timeout=600))
            self.env = _upstream_class()(self.gateway, env_step_limit)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        gateway, self.gateway = self.gateway, None
        if gateway is not None:
            # Mark disconnected first so Py4J's JavaObject finalizers skip remote GC calls on a dead socket.
            client = getattr(gateway, "_gateway_client", None)
            if client is not None:
                client.is_connected = False
            with contextlib.suppress(Exception):
                gateway.close(keep_callback_server=True)
        proc = self.proc
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                if proc.stdin is not None:
                    proc.stdin.close()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)


def _drain(stream: Any) -> None:
    with contextlib.suppress(Exception):
        while stream.read(65536):
            pass


def _cleanup_all_instances() -> None:
    for env in list(_LIVE_INSTANCES):
        with contextlib.suppress(Exception):
            env.close()


atexit.register(_cleanup_all_instances)


class ScienceWorld:
    """One ScienceWorld episode per reset, in a fresh JVM, through upstream's `ScienceWorldEnv` API."""

    name = "scienceworld"

    def __init__(
        self, *, env_step_limit: int = ENV_STEP_LIMIT, simplifications: str = SIMPLIFICATIONS, jvm_options: Sequence[str] = ()
    ) -> None:
        check_ready()
        self._limit = int(env_step_limit)
        self._simplifications = simplifications
        self._jvm_options = tuple(jvm_options)
        self._jvm: _Jvm | None = None
        self._finalizer: weakref.finalize | None = None
        self._info: dict[str, Any] = {}
        self._observation = ""
        self._valid: tuple[str, ...] = ()
        self._ticks = 0
        self._done = True
        _LIVE_INSTANCES.add(self)

    def close(self) -> None:
        """Stop this episode's JVM (idempotent)."""
        finalizer, self._finalizer = self._finalizer, None
        jvm, self._jvm = self._jvm, None
        if finalizer is not None:
            finalizer.detach()
        if jvm is not None:
            jvm.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def __enter__(self) -> ScienceWorld:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def reset(self, seed: int) -> Observation:
        self.close()
        task, variation = resolve_seed(seed)
        jvm = _Jvm(self._limit, self._jvm_options)
        self._jvm = jvm
        self._finalizer = weakref.finalize(self, jvm.close)
        jvm.env.load(task, variation, self._simplifications)
        observation, info = jvm.env.reset()  # upstream's first move is "look around"
        self._ticks = 0
        self._done = False
        return self._record(observation, info, done=False)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._jvm is None or self._done:
            raise ValueError("scienceworld episode is not active")
        if not isinstance(choice, str):
            raise ValueError(f"scienceworld actions are text, got {type(choice).__name__}")
        observation, _reward, completed, info = self._jvm.env.step(choice)
        self._ticks += 1
        obs = self._record(observation, info, done=bool(completed))
        raw = float(info["score"])
        value = episode_score(raw)
        note = " ".join(str(observation).split())[:240]
        return obs, Outcome(
            done=self._done,
            success=(raw >= 100.0) if self._done else None,
            reward=value,
            progress=value,
            note=note or choice[:240],
        )

    def _record(self, observation: str, info: dict[str, Any], *, done: bool) -> Observation:
        self._observation = str(observation)
        self._info = {k: v for k, v in info.items() if k != "valid"}
        self._valid = tuple(dict.fromkeys(str(a) for a in info["valid"]))
        if not done and not self._valid:
            raise Misconfigured("scienceworld: the simulator returned no valid actions")
        self._done = done
        return self._observe()

    def _observe(self) -> Observation:
        info = self._info
        raw = float(info["score"])
        sections = (
            str(info["taskDesc"]).rstrip(),
            f"Observation:\n{self._observation.rstrip()}",
            f"Look around:\n{str(info['look']).rstrip()}",
            f"Inventory:\n{str(info['inv']).rstrip()}",
            f"Score: {info['score']} of 100. Moves: {info['moves']} of {self._limit}.",
        )
        active = not self._done
        return Observation(
            text="\n\n".join(sections),
            menu=tuple(Choice(id=a, text=a) for a in self._valid) if active else (),
            open_action=active,
            data={
                "observation": self._observation,
                **info,
                "env_step_limit": self._limit,
                "step": self._ticks,
                "done": self._done,
            },
            situation=f"{info['taskName']}|v{info['variationIdx']}|moves={info['moves']}",
            progress=episode_score(raw),
        )

    def valid_actions(self) -> tuple[str, ...]:
        """Upstream's `info['valid']` for the current state, in upstream's order."""
        return self._valid

    def metrics(self) -> dict[str, float]:
        if not self._info:
            return {}
        raw = float(self._info["score"])
        return {
            "score": episode_score(raw),
            "raw_score": raw,
            "success": float(raw >= 100.0),
            "completed": float(self._done),
            "moves": float(self._info["moves"]),
        }


def random_valid_policy(_env: Any, observation: Observation) -> str:
    """The paper's Random-Valid baseline (`examples/random_agent.py`): a uniform pick among the valid actions."""
    actions = [c.id for c in observation.menu]
    if not actions:
        raise ValueError("empty action menu")
    data = observation.data
    rng = random.Random(f"{data.get('taskName')}|{data.get('variationIdx')}|{data.get('step')}")
    return rng.choice(actions)


POLICIES = {"random_valid": random_valid_policy}
