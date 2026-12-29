"""RoboTaskBench standard suite (40 tasks × 2 seeds). RTB plays and judges every trial, with the solver in its own container."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import yaml

from .. import sandbox
from ..context import current_trial_context
from ..types import (
    Choice,
    InvalidOutput,
    Misconfigured,
    Observation,
    Outcome,
    SolveResult,
    TaskKind,
    Unavailable,
    Usage,
)
from ._robotics import has_module

# RTB's code decides what a solver senses, and how it is scored, so a checkout counts only with the code of this commit.
# To move to another, give it here and copy its suites/standard/manifest.json to rtb_standard.json.
COMMIT = "9e3101eaf6794984b9a73ffd568c3ccd03885895"


@dataclass(frozen=True)
class RTBTask:
    """One standard task, as RTB's manifest has it."""

    id: str
    file: str
    domain: str
    sensor_tier: str
    world: str
    robots: tuple[str, ...]


def tasks_of(manifest: Path) -> tuple[RTBTask, ...]:
    rows = json.loads(manifest.read_text(encoding="utf-8"))["tasks"]
    return tuple(RTBTask(r["id"], r["file"], r["domain"], r["sensor_tier"], r["world"], tuple(r["robots"])) for r in rows)


TASKS = tasks_of(Path(__file__).with_name("rtb_standard.json"))
DOMAINS = tuple(dict.fromkeys(task.domain for task in TASKS))
DEV_SEEDS: tuple[int, ...] = tuple(range(0, len(TASKS)))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(len(TASKS), len(TASKS) * 2))
STILL = {"name": "still", "command": ["true"]}  # in RTB's own box: it leaves at once, and the robot is never sent anything


def resolve_seed(seed: int) -> tuple[RTBTask, int]:
    """Deterministically map a benchmark integer seed to `(RTBTask, rtb_seed)`."""
    rtb_seed, idx = divmod(int(seed), len(TASKS))
    return TASKS[idx], rtb_seed


def case_id_for_seed(seed: int) -> str:
    task, rtb_seed = resolve_seed(seed)
    return f"{task.id}-s{rtb_seed}"


def band_for_seed(seed: int) -> str:
    task, _ = resolve_seed(seed)
    return task.domain


def resolve_runtime() -> tuple[Path, Path]:
    """Locate the explicitly configured RTB interpreter and checkout."""
    repo = os.environ.get("RTB_REPO", "").strip()
    if not repo:
        raise Misconfigured("Set RTB_REPO to the RoboTaskBench checkout containing suites/standard")
    root = Path(repo).expanduser().resolve()
    if not (root / "suites" / "standard" / "manifest.json").is_file():
        raise Misconfigured(f"RTB standard manifest missing under {root}; check RTB_REPO")
    explicit_py = os.environ.get("RTB_PYTHON")
    if explicit_py is not None:
        py = Path(explicit_py).expanduser()
    elif has_module("rtb"):
        py = Path(sys.executable)
    else:
        py = root / ".venv" / "bin" / "python"
    if not py.is_file():
        raise Misconfigured(f"RTB Python executable not found at {py}; set RTB_PYTHON")
    return py, root


def check_ready() -> None:
    """The checkout must hold the pinned code and missions. Files outside `rtb/` and `suites/` may differ."""
    _, root = resolve_runtime()
    for args in (("diff", "--quiet", COMMIT, "--", "rtb", "suites"), ("ls-files", "--others", "--exclude-standard", "--", "rtb", "suites")):
        found = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
        if found.returncode or found.stdout:
            raise Misconfigured(f"RTB at {root} differs from the pin {COMMIT[:12]}. Check out that commit without local changes")


def metrics_of(result: Mapping[str, Any]) -> dict[str, float]:
    """Read a lone or cooperative Episode.result without turning missing evidence into a loss."""
    if result.get("status") != "ok" or result.get("void"):
        raise Unavailable(f"RTB episode did not count: {result.get('void') or result.get('status')}")
    try:
        score = result["score"]
        sides = result["sides"].values() if "sides" in result else (result,)
        metrics = {
            "score": float(score["value"]),
            "success": float(result["success"]),
            "progress": float(score["progress"]),
            "safety_factor": float(score["safety_factor"] if "sides" in result else result["safety"]["factor"]),
            "disqualified": float(any(side["safety"]["disqualified_by"] is not None for side in sides)),
            "sim_time_s": float(result["sim_time_s"]),
        }
        if result["time_to_success_s"] is not None:
            metrics["time_to_success_s"] = float(result["time_to_success_s"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise Unavailable(f"Incomplete RTB referee result: {exc}") from exc
    if not all(math.isfinite(v) for v in metrics.values()) or not 0 <= metrics["score"] <= 1:
        raise Unavailable("Invalid RTB referee result")
    return metrics


_APPROVED: set[str] = set()  # launches that the operator gave this process, the only ones that may use credentials
_OPEN = {"name", "image", "command", "env"}


def _launch(choice: str) -> dict[str, Any]:
    """What a step may start. A solver over HTTP can name an image but cannot grant itself keys, logins or addresses."""
    if choice == "still":
        return STILL
    try:
        spec = json.loads(choice)
    except ValueError:
        spec = None
    if not isinstance(spec, dict) or not isinstance(spec.get("image"), str):
        raise InvalidOutput('name the solver\'s container as JSON, such as {"image": "my-solver"}')
    if choice not in _APPROVED and (more := sorted(spec.keys() - _OPEN)):
        raise InvalidOutput(f"only the operator can give a container {', '.join(more)}, in the file of benchrunner.envs.rtb:Container")
    return {"name": spec["image"], **spec}


LOOK_S = 0.5
SPENT = ("upstream_quota_exhausted", "upstream_auth_error")  # why RTB voids a trial whose model's provider will refuse every call


class _Player:
    """One `rtb play`, which has every trial of a solver on this machine at once. It says when one fits beside the others, and
    starts it when told. The end of its input, however this process ends, stops its trials."""

    playing: ClassVar[dict[str, _Player]] = {}  # by solver
    lock = threading.Lock()  # of `playing`

    def __init__(self, solver: Mapping[str, Any], log: Path) -> None:
        check_ready()
        py, self.root = resolve_runtime()
        self.solver, self.log = solver, log
        self.heard: dict[str, queue.SimpleQueue[tuple[str, Any]]] = {}  # by trial
        self.saying = threading.Lock()
        keep = ("RTB_", "DOCKER_", "XDG_")
        env = sandbox.worker_env() | {k: v for k, v in os.environ.items() if k.startswith(keep) or k in ("HOME", "USER")}
        env |= {name: os.environ[name] for name in solver.get("secrets", ()) if name in os.environ}
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as said:
            self.proc = subprocess.Popen([str(py), "-m", "rtb", "play"], cwd=self.root, env=env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=said, text=True, start_new_session=True)
        threading.Thread(target=self._listen, name="benchrunner-rtb", daemon=True).start()

    @classmethod
    def of(cls, solver: Mapping[str, Any], log: Path) -> _Player:
        key = json.dumps(solver, sort_keys=True)
        with cls.lock:
            player = cls.playing.get(key)
            if player is None or player.proc.poll() is not None:
                player = cls.playing[key] = cls(solver, log)
            return player

    def _listen(self) -> None:
        for line in self.proc.stdout or ():
            word = json.loads(line)
            if (trial := self.heard.get(word.pop("id"))) is not None:
                trial.put(word.popitem())
        self.proc.wait()
        for trial in list(self.heard.values()):
            trial.put(("gone", None))

    def _say(self, trial: str, **word: Any) -> None:
        with self.saying, contextlib.suppress(OSError):  # it has gone: `_listen` says so
            print(json.dumps({"id": trial, **word}), file=self.proc.stdin, flush=True)

    def play(self, task: RTBTask, seed: int, folder: Path, ctx: Any) -> dict[str, Any]:
        """The trial's record, once RTB has judged it."""
        trial = uuid.uuid4().hex
        words = self.heard[trial] = queue.SimpleQueue()
        entry = {"case": str(self.root / "suites" / "standard" / task.file), "seeds": [seed]}
        self._say(trial, bench={"name": "standard", "trials": [entry], "solver": self.solver}, folder=str(folder))
        scope = getattr(ctx, "trial_scope", None)
        plays = stopped = False
        try:
            while True:
                if not stopped and ctx and (ctx.expired() or ctx.cancelled()):
                    stopped = True
                    self._say(trial, stop=True)
                    if not plays:
                        raise Unavailable("trial cancelled")
                try:
                    word, what = words.get(timeout=LOOK_S)
                except queue.Empty:
                    word = "gone" if self.proc.poll() is not None else ""  # it went before this trial was given
                if word in ("fits", "never", "gone") and not plays and scope is not None:
                    scope.claim()  # or another machine plays it
                if word == "fits":
                    plays = True
                    self._say(trial, go=True)
                elif word == "never":
                    raise Unavailable(f"this machine cannot play it: {what}")
                elif word == "refused" and scope is not None:
                    scope.refused()
                elif word == "gone":
                    raise Unavailable(f"RTB ended before the trial did: {_tail(self.log)}")
                elif word == "ended":
                    return what
        finally:
            del self.heard[trial]
            if not plays:
                self._say(trial, stop=True)


class RTBTrial:
    """One trial. Its single action names the container that has the robot from the first second to the last."""

    def __init__(self) -> None:
        self.ctx = current_trial_context()
        self.upstream: dict[str, Any] = {}

    def reset(self, seed: int) -> Observation:
        self.task, self.seed = resolve_seed(seed)
        return Observation(
            text=(
                f"{', '.join(self.task.robots)} in {self.task.world}. Name the container that will control "
                f"{'the robot' if len(self.task.robots) == 1 else 'each robot, one copy for every robot'}. RTB gives it the task in "
                "words on stdin and the robot's own interface on the network."
            ),
            menu=(Choice("still", "Send the robot nothing."),),
            open_action=True,
            data={"task_id": self.task.id, "robots": list(self.task.robots), "world": self.task.world, "rtb_seed": self.seed},
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        launch = _launch(choice)
        scope = getattr(self.ctx, "trial_scope", None)
        folder = scope.folder if scope is not None else Path.home() / ".cache/benchrunner/rtb" / uuid.uuid4().hex
        record = _Player.of(launch, folder.parent / "rtb.log").play(self.task, self.seed, folder, self.ctx)
        result = record["result"] or {}  # none once it was stopped
        costs = [side.get("cost") or {} for side in (result["sides"].values() if "sides" in result else (result,))]
        usd = float(sum(cost.get("usd") or 0 for cost in costs))
        if not record.get("valid"):
            why = f"RTB voided the trial: {'; '.join(record.get('problems') or ['its record does not count'])}"
            spent = (result.get("void") or {}).get("failure") in SPENT
            raise (Misconfigured if spent else Unavailable)(why, usage=Usage(cost_usd=usd))
        metrics = metrics_of(result)
        said = [(side.get("upstream") or {}).get("kind") for side in (record, *(record.get("sides") or {}).values())]
        refused = float(any(kind not in (None, "transient_network") for kind in said))
        where = f"{folder.parent.name}/{folder.name}"  # in the run's folder
        self.upstream = {**metrics, "model_refused": refused, "cost_usd": usd, "record": where, "solver_version": str(record.get("solver_version"))}
        note = f"RTB scored it {metrics['score']:.4f}"
        return Observation(text=note), Outcome(done=True, success=bool(metrics["success"]), reward=metrics["score"], note=note, costs={"usd": usd})

    def metrics(self) -> dict[str, Any]:
        return self.upstream


def _tail(log: Path) -> str:
    lines = log.read_text(errors="replace").strip().splitlines()
    return " | ".join(lines[-3:])[-600:] or "no output"


class Container:
    """A solver as RTB takes it: `file` is a YAML mapping of the fields of RTB's `solver:`, `image` at the least."""

    def __init__(self, file: str) -> None:
        try:
            spec = yaml.safe_load(Path(file).expanduser().read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as why:
            raise Misconfigured(f"the solver's file {file} cannot be read: {why}") from why
        if not isinstance(spec, dict) or not isinstance(spec.get("image"), str):
            raise Misconfigured(f"{file} must name an image, as the solver of an RTB bench file does")
        if spec.keys() & {"mount", "unsealed"}:
            raise Misconfigured("a trial with a folder of this machine in the solver's container is not sealed, so it has no score")
        self.name = str(spec.setdefault("name", spec["image"]))
        self.image = spec["image"]
        self.launch = json.dumps(spec, sort_keys=True)
        _APPROVED.add(self.launch)

    def supported_kinds(self) -> frozenset[TaskKind]:
        return frozenset({TaskKind.EPISODE})

    def configuration_for(self, _benchmark: str, _kind: Any) -> dict[str, str]:
        found = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", self.image], capture_output=True, text=True, check=False)
        if found.returncode:
            raise Misconfigured(f"the solver's image {self.image} is not on this machine")
        return {"image": found.stdout.strip(), "launch": hashlib.sha256(self.launch.encode()).hexdigest()}

    def solve_episode(self, case: Any, env: Any, **_: Any) -> SolveResult:
        env.reset(int(case.payload["seed"]))
        _, outcome = env.step(self.launch)
        return SolveResult(output=None, usage=Usage(cost_usd=outcome.costs["usd"]))


MAKE_ENV = RTBTrial
POLICIES = {"still": lambda _env, _obs: "still"}

__all__ = [
    "COMMIT",
    "DEV_SEEDS",
    "DOMAINS",
    "HELDOUT_SEEDS",
    "MAKE_ENV",
    "POLICIES",
    "TASKS",
    "Container",
    "RTBTask",
    "RTBTrial",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "metrics_of",
    "resolve_runtime",
    "resolve_seed",
    "tasks_of",
]
