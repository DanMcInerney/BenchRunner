"""Terminal-Bench 2.1: 89 terminal tasks in upstream's own containers, verified by upstream's own tests.

Upstream of record:
- Tasks: `harbor-framework/terminal-bench-2-1` @ `12b7565679ce5006230b820666353673a133db93` (Apache-2.0),
  `tasks/<task>/` (task.toml, instruction.md, environment/, tests/, solution/). Each task directory's
  Harbor package digest (`harbor.publisher.packager.Packager.compute_content_hash`) must equal the
  digest `tasks/dataset.toml` lists for it, or `read` refuses to ingest.
- Runner and verifier: Harbor (`harbor-framework/harbor`) v0.28.0 @ `5e117052dfa4a6262c93fc5d5655473b0ce38969`,
  `src/harbor/verifier/verifier.py::Verifier.verify` and `src/harbor/trial/` (agent phase, timeouts,
  `models/trial/error_policy.py`). The reward parsing below is a transcription of `Verifier.verify`
  (`_parse_reward_json` / `_parse_reward_text`), checked against Harbor's own code on golden vectors. Why 0.28.0:
  TB2.1's `leaderboard/uv.lock` pins Harbor 0.20.0 for the leaderboard's own tooling while its README tells
  submitters to `uv tool install "harbor[daytona]"` unpinned, and 0.20.0 does not remove reward files before the
  tests, so it scores a reward file the agent planted as 1.
- Headline: TB2.1 leaderboard `leaderboard/src/leaderboard/core/metrics.py::compute_metrics`:
  a trial succeeds iff its Hub reward (`harbor.upload.uploader._extract_primary_reward`) is > 0
  (`is_success`), and `accuracy` = 100 x successful trials / all trials. The leaderboard requires
  >= 5 trials per task (`ci/static_analysis.py::MIN_TRIALS_PER_TASK`; run with `--repeats 5`) and counts
  an errored trial as reward 0. `summary` reports that `accuracy`; the per-case metric is `success`.

The trial, as Harbor runs it with its Docker environment and as this module reproduces it:
1. Start upstream's prebuilt image (`[environment].docker_image`, linux/amd64 only) as `sh -c "sleep infinity"`
   with the task's `cpus` and `memory_mb` as Docker limits and its own bridge network (all 89 tasks set
   `allow_internet = true`); create `/logs/{agent,verifier,artifacts}` mode 777 as root. Storage
   (`storage_mb`) is not enforced by Docker, as in Harbor's Docker environment.
2. The agent acts in that container only through `./tb '<command>'` in the workspace. The solver receives no Docker
   access: it needs neither the `docker` CLI nor the daemon. `./tb` is a `/bin/sh` shim that starts `.tb/client.py`,
   a standard-library client, with the interpreter recorded at prepare time or else `python3` on PATH. The client
   talks to this trial's exec broker, which this process serves on `.tb/sock` in the workspace (directory and socket
   owner-only). The broker is the only process that runs `docker exec -i <this trial's container> bash -c <command>`
   (the image's default user and WORKDIR, as Harbor's exec), with Docker's own settings. The client forwards stdin,
   streams stdout and stderr back (64 KiB frames; the broker holds at most one frame per stream) and exits with
   the command's status. The payload's `instruction` is `instruction.md` exactly as Harbor hands it to agents
   (`strip_canary`: no task has a canary line; it drops the leading blank line of `query-optimize`).
   At the task's `[agent].timeout_sec` the broker ends the agent's turn:
   - it refuses new commands;
   - it ends each running command (its client exits 124 with a one-line message that the agent timeout was
     reached, and later `./tb` calls get the same answer at once);
   - it kills its own `docker exec` clients;
   - it freezes the container (`docker pause`).

   That frozen state is what gets verified, as Harbor verifies after an `AgentTimeoutError`. Processes the agent
   started inside the container are left as they are, and they resume (`docker unpause`) for verification. Harbor
   0.28.0 also leaves them running: on the timeout it cancels the agent's coroutine, which terminates only its
   `docker compose exec` client (`DockerEnvironment._terminate_process`). It then verifies in the same container
   (`shared` verifier mode, the default) without stopping anything in it. A solver that finishes early has its
   turn ended the same way when verification starts.
3. Verification (`verify_workspace`, Harbor's order, one `[verifier].timeout_sec` budget): `rm -f --
   /logs/verifier/reward.txt /logs/verifier/reward.json` as root; copy `tests/` from the pinned archive to
   `/tests`; `chmod +x /tests/test.sh` as root; run `(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1`
   (exit status ignored, as upstream); read the reward files back. `tests/` and `solution/` never enter the
   workspace, the payload or the container before this step.
4. `grade` parses the reward files exactly as `Verifier.verify` does (`reward.json` wins over `reward.txt`;
   empty -> RewardFileEmptyError; unparseable, non-numeric or non-finite -> VerifierOutputParseError; neither
   -> RewardFileNotFoundError) and takes the Hub reward (`rewards["reward"]`, else the only value, else none).

Outcome mapping (Harbor 0.28.0 + leaderboard -> BenchRunner), each executed against Harbor's and the leaderboard's code:
- reward parsed -> `success` = reward > 0 (TB2.1's test.sh writes 1 or 0), `reward` = the Hub reward.
- `reward.json` nested so deeply that `json.loads` raises RecursionError -> 0.0. Harbor: the error escapes
  `Verifier.verify`'s `except (ValueError, TypeError)`, and the trial records it with no reward, so the
  leaderboard counts 0. Harbor's error policy marks an unknown exception retryable, so under TB2.1's
  `configs/leaderboard.yaml` (`retry.max_retries: 3`; Harbor's default is 0) the job first reruns the whole
  trial. This module counts 0 at once, like the verifier-step failures below.
- a JSON integer of more than 4300 digits -> 0.0 (CPython's default integer limit makes Harbor's `json.loads` raise
  ValueError -> VerifierOutputParseError). A huge number in `reward.txt` parses as inf -> VerifierOutputParseError
  -> 0.0.
- a Hub reward that is an integer too large for a float (about 309 to 4300 digits) -> `ScoringError`. Harbor accepts
  it, but the leaderboard's `is_success` raises OverflowError, so upstream gives no verdict.
- agent timeout -> the frozen state is verified and counts (Harbor: AgentTimeoutError keeps a valid reward).
- the solver raises -> BenchRunner never verifies. Harbor 0.28.0 records the agent's exception and still verifies the
  container; it also counts the reward for an unknown exception. Here `run_workspace_trial` never reaches
  `verify_workspace`: the root's removal tears the container down, and `runner.attempt` writes the record:
  - `Declined`, `InvalidOutput` or `UnsupportedCase` -> a final record without output, which `grade` scores 0.0;
  - `Truncated` -> TRUNCATED and `Unavailable` -> UNANSWERED, both unmeasured (`Unavailable` is retried under
    `--retries`);
  - `Misconfigured` -> the run stops;
  - any other exception is a solver bug: it propagates and stops the run, with no record for that trial (a resumed
    run redoes it).
- verifier timeout -> 0.0 (Harbor: VerifierTimeoutError, not retried, no reward -> leaderboard 0).
- reward file missing, empty or unparseable, or a verifier step failing inside the running container
  (the solver's final container state) -> 0.0 (Harbor: no reward -> leaderboard 0; under TB2.1's
  leaderboard config Harbor first retries an AddTestsDirError or a failed reward-file removal; this module
  does not).
- Docker failures outside the container (image pull, container or network creation, a container that is
  no longer running, copying results out) -> `Unavailable`: unmeasured and retried. Under TB2.1's leaderboard
  config upstream retries up to 3 times and then counts 0; AGENTS.md keeps infrastructure failures unmeasured.
- the leaderboard's LLM reward-hacking audit and maintainer disqualifications are not reproduced: the
  number is the leaderboard's accuracy before disqualification.

Environment: upstream's images are linux/amd64 only. A host whose Docker daemon cannot execute linux/amd64
containers cannot reproduce upstream's environment, so `check_ready` raises `Misconfigured` there and
`prepare_workspace` refuses rather than run a substitute. Pulled images are kept (Harbor keeps them too);
each trial's container, anonymous volumes and network carry its nonce and are removed by exact name.
Concurrent trials reserve the task's `cpus`/`memory_mb` against the Docker host's capacity under a
host-wide `HostLease`, so admitted requests never exceed what the host has.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import decimal
import functools
import hashlib
import io
import json
import math
import os
import re
import secrets
import select
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import weakref
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .. import dataset, resources, score, workspace
from ..dataset import Case, Source
from ..runner import Record
from ..sandbox import ExecutionRoot, HostLease
from ..types import FunctionSolver, Misconfigured, ProvenanceClass, ScoringError, Solver, SolveResult, Unavailable, UpstreamPin

NAME = "terminal_bench"
TB_REPO = "harbor-framework/terminal-bench-2-1"
TB_COMMIT = "12b7565679ce5006230b820666353673a133db93"
ZIP = f"terminal-bench-2-1-{TB_COMMIT}.zip"
SOURCES = (
    Source(
        file=ZIP,
        sha256="4151c97ed464d6e91435f7ec2eb994ebf38f958b1e694371df1bf06a58d5e3fa",
        url=f"https://github.com/{TB_REPO}/archive/{TB_COMMIT}.zip",
    ),
)
HARBOR_REPO = "harbor-framework/harbor"
HARBOR_COMMIT = "5e117052dfa4a6262c93fc5d5655473b0ce38969"  # tag v0.28.0
VERIFIER_SYMBOL = "src/harbor/verifier/verifier.py::Verifier.verify"
LEADERBOARD_SYMBOL = "leaderboard/src/leaderboard/core/metrics.py::compute_metrics"
HUB_DATASET = "terminal-bench/terminal-bench-2-1@sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a"
PLATFORM = "linux/amd64"
REWARD_TXT = "/logs/verifier/reward.txt"
REWARD_JSON = "/logs/verifier/reward.json"
TEST_COMMAND = "(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"  # harbor.utils.scripts.build_execution_command
ORACLE_COMMAND = "(/solution/solve.sh) > /logs/agent/oracle.txt 2>&1"
_LOG_DIRS = "/logs/agent /logs/verifier /logs/artifacts"
_PREFIX = f"terminal-bench-2-1-{TB_COMMIT}/tasks/"
_PACKAGED_FILES = ("task.toml", "instruction.md", "README.md")
_PACKAGED_DIRS = ("environment/", "tests/", "solution/")
_CANARY_LINE = re.compile(r"^(<!--.*canary.*-->|#.*canary.*)$", re.IGNORECASE)  # harbor.models.task.task._CANARY_LINE_RE
_DOCKER_TIMEOUT_S = 120.0
_PULL_TIMEOUT_S = 3600.0
_FILE_CAP = 1 << 20
_INT_MAX_STR_DIGITS = 4300  # CPython's default `sys.int_info.default_max_str_digits`: the longest integer Harbor's json.loads reads
_SHIM = "tb"
_BROKER_DIR = ".tb"
_SOCKET_NAME = "sock"
_CLIENT_NAME = "client.py"
TURN_OVER_STATUS = 124  # `./tb` exit status once the agent's turn is over (agent timeout reached, trial verifying or ended)
TB_FAILED_STATUS = 125  # `./tb` itself failed (broker unreachable, protocol error, too many commands, command not startable)
_MISSION = (
    "Complete the task in `instruction` inside the task's Linux container. Run every shell command in that container with "
    "`./tb '<command>'` from the workspace: stdin is forwarded, stdout and stderr stream back, and the exit status is the "
    "command's (`./tb` needs a Python 3 interpreter on the host). You have no other access to the container or to Docker. "
    "Upstream's tests check the container's state when you finish or when `agent_timeout_sec` runs out, whichever comes "
    f"first; from then on `./tb` stops running commands and exits {TURN_OVER_STATUS}."
)
_SCORER_NOTE = (
    "Harbor 0.28.0 Verifier.verify reward chain, transcribed; per trial success = Hub reward > 0 (TB2.1 leaderboard is_success); "
    "summary accuracy = 100 x successes / trials (leaderboard compute_metrics). Verifier timeout and missing/unparseable rewards "
    "count 0 as upstream; a Hub reward too large for a float is a ScoringError (the leaderboard's is_success raises); Docker "
    "failures outside the container are unmeasured where upstream retries then counts 0; the leaderboard's LLM reward-hacking "
    "audit is not reproduced."
)


# ---------------------------------------------------------------------------------------------
# Pinned archive -> cases
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TaskEnv:
    """The run rules one task's `task.toml` sets (everything else in it is metadata)."""

    image: str
    cpus: float
    memory_mb: int
    storage_mb: int
    agent_timeout_sec: float
    verifier_timeout_sec: float


def _zip_path(root: Path | None = None) -> Path:
    return (root or dataset.default_data_dir()).expanduser() / NAME / "raw" / ZIP


def _task_ids(zf: zipfile.ZipFile) -> list[str]:
    return sorted({name[len(_PREFIX) :].split("/", 1)[0] for name in zf.namelist() if name.startswith(_PREFIX) and name.count("/") > 2})


def task_files(zf: zipfile.ZipFile, task: str) -> dict[str, tuple[bytes, int]]:
    """Every regular file of `tasks/<task>/` in the archive: relative path -> (bytes, POSIX mode)."""
    base = f"{_PREFIX}{task}/"
    files: dict[str, tuple[bytes, int]] = {}
    for info in zf.infolist():
        if not info.filename.startswith(base) or info.is_dir():
            continue
        mode = info.external_attr >> 16
        if mode & 0o170000 not in (0, 0o100000):  # 0: no file type recorded (git archive's plain files)
            raise ValueError(f"{task}: {info.filename} is not a regular file in the archive")
        files[info.filename[len(base) :]] = (zf.read(info), 0o755 if mode & 0o111 else 0o644)
    return files


def package_digest(files: Mapping[str, bytes]) -> str:
    """Harbor's `Packager.compute_content_hash` over a task's packaged files (task.toml, instruction.md,
    README.md, environment/, tests/, solution/): sha256 of sorted `"{relpath}\\0{sha256(file)}\\n"` lines."""
    outer = hashlib.sha256()
    for rel in sorted(rel for rel in files if rel in _PACKAGED_FILES or rel.startswith(_PACKAGED_DIRS)):
        outer.update(f"{rel}\0{hashlib.sha256(files[rel]).hexdigest()}\n".encode())
    return f"sha256:{outer.hexdigest()}"


def tests_digest(files: Mapping[str, bytes]) -> str:
    """The same digest over `tests/` alone: identifies exactly which tests a verification ran."""
    return package_digest({rel: data for rel, data in files.items() if rel.startswith("tests/")})


def task_env(config: Mapping[str, Any], task: str = "") -> TaskEnv:
    """Read the run rules from `task.toml`, refusing any setting this module does not reproduce."""
    env, agent, verifier = config.get("environment", {}), config.get("agent", {}), config.get("verifier", {})
    unsupported = [
        label
        for label, ok in (
            ("environment.gpus", not env.get("gpus")),
            ("environment.allow_internet = false", env.get("allow_internet", True) is True),
            ("environment.mcp_servers", not env.get("mcp_servers")),
            ("environment.env", not env.get("env")),
            ("environment.workdir", not env.get("workdir")),
            ("agent.user", not agent.get("user")),
            ("verifier.user", not verifier.get("user")),
            ("verifier.env", not verifier.get("env")),
            ("solution.env", not config.get("solution", {}).get("env")),
            ("steps", not config.get("steps")),
            ("artifacts", not config.get("artifacts")),
            ("environment.docker_image", isinstance(env.get("docker_image"), str) and bool(env.get("docker_image"))),
        )
        if not ok
    ]
    if unsupported:
        raise ValueError(f"{task}: task.toml sets {', '.join(unsupported)}, which this adapter does not reproduce")
    return TaskEnv(
        image=str(env["docker_image"]),
        cpus=float(env["cpus"]),
        memory_mb=int(env["memory_mb"]),
        storage_mb=int(env["storage_mb"]),
        agent_timeout_sec=float(agent["timeout_sec"]),
        verifier_timeout_sec=float(verifier["timeout_sec"]),
    )


def _strip_canary(text: str) -> str:
    """`harbor.models.task.task.strip_canary`: drop leading canary comment lines and the blank lines after them."""
    lines = text.split("\n")
    idx = 0
    while idx < len(lines) and _CANARY_LINE.match(lines[idx].strip()):
        idx += 1
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1
    return "\n".join(lines[idx:])


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    with zipfile.ZipFile(raw / ZIP) as zf:
        listed = {row["name"]: row["digest"] for row in tomllib.loads(zf.read(f"{_PREFIX}dataset.toml").decode())["tasks"]}
        tasks = _task_ids(zf)
        if sorted(listed) != sorted(f"terminal-bench/{task}" for task in tasks):
            raise ValueError("tasks/dataset.toml and the task directories disagree")
        for task in tasks:
            files = task_files(zf, task)
            data = {rel: blob for rel, (blob, _mode) in files.items()}
            digest = package_digest(data)
            if digest != listed[f"terminal-bench/{task}"]:
                raise ValueError(f"{task}: Harbor package digest {digest} differs from tasks/dataset.toml")
            config = tomllib.loads(data["task.toml"].decode())
            if config["task"]["name"] != f"terminal-bench/{task}":
                raise ValueError(f"{task}: task.toml names {config['task']['name']!r}")
            run_rules = task_env(config, task)
            instruction = _strip_canary(data["instruction.md"].decode())  # what `harbor.models.task.task.Task.instruction` holds
            meta = config.get("metadata", {})
            payload = {"task": config["task"]["name"], "instruction": instruction, "agent_timeout_sec": run_rules.agent_timeout_sec}
            answer = {
                "band": str(meta["difficulty"]),
                "category": str(meta["category"]),
                "task_digest": digest,
                "tests_sha256": tests_digest(data),
            }
            yield Case(id=task, payload=payload, group=task), answer


@functools.cache
def _archive_index(path: str, size: int, mtime_ns: int) -> tuple[str, ...]:
    with zipfile.ZipFile(path) as zf:
        return tuple(_task_ids(zf))


def load_task(task: str, root: Path | None = None) -> tuple[TaskEnv, dict[str, tuple[bytes, int]]]:
    """The task's run rules and files from the pinned archive in the data directory (never from the workspace)."""
    path = _zip_path(root)
    if not path.is_file():
        raise Misconfigured(f"{NAME}: {path} is missing; run `benchrunner ingest {NAME} --fetch`")
    stat = path.stat()
    if task not in _archive_index(str(path), stat.st_size, stat.st_mtime_ns):
        raise Misconfigured(f"{NAME}: {task!r} is not a task of the pinned archive")
    with zipfile.ZipFile(path) as zf:
        files = task_files(zf, task)
    return task_env(tomllib.loads(files["task.toml"][0].decode()), task), files


# ---------------------------------------------------------------------------------------------
# Docker plumbing
# ---------------------------------------------------------------------------------------------


def _err(res: subprocess.CompletedProcess[Any]) -> str:
    raw = res.stderr or res.stdout or b""
    return (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)).strip()[-300:]


@functools.cache
def amd64_problem() -> str | None:
    """Why this host cannot execute upstream's linux/amd64 task images, or None if it can."""
    from .. import sandbox

    sandbox.docker_supports_platform.cache_clear()
    problem = sandbox.docker_supports_platform(PLATFORM)
    if problem is None:
        return None
    return (
        f"{problem}; upstream's Terminal-Bench 2.1 images are {PLATFORM} only; "
        "run on an x86_64 host or enable Rosetta/QEMU emulation for Docker"
    )


def require_ready() -> None:
    """`Benchmark.check_ready`: refuse at plan time rather than run tasks outside upstream's environment."""
    problem = amd64_problem()
    if problem:
        raise Misconfigured(f"{NAME}: {problem}")


def _ensure_image(image: str) -> None:
    """Pull upstream's image once per host (a per-image `HostLease` serialises concurrent pulls)."""
    if resources.docker_image_exists(image, timeout_s=_DOCKER_TIMEOUT_S):
        return
    lock = Path(tempfile.gettempdir()) / f"benchrunner-pull-{hashlib.sha256(image.encode()).hexdigest()[:16]}.lock"
    with HostLease(lock):
        if resources.docker_image_exists(image, timeout_s=_DOCKER_TIMEOUT_S):
            return
        try:
            pulled = resources.docker_cmd("pull", "--platform", PLATFORM, image, timeout_s=_PULL_TIMEOUT_S, text=False)
        except subprocess.TimeoutExpired as exc:
            raise Unavailable(f"{NAME}: pulling {image} exceeded {_PULL_TIMEOUT_S:.0f}s") from exc
        if pulled.returncode:
            raise Unavailable(f"{NAME}: could not pull {image}: {_err(pulled)}")


def _image_identity(image: str) -> str:
    """The local image's id, refusing an image that is not linux/amd64 (it would be a substitute environment)."""
    res = resources.docker_cmd("image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", image, timeout_s=_DOCKER_TIMEOUT_S, text=False)
    if res.returncode:
        raise Unavailable(f"{NAME}: cannot inspect {image}: {_err(res)}")
    image_id, platform = res.stdout.decode().split()
    if platform != PLATFORM:
        raise Misconfigured(f"{NAME}: the local image {image} is {platform}, not upstream's {PLATFORM}; remove it and pull upstream's")
    return image_id


_LEDGER = Path(tempfile.gettempdir()) / "benchrunner-terminal-bench-capacity.json"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _docker_capacity() -> tuple[float, int]:
    res = resources.docker_cmd("info", "--format", "{{.NCPU}} {{.MemTotal}}", timeout_s=_DOCKER_TIMEOUT_S, text=False)
    if res.returncode:
        raise Unavailable(f"{NAME}: the Docker daemon did not report its capacity: {_err(res)}")
    ncpu, mem = res.stdout.decode().split()
    return float(ncpu), int(mem) // (1024 * 1024)


def _reserve(nonce: str, cpus: float, memory_mb: int, task: str) -> None:
    """Admit a trial only while the summed `cpus`/`memory_mb` of live trials on this host fit the Docker host."""
    total_cpus, total_mb = _docker_capacity()
    if cpus > total_cpus or memory_mb > total_mb:
        raise Misconfigured(f"{NAME}: {task} requests {cpus:g} CPUs and {memory_mb} MB; the Docker host has {total_cpus:g} and {total_mb}")
    while True:
        with HostLease(_LEDGER.with_suffix(".lock")):
            try:
                ledger = json.loads(_LEDGER.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                ledger = {}
            live = {key: row for key, row in ledger.items() if isinstance(row, dict) and _pid_alive(int(row.get("pid", 0)))}
            used_cpus = sum(float(row["cpus"]) for row in live.values())
            used_mb = sum(int(row["memory_mb"]) for row in live.values())
            if used_cpus + cpus <= total_cpus + 1e-9 and used_mb + memory_mb <= total_mb:
                live[nonce] = {"pid": os.getpid(), "cpus": cpus, "memory_mb": memory_mb}
                part = _LEDGER.with_suffix(f".{os.getpid()}.part")
                part.write_text(json.dumps(live), encoding="utf-8")
                part.replace(_LEDGER)
                return
        time.sleep(2.0)


def _release(nonce: str) -> None:
    with HostLease(_LEDGER.with_suffix(".lock")):
        try:
            ledger = json.loads(_LEDGER.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if ledger.pop(nonce, None) is not None:
            part = _LEDGER.with_suffix(f".{os.getpid()}.part")
            part.write_text(json.dumps(ledger), encoding="utf-8")
            part.replace(_LEDGER)


# ---------------------------------------------------------------------------------------------
# Exec broker: the solver's only way into its container
#
# Protocol on the trial's UNIX socket, every frame `kind (1 byte) | payload length (4 bytes, big-endian) | payload`:
#   client -> broker: `C` command (first frame, once, at most _COMMAND_CAP bytes), `I` stdin bytes (at most
#                     _CHUNK), `E` stdin closed (empty);
#   broker -> client: `O` stdout bytes, `R` stderr bytes (each at most _CHUNK), `X` exit status (1 byte), then close.
# A client that disconnects early has its `docker exec` client killed (as when the Docker CLI itself dies).
# ---------------------------------------------------------------------------------------------

_FRAME = struct.Struct(">cI")
_CHUNK = 1 << 16
_COMMAND_CAP = (1 << 17) - 1  # Linux MAX_ARG_STRLEN (128 KiB with its NUL): the longest one argument `bash -c` can receive
_MAX_COMMANDS = 32
_HANDSHAKE_S = 30.0
_CUT_GRACE_S = 5.0  # after the turn ends, how long a client that does not read keeps its connection
_CLOSE_GRACE_S = 2.0  # at teardown, how long ended commands get to deliver their last frames
_JOIN_S = 5.0

_CLIENT_SOURCE = r'''"""`./tb` client: hands one command to this trial's exec broker and relays stdin, stdout, stderr and the exit status.

Standard library only; started by the `tb` shim next to `.tb/`. Exit status: the command's; 124 once the agent's turn
is over (the task's agent timeout was reached, or the trial is being verified); 125 when `./tb` itself failed.
"""
import os
import signal
import socket
import struct
import sys
import threading

FRAME = struct.Struct(">cI")
CHUNK = 65536


def send(sock, lock, kind, data=b""):
    with lock:
        sock.sendall(FRAME.pack(kind, len(data)) + data)


def recv_exact(sock, size):
    parts, left = [], size
    while left:
        part = sock.recv(min(left, CHUNK))
        if not part:
            return None
        parts.append(part)
        left -= len(part)
    return b"".join(parts)


def forward_stdin(sock, lock):
    try:
        while True:
            try:
                data = os.read(0, CHUNK)
            except OSError:
                data = b""
            if not data:
                send(sock, lock, b"E")
                return
            send(sock, lock, b"I", data)
    except OSError:
        return


def write_all(fd, data):
    view = memoryview(data)
    try:
        while view:
            view = view[os.write(fd, view):]
    except BrokenPipeError:  # our stdout/stderr reader is gone: die of SIGPIPE, as the Docker CLI would
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGPIPE)


def fail(message):
    write_all(2, ("tb: " + message + "\n").encode())
    return 125


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    command = b" ".join(os.fsencode(arg) for arg in sys.argv[1:])
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    lock = threading.Lock()
    try:
        os.chdir(os.path.dirname(os.path.abspath(__file__)))  # connect by relative name: no socket path length limit
        target = "sock"
        if os.path.isfile("sock.path"):
            with open("sock.path", encoding="utf-8") as fh:
                target = fh.read().strip() or "sock"
        sock.connect(target)
    except OSError as exc:
        return fail("this trial's command broker is not reachable (%s): the trial has ended" % exc)
    try:
        send(sock, lock, b"C", command)
    except OSError:
        pass  # a broker that refuses (the turn is over) may answer and close before this is sent: its reply is still readable
    thread = threading.Thread(target=forward_stdin, args=(sock, lock))
    thread.daemon = True
    thread.start()
    try:
        while True:
            head = recv_exact(sock, FRAME.size)
            if head is None:
                break
            kind, size = FRAME.unpack(head)
            data = recv_exact(sock, size) if size else b""
            if data is None:
                break
            if kind == b"O":
                write_all(1, data)
            elif kind == b"R":
                write_all(2, data)
            elif kind == b"X" and len(data) == 1:
                return data[0]
    except OSError:
        pass
    return fail("the connection to this trial's command broker was lost")


if __name__ == "__main__":
    os._exit(main())
'''


def _shim_source(python: str) -> str:
    """`./tb`: `/bin/sh`, trying the interpreter recorded at prepare time, then `python3` on PATH (the solver may not see
    this process's virtualenv), with a clear failure when neither runs."""
    recorded = shlex.quote(python)
    return (
        "#!/bin/sh\n"
        "# ./tb '<command>': run one shell command in this trial's Terminal-Bench container through the trial's exec broker\n"
        f"# (.tb/client.py, standard library only). Exit status: the command's; {TURN_OVER_STATUS} once the agent's turn is over;\n"
        f"# {TB_FAILED_STATUS} when ./tb itself fails.\n"
        "case $0 in */*) here=${0%/*} ;; *) here=. ;; esac\n"
        f'for py in {recorded} "$(command -v python3 2>/dev/null)"; do\n'
        '  if [ -n "$py" ] && [ -x "$py" ]; then exec "$py" -I "$here/.tb/client.py" "$@"; fi\n'
        "done\n"
        f"printf 'tb: needs a Python 3 interpreter: neither %s nor python3 on PATH can run\\n' {recorded} >&2\n"
        f"exit {TB_FAILED_STATUS}\n"
    )


class _ProtocolError(Exception):
    pass


def _recv_exact(sock: socket.socket, size: int) -> bytes | None:
    parts, left = [], size
    while left:
        part = sock.recv(min(left, _CHUNK))
        if not part:
            return None
        parts.append(part)
        left -= len(part)
    return b"".join(parts)


def _read_frame(sock: socket.socket, caps: Mapping[bytes, int]) -> tuple[bytes, bytes] | None:
    """One frame whose kind is in `caps` and whose length is within its cap (checked before reading); None at EOF."""
    head = _recv_exact(sock, _FRAME.size)
    if head is None:
        return None
    kind, size = _FRAME.unpack(head)
    if kind not in caps:
        raise _ProtocolError(f"unexpected frame {kind!r}")
    if size > caps[kind]:
        raise _ProtocolError(f"frame {kind.decode('latin-1')} of {size} bytes exceeds {caps[kind]}")
    data = _recv_exact(sock, size) if size else b""
    if data is None:
        return None
    return kind, data


class _Command:
    """One `./tb` connection: its socket, its `docker exec` client, and why the broker ended it (if it did)."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.proc: subprocess.Popen[bytes] | None = None
        self.cut: tuple[str, int] | None = None
        self.thread: threading.Thread | None = None
        self.send_lock = threading.Lock()
        self.exited = threading.Event()

    def send(self, kind: bytes, data: bytes = b"") -> bool:
        with self.send_lock:
            try:
                self.sock.sendall(_FRAME.pack(kind, len(data)) + data)
            except OSError:
                return False
        return True

    def finish(self, message: str | None, status: int) -> None:
        if message:
            self.send(b"R", message.encode("utf-8", "replace") + b"\n")
        self.send(b"X", bytes([status & 0xFF]))
        self.abort()

    def kill(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()

    def abort(self) -> None:
        """Wake every thread blocked on this socket (a client that never reads or never closes cannot hold one)."""
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)


def _listen(directory: Path) -> tuple[socket.socket, int, Path | None]:
    """Listen on `directory/sock`, owner-only, beating both Linux 108-byte and macOS 104-byte AF_UNIX path limits."""
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    short_dir: Path | None = None
    try:
        via_fd = f"/proc/self/fd/{dir_fd}"
        direct = str(directory / _SOCKET_NAME)
        if os.path.isdir(via_fd):
            sock.bind(f"{via_fd}/{_SOCKET_NAME}")
            os.chmod(_SOCKET_NAME, 0o600, dir_fd=dir_fd)
        elif len(os.fsencode(direct)) < 96:
            sock.bind(direct)
            os.chmod(_SOCKET_NAME, 0o600, dir_fd=dir_fd)
        else:
            # macOS has no /proc/self/fd and a 104-byte sun_path cap; bind inside a short private dir under /tmp.
            short_dir = Path("/tmp") / f"br-tb-{secrets.token_hex(6)}"
            short_dir.mkdir(mode=0o700)
            short_sock = short_dir / "s"
            sock.bind(str(short_sock))
            short_sock.chmod(0o600)
            (directory / "sock.path").write_text(str(short_sock), encoding="utf-8")
        sock.listen(64)
    except BaseException:
        sock.close()
        os.close(dir_fd)
        if short_dir is not None:
            shutil.rmtree(short_dir, ignore_errors=True)
        raise
    return sock, dir_fd, short_dir


class _Broker:
    """Serves `./tb` for one trial; the only process that runs `docker exec` in the trial's container.

    `spawn(command)` starts one exec client with stdin/stdout/stderr pipes: the one seam tests replace with a local
    `bash -c` stand-in. `tick()` runs about every half second on the serving thread.
    """

    def __init__(self, directory: Path, spawn: Callable[[bytes], subprocess.Popen[bytes]], tick: Callable[[], None] | None = None):
        self.spawn, self.tick = spawn, tick
        self.lock = threading.Lock()
        self.ended: str | None = None
        self.closed = False
        self.commands: set[_Command] = set()
        self.listener, self.dir_fd, self._short_dir = _listen(directory)
        self.thread = threading.Thread(target=self._serve, name=f"tb-broker-{directory.parent.name}", daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while not self.closed:
            try:
                ready, _w, _x = select.select([self.listener], [], [], 0.5)
            except (OSError, ValueError):
                return
            if self.closed:
                return
            if self.tick is not None:
                self.tick()
            if not ready:
                continue
            try:
                sock, _addr = self.listener.accept()
            except OSError:
                continue
            self._admit(sock)

    def _admit(self, sock: socket.socket) -> None:
        command = _Command(sock)
        with self.lock:
            if self.ended is not None:
                refusal: tuple[str, int] | None = (self.ended, TURN_OVER_STATUS)
            elif len(self.commands) >= _MAX_COMMANDS:
                refusal = (f"tb: {_MAX_COMMANDS} commands are already running in this trial; wait for one to finish", TB_FAILED_STATUS)
            else:
                refusal = None
                self.commands.add(command)
        if refusal is not None:
            sock.settimeout(1.0)
            command.finish(*refusal)
            sock.close()
            return
        command.thread = threading.Thread(target=self._run, args=(command,), name="tb-command", daemon=True)
        command.thread.start()

    def _run(self, command: _Command) -> None:
        try:
            try:
                command.sock.settimeout(_HANDSHAKE_S)
                frame = _read_frame(command.sock, {b"C": _COMMAND_CAP})
                command.sock.settimeout(None)
            except (_ProtocolError, OSError) as exc:  # socket.timeout is an OSError
                command.finish(f"tb: protocol error: {exc}", TB_FAILED_STATUS)
                return
            if frame is None:
                return
            refusal = None
            with self.lock:  # spawn under the lock: `end` either sees this exec client or this command sees `ended`
                if self.ended is not None:
                    refusal = (self.ended, TURN_OVER_STATUS)
                else:
                    try:
                        command.proc = self.spawn(frame[1])
                    except (OSError, ValueError) as exc:  # e.g. E2BIG, or a NUL byte in the command
                        refusal = (f"tb: could not start the command: {exc}", TB_FAILED_STATUS)
            if refusal is not None:
                command.finish(*refusal)
                return
            output = threading.Thread(target=self._output, args=(command,), name="tb-output", daemon=True)
            output.start()
            self._input(command)
            output.join()
        finally:
            with self.lock:
                self.commands.discard(command)
            command.sock.close()

    def _input(self, command: _Command) -> None:
        """Client frames -> the exec client's stdin, until the client goes (then its command goes too) or we close."""
        assert command.proc is not None
        stdin = command.proc.stdin
        while True:
            try:
                frame = _read_frame(command.sock, {b"I": _CHUNK, b"E": 0})
            except _ProtocolError as exc:
                with self.lock:
                    command.cut = command.cut or (f"tb: protocol error: {exc}", TB_FAILED_STATUS)
                command.kill()
                return
            except OSError:
                frame = None
            if frame is None:
                if not command.exited.is_set():
                    command.kill()
                return
            if stdin is None:
                continue
            try:
                if frame[0] == b"E":
                    stdin.close()
                    stdin = None
                else:
                    stdin.write(frame[1])
                    stdin.flush()
            except (OSError, ValueError):  # the command stopped reading stdin or exited
                with contextlib.suppress(OSError, ValueError):
                    stdin.close()
                stdin = None

    def _pump(self, command: _Command, stream: Any, kind: bytes) -> None:
        delivering = True
        while True:
            try:
                data = stream.read1(_CHUNK)
            except (OSError, ValueError):
                data = b""
            if not data:
                return
            if delivering and not command.send(kind, data):
                delivering = False
                command.kill()  # the client is gone: its command goes, as it would with the Docker CLI

    def _output(self, command: _Command) -> None:
        proc = command.proc
        assert proc is not None
        errors = threading.Thread(target=self._pump, args=(command, proc.stderr, b"R"), name="tb-stderr", daemon=True)
        errors.start()
        self._pump(command, proc.stdout, b"O")
        errors.join()
        status = proc.wait()
        with self.lock:
            cut = command.cut
            command.exited.set()
        if cut is not None:
            command.finish(*cut)
        else:
            command.finish(None, status if status >= 0 else 128 - status)

    def _stop(self, message: str, *, closing: bool = False) -> list[_Command]:
        with self.lock:
            if self.ended is None:
                self.ended = message
            self.closed = self.closed or closing
            running = list(self.commands)
            for command in running:
                command.cut = command.cut or (self.ended, TURN_OVER_STATUS)
        for command in running:
            command.kill()
        return running

    def end(self, message: str, *, grace: float = _CUT_GRACE_S) -> None:
        """End the agent's turn: refuse every later command and stop each running one (its client gets `message` and
        TURN_OVER_STATUS). Never blocks: a client that does not read is disconnected after `grace` seconds."""
        running = self._stop(message)
        if running:
            reaper = threading.Timer(grace, lambda: [command.abort() for command in running])
            reaper.daemon = True
            reaper.start()

    def close(self) -> None:
        """Stop serving: end the turn, give running commands a moment to deliver their last frames, drop every
        connection, remove the socket, and wait (bounded) for the threads."""
        running = self._stop("tb: this trial has ended; commands no longer run", closing=True)
        settle = time.monotonic() + _CLOSE_GRACE_S
        for command in running:
            if command.thread is not None:
                command.thread.join(timeout=max(0.0, settle - time.monotonic()))
        for command in running:
            command.abort()
        with contextlib.suppress(OSError):
            self.listener.close()
        with self.lock:  # once only: a second close must not touch a descriptor number the process has reused
            dir_fd, self.dir_fd = self.dir_fd, -1
            short_dir, self._short_dir = self._short_dir, None
        if dir_fd >= 0:
            with contextlib.suppress(OSError):
                os.unlink(_SOCKET_NAME, dir_fd=dir_fd)
            with contextlib.suppress(OSError):
                os.unlink("sock.path", dir_fd=dir_fd)
            os.close(dir_fd)
        if short_dir is not None:
            shutil.rmtree(short_dir, ignore_errors=True)
        deadline = time.monotonic() + _JOIN_S
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=_JOIN_S)
        for command in running:
            if command.thread is not None:
                command.thread.join(timeout=max(0.0, deadline - time.monotonic()))


def _serve_tb(workspace: Path, spawn: Callable[[bytes], subprocess.Popen[bytes]], tick: Callable[[], None] | None = None) -> _Broker:
    """Install `./tb` (shim and client) in `workspace` and start the broker it talks to."""
    broker_dir = workspace / _BROKER_DIR
    broker_dir.mkdir(mode=0o700)
    broker_dir.chmod(0o700)
    (broker_dir / _CLIENT_NAME).write_text(_CLIENT_SOURCE, encoding="utf-8")
    shim = workspace / _SHIM
    shim.write_text(_shim_source(sys.executable or "/nonexistent"), encoding="utf-8")
    shim.chmod(0o755)
    return _Broker(broker_dir, spawn, tick)


def _spawn_exec(container: str, command: bytes) -> subprocess.Popen[bytes]:
    """One `docker exec -i <container> bash -c <command>` client (Harbor's exec: the image's default user and WORKDIR)."""
    return resources.docker_stream("exec", "-i", container, "bash", "-c", command, stdin=subprocess.PIPE)


@dataclasses.dataclass
class _Trial:
    task: str
    nonce: str
    container: resources.DockerContainer
    network: str
    env: TaskEnv
    image_id: str = ""
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    timer: threading.Timer | None = None
    broker: _Broker | None = None
    verifying: bool = False
    agent_timed_out: bool = False
    reserved: bool = False
    ending: bool = False


_TRIALS: dict[str, _Trial] = {}
_TRIALS_LOCK = threading.Lock()


def _watch_root(key: str, root: Path, ident: tuple[int, int]) -> None:
    """The broker's tick: once the trial's root is gone without `verify_workspace` (`ExecutionRoot.cleanup` after a
    solver raised, or an HTTP submission that was not answered), tear the trial down."""
    try:
        stat = os.stat(root)
        if (stat.st_dev, stat.st_ino) == ident:
            return
    except OSError:
        pass
    with _TRIALS_LOCK:
        trial = _TRIALS.get(key)
        if trial is None or trial.ending:
            return
        trial.ending = True
    threading.Thread(target=_teardown, args=(key,), name=f"tb-teardown-{trial.nonce}").start()


def _teardown(key: str) -> bool:
    """Close the trial's broker; remove exactly its container (with anonymous volumes) and network; release its reservation."""
    with _TRIALS_LOCK:
        trial = _TRIALS.pop(key, None)
    if trial is None:
        return True
    with trial.lock:
        trial.verifying = True
        if trial.timer is not None:
            trial.timer.cancel()
    if trial.broker is not None:
        trial.broker.close()
    ok = trial.container.remove(force=True, volumes=True, timeout_s=_DOCKER_TIMEOUT_S)
    try:
        res = resources.docker_cmd("network", "rm", trial.network, timeout_s=_DOCKER_TIMEOUT_S, text=False)
        ok = ok and (not res.returncode or "not found" in _err(res))
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    if trial.reserved:
        _release(trial.nonce)
    return ok


def _agent_deadline(key: str) -> None:
    """At the task's agent timeout end the agent's turn and freeze the container (Harbor stops the agent and verifies that state)."""
    trial = _TRIALS.get(key)
    if trial is None:
        return
    with trial.lock:
        if trial.verifying:
            return
        trial.agent_timed_out = True
        if trial.broker is not None:
            trial.broker.end(
                f"tb: the task's agent timeout ({trial.env.agent_timeout_sec:g}s) was reached; commands no longer run and the "
                "container is frozen for verification"
            )
        with contextlib.suppress(OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
            trial.container.pause(timeout_s=_DOCKER_TIMEOUT_S)


def _exec(trial: _Trial, command: str, *, user: str | None = None, env: Mapping[str, str] | None = None, timeout: float) -> int | None:
    """`docker exec` one `bash -c` command (Harbor's exec); the exit status, or None when `timeout` ran out."""
    try:
        return trial.container.exec(command, user=user or "", env=env, text=False, timeout_s=max(timeout, 0.001)).returncode
    except subprocess.TimeoutExpired:
        return None


def _tar(files: Mapping[str, tuple[bytes, int]], directory: str) -> bytes:
    """A root-owned tar of `directory/` (Harbor uploads with `_reset_tar_owner`), extracted at the container's `/`."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        members = sorted(rel for rel in files if rel.startswith(directory))
        dirs = {str(parent) for rel in members for parent in PurePosixPath(rel).parents if str(parent) != "."}
        for name in sorted(dirs):
            info = tarfile.TarInfo(name)
            info.type, info.mode, info.uname, info.gname = tarfile.DIRTYPE, 0o755, "root", "root"
            tar.addfile(info)
        for rel in members:
            blob, mode = files[rel]
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.uname, info.gname = len(blob), mode, "root", "root"
            tar.addfile(info, io.BytesIO(blob))
    return buffer.getvalue()


def _copy_in(trial: _Trial, files: Mapping[str, tuple[bytes, int]], directory: str, *, timeout: float) -> int | None:
    try:
        return trial.container.cp_to("-", "/", stdin=_tar(files, directory), timeout_s=max(timeout, 0.001), text=False).returncode
    except subprocess.TimeoutExpired:
        return None


def _require_running(trial: _Trial) -> None:
    """Separate infrastructure from the solver: Docker must answer and the container must still be running."""
    try:
        res = trial.container.inspect("{{.State.Running}} {{.State.Paused}}", timeout_s=_DOCKER_TIMEOUT_S, text=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unavailable(f"{NAME}: the Docker daemon did not answer for {trial.task}") from exc
    if res.returncode:
        raise Unavailable(f"{NAME}: Docker lost the container of {trial.task}: {_err(res)}")
    if res.stdout.decode().split() != ["true", "false"]:
        raise Unavailable(f"{NAME}: the container of {trial.task} is no longer running ({res.stdout.decode().strip()})")


def _read_verifier_dir(trial: _Trial) -> dict[str, Any]:
    """Copy `/logs/verifier` out (daemon-side, no container binaries) and keep what grading and autopsy need."""
    proc = trial.container.stream_cp_from("/logs/verifier")
    found: dict[str, Any] = {"reward_files": {}}
    timer = threading.Timer(_DOCKER_TIMEOUT_S, proc.kill)
    timer.start()
    try:
        assert proc.stdout is not None
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts
                name = "/".join(parts[1:]) if len(parts) > 1 else ""
                if name in ("reward.txt", "reward.json"):
                    if not member.isfile():
                        found["reward_files"][name] = {"unreadable": "not a regular file"}
                    elif member.size > _FILE_CAP:
                        found["reward_files"][name] = {"unreadable": f"{member.size} bytes"}
                    else:
                        blob = tar.extractfile(member).read()  # type: ignore[union-attr]
                        found["reward_files"][name] = {"base64": base64.b64encode(blob).decode()}
                elif name == "ctrf.json" and member.isfile() and member.size <= 8 * _FILE_CAP:
                    try:
                        ctrf = json.loads(tar.extractfile(member).read())  # type: ignore[union-attr]
                        summary = ctrf["results"]["summary"]
                        found["ctrf_summary"] = {k: int(summary[k]) for k in ("tests", "passed", "failed", "skipped") if k in summary}
                    except (ValueError, KeyError, TypeError):
                        found["ctrf_summary"] = None
                elif name == "test-stdout.txt" and member.isfile():
                    stream, tail = tar.extractfile(member), b""
                    while chunk := stream.read(1 << 16):  # type: ignore[union-attr]
                        tail = (tail + chunk)[-4096:]
                    found["test_stdout_tail"] = tail.decode("utf-8", "replace")
        proc.wait(timeout=_DOCKER_TIMEOUT_S)
    except (tarfile.TarError, OSError, subprocess.TimeoutExpired) as exc:
        proc.kill()
        raise Unavailable(f"{NAME}: could not copy /logs/verifier out of {trial.task}: {exc}") from exc
    finally:
        timer.cancel()
    if proc.returncode:
        raise Unavailable(
            f"{NAME}: could not copy /logs/verifier out of {trial.task}: {proc.stderr.read().decode('utf-8', 'replace')[-300:]}"
        )  # type: ignore[union-attr]
    return found


# ---------------------------------------------------------------------------------------------
# Trial lifecycle: prepare -> solver -> verify
# ---------------------------------------------------------------------------------------------


def prepare_workspace(case: Case, root: ExecutionRoot) -> None:
    """Start upstream's container for `case` and serve the solver `./tb` to act in it; nothing else enters the workspace."""
    problem = amd64_problem()
    if problem:
        raise Misconfigured(f"{NAME}: cannot reproduce upstream's environment for {case.id}: {problem}")
    env, _files = load_task(case.id)
    _ensure_image(env.image)
    key = str(root.workspace)
    container = resources.DockerContainer(
        name=f"br-tb-{case.id}-{root.nonce}",
        image=env.image,
        benchmark=NAME,
        nonce=root.nonce,
        remove_volumes=True,
    )
    trial = _Trial(task=case.id, nonce=root.nonce, container=container, network=f"br-tb-{root.nonce}", env=env)
    trial.image_id = _image_identity(env.image)
    _reserve(root.nonce, env.cpus, env.memory_mb, case.id)
    trial.reserved = True
    with _TRIALS_LOCK:
        _TRIALS[key] = trial
    weakref.finalize(root, _teardown, key)  # a solver that raises never reaches verify: the container still goes
    try:
        net_labels = [arg for k, v in resources.docker_labels(benchmark=NAME, nonce=root.nonce).items() for arg in ("--label", f"{k}={v}")]
        made = resources.docker_cmd("network", "create", *net_labels, trial.network, timeout_s=_DOCKER_TIMEOUT_S, text=False)
        if made.returncode:
            raise Unavailable(f"{NAME}: could not create the network for {case.id}: {_err(made)}")
        try:
            trial.container.start(
                platform=PLATFORM,
                cpus=env.cpus,
                memory=f"{env.memory_mb}m",
                network=trial.network,
                command=("sh", "-c", "sleep infinity"),
                timeout_s=_DOCKER_TIMEOUT_S,
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            raise Unavailable(f"{NAME}: could not start {env.image} for {case.id}: {exc}") from exc
        if _exec(trial, f"mkdir -p {_LOG_DIRS} && chmod 777 {_LOG_DIRS}", user="root", timeout=_DOCKER_TIMEOUT_S) != 0:
            raise Unavailable(f"{NAME}: could not create /logs in the container of {case.id}")
        stat = os.stat(root.root)
        try:
            trial.broker = _serve_tb(
                root.workspace,
                lambda command: _spawn_exec(trial.container.name, command),
                tick=functools.partial(_watch_root, key, root.root, (stat.st_dev, stat.st_ino)),
            )
        except OSError as exc:
            raise Misconfigured(f"{NAME}: cannot serve ./tb on a UNIX socket in {root.workspace}: {exc}") from exc
    except BaseException:
        _teardown(key)
        raise
    trial.timer = threading.Timer(env.agent_timeout_sec, _agent_deadline, args=(key,))
    trial.timer.daemon = True
    trial.timer.start()


def _verify(case: Case, trial: _Trial, files: Mapping[str, tuple[bytes, int]]) -> dict[str, Any]:
    with trial.lock:
        trial.verifying = True
        if trial.timer is not None:
            trial.timer.cancel()
        timed_out = trial.agent_timed_out
        if trial.broker is not None and not timed_out:  # nothing the solver left running on the host reaches the container now
            trial.broker.end("tb: the agent's turn has ended (the trial is being verified); commands no longer run")
    if timed_out:
        resumed = trial.container.unpause(timeout_s=_DOCKER_TIMEOUT_S)
        if resumed.returncode:
            raise Unavailable(f"{NAME}: could not resume the container of {case.id}: {_err(resumed)}")
    _require_running(trial)
    evidence: dict[str, Any] = {
        "task": case.id,
        "image": trial.env.image,
        "image_id": trial.image_id,
        "agent_timed_out": timed_out,
        "tests_sha256": tests_digest({rel: blob for rel, (blob, _mode) in files.items()}),
        "verifier": "completed",
        "failed_step": None,
        "test_exit_code": None,
    }
    deadline = time.monotonic() + trial.env.verifier_timeout_sec
    steps = (
        ("remove_reward_files", lambda left: _exec(trial, f"rm -f -- {REWARD_TXT} {REWARD_JSON}", user="root", timeout=left), True),
        ("upload_tests", lambda left: _copy_in(trial, files, "tests/", timeout=left), True),
        ("chmod_tests", lambda left: _exec(trial, "chmod +x /tests/test.sh", user="root", timeout=left), False),
        ("run_tests", lambda left: _exec(trial, TEST_COMMAND, timeout=left), False),
    )
    for step, run, must_succeed in steps:
        status = run(deadline - time.monotonic())
        if status is None or time.monotonic() > deadline:
            return {**evidence, "verifier": "timeout", "failed_step": step}
        if step == "run_tests":
            evidence["test_exit_code"] = status
        if status and must_succeed:
            _require_running(trial)  # Docker itself failing is infrastructure; otherwise the container's own state failed it
            return {**evidence, "verifier": "failed", "failed_step": step}
    _require_running(trial)
    return {**evidence, **_read_verifier_dir(trial)}


def verify_workspace(case: Case, root: ExecutionRoot, _changes: Mapping[str, str], _solver_output: Any) -> Mapping[str, Any]:
    """Run upstream's verifier sequence in the trial's container, record its raw evidence, then remove the container."""
    key = str(root.workspace)
    trial = _TRIALS.get(key)
    if trial is None:
        raise Unavailable(f"{NAME}: the container of {case.id} is gone (not started in this process)")
    try:
        _env, files = load_task(case.id)
        return {"terminal_bench": _verify(case, trial, files)}
    finally:
        _teardown(key)


def gold_solver(_answers: Mapping[str, Any]) -> Solver:
    """Harbor's oracle agent: copy `solution/` to `/solution`, `chmod +x` it as root, run `solve.sh` (agent timeout)."""

    def _solve(case: Case, ws: Path, _mission: str, _scratch: Path) -> SolveResult:
        trial = _TRIALS.get(str(ws))
        if trial is None:
            raise Unavailable(f"{NAME}: no container for {case.id}")
        _env, files = load_task(case.id)
        deadline = time.monotonic() + trial.env.agent_timeout_sec
        copied = _copy_in(trial, files, "solution/", timeout=_DOCKER_TIMEOUT_S)
        if copied != 0:
            return SolveResult(output={"oracle": "upload failed"})
        _exec(trial, "chmod +x /solution/solve.sh", user="root", timeout=_DOCKER_TIMEOUT_S)
        status = _exec(trial, ORACLE_COMMAND, env={"DEBIAN_FRONTEND": "noninteractive"}, timeout=deadline - time.monotonic())
        return SolveResult(output={"oracle_exit_code": status})

    return FunctionSolver(name="terminal-bench-oracle", workspace_fn=_solve)


# ---------------------------------------------------------------------------------------------
# Upstream scoring: Harbor's reward files -> Hub reward -> leaderboard success / accuracy
# ---------------------------------------------------------------------------------------------


def _json_int(text: str) -> int:
    """`json.loads`' integers as Harbor's CPython reads them: more than 4300 digits raise ValueError (the default
    `int_max_str_digits`), whatever this host's `PYTHONINTMAXSTRDIGITS` says; `Decimal` is exact and not limited by it."""
    if len(text) - text.startswith("-") > _INT_MAX_STR_DIGITS:
        raise ValueError(f"an integer literal of more than {_INT_MAX_STR_DIGITS} digits")
    return int(decimal.Decimal(text))


def harbor_rewards(reward_txt: bytes | None, reward_json: bytes | None) -> tuple[dict[str, int | float] | None, str | None]:
    """`Verifier.verify`'s reward parsing (Harbor 0.28.0): `(rewards, None)` or `(None, <exception Harbor raises>)`.

    The rewards keep the types Harbor keeps (a JSON integer stays an int, however large)."""
    if reward_json is not None:
        if not reward_json:
            return None, "RewardFileEmptyError"
        try:
            rewards = json.loads(reward_json.decode("utf-8"), parse_int=_json_int)
        except ValueError:  # includes UnicodeDecodeError, as Harbor's `read_text()` inside its `except (ValueError, TypeError)`
            return None, "VerifierOutputParseError"
        except RecursionError:  # outside that `except`: it escapes Verifier.verify and the trial records it, with no reward
            return None, "RecursionError"
        for value in rewards.values() if isinstance(rewards, dict) else [rewards]:
            if not isinstance(value, int | float) or (isinstance(value, float) and not math.isfinite(value)):
                return None, "VerifierOutputParseError"
        if not isinstance(rewards, dict):
            return None, "ValidationError"  # pydantic `VerifierResult(rewards: dict[str, float | int] | None)`
        return dict(rewards), None
    if reward_txt is not None:
        if not reward_txt:
            return None, "RewardFileEmptyError"
        try:
            value = float(reward_txt.decode("utf-8"))
        except ValueError:
            return None, "VerifierOutputParseError"
        if not math.isfinite(value):
            return None, "VerifierOutputParseError"
        return {"reward": value}, None
    return None, "RewardFileNotFoundError"


def hub_reward(rewards: Mapping[str, int | float] | None) -> int | float | None:
    """`harbor.upload.uploader._extract_primary_reward` for a trial whose reward is valid."""
    if not rewards:
        return None
    if "reward" in rewards:
        return rewards["reward"]
    return next(iter(rewards.values())) if len(rewards) == 1 else None


def is_success(reward: int | float | None) -> bool:
    """TB2.1 leaderboard `is_success`: reward > 0 (a trial without a reward fails). Like upstream's, it raises
    OverflowError for an integer too large for a float."""
    return reward is not None and bool(reward) and float(reward) > 0


def _reward_bytes(entry: Any) -> bytes | None:
    if entry is None:
        return None
    if not isinstance(entry, Mapping):
        raise ScoringError("malformed reward-file evidence")
    if "unreadable" in entry:
        return b"\0"  # present but not a parseable regular file: Harbor's parse fails (no reward)
    try:
        return base64.b64decode(str(entry["base64"]), validate=True)
    except (KeyError, ValueError) as exc:
        raise ScoringError("malformed reward-file evidence") from exc


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """Upstream's verdict from the recorded verifier evidence (see the module docstring for the outcome mapping)."""
    if output is None:  # a final record without output: the solver raised Declined, InvalidOutput or UnsupportedCase
        return {"success": 0.0, "reward": 0.0, "reward_valid": 0.0, "agent_timeout": 0.0}
    evidence = output.get("terminal_bench") if isinstance(output, Mapping) else None
    if not isinstance(evidence, Mapping) or evidence.get("task") != case.id:
        raise ScoringError(f"{case.id}: no Terminal-Bench verifier evidence in the output")
    if evidence.get("tests_sha256") != answer["tests_sha256"]:
        raise ScoringError(f"{case.id}: the verification ran tests {evidence.get('tests_sha256')}, not the pinned {answer['tests_sha256']}")
    if not isinstance(evidence.get("agent_timed_out"), bool):
        raise ScoringError(f"{case.id}: malformed verifier evidence")
    verdict = evidence.get("verifier")
    if verdict == "completed":
        files = evidence.get("reward_files")
        if not isinstance(files, Mapping):
            raise ScoringError(f"{case.id}: malformed verifier evidence")
        rewards, error = harbor_rewards(_reward_bytes(files.get("reward.txt")), _reward_bytes(files.get("reward.json")))
    elif verdict in ("timeout", "failed"):
        rewards, error = None, "VerifierTimeoutError" if verdict == "timeout" else "VerifierStepFailed"
    else:
        raise ScoringError(f"{case.id}: malformed verifier evidence")
    valid = bool(rewards) and error is None
    reward = hub_reward(rewards) if valid else None
    try:
        success = is_success(reward)
    except OverflowError as exc:
        bits = reward.bit_length() if isinstance(reward, int) else 0
        raise ScoringError(
            f"{case.id}: upstream gives no verdict: Harbor 0.28.0 accepts this Hub reward (a {bits}-bit integer), but TB2.1's "
            f"leaderboard `is_success` raises OverflowError on it"
        ) from exc
    return {
        "success": float(success),
        "reward": float(reward) if reward is not None else 0.0,
        "reward_valid": float(valid),
        "agent_timeout": float(evidence["agent_timed_out"]),
    }


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """The leaderboard's `accuracy`: 100 x successful trials / trials (percent, as `compute_metrics` reports it)."""
    hits = [float(records[case.id].metrics["success"]) for case in cases if case.id in records]
    return {"accuracy": 100.0 * sum(hits) / len(hits)} if hits else {}


BENCHMARK = dataclasses.replace(
    workspace.benchmark(
        NAME,
        read,
        prepare_workspace=prepare_workspace,
        verify_workspace=verify_workspace,
        grade_fn=grade,
        metric="success",
        area="Software and digital systems",
        mission=_MISSION,
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.5,
        summary=summary,
        scale=score.Scale(floor=0.0, ceiling=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=HARBOR_REPO,
            commit=HARBOR_COMMIT,
            dataset_revision=TB_COMMIT,
            reviewed_at=HARBOR_COMMIT,
            scorer_symbol=VERIFIER_SYMBOL,
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=_SCORER_NOTE,
    check_ready=require_ready,
    grading_revision=f"harbor@{HARBOR_COMMIT[:12]}:Verifier.verify+tb21-leaderboard@{TB_COMMIT[:12]}",
)
