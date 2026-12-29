"""Provision and drive pinned upstream episode engines outside the coordinator interpreter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from . import dataset, sandbox
from .types import Misconfigured, Unavailable

_ENGINES = Path(__file__).with_name("_engines").resolve()
_SOURCES = json.loads((_ENGINES / "sources.json").read_text())
# Copy only the import trees. Archives also contain tasks, evaluations and solution traces.
_TREES = {
    "tau2": ["src/tau2"],
    "workbench": ["src/tools", "src/data_generation"],
    "social": [
        "packages/srbench/srbench",
        "packages/srbench-llm/src/srbench_llm",
        "packages/whimsygen/src/whimsygen",
        "packages/privacy-judge/src/privacy_judge",
    ],
    "sotopia": ["sotopia"],
    "alfworld": ["alfworld"],
    "textworld": ["textworld"],
    "clembench": ["taboo"],
}
_FAMILIES = tuple(name for name in _TREES if name != "textworld")


def _base() -> Path:
    return Path.home() / ".cache/benchrunner/runtimes/episodes"


def _sources(family: str) -> tuple[str, ...]:
    return ("alfworld", "textworld") if family == "alfworld" else (family,)


def _identity(family: str) -> str:
    spec = [(name, _SOURCES[name], _TREES[name]) for name in _sources(family)]
    return hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:16]


def revision(family: str) -> str:
    """A changed source or dependency set always invalidates trial comparisons."""
    return f"{family}-{_identity(family)}-v1"


def _runtime(family: str) -> Path:
    return _base() / family / _identity(family)


def _extract(name: str, target: Path) -> None:
    source = dataset.Source(**{k: _SOURCES[name][k] for k in ("file", "sha256", "url")})
    archive = dataset.fetch(source, _base() / "downloads")

    def destination(member: str) -> Path | None:
        relative = member.partition("/")[2]
        for tree in _TREES[name]:
            if relative.startswith(tree + "/"):
                path = Path(relative).relative_to(Path(tree).parent if name in ("tau2", "social") else ".")
                if ".." in path.parts or path.is_absolute():
                    raise ValueError(f"unsafe path in {source.file}")
                dest = target / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                return dest
        return None

    if name == "textworld":
        with tarfile.open(archive) as tar:
            for item in tar:
                if item.isfile() and (dest := destination(item.name)):
                    with tar.extractfile(item) as content:
                        dest.write_bytes(content.read())
    else:
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if not member.is_dir() and (dest := destination(member.filename)):
                    dest.write_bytes(z.read(member))


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise Misconfigured(f"unexpected symlink in {root}")
        if file.is_file():
            digest.update(file.relative_to(root).as_posix().encode() + b"\0")
            digest.update(bytes.fromhex(dataset.sha256(file)))
    return digest.hexdigest()


def setup(family: str) -> None:
    runtime = _runtime(family)
    with sandbox.HostLease(runtime / ".setup.lock"):
        sandbox.ensure_venv(runtime / "venv", _SOURCES[family]["dependencies"], python="3.12")
        source = runtime / "source"
        stamp = runtime / "source.sha256"
        if not stamp.is_file() or not source.is_dir() or stamp.read_text().strip() != _tree_digest(source):
            with tempfile.TemporaryDirectory(dir=runtime) as tmp:
                for name in _sources(family):
                    _extract(name, Path(tmp))
                digest = _tree_digest(Path(tmp))
                if source.is_dir() and digest == _tree_digest(source):
                    stamp.write_text(digest)
                    return
                if source.exists():
                    shutil.rmtree(source)
                Path(tmp).rename(source)
                stamp.write_text(digest)


def require(family: str) -> Path:
    runtime = _runtime(family)
    if (
        not all((runtime / part).is_file() for part in ("venv/bin/python", "venv/.benchrunner-venv.sha256", "source.sha256"))
        or not (runtime / "source").is_dir()
    ):
        raise Misconfigured(f"Install the pinned {family} runtime with python -m benchrunner.native setup {family}")
    return runtime


def _check_ready(family: str, check: Callable[[], None] | None) -> None:
    if check:
        check()
    require(family)
    if problem := sandbox.isolation_problem():
        raise Misconfigured(problem)


def ready(family: str, check: Callable[[], None] | None = None) -> Callable[[], None]:
    """Compose data/scorer and engine preflight without affecting offline reads."""
    return partial(_check_ready, family, check)


class _Worker:
    """One synchronous, networkless interpreter. stdout carries only framed JSON."""

    def __init__(self, family: str) -> None:
        runtime = require(family)
        self.family = family
        self.tmp = tempfile.TemporaryDirectory(prefix="benchrunner-native-")
        root = sandbox.ExecutionRoot.create(Path(self.tmp.name))
        python = (runtime / "venv/bin/python").resolve()
        packages = runtime / "venv/lib/python3.12/site-packages"
        source = runtime / "source"
        if _tree_digest(source) != (runtime / "source.sha256").read_text().strip():
            raise Misconfigured(f"Modified upstream source. Run python -m benchrunner.native setup {family}")
        env = sandbox.worker_env()
        env.update(
            HOME=str(root.home) if sys.platform == "darwin" else "/tmp",
            TMPDIR=str(root.scratch) if sys.platform == "darwin" else "/tmp",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            LITELLM_TELEMETRY="False",
            TOKENIZERS_PARALLELISM="false",
        )
        argv = sandbox.isolate_command(
            [str(python), "-IBSu", str(_ENGINES / "worker.py"), str(packages), str(source), family],
            root=root,
            workspace_rw=True,
            ro_paths=[python.parent.parent, packages, source, _ENGINES],
        )
        self.log = tempfile.TemporaryFile()  # noqa: SIM115 - held until the worker exits
        self.process = subprocess.Popen(argv, cwd=root.workspace, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        assert self.process.stdin
        os.set_blocking(self.process.stdin.fileno(), False)

    def send(self, value: Any) -> dict[str, Any]:
        proc = self.process
        assert proc.stdin and proc.stdout
        end = time.monotonic() + 120
        buf = bytearray()
        try:
            remaining = memoryview(json.dumps(value, allow_nan=False).encode() + b"\n")
            while remaining:
                if not select.select([], [proc.stdin], [], max(0, end - time.monotonic()))[1]:
                    raise Unavailable(f"{self.family} engine timed out accepting input")
                remaining = remaining[os.write(proc.stdin.fileno(), remaining) :]
            while not buf.endswith(b"\n"):
                if not select.select([proc.stdout], [], [], max(0, end - time.monotonic()))[0]:
                    raise Unavailable(f"{self.family} engine timed out")
                block = os.read(proc.stdout.fileno(), 65536)
                if not block or len(buf) > 64 * 1024 * 1024:
                    raise EOFError
                buf.extend(block)
            reply = json.loads(buf)
        except (OSError, EOFError, ValueError) as exc:
            self.log.seek(max(0, self.log.tell() - 1000))
            raise Unavailable(f"{self.family} engine stopped: {self.log.read().decode(errors='replace')}") from exc
        if "error" in reply:
            raise Unavailable(f"{self.family} engine failed: {reply['error']}")
        return reply

    def close(self) -> None:
        if hasattr(self, "process") and not self.log.closed:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.log.close()
            self.tmp.cleanup()

    def __del__(self) -> None:
        self.close()


_idle = threading.local()


class Episode:
    """Pause an upstream loop at the solver boundary. Only the caller can resolve a role."""

    def __init__(self, family: str) -> None:
        self.family = family
        self.worker: _Worker | None = None
        self.pending: dict[str, Any] | None = None
        self.action: Any = None

    def start(self, config: dict, respond: Callable | None = None) -> dict:
        self.close()
        worker = getattr(_idle, "worker", None)
        _idle.worker = None
        if worker and worker.family != self.family:
            worker.close()
            worker = None
        self.worker = worker or _Worker(self.family)
        return self.advance(config, respond)

    def advance(self, action: Any, respond: Callable | None = None) -> dict:
        if self.pending and action != self.action:
            raise ValueError("retry the interrupted action or reset the episode")
        self.action = action
        data = action
        while True:
            if not self.worker:
                raise RuntimeError("episode is closed")
            if self.pending is None:
                try:
                    reply = self.worker.send({"data": data})
                except BaseException:
                    self.worker.close()
                    self.worker = None
                    raise
                if "request" not in reply:
                    if reply["done"]:
                        self._release()
                    return reply["state"]
                self.pending = reply
            if respond is None:
                raise Unavailable(f"unexpected request from {self.family} engine")
            # A failed role call can be retried without executing the solver's action twice.
            data = respond(self.pending["request"])
            self.pending = None

    def _release(self) -> None:
        _idle.worker = self.worker
        self.worker = None

    def close(self) -> None:
        if self.worker:
            try:
                self.worker.send({"cancel": True})
            except Exception:
                self.worker.close()
                self.worker = None
            else:
                self._release()
        self.pending = None

    def __del__(self) -> None:
        self.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup"])
    parser.add_argument("families", nargs="+", choices=_FAMILIES)
    for family in dict.fromkeys(parser.parse_args().families):
        setup(family)
        print(f"{family} ready")
