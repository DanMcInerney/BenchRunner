"""Shared code-extraction and sandboxed Python execution helpers for coding benchmarks.

All untrusted candidate code executes strictly through `sandbox.isolated_python` +
`sandbox.run_managed` with `sandbox.clean_env` and a per-run nonce verdict channel so:
- Sandbox/Bubblewrap or missing-library infrastructure errors ALWAYS raise `ScoringError`
  (never silently coerced to `0.0`).
- Candidate syntax errors, assertion failures, runtime exceptions, timeouts, and early exits
  cleanly yield `passed=False` (`0.0`).
"""

from __future__ import annotations

import re
import secrets
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import sandbox
from ..types import CleanupStatus, Misconfigured, ScoringError

_HARD_TIMEOUT_REASON = "hard timeout"
_NO_VERDICT_REASON = "process exited without verdict"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def sandbox_check_ready() -> None:
    """Refuse at plan time when this host cannot isolate untrusted candidate Python execution."""
    problem = sandbox.isolation_problem()
    if problem:
        raise Misconfigured(problem)


def extract_output_text(output: Mapping[str, Any] | None) -> str:
    """Safely extract candidate text from a solver output mapping; returns `''` on None/missing/malformed."""
    if not isinstance(output, Mapping):
        return ""
    raw = output.get("text")
    if not isinstance(raw, str):
        return ""
    return raw


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by reasoning models."""
    return _THINK_RE.sub("", text)


def extract_code(text: str, *, languages: tuple[str, ...] = ("python", "py", "python3", "")) -> str:
    """Extract candidate code from fenced markdown blocks or raw text, preserving leading indentation."""
    cleaned = strip_thinking(text)
    matches = _FENCE_RE.findall(cleaned)
    if matches:
        wanted = {lang.lower() for lang in languages}
        preferred = [body for lang, body in matches if lang.strip().lower() in wanted]
        raw = preferred[-1] if preferred else matches[-1][1]
    else:
        raw = cleaned
    return raw.strip("\r\n")


@dataclass(frozen=True)
class SandboxVerdict:
    """Structured result from one sandboxed Python verification run."""

    passed: bool
    timed_out: bool = False
    reason: str = ""


def _build_runner_source(nonce: str, *, packages_dir: str = "", has_stdin: bool = False) -> str:
    stdin_prelude = (
        """    _stdin_payload = sys.stdin.buffer.read()
    _devnull_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(_devnull_fd, 0)
    os.close(_devnull_fd)
    sys.stdin = open(0, encoding="utf-8", closefd=False)
"""
        if has_stdin
        else ""
    )
    run_call = (
        "_mod.run(InfraError, TestTimeoutError, _stdin_payload)"
        if has_stdin
        else "_mod.run(InfraError, TestTimeoutError)"
    )
    return f"""import importlib.util
import os
import sys
import traceback

_NONCE = {nonce!r}
_PACKAGES_DIR = {packages_dir!r}
_verdict_out = None


class InfraError(Exception):
    pass


class TestTimeoutError(Exception):
    pass


def _emit(tag: str, detail: str = "") -> None:
    clean = detail.replace("\\r", " ").replace("\\n", " ").strip()[:500]
    suffix = f":{{clean}}" if clean else ""
    _verdict_out.write(f"__BR_RESULT__:{{_NONCE}}:{{tag}}{{suffix}}\\n")
    _verdict_out.flush()


if __name__ == "__main__":
    _orig_fd = os.dup(1)
    _verdict_out = os.fdopen(_orig_fd, "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

{stdin_prelude}    if _PACKAGES_DIR and os.path.isdir(_PACKAGES_DIR) and _PACKAGES_DIR not in sys.path:
        sys.path.insert(0, _PACKAGES_DIR)
    _cwd = os.getcwd()
    if _cwd not in sys.path:
        sys.path.insert(0, _cwd)

    _verdict_out.write(f"__BR_START__:{{_NONCE}}\\n")
    _verdict_out.flush()

    try:
        _spec = importlib.util.spec_from_file_location("_br_harness", os.path.join(_cwd, "_br_harness.py"))
        if _spec is None or _spec.loader is None:
            raise InfraError("failed to load _br_harness.py")
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        {run_call}
    except InfraError as exc:
        _emit("INFRA", str(exc))
        os._exit(2)
    except TestTimeoutError as exc:
        _emit("TIMEOUT", str(exc))
        os._exit(1)
    except (AssertionError, Exception, SystemExit) as exc:
        traceback.print_exc(file=sys.stderr)
        _emit("FAIL", f"{{type(exc).__name__}}: {{exc}}")
        os._exit(1)
    else:
        _emit("PASS")
        os._exit(0)
"""


def run_sandboxed_python(
    workspace_files: Mapping[str, str],
    harness_source: str,
    *,
    prefix: str = "code",
    name: str = "code",
    timeout_s: float = 15.0,
    needs_packages: bool = False,
    env_extra: Mapping[str, str] | None = None,
    python_exe: Path | None = None,
    stdin_bytes: bytes | None = None,
) -> SandboxVerdict:
    """Execute `_br_harness.py` inside `sandbox.isolated_python` with nonce-verified status reporting."""
    nonce = secrets.token_hex(12)
    start_marker = f"__BR_START__:{nonce}"
    result_prefix = f"__BR_RESULT__:{nonce}:"
    exe = python_exe or Path(sys.executable)
    packages_dir = ""
    if needs_packages:
        if sys.platform == "darwin":
            sites = sandbox.venv_site_packages(exe)
            packages_dir = str(sites) if sites is not None else ""
        else:
            packages_dir = "/packages"

    with tempfile.TemporaryDirectory(prefix=f"br-{prefix}-") as tmp:
        root = sandbox.ExecutionRoot.create(Path(tmp), prefix=prefix)
        try:
            for rel, content in workspace_files.items():
                dest = root.path_in_workspace(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            (root.workspace / "_br_harness.py").write_text(harness_source, encoding="utf-8")
            (root.workspace / "_br_runner.py").write_text(
                _build_runner_source(nonce, packages_dir=packages_dir, has_stdin=stdin_bytes is not None),
                encoding="utf-8",
            )

            argv = [*sandbox.isolated_python(root, exe, verifier=needs_packages), "-I", "_br_runner.py"]
            env = sandbox.clean_env(root, extra=env_extra)
            res = sandbox.run_managed(
                argv,
                cwd=root.workspace,
                env=env,
                scratch=root.home,
                hard_timeout_s=timeout_s,
                stdin_bytes=stdin_bytes,
                name=name,
            )
            if res.cleanup_status is not CleanupStatus.OK:
                raise ScoringError(f"{name} sandbox cleanup failed ({res.cleanup_status.value})")

            stdout_text = res.stdout_path.read_text(encoding="utf-8", errors="replace") if res.stdout_path.is_file() else ""
            stderr_text = res.stderr_path.read_text(encoding="utf-8", errors="replace") if res.stderr_path.is_file() else ""
            stderr_tail = stderr_text.strip()[-400:]

            started = False
            verdict_line: str | None = None
            for line in stdout_text.splitlines():
                stripped = line.strip()
                if stripped == start_marker:
                    started = True
                elif stripped.startswith(result_prefix):
                    verdict_line = stripped[len(result_prefix) :]

            if not started:
                detail = f": {stderr_tail}" if stderr_tail else ""
                raise ScoringError(f"{name} sandbox failed to start (rc={res.returncode}){detail}")

            if verdict_line is None:
                if res.timed_out:
                    return SandboxVerdict(passed=False, timed_out=True, reason=_HARD_TIMEOUT_REASON)
                return SandboxVerdict(
                    passed=False,
                    timed_out=False,
                    reason=f"{_NO_VERDICT_REASON} (rc={res.returncode})",
                )

            tag, _, detail = verdict_line.partition(":")
            if tag == "PASS" and res.returncode == 0 and not res.timed_out:
                return SandboxVerdict(passed=True, timed_out=False)
            if tag == "INFRA":
                raise ScoringError(f"{name} verifier environment error: {detail or stderr_tail}")
            if tag == "TIMEOUT":
                return SandboxVerdict(passed=False, timed_out=True, reason=detail or "timeout")
            if tag == "FAIL":
                return SandboxVerdict(passed=False, timed_out=False, reason=detail)

            raise ScoringError(f"{name} unexpected verifier verdict {verdict_line!r} (rc={res.returncode})")
        finally:
            root.cleanup()


# -- Upstream-transcribed checks ------------------------------------------------------------
#
# An upstream evaluator (human-eval, CRUXEval, EvalPlus, LiveCodeBench) runs each candidate in a
# forked worker process with its own time limits and a parent-side `p.join(timeout)` budget, and
# scores anything that does not finish inside that budget as a failure. A harness built from
# `FORK_JOIN_SOURCE` reproduces that inside the sandbox, so every limit upstream defines belongs to
# the harness and is scored by upstream's rule; the sandbox's own hard timeout is then purely
# BenchRunner's and `run_upstream_check` reports it as unmeasured (`ScoringError`), never 0.0.

FORK_JOIN_SOURCE = r'''
import os as _br_os
import select as _br_select
import signal as _br_signal
import struct as _br_struct
import sys as _br_sys
import time as _br_time

# Bound before any candidate code runs: a candidate that rebinds `os.write` cannot forge a frame this way.
_br_write = _br_os.write
_br_exit = _br_os._exit


def _br_seal_child():
    """Drop the runner's verdict channel and nonce in a forked worker before untrusted code runs."""
    main = _br_sys.modules.get("__main__")
    out = getattr(main, "_verdict_out", None)
    if out is not None:
        try:
            _br_os.close(out.fileno())
        except Exception:
            pass
    if main is not None and hasattr(main, "_NONCE"):
        main._NONCE = ""


_br_report_fd = None


def _br_report(payload):
    """Deliver `payload` to the parent now, from inside a `_br_fork_join` worker.

    Upstream workers `result.append(...)` before their own cleanup runs; a worker that reports here
    keeps that ordering, so a cleanup that later crashes or hangs cannot take back its verdict.
    """
    view = memoryview(_br_struct.pack(">Q", len(payload)) + payload)
    while view:
        view = view[_br_write(_br_report_fd, view):]


def _br_fork_join(child_fn, budget_s):
    """Run `child_fn()` in a forked worker; upstream's `p.join(budget_s)` then kill.

    The worker delivers bytes by returning them or, earlier, through `_br_report` (then returns None).
    Returns `(payload, overran)`: the first bytes delivered before the deadline, or None when it
    delivered nothing (upstream's empty result list), and whether the budget ran out first.
    """
    global _br_report_fd
    read_fd, write_fd = _br_os.pipe()
    pid = _br_os.fork()
    if pid == 0:
        _br_os.close(read_fd)
        _br_seal_child()
        _br_report_fd = write_fd
        code = 1
        try:
            payload = child_fn()
            if payload is not None:
                _br_report(payload)
            code = 0
        except BaseException:
            pass
        _br_exit(code)
    _br_os.close(write_fd)
    deadline = _br_time.monotonic() + budget_s
    buf = bytearray()
    overran = False
    try:
        while True:
            remaining = deadline - _br_time.monotonic()
            if remaining <= 0:
                overran = True
                break
            ready, _, _ = _br_select.select([read_fd], [], [], remaining)
            if not ready:
                overran = True
                break
            chunk = _br_os.read(read_fd, 1 << 16)
            if not chunk:
                break
            buf += chunk
            if len(buf) >= 8 and len(buf) >= 8 + _br_struct.unpack(">Q", bytes(buf[:8]))[0]:
                break
    finally:
        _br_os.close(read_fd)
        try:
            _br_os.kill(pid, _br_signal.SIGKILL)
        except ProcessLookupError:
            pass
        _br_os.waitpid(pid, 0)
    if len(buf) >= 8:
        size = _br_struct.unpack(">Q", bytes(buf[:8]))[0]
        if len(buf) >= 8 + size:
            return bytes(buf[8 : 8 + size]), False
    return None, overran
'''


# openai/human-eval @ b9453e8f1865df0a0057a1383767caa400acfbcf, human_eval/execution.py (MIT, Copyright (c) OpenAI):
# the helpers `unsafe_execute` runs a program under, transcribed verbatim. CRUXEval's
# evaluation/utils_execute.py is "adapted from OpenAI's release" and identical to it (it spells
# `IOError` as its alias `OSError` and drops two annotations).
HUMAN_EVAL_EXECUTION_SOURCE = r'''
import contextlib
import faulthandler
import io
import os
import platform
import signal
import tempfile
from typing import Dict, Optional


@contextlib.contextmanager
def time_limit(seconds: float):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")

    signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, signal_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    """StringIO that throws an exception when it's read from"""

    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        """Returns True if the IO object can be read."""
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore
    _stream = "stdin"


@contextlib.contextmanager
def chdir(root):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    except BaseException as exc:
        raise exc
    finally:
        os.chdir(cwd)


def reliability_guard(maximum_memory_bytes: Optional[int] = None):
    """
    This disables various destructive functions and prevents the generated code
    from interfering with the test (e.g. fork bomb, killing other processes,
    removing filesystem files, etc.)

    WARNING
    This function is NOT a security sandbox. Untrusted code, including, model-
    generated code, should not be blindly executed outside of one. See the
    Codex paper for more information about OpenAI's code sandbox, and proceed
    with caution.
    """

    if maximum_memory_bytes is not None and platform.uname().system != "Darwin":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins

    builtins.exit = None
    builtins.quit = None

    import os

    os.environ["OMP_NUM_THREADS"] = "1"

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess

    subprocess.Popen = None  # type: ignore

    __builtins__["help"] = None

    import sys

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
'''


def run_upstream_check(
    workspace_files: Mapping[str, str],
    harness_source: str,
    *,
    prefix: str,
    name: str,
    timeout_s: float,
    needs_packages: bool = True,
    stdin_bytes: bytes | None = None,
) -> SandboxVerdict:
    """Run a harness that owns every upstream time limit and reports PASS / FAIL / TIMEOUT itself.

    `timeout_s` is BenchRunner's hard limit on the whole sandbox and must exceed upstream's budget.
    Hitting it, or a harness that dies without reporting, is a harness failure: `ScoringError`.
    """
    verdict = run_sandboxed_python(
        workspace_files,
        harness_source,
        prefix=prefix,
        name=name,
        timeout_s=timeout_s,
        needs_packages=needs_packages,
        stdin_bytes=stdin_bytes,
    )
    if not verdict.passed and (verdict.reason == _HARD_TIMEOUT_REASON or verdict.reason.startswith(_NO_VERDICT_REASON)):
        raise ScoringError(f"{name} harness gave no verdict within BenchRunner's {timeout_s:.0f}s limit ({verdict.reason})")
    return verdict
