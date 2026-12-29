"""Hermetic execution primitives for coding, terminal, container, and untrusted-agent benchmarks.

Provides:
- `ExecutionRoot`: uniquely nonced `workspace/`, `home/`, `scratch/` with strict path containment.
- `clean_env`: deny-by-default subprocess environment (never leaks ambient host secrets).
- `run_managed`: session-isolated process execution with file-backed output, hard + progress-content
  idle timeouts, and verified process-group tree-kill.
- `seal_git_repo`: strips forward git refs/tags/remotes/reflogs and prunes unreachable fix commits.
- `ensure_venv`: cross-process cached isolated Python venvs (`uv` or `venv`) with zero host `.venv` pollution.
- `container_labels`, `run_in_container`, & `sweep_containers`: exact-value Docker execution & cleanup.
- `HostLease`: cross-process `flock` guard for shared-resource (`max_parallel=1` / Docker) hazards.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import functools
import hashlib
import os
import platform
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from . import resources
from .types import CleanupStatus, LimitStop

_BASE_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "TERM",
    "JAVA_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


def safe_path(root: Path, rel: str | Path) -> Path:
    """Resolve `rel` strictly inside `root`, rejecting `..`, absolute paths, and symlink escapes."""
    base = root.resolve()
    candidate = Path(rel)
    if candidate.is_absolute():
        raise ValueError(f"absolute path forbidden inside sandbox: {rel!r}")
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"path {rel!r} escapes sandbox root {base}")
    return resolved


@dataclass(frozen=True)
class ExecutionRoot:
    """Isolated per-attempt filesystem layout (`workspace/`, `home/`, `scratch/`)."""

    root: Path
    workspace: Path
    home: Path
    scratch: Path
    nonce: str

    @classmethod
    def create(cls, parent: Path, *, prefix: str = "exec") -> ExecutionRoot:
        nonce = secrets.token_hex(8)
        root = (parent.expanduser().resolve() / f"{prefix}-{nonce}")
        parent.mkdir(parents=True, exist_ok=True)
        root.mkdir(mode=0o700, exist_ok=False)
        workspace = root / "workspace"
        home = root / "home"
        scratch = root / "scratch"
        for sub in (workspace, home, scratch):
            sub.mkdir(mode=0o700, exist_ok=False)
        return cls(root=root, workspace=workspace, home=home, scratch=scratch, nonce=nonce)

    def path_in_workspace(self, rel: str | Path) -> Path:
        return safe_path(self.workspace, rel)

    def snapshot_files(self) -> dict[str, str]:
        """Hash every regular file currently inside `workspace` (skipping `.git/` and streaming digests)."""
        snap: dict[str, str] = {}
        base = self.workspace
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
            cur = Path(dirpath)
            for fname in sorted(filenames):
                path = cur / fname
                if path.is_symlink() or not path.is_file():
                    continue
                rel = path.relative_to(base).as_posix()
                with path.open("rb") as fh:
                    snap[rel] = hashlib.file_digest(fh, "sha256").hexdigest()
        return snap

    def changed_files(self, baseline: Mapping[str, str]) -> dict[str, str]:
        """Return `{relpath: 'added' | 'modified' | 'deleted'}` compared against `baseline`."""
        now = self.snapshot_files()
        changes: dict[str, str] = {}
        for rel, digest in now.items():
            if rel not in baseline:
                changes[rel] = "added"
            elif baseline[rel] != digest:
                changes[rel] = "modified"
        for rel in baseline:
            if rel not in now:
                changes[rel] = "deleted"
        return changes

    def cleanup(self) -> CleanupStatus:
        def _unlock_and_retry(func: Any, path: str, _exc: BaseException) -> None:
            with contextlib.suppress(OSError):
                p = Path(path)
                os.chmod(p.parent, stat.S_IRWXU)
                os.chmod(p, stat.S_IRWXU)
            func(path)

        try:
            if self.root.exists():
                shutil.rmtree(self.root, onexc=_unlock_and_retry)
            return CleanupStatus.OK
        except OSError:
            return CleanupStatus.FAILED


def worker_env() -> dict[str, str]:
    return {key: os.environ[key] for key in _BASE_ENV_KEYS if key in os.environ}


@functools.lru_cache(maxsize=1)
def _bwrap_supports_tmpfs_size() -> bool:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return False
    try:
        res = subprocess.run([bwrap, "--help"], capture_output=True, text=True, timeout=5.0, check=False)
        return "--size" in (res.stdout + res.stderr)
    except OSError:
        return False


def isolation_problem() -> str | None:
    """Return a diagnostic message if this host lacks process/network sandboxing (`bwrap` on Linux, `sandbox-exec` on macOS)."""
    if sys.platform == "darwin":
        if shutil.which("sandbox-exec") or Path("/usr/bin/sandbox-exec").is_file():
            return None
        return "macOS Seatbelt (`/usr/bin/sandbox-exec`) is unavailable on this host"
    if shutil.which("bwrap"):
        return None
    return "untrusted code execution requires Bubblewrap (`bwrap`) on Linux"


_SEATBELT_SENSITIVE_HOME_ENTRIES: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".netrc",
    ".git-credentials",
    ".pypirc",
    ".npmrc",
    ".config/gcloud",
    ".config/gh",
)

_SEATBELT_ALLOWED_MACH_SERVICES: tuple[str, ...] = (
    "com.apple.system.logger",
    "com.apple.system.notification_center",
    "com.apple.system.opendirectoryd.libinfo",
    "com.apple.CoreServices.coreservicesd",
    "com.apple.cfprefsd.daemon",
    "com.apple.cfprefsd.agent",
)


def _seatbelt_escape(path: Path) -> str:
    return str(path.resolve()).replace("\\", "\\\\").replace('"', '\\"')


def _seatbelt_profile(
    rw_paths: Sequence[Path],
    *,
    allow_tmp: bool = True,
    ro_paths: Sequence[Path] = (),
    deny_read_paths: Sequence[Path] = (),
) -> str:
    """Deny all network access, block reads of host credentials/keys, and constrain writes strictly to `rw_paths`."""
    from . import dataset

    allowed_rw: list[Path] = [*( [Path("/tmp"), Path("/private/tmp")] if allow_tmp else [] ), *rw_paths]
    seen_rw: list[str] = []
    for p in allowed_rw:
        esc = _seatbelt_escape(p)
        if esc not in seen_rw:
            seen_rw.append(esc)
    subpaths = " ".join(f'(subpath "{p}")' for p in seen_rw)

    resolved_allowed = [p.resolve() for p in (*allowed_rw, *ro_paths)]
    candidate_denies: list[Path] = [Path.home() / rel for rel in _SEATBELT_SENSITIVE_HOME_ENTRIES]
    with contextlib.suppress(Exception):
        candidate_denies.append(dataset.default_data_dir())
    candidate_denies.extend(deny_read_paths)

    seen_deny: list[str] = []
    for raw_dp in candidate_denies:
        try:
            dp = raw_dp.expanduser().resolve()
        except OSError:
            continue
        # Never block a path that encloses or equals an explicitly granted sandbox directory.
        if any(ap == dp or ap.is_relative_to(dp) for ap in resolved_allowed):
            continue
        esc = str(dp).replace("\\", "\\\\").replace('"', '\\"')
        if esc not in seen_deny:
            seen_deny.append(esc)

    mach_rules = " ".join(f'(global-name "{svc}")' for svc in _SEATBELT_ALLOWED_MACH_SERVICES)
    deny_read_line = (
        f"(deny file-read* {' '.join(f'(subpath \"{p}\")' for p in seen_deny)})\n" if seen_deny else ""
    )
    return (
        "(version 1)\n"
        "(deny default)\n"
        "(allow process*)\n"
        "(allow sysctl-read)\n"
        f"(allow mach-lookup {mach_rules})\n"
        "(allow signal (target self))\n"
        "(allow ipc-posix-shm*)\n"
        "(allow file-read*)\n"
        f"{deny_read_line}"
        "(allow file-ioctl)\n"
        "(deny network*)\n"
        f"(allow file-write* {subpaths} (literal \"/dev/null\") (literal \"/dev/tty\"))\n"
    )


def python_runtime_roots(exe: Path | None = None) -> list[Path]:
    """Collect read-only runtime roots along `exe`'s symlink chain (handles venv, uv, pyenv, Homebrew, Nix)."""
    cur = exe or Path(sys.executable)
    candidates: set[Path] = set()
    if cur == Path(sys.executable):
        candidates.update(
            Path(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix) if p
        )
    walk = cur
    for _ in range(40):
        candidates.add(walk.absolute().parent.parent)
        if not walk.is_symlink():
            break
        walk = walk.parent / os.readlink(walk)
    candidates.add(cur.resolve().parent.parent)
    roots: list[Path] = []
    for cand in sorted(candidates, key=lambda p: len(p.parts)):
        if (
            cand != Path("/")
            and cand.is_dir()
            and not any(cand.is_relative_to(d) for d in ("/usr", "/bin", "/lib", "/lib64"))
            and cand not in roots
        ):
            roots.append(cand)
    return roots


def _runtime_bind_roots(exe: Path) -> list[Path]:
    return python_runtime_roots(exe)


def venv_site_packages(python: Path) -> Path | None:
    """Return the `site-packages` directory for a venv Python interpreter, or `None` if not a venv."""
    venv = python.absolute().parent.parent
    if not (venv / "pyvenv.cfg").is_file():
        return None
    sites = [p for base in (venv / "lib", venv / "lib64") if base.is_dir() for p in base.glob("python*/site-packages")]
    unique = list(dict.fromkeys(p.resolve() for p in sites if p.is_dir()))
    if len(unique) == 1:
        return unique[0]
    return unique[0] if unique else None


def isolate_command(
    argv: Sequence[str],
    *,
    root: ExecutionRoot | None = None,
    rw_paths: Sequence[Path] = (),
    ro_paths: Sequence[Path | tuple[Path, str]] = (),
    env: Mapping[str, str] | None = None,
    chdir: str | Path | None = None,
    workspace_rw: bool = False,
    tmp_mb: int = 512,
    allow_tmp: bool = True,
) -> list[str]:
    """Wrap `argv` in a networkless, filesystem-constrained sandbox (`bwrap` on Linux, Seatbelt `sandbox-exec` on macOS)."""
    from .types import ScoringError

    if sys.platform == "darwin":
        sandbox_exec = shutil.which("sandbox-exec") or ("/usr/bin/sandbox-exec" if Path("/usr/bin/sandbox-exec").is_file() else None)
        if not sandbox_exec:
            raise ScoringError("untrusted execution on macOS requires /usr/bin/sandbox-exec")
        writable: list[Path] = list(rw_paths)
        readable: list[Path] = [item[0] if isinstance(item, tuple) else item for item in ro_paths]
        if root is not None:
            writable.extend([root.scratch, root.home])
            if workspace_rw:
                writable.append(root.workspace)
            else:
                readable.append(root.workspace)
        # When an isolated ExecutionRoot is provided, confine temp writes to root.scratch instead of shared /tmp.
        profile = _seatbelt_profile(writable, allow_tmp=allow_tmp and root is None, ro_paths=readable)
        return [sandbox_exec, "-p", profile, *argv]

    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise ScoringError("untrusted execution requires Bubblewrap (`bwrap`) on Linux")
    cmd: list[str] = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--proc",
        "/proc",
    ]
    if allow_tmp:
        cmd.extend(["--dev", "/dev"])
        if tmp_mb > 0 and _bwrap_supports_tmpfs_size():
            cmd.extend(["--size", str(int(tmp_mb) * 1024 * 1024), "--tmpfs", "/tmp"])
        else:
            cmd.extend(["--tmpfs", "/tmp"])
    else:
        cmd.extend(["--dev-bind", "/dev/null", "/dev/null", "--dev-bind", "/dev/urandom", "/dev/urandom"])
    for sys_path in ("/bin", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache"):
        if Path(sys_path).exists():
            cmd.extend(["--ro-bind", sys_path, sys_path])
    for item in ro_paths:
        if isinstance(item, tuple):
            src, dst = item
            cmd.extend(["--ro-bind", str(src), str(dst)])
        else:
            cmd.extend(["--ro-bind", str(item), str(item)])
    for rw in rw_paths:
        cmd.extend(["--bind", str(rw), str(rw)])
    if root is not None:
        cmd.extend(["--bind" if workspace_rw else "--ro-bind", str(root.workspace), "/workspace"])
    else:
        cmd.extend(["--remount-ro", "/"])
    if env:
        for k, v in env.items():
            cmd.extend(["--setenv", str(k), str(v)])
    target_dir = str(chdir) if chdir is not None else ("/workspace" if root is not None else "/")
    cmd.extend(["--chdir", target_dir, "--", *argv])
    return cmd


def isolated_python(root: ExecutionRoot, python: Path, *, verifier: bool = False) -> list[str]:
    """Minimal read-only Python runtime plus this attempt. No host network or home (Linux `bwrap` or macOS Seatbelt)."""
    from .types import ScoringError

    runtime = python.resolve().parent.parent
    if runtime == Path("/") or not (runtime / "lib").is_dir():
        raise ScoringError("no dedicated Python runtime")
    exe = python.resolve()

    if sys.platform == "darwin":
        return isolate_command(
            [str(exe)],
            root=root,
            workspace_rw=verifier,
        )

    ro_paths: list[Path | tuple[Path, str]] = list(_runtime_bind_roots(python))
    rw_paths: list[Path] = []
    extra_env: dict[str, str] = {}
    if verifier:
        sites = venv_site_packages(python)
        if sites is not None:
            ro_paths.append((sites, "/packages"))
            extra_env["PYTHONPATH"] = "/workspace:/packages"
        elif (python.absolute().parent.parent / "pyvenv.cfg").is_file():
            raise ScoringError("ambiguous pytest environment")
        ro_paths_clean = ro_paths
        # Bind scratch at /scratch inside bwrap (matching existing verifier convention).
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise ScoringError("untrusted Python requires Bubblewrap or a configured isolated verifier")
        cmd = isolate_command(
            [str(exe)],
            root=root,
            ro_paths=ro_paths_clean,
            env=extra_env,
            chdir="/workspace",
            workspace_rw=True,
        )
        # Insert --bind <root.scratch> /scratch right before --chdir.
        idx = cmd.index("--chdir")
        cmd[idx:idx] = ["--bind", str(root.scratch), "/scratch"]
        return cmd

    return isolate_command(
        [str(exe)],
        root=root,
        ro_paths=ro_paths,
        rw_paths=rw_paths,
        chdir="/workspace",
        workspace_rw=False,
    )


@functools.lru_cache(maxsize=4)
def docker_supports_platform(target_platform: str = "linux/amd64") -> str | None:
    """Return `None` if Docker can run `target_platform` containers (native or Rosetta/QEMU), else an actionable reason."""
    if not shutil.which("docker"):
        return "docker CLI is not on PATH"
    try:
        info = resources.docker_cmd("info", "--format", "{{.OSType}}/{{.Architecture}}", timeout_s=15.0)
    except subprocess.TimeoutExpired:
        return "docker daemon timed out during readiness check"
    except OSError as exc:
        return f"docker CLI failed: {exc}"
    if info.returncode != 0:
        return f"docker daemon unreachable: {(info.stderr or info.stdout).strip()[:200]}"

    arch = info.stdout.strip().lower()
    want_arch = target_platform.split("/", 1)[-1].lower()
    if want_arch in ("amd64", "x86_64") and any(tok in arch for tok in ("x86_64", "amd64")):
        return None
    if want_arch in ("arm64", "aarch64") and any(tok in arch for tok in ("aarch64", "arm64")):
        return None
    # Check active buildx builder (without hardcoding "default", which fails on Docker Desktop / OrbStack / Colima).
    try:
        bx = resources.docker_cmd("buildx", "inspect", timeout_s=15.0)
        if bx.returncode == 0 and target_platform.lower() in bx.stdout.lower():
            return None
    except (OSError, subprocess.TimeoutExpired):
        pass
    # Fallback: host architecture check for native linux/amd64.
    if want_arch in ("amd64", "x86_64") and platform.machine().lower() in ("x86_64", "amd64"):
        return None
    return f"Docker daemon ({arch or 'unknown'}) does not advertise {target_platform} execution (enable Rosetta/QEMU binfmt or run on an amd64 host)"


def clean_env(
    root: ExecutionRoot,
    *,
    extra: Mapping[str, str] | None = None,
    allow_docker: bool = False,
) -> dict[str, str]:
    """Build a deny-by-default subprocess environment isolated inside `root`."""
    env: dict[str, str] = {}
    for key in _BASE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    if allow_docker:
        # Preserve host Docker CLI config/socket settings before redirecting HOME so `docker compose` keeps plugins.
        for dkey, dval in resources.docker_host_env().items():
            if dkey != "HOME":
                env.setdefault(dkey, dval)
    env["HOME"] = str(root.home)
    env["TMPDIR"] = str(root.scratch)
    env["TMP"] = str(root.scratch)
    env["TEMP"] = str(root.scratch)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    # Always force UTF-8 after overlays so child CLIs never crash on locale quirks.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def scrub_secrets(text: str, secret_values: Sequence[str]) -> str:
    """Replace any non-empty secret values with `[REDACTED]` before durable logging."""
    out = text
    for secret in secret_values:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    return out


@dataclass(frozen=True)
class ManagedRun:
    """Outcome of a process-group-isolated subprocess run."""

    returncode: int
    timed_out: bool
    limit_stop: LimitStop | None
    cleanup_status: CleanupStatus
    stdout_path: Path
    stderr_path: Path
    seconds: float


def _kill_process_group(pgid: int, proc: subprocess.Popen[bytes], grace_s: float = 2.0) -> CleanupStatus:
    """Terminate an entire POSIX process group and confirm exit before returning."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _pgid_alive(pgid):
            return CleanupStatus.OK
        time.sleep(0.02)
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGKILL)
    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline:
        if proc.poll() is not None and not _pgid_alive(pgid):
            return CleanupStatus.OK
        time.sleep(0.02)
    return CleanupStatus.OK if (proc.poll() is not None and not _pgid_alive(pgid)) else CleanupStatus.FAILED


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _line_observer(stream: BinaryIO, emit: Callable[[bytes], None]) -> Callable[[bool], None]:
    """Tail a separate read handle. Bound work per poll and skip whole oversized events."""
    skipping = False

    def drain(final: bool) -> None:
        nonlocal skipping
        stop = os.fstat(stream.fileno()).st_size
        if not final:
            stop = min(stop, stream.tell() + 256 * 1024)
        while (offset := stream.tell()) < stop:
            line = stream.readline(65537)
            if not line:
                break
            if len(line) > 65536:
                skipping = not line.endswith(b"\n")
                continue
            if not final and not line.endswith(b"\n"):
                stream.seek(offset)
                break
            if not skipping:
                emit(line)
            skipping = False

    return drain


def run_managed(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    scratch: Path,
    hard_timeout_s: float,
    idle_timeout_s: float | None = None,
    stdin_bytes: bytes | None = None,
    name: str = "cmd",
    on_stdout_line: Callable[[bytes], None] | None = None,
) -> ManagedRun:
    """Run in a new session with file-backed logs, deadlines and tree-kill. Optional observers see lines up to 64 KiB."""
    scratch.mkdir(parents=True, exist_ok=True)
    stdout_path = scratch / f"{name}.stdout.log"
    stderr_path = scratch / f"{name}.stderr.log"
    started = time.monotonic()
    hard_deadline = started + hard_timeout_s
    last_growth = started
    last_bytes = 0
    timed_out = False
    limit_stop: LimitStop | None = None
    cleanup = CleanupStatus.OK

    with contextlib.ExitStack() as stack:
        out_fh = stack.enter_context(open(stdout_path, "wb"))
        err_fh = stack.enter_context(open(stderr_path, "wb"))
        observe = _line_observer(stack.enter_context(stdout_path.open("rb")), on_stdout_line) if on_stdout_line is not None else None
        stdin_target: Any = subprocess.DEVNULL
        if stdin_bytes is not None:
            # Back stdin with an unlinked temporary file instead of a 64 KB pipe so large
            # verifier payloads never block before the timeout loop and leave no path on disk.
            in_fh = stack.enter_context(tempfile.TemporaryFile(dir=scratch))
            in_fh.write(stdin_bytes)
            in_fh.flush()
            in_fh.seek(0)
            stdin_target = in_fh
        proc = subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env=dict(env),
            stdin=stdin_target,
            stdout=out_fh,
            stderr=err_fh,
            start_new_session=True,
        )
        pgid = proc.pid

        def reap_on_error() -> None:
            if proc.returncode is None or _pgid_alive(pgid):
                _kill_process_group(pgid, proc)

        stack.callback(reap_on_error)
        atexit.register(reap_on_error)
        stack.callback(atexit.unregister, reap_on_error)
        while True:
            rc = proc.poll()
            if rc is not None:
                # Reap any straggling background grandchildren spawned in the same session.
                if _pgid_alive(pgid):
                    cleanup = _kill_process_group(pgid, proc)
                break
            now = time.monotonic()
            cur_bytes = stdout_path.stat().st_size + stderr_path.stat().st_size
            if cur_bytes > last_bytes:
                last_bytes = cur_bytes
                last_growth = now
            if now >= hard_deadline:
                timed_out = True
                limit_stop = LimitStop(name="hard_timeout", owner="harness", provenance="harness-default", limit_value=hard_timeout_s, observed_value=round(now - started, 2))
                cleanup = _kill_process_group(pgid, proc)
                rc = proc.returncode if proc.returncode is not None else -9
                break
            if idle_timeout_s is not None and (now - last_growth) >= idle_timeout_s:
                timed_out = True
                limit_stop = LimitStop(name="idle_timeout", owner="harness", provenance="harness-default", limit_value=idle_timeout_s, observed_value=round(now - last_growth, 2))
                cleanup = _kill_process_group(pgid, proc)
                rc = proc.returncode if proc.returncode is not None else -9
                break
            if observe is not None:
                observe(False)
            rem = max(0.005, hard_deadline - time.monotonic())
            if idle_timeout_s is not None:
                rem = min(rem, max(0.005, (last_growth + idle_timeout_s) - time.monotonic()))
            wait_step = min(0.05 if (observe is not None or idle_timeout_s is not None) else 0.2, rem)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=wait_step)
        if observe is not None:
            observe(True)

    return ManagedRun(
        returncode=rc,
        timed_out=timed_out,
        limit_stop=limit_stop,
        cleanup_status=cleanup,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        seconds=time.monotonic() - started,
    )


def seal_git_repo(repo_dir: Path, base_commit: str, *, forbidden_commits: Sequence[str] = ()) -> str:
    """Seal a git repository at `base_commit` so future/fix commits, tags, remotes, pseudo-refs, and reflogs are unreachable.

    Returns the verified full HEAD SHA. Raises `RuntimeError` if HEAD mismatches or any
    forbidden commit remains reachable in the git object database.
    """

    def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        git_env = {**worker_env(), "GIT_CONFIG_NOSYSTEM": "1"}
        return subprocess.run(
            ["git", "-C", str(repo_dir), "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", *args],
            env=git_env,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=check,
        )

    _git("checkout", "--detach", "--force", base_commit)
    # Remove all remotes so `git fetch` cannot pull future history.
    for remote in _git("remote").stdout.split():
        _git("remote", "remove", remote)
    # Delete every ref (branches, tags, remote refs) except detached HEAD.
    refs = _git("for-each-ref", "--format=%(refname)").stdout.splitlines()
    for ref in refs:
        if ref.strip():
            _git("update-ref", "-d", ref.strip())
    # Remove pseudo-refs and alternates that can leak future commit SHAs or external object stores.
    git_dir = repo_dir / ".git"
    if git_dir.is_dir():
        for pseudo in ("ORIG_HEAD", "FETCH_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG", "shallow"):
            (git_dir / pseudo).unlink(missing_ok=True)
        (git_dir / "objects" / "info" / "alternates").unlink(missing_ok=True)
    # Expire reflogs and prune unreachable objects (destroying forward fix commits).
    _git("reflog", "expire", "--expire=now", "--expire-unreachable=now", "--all")
    _git("gc", "--prune=now", "--quiet")

    head = _git("rev-parse", "HEAD").stdout.strip()
    expected = _git("rev-parse", f"{base_commit}^{{commit}}").stdout.strip()
    if head != expected:
        raise RuntimeError(f"git frame seal failed: HEAD={head} != expected {expected}")
    for bad in forbidden_commits:
        probe = _git("cat-file", "-e", f"{bad}^{{commit}}", check=False)
        if probe.returncode == 0:
            raise RuntimeError(f"git frame seal leaked forbidden commit {bad!r} in {repo_dir}")
    return head


def ensure_venv(venv_dir: Path, packages: Sequence[str] = (), *, python: str | None = None) -> Path:
    """Create or reuse a cached isolated Python venv with `packages` installed (cross-process safe).

    Builds directly at `target` under a `HostLease` with a sanitized environment so console-script
    shebangs remain valid and host API keys never leak into package build hooks.
    """
    target = venv_dir.expanduser().resolve()
    py_bin = target / "bin" / "python"
    stamp_path = target / ".benchrunner-venv.sha256"
    spec = "\n".join([python or sys.version.split()[0], *sorted(str(p).strip() for p in packages if str(p).strip())])
    want = hashlib.sha256(spec.encode("utf-8")).hexdigest()
    if py_bin.is_file() and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8").strip() == want:
        return py_bin

    lock = target.parent / f".{target.name}.lock"
    with HostLease(lock):
        if py_bin.is_file() and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8").strip() == want:
            return py_bin
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        install_env = worker_env()
        for k in ("HOME", "XDG_CACHE_HOME", "UV_CACHE_DIR", "PIP_CACHE_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"):
            if k in os.environ:
                install_env[k] = os.environ[k]
        try:
            uv = shutil.which("uv")
            pkgs = [str(p).strip() for p in packages if str(p).strip()]
            if uv:
                create_cmd = [uv, "venv", str(target)]
                if python:
                    create_cmd += ["--python", python]
                res = subprocess.run(create_cmd, env=install_env, capture_output=True, text=True, timeout=180.0, check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"uv venv failed ({res.returncode}): {res.stderr.strip()[-400:]}")
                if pkgs:
                    inst = subprocess.run(
                        [uv, "pip", "install", "--python", str(py_bin), *pkgs],
                        env=install_env,
                        capture_output=True,
                        text=True,
                        timeout=600.0,
                        check=False,
                    )
                    if inst.returncode != 0:
                        raise RuntimeError(f"uv pip install {pkgs} failed ({inst.returncode}): {inst.stderr.strip()[-400:]}")
            else:
                res = subprocess.run(
                    [python or sys.executable, "-m", "venv", str(target)],
                    env=install_env,
                    capture_output=True,
                    text=True,
                    timeout=180.0,
                    check=False,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"venv creation failed ({res.returncode}): {res.stderr.strip()[-400:]}")
                if pkgs:
                    inst = subprocess.run(
                        [str(py_bin), "-m", "pip", "install", "-q", *pkgs],
                        env=install_env,
                        capture_output=True,
                        text=True,
                        timeout=600.0,
                        check=False,
                    )
                    if inst.returncode != 0:
                        raise RuntimeError(f"pip install {pkgs} failed ({inst.returncode}): {inst.stderr.strip()[-400:]}")
            stamp_path.write_text(want + "\n", encoding="utf-8")
        except BaseException:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            raise
    return py_bin


def container_labels(run_id: str, coord_id: str, attempt: int, nonce: str) -> dict[str, str]:
    """Canonical exact-value Docker labels for safe attributed container cleanup."""
    return resources.docker_labels(
        nonce=nonce,
        extra={
            "benchrunner.run_id": run_id,
            "benchrunner.coord_id": coord_id,
            "benchrunner.attempt": str(attempt),
        },
    )


def sweep_containers(labels: Mapping[str, str]) -> CleanupStatus:
    """Remove ONLY Docker containers matching EVERY key=value pair in `labels` (never by image ancestor)."""
    if not shutil.which("docker") or not labels:
        return CleanupStatus.OK
    args = ["ps", "-aq"]
    for k, v in labels.items():
        args += ["--filter", f"label={k}={v}"]
    try:
        found = resources.docker_cmd(*args, timeout_s=30.0)
    except (OSError, subprocess.TimeoutExpired):
        return CleanupStatus.FAILED
    if found.returncode != 0:
        return CleanupStatus.FAILED
    ids = [cid.strip() for cid in found.stdout.splitlines() if cid.strip()]
    if not ids:
        return CleanupStatus.OK
    try:
        rm = resources.docker_cmd("rm", "--force", *ids, timeout_s=30.0)
    except (OSError, subprocess.TimeoutExpired):
        return CleanupStatus.FAILED
    return CleanupStatus.OK if rm.returncode == 0 else CleanupStatus.FAILED


def run_in_container(
    image: str,
    argv: Sequence[str],
    *,
    labels: Mapping[str, str],
    scratch: Path,
    mounts: Mapping[Path | str, str] | None = None,
    workdir: str = "/workspace",
    env: Mapping[str, str] | None = None,
    network: str = "none",
    hard_timeout_s: float = 120.0,
    idle_timeout_s: float | None = None,
    name: str = "container",
    platform_arg: str = "",
) -> ManagedRun:
    """Run `argv` inside a labeled, network-isolated Docker container with guaranteed exact-label sweep."""
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("docker CLI not found on PATH")
    if not labels:
        raise ValueError("run_in_container requires non-empty exact-value labels (use container_labels(...))")

    effective_labels = resources.docker_labels(extra=labels)
    cmd: list[str] = [
        docker,
        "run",
        "--rm",
        "--init",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--network={network}",
        "-w",
        workdir,
    ]
    if platform_arg:
        cmd += ["--platform", platform_arg]
    for k, v in effective_labels.items():
        cmd += ["--label", f"{k}={v}"]
    if mounts:
        for host_path, container_path in mounts.items():
            cmd += ["-v", f"{Path(host_path).expanduser().resolve()}:{container_path}"]
    if env:
        for k, v in env.items():
            cmd += ["-e", f"{k}={v}"]
    cmd += [image, *argv]

    host_env = resources.docker_host_env()

    try:
        res = run_managed(
            cmd,
            cwd=scratch,
            env=host_env,
            scratch=scratch,
            hard_timeout_s=hard_timeout_s,
            idle_timeout_s=idle_timeout_s,
            name=name,
        )
    finally:
        swept = sweep_containers(effective_labels)
    cleanup = CleanupStatus.FAILED if (res.cleanup_status is CleanupStatus.FAILED or swept is CleanupStatus.FAILED) else CleanupStatus.OK
    if cleanup is res.cleanup_status:
        return res
    return ManagedRun(
        returncode=res.returncode,
        timed_out=res.timed_out,
        limit_stop=res.limit_stop,
        cleanup_status=cleanup,
        stdout_path=res.stdout_path,
        stderr_path=res.stderr_path,
        seconds=res.seconds,
    )


class HostLease:
    """Cross-process exclusive `flock` lease for `max_parallel=1` or shared-Docker benchmarks."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._fd: int | None = None

    def acquire(self) -> HostLease:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def try_acquire(self, timeout: float = 0.0) -> bool:
        """Attempt to acquire the exclusive flock within `timeout` seconds, returning False if busy."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + max(0.0, float(timeout))
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fd = fd
                    return True
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        os.close(fd)
                        return False
                    time.sleep(min(0.02, remaining))
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> HostLease:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()
