"""Trial admission. Only the coordinator changes the window, never already-dispatched work."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import math
import os
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from enum import StrEnum
from pathlib import Path
from statistics import median

_CGROUP = Path("/sys/fs/cgroup")
_PROC = Path("/proc")
_MIB = 1 << 20
AUTO_MAX_TRIALS = 64


def auto_max_trials() -> int:
    """Dynamic auto-parallelism ceiling: 64 on <=32-core hosts, scaling up to 128 on larger machines."""
    return max(AUTO_MAX_TRIALS, min(128, available_cpus() * 2))


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


def _groups() -> Iterator[Path]:
    """v2 limits are hierarchical. Also check the mount root in a cgroup namespace."""
    for line in _read(_PROC / "self/cgroup").splitlines():
        if line.startswith("0::/"):
            relative = Path(line[4:].lstrip("/"))
            if ".." not in relative.parts:
                while relative.parts:
                    yield _CGROUP / relative
                    relative = relative.parent
            break
    yield _CGROUP


def available_cpus() -> int:
    count = os.cpu_count() or 1
    with contextlib.suppress(AttributeError, OSError):
        count = min(count, len(os.sched_getaffinity(0)))
    for group in _groups():
        with contextlib.suppress(ValueError, ZeroDivisionError, OverflowError):
            quota, period = map(int, _read(group / "cpu.max").split())
            count = min(count, math.ceil(quota / period))
    return max(1, count)


def _stat(data: str, key: str, default: int = 0) -> int:
    for line in data.splitlines():
        if line.startswith((key + " ", key + "\t")):
            with contextlib.suppress(ValueError, IndexError):
                return int(line.split()[1])
    return default


def _darwin_sysctl_uint(name: bytes) -> int | None:
    """Read an unsigned integer sysctl on macOS via libc (`sysctlbyname`), returning None if unavailable."""
    if sys.platform != "darwin":
        return None
    try:
        lib_name = ctypes.util.find_library("c")
        if not lib_name:
            return None
        libc = ctypes.CDLL(lib_name)
        for ctype in (ctypes.c_uint64, ctypes.c_uint32):
            val = ctype(0)
            size = ctypes.c_size_t(ctypes.sizeof(val))
            if libc.sysctlbyname(name, ctypes.byref(val), ctypes.byref(size), None, 0) == 0 and size.value == ctypes.sizeof(val):
                return int(val.value)
    except OSError:
        return None
    return None


def _self_rss_bytes() -> int:
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, ValueError):
            # macOS ru_maxrss is reported in bytes.
            return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return 0
    return _stat(_read(_PROC / "self/status"), "VmRSS:") * 1024


def _memory() -> Iterator[tuple[int, int]]:
    """(available, total) bytes. Reclaimable page cache isn't a working set."""
    if sys.platform == "darwin":
        total = _darwin_sysctl_uint(b"hw.memsize")
        page_size = _darwin_sysctl_uint(b"hw.pagesize")
        if total and total > 0 and page_size and page_size > 0:
            free_pages = (
                (_darwin_sysctl_uint(b"vm.page_free_count") or 0)
                + (_darwin_sysctl_uint(b"vm.page_speculative_count") or 0)
                + (_darwin_sysctl_uint(b"vm.page_purgeable_count") or 0)
            )
            if free_pages > 0:
                yield min(total, free_pages * page_size), total
        return
    info = _read(_PROC / "meminfo")
    total = _stat(info, "MemTotal:") * 1024
    available = _stat(info, "MemAvailable:", -1)
    if total > 0 and available >= 0:
        yield available * 1024, total
    for group in _groups():
        limits = [_read(group / name) for name in ("memory.high", "memory.max")]
        bounds = [int(value) for value in limits if value.isdecimal()]
        current = _read(group / "memory.current")
        if bounds and current.isdecimal():
            used = max(0, int(current) - _stat(_read(group / "memory.stat"), "inactive_file"))
            yield min(bounds) - used, min(bounds)


def _spare_memory() -> int | None:
    """Keep 10% free at each level, up to a 2 GiB reserve."""
    return min((free - min(total // 10, 2048 * _MIB) for free, total in _memory()), default=None)


def _stalled(resource_name: str) -> float:
    if sys.platform == "darwin":
        if resource_name == "memory":
            # kern.memorystatus_vm_pressure_level: 1=NORMAL, 2=WARN, 4=CRITICAL.
            level = _darwin_sysctl_uint(b"kern.memorystatus_vm_pressure_level")
            return 10.0 if (level is not None and level >= 2) else 0.0
        if resource_name == "cpu":
            with contextlib.suppress(OSError, ZeroDivisionError):
                load1 = os.getloadavg()[0]
                cpus = available_cpus()
                # Treat sustained load > 1.5x CPUs as CPU contention on macOS.
                if load1 > cpus * 1.5:
                    return 30.0
        return 0.0
    # PSI "some" = percentage of time at least one task was stalled, averaged over 10s.
    paths = [next(_groups()) / f"{resource_name}.pressure", _PROC / "pressure" / resource_name]
    for path in paths:
        line = _read(path).partition("\n")[0]
        if line.startswith("some avg10="):
            with contextlib.suppress(ValueError, IndexError):
                return float(line.split()[1].split("=")[1])
    return 0.0


def _vram() -> list[tuple[int, int]]:
    """Dedicated memory, in MiB. Unified-memory devices report N/A and use the RAM signal."""
    cards = []
    for device in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        if not device.parent.name[4:].isdigit():
            continue
        with contextlib.suppress(ValueError):
            total = int(_read(device / "mem_info_vram_total"))
            used = int(_read(device / "mem_info_vram_used"))
            cards.append(((total - used) // _MIB, total // _MIB))
    if Path("/dev/nvidia0").exists():
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            result = subprocess.run(
                ["/usr/bin/nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                env={},
                capture_output=True,
                timeout=0.5,
            )
            for line in result.stdout.splitlines():
                with contextlib.suppress(ValueError):
                    free, total = map(int, line.split(b","))
                    cards.append((free, total))
    return cards


class Host:
    """Best-effort Linux and macOS host telemetry. Unknown sensors contribute no pressure."""

    def __init__(self) -> None:
        self.cpus = available_cpus()
        # A cold simulation can import another copy of this runtime before
        # any completion is available as feedback. Use RSS only for startup.
        rss = _self_rss_bytes()
        spare = _spare_memory()
        self.start = min(self.cpus, 8)
        if rss > 0 and spare is not None:
            self.start = max(1, min(self.start, spare // rss))
        self._initial = _vram()
        self._gpu_at = time.monotonic()
        self._gpu_low = False

    def pressure(self) -> str:
        spare = _spare_memory()
        if (spare is not None and spare < 0) or _stalled("memory") >= 1:
            return "memory"
        if self._initial and time.monotonic() - self._gpu_at >= 2:
            self._gpu_at = time.monotonic()
            # Ignore memory already occupied by unrelated workloads at startup.
            self._gpu_low = any(
                free < initial and free < min(total // 10, 1024)
                for (initial, _), (free, total) in zip(self._initial, _vram(), strict=False)
            )
        if self._gpu_low:
            return "GPU memory"
        if _stalled("cpu") >= 25:
            return "CPU contention"
        return ""


class WindowPhase(StrEnum):
    """Explicit admission-window phase for TrialWindow."""

    FIXED = "fixed"
    PROBING = "probing"
    COOLDOWN = "cooldown"
    BACKPRESSURE = "backpressure"


_VALID_WINDOW_TRANSITIONS: dict[WindowPhase, frozenset[WindowPhase]] = {
    WindowPhase.FIXED: frozenset(),
    WindowPhase.PROBING: frozenset({WindowPhase.COOLDOWN, WindowPhase.BACKPRESSURE}),
    WindowPhase.COOLDOWN: frozenset({WindowPhase.PROBING, WindowPhase.BACKPRESSURE}),
    WindowPhase.BACKPRESSURE: frozenset({WindowPhase.PROBING, WindowPhase.BACKPRESSURE}),
}


class TrialWindow:
    """Probe on a full wave of work. Apply backpressure by draining, never cancelling."""

    def __init__(self, workers: int | None, demand: int, report: Callable[[int, str], None] | None = None):
        self.host = Host() if workers is None and demand > 1 else None
        self.maximum = max(1, min(demand, workers if workers is not None else auto_max_trials()))
        self.limit = self.maximum
        self._phase = WindowPhase.FIXED
        self._report = report
        self._samples: list[tuple[str, float]] = []
        self._samples_by_bench: dict[str, list[float]] = {}
        self._previous_by_bench: dict[str, tuple[float, int]] = {}
        self._probe_after = 0.0
        self._sample_at = 0.0
        if self.host:
            pressure = self.host.pressure()
            self.limit = 1 if pressure else min(self.maximum, self.host.start)
            self._sample_at = time.monotonic() + 0.5
            if pressure:
                self._phase = WindowPhase.BACKPRESSURE
                self._probe_after = self._sample_at
            else:
                self._phase = WindowPhase.PROBING
            if report:
                report(self.limit, pressure or f"{self.host.cpus} CPUs, ceiling {self.maximum}")

    @property
    def phase(self) -> WindowPhase:
        return self._phase

    def _transition(self, new_phase: WindowPhase) -> None:
        if new_phase not in _VALID_WINDOW_TRANSITIONS[self._phase]:
            raise ValueError(f"invalid TrialWindow transition: {self._phase} -> {new_phase}")
        self._phase = new_phase

    def _resize(self, target: int, reason: str) -> None:
        self._samples.clear()
        self._samples_by_bench.clear()
        target = min(self.maximum, max(1, target))
        if target != self.limit:
            self.limit = target
            if self._report:
                self._report(target, reason)

    def completed(
        self,
        active: int,
        name: str,
        seconds: float,
        *,
        healthy: bool,
        saturated: bool = False,
    ) -> None:
        """Called before subtracting the completed trial.

        Preserves accumulated full-wave samples across intermittent `active != self.limit`
        completions in heterogeneous suites so capped or slow benchmarks never stall growth.
        """
        if self._phase is WindowPhase.FIXED or self.host is None:
            return
        now = time.monotonic()
        if now >= self._sample_at:
            self._sample_at = now + 0.5
            if pressure := self.host.pressure():
                self._resize(self.limit // 2, pressure)
                self._previous_by_bench.clear()
                self._probe_after = now + 1
                self._transition(WindowPhase.BACKPRESSURE)
                return
        if now < self._probe_after:
            return
        if self._phase in (WindowPhase.COOLDOWN, WindowPhase.BACKPRESSURE):
            self._transition(WindowPhase.PROBING)
        if not healthy:
            self._samples = [s for s in self._samples if s[0] != name]
            self._samples_by_bench.pop(name, None)
            self._previous_by_bench.pop(name, None)
            return
        if active != self.limit and not (saturated and active >= 1):
            return
        self._samples.append((name, seconds))
        self._samples_by_bench.setdefault(name, []).append(seconds)
        if len(self._samples) < self.limit:
            return
        # Check per-benchmark throughput whenever a benchmark has accumulated enough samples
        # (works for both single-benchmark runs and interleaved heterogeneous portfolios).
        regressed_to: int | None = None
        eff_concurrency = min(active, self.limit) if saturated and active < self.limit else self.limit
        for bname, durations in list(self._samples_by_bench.items()):
            if len(durations) < max(2, self.limit // 2) and len(durations) < self.limit:
                continue
            duration = median(durations)
            if duration < 0.01:
                continue
            rate = eff_concurrency / duration
            prev = self._previous_by_bench.get(bname)
            if prev is not None and prev[1] < eff_concurrency and rate < prev[0] * 0.95:
                regressed_to = prev[1] if regressed_to is None else min(regressed_to, prev[1])
            else:
                self._previous_by_bench[bname] = (rate, eff_concurrency)
        if regressed_to is not None:
            self._previous_by_bench.clear()
            self._resize(regressed_to, "throughput fell")
            self._probe_after = now + 2
            self._transition(WindowPhase.COOLDOWN)
            return
        self._resize(self.limit + max(1, self.limit // 4), "window full")


class TrialLimit:
    """How many of a benchmark's trials may be under way, by what the model's provider says of calls that only the solver makes.

    There is no limit until it refuses one. The solver makes that call again, so its trial goes on, only slower. From then on one
    fewer may be under way than there were, and one more for each trial that ends unrefused: it settles at what the provider takes."""

    def __init__(self) -> None:
        self.most = math.inf
        self.under_way = 0

    def room(self) -> bool:
        return self.under_way < self.most

    def start(self) -> None:
        self.under_way += 1

    def refused(self) -> bool:
        """Whether fewer may be under way now."""
        before, self.most = self.most, max(1, min(self.most, self.under_way - 1))
        return self.most < before

    def ended(self, refused: bool) -> None:
        self.under_way -= 1
        if not refused:
            self.most += 1


class TrialScope:
    """One benchmark's live provider queue. Backfill from other benchmarks when calls queue."""

    def __init__(self, cancel: threading.Event, *, on_unblock: Callable[[], None] | None = None):
        self.cancel = cancel
        self._on_unblock = on_unblock
        self._lock = threading.Lock()
        self._waiting = 0

    @property
    def blocked(self) -> bool:
        with self._lock:
            return self._waiting > 0

    @contextlib.contextmanager
    def waiting(self) -> Iterator[None]:
        with self._lock:
            self._waiting += 1
        try:
            yield
        finally:
            unblocked = False
            with self._lock:
                self._waiting -= 1
                unblocked = self._waiting == 0
            if unblocked and self._on_unblock is not None:
                with contextlib.suppress(Exception):
                    self._on_unblock()
