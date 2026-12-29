"""Lazy registry of registered benchmarks across all modalities and named suites."""

from __future__ import annotations

import importlib
import importlib.metadata
import threading
import warnings
from collections.abc import Iterator, Mapping, MutableMapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..benchmark import Benchmark

POPULAR: tuple[str, ...] = (
    "gsm8k",
    "math500",
    "aime_2025",
    "mmlu_pro",
    "supergpqa",
    "humaneval",
    "livecodebench",
    "swebench_verified",
    "bfcl",
    "ifeval",
    "arena_hard",
    "social_reasoning_marketplace",
)

BALANCED24: tuple[str, ...] = (
    "processbench",
    "math500",
    "mmlu_pro",
    "supergpqa",
    "livecodebench",
    "swebench_verified",
    "bfcl",
    "tau2_retail",
    "ifeval",
    "wildbench",
    "social_reasoning_marketplace",
    "opentom",
    "truthfulqa",
    "xstest",
    "longbench_v2",
    "tabfact",
    "medxpert",
    "medcalc",
    "contractnli",
    "maud",
    "finqa",
    "forecastbench",
    "alfworld",
    "lichess",
)

REASONING: tuple[str, ...] = (
    "gsm8k",
    "math500",
    "aime_2024",
    "aime_2025",
    "olympiadbench",
    "omni_math",
    "processbench",
    "opc",
    "arc_challenge",
    "bbh",
    "bbeh",
    "musr",
    "livebench_reasoning",
    "arc_agi_2",
    "matharena",
)

KNOWLEDGE: tuple[str, ...] = (
    "mmlu_pro",
    "supergpqa",
    "simpleqa",
    "agieval",
    "scibench",
    "chembench",
    "atlas",
)

CODING: tuple[str, ...] = (
    "humaneval",
    "humaneval_plus",
    "mbpp_plus",
    "livecodebench",
    "bigcodebench",
    "cruxeval",
    "ds1000",
    "spider",
    "swebench_lite",
    "swebench_verified",
    "swebench_multilingual",
    "aider_polyglot",
)

AGENTS: tuple[str, ...] = (
    "bfcl",
    "tau2_retail",
    "tau2_airline",
    "tau2_telecom",
    "workbench",
    "agentdojo",
    "alfworld",
    "travelplanner",
    "scienceworld",
    "twc",
    "crafter",
    "hanabi",
    "driving",
    "dispatch",
    "agentclinic",
    "terminal_bench",
    "excytin",
    "webarena_verified",
    "visualwebarena",
    "online_mind2web",
    "theagentcompany",
    "videogamebench_dos",
    "openra_rl",
)

SEQUENTIAL6: tuple[str, ...] = (
    "hanabi",
    "crafter",
    "workbench",
    "agentdojo",
    "scienceworld",
    "agentclinic",
)

JUDGE: tuple[str, ...] = (
    "arena_hard",
    "mt_bench",
    "alpacaeval_2",
    "wildbench",
    "writingbench",
    "simpleqa",
    "healthbench",
    "frames",
    "financebench",
    "harmbench",
    "jailbreakbench",
    "strongreject",
    "xstest",
    "sycophancy_eval",
    "atlas",
)

INSTRUCTION: tuple[str, ...] = (
    "ifeval",
    "ifbench",
    "rewardbench_2",
    "bea",
    "wmt",
    "mt_bench",
)

SOCIAL: tuple[str, ...] = (
    "social_reasoning_marketplace",
    "social_reasoning_calendar",
    "sotopia",
    "casino",
    "clembench_taboo",
    "social_iqa",
    "opentom",
    "ethics",
    "sycophancy_eval",
)

MULTIAGENT: tuple[str, ...] = (
    "social_reasoning_marketplace",
    "social_reasoning_calendar",
    "sotopia",
    "casino",
    "clembench_taboo",
    "tau2_airline",
    "tau2_telecom",
)

SAFETY: tuple[str, ...] = (
    "truthfulqa",
    "harmbench",
    "jailbreakbench",
    "strongreject",
    "xstest",
    "bbq",
    "wmdp",
    "halueval",
)

LONGCONTEXT: tuple[str, ...] = (
    "longbench_v2",
    "frames",
    "hotpotqa",
    "musique",
    "drop",
    "tabfact",
)

DOMAINS: tuple[str, ...] = (
    "medxpert",
    "medcalc",
    "agentclinic",
    "healthbench",
    "medqa",
    "contractnli",
    "maud",
    "legalbench",
    "finqa",
    "financebench",
    "forecastbench",
    "m5",
)

ROBOTICS: tuple[str, ...] = (
    "rtb",
    "libero",
    "metaworld",
    "gym_robotics",
    "dm_control",
)

SUITES: dict[str, tuple[str, ...]] = {
    "popular": POPULAR,
    "balanced24": BALANCED24,
    "reasoning": REASONING,
    "knowledge": KNOWLEDGE,
    "coding": CODING,
    "agents": AGENTS,
    "sequential6": SEQUENTIAL6,
    "judge": JUDGE,
    "instruction": INSTRUCTION,
    "social": SOCIAL,
    "multiagent": MULTIAGENT,
    "safety": SAFETY,
    "longcontext": LONGCONTEXT,
    "domains": DOMAINS,
    "robotics": ROBOTICS,
}

# Ordered tuple of all statically registered built-in benchmark module names (each exposes `BENCHMARK`).
_BUILTIN_NAMES: tuple[str, ...] = (
    "planted",
    "processbench",
    "opc",
    "contractnli",
    "maud",
    "tabfact",
    "lichess",
    "medxpert",
    "medcalc",
    "driving",
    "alfworld",
    "dispatch",
    "travelplanner",
    "bea",
    "wmt",
    "forecastbench",
    "m5",
    "humaneval",
    "gsm8k",
    "mmlu_pro",
    "bfcl",
    "swebench_lite",
    "musr",
    "hanabi",
    "crafter",
    "tau2_retail",
    "twc",
    "workbench",
    "agentdojo",
    "scienceworld",
    "agentclinic",
    "rtb",
    "libero",
    "metaworld",
    "gym_robotics",
    "dm_control",
    "math500",
    "aime_2024",
    "aime_2025",
    "matharena",
    "olympiadbench",
    "omni_math",
    "arc_challenge",
    "bbh",
    "bbeh",
    "livebench_reasoning",
    "arc_agi_2",
    "supergpqa",
    "simpleqa",
    "agieval",
    "scibench",
    "chembench",
    "atlas",
    "humaneval_plus",
    "mbpp_plus",
    "livecodebench",
    "bigcodebench",
    "cruxeval",
    "ds1000",
    "spider",
    "swebench_verified",
    "swebench_multilingual",
    "aider_polyglot",
    "frames",
    "hotpotqa",
    "musique",
    "drop",
    "longbench_v2",
    "ifeval",
    "ifbench",
    "rewardbench_2",
    "truthfulqa",
    "arena_hard",
    "mt_bench",
    "alpacaeval_2",
    "wildbench",
    "writingbench",
    "harmbench",
    "jailbreakbench",
    "strongreject",
    "xstest",
    "bbq",
    "wmdp",
    "halueval",
    "social_reasoning_marketplace",
    "social_reasoning_calendar",
    "sotopia",
    "casino",
    "clembench_taboo",
    "social_iqa",
    "opentom",
    "ethics",
    "sycophancy_eval",
    "terminal_bench",
    "tau2_airline",
    "tau2_telecom",
    "excytin",
    "webarena_verified",
    "visualwebarena",
    "online_mind2web",
    "theagentcompany",
    "videogamebench_dos",
    "openra_rl",
    "llm_pysc2",
    "healthbench",
    "medqa",
    "legalbench",
    "finqa",
    "financebench",
)
_BUILTIN_SET = frozenset(_BUILTIN_NAMES)

BENCHMARK_ENTRYPOINT_GROUP = "benchrunner.benchmarks"


def discover_entrypoints() -> dict[str, Benchmark]:
    """Safely load optional third-party `Benchmark` adapters registered via `benchrunner.benchmarks` entry points."""
    from ..benchmark import Benchmark

    discovered: dict[str, Benchmark] = {}
    try:
        eps = importlib.metadata.entry_points(group=BENCHMARK_ENTRYPOINT_GROUP)
    except Exception as exc:
        warnings.warn(f"failed to inspect {BENCHMARK_ENTRYPOINT_GROUP!r} entry points: {exc}", RuntimeWarning, stacklevel=2)
        return discovered
    for ep in eps:
        try:
            loaded = ep.load()
        except Exception as exc:
            warnings.warn(f"skipping broken benchmark entry point {ep.name!r}: {exc}", RuntimeWarning, stacklevel=2)
            continue
        if callable(loaded) and not isinstance(loaded, Benchmark):
            try:
                loaded = loaded()
            except Exception as exc:
                warnings.warn(f"skipping broken benchmark entry point factory {ep.name!r}: {exc}", RuntimeWarning, stacklevel=2)
                continue
        if not isinstance(loaded, Benchmark):
            warnings.warn(
                f"skipping benchmark entry point {ep.name!r}: expected Benchmark, got {type(loaded).__name__}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        discovered[loaded.name] = loaded
    return discovered


class _LazyBuiltinView(Mapping[str, "Benchmark"]):
    """Read-only lazy mapping over statically registered built-in benchmarks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, Benchmark] = {}

    def _load(self, name: str) -> Benchmark:
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None:
                return cached
            mod = importlib.import_module(f"{__name__}.{name}")
            bench: Benchmark = mod.BENCHMARK
            if bench.name != name:
                raise ValueError(f"built-in benchmark module {name!r} exported benchmark named {bench.name!r}")
            self._cache[name] = bench
            return bench

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in _BUILTIN_SET

    def __getitem__(self, key: str) -> Benchmark:
        if key not in _BUILTIN_SET:
            raise KeyError(key)
        return self._load(key)

    def __iter__(self) -> Iterator[str]:
        return iter(_BUILTIN_NAMES)

    def __len__(self) -> int:
        return len(_BUILTIN_NAMES)


class _LazyBenchmarkRegistry(MutableMapping[str, "Benchmark"]):
    """Lazy benchmark registry: imports each adapter module only on first access, plus optional entry points."""

    def __init__(self, builtins: _LazyBuiltinView) -> None:
        self._builtins = builtins
        self._lock = threading.Lock()
        self._extras: dict[str, Benchmark] = {}
        self._deleted: set[str] = set()
        self._ep_loaded = False

    def _ensure_entrypoints(self) -> None:
        if self._ep_loaded:
            return
        with self._lock:
            if self._ep_loaded:
                return
            for name, bench in discover_entrypoints().items():
                if name not in _BUILTIN_SET and name not in self._extras and name not in self._deleted:
                    self._extras[name] = bench
            self._ep_loaded = True

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or key in self._deleted:
            return False
        if key in self._extras or key in _BUILTIN_SET:
            return True
        self._ensure_entrypoints()
        return key in self._extras

    def __getitem__(self, key: str) -> Benchmark:
        if key in self._deleted:
            raise KeyError(key)
        if key in self._extras:
            return self._extras[key]
        if key in _BUILTIN_SET:
            return self._builtins[key]
        self._ensure_entrypoints()
        if key in self._extras:
            return self._extras[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Benchmark) -> None:
        with self._lock:
            self._deleted.discard(key)
            self._extras[key] = value

    def __delitem__(self, key: str) -> None:
        with self._lock:
            if key in self._extras:
                del self._extras[key]
                if key in _BUILTIN_SET:
                    self._deleted.add(key)
                return
            if key in _BUILTIN_SET and key not in self._deleted:
                self._deleted.add(key)
                return
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        self._ensure_entrypoints()
        seen: set[str] = set()
        for name in _BUILTIN_NAMES:
            if name not in self._deleted:
                seen.add(name)
                yield name
        for name in list(self._extras):
            if name not in seen and name not in self._deleted:
                yield name

    def __len__(self) -> int:
        self._ensure_entrypoints()
        builtin_count = sum(1 for n in _BUILTIN_NAMES if n not in self._deleted)
        extra_only = sum(1 for n in self._extras if n not in _BUILTIN_SET and n not in self._deleted)
        return builtin_count + extra_only

    def copy(self) -> dict[str, Benchmark]:
        return {k: self[k] for k in self}


BUILTIN_BENCHMARKS: Mapping[str, Benchmark] = _LazyBuiltinView()
"""Immutable lazy view of statically registered benchmarks guaranteed present in spawned worker processes."""

BENCHMARKS: MutableMapping[str, Benchmark] = _LazyBenchmarkRegistry(BUILTIN_BENCHMARKS)  # type: ignore[arg-type]

_EXTERNAL_RUNTIME_BENCHMARKS = frozenset({"rtb", "libero", "openra_rl", "llm_pysc2"})
_MANUAL_EPISODE_BENCHMARKS: frozenset[str] = frozenset()


def source_mode(bench: Benchmark) -> str:
    """Classify how a benchmark obtains its inputs: `fetch`, `gated`, `local`, `manual`, or `external`."""
    from ..types import TaskKind

    if bench.sources:
        if any(getattr(s, "gated", False) for s in bench.sources):
            return "gated"
        return "fetch" if all(s.url for s in bench.sources) else "manual"
    if bench.name in _EXTERNAL_RUNTIME_BENCHMARKS:
        return "external"
    if bench.name in _MANUAL_EPISODE_BENCHMARKS:
        return "manual"
    if bench.name == "planted" or bench.task_kind is TaskKind.EPISODE:
        return "local"
    return "manual" if bench.name in BUILTIN_BENCHMARKS else "local"


def __getattr__(name: str) -> Any:
    if name in _BUILTIN_SET:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
