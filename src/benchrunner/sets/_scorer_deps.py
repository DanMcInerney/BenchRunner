"""Libraries an upstream scorer imports, kept out of the core install (`uv sync --extra scorers`).

An adapter that reproduces an upstream evaluator needs the same tokenizer, language detector or
symbolic-math parser upstream uses: a home-grown stand-in gives different verdicts on real responses.
A missing library therefore stops the run instead of degrading to an approximation.
"""

from __future__ import annotations

import importlib
from types import ModuleType

from ..types import Misconfigured


def scorer_module(name: str, *, benchmark: str, package: str = "") -> ModuleType:
    """Import `name` for `benchmark`'s upstream scorer, raising `Misconfigured` when it is not installed."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        wanted = package or name.split(".")[0]
        raise Misconfigured(
            f"{benchmark}: the upstream scorer needs `{wanted}`, which is not installed; run `uv sync --extra scorers`"
        ) from exc


def require_scorer_modules(benchmark: str, *names: str) -> None:
    """Plan-time readiness probe (`Benchmark.check_ready`) for the scorer libraries a benchmark grades with."""
    for name in names:
        scorer_module(name, benchmark=benchmark)
