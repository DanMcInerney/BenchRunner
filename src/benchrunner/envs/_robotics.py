"""Shared continuous-control utilities for robotics `EPISODE` benchmarks.

Provides strict continuous vector + discrete motion-primitive action parsing, bounded
synergy menus for high-DoF manipulators/humanoids, deterministic observation formatting,
and portable optional-dependency probes.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..types import Choice


def has_module(name: str) -> bool:
    """Return True when Python module `name` is discoverable without importing it."""
    if name in sys.modules and sys.modules[name] is None:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def clean_float(val: float, digits: int = 4) -> float:
    """Round `val` deterministically, normalizing `-0.0` to `0.0` for cross-process parity."""
    v = round(float(val), digits)
    return 0.0 if abs(v) < 1e-12 else v


def clean_vec(arr: Any, digits: int = 4) -> list[float]:
    """Convert any array-like into a deterministic list of rounded finite floats."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    return [clean_float(float(x), digits) for x in flat]


def fmt_vec(arr: Any, *, max_items: int = 10, digits: int = 3) -> str:
    """Compact deterministic string summary of a numeric vector."""
    vals = clean_vec(arr, digits=digits)
    if len(vals) <= max_items:
        return "[" + ", ".join(f"{v:.{digits}f}" for v in vals) + "]"
    head = ", ".join(f"{v:.{digits}f}" for v in vals[:max_items])
    return f"[{head}, ... ({len(vals)} dims)]"


def make_axis_menu(
    low: Sequence[float] | np.ndarray,
    high: Sequence[float] | np.ndarray,
    *,
    axis_names: Sequence[str] | None = None,
    step_scale: float = 0.6,
) -> tuple[tuple[Choice, ...], dict[str, np.ndarray]]:
    """Build a canonical finite motion-primitive menu plus exact numpy action table.

    - Always includes `hold` (exact zero action clipped into `[low, high]`).
    - For `dim <= 8`: emits `+{axis}` and `-{axis}` along every actuator dimension.
    - For `dim > 8` (dexterous hands / humanoids): emits bounded synergy primitives across
      4 actuator groups plus global patterns so menu width stays `<= 13` while `vec:[...]`
      accepts arbitrary full-dimensional continuous vectors.
    """
    lo = np.asarray(low, dtype=np.float64).ravel()
    hi = np.asarray(high, dtype=np.float64).ravel()
    dim = lo.size
    zero = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
    choices: list[Choice] = [Choice(id="hold", text="Hold current pose / zero command")]
    table: dict[str, np.ndarray] = {"hold": zero}

    if dim <= 8:
        names = list(axis_names) if (axis_names is not None and len(axis_names) == dim) else [f"a{i}" for i in range(dim)]
        for i, name in enumerate(names):
            span_hi = float(hi[i]) * step_scale if math.isfinite(float(hi[i])) else step_scale
            span_lo = float(lo[i]) * step_scale if math.isfinite(float(lo[i])) else -step_scale
            pos = zero.copy()
            pos[i] = float(np.clip(span_hi if abs(span_hi) > 1e-6 else step_scale, lo[i], hi[i]))
            neg = zero.copy()
            neg[i] = float(np.clip(span_lo if abs(span_lo) > 1e-6 else -step_scale, lo[i], hi[i]))
            choices.append(Choice(id=f"{name}+", text=f"Positive command on {name} ({pos[i]:+.2f})"))
            table[f"{name}+"] = pos
            choices.append(Choice(id=f"{name}-", text=f"Negative command on {name} ({neg[i]:+.2f})"))
            table[f"{name}-"] = neg
    else:
        n_groups = 4
        edges = np.linspace(0, dim, n_groups + 1, dtype=int)
        for g in range(n_groups):
            s, e = int(edges[g]), int(edges[g + 1])
            if s >= e:
                continue
            pos = zero.copy()
            pos[s:e] = np.clip(hi[s:e] * step_scale, lo[s:e], hi[s:e])
            neg = zero.copy()
            neg[s:e] = np.clip(lo[s:e] * step_scale, lo[s:e], hi[s:e])
            choices.append(Choice(id=f"grp{g}+", text=f"Actuate joints [{s}:{e}] positive"))
            table[f"grp{g}+"] = pos
            choices.append(Choice(id=f"grp{g}-", text=f"Actuate joints [{s}:{e}] negative"))
            table[f"grp{g}-"] = neg
        all_pos = np.clip(hi * (step_scale * 0.5), lo, hi)
        all_neg = np.clip(lo * (step_scale * 0.5), lo, hi)
        choices.append(Choice(id="all+", text="Uniform positive actuator synergy"))
        table["all+"] = all_pos
        choices.append(Choice(id="all-", text="Uniform negative actuator synergy"))
        table["all-"] = all_neg

    return tuple(choices), table


def parse_action(
    choice: str,
    primitives: Mapping[str, np.ndarray],
    low: np.ndarray,
    high: np.ndarray,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Resolve a discrete menu ID or JSON continuous vector (`vec:[...]` / `[...]`) with strict validation."""
    if not isinstance(choice, str):
        raise ValueError(f"action choice must be a string, got {type(choice).__name__}")
    raw = choice.strip()
    if raw in primitives:
        return np.asarray(primitives[raw], dtype=dtype).copy()
    vec_str = raw[4:].strip() if raw.startswith("vec:") else raw
    if vec_str.startswith("[") and vec_str.endswith("]"):
        try:
            parsed = json.loads(vec_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed continuous action vector {choice!r}: {exc}") from exc
        if not isinstance(parsed, list) or len(parsed) != int(low.size):
            raise ValueError(f"expected continuous action vector of length {int(low.size)}, got {choice!r}")
        vals: list[float] = []
        for idx, item in enumerate(parsed):
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise ValueError(f"action index {idx} must be a finite number, got {item!r}")
            fv = float(item)
            if not math.isfinite(fv):
                raise ValueError(f"action index {idx} is non-finite: {fv!r}")
            if fv < float(low[idx]) - 1e-5 or fv > float(high[idx]) + 1e-5:
                raise ValueError(
                    f"action index {idx} value {fv} outside bounds [{float(low[idx])}, {float(high[idx])}]"
                )
            vals.append(float(np.clip(fv, float(low[idx]), float(high[idx]))))
        return np.asarray(vals, dtype=dtype)
    raise ValueError(f"unknown choice {choice!r}; legal menu: {sorted(primitives)} or 'vec:[...]' (dim={int(low.size)})")


def hold_policy(_env: Any, _obs: Any) -> str:
    """Zero-action / do-nothing reference policy verifying zero-free-lunch behavior."""
    return "hold"


__all__ = [
    "clean_float",
    "clean_vec",
    "fmt_vec",
    "has_module",
    "hold_policy",
    "make_axis_menu",
    "parse_action",
]
