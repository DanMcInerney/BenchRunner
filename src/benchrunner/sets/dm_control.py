"""DeepMind Control Suite (`dm_control`) 28-task continuous control & locomotion benchmark.

Upstream of record: google-deepmind/dm_control 1.0.28 (`427467827e92dfe05fe0ae3127a1747c68c51caf`,
Apache-2.0; Tassa et al. 2018). Each case is one episode of `suite.load(domain, task,
task_kwargs={"random": seed})` over the `suite.BENCHMARKING` tasks; every task's time limit is
1,000 control steps, and its per-step reward (`dm_control/rl/control.py::Environment.step`, the
task's `get_reward`) lies in [0, 1], so the episode return lies in [0, 1000]. The per-case `score`
is that return / 1000; its mean is the mean episode return / 1000 (summary `mean_return_1000`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .. import episode, score
from ..dataset import Case
from ..envs.dm_control import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    MAX_TICKS,
    POLICIES,
    DMControlEnv,
    band_for_seed,
    case_id_for_seed,
    check_ready,
    resolve_seed,
)
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    rets = [
        float((records[c.id].output.get("upstream") or {}).get("dmc_return_1000", 0.0))
        for c in cases
        if c.id in records and isinstance(records[c.id].output, Mapping)
    ]
    if not rets:
        return {}
    return {
        "mean_return_1000": round(float(np.mean(rets)), 2),
        "median_return_1000": round(float(np.median(rets)), 2),
    }


def _meta(seed: int) -> dict[str, Any]:
    domain, task, _ = resolve_seed(seed)
    return {"domain": domain, "task": task}


SCORER_NOTE = (
    "Per episode, upstream decides everything: suite.load(domain, task, task_kwargs={'random': seed}), 1,000 control "
    "steps, per-step reward from the task; per-case `score` = episode return / 1000 (summary `mean_return_1000` is the "
    "return itself). Departures, by design of this interface: (1) the agent picks one action (menu primitive or "
    "vec:[...]) per 10 control steps (action repeat 10, 100 decisions), the return still sums all 1,000 steps' "
    "rewards; (2) `success` (return >= 800) is a BenchRunner convenience flag, not an upstream measure."
)


BENCHMARK = episode.episode_benchmark(
    "dm_control",
    area="Robotics locomotion & control",
    make_env=DMControlEnv,
    mission=(
        "Maximize cumulative MuJoCo control reward over the 1,000-step DeepMind Control Suite horizon "
        "across all 28 canonical locomotion, balance, and manipulation tasks."
    ),
    dev=DEV_SEEDS,
    heldout=HELDOUT_SEEDS,
    max_ticks=MAX_TICKS,
    question="Which continuous control command (primitive or vec:[...]) maximizes reward on this physical system?",
    policies=POLICIES,
    metric="score",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
    licence="Apache-2.0",
    summary=_summary,
    meta=_meta,
    case_id=case_id_for_seed,
    band=band_for_seed,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo="google-deepmind/dm_control",
        commit="427467827e92dfe05fe0ae3127a1747c68c51caf",
        dataset_revision="dm-control==1.0.28/BENCHMARKING",
        scorer_symbol="dm_control/rl/control.py::Environment.step",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "check_ready"]
