"""Meta-World (MT10 / MT50) 50-task Sawyer robotic manipulation benchmark.

Upstream of record: Farama-Foundation/Metaworld v3.1.2 (`b9839f6210b68c38feb2ad92df33f8fd7c38d689`,
MIT), `metaworld/evaluation.py::evaluation`. Upstream evaluates each task's env with
`terminate_on_success` on (`AutoTerminateOnSuccessWrapper`: an episode ends at the first step
with `info["success"] == 1.0`, else at the 500-step `TimeLimit`), counts an episode a success when
`final_info["success"]` is set, and reports `mean_success_rate`, the mean over tasks of each task's
success rate, beside `mean_returns` (RecordEpisodeStatistics returns).

Each case is one episode of `gymnasium.make("Meta-World/MT1", env_name=task, seed=seed)` (goal
sampled by upstream's `RandomTaskSelectWrapper` from the 50 goals `MT1(task, seed)` generates);
its `success` is upstream's episode success. The MT50 / MT10 headline is a per-task macro average,
which the summary computes (`mean_success_rate`, `mt10_mean_success_rate`); on a full split it
equals the plain mean because every task has the same number of episodes.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.metaworld import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    MAX_TICKS,
    MT10_TASKS,
    POLICIES,
    MetaWorldEnv,
    band_for_seed,
    case_id_for_seed,
    check_ready,
    resolve_seed,
    task_family,
)
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`metaworld.evaluation.evaluation` over measured episodes: per-task success rates, macro-averaged."""
    per_task: dict[str, list[float]] = defaultdict(list)
    returns: list[float] = []
    for c in cases:
        out = records[c.id].output if c.id in records else None
        if not isinstance(out, Mapping) or not out.get("upstream"):
            continue
        up = out["upstream"]
        per_task[str(c.payload.get("task") or resolve_seed(int(c.payload["seed"]))[0])].append(float(up["success"]))
        returns.append(float(up["episode_return"]))
    if not per_task:
        return {}
    rates = {task: sum(v) / len(v) for task, v in per_task.items()}
    out: dict[str, float] = {
        "mean_success_rate": sum(rates.values()) / len(rates),
        "mean_returns": sum(returns) / len(returns),
    }
    mt10 = [rate for task, rate in rates.items() if task in MT10_TASKS]
    if mt10:
        out["mt10_mean_success_rate"] = sum(mt10) / len(mt10)
    return out


SCORER_NOTE = (
    "Per episode, upstream decides everything: Meta-World/MT1 env (goal from RandomTaskSelectWrapper), 500-step "
    "TimeLimit, episode ends at the first step with info['success'] (upstream evaluation's terminate_on_success), "
    "success = that flag. The MT50 / MT10 headline, metaworld/evaluation.py::evaluation's per-task macro "
    "`mean_success_rate`, is the summary value (plain mean = macro mean on a full split). Departures: (1) interface: "
    "the agent picks one 4-D action (menu primitive or vec:[dx,dy,dz,grip]) per 5 env steps (action repeat 5, 100 "
    "decisions over the 500-step horizon), not one per step; (2) upstream evaluates 50 episodes per task, here 1 per "
    "task on dev and 2 on heldout, each a separate MT1(task, seed) goal set; (3) only the MT tasks: the ML1/ML10/ML45 "
    "meta-learning protocols (adaptation episodes, held-out test tasks) are not run."
)


def _meta(seed: int) -> dict[str, Any]:
    task_name, _ = resolve_seed(seed)
    return {
        "task": task_name,
        "family": task_family(task_name),
        "is_mt10": task_name in MT10_TASKS,
    }


BENCHMARK = episode.episode_benchmark(
    "metaworld",
    area="Robotics manipulation",
    make_env=MetaWorldEnv,
    mission=(
        "Solve tabletop manipulation tasks with the Sawyer robot arm across the 50-task Meta-World MT50 "
        "(including MT10 core) benchmark in MuJoCo: reaching, pushing, picking, placing, opening doors/drawers/windows, "
        "pressing buttons, turning dials, and peg insertion."
    ),
    dev=DEV_SEEDS,
    heldout=HELDOUT_SEEDS,
    max_ticks=MAX_TICKS,
    question="Which 4-DoF Sawyer command (motion primitive or continuous vec:[dx, dy, dz, grip]) advances the task?",
    policies=POLICIES,
    metric="success",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
    licence="MIT",
    summary=_summary,
    meta=_meta,
    case_id=case_id_for_seed,
    band=band_for_seed,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo="Farama-Foundation/Metaworld",
        commit="b9839f6210b68c38feb2ad92df33f8fd7c38d689",
        dataset_revision="metaworld==3.1.2/MT50",
        scorer_symbol="metaworld/evaluation.py::evaluation",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "check_ready"]
