"""LIBERO (Lifelong Robot Learning) 40-task Franka Panda manipulation benchmark.

Upstream of record: Lifelong-Robot-Learning/LIBERO @ `8f1084e3132a39270c3a13ebe37270a43ece2a01`
(setup.py version 0.1.0, MIT). Its evaluator, `libero/lifelong/metric.py::evaluate_one_task_success`,
sets a fixed `.pruned_init` state, steps 5 zero actions to settle physics, then counts the episode a
success if the env's `done` (`BDDLBaseDomain.step`: `done = self._check_success()`) ever holds within
`max_steps` (600, `libero/configs/eval/default.yaml`); a task's success rate is over `n_eval` = 20
init states and a suite's is the mean over its 10 tasks.

The policy it evaluates reads four fields (`libero/configs/data/default.yaml`: `obs.modality`, `obs_key_mapping`, `img_h`,
`img_w`): `agentview_rgb` and `eye_in_hand_rgb` at 128x128, `joint_states` and `gripper_states`. `use_ee` is false, so it gets
no hand pose, and it never gets an object's position. A player here gets the same four fields under the same names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.libero import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    MAKE_ENV,
    MAX_TICKS,
    POLICIES,
    band_for_seed,
    case_id_for_seed,
    check_ready,
    resolve_seed,
)
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    rows = [
        (c, records[c.id].output)
        for c in cases
        if c.id in records and isinstance(records[c.id].output, Mapping)
    ]
    if not rows:
        return {}
    all_succ = [float((o.get("upstream") or {}).get("success", o.get("success", 0.0))) for _, o in rows]
    out: dict[str, float] = {"overall_success": sum(all_succ) / len(all_succ)}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        vals = [
            float((o.get("upstream") or {}).get("success", o.get("success", 0.0)))
            for c, o in rows
            if c.payload.get("suite") == suite
        ]
        if vals:
            out[suite] = sum(vals) / len(vals)
    return out


def _meta(seed: int) -> dict[str, Any]:
    task, init_idx = resolve_seed(seed)
    return {
        "suite": task.suite,
        "task_id": task.task_id,
        "task_name": task.name,
        "language": task.language,
        "init_idx": init_idx,
    }


SCORER_NOTE = (
    "Per-episode verdict is upstream's BDDL check_success at any control step (evaluate_one_task_success counts "
    "`done`), on the official init states. A player gets the four fields evaluate feeds a policy (agentview_rgb and "
    "eye_in_hand_rgb at 128x128, joint_states, gripper_states) and no object position, after evaluate's 5 zero-action settling "
    "steps and for its max_steps 600 (120 decisions x action repeat 5). Departures: (1) 1 init state per task on dev (index 0) "
    "and 2 on heldout (1-2) instead of n_eval 20; (2) one OSC_POSE menu/vec action per decision, held for 5 control steps, so "
    "the player sees every fifth step instead of each one, with pictures turned upright; (3) the worker runs whatever `libero` "
    "is installed, not this pinned commit. "
    "overall_success is the mean over cases, equal to the mean of the four suite rates when every task is present."
)


BENCHMARK = episode.episode_benchmark(
    "libero",
    area="Robotics manipulation",
    make_env=MAKE_ENV,
    mission=(
        "Execute language-conditioned tabletop manipulation tasks with a 7-DoF Franka Panda arm "
        "across LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, and LIBERO-10 (Long) using official "
        "initial states and BDDL predicate goal verification."
    ),
    dev=DEV_SEEDS,
    heldout=HELDOUT_SEEDS,
    max_ticks=MAX_TICKS,
    environment_revision="camera-pictures-v1",
    # Each LIBERO simulator + PyTorch worker holds ~2.5 GB RSS; cap concurrent workers to prevent OOM on smaller hosts.
    max_parallel=8,
    execution_mode="external",
    question="Which 7-DoF OSC_POSE command (motion primitive or continuous vec:[...]) advances the LIBERO task?",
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
        repo="Lifelong-Robot-Learning/LIBERO",
        commit="8f1084e3132a39270c3a13ebe37270a43ece2a01",
        dataset_revision="libero_spatial+object+goal+10",
        scorer_symbol="libero/lifelong/metric.py::evaluate_one_task_success",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "check_ready"]
