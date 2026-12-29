"""Gymnasium-Robotics (Fetch 7-DoF arm + Adroit 24-DoF Shadow Hand) manipulation benchmark.

Upstream of record: Farama-Foundation/Gymnasium-Robotics v1.4.2
(`42eae53b2b27321d29090c219ce2f675c596de77`, MIT), which ships the environments but no evaluator.
Each case is one episode of `gymnasium.make(env_id)` reset with the case seed, run to the registered
`max_episode_steps`. Its `success` is the episode-level rule of each family's benchmark: Fetch,
`info["is_success"]` at the final step (`gymnasium_robotics/envs/robot_env.py::BaseRobotEnv.step`);
Adroit, the goal achieved on more than 25 steps (pen: 20), the Adroit authors' `evaluate_success`
(see `benchrunner.envs.gym_robotics`). The headline is the success rate, the plain mean.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.gym_robotics import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    POLICIES,
    GymRoboticsEnv,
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
    out: dict[str, float] = {
        "success_rate": round(sum(all_succ) / len(all_succ), 4),
    }
    for fam in ("fetch", "adroit"):
        fam_vals = [
            float((o.get("upstream") or {}).get("success", o.get("success", 0.0)))
            for c, o in rows
            if c.payload.get("family") == fam
        ]
        if fam_vals:
            out[f"{fam}_success_rate"] = round(sum(fam_vals) / len(fam_vals), 4)
    rets = [float((o.get("upstream") or {}).get("episode_return", 0.0)) for _, o in rows]
    out["mean_return"] = round(sum(rets) / len(rets), 3)
    return out


def _meta(seed: int) -> dict[str, Any]:
    task, _ = resolve_seed(seed)
    return {"env_id": task.env_id, "family": task.family, "horizon": task.horizon}


SCORER_NOTE = (
    "Per episode, upstream decides the dynamics, reward, horizon (registered max_episode_steps: Fetch 50, Adroit 200) "
    "and per-step success flag; episode success = Fetch info['is_success'] at the final step, Adroit goal achieved on "
    "more than 25 steps (pen 20), transcribed from mj_envs evaluate_success (Gymnasium-Robotics has no episode-level "
    "rule for Adroit). Departures: (1) interface: Adroit actions are held for 4 env steps (50 decisions per episode); "
    "Fetch acts every step; actions are menu primitives or vec:[...]; (2) Adroit pen runs Gymnasium-Robotics' "
    "200-step episodes that never terminate, where the original DAPG pen task used 100 steps and ended when the pen "
    "dropped, with the same >20-step rule; (3) Adroit *-v1 dense rewards changed in gymnasium-robotics 1.2.1 without "
    "a version bump (episode return is reported but is not the headline)."
)


BENCHMARK = episode.episode_benchmark(
    "gym_robotics",
    area="Robotics manipulation",
    make_env=GymRoboticsEnv,
    mission=(
        "Control the 7-DoF Fetch manipulator arm or 24-DoF Adroit Shadow dexterous hand in MuJoCo "
        "to reach, push, slide, pick-and-place, open doors, hammer nails, reorient pens, and relocate objects."
    ),
    dev=DEV_SEEDS,
    heldout=HELDOUT_SEEDS,
    max_ticks=50,
    question="Which manipulation command (motion primitive or continuous vec:[...]) advances the robot toward the goal?",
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
        repo="Farama-Foundation/Gymnasium-Robotics",
        commit="42eae53b2b27321d29090c219ce2f675c596de77",
        dataset_revision="gymnasium-robotics==1.4.2",
        scorer_symbol="gymnasium_robotics/envs/robot_env.py::BaseRobotEnv.step",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "check_ready"]
