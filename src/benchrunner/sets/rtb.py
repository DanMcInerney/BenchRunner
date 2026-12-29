"""RoboTaskBench standard suite, scored by the upstream Episode.result referee."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import dataset, episode, score
from ..dataset import Case
from ..envs import rtb
from ..runner import Record
from ..types import Misconfigured, ProvenanceClass, UpstreamPin

UPSTREAM_COMMIT = rtb.COMMIT


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    rows = []
    for case in cases:
        if case.id in records and isinstance(output := records[case.id].output, Mapping):
            metrics = output.get("upstream") or output
            if metrics.get("score") is not None:
                rows.append((case, metrics))
    if not rows:
        return {}
    out = {"mean_score": fmean(m["score"] for _, m in rows)}
    for key, label in (("success", "pass_rate"), ("disqualified", "disq_rate"), ("model_refused", "model_refused_rate")):
        if all(m.get(key) is not None for _, m in rows):
            out[label] = fmean(m[key] for _, m in rows)
    for domain in rtb.DOMAINS:
        scores = [m["score"] for case, m in rows if case.payload.get("domain") == domain]
        if scores:
            out[f"dom_{domain}"] = fmean(scores)
    return out


def _meta(seed: int) -> dict[str, Any]:
    task, rtb_seed = rtb.resolve_seed(seed)
    return {
        "task_id": task.id,
        "domain": task.domain,
        "sensor_tier": task.sensor_tier,
        "world": task.world,
        "robots": list(task.robots),
        "rtb_seed": rtb_seed,
    }


def check_ready() -> None:
    rtb.check_ready()
    directory = dataset.default_data_dir() / "rtb"
    if (directory / dataset.ITEMS).is_file():
        expected = {case.id: case for case, _ in _EPISODE.read(directory / "raw")}
        stored = dataset.cases(directory, split=None)
        if len(stored) != len(expected) or {case.id: case for case in stored} != expected:
            raise Misconfigured("Stale RTB cases. Run benchrunner ingest rtb before running this suite")


SCORER_NOTE = (
    "RTB plays and judges each trial itself with `rtb play`, as its leaderboard does: real clock, original deadlines, the robots' "
    "own software and network interfaces, and the solver sealed in its own container (one copy for each robot of a team). "
    "BenchRunner only hands RTB the trials and takes each score from RTB's record. It never touches the robot, and nothing but "
    "the robot's interface reaches the solver. A trial that RTB's own machinery spoiled is played again, and one still void is unmeasured. "
    "The referee awards up to 5% for time saved on verified finishes. "
    "Seed 0 is dev, 1 is heldout. RTB reports mean score by entry and robot. BenchRunner pools cases overall and by domain."
)


_EPISODE = episode.episode_benchmark(
    "rtb",
    area="Robotics real-time systems",
    make_env=rtb.MAKE_ENV,
    mission=(
        "Complete all 40 multi-embodiment RoboTaskBench standard tasks across 7 domains "
        "(dexterity, mobile manipulation, vehicles, legged, aerial, multi-robot teams, and dynamic manipulation), "
        "13 robot models, 16 worlds and sensor tiers S0-S6 with calibrated physics."
    ),
    dev=rtb.DEV_SEEDS,
    heldout=rtb.HELDOUT_SEEDS,
    max_ticks=1,
    question="Which container should control the robot for this whole trial?",
    policies=rtb.POLICIES,
    metric="score",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
    licence="MIT",
    summary=_summary,
    meta=_meta,
    case_id=rtb.case_id_for_seed,
    band=rtb.band_for_seed,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo="DanMcInerney/robotaskbench",
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=f"standard:{UPSTREAM_COMMIT}",
        scorer_symbol="rtb/core/episode.py::Episode.result",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
    environment_revision="sealed-container-v1",
    execution_mode="inproc",
)


def _read(raw: Path) -> Iterable[tuple[Case, Any]]:
    # Keep offline ingestion available, but never publish if the selected checkout disagrees.
    if os.environ.get("RTB_REPO"):
        rtb.check_ready()
    return _EPISODE.read(raw)


BENCHMARK = replace(_EPISODE, read=_read, grading_revision=UPSTREAM_COMMIT, own_queue=True)

__all__ = ["BENCHMARK", "check_ready"]
