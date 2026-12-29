"""Driving (highway-env) benchmark.

Upstream of record: Farama-Foundation/HighwayEnv v1.12.2 (`a2c7996c50b28cefa9c6b750aad77cf88a5c2c91`).
HighwayEnv defines environments and rewards but no evaluation protocol; the measure it optimises and
its tooling (rl-agents) logs is the undiscounted episode return. The per-case `score` is that return
divided by the layout's normaliser; the summary reports the return itself (`mean_return`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.driving import LAYOUTS, POLICIES, Driving, check_ready
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    outs = [records[c.id].output for c in cases if c.id in records and records[c.id].output]
    if not outs:
        return {}
    ups = [o.get("upstream") or {} for o in outs]
    out = {"crash_free": sum(float(bool(o.get("success", False))) for o in outs) / len(outs)}
    if all("episode_return" in u for u in ups):
        out["mean_return"] = sum(float(u["episode_return"]) for u in ups) / len(ups)
        out["mean_length"] = sum(float(u["episode_length"]) for u in ups) / len(ups)
    return out


SCORER_NOTE = (
    "Upstream decides dynamics, traffic, per-step reward and episode end; per-case score = episode return / layout "
    "normaliser (highway 30, merge 20, roundabout 11, u-turn 10), floored at 0. Departures from upstream's registered "
    "defaults: (1) highway-v0 runs 30 s instead of its default 40 s; (2) the 'crowded' layout is highway-v0 with 3 lanes "
    "and vehicles_density 1.5 (not highway-fast-v0); (3) merge-v0 has no time limit upstream, so its normaliser 20 s "
    "only scales its return; (4) interface: Kinematics/TTC observations are replaced by a text rendering of vehicles "
    "within 80 m and the menu lists only upstream's available actions. The 0.51 floor is the measured local `hold` "
    "baseline, not an upstream number."
)


BENCHMARK = episode.episode_benchmark(
    "driving",
    area="Embodied action",
    make_env=Driving,
    mission="Drive briskly through traffic without crashing until the road segment ends.",
    dev=tuple(range(100, 200)),
    heldout=tuple(range(1000, 1200)),
    max_ticks=35,
    question="Which driving manoeuvre is safest and makes good progress right now?",
    policies=POLICIES,
    metric="score",
    scale=score.Scale(floor=0.51, ceiling=1.0, worst=0.0),
    licence="MIT",
    summary=_summary,
    meta=lambda s: {"layout": LAYOUTS[s % len(LAYOUTS)][0]},
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo="Farama-Foundation/HighwayEnv",
        commit="a2c7996c50b28cefa9c6b750aad77cf88a5c2c91",
        scorer_symbol="highway_env/envs/common/abstract.py::AbstractEnv.step",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "check_ready"]
