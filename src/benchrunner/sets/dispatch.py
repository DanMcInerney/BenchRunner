"""EURO-NeurIPS 2022 dynamic VRPTW dispatch benchmark.

Upstream of record: ortec/euro-neurips-vrp-2022-quickstart @ `77a1a24e6b30baf3aab8931c020302c3975ca77e`.
Each case is one dynamic day of `VRPEnvironment(seed, instance, epoch_tlim, is_static=False)` on one
ORTEC instance; upstream's per-instance cost is the sum of `final_costs` (driving duration, lower is
better), and the competition's dynamic headline is that cost averaged over instances (summary
`mean_cost`). The per-case metric `vs_greedy_pct` is BenchRunner's normalisation of that cost
against the dispatch-everything policy under the same router.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .. import episode, score
from ..dataset import Case, Source
from ..envs.dispatch import POLICIES, Dispatch, check_ready, prepare
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "77a1a24e6b30baf3aab8931c020302c3975ca77e"
SOURCES = (
    Source(
        file="euro-neurips-vrp-2022-quickstart.zip",
        url=f"https://github.com/ortec/euro-neurips-vrp-2022-quickstart/archive/{COMMIT}.zip",
        sha256="9aa87e172904a1ca12ce6e1f10bd2c0576614043f13b278ebfd6bf36f68d8d0b",
    ),
)


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    ups = [records[c.id].output["upstream"] for c in cases if c.id in records and records[c.id].output and "upstream" in records[c.id].output]
    if not ups:
        return {}
    out = {
        "mean_drive_s": sum(float(u["driving_time"]) for u in ups) / len(ups),
        "vs_greedy_pct": sum(float(u["vs_greedy_pct"]) for u in ups if "vs_greedy_pct" in u) / max(1, sum("vs_greedy_pct" in u for u in ups)),
    }
    if all("cost" in u for u in ups):
        out["mean_cost"] = sum(float(u["cost"]) for u in ups) / len(ups)
    return out


SCORER_NOTE = (
    "BenchRunner computes percentage savings against the local greedy route over a complete day. Upstream decides the "
    "dynamic instance (VRPEnvironment, seed = case index + 1, first 120 sorted ORTEC instances), must-dispatch orders, "
    "route validation and each epoch's driving duration; upstream's per-instance cost (sum of final_costs) is reported "
    "as `cost`, its mean as summary `mean_cost`. Departures: (1) the agent picks one of 10 dispatch cohorts per epoch "
    "and BenchRunner's pyvrp (150 iterations, seed 42) routes them, where competitors wrote their own dispatcher and "
    "router (HGS baseline); (2) epoch_tlim is 3600 s, not the competition's per-epoch limit; (3) `vs_greedy_pct` = "
    "100 x (greedy - cost) / greedy against pyvrp dispatch-everything, -100 when upstream fails the episode on its "
    "time limit (upstream charges 1e9 per remaining epoch); a pyvrp route upstream rejects is a harness failure and "
    "stays unmeasured."
)


def _read(raw):
    rows = prepare(raw.parent)
    dev = [int(r["seed"]) for r in rows if r["split"] == "dev"]
    heldout = [int(r["seed"]) for r in rows if r["split"] == "heldout"]
    by_seed = {int(r["seed"]): r for r in rows}
    return episode.seed_cases(
        dev,
        heldout,
        prefix="inst",
        meta=lambda s: {"instance": by_seed[s]["instance"]},
    )


BENCHMARK = replace(
    episode.episode_benchmark(
        "dispatch",
        area="Markets and operations",
        make_env=Dispatch,
        mission=(
            "Minimize total daily vehicle driving time across hourly VRPTW dispatch epochs. "
            "Deferring loose orders can let vehicles consolidate future arrivals, but deferring "
            "too many causes tight-window crunches in later epochs."
        ),
        dev=tuple(range(60)),
        heldout=tuple(range(60, 120)),
        max_ticks=15,
        question="Which cohort of open orders should be dispatched in this epoch?",
        policies=POLICIES,
        metric="vs_greedy_pct",
        scale=score.Scale(
            floor=-1.0, ceiling=10.0, worst=-100.0, domain=(float("-inf"), 100.0), higher_is_better=True, exact_ceiling=False
        ),
        sources=SOURCES,
        licence="MIT",
        summary=_summary,
        scorer_note=SCORER_NOTE,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_CALLED,
            repo="ortec/euro-neurips-vrp-2022-quickstart",
            commit=COMMIT,
            dataset_revision=COMMIT,
            scorer_symbol="environment.py::VRPEnvironment.step",
        ),
        check_ready=check_ready,
    ),
    read=_read,
)

__all__ = ["BENCHMARK", "check_ready"]
