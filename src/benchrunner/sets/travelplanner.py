"""TravelPlanner sole-planning benchmark, graded by upstream's `evaluation/eval.py` (see `envs/travelplanner.py`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .. import episode
from ..dataset import Case, Source
from ..envs.travelplanner import (
    ACTION_FORMAT,
    DATABASE_ZIP,
    DATASET_REVISION,
    POLICIES,
    TRAVELPLANNER_COMMIT,
    TravelPlanner,
    aggregate,
    check_ready,
    load_queries,
)
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

_HF_BASE = f"https://huggingface.co/datasets/osunlp/TravelPlanner/resolve/{DATASET_REVISION}"

SOURCES: tuple[Source, ...] = (
    Source(
        file="validation.csv",
        url=f"{_HF_BASE}/validation.csv",
        sha256="0e54b26b13c0b6d50e8683765e930bffca949488c44634e530da899914d40e80",
    ),
    Source(
        file="test.csv",
        url=f"{_HF_BASE}/test.csv",
        sha256="841ad5d3d447b673ca208c2c620c9c1600267ca43c1aff135ffa1d92f1da06ea",
    ),
    # README.md "Download the database": the evaluation sandbox (flights, accommodations, restaurants, ...).
    Source(
        file=DATABASE_ZIP,
        url="https://drive.usercontent.google.com/download?id=1pF1Sw6pBmq2sFkJvm-LzJOqrmfWoQgxE&export=download&confirm=t",
        sha256="de345b0c243cd8c85355a264c5124db5db275327d2a38fa8685c6e69fabb650b",
    ),
)

SCORER_NOTE = (
    "Departures from upstream's sole-planning pipeline: (1) the solver submits the evaluator's JSON plan directly; "
    "upstream's GPT-4 parsing step (postprocess/parsing.py), which turns a natural-language plan into that JSON, is "
    "not run. (2) A plan upstream's evaluator would crash on is rejected as an invalid action (as "
    "postprocess/format_check.py rejects it) instead of aborting the whole evaluation. (3) Rates over a partial split "
    "or with failed trials divide by the graded queries; eval.py divides by the whole split (180 validation, 1,000 "
    "test), with undelivered plans counting as failures."
)


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """eval.py's six rates (delivery, commonsense micro/macro, hard micro/macro, final pass) over graded queries."""
    ups = [
        records[c.id].output["upstream"]
        for c in cases
        if c.id in records and records[c.id].output and records[c.id].output.get("upstream")
    ]
    results = [
        {
            "delivered": u["delivered"],
            "commonsense_true": u["commonsense_true"],
            "commonsense_macro": u["commonsense_macro"],
            "hard_true": u["hard_true"],
            "hard_total": u["hard_total"],
            "hard_macro": u["hard_macro"],
            "final_pass": u["final_pass"],
        }
        for u in ups
        if "hard_total" in u
    ]
    return {k: round(v, 4) for k, v in aggregate(results).items()}


def _read(raw):
    queries = load_queries(raw.parent)
    by_seed = {q.seed: q for q in queries}
    return episode.seed_cases(
        [q.seed for q in queries if q.split == "validation"],
        [q.seed for q in queries if q.split == "test"],
        prefix="trip",
        meta=lambda s: {"level": by_seed[s].level, "days": by_seed[s].days},
    )


BENCHMARK = replace(
    episode.episode_benchmark(
        "travelplanner",
        area="Markets and operations",
        make_env=TravelPlanner,
        mission=(
            "Plan a multi-day trip for the query from the reference information you are given (flights, driving "
            "distances, restaurants, attractions, accommodations): one plan, submitted once, that satisfies the "
            "query's budget and stated constraints and TravelPlanner's commonsense rules."
        ),
        dev=tuple(range(180)),
        heldout=tuple(range(180, 1180)),
        max_ticks=1,
        question=ACTION_FORMAT,
        policies=POLICIES,
        metric="final_pass",
        sources=SOURCES,
        licence="CC-BY-4.0",
        summary=_summary,
        scorer_note=SCORER_NOTE,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="OSU-NLP-Group/TravelPlanner",
            commit=TRAVELPLANNER_COMMIT,
            dataset_revision=DATASET_REVISION,
            reviewed_at=TRAVELPLANNER_COMMIT,
            scorer_symbol="evaluation/eval.py::eval_score",
        ),
        check_ready=check_ready,
    ),
    read=_read,
)

__all__ = ["BENCHMARK", "DATASET_REVISION", "SOURCES", "check_ready"]
