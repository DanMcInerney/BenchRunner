"""ForecastBench (dataset questions): probability forecasts for dated real-world data series.

Upstream of record: forecastingresearch/forecastbench (MIT; Karger et al., ICLR 2025) at the pinned
commit, `src/leaderboard/main.py`. Data: the HF dataset `forecastingresearch/forecastbench-datasets`
(question sets and resolution sets, CC BY-SA 4.0).

- Item: `brier_score` = (forecast - resolved_to)^2 per (question, horizon) row; upstream keys a
  dataset row by `forecast_due_date_source_id_horizon`, so one case is one such row. A missing
  forecast is imputed 0.5 (`resolve/_impute.py`), so a declined, invalid or unsupported case
  scores 0.25. Only resolved, non-combination questions of the six dataset sources
  (`DATASET_SOURCE_NAMES`: acled, dbnomics, fred, serpapi, wikipedia, yfinance) are scored.
- Aggregate: the leaderboard's dataset column is the difficulty-adjusted Brier score
  (`two_way_fixed_effects`, rescaled so Always 0.5 scores 0.25) and its Brier Index
  `(1 - sqrt(score)) * 100`. On a question set that both the model and Always 0.5 forecast in
  full, the rescaled difficulty-adjusted Brier equals the model's plain mean Brier whatever the
  question fixed effects are (executed against upstream's code in the fidelity tests), so the
  mean of `brier` is that score on these cases and `summary` adds the Brier Index. A forecast
  round with more than 5% imputed forecasts is dropped from the leaderboard
  (`IMPUTED_CUTOFF_PCT`); the remaining rounds' score then needs other forecasters' question
  fixed effects, so `summary` reports the dropped rounds and withholds the headline.
- Run rules: the evidence carries the fields of upstream's `ZERO_SHOT_DATASET_PROMPT` for one
  resolution date (plus the question set's `source_intro`).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source, evenly, rank
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "58f3dd7a4e18ee571809642028337c72bae26efc"
DATASET_REVISION = "042bc05755590184913ca2c6e9afbe1fe2a78b37"
_HF_BASE = f"https://huggingface.co/datasets/forecastingresearch/forecastbench-datasets/resolve/{DATASET_REVISION}"
RAW_SOURCES = (
    Source(
        file="datasets/resolution_sets/2026-09-13_resolution_set.json",
        url=f"{_HF_BASE}/datasets/resolution_sets/2026-09-13_resolution_set.json",
        sha256="4feb9f90fa04267cdd1565b2b1f00067576c9d19d8887b16c7741e274aca4857",
    ),
    Source(
        file="datasets/resolution_sets/2026-09-27_resolution_set.json",
        url=f"{_HF_BASE}/datasets/resolution_sets/2026-09-27_resolution_set.json",
        sha256="2a930c5cd253f4fe497d1dacda8a48effed2f518ef21f00951b4f19c05fc1809",
    ),
    Source(
        file="datasets/resolution_sets/2026-10-11_resolution_set.json",
        url=f"{_HF_BASE}/datasets/resolution_sets/2026-10-11_resolution_set.json",
        sha256="0a7b4a9e79cdee854526016839e533d92e81d032612d8d9ec25df07c0610a5a1",
    ),
    Source(
        file="datasets/resolution_sets/2026-10-25_resolution_set.json",
        url=f"{_HF_BASE}/datasets/resolution_sets/2026-10-25_resolution_set.json",
        sha256="25c403efa7c5480c485e2ceb87ed086a14706627049dbd82cc3761ed8c54cbef",
    ),
    Source(
        file="datasets/resolution_sets/2026-11-08_resolution_set.json",
        url=f"{_HF_BASE}/datasets/resolution_sets/2026-11-08_resolution_set.json",
        sha256="f068fb043643059c47c14b3539c4c5a8925ec11e0b41a6bfec83f59f9f7571c4",
    ),
    Source(
        file="datasets/resolution_sets/2026-11-22_resolution_set.json",
        url=f"{_HF_BASE}/datasets/resolution_sets/2026-11-22_resolution_set.json",
        sha256="d49f6cfaff13a1d8111c38ee6c926ce70d8fbe5d54b45c0472e4a7ab8e01ecf6",
    ),
    Source(
        file="datasets/question_sets/2026-09-13-llm.json",
        url=f"{_HF_BASE}/datasets/question_sets/2026-09-13-llm.json",
        sha256="6bc6c460960077c944dfbcfedb9d103d4d5db13bc33270727aa77becbff5eb22",
    ),
    Source(
        file="datasets/question_sets/2026-09-27-llm.json",
        url=f"{_HF_BASE}/datasets/question_sets/2026-09-27-llm.json",
        sha256="aa51aea53b5a259140d4e64a547869d595c52248368fbe7708b0cdfd26ce8e5c",
    ),
    Source(
        file="datasets/question_sets/2026-10-11-llm.json",
        url=f"{_HF_BASE}/datasets/question_sets/2026-10-11-llm.json",
        sha256="6fce906723dad0800c61a8b51246311aa98affc673e4cbf63d695fa3a560f69a",
    ),
    Source(
        file="datasets/question_sets/2026-10-25-llm.json",
        url=f"{_HF_BASE}/datasets/question_sets/2026-10-25-llm.json",
        sha256="3a362bac485d182657183acf36526e6fc9823e4f49627078823b27e8ac33bb39",
    ),
    Source(
        file="datasets/question_sets/2026-11-08-llm.json",
        url=f"{_HF_BASE}/datasets/question_sets/2026-11-08-llm.json",
        sha256="9a5a6d891a372d065399f3849a3c0f42e8e41ac07ebfbff97ca33cedd8fc00fb",
    ),
    Source(
        file="datasets/question_sets/2026-11-22-llm.json",
        url=f"{_HF_BASE}/datasets/question_sets/2026-11-22-llm.json",
        sha256="4bb4cc57450dfe27032ee85fb75ee24d7bb4906fc6f762c5a4de2c45cbb7c952",
    ),
)

# Upstream `DATASET_SOURCE_NAMES` at COMMIT; market sources are scored in a separate leaderboard column.
SOURCES = {
    "acled": "counts of conflict events",
    "dbnomics": "official climate and economic series",
    "fred": "economic series",
    "serpapi": "listed retail prices",
    "wikipedia": "records kept on Wikipedia",
    "yfinance": "stock prices",
}
FIRST_UNSEEN = date(2026, 11, 8)
BUILDING_FROM = date(2026, 9, 13)
# Per source: dev series (each with up to DATES horizons) and held-out (question, horizon) rows.
DATES, SERIES_PER_SOURCE, HELDOUT_PER_SOURCE = 2, 50, 60
SINCE, BEFORE = "since", "before"
IMPUTED_CUTOFF_PCT = 5  # upstream `leaderboard/main.py::IMPUTED_CUTOFF_PCT`
NO_INFO = "N/A"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    res_dir = raw / "datasets" / "resolution_sets"
    res_files = sorted(res_dir.glob("*_resolution_set.json"))
    if not res_files:
        raise FileNotFoundError(f"missing ForecastBench resolution sets under {res_dir}")
    asked: dict[tuple[str, str, str], list[tuple[date, dict[str, Any], list[tuple[date, bool]]]]] = defaultdict(list)
    for path in res_files:
        resolved = json.loads(path.read_text())
        due = date.fromisoformat(resolved["forecast_due_date"])
        if due < BUILDING_FROM:
            continue
        era = SINCE if due >= FIRST_UNSEEN else BEFORE
        # Upstream scores resolved rows only and drops NaN resolutions; combination questions carry list ids.
        happened = {
            (row["source"], row["id"], row["resolution_date"][:10]): row["resolved_to"]
            for row in resolved["resolutions"]
            if isinstance(row["id"], str) and row["resolved"] and row["resolved_to"] in (0, 1)
        }
        for question in json.loads((raw / "datasets" / "question_sets" / resolved["question_set"]).read_text())["questions"]:
            if question["source"] not in SOURCES or not isinstance(question["id"], str) or not isinstance(question["resolution_dates"], list):
                continue
            dates = [
                day
                for raw_day in question["resolution_dates"]
                for day in (date.fromisoformat(raw_day),)
                if (day - due).days <= 31 and (era == SINCE or day < FIRST_UNSEEN)
            ][:DATES]
            known = [(day, bool(happened[key])) for day in dates if (key := (question["source"], question["id"], day.isoformat())) in happened]
            if known:
                asked[(question["source"], question["id"], era)].append((due, question, known))
    building = [(series, min(sets, key=lambda entry: rank(f"{series}/{entry[0]}", "set"))) for series, sets in asked.items() if series[2] == BEFORE]
    chosen = evenly(building, lambda item: item[0][0], SERIES_PER_SOURCE * len(SOURCES), lambda item: "/".join(item[0]))
    unseen_rows = [
        (series, due, question, day, outcome)
        for series, sets in asked.items()
        if series[2] == SINCE
        for due, question, known in sets
        for day, outcome in known
    ]
    held_chosen = evenly(unseen_rows, lambda item: item[0][0], HELDOUT_PER_SOURCE * len(SOURCES), lambda item: f"{item[0]}/{item[1]}/{item[3]}")
    for (source, name, era), (due, question, known) in chosen:
        for day, outcome in known:
            yield _trial(source, name, era, due, question, day, outcome)
    for (source, name, era), due, question, day, outcome in held_chosen:
        yield _trial(source, name, era, due, question, day, outcome)


def _trial(source: str, name: str, era: str, due: date, question: dict[str, Any], day: date, outcome: bool) -> tuple[Case, Any]:
    # Upstream formats `{forecast_due_date}` and `{resolution_date}` into the question (one horizon per case here).
    wording = question["question"].replace("{resolution_date}", day.isoformat()).replace("{forecast_due_date}", due.isoformat())
    background = question["background"].strip()
    if (question.get("market_info_resolution_criteria") or NO_INFO) != NO_INFO:
        background += "\n" + question["market_info_resolution_criteria"]
    # The fields of upstream's ZERO_SHOT_DATASET_PROMPT, with "today" the forecast due date.
    text = [
        question["source_intro"].strip(),
        f"Question Background:\n{background}",
        f"Resolution Criteria:\n{question['resolution_criteria'].strip()}",
        f"Current value on {question['freeze_datetime']}:\n{question['freeze_datetime_value']}",
        f"Value Explanation:\n{question['freeze_datetime_value_explanation'].strip()}",
        f"Today's Date: {due.isoformat()}",
        f"Question resolution date: {day.isoformat()}",
    ]
    frozen = question["freeze_datetime"][:10]
    raw_key = f"{source}-{name}-{due.isoformat()}-{(day - due).days}d"
    return closed.pair(
        f"fb-{rank(raw_key, 'fb-id') % 10**10:010d}",
        "\n\n".join(text),
        [(wording, ["Yes", "No"], 0 if outcome else 1)],
        group=f"{source}/{name} {era}",
        split="heldout" if era == SINCE else "dev",
        data={"source": source, "series": name, "frozen_on": frozen, "frozen_value": question["freeze_datetime_value"], "due": due.isoformat(), "settled": day.isoformat(), "days": (day - due).days},
        band=f"{SOURCES[source]}, {'a week' if (day - due).days <= 10 else 'a month'}",
    )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Upstream `brier_score` = (forecast - resolved_to)^2; no output is upstream's imputed 0.5 forecast."""
    g = closed.grade(case, output, answer)
    binary = 0.5 * g["brier"]
    return {**g, "brier": binary, "closeness": 1.0 - binary}


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream's dataset leaderboard figures from the graded rows.

    Upstream drops a round (forecast due date) whose forecasts are more than 5% imputed. With every
    round kept, the model covers the same questions as Always 0.5 and the rescaled difficulty-adjusted
    Brier is the plain mean. Once a round is dropped it depends on question fixed effects estimated from
    other forecasters, which a single run does not have: the headline is then withheld, not approximated.
    """
    rounds: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        if metrics is not None:
            rounds[str(case.payload.get("data", {}).get("due", ""))].append((float(metrics["brier"]), float(metrics["skipped"])))
    if not rounds:
        return {}

    def imputed_pct(rows: Sequence[tuple[float, float]]) -> float:
        return 100.0 * sum(imputed for _, imputed in rows) / len(rows)

    dropped = sum(imputed_pct(rows) > IMPUTED_CUTOFF_PCT for rows in rounds.values())
    out = {"imputed_pct": imputed_pct([row for rows in rounds.values() for row in rows]), "rounds_dropped": float(dropped)}
    if not dropped:
        briers = [brier for rows in rounds.values() for brier, _ in rows]
        adjusted = sum(briers) / len(briers)
        out["difficulty_adjusted_brier_dataset"] = adjusted
        out["brier_index_dataset"] = (1.0 - math.sqrt(adjusted)) * 100.0
    return out


SCORER_NOTE = (
    "Dataset questions only (the leaderboard's dataset column): market questions are excluded because "
    "their freeze value is the crowd forecast. Per case: upstream `brier_score` (forecast - resolved_to)^2 "
    "for one (question, horizon) row; no forecast = upstream's imputed 0.5 (0.25). Headline: `summary` "
    "reports `difficulty_adjusted_brier_dataset` (upstream `two_way_fixed_effects_dataset` after the "
    "Always-0.5 rescale, which on a question set fully forecast by the model equals its mean Brier) and "
    "`brier_index_dataset` = (1 - sqrt(.)) * 100. Upstream drops a due date with more than 5% imputed "
    "rows (`IMPUTED_CUTOFF_PCT`, applied here to the sampled rows of that round); the difficulty-adjusted "
    "score of the remaining rounds then depends on other forecasters' question fixed effects, so "
    "`summary` withholds both figures and reports `rounds_dropped` (the mean of `brier` still counts "
    "imputed rows at 0.25). Departures: a retrospective "
    "replay of resolved 2026 rounds (outcomes are public; solvers must not look them up); a source-"
    "balanced sample of horizons <= 31 days (dev: earlier rounds resolved before 2026-11-08, one round "
    "per series; heldout: later rounds) rather than every row of every round; one case per horizon "
    "where upstream's LLM baseline asks for all horizons of a question in one prompt; the solver "
    "returns a Yes/No probability directly, so upstream's asterisk parsing and extraction-model "
    "fallback do not apply; Brier Skill Score (vs upstream's Prophet-based Naive Forecaster) and "
    "peer score need other forecasters and are not reported."
)

BENCHMARK = closed.benchmark(
    "forecastbench",
    read,
    area="Evidence and foresight",
    sources=RAW_SOURCES,
    grade_fn=grade,
    metric="brier",
    scale=score.Scale(ceiling=0.0, floor=0.25, worst=1.0, higher_is_better=False),
    licence="CC BY-SA 4.0",
    summary=summary,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="forecastingresearch/forecastbench",
        commit=COMMIT,
        dataset_revision=DATASET_REVISION,
        reviewed_at=COMMIT,
        scorer_symbol="src/leaderboard/main.py::brier_score",
    ),
    scorer_note=SCORER_NOTE,
)
