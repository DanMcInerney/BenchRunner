"""M5 Uncertainty, derived task: 9 quantiles of one product's 28-day total sales, asked as thresholds.

Upstream of record for the metric: Mcompetitions/M5-methods, "M5 Competitors Guide" (M5 Forecasting
Competition - Uncertainty): for each of 42,840 series (12 aggregation levels, product-store to total)
nine quantiles (0.005 ... 0.995) of every one of the next h=28 daily sales; per series and quantile the
Scaled Pinball Loss averages the daily pinball loss and divides it by the mean absolute one-day change
of the training sales since the first non-zero sale; WSPL weights the series by dollar sales of the last
28 training days (summing to one per level), averages the nine quantiles and the twelve levels.

This adapter is not that metric (`UpstreamPin(upstream=False)`): see `SCORER_NOTE`. Data: the M5
product-store series from `autogluon/fev_datasets` (`m5/1D`), whose last 28 days are M5's evaluation
period (2016-05-23 to 2016-06-19) and whose series start at the first non-zero sale.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import closed, score
from ..dataset import Case, Source, evenly, one_each
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

DATASET_REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
SOURCES = (
    Source(
        file="m5_1d.parquet",
        url=f"https://huggingface.co/datasets/autogluon/fev_datasets/resolve/{DATASET_REVISION}/m5/1D/train-00000-of-00001.parquet",
        sha256="69fc4c0eba0003780a2ccb64bcf9b1b93764c36ae6853901c98dd5dd6b984599",
    ),
)

HORIZON = 28
QUANTILES = (0.005, 0.025, 0.165, 0.250, 0.500, 0.750, 0.835, 0.975, 0.995)
TRIALS = 800
GRID_PROBS = (0.05, 0.12, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.97)


def _blocks_28(series: np.ndarray) -> np.ndarray:
    n = (series.size // HORIZON) * HORIZON
    return series[-n:].reshape(-1, HORIZON).sum(axis=1)


def _thresholds(blocks: np.ndarray) -> list[float]:
    raw = [round(float(v), 1) for v in np.quantile(blocks, GRID_PROBS)]
    span = max(float(blocks.max() - blocks.min()), 4.0)
    uniq = sorted(set(raw))
    if len(uniq) < 5:
        uniq = sorted({round(float(v), 1) for v in np.linspace(max(0.0, float(blocks.min()) - 0.5), float(blocks.max()) + max(2.0, 0.25 * span), 9)})
    return uniq


def _decode_quantiles(thresholds: Sequence[float], probs: Sequence[Sequence[float] | None], lo: float, hi: float) -> tuple[np.ndarray, float]:
    """Project threshold survival probabilities P(Y > t_j) onto the exact antitonic MLE (PAVA) and invert to 9 quantiles."""
    m = len(thresholds)
    xs = np.array([lo, *thresholds, hi], dtype=np.float64)
    obs: list[tuple[int, float]] = []
    for j, pair in enumerate(probs):
        if pair is None:
            continue
        yes = max(0.0, float(pair[0]))
        no = max(0.0, float(pair[1]))
        total = yes + no
        obs.append((j, yes / total if total > 1e-12 else 0.5))
    if not obs:
        ys = np.linspace(0.0, 1.0, m + 2)
        return np.interp(QUANTILES, ys, xs), 0.0
    # Antitonic (non-increasing) Pool Adjacent Violators gives the exact Bernoulli log-likelihood MLE.
    blocks: list[list[Any]] = []
    for j, val in obs:
        blocks.append([val, 1, [j]])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2] + b2[2]])
    surv = np.full(m, np.nan, dtype=np.float64)
    for sum_y, count, idxs in blocks:
        fitted = float(np.clip(sum_y / count, 0.0, 1.0))
        for j in idxs:
            surv[j] = fitted
    # Interpolate any missing/declined thresholds smoothly across neighbors.
    if np.isnan(surv).any():
        known_x = np.array([lo, *(thresholds[j] for j in range(m) if not np.isnan(surv[j])), hi], dtype=np.float64)
        known_s = np.array([1.0, *(surv[j] for j in range(m) if not np.isnan(surv[j])), 0.0], dtype=np.float64)
        for j in range(m):
            if np.isnan(surv[j]):
                surv[j] = float(np.interp(thresholds[j], known_x, known_s))
    kl = 0.0
    for j, y in obs:
        sj = float(np.clip(surv[j], 1e-9, 1.0 - 1e-9))
        for p, q in ((y, sj), (1.0 - y, 1.0 - sj)):
            if p > 1e-12:
                kl += p * float(np.log2(p / q))
    ys = np.concatenate(([0.0], 1.0 - surv, [1.0]))
    ys = np.maximum.accumulate(np.clip(ys, 0.0, 1.0))
    ys[-1] = 1.0
    # Continuous midpoint inverse CDF: identical to linear np.interp on strictly increasing segments,
    # and equals the exact lim_{eps->0+} symmetric midpoint on flat plateaus (e.g. uniform 0.5).
    q = np.asarray(QUANTILES, dtype=np.float64)
    idx = np.arange(xs.size, dtype=np.float64)
    right_i = np.interp(q, ys, idx)
    left_i = -np.interp(-q, -ys[::-1], -idx[::-1])
    return np.interp(0.5 * (left_i + right_i), idx, xs), kl / len(obs)


def _pinball(y: float, preds: np.ndarray) -> float:
    q = np.asarray(QUANTILES, dtype=np.float64)
    diff = y - preds
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    cols = ["id", "target", "sell_price", "snap_CA", "snap_TX", "snap_WI", "event_Cultural", "event_National", "event_Religious", "event_Sporting", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    rows = pq.read_table(raw / "m5_1d.parquet", columns=cols).to_pylist()
    unique_products = list(one_each((r for r in rows if len(r["target"]) >= 400), lambda r: r["item_id"], lambda r: r["id"]))
    chosen = evenly(unique_products, lambda r: (r["cat_id"], r["state_id"]), TRIALS, lambda r: r["id"])
    for row in chosen:
        target = np.asarray(row["target"], dtype=np.float64)
        hist, future = target[:-HORIZON], target[-HORIZON:]
        y_true = float(future.sum())
        blocks = _blocks_28(hist)
        if blocks.size < 6:
            continue
        scale = float(np.mean(np.abs(np.diff(blocks))))
        if scale <= 1e-6:
            continue
        thresholds = _thresholds(blocks)
        state = row["state_id"]
        snap_col = row[f"snap_{state}"]
        snap_future = int(sum(bool(x) for x in snap_col[-HORIZON:]))
        events_future = int(sum(any(bool(row[e][-HORIZON + d]) for e in ("event_Cultural", "event_National", "event_Religious", "event_Sporting")) for d in range(HORIZON)))
        prices_hist = [p for p in row["sell_price"][-90:-HORIZON] if p is not None and not np.isnan(p)]
        prices_fut = [p for p in row["sell_price"][-HORIZON:] if p is not None and not np.isnan(p)]
        p_prev = float(np.mean(prices_hist)) if prices_hist else float("nan")
        p_next = float(np.mean(prices_fut)) if prices_fut else p_prev
        history_vals = [round(x) for x in blocks.tolist()]
        yoy = round(float(blocks[-13])) if blocks.size >= 13 else None
        evidence = "\n".join(
            [
                f"Walmart retail product {row['item_id']} ({row['cat_id']} / {row['dept_id']}) at store {row['store_id']} ({state}).",
                f"Historical 28-day unit sales over {blocks.size} periods: mean {blocks.mean():.1f}, median {np.median(blocks):.1f}, std {blocks.std():.1f}, min {blocks.min():.0f}, max {blocks.max():.0f}.",
                f"All {blocks.size} consecutive 28-day totals (oldest to most recent): {', '.join(map(str, history_vals))}." + (f" Same period one year ago: {yoy}." if yoy is not None else ""),
                f"Average price recently: ${p_prev:.2f}; scheduled price next 28 days: ${p_next:.2f}." if not np.isnan(p_prev) else "Price unavailable.",
                f"Upcoming 28-day calendar: {snap_future} SNAP benefit days, {events_future} special event days.",
            ]
        )
        questions = [(f"Will total unit sales over the next 28 days exceed {t:g} {'unit' if t == 1 else 'units'}?", ["Yes", "No"], 0 if y_true > t else 1) for t in thresholds]
        lo = max(0.0, float(blocks.min()) - 0.5 * scale)
        hi = float(blocks.max()) + 1.5 * scale
        case, key = closed.pair(
            row["id"],
            evidence,
            questions,
            group=row["item_id"],
            data={"thresholds": thresholds, "lo": lo, "hi": hi, "blocks": [round(float(x), 1) for x in blocks.tolist()], "scale": scale},
            band=f"{row['cat_id']}-{state}",
        )
        yield case, {**key, "y_true": y_true, "scale": scale, "lo": lo, "hi": hi, "thresholds": thresholds}


def empirical(case: Case) -> dict[str, Any]:
    """Code-alone baseline: empirical survival probability P_hist(Y > T) from historical 28-day totals."""
    data = case.payload["data"]
    blocks = np.asarray(data["blocks"], dtype=np.float64)
    return closed.stated([float((blocks > t).mean()) for t in data["thresholds"]])


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    g, probs = closed.grade_with_predictions(case, output, answer)
    thresholds = answer["thresholds"]
    preds, incoherence = _decode_quantiles(thresholds, probs, answer["lo"], answer["hi"])
    spl = _pinball(float(answer["y_true"]), preds) / float(answer["scale"])
    return {**g, "spl": spl, "incoherence": incoherence, "score": max(0.0, 1.0 - spl)}


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Mean 28-day SPL of the graded cases (unmeasured cases have no metrics and are left out)."""
    spls = [float(metrics["spl"]) for case in cases if (metrics := getattr(records.get(case.id), "metrics", None)) is not None]
    return {"spl": float(np.mean(spls))} if spls else {}


SCORER_NOTE = (
    "Derived task (upstream=False), not M5's WSPL. Upstream (M5 Competitors Guide, Mcompetitions/M5-methods "
    "@18e4e776): nine quantiles for each of the 28 days ahead, for all 42,840 series of 12 aggregation levels; "
    "per series and quantile, SPL = mean over the 28 days of the pinball loss / mean absolute one-day change of "
    "daily training sales since the first non-zero sale; WSPL = dollar-sales-weighted mean over series (weights "
    "from the last 28 training days, summing to one per level), averaged over the nine quantiles and twelve "
    "levels. Here: (1) one quantity per case, the TOTAL of the 28 held-out days (M5's evaluation period) of one "
    "bottom-level product-store series, not 28 daily values; (2) 800 such series, one store per product, balanced "
    "across category x state, no aggregate levels and no dollar weights: the headline is the plain mean; "
    "(3) the solver answers Yes/No probabilities that the total exceeds 5-11 thresholds (history quantiles of "
    "28-day totals); the nine quantiles are decoded from them (antitonic PAVA fit, linear inverse CDF between "
    "lo = max(0, min - 0.5 x scale) and hi = max + 1.5 x scale of the history totals), so the solver never states "
    "quantiles itself; (4) `spl` = mean over the nine quantiles of the pinball loss of that total, divided by the "
    "mean absolute change between consecutive 28-day totals of the history (not daily one-step changes); (5) a "
    "declined threshold is filled from the fitted survival curve by interpolation, and an unanswered case puts "
    "equal probability between consecutive points of lo, thresholds, hi. `score` = "
    "max(0, 1 - spl) and `incoherence` (KL of the stated probabilities from the PAVA fit, bits) are "
    "BenchRunner additions."
)


BENCHMARK = closed.benchmark(
    "m5",
    read,
    area="Evidence and foresight",
    mission="Forecast total 28-day Walmart unit sales across ordered demand thresholds.",
    sources=SOURCES,
    grade_fn=grade,
    metric="spl",
    baselines={"empirical": closed.code_work(empirical)},
    licence="MIT (M5 Uncertainty / autogluon fev_datasets)",
    summary=summary,
    scale=score.Scale(ceiling=0.0, floor=None, worst=float("inf"), domain=(0.0, float("inf")), higher_is_better=False, exact_ceiling=False),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.HARNESS_DERIVED,
        repo="autogluon/fev_datasets",
        dataset_revision=DATASET_REVISION,
        scorer_symbol="m5.agg28_spl",
        upstream=False,
    ),
    scorer_note=SCORER_NOTE,
)
