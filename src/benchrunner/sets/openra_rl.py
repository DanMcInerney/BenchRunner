"""OpenRA-RL (`yxc20089/OpenRA-RL`): Command & Conquer: Red Alert RTS skirmishes over OpenEnv HTTP/JSON.

Upstream of record:
- Engine & server: `yxc20089/OpenRA-RL` @ `0fa2239e9bb41711adb1094eaf9c97ba72ee7cb6` (v0.4.1, GPL-3.0).
- Container image: `ghcr.io/yxc20089/openra-rl:0.4.1` (multi-arch `linux/amd64` + `linux/arm64`).
- Evaluator: upstream OpenRA engine + `openra_env/bench_export.py::build_bench_export`
  (`win = (result == "win")`, `kd_ratio = round(kills_cost / max(deaths_cost, 1), 2)`).
- Scenarios: 30 Red Alert skirmishes on `singles.oramap` across 5 legacy opponent labels
  (`beginner`, `easy`, `medium`, `hard`, `brutal`), 2 dev seeds + 4 heldout seeds per tier.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from statistics import fmean
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.openra_live import LIVE_SCENARIOS, LiveMatch, live_case_id, live_meta
from ..envs.openra_rl import (
    DEFAULT_MAP,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    IMAGE_DIGEST,
    IMAGE_REF,
    MAX_STEPS,
    SCORER_SYMBOL,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    UPSTREAM_VERSION,
    band_for_seed,
    case_id_for_seed,
    check_ready,
    extract_bench_metrics,
    make_env,
    resolve_seed,
)
from ..runner import Record
from ..types import ProvenanceClass, ScoringError, UpstreamPin

SCORER_NOTE = (
    "Calls upstream's unmodified multi-arch ghcr.io/yxc20089/openra-rl:0.4.1 OpenEnv HTTP server (GPL-3.0; "
    "zero upstream code is transcribed into BenchRunner) and extracts OpenRA-Bench outcome fields matching "
    "openra_env/bench_export.py::build_bench_export (strict lowercase `result == 'win'` -> win=1.0, "
    "kd_ratio = round(kills_cost / max(deaths_cost, 1), 2)). Runs natively on both linux/arm64 and linux/amd64. "
    "Departures: (1) BenchRunner fixes a 30-match skirmish ladder across the 5 legacy bot labels "
    "(2 dev + 4 heldout seeds per tier on singles.oramap) under a 400-decision cap. "
    "The pinned image does not define those labels as distinct AI types, so tier comparisons are unverified. "
    "(2) Uses the OpenEnv WebSocket interface. If the bridge ends between steps, only an explicit "
    "terminal message from this match can supply a win or loss. Secondary statistics then remain absent."
)


def _meta(seed: int) -> dict[str, Any]:
    sc = resolve_seed(seed)
    return {
        "tier": sc.tier,
        "match_seed": sc.match_seed,
        "map_name": sc.map_name,
        "image": IMAGE_REF,
        "max_steps": MAX_STEPS,
    }


def grade(_case: Case, output: Any, _answer: Any) -> dict[str, float]:
    """Grade one OpenRA-RL Red Alert skirmish from upstream's final `OpenRAObservation`."""
    if output is None:
        return {"win": 0.0, "kd_ratio": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"openra_rl expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output
    obs = upstream.get("final_observation")
    if not isinstance(obs, Mapping):
        if "result" not in upstream:
            return {"win": 0.0, "kd_ratio": 0.0}
        obs = upstream
        cum = None
    else:
        raw_reward = upstream.get("reward")
        cum = float(raw_reward) if isinstance(raw_reward, (int, float)) else None
    metrics = extract_bench_metrics(obs, cumulative_reward=cum)
    return {key: float(value) for key, value in metrics.items() if key != "result"}


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """OpenRA-Bench win rate overall, mean K/D ratio, and per-tier win rates."""
    scored: list[tuple[Case, Mapping[str, float]]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "win" not in rec.metrics:
            continue
        scored.append((case, rec.metrics))
    if not scored:
        return {}
    out: dict[str, float] = {
        "win_rate": fmean(float(m["win"]) for _, m in scored),
    }
    if ratios := [float(m["kd_ratio"]) for _, m in scored if "kd_ratio" in m]:
        out["mean_kd_ratio"] = fmean(ratios)
    for tier in sorted({c.payload["tier"] for c, _ in scored if "tier" in c.payload}):
        vals = [float(m["win"]) for c, m in scored if c.payload.get("tier") == tier]
        if vals:
            out[f"tier_{tier}"] = fmean(vals)
    return out


_EPISODE = episode.episode_benchmark(
    "openra_rl",
    area="Games and contests",
    make_env=make_env,
    mission=(
        "Command armies, base construction, harvesting, and combat in real-time Command & Conquer: Red Alert "
        f"({DEFAULT_MAP}) against OpenRA AI opponents across beginner, easy, medium, hard, and brutal tiers."
    ),
    dev=DEV_SEEDS,
    heldout=HELDOUT_SEEDS,
    max_ticks=MAX_STEPS,
    question="Which batch of OpenRA-RL RTS commands advances economy, base building, and combat to win the match?",
    metric="win",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
    licence="GPL-3.0 (external OpenRA-RL server container); MIT (BenchRunner HTTP client)",
    summary=summary,
    meta=_meta,
    case_id=case_id_for_seed,
    band=band_for_seed,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        image_digest=IMAGE_DIGEST,
        dataset_revision=f"{UPSTREAM_VERSION}:{DEFAULT_MAP}",
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

BENCHMARK = replace(
    _EPISODE,
    grade=grade,
    execution_mode="inproc",
    env_passthrough=("OPENRA_RL_URL", "DOCKER_HOST", "DOCKER_CONFIG", "HOME"),
    grading_revision=f"{UPSTREAM_COMMIT}:v{UPSTREAM_VERSION}",
)

LIVE = replace(
    episode.episode_benchmark(
        "openra_live", area=BENCHMARK.area, make_env=LiveMatch, mission="Win the live Red Alert skirmish.",
        dev=tuple(range(len(LIVE_SCENARIOS))), heldout=(), max_ticks=37500, question=BENCHMARK.question,
        metric=BENCHMARK.metric, scale=BENCHMARK.scale, licence=BENCHMARK.licence, summary=summary,
        meta=live_meta, case_id=live_case_id, band=lambda i: LIVE_SCENARIOS[i].tier,
        upstream=BENCHMARK.upstream.model_copy(update={"dataset_revision": "v0.4.1:rl-dev"}),
        scorer_note="Live 25 Hz, 37500 game ticks, 5250 ticks without progress counts as stalemate. "
        "Only an upstream win scores one. The bridge terminal log can supply the verdict without combat statistics. "
        "The wall guard is unmeasured.", check_ready=check_ready,
    ), grade=grade, execution_mode="inproc", grading_revision=f"{UPSTREAM_COMMIT}:rl-dev",
)

__all__ = ["BENCHMARK", "check_ready", "grade", "summary"]
