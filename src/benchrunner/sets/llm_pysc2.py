"""LLM-PySC2 (`NKAI-Decision-Team/LLM-PySC2`): StarCraft II LLM tactical & SMAC benchmark (33 maps).

Upstream of record:
- Code & maps: `NKAI-Decision-Team/LLM-PySC2` @ `551c863475c0c4a96a181080974d24b59589e9f3` (v0.1, Apache-2.0).
- Evaluator: `llm_pysc2/lib/log_analyse.py::analyse` + `analyse_all` over PySC2 terminal `TimeStep`
  (`step_type == StepType.LAST`, `win = (reward == 1 and discount == 0)`, `tie = (reward == 0 and discount == 0)`,
  `lose = (reward == -1 and discount == 0)`, `killed_resource = killed_minerals + 2 * killed_vespene`,
  `lost_resource = lost_minerals + 2 * lost_vespene`, `ave_kill_death_ratio = ave_killed_resource / ave_lost_resource`).
- Tasks: 24 `llm_pysc2` PvZ scenarios (8 tasks × 3 difficulty levels) + 9 `llm_smac` maps = 33 official scenarios
  (11 dev: level1 × 8 + 3 core SMAC; 22 heldout: level2/level3 × 8 + 6 SMAC).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from statistics import fmean
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.llm_pysc2 import (
    BANDS,
    DEFAULT_IMAGE,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    MAX_STEPS,
    SCORER_SYMBOL,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    UPSTREAM_VERSION,
    aggregate_log_analyse,
    band_for_seed,
    case_id_for_seed,
    check_ready,
    extract_log_analyse_metrics,
    make_env,
    resolve_seed,
    supports_pvz_maps,
)
from ..runner import Record
from ..types import ProvenanceClass, ScoringError, UpstreamPin

SCORER_NOTE = (
    "Runs unmodified NKAI-Decision-Team/LLM-PySC2 v0.1 (551c863475c0c4a96a181080974d24b59589e9f3, Apache-2.0) "
    "with Blizzard StarCraft II headless Linux 4.10 (linux/amd64 container `benchrunner/llm-pysc2:0.1` built from "
    "`docker/llm_pysc2/Dockerfile`, or an external `_llm_pysc2_server.py` via `LLM_PYSC2_URL`) and reproduces "
    "`llm_pysc2/lib/log_analyse.py::analyse` + `analyse_all` verbatim: only `StepType.LAST` episodes count as "
    "finished (`win = (reward == 1 and discount == 0)`, `tie = (reward == 0 and discount == 0)`, "
    "`lose = (reward == -1 and discount == 0)`), `damage_dealt/taken/healed` sum life+shields (`[0]+[1]`, omitting "
    "energy `[2]`), `killed/lost_resource = minerals + 2 * vespene`, and `ave_kill_death_ratio` is the ratio of "
    "aggregate means (`ave_killed_resource / ave_lost_resource`, omitted when `ave_lost_resource == 0`). "
    "Saves `.SC2Replay` and optional 2D/3D OSMesa `.mp4` recordings to `LLM_PYSC2_REPLAY_DIR`. "
    "Departures: (1) BenchRunner synchronizes multi-agent LLM queries sequentially over HTTP/JSON rather than "
    "calling provider SDKs inside the container (zero secrets inside SC2); (2) `MAX_LLM_WAITING_TIME` is raised "
    "to 3600 s inside the container so BenchRunner owns trial timeouts; (3) on narrow 32x32 SMAC maps under Linux "
    "SC2 4.10 where the engine clamps camera panning at the map border, calibration finalizes at offset (0, 0) "
    "after 12 steps so `main_agent_func0` cannot loop forever; (4) the 24 `pvz_task*` maps use `Void.SC2Mod` "
    "authored for SC2 >= 5.0.13 (build 92440) and raise `Unavailable` (unmeasured, never 0.0) on Linux SC2 4.10 "
    "(build 75689) while all 9 `llm_smac` maps run live on Linux SC2 4.10 and all 33 run via `LLM_PYSC2_URL` "
    "against a Windows/macOS SC2 >= 5.0.13 host."
)


def _meta(seed: int) -> dict[str, Any]:
    sc = resolve_seed(seed)
    return {
        "map_name": sc.map_name,
        "suite": sc.suite,
        "band": sc.band,
        "task": sc.task,
        "level": sc.level,
        "description": sc.description,
        "time_limit_s": sc.time_limit_s,
        "multi_agent": sc.multi_agent,
        "communication": sc.communication,
        "image": DEFAULT_IMAGE,
        "max_steps": MAX_STEPS,
    }


def grade(_case: Case, output: Any, _answer: Any) -> dict[str, float]:
    """Grade one LLM-PySC2 episode using upstream `llm_pysc2/lib/log_analyse.py` terminal rules."""
    if output is None:
        return {"win": 0.0, "tie": 0.0, "lose": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"llm_pysc2 expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output
    term = upstream.get("terminal") if isinstance(upstream.get("terminal"), Mapping) else upstream
    if not term:
        return {"win": 0.0, "tie": 0.0, "lose": 0.0}
    if not any(k in term for k in ("step_type", "finished", "reward", "win", "tie", "lose", "score_by_vital", "score_by_category")):
        return {"win": 0.0, "tie": 0.0, "lose": 0.0}
    extracted = extract_log_analyse_metrics(term)
    out: dict[str, float] = {
        "win": float(extracted["win"]),
        "tie": float(extracted["tie"]),
        "lose": float(extracted["lose"]),
        "finished": 1.0 if extracted["finished"] else 0.0,
        "damage_dealt": float(extracted["damage_dealt"]),
        "damage_taken": float(extracted["damage_taken"]),
        "healed": float(extracted["healed"]),
        "killed_resource": float(extracted["killed_resource"]),
        "lost_resource": float(extracted["lost_resource"]),
    }
    if extracted["kill_death_ratio"] is not None:
        out["kill_death_ratio"] = float(extracted["kill_death_ratio"])
    return out


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream `llm_pysc2/lib/log_analyse.py::analyse_all` headline metrics plus per-band win rates."""
    scored: list[tuple[Case, Mapping[str, float]]] = []
    episodes: list[dict[str, Any]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "win" not in rec.metrics:
            continue
        m = rec.metrics
        scored.append((case, m))
        # Preserve upstream `analyse_all` behavior: unfinished episodes are excluded from aggregate means.
        finished = bool(m.get("finished", 1.0))
        episodes.append(
            {
                "finished": finished,
                "win": float(m.get("win", 0.0)),
                "tie": float(m.get("tie", 0.0)),
                "lose": float(m.get("lose", 0.0 if (m.get("win", 0.0) or m.get("tie", 0.0)) else 1.0)),
                "damage_dealt": float(m.get("damage_dealt", 0.0)),
                "damage_taken": float(m.get("damage_taken", 0.0)),
                "healed": float(m.get("healed", 0.0)),
                "killed_resource": float(m.get("killed_resource", 0.0)),
                "lost_resource": float(m.get("lost_resource", 0.0)),
            }
        )
    if not scored:
        return {}
    agg = aggregate_log_analyse(episodes)
    if agg is None:
        return {"win_rate": 0.0, "rate_win": 0.0, "rate_tie": 0.0, "rate_lose": 0.0}
    out: dict[str, float] = {
        "win_rate": float(agg["rate_win"] or 0.0) / 100.0,
        "rate_win": float(agg["rate_win"] or 0.0),
        "rate_tie": float(agg["rate_tie"] or 0.0),
        "rate_lose": float(agg["rate_lose"] or 0.0),
        "ave_damage_dealt": float(agg["ave_damage_dealt"] or 0.0),
        "ave_damage_taken": float(agg["ave_damage_taken"] or 0.0),
        "ave_healed": float(agg["ave_healed"] or 0.0),
        "ave_killed_resource": float(agg["ave_killed_resource"] or 0.0),
        "ave_lost_resource": float(agg["ave_lost_resource"] or 0.0),
    }
    if agg["ave_kill_death_ratio"] is not None:
        out["ave_kill_death_ratio"] = float(agg["ave_kill_death_ratio"])
    for band in BANDS:
        vals = [float(m["win"]) for c, m in scored if c.payload.get("band") == band]
        if vals:
            out[f"band_{band}"] = fmean(vals)
    return out


def measurable_here(case: Case, _answer: Any) -> bool:
    """All 9 `llm_smac` maps run on Linux SC2 4.10; the 24 `pvz_task*` maps require SC2 >= 5.0.13 (`LLM_PYSC2_URL`)."""
    if case.payload.get("suite") == "llm_smac":
        return True
    return supports_pvz_maps()


_EPISODE = episode.episode_benchmark(
    "llm_pysc2",
    area="Games and contests",
    make_env=make_env,
    mission=(
        "Command Protoss tactical strike teams and SMAC battle formations in StarCraft II (LLM-PySC2) "
        "using textual observations, unit abilities, and multi-agent coordination across 24 PvZ tasks "
        "(levels 1-3) and 9 SMAC scenarios."
    ),
    dev=DEV_SEEDS,
    heldout=HELDOUT_SEEDS,
    max_ticks=MAX_STEPS,
    max_parallel=2,
    question="Which LLM-PySC2 tactical Analysis and Actions block best executes the current StarCraft II objective?",
    metric="win",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
    licence="Apache-2.0 (NKAI-Decision-Team/LLM-PySC2); Blizzard SC2 AI & ML License (external SC2 binary)",
    summary=summary,
    meta=_meta,
    case_id=case_id_for_seed,
    band=band_for_seed,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=f"v{UPSTREAM_VERSION}:24_llm_pysc2+9_llm_smac",
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

BENCHMARK = replace(
    _EPISODE,
    grade=grade,
    execution_mode="inproc",
    env_passthrough=("LLM_PYSC2_URL", "LLM_PYSC2_IMAGE", "LLM_PYSC2_REPLAY_DIR", "LLM_PYSC2_RENDER_MODE", "DOCKER_HOST", "DOCKER_CONFIG", "HOME"),
    grading_revision=f"{UPSTREAM_COMMIT}:v{UPSTREAM_VERSION}",
    measurable_here=measurable_here,
    requires_playability=True,
)

__all__ = ["BENCHMARK", "check_ready", "grade", "measurable_here", "summary"]
