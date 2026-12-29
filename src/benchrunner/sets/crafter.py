"""Crafter (ego-centric 2D survival & crafting) benchmark.

Upstream of record: danijar/crafter v1.8.3 (`29507ba8455903d236aa80305c5805911c8d7bed`, MIT).
Its evaluation (README "Evaluation"; `analysis/common.py`, `analysis/read_metrics.py`) scores an
agent over its episodes by the success rate of each of the 22 achievements (percentage of
episodes in which it was unlocked at least once) and by the Crafter score, the geometric mean of
those rates with a 1% offset: `exp(nanmean(log(1 + percents))) - 1` (`compute_scores`). Episodes
run until the player dies or for `length=10000` steps (`crafter.Env` default).

The Crafter score is not a mean over episodes, so it is the summary value `crafter_score` (with
`success_rate_<achievement>` per achievement, `reward` and `length`). The per-case `progress` is
the fraction of the 22 achievements unlocked in that episode; its mean over episodes is the
arithmetic mean of the 22 success rates (as fractions).

`summary` transcribes `compute_success_rates` / `compute_scores` (MIT, danijar/crafter
`analysis/common.py` at the commit above) and the `read_metrics.load_stats` reward, which is
upstream's quirk: an episode's reported "Reward" is its number of unlocked achievements minus 0.9,
not the environment's return (that is kept per case as `return`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .. import episode, score
from ..dataset import Case
from ..envs.crafter import ACHIEVEMENTS, POLICIES, CrafterEnv, check_ready
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

EPISODE_LENGTH = 10000
"""`crafter.Env(length=10000)`: upstream ends every episode here if the player is still alive."""


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Crafter's evaluation over measured episodes: Crafter score, success rates, reward and length."""
    ups = [
        records[c.id].output["upstream"]
        for c in cases
        if c.id in records and records[c.id].output and records[c.id].output.get("upstream")
    ]
    if not ups:
        return {}
    # analysis/common.py::compute_success_rates: 100 * mean over episodes of (achievement count >= 1).
    percents = np.asarray([100.0 * float(np.mean([float(u[f"ach_{name}"]) >= 1.0 for u in ups])) for name in ACHIEVEMENTS])
    # analysis/common.py::compute_scores: geometric mean with an offset of 1%.
    crafter_score = float(np.exp(np.nanmean(np.log(1.0 + percents))) - 1.0)
    unlocks = [sum(float(u[f"ach_{name}"]) >= 1.0 for name in ACHIEVEMENTS) for u in ups]
    out = {
        "crafter_score": crafter_score,
        # analysis/read_metrics.py::load_stats reports `unlocks + health` with health fixed at -0.9 (upstream quirk).
        "reward": float(np.mean([n + -0.9 for n in unlocks])),
        "length": float(np.mean([float(u.get("length", u.get("survived_steps", 0.0))) for u in ups])),
        "mean_achievements": float(np.mean(unlocks)),
    }
    out.update({f"success_rate_{name}": float(p) for name, p in zip(ACHIEVEMENTS, percents, strict=True)})
    return out


SCORER_NOTE = (
    "Episodes are upstream's crafter.Env (default world, 10,000-step length, ends at death) and per-step dynamics, "
    "rewards and achievements come from upstream's own step(). Upstream's headline, the Crafter score (geometric mean of "
    "the 22 achievement success rates, analysis/common.py::compute_scores), is the summary value `crafter_score`; the "
    "summary `reward` reproduces analysis/read_metrics.py (unlocked achievements - 0.9). Per-case `progress` = unlocked "
    "achievements / 22 (its mean is the arithmetic mean of the success rates). Departures: (1) upstream computes success "
    "rates over all episodes of a 1M-step training budget; here they are over the evaluated cases, one fresh world per "
    "case seed (upstream's crafter.Env(seed).reset() world); (2) chunk objects iterate in insertion order instead of "
    "address-hashed set order, removing upstream's run-to-run irreproducibility without changing the dynamics' "
    "distribution; (3) the agent acts through a BenchRunner text rendering of the local 9x7 view, not pixels and not "
    "BALROG's prompts, so numbers are not comparable with BALROG's 2,000-step `progression`."
)


BENCHMARK = episode.episode_benchmark(
    "crafter",
    area="Embodied action",
    make_env=CrafterEnv,
    mission=(
        "Survive and unlock as many of the 22 Crafter survival & crafting achievements as possible "
        "within a partially-observable 2D world using only your ego-centric 9x7 local viewport. "
        "Manage health, food, drink, and energy while gathering wood, stone, coal, iron, and crafting "
        "tools at placed tables and furnaces."
    ),
    dev=tuple(range(100, 140)),
    heldout=tuple(range(200, 280)),
    max_ticks=EPISODE_LENGTH,
    question="Which survival, movement, gathering, or crafting action should you take right now?",
    policies=POLICIES,
    metric="progress",
    scale=score.Scale(floor=0.0, ceiling=1.0),
    licence="MIT",
    summary=summary,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo="danijar/crafter",
        commit="29507ba8455903d236aa80305c5805911c8d7bed",
        dataset_revision="crafter==1.8.3",
        scorer_symbol="analysis/common.py::compute_scores",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "EPISODE_LENGTH", "check_ready", "summary"]
