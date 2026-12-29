"""Hanabi (OpenSpiel 2-player cooperative partial-observability card game) benchmark.

Upstream of record: google-deepmind/open_spiel v2.0.2 (`d7c4fc2dac825cb34b50131042a151b43c12edc5`),
game `hanabi` (`open_spiel/games/hanabi/hanabi.cc`), which wraps the Hanabi Learning Environment
at `54e7959` (pinned by OpenSpiel's `open_spiel/scripts/install.sh`). Per game, upstream's score is
`OpenSpielHanabiState::Returns()` = HLE `HanabiState::Score()`: the fireworks sum, or 0 after the
third life token is lost. The Hanabi Challenge (Bard et al. 2020) reports the mean of that score
out of 25 over games, with the share of perfect games; `summary` gives both (`mean_score`,
`perfect_rate`). The per-case `score` is upstream's score divided by 25, so its mean is
`mean_score / 25`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.hanabi import POLICIES, Hanabi, check_ready
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Hanabi Challenge headline over measured games: mean upstream score out of 25 and perfect-game share."""
    ups = [
        records[c.id].output["upstream"]
        for c in cases
        if c.id in records and records[c.id].output and records[c.id].output.get("upstream")
    ]
    if not ups:
        return {}
    n = len(ups)
    return {
        "mean_score": sum(float(u["hle_score"]) for u in ups) / n,
        "perfect_rate": sum(float(u["perfect"]) for u in ups) / n,
        "bombed_out_rate": sum(float(u["bombed_out"]) for u in ups) / n,
        "mean_fireworks": sum(float(u["fireworks"]) for u in ups) / n,
    }


SCORER_NOTE = (
    "Per game, upstream's own score is called: OpenSpiel `returns()` = HLE `HanabiState::Score()`, the fireworks "
    "sum or 0 after losing the third life token. Per-case `score` = that score / 25; the Hanabi Challenge headline "
    "(mean score out of 25) is the summary value `mean_score`, with `perfect_rate`. Departures from published "
    "Hanabi results, by design of this interface: (1) the agent plays Seat 0 with a fixed BenchRunner rule-based "
    "partner at Seat 1, neither self-play nor the Hanabi Challenge ad-hoc partner pool, so scores are not "
    "comparable with published self-play or ad-hoc numbers; (2) the agent sees a text rendering of "
    "`observation_string(0)` with annotations derived only from it (playable / known-dead flags); (3) deals come from "
    "OpenSpiel chance outcomes sampled with a NumPy generator seeded by the case seed, not from HLE's own seed."
)


BENCHMARK = episode.episode_benchmark(
    "hanabi",
    area="Games and contests",
    make_env=Hanabi,
    mission=(
        "Play 2-player cooperative Hanabi as Seat 0 with a deterministic partner (Seat 1). "
        "You can see your partner's cards but NOT your own; you learn about your own hand solely through "
        "hints. Build the five color fireworks (R, Y, G, W, B) in order from rank 1 to 5 (max 25 points) "
        "using 8 shared info tokens and 3 life tokens — losing all 3 life tokens ends the game with score 0."
    ),
    dev=tuple(range(100, 140)),
    heldout=tuple(range(200, 280)),
    max_ticks=80,
    question="Which Hanabi action (play, discard, or hint your partner) best advances the cooperative fireworks?",
    policies=POLICIES,
    metric="score",
    scale=score.Scale(floor=0.0, ceiling=1.0),
    licence="Apache-2.0",
    summary=_summary,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo="google-deepmind/open_spiel",
        commit="d7c4fc2dac825cb34b50131042a151b43c12edc5",
        dataset_revision="open-spiel==2.0.2/hanabi-2p",
        scorer_symbol="open_spiel/games/hanabi/hanabi.cc::OpenSpielHanabiState::Returns",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

__all__ = ["BENCHMARK", "check_ready"]
