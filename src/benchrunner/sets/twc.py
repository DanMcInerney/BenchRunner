"""TextWorld Commonsense (TextWorldExpress `twc`): put household items away in their usual places.

Upstream of record: `cognitiveailab/TextWorldExpress` @ `db0e6c09802a9e66ed535fc81155f27b4cd3cbac` ("Release 1.1.0",
Apache-2.0), executed as the byte-identical `textworld-express==1.1.0` wheel (see `envs/twc.py`).

The per-case metric `score` is upstream's normalised score after the episode's last command
(`TWCGame.scala::TWCGameScoring.doScoring`: 1 point per item held, 2 per item in a canonical container, divided by
`2 * items`; `TextWorldExpressEnv.getRunHistory` reports the last step's score as `finalScore`). `success` (upstream's
`tasksuccess`: every item placed) is a secondary metric. TextWorldExpress defines no aggregate beyond these, so the
headline is the plain mean of `score`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.twc import (
    _ASSETS,
    DEFAULT_PROPERTIES,
    DEV,
    ENV_STEP_LIMIT,
    MAX_TICKS,
    RUNTIME,
    TEST,
    TWC,
    check_ready,
    fold,
    gold_action_sequence,
    scenarios,
    tidy,
)
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin

COMMIT = "db0e6c09802a9e66ed535fc81155f27b4cd3cbac"


def _read(_raw: Path):
    for seed, group in scenarios():
        split = "dev" if fold(seed) == "dev" else "heldout"
        payload = {"seed": seed, "fold": fold(seed), **DEFAULT_PROPERTIES, "env_step_limit": ENV_STEP_LIMIT}
        yield Case(f"seed-{seed}", payload, group=group, split=split), {"seed": seed, "split": split}


def _gold_solver(_answers: Mapping[str, Any]) -> Solver:
    """Replay upstream's gold path (`getGoldActionSequence`), skipping the initial `look around` that reset performs."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        seed = int(case.payload["seed"])
        path = gold_action_sequence(seed)
        obs = env.reset(seed)
        for action in path[1:] if path[0] == "look around" else path:
            if not obs.has_actions:
                break
            obs, outcome = env.step(action)
            if outcome.done:
                break
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


SCORER_NOTE = (
    "Each command goes through upstream's TextWorldExpressEnv.step (textworld-express==1.1.0, game 'twc' with "
    "upstream's default parameters: 3 locations, 4 items, no doors, unlimited inventory); the per-case `score` is "
    "upstream's normalised score (TWCGameScoring.doScoring) after the last command and `success` is tasksuccess. "
    "Upstream's termination is kept: done after the 101st counted command (numMoves > envStepLimit=100), at full "
    "score, or on success/failure; unknown commands cost a move and `help` costs none. The agent sees upstream's "
    "observation, look, inventory, task description, score and move count, may send free text, and is offered "
    "validActions (upstream's shuffled order) as its menu. Departures: (1) agent turns are capped at 2 x envStepLimit "
    "= 200 so an agent cannot loop forever on the uncounted `help`; (2) the dev split is the first 36 seeds of the "
    "dev fold; (3) TextWorldExpress publishes no evaluation protocol for TWC (episode count, step budget), so the "
    "environment defaults are used."
)


BENCHMARK = replace(
    episode.episode_benchmark(
        "twc",
        area="Embodied action",
        make_env=TWC,
        mission="Pick up the household items and place them in their usual locations in the environment.",
        question="Which command do you type next?",
        dev=DEV,
        heldout=TEST,
        max_ticks=MAX_TICKS,
        max_parallel=4,
        metric="score",
        scale=score.Scale(floor=0.0, ceiling=1.0),
        policies={"tidy": tidy},
        licence="Apache-2.0",
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_CALLED,
            repo="cognitiveailab/TextWorldExpress",
            commit=COMMIT,
            dataset_revision=RUNTIME,
            scorer_symbol="simulator/src/main/scala/textworldexpress/games/TWCGame.scala::TWCGameScoring.doScoring",
        ),
        scorer_note=SCORER_NOTE,
        check_ready=check_ready,
    ),
    read=_read,
    gold_solver=_gold_solver,
    grading_revision=f"{RUNTIME};jar-sha256={_ASSETS['textworld-express.jar']};envStepLimit={ENV_STEP_LIMIT};gameParams=defaults",
)
