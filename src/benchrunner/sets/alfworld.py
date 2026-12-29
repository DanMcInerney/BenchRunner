"""ALFWorld household text games, played and scored as upstream's TextWorld evaluation does.

Upstream of record: alfworld/alfworld@1558ba46d078279ecb4c5d33a6cdffc96714a2d2 (MIT). The environment is
`alfworld/agents/environment/alfred_tw_env.py::AlfredTWEnv` (loaded by `envs/alfworld.py`); the evaluation loop
is `alfworld/agents/eval/evaluate_dagger.py::evaluate_dagger`, driven per split by `scripts/run_eval.py`:
a game scores `max` over steps of the change in `infos["won"]`, i.e. 1 if it is won within
`max_nb_steps_per_episode` (50) steps, else 0, and each split reports `average_points`, the mean over its games.
The splits are `json_2.1.1/valid_seen` (140 games, "eval_in_distribution", BenchRunner `dev`) and
`json_2.1.1/valid_unseen` (134 games, "eval_out_of_distribution", BenchRunner `heldout`).
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import episode, native
from ..dataset import Case, Source
from ..envs.alfworld import MAX_STEPS, POLICIES, SPLITS, UPSTREAM_COMMIT, ZIP_NAME, ALFWorld, check_ready, list_games
from ..runner import Record
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin

RELEASE = "0.4.2"
SOURCES: tuple[Source, ...] = (
    Source(
        file=ZIP_NAME,
        url=f"https://github.com/alfworld/alfworld/releases/download/{RELEASE}/{ZIP_NAME}",
        sha256="5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf",
    ),
)
DEV = tuple(range(140))
HELDOUT = tuple(range(1000, 1134))

SCORER_NOTE = (
    "Per case: success = upstream's infos['won'] within 50 steps (evaluate_dagger's game points); the headline per "
    "split is the summary's average_points_valid_seen (dev, 140 games) and average_points_valid_unseen (heldout, 134 "
    "games), each the plain mean of success. TextWorld 1.8.0 executes the PDDL game with ALFWorld's evaluation "
    "wrappers and a 50-step limit. (1) BenchRunner adds its mission/question framing and lists "
    "the admissible commands as the menu (upstream returns them in infos), and withholds infos['extra.gamefile'], "
    "whose path names the task; free-text commands are accepted, and an inadmissible one returns 'Nothing happens.' "
    "and uses a step, as upstream; (2) no goal-condition rate: AlfredTWEnv reports none (evaluate_dagger records 0.0 "
    "for text games); (3) rates over a partial split or with unmeasured trials divide by the graded games; "
    "(4) data is release 0.4.2's json_2.1.3; the pinned commit's alfworld-download fetches json_2.1.2, identical for "
    "every evaluation game except 134 stored expert walkthroughs, which agents never see."
)


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """run_eval.py's per-split `average_points` over the graded games."""
    out: dict[str, float] = {}
    for split, folder in SPLITS.items():
        points = [float(records[c.id].metrics["success"]) for c in cases if c.split == split and c.id in records]
        if points:
            out[f"average_points_{folder}"] = sum(points) / len(points)
    return out


def _read(raw: Path):
    """Seed cases (ids unchanged); the key carries each game's path and upstream's expert walkthrough for `check`."""
    games = list_games(raw.parent)
    with zipfile.ZipFile(raw / ZIP_NAME) as zf:
        for case, answer in episode.seed_cases(DEV, HELDOUT):
            game = games[case.split][answer["seed"] % 1000]
            yield case, {**answer, "game": game, "walkthrough": json.loads(zf.read(game))["walkthrough"]}


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling check: replay the expert walkthrough stored in the game file (`PddlEnv.walkthrough`)."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        env.reset(int(case.payload["seed"]))
        for command in answers[case.id]["walkthrough"]:
            _, outcome = env.step(command)
            if outcome.done:
                break
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


BENCHMARK = replace(
    episode.episode_benchmark(
        "alfworld",
        area="Embodied action",
        environment_revision=native.revision("alfworld"),
        make_env=ALFWorld,
        mission=(
            "Complete the household task stated in the ALFWorld text game by sending one text command per step. "
            "The admissible commands are listed; any other command returns \"Nothing happens.\" and still uses a step."
        ),
        dev=DEV,
        heldout=HELDOUT,
        max_ticks=MAX_STEPS,
        question="Which command do you send next?",
        policies=POLICIES,
        metric="success",
        sources=SOURCES,
        licence="MIT",
        summary=_summary,
        scorer_note=SCORER_NOTE,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="alfworld/alfworld",
            commit=UPSTREAM_COMMIT,
            dataset_revision="json_2.1.3_tw-pddl",
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="alfworld/agents/environment/alfred_tw_env.py::AlfredTWEnv",
        ),
        check_ready=native.ready("alfworld", check_ready),
    ),
    read=_read,
    gold_solver=_gold_solver,
)

__all__ = ["BENCHMARK", "RELEASE", "SOURCES", "check_ready", "list_games"]
