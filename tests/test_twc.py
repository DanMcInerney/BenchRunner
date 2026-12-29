"""TextWorld Commonsense contract on upstream's own TextWorldExpressEnv (development seeds only).

Step-by-step agreement with upstream's runtime is replayed in test_upstream_fidelity_sciworld_twc.py.
"""

from __future__ import annotations

import importlib.util
import shutil
from contextlib import closing

import pytest

import benchrunner as br
from benchrunner.envs import twc

TASK = br.BENCHMARKS["twc"]
requires_simulator = pytest.mark.skipif(
    not importlib.util.find_spec("textworld_express") or not shutil.which("java"), reason="requires the science extra and Java"
)
# Upstream's oracle path for dev seed 10000 (default game: 3 rooms, 4 items), without its leading "look around".
WALKTHROUGH = (
    "take dirty azure dress",
    "put dirty azure dress in laundry basket",
    "move north",
    "take dirty whisk",
    "take rotten yellow apple",
    "take dirty brown bra",
    "open dishwasher",
    "put dirty whisk in dishwasher",
    "open trash can",
    "put rotten yellow apple in trash can",
    "move south",
    "put dirty brown bra in laundry basket",
)


def test_registry_scores_upstreams_normalised_score_on_upstream_folds():
    assert TASK.metric == "score"
    assert TASK.scale.ceiling == 1.0 and TASK.scale.floor == 0.0 and TASK.scale.pass_value is None
    assert TASK.max_ticks == twc.MAX_TICKS == 2 * twc.ENV_STEP_LIMIT == 200
    assert TASK.max_parallel == 4
    assert TASK.upstream.provenance is br.ProvenanceClass.UPSTREAM_CALLED
    assert TASK.upstream.commit == "db0e6c09802a9e66ed535fc81155f27b4cd3cbac"
    assert TASK.upstream.scorer_symbol == "simulator/src/main/scala/textworldexpress/games/TWCGame.scala::TWCGameScoring.doScoring"
    assert "textworld-express==1.1.0" in TASK.grading_revision and "envStepLimit=100" in TASK.grading_revision
    assert twc.DEFAULT_PROPERTIES == {"numLocations": 3, "numItemsToPutAway": 4, "includeDoors": 0, "limitInventorySize": 0}
    assert [twc.fold(seed) for seed in (10000, 10035, 20000, 20999)] == ["dev", "dev", "test", "test"]
    for seed in (-1, 0, 9999, 10036, 19999, 21000):
        with pytest.raises(ValueError, match="unknown twc"):
            twc.fold(seed)


@requires_simulator
def test_scenario_groups_are_distinct_and_reproduce_without_answer_keys(tmp_path):
    # Inspect only generated metadata. No action or answer is requested on the test fold.
    rows = list(TASK.read(tmp_path))
    assert len(rows) == len({case.group for case, _ in rows}) == 1036
    assert sum(case.split == "dev" for case, _ in rows) == 36
    assert all(set(case.payload) == {"seed", "fold", "env_step_limit", *twc.DEFAULT_PROPERTIES} for case, _ in rows)
    assert all(set(key) == {"seed", "split"} for _, key in rows)
    assert rows[0][0].group == "house-a0b960845760bb62"


@requires_simulator
def test_episode_scores_partial_credit_ends_on_full_score_and_rejects_stale_commands():
    with closing(twc.TWC()) as env:
        initial = obs = env.reset(10000)
        assert "laundry room" in obs.data["look"] and "To the North you see the kitchen" in obs.data["look"]
        assert obs.open_action and obs.progress == 0.0
        scores = []
        for command in WALKTHROUGH:
            assert command in [choice.id for choice in obs.menu]
            obs, result = env.step(command)
            scores.append(result.reward)
        # 1 point per item held, 2 per item placed, normalised by 2 x 4 items.
        assert scores == [0.125, 0.25, 0.25, 0.375, 0.5, 0.625, 0.625, 0.75, 0.75, 0.875, 0.875, 1.0]
        assert result.done and result.success and not obs.menu and not obs.open_action
        assert env.metrics() == {"score": 1.0, "score_raw": 8.0, "success": 1.0, "moves": 12.0}
        with pytest.raises(ValueError, match="not active"):
            env.step("look around")
        assert env.reset(10000) == initial

        # `help` and unknown commands: upstream answers both; only the unknown one costs a move.
        obs, result = env.step("help")
        assert obs.data["observation"] == obs.data["taskDescription"] and obs.data["numMoves"] == 0
        obs, result = env.step("fly to the moon")
        assert obs.data["observation"] == "Unknown action: I'm not sure what you mean." and obs.data["numMoves"] == 1

        # Collect every item but put nothing away: half credit when upstream's 100-move limit ends the game.
        trial = br.episode.Trial(env, 10000, TASK.max_ticks)
        trial.reset(10000)
        for command in ("take dirty azure dress", "move north", "take dirty whisk", "take rotten yellow apple", "take dirty brown bra"):
            trial.step(command)
        while not trial.done:
            obs, outcome = trial.step("inventory")
        assert outcome.done and outcome.success is False and not obs.menu
        assert len(trial.trace) == twc.ENV_STEP_LIMIT + 1
        output = trial.result(br.SolveResult(output={"score": 1.0, "success": True})).output
        grades = TASK.grade(br.Case("demo", {"seed": 10000}), output, {})
        assert grades[TASK.metric] == 0.5 and grades["success"] == 0 and grades["ticks"] == 101


def test_unexpected_starting_state_is_misconfigured_not_a_failed_game():
    class Broken:
        def reset(self, **_kwargs):
            return "", {"score": 0.0, "tasksuccess": False, "taskfailure": False}

        def getGenerationProperties(self):
            return {**twc.DEFAULT_PROPERTIES, "numItemsToPutAway": 2, "seed": 10000, "gameSet": 2}

    with pytest.raises(br.Misconfigured, match="starting state"):
        twc._reset(Broken(), 10000)
