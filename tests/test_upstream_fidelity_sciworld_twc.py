"""Upstream-fidelity evidence for `scienceworld` and `twc` (group `sciworld_twc`).

`tests/fixtures/upstream_fidelity/{scienceworld,twc}.jsonl` were produced by the upstream runtimes themselves
(`scienceworld==1.2.3`, `textworld-express==1.1.0`, each byte-identical to the pinned commit) driven through their own
Python APIs in a clean environment: the oracle path, the oracle path cut one step short, seeded random valid actions,
free and invalid text, and runs to the step limit. Every state records the observation, look, inventory and valid-action
list (as hashes) with upstream's score, move count and completion flag. These tests replay the same commands through the
BenchRunner environments and require identical states, then check the episode score our grader reports.

ScienceWorld is not reproducible across JVM launches (identity-hash ordering feeds its shared random generator), so its
`hashCode=2` probes run both sides with `-XX:hashCode=2`, which upstream turned deterministic over three independent runs,
and its `default` probes compare only the leading states three default-JVM upstream runs agreed on.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchrunner as br
from benchrunner.envs import scienceworld as sw_env
from benchrunner.envs import twc as twc_env
from benchrunner.sets import scienceworld as sw_set

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
SW = br.BENCHMARKS["scienceworld"]
TWC = br.BENCHMARKS["twc"]


def _vectors(name: str) -> tuple[dict, list[dict]]:
    header, *rows = [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return header, rows


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


SW_HEADER, SW_ROWS = _vectors("scienceworld")
TWC_HEADER, TWC_ROWS = _vectors("twc")
SW_EPISODES = [row for row in SW_ROWS if "states" in row]
TWC_EPISODES = [row for row in TWC_ROWS if "states" in row]

sw_runtime = pytest.mark.skipif(
    importlib.util.find_spec("scienceworld") is None or shutil.which("java") is None, reason="requires scienceworld and Java"
)
twc_runtime = pytest.mark.skipif(
    importlib.util.find_spec("textworld_express") is None or shutil.which("java") is None, reason="requires textworld-express and Java"
)


# ---- scienceworld ----


def test_scienceworld_vectors_were_executed_against_the_pinned_upstream():
    assert SW_HEADER["evidence"] == "executed"
    assert (SW_HEADER["upstream_repo"], SW_HEADER["upstream_commit"]) == (SW.upstream.repo, SW.upstream.commit)
    assert SW_HEADER["scorer_symbol"] == SW.upstream.scorer_symbol
    assert Counter(row["jvm"] for row in SW_EPISODES) == {"hashCode=2": 38, "default": 21}
    # Every probe is a real case, and its seed means the task variation upstream ran.
    for row in SW_EPISODES:
        assert sw_env.resolve_seed(row["seed"]) == (row["task"], row["variation"]), row["id"]
        assert row["simplifications"] == sw_env.SIMPLIFICATIONS == "easy"
    # The probes reach every end state: success, failure (-100), the move limit, and an unfinished prefix.
    finals = {(row["states"][-1][4], row["states"][-1][6]) for row in SW_EPISODES if row["jvm"] == "hashCode=2"}
    assert (100, True) in finals and (-100, True) in finals and (0, True) in finals and any(not done for _, done in finals)
    assert any(row["states"][-1][5] > sw_env.ENV_STEP_LIMIT for row in SW_EPISODES)


def test_scienceworld_episode_score_is_the_last_score_with_failure_counted_as_zero():
    # examples/random_agent.py and t5-scienceworld main.py: a negative final score (failure) counts as 0.
    assert [sw_env.episode_score(raw) for raw in (-100, 0, 34, 100)] == [0.0, 0.0, 0.34, 1.0]


def test_scienceworld_case_set_is_every_test_variation_once_plus_one_dev_variation_per_task():
    tasks = {task: (dev, first, end) for task, dev, first, end in sw_env.TASKS}
    assert len(tasks) == 30
    assert sorted(sw_env.HELDOUT_CATALOG) == sorted((task, var) for task, (_, first, end) in tasks.items() for var in range(first, end))
    assert len(sw_env.HELDOUT_CATALOG) == len(set(sw_env.HELDOUT_CATALOG)) == 1819
    assert tuple((task, dev) for task, (dev, _, _) in tasks.items()) == sw_env.DEV_CATALOG
    # Seeds 0-29 and 1000-1059 keep the (task, variation) they named before this protocol was adopted.
    for seed, (task, _, first, _) in zip(range(1000, 1060), [*sw_env.TASKS, *sw_env.TASKS], strict=True):
        assert sw_env.resolve_seed(seed) == (task, first + (seed - 1000) // 30)
    assert SW.max_ticks == sw_env.MAX_TICKS == 2 * sw_env.ENV_STEP_LIMIT == 200


def test_scienceworld_summary_is_the_mean_of_per_task_means():
    cases = [br.Case(f"seed-{i}", {"seed": i, "task": task}) for i, task in enumerate(("boil", "boil", "boil", "melt"))]
    records = {case.id: SimpleNamespace(metrics={"score": value}) for case, value in zip(cases, (1.0, 0.0, 0.5, 0.25), strict=True)}
    out = sw_set.summary(cases, {}, records)
    assert out == {"score_boil": pytest.approx(0.5), "score_melt": pytest.approx(0.25), "average": pytest.approx(0.375)}
    assert sw_set.summary(cases, {}, {}) == {}


@sw_runtime
def test_scienceworld_catalog_matches_upstreams_variation_splits():
    jvm = sw_env._Jvm(sw_env.ENV_STEP_LIMIT)
    try:
        env = jvm.env
        assert set(env.get_task_names()) == set(sw_env.TASK_NAMES)
        for task, dev, first, end in sw_env.TASKS:
            env.load(task, 0, "")
            assert env.get_max_variations(task) == end, task
            assert list(env.get_variations_test()) == list(range(first, end)), task
            assert min(env.get_variations_dev()) == dev, task
    finally:
        jvm.close()


def _sw_state(env: sw_env.ScienceWorld, obs: br.Observation, done: bool) -> list:
    data = obs.data
    return [
        _h(data["observation"]),
        _h(data["look"]),
        _h(data["inv"]),
        _h(json.dumps(list(env.valid_actions()))),
        data["score"],
        data["moves"],
        done,
    ]


@sw_runtime
@pytest.mark.xdist_group("scienceworld_jvm")
@pytest.mark.parametrize("probe", SW_EPISODES, ids=[row["id"] for row in SW_EPISODES])
def test_scienceworld_replays_upstreams_states_step_by_step(probe):
    if probe["jvm"] == "hashCode=2":
        _replay_scienceworld(probe, ("-XX:hashCode=2",))  # deterministic on both sides: one launch, exact
        return
    # Upstream is not reproducible across default-JVM launches, and neither is a faithful adapter: the recorded states
    # are the prefix three upstream launches agreed on, which a fourth launch usually, not always, repeats. Reaching
    # that trajectory in one of three fresh launches is the claim; an adapter that steps differently reaches it in none.
    for attempt in range(3):
        try:
            _replay_scienceworld(probe, ())
            return
        except AssertionError:
            if attempt == 2:
                raise


def _replay_scienceworld(probe, options):
    with sw_env.ScienceWorld(jvm_options=options) as env:
        obs = env.reset(probe["seed"])
        assert _h(obs.data["taskDesc"]) == probe["task_desc"]
        assert obs.data["simplificationStr"] == probe["simplifications"]
        assert _sw_state(env, obs, False) == probe["states"][0]
        done = False
        for index, (action, expected) in enumerate(zip(probe["actions"], probe["states"][1:], strict=True), start=1):
            assert [choice.id for choice in obs.menu] == list(env.valid_actions()) and obs.open_action
            obs, outcome = env.step(action)
            done = outcome.done
            assert _sw_state(env, obs, done) == expected, f"{probe['id']} diverged at step {index} ({action!r})"
            assert outcome.reward == pytest.approx(sw_env.episode_score(expected[4]))
        final = probe["states"][-1][4]
        assert env.metrics()["score"] == pytest.approx(sw_env.episode_score(final))
        assert env.metrics()["raw_score"] == final
        if done:
            assert obs.menu == () and not obs.open_action
            assert outcome.success is (final >= 100)
            with pytest.raises(ValueError, match="not active"):
                env.step("look around")


@sw_runtime
@pytest.mark.xdist_group("scienceworld_jvm")
def test_scienceworld_uninformed_solver_grades_to_a_finite_score():
    case = br.Case("seed-2", {"seed": 2})
    with sw_env.ScienceWorld() as env:
        result = br.episode.uninformed_episode_solver().solve_episode(case, env, mission=SW.mission, question=SW.question, max_ticks=25)
    graded = SW.grade(case, result.output, {"seed": 2, "split": "dev"})
    assert math.isfinite(graded["score"]) and 0.0 <= graded["score"] <= 1.0


# ---- twc ----


def test_twc_vectors_were_executed_against_the_pinned_upstream():
    assert TWC_HEADER["evidence"] == "executed"
    assert (TWC_HEADER["upstream_repo"], TWC_HEADER["upstream_commit"]) == (TWC.upstream.repo, TWC.upstream.commit)
    assert TWC_HEADER["scorer_symbol"] == TWC.upstream.scorer_symbol
    folds = next(row for row in TWC_ROWS if row["id"] == "folds")["folds"]
    # The cases are the first 36 seeds of upstream's dev fold and its whole test fold.
    assert folds["dev"] == [10000, 10999, 1000] and (twc_env.DEV.start, twc_env.DEV.stop) == (10000, 10036)
    assert folds["test"] == [20000, 20999, 1000] and (twc_env.TEST.start, twc_env.TEST.stop) == (20000, 21000)
    for row in TWC_EPISODES:
        expected = {**twc_env.DEFAULT_PROPERTIES, "seed": row["seed"], "gameSet": 2 if row["fold"] == "dev" else 3}
        assert row["properties"] == expected and twc_env.fold(row["seed"]) == row["fold"]
    finals = {tuple(row["states"][-1][4:6]) for row in TWC_EPISODES}
    assert (1.0, 8.0) in finals and (0.875, 7.0) in finals and (0.25, 2.0) in finals and (0.0, 0.0) in finals


@pytest.fixture(scope="module")
def twc_env_shared():
    env = twc_env.TWC()
    yield env
    env.close()


def _twc_state(env: twc_env.TWC, obs: br.Observation) -> list:
    data = obs.data
    return [
        _h(data["observation"]),
        _h(data["look"]),
        _h(data["inventory"]),
        _h(json.dumps(list(env.valid_actions()))),
        data["score"],
        data["scoreRaw"],
        data["reward"],
        data["numMoves"],
        data["tasksuccess"],
        data["taskfailure"],
        data["done"],
    ]


@twc_runtime
@pytest.mark.parametrize("probe", TWC_EPISODES, ids=[row["id"] for row in TWC_EPISODES])
def test_twc_replays_upstreams_states_step_by_step(probe, twc_env_shared):
    env = twc_env_shared
    obs = env.reset(probe["seed"])
    assert _h(obs.data["taskDescription"]) == probe["task_desc"]
    assert _twc_state(env, obs) == probe["states"][0]
    outcome = None
    for index, (action, expected) in enumerate(zip(probe["actions"], probe["states"][1:], strict=True), start=1):
        assert [choice.id for choice in obs.menu] == list(env.valid_actions()) and obs.open_action
        obs, outcome = env.step(action)
        assert _twc_state(env, obs) == expected, f"{probe['id']} diverged at step {index} ({action!r})"
        assert outcome.reward == expected[4] and outcome.done == expected[10]
    final = probe["states"][-1]
    assert env.metrics() == {"score": final[4], "score_raw": final[5], "success": float(final[8]), "moves": float(final[7])}
    if final[10]:
        assert obs.menu == () and not obs.open_action and outcome.success is final[8]
        with pytest.raises(ValueError, match="not active"):
            env.step("look around")
        record = {"score": 0.0, "success": True, "ticks": len(probe["actions"]), "upstream": env.metrics()}
        graded = TWC.grade(br.Case(f"seed-{probe['seed']}", {"seed": probe["seed"]}), record, {})
        assert graded["score"] == final[4] and graded["success"] == float(final[8])


@twc_runtime
def test_twc_oracle_path_is_upstreams_and_reaches_full_score(twc_env_shared):
    path = twc_env.gold_action_sequence(20999)
    assert path[0] == "look around"
    twc_env_shared.reset(20999)
    for action in path[1:]:
        _, outcome = twc_env_shared.step(action)
        if outcome.done:
            break
    assert outcome.done and outcome.success and twc_env_shared.metrics()["score"] == 1.0


@twc_runtime
def test_twc_ingest_reads_upstream_folds_without_answer_keys(tmp_path):
    rows = list(TWC.read(tmp_path))
    assert Counter(case.split for case, _ in rows) == {"dev": 36, "heldout": 1000}
    assert [case.id for case, _ in rows] == [f"seed-{seed}" for seed in (*twc_env.DEV, *twc_env.TEST)]
    assert all(set(key) == {"seed", "split"} for _, key in rows)
    assert all(case.payload["numItemsToPutAway"] == 4 and case.payload["env_step_limit"] == 100 for case, _ in rows)
