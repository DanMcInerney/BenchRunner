"""Upstream-fidelity golden vectors for the simulator episode benchmarks (`envs_sim` group).

Each fixture under `tests/fixtures/upstream_fidelity/` was produced by driving the upstream simulator
directly (no BenchRunner code, isolated venv) on probe episodes; these tests drive BenchRunner's adapter on
the same seeds and action sequences and require the same transitions, rewards, termination and final metric.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner import episode
from benchrunner.dataset import Case

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"


def _fixture(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pin = br.BENCHMARKS[name].upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    return header, rows


def _needs(*modules: str):
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    return pytest.mark.skipif(bool(missing), reason=f"requires {', '.join(missing)}")


def _graded(name: str, seed: int, output: dict[str, Any]) -> dict[str, float]:
    bench = br.BENCHMARKS[name]
    case = Case(id=f"seed-{seed}", payload={"seed": seed}, group=f"seed-{seed}", split="dev")
    return dict(bench.grade(case, output, {"seed": seed, "split": "dev"}))


# ---------------------------------------------------------------------------
# hanabi: OpenSpiel `returns()` = HLE `HanabiState::Score()` (0 after bombing out)
# ---------------------------------------------------------------------------


@_needs("pyspiel")
def test_hanabi_reproduces_openspiel_returns_on_every_golden_game():
    from benchrunner.envs.hanabi import Hanabi

    header, rows = _fixture("hanabi")
    assert header["evidence"] == "executed" and len(rows) == 41
    bombed_with_fireworks = 0
    for row in rows:
        env = Hanabi()
        obs = env.reset(row["seed"])
        trace_rewards = []
        for choice in row["agent_choices"]:
            assert choice in {c.id for c in obs.menu}, row["id"]
            obs, outcome = env.step(choice)
            trace_rewards.append(outcome.reward)
        assert obs.menu == () and outcome.done, row["id"]
        # Same moves (chance outcomes included) as upstream replayed from the seed alone.
        assert [int(a) for a in env._state.history()] == row["history"], row["id"]
        assert env._state.is_terminal() is row["terminal"] is True
        metrics = env.metrics()
        assert metrics["hle_score"] == row["returns"] == sum(row["move_rewards"]), row["id"]
        assert metrics["score"] == row["returns"] / 25.0
        assert metrics["fireworks"] == row["fireworks"] and metrics["life_tokens"] == row["life_tokens"]
        assert metrics["bombed_out"] == float(row["life_tokens"] == 0)
        if row["life_tokens"] == 0:
            assert row["returns"] == 0.0  # upstream's bomb-out rule, whatever the fireworks
            bombed_with_fireworks += row["fireworks"] > 0
        # The terminal outcome carries the same value the grader reads.
        assert trace_rewards[-1] == row["returns"] / 25.0
        graded = _graded("hanabi", row["seed"], {"score": trace_rewards[-1], "success": outcome.success, "ticks": len(trace_rewards), "upstream": metrics})
        assert graded["score"] == row["returns"] / 25.0
        assert graded["success"] == float(row["returns"] == 25.0)
    assert bombed_with_fireworks >= 10


@_needs("pyspiel")
def test_hanabi_summary_is_the_hanabi_challenge_mean_score_and_horizon_never_truncates():
    import pyspiel

    _header, rows = _fixture("hanabi")
    bench = br.BENCHMARKS["hanabi"]
    cases = [Case(id=r["id"], payload={"seed": r["seed"]}, group=r["id"], split="dev") for r in rows]
    records = {
        r["id"]: br.Record(
            case=r["id"],
            status=br.Status.ANSWERED,
            output={"upstream": {"hle_score": r["returns"], "perfect": float(r["returns"] == 25), "bombed_out": float(r["life_tokens"] == 0), "fireworks": r["fireworks"]}},
        )
        for r in rows
    }
    summ = bench.summary(cases, {}, records)
    assert summ["mean_score"] == pytest.approx(sum(r["returns"] for r in rows) / len(rows))
    assert summ["bombed_out_rate"] == pytest.approx(sum(r["life_tokens"] == 0 for r in rows) / len(rows))
    assert summ["perfect_rate"] == 0.0
    # Upstream's longest game is 118 player moves (both seats), so the agent never meets the 80-tick cap.
    assert pyspiel.load_game("hanabi", {"players": 2}).max_game_length() == 118
    assert bench.max_ticks * 2 > 118 + 1
    assert "mean_score" in bench.scorer_note and "partner" in bench.scorer_note


# ---------------------------------------------------------------------------
# crafter: upstream crafter.Env dynamics + analysis/common.py Crafter score
# ---------------------------------------------------------------------------

_CRAFTER_ACTIONS = "0123456789abcdefg"


@_needs("crafter")
def test_crafter_steps_match_upstream_env_and_summary_matches_upstream_analysis():
    from benchrunner.envs.crafter import ACHIEVEMENTS, ACTION_SPECS, CrafterEnv
    from benchrunner.sets import crafter as crafter_set

    header, rows = _fixture("crafter")
    assert header["evidence"] == "executed"
    episodes = [r for r in rows if not r["id"].startswith("eval-")]
    evals = [r for r in rows if r["id"].startswith("eval-")]
    assert len(episodes) == 24 and len(evals) == 3
    by_id: dict[str, dict[str, float]] = {}
    for row in episodes:
        env = CrafterEnv()
        obs = env.reset(row["seed"])
        expected_return = 0.0
        for i, ch in enumerate(row["actions"]):
            assert obs.menu, row["id"]
            obs, outcome = env.step(ACTION_SPECS[_CRAFTER_ACTIONS.index(ch)][0])
            expected_return += row["rewards"].get(str(i), 0.0)
            assert env._return == expected_return, (row["id"], i)
            assert outcome.done is (i == row["length"] - 1), (row["id"], i)
        assert row["done"] and obs.menu == ()
        metrics = env.metrics()
        unlocked = {k for k, v in row["achievements"].items() if v >= 1}
        assert {a for a in ACHIEVEMENTS if metrics[f"ach_{a}"] == 1.0} == unlocked, row["id"]
        assert metrics["progress"] == len(unlocked) / 22.0 and metrics["length"] == row["length"]
        assert episode.grade_episode(Case(id=row["id"], payload={"seed": row["seed"]}), {"score": metrics["progress"], "upstream": metrics}, None, metric="progress")["progress"] == len(unlocked) / 22.0
        by_id[row["id"]] = metrics

    for ev in evals:
        ids = ev["episodes"]
        cases = [Case(id=i, payload={}, group=i, split="dev") for i in ids]
        records = {i: br.Record(case=i, status=br.Status.ANSWERED, output={"upstream": by_id[i]}) for i in ids}
        summ = crafter_set.summary(cases, {}, records)
        assert summ["crafter_score"] == pytest.approx(ev["crafter_score"], abs=1e-12), ev["id"]
        assert summ["reward"] == pytest.approx(ev["reward"], abs=1e-12)
        assert summ["length"] == pytest.approx(ev["length"], abs=1e-12)
        for task, pct in zip(ev["tasks"], ev["percents"], strict=True):
            assert summ[f"success_rate_{task}"] == pytest.approx(pct, abs=1e-12)


def test_crafter_runs_upstream_episode_length():
    from benchrunner.sets import crafter as crafter_set

    bench = br.BENCHMARKS["crafter"]
    assert bench.max_ticks == crafter_set.EPISODE_LENGTH == 10000
    assert bench.metric == "progress" and "crafter_score" in bench.scorer_note


# ---------------------------------------------------------------------------
# Robotics adapters (metaworld, dm_control, gym_robotics): replay the probe policies, compare per tick
# ---------------------------------------------------------------------------


def _robot_choice(policies: dict[str, Any], policy: str, env: Any, obs: Any, rng: Any) -> str:
    """The probe policies the fixtures were recorded with (`scripts/robot_adapter_probes.py`)."""
    import numpy as np

    if policy == "random_vec":
        lo = np.asarray(obs.data["action_low"], dtype=np.float64)
        hi = np.asarray(obs.data["action_high"], dtype=np.float64)
        return "vec:" + json.dumps([round(float(x), 4) for x in rng.uniform(lo, hi)])
    return policies[policy](env, obs)


def _replay_robot_episode(env_cls: Any, policies: dict[str, Any], row: dict[str, Any]) -> tuple[Any, list[float], Any]:
    import numpy as np

    env = env_cls()
    try:
        obs = env.reset(row["seed"])
        rng = np.random.default_rng(row["seed"] + 7919)
        returns: list[float] = []
        outcome = None
        while obs.menu:
            obs, outcome = env.step(_robot_choice(policies, row["policy"], env, obs, rng))
            returns.append(float(env._episode_return))
            if outcome.done:
                break
        return env.metrics(), returns, outcome
    finally:
        env.close()


@_needs("metaworld", "mujoco")
def test_metaworld_episodes_and_summary_match_upstream_evaluation():
    from benchrunner.envs.metaworld import POLICIES, MetaWorldEnv

    header, rows = _fixture("metaworld")
    assert header["evidence"] == "executed"
    episodes = [r for r in rows if not r["id"].startswith("evaluation-")]
    (ev,) = [r for r in rows if r["id"].startswith("evaluation-")]
    assert len(episodes) == 62
    bench = br.BENCHMARKS["metaworld"]
    measured: dict[str, dict[str, float]] = {}
    for row in episodes:
        metrics, returns, outcome = _replay_robot_episode(MetaWorldEnv, POLICIES, row)
        assert returns == pytest.approx(row["tick_returns"], abs=1e-5), row["id"]
        assert metrics["success"] == row["success"] and outcome.success is bool(row["success"]), row["id"]
        assert metrics["physics_steps"] == row["episode_length"] and metrics["episode_return"] == pytest.approx(row["episode_return"], abs=1e-6)
        # Upstream ends the episode at the first success, else truncates at 500 steps.
        assert row["terminated"] is bool(row["success"]) and row["truncated"] is (not row["success"])
        assert _graded("metaworld", row["seed"], {"score": outcome.reward, "success": outcome.success, "upstream": metrics})["success"] == row["success"]
        if row["policy"] == "toward_goal":
            measured[row["id"]] = metrics

    ids = sorted(measured)
    task_of = {r["id"]: r["task"] for r in episodes}
    cases = [Case(id=i, payload={"seed": int(i.split("-")[0][4:]), "task": task_of[i]}, group=i, split="dev") for i in ids]
    records = {i: br.Record(case=i, status=br.Status.ANSWERED, output={"upstream": measured[i]}) for i in ids}
    summ = bench.summary(cases, {}, records)
    assert summ["mean_success_rate"] == pytest.approx(ev["mean_success_rate"], abs=1e-12)
    assert summ["mean_returns"] == pytest.approx(ev["mean_returns"], abs=1e-6)
    mt10 = [rate for task, rate in ev["success_rate_per_task"].items() if task in {"reach-v3", "push-v3", "pick-place-v3", "door-open-v3", "drawer-open-v3", "drawer-close-v3", "button-press-topdown-v3", "peg-insert-side-v3", "window-open-v3", "window-close-v3"}]
    assert summ["mt10_mean_success_rate"] == pytest.approx(sum(mt10) / 10, abs=1e-12)
    # Macro, not micro: duplicating one task's episode must not move the headline.
    dup = Case(id="dup", payload={"seed": 50, "task": cases[0].payload["task"]}, group="dup", split="dev")
    summ2 = bench.summary([*cases, dup], {}, {**records, "dup": records[ids[0]]})
    assert summ2["mean_success_rate"] == pytest.approx(summ["mean_success_rate"], abs=1e-12)


@_needs("dm_control", "mujoco")
def test_dm_control_episode_returns_match_upstream_suite():
    from benchrunner.envs.dm_control import POLICIES, TASKS, DMControlEnv

    header, rows = _fixture("dm_control")
    assert header["evidence"] == "executed" and len(rows) == 58
    assert {r["task"] for r in rows} == {f"{d}/{t}" for d, t in TASKS}
    for row in rows:
        metrics, returns, outcome = _replay_robot_episode(DMControlEnv, POLICIES, row)
        assert returns == pytest.approx(row["tick_returns"], abs=1e-5), row["id"]
        assert row["last"] and row["steps"] == metrics["physics_steps"] == 1000
        assert metrics["dmc_return_1000"] == pytest.approx(row["episode_return"], abs=1e-9)
        expected = row["episode_return"] / 1000.0
        assert outcome.done and outcome.reward == pytest.approx(expected, abs=1e-12)
        graded = _graded("dm_control", row["seed"], {"score": outcome.reward, "success": outcome.success, "upstream": metrics})
        assert graded["score"] == pytest.approx(expected, abs=1e-12), row["id"]


@_needs("gymnasium_robotics", "mujoco")
def test_gym_robotics_episodes_match_upstream_success_protocol():
    from benchrunner.envs.gym_robotics import POLICIES, TASKS, GymRoboticsEnv

    header, rows = _fixture("gym_robotics")
    assert header["evidence"] == "executed" and len(rows) == 47
    assert {r["task"] for r in rows} == {t.env_id for t in TASKS}
    # mj_envs evaluate_success thresholds (door/hammer/relocate > 25, pen > 20); Fetch has none (final-step flag).
    assert {t.env_id: t.min_goal_steps for t in TASKS} == {
        "FetchReach-v4": None, "FetchPush-v4": None, "FetchSlide-v4": None, "FetchPickAndPlace-v4": None,
        "AdroitHandDoor-v1": 25, "AdroitHandHammer-v1": 25, "AdroitHandPen-v1": 20, "AdroitHandRelocate-v1": 25,
    }
    pen = {r["goal_steps"]: r["success"] for r in rows if r["task"] == "AdroitHandPen-v1"}
    assert pen[20] == 0.0 and pen[21] == 1.0  # the boundary of `> 20` is exercised by real upstream episodes
    assert any(r["goal_steps"] > 0 and r["final_flag"] == 0.0 and r["task"].startswith("Fetch") for r in rows)
    for row in rows:
        metrics, returns, outcome = _replay_robot_episode(GymRoboticsEnv, POLICIES, row)
        assert returns == pytest.approx(row["tick_returns"], abs=1e-5), row["id"]
        assert row["truncated"] and not row["terminated"] and metrics["physics_steps"] == row["steps"]
        assert metrics["goal_steps"] == row["goal_steps"] and metrics["final_success"] == row["final_flag"], row["id"]
        assert outcome.done and outcome.success == bool(row["success"]) and outcome.reward == row["success"], row["id"]
        graded = _graded("gym_robotics", row["seed"], {"score": outcome.reward, "success": outcome.success, "upstream": metrics})
        assert graded["score"] == row["success"], row["id"]


# ---------------------------------------------------------------------------
# driving: highway-env `AbstractEnv.step` rewards; score = episode return / layout normaliser
# ---------------------------------------------------------------------------


@_needs("highway_env", "gymnasium")
def test_driving_steps_match_upstream_highway_env_and_score_is_normalised_return():
    from benchrunner.envs.driving import LAYOUTS, Driving

    header, rows = _fixture("driving")
    assert header["evidence"] == "executed" and len(rows) == 60
    assert {r["layout"] for r in rows} == {layout for layout, _, _ in LAYOUTS}
    # Every way an upstream episode ends is exercised: crash, time limit, and merge-v0 passing the ramp.
    assert any(r["truncated"] and not r["crashed"] for r in rows) and any(r["crashed"] for r in rows)
    assert any(r["layout"] == "merge-v0" and r["terminated"] and not r["crashed"] for r in rows)
    outputs = {}
    for row in rows:
        env = Driving()
        obs = env.reset(row["seed"])
        returns, outcome = [], None
        for choice in row["choices"]:
            assert choice in {c.id for c in obs.menu}, row["id"]
            obs, outcome = env.step(choice)
            returns.append(env.earned)
        expected_returns, total = [], 0.0
        for r in row["step_rewards"]:
            total += r
            expected_returns.append(total)
        assert returns == expected_returns, row["id"]  # bit-identical per-step rewards
        assert outcome is not None and outcome.done and outcome.success == (not row["crashed"]), row["id"]
        expected = max(0.0, total / row["duration"])
        assert outcome.reward == expected, row["id"]
        metrics = env.metrics()
        assert metrics["episode_return"] == total and metrics["episode_length"] == len(row["step_rewards"])
        out = {"score": outcome.reward, "success": outcome.success, "upstream": metrics}
        assert _graded("driving", row["seed"], out)["score"] == expected
        outputs[row["id"]] = out
    # Summary: the upstream return itself, and the crash-free rate, unrounded.
    bench = br.BENCHMARKS["driving"]
    cases = [Case(id=i, payload={}, group=i, split="dev") for i in outputs]
    records = {i: br.Record(case=i, status=br.Status.ANSWERED, output=o) for i, o in outputs.items()}
    summ = bench.summary(cases, {}, records)
    assert summ["mean_return"] == pytest.approx(sum(sum(r["step_rewards"]) for r in rows) / len(rows), abs=1e-9)
    assert summ["crash_free"] == sum(not r["crashed"] for r in rows) / len(rows)


# ---------------------------------------------------------------------------
# dispatch: EURO-NeurIPS 2022 quickstart `VRPEnvironment.step`; cost = sum(final_costs)
# ---------------------------------------------------------------------------


def _dispatch_ready() -> bool:
    from benchrunner.envs.dispatch import check_ready

    try:
        check_ready()
    except br.Misconfigured:
        return False
    return (br.dataset.default_data_dir() / "dispatch" / "instances.json").is_file()


@_needs("pyvrp")
def test_dispatch_days_match_upstream_environment_cost():
    from benchrunner.envs.dispatch import Dispatch

    if not _dispatch_ready():
        pytest.skip("dispatch not ingested")
    header, rows = _fixture("dispatch")
    assert header["evidence"] == "executed" and len(rows) == 28
    outputs = {}
    for row in rows:
        env = Dispatch()
        obs = env.reset(row["seed"])
        assert (env._meta["instance"], env._meta["env_seed"]) == (row["instance"], row["env_seed"])
        assert (env._meta["greedy_cost"], env._meta["lazy_cost"]) == (row["greedy_cost"], row["lazy_cost"])
        outcome = None
        for choice in row["choices"]:
            assert choice in {c.id for c in obs.menu}, row["id"]
            obs, outcome = env.step(choice)
        assert outcome is not None and outcome.done and outcome.success
        metrics = env.metrics()
        assert env._env.final_costs and list(env._env.final_costs.values()) == row["epoch_costs"], row["id"]
        assert metrics["cost"] == row["cost"] == sum(row["epoch_costs"]) and metrics["epochs"] == len(row["epoch_costs"])
        if row["policy"] in ("greedy", "lazy"):
            assert row["cost"] == row[f"{row['policy']}_cost"]  # the references are upstream costs of fixed policies
        expected = round(100.0 * (row["greedy_cost"] - row["cost"]) / row["greedy_cost"], 3)
        out = {"score": outcome.reward, "success": True, "upstream": metrics}
        assert _graded("dispatch", row["seed"], out)["vs_greedy_pct"] == expected, row["id"]
        outputs[row["id"]] = out
    bench = br.BENCHMARKS["dispatch"]
    cases = [Case(id=i, payload={}, group=i, split="dev") for i in outputs]
    records = {i: br.Record(case=i, status=br.Status.ANSWERED, output=o) for i, o in outputs.items()}
    assert bench.summary(cases, {}, records)["mean_cost"] == sum(r["cost"] for r in rows) / len(rows)


@_needs("pyvrp")
def test_dispatch_failures_follow_their_owner(monkeypatch: pytest.MonkeyPatch):
    import benchrunner.envs.dispatch as dispatch_env

    if not _dispatch_ready():
        pytest.skip("dispatch not ingested")
    # Upstream's own epoch time limit is the solver's: the day fails and scores the domain worst.
    env = dispatch_env.Dispatch()
    obs = env.reset(0)
    monkeypatch.setattr(env._env, "get_elapsed_time_epoch", lambda: 1e9)
    _, outcome = env.step(obs.menu[0].id)
    assert outcome.done and outcome.success is False and env.metrics()["vs_greedy_pct"] == -100.0
    assert _graded("dispatch", 0, {"score": 0.0, "success": False, "upstream": env.metrics()})["vs_greedy_pct"] == -100.0
    # A route upstream rejects came from BenchRunner's router, not the agent: unmeasured, never -100.
    one_truck = lambda ei, mask, **_: [[int(r) for r in ei["request_idx"][1:]]]  # noqa: E731 - over capacity
    monkeypatch.setattr(dispatch_env, "solve_epoch", one_truck)
    env = dispatch_env.Dispatch()
    obs = env.reset(0)
    _, outcome = env.step(obs.menu[0].id)
    assert outcome.done and outcome.success is False and "vs_greedy_pct" not in env.metrics()
    with pytest.raises(br.ScoringError):
        _graded("dispatch", 0, {"score": 0.0, "success": False, "upstream": env.metrics()})


# ---------------------------------------------------------------------------
# libero: upstream's evaluator needs a trained policy, so its evidence is the protocol as read. The first test keeps the
# adapter's constants, the recorded departures and the disclosure in step, so a protocol change must renew all three.
# The others hold the player to what an arm with cameras has: on a stand-in simulator everywhere, and on LIBERO where installed.
# ---------------------------------------------------------------------------


def _worker_constants(module: str) -> dict[str, Any]:
    import ast

    src = (Path(br.__file__).parent / "envs" / f"{module}.py").read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return out


def test_libero_protocol_as_read_matches_adapter_constants_and_disclosure():
    from benchrunner.envs import libero as libero_env

    header, rows = _fixture("libero")
    assert header["evidence"] == "read"
    probes = {r["id"]: r for r in rows}
    worker = _worker_constants("_libero_worker")
    assert worker["MAX_TICKS"] == libero_env.MAX_TICKS == br.BENCHMARKS["libero"].max_ticks == probes["horizon"]["adapter_decisions"]
    assert worker["ACTION_REPEAT"] == probes["horizon"]["adapter_action_repeat"]
    assert worker["ACTION_REPEAT"] * worker["MAX_TICKS"] == probes["horizon"]["adapter_control_steps"] == probes["horizon"]["upstream_max_steps"]
    assert worker["SETTLE_STEPS"] == probes["settle_steps"]["adapter_zero_action_steps"] == probes["settle_steps"]["upstream_zero_action_steps"]
    dev_inits = sorted({libero_env.resolve_seed(s)[1] for s in libero_env.DEV_SEEDS})
    heldout_inits = sorted({libero_env.resolve_seed(s)[1] for s in libero_env.HELDOUT_SEEDS})
    assert (dev_inits, heldout_inits) == (probes["trials_per_task"]["adapter_dev_init_idx"], probes["trials_per_task"]["adapter_heldout_init_idx"])
    assert {**worker["PICTURES"], **worker["ARM_STATE"]} == probes["observation"]["policy_fields"]
    assert worker["PICTURE_SIZE"] == probes["observation"]["picture_size"] == 128
    note = br.BENCHMARKS["libero"].scorer_note
    assert "max_steps 600" in note and "5 zero-action" in note and "n_eval 20" in note
    assert all(isinstance(r["agrees"], bool) for r in rows)


SIM_ONLY = 7.7731  # every value the stand-in simulator reports that a real arm with cameras would not have

# A stand-in for the `libero` package: the fields LIBERO's simulator really returns, with SIM_ONLY in all but the policy's four.
STAND_IN_LIBERO = """
import json, os, types
import numpy as np

SPEC = json.loads(os.environ["STAND_IN_SPEC"])

class OffScreenRenderEnv:
    def __init__(self, bddl_file_name, camera_heights, camera_widths):
        self.size, self.moved, self.steps = (camera_heights, camera_widths, 3), 0.0, 0
    def seed(self, seed): pass
    def reset(self): self.moved, self.steps = 0.0, 0
    def close(self): pass
    def check_success(self): return self.moved >= 3
    def set_init_state(self, state): return self._fields()
    def step(self, action):
        self.moved, self.steps = self.moved + float(action[0]), self.steps + 1
        return self._fields(), SPEC["sim_only"], False, {"object": SPEC["sim_only"]}
    def _fields(self):
        obs = {name: np.full(3, SPEC["sim_only"]) for name in SPEC["fields"]}
        for name in SPEC["pictures"]:
            obs[name] = np.zeros(self.size, np.uint8)
            obs[name][0] = 200  # the simulator's first row is the bottom of the picture
            obs[name][64, int(self.moved * 10)] = 255
        return obs | {"robot0_joint_pos": np.full(7, self.moved), "robot0_gripper_qpos": np.array([self.steps, 0.0])}

class _Suite:
    def get_task(self, i):
        return types.SimpleNamespace(language="put the bowl on the plate", problem_folder="p", bddl_file="b", init_states_file="i")

benchmark = types.SimpleNamespace(get_benchmark_dict=lambda: {"libero_spatial": _Suite})
get_libero_path = lambda kind: kind
"""


def _libero_pictures(obs) -> dict[str, Any]:
    """Decode the player's pictures after checking that it holds nothing but the policy's fields, the instruction and the clock."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    controls = {"instruction", "tick", "max_ticks", "physics_steps", "action_dim", "action_low", "action_high"}
    assert set(obs.data) == controls | {"images", "joint_states", "gripper_states"}
    assert set(obs.data["images"]) == {"agentview_rgb", "eye_in_hand_rgb"}
    assert (len(obs.data["joint_states"]), len(obs.data["gripper_states"])) == (7, 2)
    pictures = {name: np.asarray(Image.open(io.BytesIO(base64.b64decode(b64)))) for name, b64 in obs.data["images"].items()}
    assert all(p.shape == (128, 128, 3) and p.std() > 0 for p in pictures.values())
    return pictures


@pytest.fixture
def stand_in_libero(tmp_path: Path):
    """The real worker process on the stand-in, whose gripper reading counts the simulator's steps."""
    from benchrunner.envs import libero as libero_env
    from benchrunner.pool import ExternalSubprocessEnv

    observation = {r["id"]: r for r in _fixture("libero")[1]}["observation"]
    raw, pictures = observation["simulator_fields"], [f for f in observation["policy_fields"].values() if f.endswith("_image")]
    assert set(observation["policy_fields"].values()) < set(raw) and "akita_black_bowl_1_pos" in raw
    package = tmp_path / "libero" / "libero"
    (package / "envs").mkdir(parents=True)
    (tmp_path / "libero" / "__init__.py").touch()
    (package / "__init__.py").write_text(STAND_IN_LIBERO, encoding="utf-8")
    (package / "envs" / "__init__.py").write_text("from libero.libero import OffScreenRenderEnv\n", encoding="utf-8")
    (tmp_path / "torch.py").write_text("def load(path, weights_only): return [None]\n", encoding="utf-8")
    spec = json.dumps({"fields": raw, "pictures": pictures, "sim_only": SIM_ONLY})
    env = ExternalSubprocessEnv(
        (sys.executable, str(libero_env._WORKER_SCRIPT)), env_extra={"PYTHONPATH": str(tmp_path), "STAND_IN_SPEC": spec}, name="libero"
    )
    yield env, raw
    env.close()


def test_libero_player_gets_only_what_an_arm_with_cameras_has(stand_in_libero):
    env, raw = stand_in_libero
    seen = [env.reset(0)]
    while seen[-1].has_actions:
        obs, outcome = env.step("dx+")
        seen += [obs]
        told = json.dumps([obs.to_dict(), outcome.to_dict()])
        assert str(SIM_ONLY) not in told and not [f for f in raw if f in told]
    assert outcome.done and outcome.success and len(seen) == 3  # the judge still sees the goal reached, after 6 control steps
    assert str(SIM_ONLY) not in json.dumps(seen[0].to_dict())
    before, after = _libero_pictures(seen[0]), _libero_pictures(seen[1])
    for name in before:
        assert (before[name][-1] == 200).all() and (before[name][0] == 0).all()  # upright
        assert (before[name] != after[name]).any()


def test_libero_trial_settles_and_lasts_as_long_as_upstreams(stand_in_libero):
    env, _ = stand_in_libero
    probes = {r["id"]: r for r in _fixture("libero")[1]}
    settle, limit = probes["settle_steps"]["upstream_zero_action_steps"], probes["horizon"]["upstream_max_steps"]
    for _ in range(2):  # a second trial in the same worker starts over
        obs = env.reset(0)
        assert obs.data["gripper_states"][0] == settle and obs.data["joint_states"][0] == 0 and obs.data["physics_steps"] == 0
        while obs.has_actions:
            obs, outcome = env.step("hold")
        assert outcome.done and outcome.success is False and outcome.reward == 0.0
        assert obs.data["gripper_states"][0] == settle + limit and obs.data["physics_steps"] == limit


@pytest.mark.slow
def test_libero_pictures_follow_the_arm():
    bench = br.BENCHMARKS["libero"]
    try:
        bench.check_ready()
    except br.Misconfigured:
        pytest.skip("LIBERO runtime not installed locally")
    env = bench.make_env()

    def watch(choice: str):
        """The start, the scene at rest (it still shifts a little at first), and the pixels that `choice` then clearly changes."""
        first = env.reset(0)
        for command in ["hold"] * 4 + [choice] * 4:
            obs, _ = env.step(command)
            if obs.data["tick"] == 4:
                settled = _libero_pictures(obs)
        changes = {name: abs(p.astype(int) - settled[name]).max(axis=-1) for name, p in _libero_pictures(obs).items()}
        return first, settled, {name: int((change > 40).sum()) for name, change in changes.items()}

    try:
        first, settled, still = watch("hold")
        again, settled_again, moved = watch("dx+")
        assert first.data["instruction"].startswith("pick up the black bowl") and "akita" not in json.dumps(first.to_dict())
        assert first == again and all((settled[name] == settled_again[name]).all() for name in settled)
        assert all(still[name] < 100 and moved[name] > 300 for name in settled), (still, moved)
    finally:
        env.close()
