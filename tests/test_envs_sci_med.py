"""Unit, determinism, anti-leak, and readiness tests for `scienceworld` (agentclinic: test_upstream_fidelity_agentclinic.py)."""

from __future__ import annotations

import importlib.util
import shutil
import time
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner.envs import scienceworld as sw_env
from benchrunner.sets import scienceworld as sw_set
from benchrunner.types import Misconfigured, ProvenanceClass

# ---------------------------------------------------------------------------
# Readiness / missing optional dependency & data tests
# ---------------------------------------------------------------------------


def test_scienceworld_check_ready_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None):
        if name == "scienceworld":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(Misconfigured, match="scienceworld"):
        sw_env.check_ready()
    with pytest.raises(Misconfigured, match="scienceworld"):
        sw_env.ScienceWorld()
    assert sw_set.BENCHMARK.check_ready is sw_env.check_ready


def test_scienceworld_check_ready_missing_java(monkeypatch: pytest.MonkeyPatch) -> None:
    real_which = shutil.which

    def fake_which(cmd: str, *args: Any, **kwargs: Any):
        if cmd == "java":
            return None
        return real_which(cmd, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", fake_which)
    with pytest.raises(Misconfigured, match="java"):
        sw_env.check_ready()
    with pytest.raises(Misconfigured, match="java"):
        sw_env.ScienceWorld()


# ---------------------------------------------------------------------------
# ScienceWorld live JVM tests (one fresh JVM per episode, clean teardown)
# ---------------------------------------------------------------------------

requires_runtime = pytest.mark.skipif(
    importlib.util.find_spec("scienceworld") is None or shutil.which("java") is None, reason="requires scienceworld and Java"
)
# Constant identity hashes make upstream's simulator deterministic (see `envs/scienceworld.py`).
DETERMINISTIC_JVM = ("-XX:hashCode=2",)


def test_scienceworld_catalog_and_metadata(tmp_path: Path) -> None:
    b = sw_set.BENCHMARK
    assert b.name == "scienceworld"
    assert b.area == "Physical and earth sciences"
    assert b.metric == "score"
    assert b.max_ticks == sw_env.MAX_TICKS == 200
    assert b.max_parallel == 1
    assert b.scale.floor == pytest.approx(0.0)
    assert b.scale.ceiling == pytest.approx(1.0)
    assert b.scale.pass_value is None
    assert b.licence == "Apache-2.0"
    assert b.upstream is not None
    assert b.upstream.provenance is ProvenanceClass.UPSTREAM_CALLED
    assert b.upstream.repo == "allenai/ScienceWorld"
    assert b.upstream.scorer_symbol == "scienceworld/scienceworld.py::ScienceWorldEnv.step"
    assert b.summary is sw_set.summary
    assert sorted(b.baselines) == ["random_valid"]

    assert len(sw_env.DEV_SEEDS) == 30
    assert len(sw_env.HELDOUT_SEEDS) == 1819
    assert set(sw_env.DEV_SEEDS).isdisjoint(sw_env.HELDOUT_SEEDS)
    assert set(sw_env.DEV_CATALOG).isdisjoint(sw_env.HELDOUT_CATALOG)
    assert len({task for task, _ in sw_env.DEV_CATALOG}) == 30
    assert len({task for task, _ in sw_env.HELDOUT_CATALOG}) == 30

    m = br.ingest(b, tmp_path)
    assert m.cases == 1849
    assert m.splits == {"dev": 30, "heldout": 1819}


@requires_runtime
@pytest.mark.xdist_group("scienceworld_jvm")
def test_scienceworld_free_text_replay_termination_latency_and_solvers() -> None:
    seed = sw_env.DEV_SEEDS[2]  # chemistry-mix, variation 16
    with sw_env.ScienceWorld(jvm_options=DETERMINISTIC_JVM) as env:
        t0 = time.monotonic()
        obs_a = env.reset(seed)
        assert time.monotonic() - t0 < 15.0
        pid_first = env._jvm.proc.pid
        menu_a = [c.id for c in obs_a.menu]
        assert menu_a == list(env.valid_actions()) and len(menu_a) == len(set(menu_a))
        assert obs_a.open_action and obs_a.situation == "chemistry-mix|v16|moves=0"

        # Upstream parses free text: unknown input is answered, costs no move, and leaves the episode running.
        obs_x, out_x = env.step("teleport to mars immediately")
        assert obs_x.data["observation"] == "No known action matches that input."
        assert obs_x.data["moves"] == 0 and not out_x.done and obs_x.menu

        act0 = "teleport to kitchen"  # the "easy" simplifications include teleport
        assert act0 in menu_a
        obs_a1, out_a1 = env.step(act0)
        assert out_a1.reward == 0.25 and obs_a1.data["moves"] == 1
        act1 = next(c.id for c in obs_a1.menu if c.id.startswith("look at "))
        t0 = time.monotonic()
        obs_a2, out_a2 = env.step(act1)
        assert time.monotonic() - t0 < 5.0
        metrics_a = env.metrics()

        # Every reset launches a fresh JVM; with deterministic hashing the episode replays exactly.
        obs_b = env.reset(seed)
        assert env._jvm.proc.pid != pid_first
        assert obs_b.text == obs_a.text and [c.id for c in obs_b.menu] == menu_a
        env.step("teleport to mars immediately")
        obs_b1, out_b1 = env.step(act0)
        obs_b2, out_b2 = env.step(act1)
        assert obs_b1.text == obs_a1.text and out_b1 == out_a1
        assert obs_b2.text == obs_a2.text and out_b2 == out_a2
        assert env.metrics() == metrics_a

        # A multi-line room listing collapses whitespace into Outcome.note rather than truncating at line 1.
        obs_look, out_look = env.step("look around")
        assert "\n" not in out_look.note
        assert len(out_look.note) > len(obs_look.data["observation"].splitlines()[0])

        # Focusing on the wrong object is upstream's task failure (-100): the episode ends and scores 0.
        obs_f, out_f = env.step("focus on air")
        assert out_f.done and out_f.success is False and out_f.reward == 0.0
        assert not obs_f.menu and not obs_f.open_action
        assert env.metrics() == {"score": 0.0, "raw_score": -100.0, "success": 0.0, "completed": 1.0, "moves": 3.0}
        with pytest.raises(ValueError, match="not active"):
            env.step("look around")

        # The `random_valid` baseline reads only the observation (env is None) and is reproducible.
        policy = sw_env.POLICIES["random_valid"]
        res_a = br.episode.run_policy(env, seed, lambda _e, o: policy(None, o), max_ticks=15)
        res_b = br.episode.run_policy(env, seed, lambda _e, o: policy(None, o), max_ticks=15)
        assert res_a["trace"] == res_b["trace"] and res_a["ticks"] > 0
        up = res_a["upstream"]
        assert 0.0 <= up["score"] <= 1.0
        assert {"score", "raw_score", "success", "moves"}.issubset(up)

        uninformed = br.episode.uninformed_episode_solver()
        case = br.dataset.Case(id=f"seed-{sw_env.DEV_SEEDS[1]}", payload={"seed": sw_env.DEV_SEEDS[1]})
        res_u = uninformed.solve_episode(case, env, mission=sw_set.BENCHMARK.mission, question=sw_set.BENCHMARK.question, max_ticks=10)
        assert res_u.output["ticks"] > 0
        assert 0.0 <= res_u.output["upstream"]["score"] <= 1.0


@requires_runtime
@pytest.mark.xdist_group("scienceworld_jvm")
def test_scienceworld_jvm_close_cleanly_without_leaks() -> None:
    env = sw_env.ScienceWorld()
    # Lazy JVM startup: not started during __init__.
    assert env._jvm is None
    obs = env.reset(sw_env.HELDOUT_SEEDS[0])
    assert obs.menu
    proc = env._jvm.proc
    assert proc.poll() is None

    # The next reset reaps this episode's JVM before launching its own.
    env.reset(sw_env.HELDOUT_SEEDS[0])
    assert proc.poll() is not None and env._jvm.proc is not proc
    proc = env._jvm.proc

    env.close()
    assert env._jvm is None
    assert proc.poll() is not None, "JVM process still running after close()"
    # Calling close() a second time is a safe idempotent no-op.
    env.close()
