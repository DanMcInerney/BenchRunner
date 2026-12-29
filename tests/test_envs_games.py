"""Tests for `hanabi` (OpenSpiel) and `crafter` (BALROG ego-centric) episode benchmarks."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import benchrunner as br
from benchrunner import episode
from benchrunner.dataset import Case
from benchrunner.envs import crafter as crafter_env_mod
from benchrunner.envs import hanabi as hanabi_env_mod
from benchrunner.envs.crafter import ACHIEVEMENTS, VIEW_H, VIEW_W, CrafterEnv
from benchrunner.envs.hanabi import Hanabi
from benchrunner.runner import Record
from benchrunner.sets import crafter as crafter_set
from benchrunner.sets import hanabi as hanabi_set
from benchrunner.types import Misconfigured, ProvenanceClass, Status

_CARD_TOKEN_RE = re.compile(r"\b[RYGWB][1-5]\b")


def _extract_hanabi_true_hands(state: Any) -> tuple[list[str], list[str]]:
    """Extract ground-truth Seat 0 and Seat 1 cards from full OpenSpiel state string (for leak tests only)."""
    lines = str(state).splitlines()
    hands: list[list[str]] = [[], []]
    section = -1
    for raw in lines:
        line = raw.strip()
        if line == "Hands:":
            section = 0
        elif line == "-----":
            section = 1
        elif line.startswith("Deck size:"):
            break
        elif section in (0, 1) and "||" in line:
            card = line.split("||", 1)[0].strip()
            hands[section].append(card)
    return hands[0], hands[1]


# ---------------------------------------------------------------------------
# Benchmark registration / metadata contracts
# ---------------------------------------------------------------------------


def test_benchmark_metadata_and_disjoint_splits():
    hb = hanabi_set.BENCHMARK
    assert hb.name == "hanabi"
    assert hb.kind == "episode"
    assert hb.area == "Games and contests"
    assert hb.metric == "score"
    assert hb.max_ticks == 80
    assert hb.licence == "Apache-2.0"
    assert hb.scale.floor == 0.0 and hb.scale.ceiling == 1.0
    assert hb.check_ready is hanabi_env_mod.check_ready
    assert hb.upstream is not None
    assert hb.upstream.provenance is ProvenanceClass.UPSTREAM_CALLED
    assert hb.upstream.repo == "google-deepmind/open_spiel"
    assert hb.upstream.scorer_symbol == "open_spiel/games/hanabi/hanabi.cc::OpenSpielHanabiState::Returns"

    h_cases = [case for case, _key in hb.read(None)]
    h_dev = [c for c in h_cases if c.split == "dev"]
    h_held = [c for c in h_cases if c.split == "heldout"]
    assert len(h_dev) == 40
    assert len(h_held) == 80
    assert {c.payload["seed"] for c in h_dev} == set(range(100, 140))
    assert {c.payload["seed"] for c in h_held} == set(range(200, 280))
    assert {c.group for c in h_dev}.isdisjoint({c.group for c in h_held})

    cb = crafter_set.BENCHMARK
    assert cb.name == "crafter"
    assert cb.kind == "episode"
    assert cb.area == "Embodied action"
    assert cb.metric == "progress"
    assert cb.max_ticks == 10000  # upstream crafter.Env(length=10000)
    assert cb.licence == "MIT"
    assert cb.scale.floor == 0.0 and cb.scale.ceiling == 1.0
    assert cb.check_ready is crafter_env_mod.check_ready
    assert cb.upstream is not None
    assert cb.upstream.provenance is ProvenanceClass.UPSTREAM_CALLED
    assert cb.upstream.repo == "danijar/crafter"
    assert cb.upstream.scorer_symbol == "analysis/common.py::compute_scores"

    c_cases = [case for case, _key in cb.read(None)]
    c_dev = [c for c in c_cases if c.split == "dev"]
    c_held = [c for c in c_cases if c.split == "heldout"]
    assert len(c_dev) == 40
    assert len(c_held) == 80
    assert {c.payload["seed"] for c in c_dev} == set(range(100, 140))
    assert {c.payload["seed"] for c in c_held} == set(range(200, 280))
    assert {c.group for c in c_dev}.isdisjoint({c.group for c in c_held})


# ---------------------------------------------------------------------------
# Deterministic replay, finite legal menu, and invalid-action isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_cls,seed", [(Hanabi, 100), (Hanabi, 107), (CrafterEnv, 100), (CrafterEnv, 107)])
def test_deterministic_replay_and_legal_menu_invariants(env_cls, seed):
    env_a = env_cls()
    env_b = env_cls()
    obs_a = env_a.reset(seed)
    obs_b = env_b.reset(seed)
    assert obs_a == obs_b

    for step_idx in range(5):
        assert len(obs_a.menu) > 0
        ids = [c.id for c in obs_a.menu]
        texts = [c.text for c in obs_a.menu]
        assert all(isinstance(cid, str) and cid for cid in ids)
        assert all(isinstance(txt, str) and txt for txt in texts)
        assert len(set(ids)) == len(ids)
        assert len(set(texts)) == len(texts)

        chosen = obs_a.menu[step_idx % len(obs_a.menu)].id
        obs_a, out_a = env_a.step(chosen)
        obs_b, out_b = env_b.step(chosen)
        assert obs_a == obs_b
        assert out_a == out_b
        assert env_a.metrics() == env_b.metrics()
        if out_a.done:
            assert obs_a.menu == ()
            break


@pytest.mark.parametrize("env_cls", [Hanabi, CrafterEnv])
def test_invalid_action_raises_value_error_without_corrupting_state(env_cls):
    env_a = env_cls()
    env_b = env_cls()
    obs_a = env_a.reset(102)
    obs_b = env_b.reset(102)
    assert obs_a == obs_b

    with pytest.raises(ValueError, match="unknown choice"):
        env_a.step("definitely_illegal_action_xyz")

    # For Hanabi, also verify a syntactically valid but currently illegal action (discard at 8 info tokens).
    if env_cls is Hanabi:
        assert obs_a.data["info_tokens"] == 8
        with pytest.raises(ValueError, match="unknown choice"):
            env_a.step("discard_0")

    # Next legal step must match the untouched twin environment identically.
    legal_id = obs_a.menu[0].id
    next_a, out_a = env_a.step(legal_id)
    next_b, out_b = env_b.step(legal_id)
    assert next_a == next_b
    assert out_a == out_b
    assert env_a.metrics() == env_b.metrics()


# ---------------------------------------------------------------------------
# Strict partial observability verification
# ---------------------------------------------------------------------------


def test_hanabi_strict_partial_observability_no_hand_leak():
    env = Hanabi()
    exclusive_hidden_checked = 0
    for seed in range(100, 112):
        obs = env.reset(seed)
        seat0_true, seat1_true = _extract_hanabi_true_hands(env._state)
        assert len(seat0_true) == 5
        assert len(seat1_true) == 5

        # Own hand slots must show ZERO private identity on reset.
        own_hints = obs.data["own_hints"]
        assert len(own_hints) == 5
        for slot_info in own_hints:
            assert "card" not in slot_info
            assert slot_info["known"] == "XX"
            assert slot_info["known_color"] is None
            assert slot_info["known_rank"] is None
            assert slot_info["plausible_colors"] == "RYGWB"
            assert slot_info["plausible_ranks"] == "12345"

        # "Your hand" section in text must contain zero card strings (R1..B5).
        own_section = obs.text.split("Your hand", 1)[1]
        assert _CARD_TOKEN_RE.findall(own_section) == []

        # Any true Seat 0 card not coincidentally in Seat 1's visible hand must NEVER appear anywhere in obs.
        serialized_data = json.dumps(obs.data, sort_keys=True)
        for card in seat0_true:
            if card not in seat1_true:
                exclusive_hidden_checked += 1
                assert card not in obs.text, f"seed={seed} leaked hidden Seat 0 card {card!r} into Observation.text"
                assert card not in serialized_data, f"seed={seed} leaked hidden Seat 0 card {card!r} into Observation.data"

    assert exclusive_hidden_checked >= 20


def test_crafter_strict_partial_observability_local_9x7_only():
    env = CrafterEnv()
    for seed in range(100, 105):
        obs = env.reset(seed)
        for step_idx in range(4):
            local_view = obs.data["local_view"]
            assert len(local_view) == VIEW_H == 7
            assert all(len(row) == VIEW_W == 9 for row in local_view)
            assert local_view[VIEW_H // 2][VIEW_W // 2] == "player"

            # Never leak the full 64x64 semantic map or global world coordinates.
            assert "semantic" not in obs.data
            assert "player_pos" not in obs.data
            assert "world" not in obs.data
            for val in obs.data.values():
                if isinstance(val, list) and len(val) == 64:
                    pytest.fail("full 64x64 map leaked into Observation.data")

            # Every nearby item must fall strictly within the 9x7 local viewport (±4 x ±3).
            for item in obs.data["nearby"]:
                assert -4 <= item["dx"] <= 4
                assert -3 <= item["dy"] <= 3
                assert (item["dx"], item["dy"]) != (0, 0)

            # ASCII map block in Observation.text has exactly 7 rows of width 9.
            lines = obs.text.splitlines()
            header_idx = next(i for i, line in enumerate(lines) if line.startswith("Local 9x7 ego-centric map"))
            map_lines = lines[header_idx + 1 : header_idx + 1 + VIEW_H]
            assert len(map_lines) == 7
            assert all(len(row) == 9 for row in map_lines)
            assert map_lines[3][4] == "@"

            obs, outcome = env.step(("move_up", "move_right", "move_down", "do")[step_idx])
            if outcome.done:
                break


# ---------------------------------------------------------------------------
# Baselines, uninformed solver, end-to-end grading, and Crafter summary
# ---------------------------------------------------------------------------


def test_hanabi_policies_uninformed_and_grading(tmp_path):
    # Policies must read ONLY Observation (pass env=None to verify zero env-internal access).
    env = Hanabi()
    obs = env.reset(100)
    for name, fn in hanabi_env_mod.POLICIES.items():
        choice = fn(None, obs)
        assert choice in {c.id for c in obs.menu}, f"policy {name} returned illegal choice {choice!r}"

    # End-to-end materialize + launch + score for uninformed and cautious baselines.
    br.ingest(hanabi_set.BENCHMARK, tmp_path)
    data_dir = tmp_path / hanabi_set.BENCHMARK.name

    uninformed_dir = tmp_path / "run_hanabi_uninformed"
    br.run_portfolio([br.Selection(hanabi_set.BENCHMARK, data_dir, uninformed_dir, split="dev", limit=6)], episode.uninformed_episode_solver(), workers=2)
    sc_uninf = br.judged(hanabi_set.BENCHMARK, data_dir, uninformed_dir)
    assert sc_uninf.complete and sc_uninf.cases == 6
    assert math.isfinite(sc_uninf.metrics["score"].mean)
    assert 0.0 <= sc_uninf.metrics["score"].mean <= 1.0

    cautious_dir = tmp_path / "run_hanabi_cautious"
    br.run_portfolio([br.Selection(hanabi_set.BENCHMARK, data_dir, cautious_dir, split="dev", limit=6, baseline="cautious")], None, workers=2)
    sc_cautious = br.judged(hanabi_set.BENCHMARK, data_dir, cautious_dir)
    assert sc_cautious.complete and sc_cautious.cases == 6
    assert math.isfinite(sc_cautious.metrics["score"].mean)
    assert sc_cautious.metrics["score"].mean > sc_uninf.metrics["score"].mean
    assert sc_cautious.upstream["bombed_out_rate"] == 0.0
    assert sc_cautious.upstream["mean_score"] >= 8.0
    assert sc_cautious.upstream["mean_score"] == pytest.approx(25.0 * sc_cautious.metrics["score"].mean)

    safe_dir = tmp_path / "run_hanabi_random_legal"
    br.run_portfolio([br.Selection(hanabi_set.BENCHMARK, data_dir, safe_dir, split="dev", limit=3, baseline="random_legal")], None, workers=1)
    sc_safe = br.judged(hanabi_set.BENCHMARK, data_dir, safe_dir)
    assert sc_safe.complete and sc_safe.cases == 3
    assert math.isfinite(sc_safe.metrics["score"].mean)


def test_crafter_policies_uninformed_and_summary(tmp_path):
    # Policies must read ONLY Observation (pass env=None to verify zero env-internal access).
    env = CrafterEnv()
    obs = env.reset(100)
    for name, fn in crafter_env_mod.POLICIES.items():
        choice = fn(None, obs)
        assert choice in {c.id for c in obs.menu}, f"policy {name} returned illegal choice {choice!r}"

    # End-to-end materialize + launch + score for uninformed and forage baselines.
    br.ingest(crafter_set.BENCHMARK, tmp_path)
    data_dir = tmp_path / crafter_set.BENCHMARK.name

    uninformed_dir = tmp_path / "run_crafter_uninformed"
    br.run_portfolio([br.Selection(crafter_set.BENCHMARK, data_dir, uninformed_dir, split="dev", limit=4)], episode.uninformed_episode_solver(), workers=2)
    sc_uninf = br.judged(crafter_set.BENCHMARK, data_dir, uninformed_dir)
    assert sc_uninf.complete and sc_uninf.cases == 4
    assert math.isfinite(sc_uninf.metrics["progress"].mean)
    assert 0.0 <= sc_uninf.metrics["progress"].mean <= 1.0
    assert 0.0 <= sc_uninf.upstream["crafter_score"] <= 100.0
    assert sc_uninf.upstream["length"] > 0
    assert sc_uninf.upstream["reward"] == pytest.approx(sc_uninf.upstream["mean_achievements"] - 0.9)

    forage_dir = tmp_path / "run_crafter_forage"
    br.run_portfolio([br.Selection(crafter_set.BENCHMARK, data_dir, forage_dir, split="dev", limit=4, baseline="forage")], None, workers=2)
    sc_forage = br.judged(crafter_set.BENCHMARK, data_dir, forage_dir)
    assert sc_forage.complete and sc_forage.cases == 4
    assert math.isfinite(sc_forage.metrics["progress"].mean)
    assert 0.0 <= sc_forage.upstream["crafter_score"] <= 100.0
    assert sc_forage.upstream["mean_achievements"] >= sc_uninf.upstream["mean_achievements"]
    assert sc_forage.metrics["progress"].mean > sc_uninf.metrics["progress"].mean


def test_crafter_cross_process_pythonhashseed_determinism():
    """Real subprocesses with distinct PYTHONHASHSEED produce bit-identical 150-step Crafter forage trajectories."""
    script = (
        "import json\n"
        "from benchrunner.envs.crafter import CrafterEnv, forage\n"
        "out = {}\n"
        "for seed in (100, 102, 104):\n"
        "    env = CrafterEnv()\n"
        "    obs = env.reset(seed)\n"
        "    trace = [(obs.text, obs.situation)]\n"
        "    for _ in range(150):\n"
        "        if not obs.menu:\n"
        "            break\n"
        "        act = forage(env, obs)\n"
        "        obs, outcome = env.step(act)\n"
        "        trace.append((act, obs.text, obs.situation, outcome.note, outcome.done, outcome.reward))\n"
        "        if outcome.done:\n"
        "            break\n"
        "    out[str(seed)] = {'metrics': env.metrics(), 'trace': trace}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    outputs = []
    for hash_seed in ("0", "1", "12345"):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0] == outputs[2]
    parsed = json.loads(outputs[0])
    assert set(parsed) == {"100", "102", "104"}
    assert all(parsed[s]["metrics"]["progress"] > 0.0 for s in ("100", "102", "104"))


def test_crafter_official_hafner_summary_formula():
    cases = [Case(id="c1", payload={"seed": 1}, group="c1", split="dev"), Case(id="c2", payload={"seed": 2}, group="c2", split="dev")]

    # All 0% -> crafter_score == 0.0
    rec_zero = {
        c.id: Record(case=c.id, status=Status.ANSWERED, output={"upstream": {"achievements": 0.0, **{f"ach_{a}": 0.0 for a in ACHIEVEMENTS}}})
        for c in cases
    }
    s0 = crafter_set.summary(cases, {}, rec_zero)
    assert s0["crafter_score"] == 0.0
    assert s0["reward"] == pytest.approx(-0.9)
    assert s0["mean_achievements"] == 0.0

    # All 100% -> crafter_score == 100.0
    rec_full = {
        c.id: Record(case=c.id, status=Status.ANSWERED, output={"upstream": {"achievements": 22.0, **{f"ach_{a}": 1.0 for a in ACHIEVEMENTS}}})
        for c in cases
    }
    s100 = crafter_set.summary(cases, {}, rec_full)
    assert s100["crafter_score"] == pytest.approx(100.0)
    assert s100["reward"] == pytest.approx(22.0 - 0.9)
    assert s100["mean_achievements"] == 22.0

    # Half of achievements at 50% rate, half at 0% -> exact Hafner geometric mean formula
    half = set(ACHIEVEMENTS[:11])
    rec_mix = {
        "c1": Record(case="c1", status=Status.ANSWERED, output={"upstream": {"achievements": 11.0, **{f"ach_{a}": float(a in half) for a in ACHIEVEMENTS}}}),
        "c2": Record(case="c2", status=Status.ANSWERED, output={"upstream": {"achievements": 0.0, **{f"ach_{a}": 0.0 for a in ACHIEVEMENTS}}}),
    }
    smix = crafter_set.summary(cases, {}, rec_mix)
    expected_rates = np.array([0.5 if a in half else 0.0 for a in ACHIEVEMENTS], dtype=np.float64)
    expected_score = float(np.exp(np.mean(np.log(1.0 + 100.0 * expected_rates))) - 1.0)
    assert smix["crafter_score"] == pytest.approx(expected_score, abs=1e-9)
    assert smix["success_rate_collect_coal"] == 50.0 and smix["success_rate_wake_up"] == 0.0
    assert smix["mean_achievements"] == 5.5


# ---------------------------------------------------------------------------
# Missing optional dependency checks (`Misconfigured`)
# ---------------------------------------------------------------------------


def test_missing_optional_dependency_raises_misconfigured(monkeypatch):
    real_find_spec = importlib.util.find_spec

    def _hide_pyspiel(name: str, package: str | None = None):
        if name == "pyspiel":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _hide_pyspiel)
    with pytest.raises(Misconfigured, match="games"):
        hanabi_env_mod.check_ready()
    with pytest.raises(Misconfigured, match="games"):
        hanabi_set.BENCHMARK.make_env()

    def _hide_crafter(name: str, package: str | None = None):
        if name == "crafter":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _hide_crafter)
    with pytest.raises(Misconfigured, match="games"):
        crafter_env_mod.check_ready()
    with pytest.raises(Misconfigured, match="games"):
        crafter_set.BENCHMARK.make_env()
