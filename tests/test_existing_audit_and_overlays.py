"""Tests for benchmark audit invariants, OPC pairing, and episode env hardening."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

import benchrunner as br
from benchrunner.envs import alfworld as env_alfworld
from benchrunner.envs import dispatch as env_dispatch
from benchrunner.envs import driving as env_driving
from benchrunner.envs import travelplanner as env_travelplanner


def test_opc_preserve_groups_keeps_matched_pairs_adjacent_under_even_limits(tmp_path):
    """`opc` sets `preserve_groups=True`, keeping matched (sound, unsound) proof pairs adjacent under any even limit."""
    assert br.BENCHMARKS["opc"].preserve_groups is True

    def read_synthetic(_raw: Path):
        for i in range(24):
            problem = f"IMO-2025-P{i:02d}"
            split = "heldout" if i >= 12 else "dev"
            for mark, tag in ((1, "sound"), (0, "unsound")):
                yield br.closed.pair(
                    f"{problem}-{tag}",
                    f"Problem {problem}\n\nProof ({tag}) for {problem}.",
                    [("Is this proof complete and correct?", ["Yes", "No"], 0 if mark == 1 else 1)],
                    group=problem,
                    split=split,
                    band=f"olympiad: {tag}",
                    fixed=True,
                )

    bench = br.closed.benchmark("opc_synth", read_synthetic, area="Formal systems", preserve_groups=True)
    br.ingest(bench, tmp_path)
    bdir = tmp_path / "opc_synth"
    ans = br.dataset.key(bdir)

    dev_all = br.dataset.cases(bdir, split="dev")
    held_all = br.dataset.cases(bdir, split="heldout")
    assert {c.group for c in dev_all}.isdisjoint({c.group for c in held_all})
    assert len(dev_all) == 24 and len(held_all) == 24

    for limit in (2, 4, 6, 8, 10, 12, 24):
        sliced = br.dataset.cases(bdir, split="dev", limit=limit)
        assert len(sliced) == limit
        for k in range(0, limit, 2):
            left, right = sliced[k], sliced[k + 1]
            assert left.group == right.group, f"pair broken at offset {k} under limit={limit}"
            labels = {ans[left.id]["answers"][0], ans[right.id]["answers"][0]}
            assert labels == {0, 1}, f"pair for {left.group} missing sound/unsound counterpart"
        counts = Counter(ans[c.id]["answers"][0] for c in sliced)
        assert counts[0] == counts[1] == limit // 2


def test_upstream_pins_and_area_invariants():
    """All 29 benchmarks carry verified UpstreamPins with valid parity rules and preserve area invariants."""
    assert br.BENCHMARKS["mmlu_pro"].area == "General academic"
    assert br.BENCHMARKS["tabfact"].area == "Software and digital systems"

    for name, b in br.BENCHMARKS.items():
        if name == "planted":
            continue
        pin = b.upstream
        assert pin is not None, f"{name}: missing UpstreamPin"
        if pin.provenance is br.ProvenanceClass.UPSTREAM_DERIVED and pin.commit:
            assert pin.reviewed_at == pin.commit, f"{name}: reviewed_at != commit"
        if pin.upstream:
            assert pin.commit or pin.dataset_revision, f"{name}: upstream benchmark has neither commit nor dataset_revision"


def test_episode_check_ready_wired_and_raises_misconfigured_when_deps_or_data_missing(monkeypatch, tmp_path):
    """All 4 active core episode benchmarks expose `check_ready` and raise `Misconfigured` when deps or data are absent."""
    # Missing optional Python simulator dependencies -> Misconfigured.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "highway_env", None)
        with pytest.raises(br.Misconfigured, match="highway_env"):
            env_driving.check_ready()

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "pyvrp", None)
        with pytest.raises(br.Misconfigured, match="pyvrp"):
            env_dispatch.check_ready()

    # Missing ingested/local data directories -> Misconfigured.
    with pytest.raises(br.Misconfigured, match="dispatch upstream archive missing"):
        env_dispatch.check_ready(tmp_path / "no_dispatch")

    with pytest.raises(br.Misconfigured, match="alfworld games archive missing"):
        env_alfworld.check_ready(tmp_path / "no_alfworld")

    with pytest.raises(br.Misconfigured, match="travelplanner raw data missing"):
        env_travelplanner.check_ready(tmp_path / "no_travelplanner")


def test_episode_envs_reject_unknown_choice_with_value_error():
    """All 4 active core episode Envs raise `ValueError` on unknown choice IDs instead of KeyError/StopIteration/fallback."""
    # 1. Driving (pure simulator, no external files needed).
    env_driving.check_ready()
    drv = env_driving.Driving()
    drv.reset(100)
    with pytest.raises(ValueError, match="unknown choice"):
        drv.step("teleport_to_finish")

    # 2. Dispatch (real env if ingested, else build_mask verification).
    try:
        env_dispatch.check_ready()
    except br.Misconfigured:
        with pytest.raises(ValueError, match="unknown dispatch action"):
            env_dispatch.build_mask(
                {
                    "must_dispatch": [True, False],
                    "time_windows": [[0, 10000], [0, 10000]],
                    "duration_matrix": [[0, 100], [100, 0]],
                },
                "nonexistent-cohort",
            )
    else:
        disp = env_dispatch.Dispatch()
        disp.reset(0)
        with pytest.raises(ValueError, match="unknown dispatch action"):
            disp.step("nonexistent-cohort")

    # 4. ALFWorld takes free text like upstream's TextWorld env: an inadmissible command is not an error but
    # "Nothing happens." and uses one of the 50 steps (real env if ingested); an unknown seed is a ValueError.
    try:
        env_alfworld.check_ready()
    except br.Misconfigured:
        pass
    else:
        alf = env_alfworld.ALFWorld()
        alf.reset(0)
        for n, command in enumerate(("fly to moon", "go to nonexistent 99"), start=1):
            obs, outcome = alf.step(command)
            assert (obs.text, alf.steps, outcome.done) == (env_alfworld.NOTHING_HAPPENS, n, False)
        with pytest.raises(ValueError, match="unknown alfworld seed"):
            alf.reset(140)

    # 5. TravelPlanner: anything but a JSON plan or the empty-plan choice is a ValueError (real env if ingested).
    with pytest.raises(ValueError, match="JSON plan"):
        env_travelplanner.parse_plan("nonexistent-booking")
    try:
        env_travelplanner.check_ready()
    except br.Misconfigured:
        return
    tp = env_travelplanner.TravelPlanner()
    tp.reset(0)
    with pytest.raises(ValueError, match="JSON plan"):
        tp.step("nonexistent-booking")
