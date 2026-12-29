"""End-to-end fairness, upstream parity, and leak-free verification across all 24 real benchmarks."""

from __future__ import annotations

import pytest

import benchrunner as br


def _require_ingested(name: str):
    d = br.dataset.default_data_dir() / name
    if not (d / br.dataset.MANIFEST).is_file():
        pytest.skip(f"{name} not ingested at {d}")
    return d


@pytest.mark.parametrize("name", [k for k, b in br.BENCHMARKS.items() if k != "planted" and b.kind == "closed"])
def test_closed_benchmarks_check_and_zero_id_leaks(name, tmp_path):
    """Every closed benchmark passes knowing, uninformed, all shortcut parrots, and zero case-ID leaks."""
    directory = _require_ingested(name)
    chosen = br.BENCHMARKS[name]
    checks = br.check(chosen, directory, tmp_path, workers=8)
    assert all(c.passed for c in checks), [(c.impostor, c.expected, c.got, c.note) for c in checks if not c.passed]


def test_forecastbench_strict_causal_split_and_sources():
    directory = _require_ingested("forecastbench")
    dev = br.dataset.cases(directory, split="dev")
    held = br.dataset.cases(directory, split="heldout")
    assert dev and held
    max_dev_res = max(c.payload["data"]["settled"] for c in dev)
    min_held_due = min(c.payload["data"]["due"] for c in held)
    assert max_dev_res < min_held_due
    assert {c.payload["data"]["source"] for c in [*dev, *held]} == set(br.sets.forecastbench.SOURCES)


def test_medxpert_structural_fairness():
    d_med = _require_ingested("medxpert")
    for c in br.dataset.cases(d_med, split=None):
        assert len(c.payload["questions"][0]["options"]) == 10
        assert "Answer Choices:" not in c.payload["evidence"]


def test_ingested_datasets_zero_leaks_and_ingestion_parity(tmp_path):
    """Real ingested datasets carry zero split/solution/baseline leaks and satisfy all upstream ingestion parity invariants."""
    forbidden_split_keys = {"split_hint", "kept_out", "held_out", "unseen", "deciding", "official"}
    for name in br.BENCHMARKS:
        if name == "planted":
            continue
        d = br.dataset.default_data_dir() / name
        if not (d / br.dataset.MANIFEST).is_file():
            continue
        for c in br.dataset.cases(d, split="dev", limit=10):
            assert not (forbidden_split_keys & set(c.payload)), f"{name}/{c.id} leaked split key in payload"
            data = c.payload.get("data")
            if isinstance(data, dict):
                assert not (forbidden_split_keys & set(data)), f"{name}/{c.id} leaked split key in payload.data"

    d_mmlu = _require_ingested("mmlu_pro")
    assert all("N/A" not in c.payload["questions"][0]["options"] for c in br.dataset.cases(d_mmlu, split=None))

    d_bea = _require_ingested("bea")
    dev_h = {c.payload["data"]["history"] for c in br.dataset.cases(d_bea, split="dev")}
    held_h = {c.payload["data"]["history"] for c in br.dataset.cases(d_bea, split="heldout")}
    assert dev_h.isdisjoint(held_h)

    d_wmt = _require_ingested("wmt")
    wmt_all = br.dataset.cases(d_wmt, split=None)
    assert all("rechet" not in opt and "nicht – nicht –" not in opt for c in wmt_all for opt in c.payload["questions"][0]["options"])
    assert sum(1 for c in wmt_all if c.payload["data"].get("context_before") or c.payload["data"].get("context_after")) > len(wmt_all) * 0.9

    d_maud = _require_ingested("maud")
    assert all("-Answer" not in c.payload["questions"][0]["prompt"] for c in br.dataset.cases(d_maud, split=None))

    d_lich = _require_ingested("lichess")
    # Episodes: the solver gets only the seed; the line lives in the key. Dev membership is pinned.
    assert all(set(c.payload) == {"seed"} for c in br.dataset.cases(d_lich, split="dev", limit=20))
    assert br.dataset.manifest(d_lich).splits["dev"] == len(br.sets.lichess.DEV_PUZZLES)

    d_m5 = _require_ingested("m5")
    assert all("emp_q" not in c.payload["data"] and "All " in c.payload["evidence"] for c in br.dataset.cases(d_m5, split="dev", limit=10))


def test_m5_pava_monotonicity_and_empirical_baseline(tmp_path):
    directory = _require_ingested("m5")
    chosen = br.BENCHMARKS["m5"]
    out_u = tmp_path / "uninf"
    out_e = tmp_path / "emp"
    br.run_portfolio([br.Selection(chosen, directory, out_u, split="dev", limit=10)], br.benchmark.uninformed_solver(), workers=4)
    br.run_portfolio([br.Selection(chosen, directory, out_e, split="dev", limit=10, baseline="empirical")], None, workers=4)
    su = br.judged(chosen, directory, out_u)
    se = br.judged(chosen, directory, out_e)
    assert se.metrics["spl"].mean < su.metrics["spl"].mean


def test_episode_simulator_contracts():
    # ALFWorld: non-terminal steps emit success=None, progress=None (never False), and situation distinguishes open/closed.
    from benchrunner.envs.alfworld import ZIP_NAME, ALFWorld, list_games

    if (br.dataset.default_data_dir() / "alfworld" / "raw" / ZIP_NAME).is_file() and list_games():
        env = ALFWorld()
        obs = env.reset(0)
        assert obs.menu
        _, outcome = env.step(obs.menu[0].id)
        if not outcome.done:
            assert outcome.success is None and outcome.progress is None
        closed = next((c for c in env.admissible() if c.startswith("go to ") and c[6:].startswith(("cabinet", "drawer", "fridge"))), None)
        if closed:
            o_closed, _ = env.step(closed)
            o_open, _ = env.step(f"open {closed[6:]}")
            assert o_closed.situation != o_open.situation and o_open.text.startswith(f"You open the {closed[6:]}.")

    # Dispatch: headlines upstream vs_greedy_pct and logs forced final epoch cost in step note.
    assert br.BENCHMARKS["dispatch"].metric == "vs_greedy_pct"

    # TravelPlanner: one sole-planning turn (upstream's planner prompt); a non-plan is an invalid action and the
    # empty plan is graded as not delivered.
    from benchrunner.envs.travelplanner import EMPTY_PLAN, TravelPlanner

    try:
        tp = TravelPlanner()
    except br.Misconfigured:
        return
    obs_tp = tp.reset(0)
    assert obs_tp.open_action and "Given information:" in obs_tp.text and obs_tp.text.endswith("Travel Plan:")
    with pytest.raises(ValueError, match="JSON plan"):
        tp.step("nonexistent-action")
    res_tp = br.episode.run_policy(tp, 0, lambda _e, _o: EMPTY_PLAN, max_ticks=1)
    assert res_tp["upstream"]["delivered"] == 0.0 and res_tp["upstream"]["final_pass"] == 0.0

    # Driving: calibrated hold floor 0.51.
    assert br.BENCHMARKS["driving"].scale.floor == pytest.approx(0.51)
