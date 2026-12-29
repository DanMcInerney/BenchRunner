"""Unit and E2E verification for single-owner scoring, floors, pass@k, telemetry isolation, and CI clamping."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from scipy import stats as scipy_stats

import benchrunner as br
from benchrunner import audit, closed, episode, generate, score, workspace
from benchrunner.types import CleanupStatus, FunctionSolver, ProvenanceClass, SolveResult, Status, UpstreamPin, Usage


class _FixedOutcomeEnv:
    """Deterministic 1-step episode environment whose terminal score depends on choice."""

    def __init__(self, *, random_score: float, best_score: float, binary_success: bool = False) -> None:
        self._random_score = random_score
        self._best_score = best_score
        self._binary_success = binary_success

    def reset(self, seed: int) -> br.Observation:
        return br.Observation(
            text=f"seed={seed}",
            menu=(
                br.Choice(id="opt_a", text="Option A"),
                br.Choice(id="opt_b", text="Option B"),
            ),
            data={"seed": seed},
        )

    def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
        val = self._best_score if choice == "best" else self._random_score
        return (
            br.Observation(text="done", menu=()),
            br.Outcome(done=True, reward=val, success=(val >= 1.0) if self._binary_success else True),
        )


class _RepeatToggleEnv:
    """1-step episode environment returning 1.0 on choice 'pass' and 0.0 on choice 'fail'."""

    def reset(self, seed: int) -> br.Observation:
        return br.Observation(
            text=f"seed={seed}",
            menu=(br.Choice(id="pass", text="Pass"), br.Choice(id="fail", text="Fail")),
        )

    def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
        ok = choice == "pass"
        return (
            br.Observation(text="done", menu=()),
            br.Outcome(done=True, reward=float(ok), success=ok),
        )


class _ContinuousScoreEnv:
    """1-step episode environment emitting fractional continuous scores in (0, 1)."""

    def reset(self, seed: int) -> br.Observation:
        return br.Observation(
            text=f"seed={seed}",
            menu=(br.Choice(id="low", text="Low"), br.Choice(id="mid", text="Mid")),
        )

    def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
        val = 0.25 if choice == "low" else 0.65
        return br.Observation(text="done", menu=()), br.Outcome(done=True, reward=val, success=False)


# -- 1. Single-owner `effective_floor` (`score.py` + `audit.py`) ---------------------------


def test_effective_floor_single_owner_unit():
    """`score.effective_floor` picks the strongest finite floor oriented by `higher_is_better`."""
    hi = score.Scale(floor=0.51, ceiling=1.0, worst=0.0, higher_is_better=True)
    lo = score.Scale(floor=0.25, ceiling=0.0, worst=1.0, higher_is_better=False)

    assert score.effective_floor(hi, 0.51, 0.4508) == pytest.approx(0.51)
    assert score.effective_floor(hi, 0.51, 0.63) == pytest.approx(0.63)
    assert score.effective_floor(hi, None, float("nan"), float("inf"), float("-inf"), 0.2, 0.75, 0.4) == pytest.approx(0.75)

    assert score.effective_floor(lo, 0.25, 0.40) == pytest.approx(0.25)
    assert score.effective_floor(lo, 0.25, 0.09) == pytest.approx(0.09)
    assert score.effective_floor(lo, None, float("nan"), float("inf"), 0.30, 0.12) == pytest.approx(0.12)

    assert score.effective_floor(hi) is None
    assert score.effective_floor(hi, None, float("nan"), float("inf"), float("-inf")) is None


def test_diagnose_benchmark_never_weakens_effective_floor_below_scale_floor(tmp_path: Path):
    """Noisy small-sample uninformed episode runs cannot weaken `effective_floor` below `scale.floor`."""
    # Higher-is-better (like `driving`): scale.floor=0.51, uninformed scores 0.40 -> floor stays 0.51!
    ep_weaker = episode.episode_benchmark(
        "driving_like",
        area="Embodied",
        make_env=lambda: _FixedOutcomeEnv(random_score=0.40, best_score=0.80),
        mission="Drive safely",
        dev=(1, 2, 3, 4),
        heldout=(10,),
        max_ticks=2,
        scale=score.Scale(floor=0.51, ceiling=1.0, worst=0.0),
        policies={"driver": lambda _e, _obs: "best"},
    )
    br.ingest(ep_weaker, tmp_path)
    prof_weaker = audit.diagnose_benchmark(ep_weaker, tmp_path, episode_limit=4, workers=1)
    assert prof_weaker.effective_floor == pytest.approx(0.51)
    assert prof_weaker.effective_floor_source == "scale_floor"
    assert prof_weaker.best_code_skill is not None
    assert prof_weaker.best_code_effective_skill == pytest.approx(prof_weaker.best_code_skill)

    # Higher-is-better where uninformed beats declared floor (0.65 > 0.20) -> floor tightens to 0.65!
    ep_stronger = episode.episode_benchmark(
        "leaky_ep",
        area="Embodied",
        make_env=lambda: _FixedOutcomeEnv(random_score=0.65, best_score=0.90),
        mission="Score high",
        dev=(1, 2, 3),
        heldout=(10,),
        max_ticks=2,
        scale=score.Scale(floor=0.20, ceiling=1.0, worst=0.0),
        policies={"driver": lambda _e, _obs: "best"},
    )
    br.ingest(ep_stronger, tmp_path)
    prof_stronger = audit.diagnose_benchmark(ep_stronger, tmp_path, episode_limit=3, workers=1)
    assert prof_stronger.effective_floor == pytest.approx(0.65)
    assert prof_stronger.effective_floor_source == "uninformed_episode"
    assert prof_stronger.best_code_skill is not None and prof_stronger.best_code_effective_skill is not None
    assert prof_stronger.best_code_effective_skill < prof_stronger.best_code_skill

    # Lower-is-better episode: scale.floor=0.25, uninformed scores 0.45 (weaker) -> stays 0.25!
    ep_loss_weaker = episode.episode_benchmark(
        "loss_ep_weak",
        area="Forecasting",
        make_env=lambda: _FixedOutcomeEnv(random_score=0.45, best_score=0.05),
        mission="Minimize loss",
        dev=(1, 2, 3),
        heldout=(10,),
        max_ticks=2,
        scale=score.Scale(floor=0.25, ceiling=0.0, worst=1.0, higher_is_better=False),
    )
    br.ingest(ep_loss_weaker, tmp_path)
    prof_loss_weak = audit.diagnose_benchmark(ep_loss_weaker, tmp_path, episode_limit=3, workers=1)
    assert prof_loss_weak.effective_floor == pytest.approx(0.25)
    assert prof_loss_weak.effective_floor_source == "scale_floor"

    # Lower-is-better episode: scale.floor=0.25, uninformed scores 0.10 (stronger) -> tightens to 0.10!
    ep_loss_stronger = episode.episode_benchmark(
        "loss_ep_strong",
        area="Forecasting",
        make_env=lambda: _FixedOutcomeEnv(random_score=0.10, best_score=0.02),
        mission="Minimize loss",
        dev=(1, 2, 3),
        heldout=(10,),
        max_ticks=2,
        scale=score.Scale(floor=0.25, ceiling=0.0, worst=1.0, higher_is_better=False),
    )
    br.ingest(ep_loss_stronger, tmp_path)
    prof_loss_strong = audit.diagnose_benchmark(ep_loss_stronger, tmp_path, episode_limit=3, workers=1)
    assert prof_loss_strong.effective_floor == pytest.approx(0.10)
    assert prof_loss_strong.effective_floor_source == "uninformed_episode"

    # Closed benchmark with declared scale.floor stronger than observed audit scores preserves scale.floor.
    def _read_balanced(_raw: Path):
        for i in range(16):
            yield closed.pair(f"q-{i:02d}", f"Doc {i}", [("Pick?", ["A", "B", "C", "D"], i % 4)], split="dev", fixed=True)

    b_closed_floor = closed.benchmark("high_floor_closed", _read_balanced, scale=score.Scale(floor=0.80, ceiling=1.0))
    br.ingest(b_closed_floor, tmp_path)
    prof_closed = audit.diagnose_benchmark(b_closed_floor, tmp_path, workers=1)
    assert prof_closed.effective_floor == pytest.approx(0.80)
    assert prof_closed.effective_floor_source == "scale_floor"


# -- 2. Automatic `pass@k` / `pass^k` for binary pass/accuracy/success benchmarks ----------


def test_registry_automatic_pass_value_coverage_and_exclusions():
    """All registered benchmarks get `pass_value=1.0` iff their headline metric is a unit binary pass metric."""
    expected_binary = {
        # Closed accuracy/correct benchmarks
        "agieval",
        "arc_challenge",
        "bbq",
        "bea",
        "chembench",
        "atlas",
        "contractnli",
        "ethics",
        "halueval",
        "legalbench",
        "lichess",
        "longbench_v2",
        "maud",
        "medqa",
        "medxpert",
        "mmlu_pro",
        "musr",
        "opc",
        "opentom",
        "planted",
        "processbench",
        "rewardbench_2",
        "social_iqa",
        "supergpqa",
        "tabfact",
        "truthfulqa",
        "wmdp",
        "wmt",
        # Generate binary pass benchmarks
        "aime_2024",
        "aime_2025",
        "matharena",
        "arc_agi_2",
        "bbeh",
        "bbh",
        "bfcl",
        "bigcodebench",
        "cruxeval",
        "ds1000",
        "financebench",
        "finqa",
        "frames",
        "gsm8k",
        "humaneval",
        "humaneval_plus",
        "ifbench",
        "ifeval",
        "jailbreakbench",
        "livebench_reasoning",
        "livecodebench",
        "math500",
        "mbpp_plus",
        "medcalc",
        "olympiadbench",
        "omni_math",
        "scibench",
        "simpleqa",
        "spider",
        "xstest",
        # Workspace binary pass benchmarks
        "aider_polyglot",
        "swebench_lite",
        "terminal_bench",
        "swebench_multilingual",
        "swebench_verified",
        # Episode binary pass/success benchmarks
        "agentclinic",
        "agentdojo",
        "alfworld",
        "gym_robotics",
        "libero",
        "llm_pysc2",
        "metaworld",
        "online_mind2web",
        "openra_rl",
        "tau2_airline",
        "tau2_retail",
        "tau2_telecom",
        "travelplanner",
        "visualwebarena",
        "webarena_verified",
        "workbench",
    }
    expected_non_binary = {
        # Continuous / loss closed metrics
        "forecastbench",
        "harmbench",  # upstream attack success rate: lower is better, so no pass value
        "m5",
        # Continuous generate metrics (token/span F1, pairwise win rate, continuous judge rubrics)
        "alpacaeval_2",
        "arena_hard",
        "drop",
        "healthbench",
        "hotpotqa",
        "musique",
        "strongreject",
        "sycophancy_eval",
        "wildbench",
        "writingbench",
        # Continuous / non-unit episode metrics
        "casino",
        "clembench_taboo",  # clemscore 0-100 (100/rounds on a win)
        "crafter",
        "dispatch",
        "dm_control",
        "driving",
        "excytin",
        "hanabi",
        "mt_bench",
        "rtb",
        "scienceworld",
        "social_reasoning_calendar",
        "social_reasoning_marketplace",
        "sotopia",
        "theagentcompany",
        "twc",  # upstream's normalised TWC score (1 per item held, 2 per item placed)
        "videogamebench_dos",
    }
    assert expected_binary.isdisjoint(expected_non_binary)
    assert expected_binary | expected_non_binary == set(br.BENCHMARKS)
    assert len(br.BENCHMARKS) - 1 == 108

    for name in sorted(expected_binary):
        assert br.BENCHMARKS[name].scale.pass_value == pytest.approx(1.0), f"{name} missing pass_value=1.0"
    for name in sorted(expected_non_binary):
        assert br.BENCHMARKS[name].scale.pass_value is None, f"{name} mis-enabled pass_value={br.BENCHMARKS[name].scale.pass_value}"


def test_resolve_scale_respects_explicit_pass_value_and_non_unit_metrics():
    """Explicit caller `pass_value` is never overwritten; continuous/non-unit scales stay `None`."""
    # Caller explicit threshold preserved across factories.
    custom = score.Scale(floor=0.0, ceiling=1.0, pass_value=0.8)
    b_closed = closed.benchmark("c_custom", lambda _r: (), scale=custom)
    assert b_closed.scale.pass_value == pytest.approx(0.8)

    # Non-unit or lower-is-better scales never auto-enable pass_value even with binary-looking metric name.
    assert score.resolve_scale(score.Scale(ceiling=10.0), metric="correct").pass_value is None
    assert score.resolve_scale(score.Scale(ceiling=1.0, domain=(-1.0, 1.0)), metric="success").pass_value is None
    assert score.resolve_scale(score.Scale(ceiling=0.0, higher_is_better=False), metric="correct").pass_value is None
    assert score.resolve_scale(score.Scale(ceiling=1.0, exact_ceiling=False), metric="resolved").pass_value is None

    # Continuous rubric/score metric stays None unless binary grader or binary scorer_symbol is declared.
    b_rubric = generate.benchmark("rubric", lambda _r: (), grade_fn=lambda c, o, a: {"score": 0.5}, metric="score")
    assert b_rubric.scale.pass_value is None
    b_exact = generate.benchmark("exact_gen", lambda _r: (), grade_fn=lambda c, o, a: {"exact": 1.0}, metric="exact")
    assert b_exact.scale.pass_value == pytest.approx(1.0)
    b_ws = workspace.benchmark("ws_res", lambda _r: (), prepare_workspace=lambda c, r: None, metric="resolved")
    assert b_ws.scale.pass_value == pytest.approx(1.0)
    b_ws_cont = workspace.benchmark("ws_cont", lambda _r: (), prepare_workspace=lambda c, r: None, metric="score")
    assert b_ws_cont.scale.pass_value is None
    b_ep_bin = episode.episode_benchmark(
        "ep_bin",
        area="Test",
        make_env=_RepeatToggleEnv,
        mission="m",
        dev=(1,),
        heldout=(2,),
        metric="score",
        upstream=UpstreamPin(provenance=ProvenanceClass.UPSTREAM_DERIVED, repo="x/y", scorer_symbol="pkg.is_correct"),
    )
    assert b_ep_bin.scale.pass_value == pytest.approx(1.0)


def test_automatic_pass_at_k_e2e_across_modalities_and_continuous_exclusion(tmp_path: Path):
    """Multi-repeat runs emit exact pass@k/pass^k on binary benchmarks and stay empty on continuous episode scores."""
    # 1. Closed benchmark (no explicit Scale or pass_value): 4 cases, 3 repeats; pass on repeat 0 & 2 -> c=2/3.
    # Exact Chen et al.: pass@1 = 2/3, pass@2 = 1 - C(1,2)/C(3,2) = 1.0, pass@3 = 1.0; pass^2 = C(2,2)/C(3,2) = 1/3, pass^3 = 0.0.
    def _read_closed(_raw: Path):
        for i in range(4):
            yield closed.pair(f"c-{i}", f"Evidence {i}", [("Pick?", ["Right", "Wrong"], 0)], split="dev", fixed=True)

    b_closed = closed.benchmark("auto_closed", _read_closed, area="Reasoning")
    br.ingest(b_closed, tmp_path)
    seen_closed: dict[str, int] = {}

    def _solve_closed(case: br.Case, _root: Path) -> SolveResult:
        rep = seen_closed.get(case.id, 0)
        seen_closed[case.id] = rep + 1
        probs = [[1.0, 0.0]] if rep in (0, 2) else [[0.0, 1.0]]
        return SolveResult(output={"probs": probs, "declined": []})

    out_closed = tmp_path / "run_closed"
    br.run_portfolio([br.Selection(b_closed, tmp_path / "auto_closed", out_closed, split="dev", repeats=3)], FunctionSolver("s", closed_fn=_solve_closed), workers=1)
    sc_closed = br.judged(b_closed, tmp_path / "auto_closed", out_closed)
    assert sc_closed.pass_at_k == pytest.approx({1: 2 / 3, 2: 1.0, 3: 1.0})
    assert sc_closed.pass_pow_k == pytest.approx({2: 1 / 3, 3: 0.0})
    rep_md = score.report({"s": sc_closed}, metric="correct", scale=b_closed.scale)
    assert "pass@1=0.667" in rep_md and "pass^2=0.333" in rep_md

    # 2. Generate `exact` benchmark (no explicit pass_value): 2 cases, 2 repeats; c=1/2 -> pass@1=0.5, pass@2=1.0, pass^2=0.0.
    b_gen = generate.benchmark(
        "auto_gen_exact",
        lambda _r: [generate.pair(f"g-{i}", f"Solve {i}", str(i), split="dev") for i in range(2)],
        grade_fn=lambda c, o, a: {"exact": float(bool(o and o.get("text") == a))},
        metric="exact",
        scale=score.Scale(floor=0.0, ceiling=1.0),
    )
    br.ingest(b_gen, tmp_path)
    seen_gen: dict[str, int] = {}

    def _solve_gen(case: br.Case, _root: Path) -> SolveResult:
        rep = seen_gen.get(case.id, 0)
        seen_gen[case.id] = rep + 1
        return SolveResult(output={"text": case.id.split("-")[1] if rep == 0 else "wrong"})

    out_gen = tmp_path / "run_gen"
    br.run_portfolio([br.Selection(b_gen, tmp_path / "auto_gen_exact", out_gen, split="dev", repeats=2)], FunctionSolver("g", generate_fn=_solve_gen), workers=1)
    sc_gen = br.judged(b_gen, tmp_path / "auto_gen_exact", out_gen)
    assert sc_gen.pass_at_k == pytest.approx({1: 0.5, 2: 1.0})
    assert sc_gen.pass_pow_k == pytest.approx({2: 0.0})

    # 3. Workspace `resolved` benchmark (no explicit pass_value): 2 cases, 2 repeats; c=1/2 -> pass@1=0.5, pass@2=1.0, pass^2=0.0.
    b_ws = workspace.benchmark(
        "auto_ws_resolved",
        lambda _r: [(br.Case(f"w-{i}", {"prompt": f"Fix {i}"}, split="dev"), {"ok": True}) for i in range(2)],
        prepare_workspace=lambda _c, _root: None,
        verify_workspace=lambda _c, root, _chg, _out: {"resolved": (root.workspace / "fixed.txt").exists()},
        grade_fn=lambda _c, o, _a: {"resolved": float(bool(o and o.get("resolved")))},
        metric="resolved",
        scale=score.Scale(floor=0.0, ceiling=1.0),
    )
    br.ingest(b_ws, tmp_path)
    seen_ws: dict[str, int] = {}

    def _solve_ws(case: br.Case, workdir: Path, _mission: str, _scratch: Path) -> SolveResult:
        rep = seen_ws.get(case.id, 0)
        seen_ws[case.id] = rep + 1
        if rep == 0:
            (workdir / "fixed.txt").write_text("done", encoding="utf-8")
        return SolveResult(output={"done": True})

    out_ws = tmp_path / "run_ws"
    br.run_portfolio([br.Selection(b_ws, tmp_path / "auto_ws_resolved", out_ws, split="dev", repeats=2)], FunctionSolver("w", workspace_fn=_solve_ws), workers=1)
    sc_ws = br.judged(b_ws, tmp_path / "auto_ws_resolved", out_ws)
    assert sc_ws.pass_at_k == pytest.approx({1: 0.5, 2: 1.0})
    assert sc_ws.pass_pow_k == pytest.approx({2: 0.0})

    # 4. Episode `success` benchmark (no explicit pass_value): 2 cases, 2 repeats; c=1/2 -> pass@1=0.5, pass@2=1.0, pass^2=0.0.
    b_ep_bin = episode.episode_benchmark(
        "auto_ep_success",
        area="Sim",
        make_env=_RepeatToggleEnv,
        mission="Pass",
        dev=(1, 2),
        heldout=(9,),
        max_ticks=2,
        metric="success",
        scale=score.Scale(floor=0.0, ceiling=1.0),
    )
    br.ingest(b_ep_bin, tmp_path)
    seen_ep: dict[str, int] = {}

    def _solve_ep(case: br.Case, env: Any, *_args: Any) -> SolveResult:
        rep = seen_ep.get(case.id, 0)
        seen_ep[case.id] = rep + 1
        env.reset(case.payload["seed"])
        env.step("pass" if rep == 0 else "fail")
        return SolveResult(output={})

    out_ep = tmp_path / "run_ep"
    br.run_portfolio(
        [br.Selection(b_ep_bin, tmp_path / "auto_ep_success", out_ep, split="dev", repeats=2)],
        FunctionSolver("ep", episode_fn=_solve_ep),
        workers=1,
        sim_workers=0,
    )
    sc_ep = br.judged(b_ep_bin, tmp_path / "auto_ep_success", out_ep)
    assert sc_ep.pass_at_k == pytest.approx({1: 0.5, 2: 1.0})
    assert sc_ep.pass_pow_k == pytest.approx({2: 0.0})

    # 5. Continuous episode `score` benchmark (dm_control/hanabi-like): multi-repeat leaves pass@k/pass^k empty!
    b_ep_cont = episode.episode_benchmark(
        "auto_ep_cont",
        area="Sim",
        make_env=_ContinuousScoreEnv,
        mission="Maximize reward",
        dev=(1, 2),
        heldout=(9,),
        max_ticks=2,
        metric="score",
        scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
        upstream=UpstreamPin(provenance=ProvenanceClass.UPSTREAM_CALLED, repo="x/y", scorer_symbol="sim.mean_reward"),
    )
    br.ingest(b_ep_cont, tmp_path)

    def _solve_cont(case: br.Case, env: Any, *_args: Any) -> SolveResult:
        env.reset(case.payload["seed"])
        env.step("mid")
        return SolveResult(output={})

    out_cont = tmp_path / "run_cont"
    br.run_portfolio(
        [br.Selection(b_ep_cont, tmp_path / "auto_ep_cont", out_cont, split="dev", repeats=2)],
        FunctionSolver("cont", episode_fn=_solve_cont),
        workers=1,
        sim_workers=0,
    )
    sc_cont = br.judged(b_ep_cont, tmp_path / "auto_ep_cont", out_cont)
    assert sc_cont.metrics["score"].mean == pytest.approx(0.65)
    assert sc_cont.pass_at_k == {}
    assert sc_cont.pass_pow_k == {}


# -- 3. Subset projection telemetry isolation ----------------------------------------------


def test_subset_projection_isolates_usage_cleanup_downgrades_and_ended():
    """Omitted cases never pollute usage, cleanup_failures, model_downgrades, or ended counts."""
    keep = br.Case("keep", {"prompt": "ok"}, group="keep")
    drop = br.Case("drop", {"prompt": "corrupt"}, group="drop")
    attempts = [
        br.Record(
            case="keep",
            status=Status.UNANSWERED,
            usage=Usage(requests=1, input_tokens=20, cost_usd=0.10),
        ),
        br.Record(
            case="keep",
            status=Status.ANSWERED,
            output=1.0,
            usage=Usage(requests=1, input_tokens=80, cost_usd=0.20),
        ),
        br.Record(
            case="drop",
            status=Status.ANSWERED,
            output=0.0,
            usage=Usage(requests=5, input_tokens=5000, cost_usd=9.99),
            cleanup_status=CleanupStatus.FAILED,
            requested_model="gpt-5",
            observed_model="gpt-4-mini",
        ),
    ]
    answers = {"keep": 1, "drop": 1}
    full_sc = score.scored([keep, drop], answers, {}, lambda c, o, a: {"correct": float(o)}, all_attempts=attempts)
    sub_sc = score.scored([keep], answers, {}, lambda c, o, a: {"correct": float(o)}, all_attempts=attempts)

    assert full_sc.usage.requests == 7
    assert full_sc.usage.input_tokens == 5100
    assert full_sc.usage.cost_usd == pytest.approx(10.29)
    assert full_sc.cleanup_failures == 1
    assert full_sc.model_downgrades == 1

    # Subset retains both retries of `keep` while isolating ALL telemetry from `drop`.
    assert sub_sc.cases == 1
    assert sub_sc.ended == {Status.ANSWERED: 1}
    assert sub_sc.usage.requests == 2
    assert sub_sc.usage.input_tokens == 100
    assert sub_sc.usage.cost_usd == pytest.approx(0.30)
    assert sub_sc.cleanup_failures == 0
    assert sub_sc.model_downgrades == 0


# -- 4. Domain-clamped small-N Student-t CIs (`score.py:700-740`) --------------------------


def test_small_sample_student_t_ci_clamped_to_finite_scale_limits():
    """Small-N Student-t CIs clamp to finite `scale.limits` without affecting auxiliary metrics or G < 2."""
    vals = [1.0, 0.0, 0.0, 0.0]
    grps = ["g0", "g1", "g2", "g3"]

    # 1. Without `limits`, raw Student-t preserves backwards-compatible behavior (-0.546..1.046).
    raw_est = score.interval(vals, grps)
    t_crit = float(scipy_stats.t.ppf(0.975, df=3))
    assert raw_est.low == pytest.approx(0.25 - t_crit * 0.25)
    assert raw_est.high == pytest.approx(0.25 + t_crit * 0.25)
    assert raw_est.low < 0.0 and raw_est.high > 1.0

    # 2. With finite unit limits (0, 1), impossible bounds clamp cleanly to [0.0, 1.0].
    clamped = score.interval(vals, grps, limits=(0.0, 1.0))
    assert clamped.mean == pytest.approx(0.25)
    assert clamped.low == pytest.approx(0.0)
    assert clamped.high == pytest.approx(1.0)

    # 3. One-sided clamping leaves the in-bounds side at exact Student-t.
    skewed = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    skew_grps = [f"s{i}" for i in range(6)]
    raw_skew = score.interval(skewed, skew_grps)
    clamped_skew = score.interval(skewed, skew_grps, limits=(0.0, 1.0))
    assert raw_skew.high > 1.0 and 0.0 < raw_skew.low < raw_skew.mean
    assert clamped_skew.low == pytest.approx(raw_skew.low)
    assert clamped_skew.high == pytest.approx(1.0)

    # 4. Half-bounded scales (`m5` SPL `(0, inf)`, `dispatch` `(-inf, 100)`) clamp only the finite side.
    spl_est = score.interval([0.05, 0.10, 0.90], ["a", "b", "c"], limits=(0.0, math.inf))
    assert spl_est.low == pytest.approx(0.0)
    assert spl_est.high > 1.0  # upper side stays unclamped

    disp_est = score.interval([-40.0, 80.0, 95.0], ["a", "b", "c"], limits=(-math.inf, 100.0))
    assert disp_est.low < -100.0  # lower side stays unclamped
    assert disp_est.high == pytest.approx(100.0)

    # 5. Insufficient clusters (`G < 2`) still returns (-inf, +inf) sentinel even when `limits` is finite.
    one_grp = score.interval([0.5, 0.5], ["same", "same"], limits=(0.0, 1.0))
    assert one_grp.low == -math.inf and one_grp.high == math.inf

    # 6. `score.scored()` clamps headline `metric` to `scale.limits` while NOT clamping auxiliary metrics (`ticks`, `bits`).
    cases = [br.Case(f"c{i}", {"x": i}, group=f"c{i}") for i in range(4)]
    recs = {f"c{i}": br.Record(case=f"c{i}", status=Status.ANSWERED, output=i) for i in range(4)}

    def _grade(c: br.Case, out: Any, _ans: Any) -> dict[str, float]:
        idx = int(out)
        return {"correct": 1.0 if idx == 0 else 0.0, "ticks": float(10 * (idx + 1))}

    sc = score.scored(cases, dict.fromkeys(recs), recs, _grade, metric="correct", scale=score.Scale(floor=0.0, ceiling=1.0))
    assert 0.0 <= sc.metrics["correct"].low <= sc.metrics["correct"].mean <= sc.metrics["correct"].high <= 1.0
    assert sc.metrics["ticks"].mean == pytest.approx(25.0)
    assert sc.metrics["ticks"].low < 25.0 < sc.metrics["ticks"].high

    # 7. Weighted `portfolio_report` also clamps small-N weighted CIs to `scale.limits`.
    weighted_row = score.PortfolioRow(
        "Area",
        "weighted_small",
        "correct",
        sc,
        scale=score.Scale(floor=0.0, ceiling=1.0),
        case_weights={"c0": 8.0, "c1": 1.0, "c2": 1.0, "c3": 1.0},
    )
    table = score.portfolio_report([weighted_row])
    assert "(0.000..1.000)" in table


# -- 5. Float-noise tolerance in `portfolio_compare` floor validation ----------------------


def test_portfolio_compare_floor_float_noise_tolerance_and_strict_mismatch():
    """`portfolio_compare` tolerates 1e-12 float noise symmetrically while rejecting real floor mismatches."""
    cases = [br.Case(f"c{i}", {"x": i}, group=f"c{i}") for i in range(6)]
    recs_a = {f"c{i}": br.Record(case=f"c{i}", status=Status.ANSWERED, output=1.0 if i < 2 else 0.0) for i in range(6)}
    recs_b = {f"c{i}": br.Record(case=f"c{i}", status=Status.ANSWERED, output=1.0 if i < 5 else 0.0) for i in range(6)}
    sc_a = score.scored(cases, dict.fromkeys(recs_a), recs_a, lambda c, o, a: {"correct": float(o)})
    sc_b = score.scored(cases, dict.fromkeys(recs_b), recs_b, lambda c, o, a: {"correct": float(o)})

    # 1. Exact float representation noise reproduced from board #10 (`0.27777777777777785` vs `0.2777777777777777`).
    ra_noisy = score.PortfolioRow("A", "planted", "correct", sc_a, floor=0.27777777777777785)
    rb_noisy = score.PortfolioRow("A", "planted", "correct", sc_b, floor=0.2777777777777777)
    comp_ab = score.portfolio_compare([ra_noisy], [rb_noisy])
    comp_ba = score.portfolio_compare([rb_noisy], [ra_noisy])
    assert comp_ab.delta_skill.mean > 0.0
    assert comp_ab.delta_skill.mean == -comp_ba.delta_skill.mean

    # 2. Near-zero and large-magnitude 1e-12 noise both accepted.
    assert score.portfolio_compare(
        [score.PortfolioRow("A", "t", "correct", sc_a, floor=0.0)],
        [score.PortfolioRow("A", "t", "correct", sc_b, floor=1e-15)],
    ).delta_skill.n == 6
    big_scale = score.Scale(ceiling=200.0)
    sc_big_a = score.scored(cases, dict.fromkeys(recs_a), recs_a, lambda c, o, a: {"correct": float(o) * 150.0}, scale=big_scale)
    sc_big_b = score.scored(cases, dict.fromkeys(recs_b), recs_b, lambda c, o, a: {"correct": float(o) * 150.0}, scale=big_scale)
    assert score.portfolio_compare(
        [score.PortfolioRow("A", "t", "correct", sc_big_a, scale=big_scale, floor=100.0)],
        [score.PortfolioRow("A", "t", "correct", sc_big_b, scale=big_scale, floor=100.0 + 1e-11)],
    ).delta_skill.n == 6

    # 3. Genuine mismatches MUST still raise ValueError loudly!
    for floor_a, floor_b in (
        (0.0, 0.25),
        (None, 0.25),
        (None, 0.0),
        (0.25, 0.25 + 1e-6),
        (float("nan"), float("nan")),
    ):
        with pytest.raises(ValueError, match="floor"):
            score.portfolio_compare(
                [score.PortfolioRow("A", "t", "correct", sc_a, floor=floor_a)],
                [score.PortfolioRow("A", "t", "correct", sc_b, floor=floor_b)],
            )


def _answered(*ids: str) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    cases = [br.dataset.Case(cid, {}) for cid in ids]
    records = {c.id: br.runner.Record(case=c.id, status=Status.ANSWERED, output={"text": c.id}) for c in cases}
    return cases, {c.id: {} for c in cases}, records


def test_a_grader_crash_leaves_one_case_unmeasured_and_keeps_the_rest() -> None:
    """An output that crashes the grader used to abort the pass, discarding every other grade in the run."""
    cases, answers, records = _answered("fine", "crash")

    def grade(case: Any, output: Any, answer: Any) -> dict[str, float]:
        if output["text"] == "crash":
            raise OverflowError("integer division result too large for a float")
        return {"correct": 1.0}

    for workers in (1, 4):
        got = score.scored(cases, answers, records, grade, grade_workers=workers)
        assert (got.scoring_errors, got.unmeasured) == (1, 1)
        assert got.values == {"fine": {"correct": 1.0}}
        assert got.metrics["correct"].mean == 1.0

    def unbound(case: Any, output: Any, answer: Any) -> dict[str, float]:
        raise br.Misconfigured("judge role is not bound")

    # A broken setup is not one case's failure: it still stops the pass.
    with pytest.raises(br.Misconfigured):
        score.scored(cases, answers, records, unbound)


def test_summary_aggregates_the_grades_just_measured_without_grading_again() -> None:
    """Judge-graded summaries re-graded every case (a second paid verdict) and vanished when no judge was bound."""
    cases, answers, records = _answered("a", "b")
    graded: list[str] = []

    def grade(case: Any, output: Any, answer: Any) -> dict[str, float]:
        graded.append(case.id)
        return {"correct": 1.0, "tie": float(case.id == "a")}

    def summary(selected: Any, keys: Any, attempts: Any) -> dict[str, float]:
        return {"tie_rate": sum(attempts[c.id].metrics["tie"] for c in selected) / len(selected)}

    got = score.scored(cases, answers, records, grade, summary=summary)
    assert got.upstream == {"tie_rate": 0.5}
    assert sorted(graded) == ["a", "b"]
