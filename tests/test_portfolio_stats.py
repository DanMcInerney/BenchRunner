"""Comprehensive tests for BenchRunner dataset 3-split/fingerprint and portfolio statistical scoring upgrades."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats as scipy_stats

import benchrunner as br
from benchrunner.sets.planted import planted


def _make_scored(
    case_scores: dict[str, float],
    *,
    metric: str = "correct",
    groups: dict[str, str] | None = None,
    digests: dict[str, str] | None = None,
    unanswered: int = 0,
    unmeasured_ids: tuple[str, ...] = (),
    scoring_errors: int = 0,
) -> br.Scored:
    """Build a valid `Scored` object via public `score.interval` for deterministic portfolio tests."""
    grp = groups or {cid: cid for cid in case_scores}
    dig = dict(digests) if digests is not None else {cid: f"dig-{cid}" for cid in case_scores}
    for uid in unmeasured_ids:
        dig.setdefault(uid, f"dig-{uid}")
    ordered = sorted(case_scores)
    est = br.score.interval([case_scores[cid] for cid in ordered], [grp[cid] for cid in ordered])
    n_unans = unanswered if unanswered else len(unmeasured_ids)
    ended: dict[br.Status, int] = {br.Status.ANSWERED: len(case_scores)}
    if n_unans:
        ended[br.Status.UNANSWERED] = n_unans
    return br.Scored(
        cases=len(case_scores) + n_unans + scoring_errors,
        ended=ended,
        metrics={metric: est},
        bounds=None if (n_unans == 0 and scoring_errors == 0) else (0.0, 1.0),
        usage=br.Usage(requests=len(case_scores)),
        values={cid: {metric: val} for cid, val in case_scores.items()},
        groups=grp,
        scoring_errors=scoring_errors,
        case_digests=dig,
    )


def test_three_split_vault_partitioning_zero_leakage_and_backwards_parity(tmp_path: Path):
    """`vault=0.0` is bit-for-bit identical to 2-split defaults; `vault > 0` creates leak-free 3-way splits."""
    base_pairs = [
        (dataclasses.replace(case, group=f"doc-{i // 3}"), ans)
        for i, (case, ans) in enumerate(planted(cases=180, seed=17))
    ]
    # Add whitespace/case-variant duplicates tied to distinct mirror groups to test transitive closure.
    dup_pairs = list(base_pairs)
    for case, ans in base_pairs[:12]:
        loud = {"evidence": case.payload["evidence"].upper().replace("\n", "\n  "), "questions": case.payload["questions"]}
        dup_pairs.append((br.Case(id=f"dup-{case.id}", payload=loud, group=f"mirror-{case.id}"), ans))

    # 1. Backwards parity: `vault=0.0` omits `"vault"` from manifest.splits and matches default identically.
    m_default = br.dataset.write(tmp_path / "default", "x", dup_pairs, heldout=0.5)
    m_zero_vault = br.dataset.write(tmp_path / "zero_vault", "x", dup_pairs, heldout=0.5, vault=0.0)
    assert m_default.items_sha256 == m_zero_vault.items_sha256
    assert m_default.key_sha256 == m_zero_vault.key_sha256
    assert m_default.splits == m_zero_vault.splits
    assert set(m_default.splits) == {"dev", "heldout"}

    # 2. 3-split vault > 0: all three splits populated, input-order invariant, zero group/content overlap.
    m_v1 = br.dataset.write(tmp_path / "v1", "x", dup_pairs, heldout=0.35, vault=0.20)
    m_v2 = br.dataset.write(tmp_path / "v2", "x", list(reversed(dup_pairs)), heldout=0.35, vault=0.20)
    assert m_v1.items_sha256 == m_v2.items_sha256
    assert set(m_v1.splits) == {"dev", "heldout", "vault"}
    assert all(m_v1.splits[s] > 0 for s in ("dev", "heldout", "vault")), m_v1.splits
    assert sum(m_v1.splits.values()) == len(dup_pairs)

    by_split = {sp: br.dataset.cases(tmp_path / "v1", split=sp) for sp in br.dataset.SPLITS}
    for left, right in (("dev", "heldout"), ("dev", "vault"), ("heldout", "vault")):
        g_left = {c.group for c in by_split[left] if c.group}
        g_right = {c.group for c in by_split[right] if c.group}
        assert g_left.isdisjoint(g_right), f"group leak between {left} and {right}"
        c_left = {br.dataset.public_content(c.payload) for c in by_split[left]}
        c_right = {br.dataset.public_content(c.payload) for c in by_split[right]}
        assert c_left.isdisjoint(c_right), f"content leak between {left} and {right}"

    # 3. Explicit case.split="vault" override works and cross-split conflict raises ValueError loudly.
    pinned = [
        (br.Case(id="a1", payload={"text": "alpha"}, group="g1", split="dev"), {"answers": [0]}),
        (br.Case(id="a2", payload={"text": "beta"}, group="g2", split="heldout"), {"answers": [0]}),
        (br.Case(id="a3", payload={"text": "gamma"}, group="g3", split="vault"), {"answers": [0]}),
    ]
    m_pin = br.dataset.write(tmp_path / "pinned", "p", pinned)
    assert m_pin.splits == {"dev": 1, "heldout": 1, "vault": 1}
    assert [c.id for c in br.dataset.cases(tmp_path / "pinned", split="vault")] == ["a3"]

    # sample_cases(..., split="dev") never leaks vault cases even when dev has fewer cases than count.
    samples = br.dataset.sample_cases(tmp_path / "pinned", exclude_ids=set(), count=3, split="dev")
    assert all(c.split != "vault" for c in samples)

    # Conflict: same group placed into dev and vault MUST raise ValueError.
    conflict = [
        (br.Case(id="c1", payload={"text": "one"}, group="shared", split="dev"), {"answers": [0]}),
        (br.Case(id="c2", payload={"text": "two"}, group="shared", split="vault"), {"answers": [0]}),
    ]
    with pytest.raises(ValueError, match="tied to cases placed in another split"):
        br.dataset.write(tmp_path / "conflict", "c", conflict)

    # Invalid split fractions fail loudly.
    with pytest.raises(ValueError, match="heldout \\+ vault"):
        br.dataset.write(tmp_path / "bad_frac", "c", pinned, heldout=0.6, vault=0.5)
    with pytest.raises(ValueError, match="vault must lie"):
        br.dataset.write(tmp_path / "neg_vault", "c", pinned, heldout=0.5, vault=-0.1)


def test_preserve_groups_multi_stratum_prefix_balance_and_unbanded_parity(tmp_path: Path):
    """`preserve_groups=True` keeps grouped items contiguous AND interleaves strata across any prefix."""
    strata = ("easy", "medium", "hard", "extreme")
    pairs: list[tuple[br.Case, dict[str, Any]]] = []
    for stratum in strata:
        for g_idx in range(8):
            gid = f"{stratum}-g{g_idx:02d}"
            for polarity, mark in (("pos", 0), ("neg", 1)):
                c, ans = br.closed.pair(
                    f"{gid}-{polarity}",
                    f"Evidence for {gid} ({polarity})",
                    [("Valid?", ["Yes", "No"], mark)],
                    group=gid,
                    split="dev",
                    band=f"{stratum}: {polarity}",
                    fixed=True,
                )
                pairs.append((c, ans))

    m1 = br.dataset.write(tmp_path / "grp1", "grp", pairs, preserve_groups=True)
    m2 = br.dataset.write(tmp_path / "grp2", "grp", list(reversed(pairs)), preserve_groups=True)
    assert m1.items_sha256 == m2.items_sha256

    ans_map = br.dataset.key(tmp_path / "grp1")
    for limit in (8, 16, 24, 32):
        sliced = br.dataset.cases(tmp_path / "grp1", split="dev", limit=limit)
        assert len(sliced) == limit
        # 1. Every matched pair stays contiguous!
        for k in range(0, limit, 2):
            assert sliced[k].group == sliced[k + 1].group
        # 2. Every stratum has exact balanced representation (`limit // 8` pairs = `limit // 4` items each)!
        stratum_counts = Counter(ans_map[c.id]["band"].split(":")[0] for c in sliced)
        assert set(stratum_counts.keys()) == set(strata)
        assert set(stratum_counts.values()) == {limit // 4}, stratum_counts

    # Unbanded `preserve_groups=True` preserves exact `_rank(group)` ordering deterministically.
    unbanded = [
        (br.Case(id=f"g{i}-{k}", payload={"text": f"item {i}-{k}"}, group=f"g{i}", split="dev"), {"answers": [0]})
        for i in range(6)
        for k in (0, 1)
    ]
    br.dataset.write(tmp_path / "unbanded", "u", unbanded, preserve_groups=True)
    got = br.dataset.cases(tmp_path / "unbanded", split="dev")
    seen_groups = [got[k].group for k in range(0, len(got), 2)]
    assert seen_groups == sorted(seen_groups, key=br.dataset._rank)


def test_suite_fingerprint_determinism_and_validation(tmp_path: Path):
    """`suite_fingerprint` returns deterministic Merkle snapshots sensitive to items, split, limit, and ids."""
    b1 = br.closed.benchmark("alpha", lambda _r: planted(cases=20, seed=1), area="A")
    b2 = br.closed.benchmark("beta", lambda _r: planted(cases=20, seed=2), area="B")
    br.ingest(b1, tmp_path)
    br.ingest(b2, tmp_path)
    dirs = {"alpha": tmp_path / "alpha", "beta": tmp_path / "beta"}

    fp1 = br.suite_fingerprint(dirs, split="heldout")
    fp2 = br.suite_fingerprint({"beta": dirs["beta"], "alpha": dirs["alpha"]}, split="heldout")
    assert fp1 == fp2
    assert fp1["version"] == 1
    assert fp1["split"] == "heldout"
    assert len(fp1["fingerprint"]) == 64
    assert set(fp1["benchmarks"]) == {"alpha", "beta"}
    for binfo in fp1["benchmarks"].values():
        assert set(binfo) == {"items_sha256", "case_ids_sha256", "n_cases"}
        assert binfo["n_cases"] > 0

    # Changing split or limit changes the Merkle fingerprint.
    fp_dev = br.suite_fingerprint(dirs, split="dev")
    fp_lim = br.suite_fingerprint(dirs, split="heldout", limit=3)
    assert fp_dev["fingerprint"] != fp1["fingerprint"]
    assert fp_lim["fingerprint"] != fp1["fingerprint"]
    assert all(b["n_cases"] == 3 for b in fp_lim["benchmarks"].values())

    # Explicit ids: order-invariant for the same id set, distinct for different sets.
    held_a = [c.id for c in br.dataset.cases(dirs["alpha"], split="heldout")[:3]]
    fp_ids_1 = br.suite_fingerprint(dirs, split="heldout", ids={"alpha": held_a})
    fp_ids_2 = br.suite_fingerprint(dirs, split="heldout", ids={"alpha": list(reversed(held_a))})
    assert fp_ids_1["fingerprint"] == fp_ids_2["fingerprint"]
    assert fp_ids_1["benchmarks"]["alpha"]["n_cases"] == 3

    # Invalid arguments fail loudly.
    with pytest.raises(ValueError, match="unknown split"):
        br.suite_fingerprint(dirs, split="bogus")
    with pytest.raises(KeyError, match="unknown benchmark"):
        br.suite_fingerprint(dirs, ids={"nonexistent": ["id-1"]})


def test_scale_bounded_skill_geometry_and_raw_first_brier_propriety():
    """`Scale.bounded_skill` bounds to [-1, +1] for higher/lower metrics and preserves Brier propriety when applied to means."""
    # 1. Higher-is-better with non-zero floor (e.g. 4-choice accuracy).
    hi = br.Scale(ceiling=1.0, floor=0.25, worst=0.0, higher_is_better=True)
    assert hi.bounded_skill(1.0) == pytest.approx(1.0)
    assert hi.bounded_skill(0.625) == pytest.approx(0.5)
    assert hi.bounded_skill(0.25) == pytest.approx(0.0)
    assert hi.bounded_skill(0.125) == pytest.approx(-0.5)
    assert hi.bounded_skill(0.0) == pytest.approx(-1.0)
    assert hi.bounded_skill(-0.5) == pytest.approx(-1.0)
    assert hi.bounded_skill(1.5) == pytest.approx(1.0)
    # Exact parity with Scale.skill on [floor, ceiling].
    for v in (0.25, 0.4, 0.7, 1.0):
        assert hi.bounded_skill(v) == pytest.approx(hi.skill(v))

    # 2. Lower-is-better Brier score (fixes unbounded -3.0 blowup at Brier=1.0!).
    brier = br.Scale(ceiling=0.0, floor=0.25, worst=1.0, higher_is_better=False)
    assert brier.skill(1.0) == pytest.approx(-3.0)  # legacy unbounded behavior intact
    assert brier.bounded_skill(0.0) == pytest.approx(1.0)
    assert brier.bounded_skill(0.125) == pytest.approx(0.5)
    assert brier.bounded_skill(0.25) == pytest.approx(0.0)
    assert brier.bounded_skill(0.625) == pytest.approx(-0.5)
    assert brier.bounded_skill(1.0) == pytest.approx(-1.0)
    assert brier.bounded_skill(2.0) == pytest.approx(-1.0)
    assert brier.bounded_skill(-0.1) == pytest.approx(1.0)

    # 3. Unbounded lower-is-better (e.g., log-loss with worst=+inf) uses C^1 smooth hyperbolic tail.
    logloss = br.Scale(ceiling=0.0, floor=0.5, worst=float("inf"), higher_is_better=False)
    assert logloss.bounded_skill(0.0) == pytest.approx(1.0)
    assert logloss.bounded_skill(0.5) == pytest.approx(0.0)
    assert logloss.bounded_skill(1.0) == pytest.approx(-0.5)
    assert -1.0 < logloss.bounded_skill(100.0) < -0.99

    # 4. Non-finite inputs and vectorized parity.
    assert math.isnan(brier.bounded_skill(float("nan")))
    assert hi.bounded_skill(float("inf")) == 1.0 and hi.bounded_skill(float("-inf")) == -1.0
    assert brier.bounded_skill(float("-inf")) == 1.0 and brier.bounded_skill(float("inf")) == -1.0
    grid = np.array([-0.2, 0.0, 0.1, 0.25, 0.5, 1.0, 1.5])
    vec = brier._bounded_skill_array(grid)
    for x, y in zip(grid, vec, strict=True):
        assert y == pytest.approx(brier.bounded_skill(float(x)))

    # 5. CRITICAL MATHEMATICAL INVARIANT — Raw-First Brier Strict Propriety:
    # Applying piecewise bounded_skill PER-CASE creates a convex kink where lying q=1.0 beats truthful p=0.55!
    p_true = 0.55

    def _per_case_expected_bounded(q: float) -> float:
        return p_true * brier.bounded_skill((q - 1.0) ** 2) + (1.0 - p_true) * brier.bounded_skill((q - 0.0) ** 2)

    def _raw_mean_then_bounded(q: float) -> float:
        expected_raw_brier = p_true * (q - 1.0) ** 2 + (1.0 - p_true) * (q - 0.0) ** 2
        return brier.bounded_skill(expected_raw_brier)

    # Demonstrate WHY per-case application is forbidden (kink makes lying q=1.0 beat truthful q=0.55):
    assert _per_case_expected_bounded(1.0) > _per_case_expected_bounded(p_true)
    # Prove aggregating RAW Brier FIRST then applying bounded_skill at benchmark mean restores STRICT propriety!
    truthful_val = _raw_mean_then_bounded(p_true)
    for bad_q in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
        assert truthful_val > _raw_mean_then_bounded(bad_q), f"q={bad_q} beat truthful p={p_true}"


def test_small_sample_wilson_and_cluster_t_intervals():
    """`interval()` uses exact Wilson on binary 0/n & n/n, Student-t for G < 15, and never misapplies Wilson to 0 diffs."""
    z = float(scipy_stats.norm.ppf(0.975))
    z2 = z * z

    # 1. Binary n/n (10/10) -> exact Wilson score interval, NEVER fake zero-width [1.0, 1.0]!
    est_all_one = br.score.interval([1.0] * 10, [f"c{i}" for i in range(10)])
    assert est_all_one.mean == pytest.approx(1.0)
    assert est_all_one.high == pytest.approx(1.0)
    assert est_all_one.low == pytest.approx(10.0 / (10.0 + z2))
    assert est_all_one.low < 0.75

    # 2. Binary 0/n (0/20) -> exact Wilson upper bound (~0.161, matching Rule of Three ~3/20).
    est_all_zero = br.score.interval([0.0] * 20, [f"c{i}" for i in range(20)])
    assert est_all_zero.mean == pytest.approx(0.0)
    assert est_all_zero.low == pytest.approx(0.0)
    assert est_all_zero.high == pytest.approx(z2 / (20.0 + z2))
    assert 0.15 < est_all_zero.high < 0.17

    # 3. Clustered binary n/n (20 items across only G=4 independent clusters) uses n_eff=4, NOT 20!
    est_clustered = br.score.interval([1.0] * 20, [f"doc-{i // 5}" for i in range(20)])
    assert est_clustered.low == pytest.approx(4.0 / (4.0 + z2))
    assert est_clustered.n == 20

    # 4. Non-binary zero-variance constant (0.5) stays tight; paired identical runs stay [0.0, 0.0]!
    est_const = br.score.interval([0.5] * 10, [f"c{i}" for i in range(10)])
    assert est_const.low == pytest.approx(0.5) and est_const.high == pytest.approx(0.5)
    sc_same = _make_scored({f"c{i}": float(i % 2) for i in range(10)})
    gap_same = br.score.compare(sc_same, sc_same, "correct")
    assert gap_same.mean == 0.0 and gap_same.low == 0.0 and gap_same.high == 0.0

    # 5. Small independent cluster count (G = 8 < 15, non-degenerate variance) uses exact cluster Student-t_{G-1}.
    vals = [0.1, 0.3, 0.5, 0.7, 0.2, 0.9, 0.4, 0.6]
    groups = [f"g{i}" for i in range(8)]
    est_t = br.score.interval(vals, groups)
    arr = np.asarray(vals)
    expected_se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    expected_t = float(scipy_stats.t.ppf(0.975, df=7))
    assert est_t.mean == pytest.approx(float(arr.mean()))
    assert est_t.low == pytest.approx(float(arr.mean()) - expected_t * expected_se)
    assert est_t.high == pytest.approx(float(arr.mean()) + expected_t * expected_se)

    # 6. Larger cluster count (G = 30 >= 15) uses deterministic cluster bootstrap.
    rng = np.random.default_rng(42)
    big_vals = rng.uniform(0.0, 1.0, size=30).tolist()
    big_grps = [f"g{i}" for i in range(30)]
    est_b1 = br.score.interval(big_vals, big_grps, seed=0)
    est_b2 = br.score.interval(big_vals, big_grps, seed=0)
    assert est_b1 == est_b2
    assert est_b1.low < est_b1.mean < est_b1.high


def test_portfolio_summary_hierarchical_ci_iqm_and_effective_floor(tmp_path: Path):
    """`portfolio_summary` bounds catastrophic scores, computes hierarchical cluster CI & IQM, and `portfolio_rows` enforces stronger audit floor."""
    # 4 areas: 3 strong areas (+0.80) + 1 catastrophic Brier=1.0 area (unbounded -3.0 -> bounded -1.0!).
    sc_good = _make_scored({f"c{i}": 1.0 if i < 16 else 0.0 for i in range(20)}, metric="correct")
    sc_brier_bad = _make_scored({f"b{i}": 1.0 for i in range(20)}, metric="brier")
    brier_scale = br.Scale(ceiling=0.0, floor=0.25, worst=1.0, higher_is_better=False)

    rows = [
        br.PortfolioRow("Area 1", "b1", "correct", sc_good, br.Scale(floor=0.0, ceiling=1.0)),
        br.PortfolioRow("Area 2", "b2", "correct", sc_good, br.Scale(floor=0.0, ceiling=1.0)),
        br.PortfolioRow("Area 3", "b3", "correct", sc_good, br.Scale(floor=0.0, ceiling=1.0)),
        br.PortfolioRow("Area 4", "b_catastrophic", "brier", sc_brier_bad, brier_scale),
    ]
    summary = br.portfolio_summary(rows)
    # Bounded macro = (0.8 + 0.8 + 0.8 - 1.0) / 4 = +0.35 (would be -0.15 if unbounded -3.0!).
    assert summary["macro_skill"] == pytest.approx(0.35)
    # IQM trims lowest (-1.0) and highest (+0.8) -> mean of middle two (+0.8, +0.8) = +0.80!
    assert summary["iqm_skill"] == pytest.approx(0.80)
    assert summary["areas"]["Area 4"] == pytest.approx(-1.0)
    # Hierarchical cluster-bootstrap CI spans macro_skill with non-zero width from the 3 stochastic areas.
    ci = summary["macro_ci"]
    assert isinstance(ci, br.Estimate)
    assert ci.mean == pytest.approx(0.35)
    assert ci.low < ci.mean < ci.high
    assert ci.n == 80

    # Input row permutation invariance for macro_skill, iqm_skill, AND macro_ci!
    summary_rev = br.portfolio_summary(list(reversed(rows)))
    assert summary_rev["macro_skill"] == pytest.approx(summary["macro_skill"])
    assert summary_rev["iqm_skill"] == pytest.approx(summary["iqm_skill"])
    assert summary_rev["macro_ci"] == summary["macro_ci"]

    # Fewer than 4 areas -> IQM falls back to macro_skill.
    small_summary = br.portfolio_summary(rows[:3])
    assert small_summary["iqm_skill"] == pytest.approx(small_summary["macro_skill"])

    # Markdown report surfaces 95% CI and IQM cleanly.
    md = br.portfolio_report(rows)
    assert "95% CI" in md and "IQM +0.8000" in md and "-1.000" in md

    # `portfolio_rows()` uses stronger effective floor when audit detects a shortcut above scale.floor!
    leaky = br.closed.benchmark(
        "leaky_with_scale_floor",
        lambda _raw: planted(cases=80, seed=6, first=1.0),
        area="Audit",
        scale=br.Scale(floor=0.25, ceiling=1.0),
    )
    br.ingest(leaky, tmp_path)
    sel = br.Selection(leaky, tmp_path / "leaky_with_scale_floor", tmp_path / "run_leaky", split="dev", limit=40)
    br.run_portfolio([sel], br.benchmark.impostor_solver("first"), workers=4)
    (prow,) = br.portfolio_rows([sel])
    assert prow.floor is not None and prow.floor > 0.65
    assert prow.scale.bounded_skill(prow.scored.metrics["correct"].mean, prow.floor) == pytest.approx(0.0, abs=1e-6)


def test_portfolio_compare_overlap_backfill_holm_crv_and_contested():
    """`portfolio_compare` handles swap-safe overlap, digest drift, backfill plans, Holm-Bonferroni CRV, and contested runs."""
    # Build 4 areas / 4 shared benchmarks + 1 removed in A + 1 added in B.
    # b_gain: 20 cases, A=0.50 -> B=0.80 (+0.30 win); B also has 2 extra new cases (`c20`, `c21`) -> backfill missing_in_a!
    # b_drift: 10 cases, 4 cases mutated in case_digest -> overlap 6/14 < 0.75 -> low_overlap_benchmarks!
    # b_noisy_drop: 20 cases, 2 cases dropped (-0.10 < -0.05) -> NOT Holm-significant -> must NOT trigger CRV!
    # b_catastrophic: 20 cases, 14 cases dropped (-0.70 < -0.05) -> Holm-significant -> MUST trigger CRV!
    a_gain = {f"c{i:02d}": 1.0 if i < 10 else 0.0 for i in range(20)}
    b_gain = {f"c{i:02d}": 1.0 if i < 16 else 0.0 for i in range(20)} | {"c20": 1.0, "c21": 1.0}

    a_drift = {f"d{i:02d}": 0.5 for i in range(10)}
    b_drift = {f"d{i:02d}": 0.5 for i in range(10)}
    dig_a_drift = {f"d{i:02d}": f"orig-{i}" for i in range(10)}
    dig_b_drift = {f"d{i:02d}": (f"mutated-{i}" if i < 4 else f"orig-{i}") for i in range(10)}

    a_noisy = {f"n{i:02d}": 1.0 if i < 10 else 0.0 for i in range(20)}
    b_noisy = {f"n{i:02d}": 1.0 if i < 8 else 0.0 for i in range(20)}  # 2/20 drop: delta=-0.10, p_t ~ 0.081

    a_crash = {f"k{i:02d}": 1.0 if i < 16 else 0.0 for i in range(20)}
    b_crash = {f"k{i:02d}": 1.0 if i < 2 else 0.0 for i in range(20)}  # 14/20 drop: delta=-0.70, p_t << 0.001

    rows_a = [
        br.PortfolioRow("Area 1", "b_gain", "correct", _make_scored(a_gain)),
        br.PortfolioRow("Area 2", "b_drift", "correct", _make_scored(a_drift, digests=dig_a_drift)),
        br.PortfolioRow("Area 3", "b_noisy_drop", "correct", _make_scored(a_noisy)),
        br.PortfolioRow("Area 4", "b_catastrophic", "correct", _make_scored(a_crash)),
        br.PortfolioRow("Area 5", "b_removed", "correct", _make_scored({"r0": 1.0, "r1": 0.0})),
    ]
    rows_b = [
        br.PortfolioRow("Area 1", "b_gain", "correct", _make_scored(b_gain)),
        br.PortfolioRow("Area 2", "b_drift", "correct", _make_scored(b_drift, digests=dig_b_drift)),
        br.PortfolioRow("Area 3", "b_noisy_drop", "correct", _make_scored(b_noisy)),
        br.PortfolioRow("Area 4", "b_catastrophic", "correct", _make_scored(b_crash)),
        br.PortfolioRow("Area 6", "b_added", "correct", _make_scored({"x0": 1.0, "x1": 1.0})),
    ]

    comp = br.portfolio_compare(rows_a, rows_b, crv_delta=-0.05, alpha=0.05)
    assert isinstance(comp, br.PortfolioComparison)
    assert comp.added_benchmarks == ("b_added",)
    assert comp.removed_benchmarks == ("b_removed",)
    assert comp.wins == 1 and comp.losses == 2 and comp.ties == 1
    assert comp.benchmark_deltas["b_gain"] == pytest.approx(0.30)
    assert comp.benchmark_deltas["b_drift"] == pytest.approx(0.0)
    assert comp.benchmark_deltas["b_noisy_drop"] == pytest.approx(-0.10)
    assert comp.benchmark_deltas["b_catastrophic"] == pytest.approx(-0.70)

    # Equal-area paired delta across 4 shared areas: (+0.30 + 0.0 - 0.10 - 0.70) / 4 = -0.125.
    assert comp.delta_skill.mean == pytest.approx(-0.125)
    assert comp.delta_skill.n == 20 + 6 + 20 + 20
    # IQM trims lowest (-0.70) and highest (+0.30) -> mean(0.0, -0.10) = -0.05!
    assert comp.iqm_delta == pytest.approx(-0.05)

    # Backfill plan pinpoints exact missing coordinates for added/removed/new/drifted cases.
    assert comp.backfill_plan["b_gain"] == {"missing_in_a": ["c20", "c21"], "missing_in_b": []}
    assert comp.backfill_plan["b_added"] == {"missing_in_a": ["x0", "x1"], "missing_in_b": []}
    assert comp.backfill_plan["b_removed"] == {"missing_in_a": [], "missing_in_b": ["r0", "r1"]}
    assert comp.backfill_plan["b_drift"]["missing_in_a"] == ["d00", "d01", "d02", "d03"]
    assert comp.low_overlap_benchmarks == ("b_drift",)

    # Holm-Bonferroni CRV catches b_catastrophic while ignoring noisy b_noisy_drop!
    assert comp.crv_triggered == ("b_catastrophic",)

    # Unanimous zero-variance wipeout (every case drops by -1.0 -> se=0) MUST still trigger CRV!
    r_wipe_a = [br.PortfolioRow("A", "wipe", "correct", _make_scored({f"w{i}": 1.0 for i in range(10)}))]
    r_wipe_b = [br.PortfolioRow("A", "wipe", "correct", _make_scored({f"w{i}": 0.0 for i in range(10)}))]
    comp_wipe = br.portfolio_compare(r_wipe_a, r_wipe_b, crv_delta=-0.05, alpha=0.05)
    assert comp_wipe.crv_triggered == ("wipe",)

    # Contested & unmeasured detection: B looks better on 5 answered cases (+0.30), but 5 unanswered flip conservative delta negative!
    sc_cont_a = _make_scored({f"u{i}": 0.5 for i in range(10)})
    sc_cont_b = _make_scored({f"u{i}": 0.8 for i in range(5)}, unmeasured_ids=tuple(f"u{i}" for i in range(5, 10)))
    comp_cont = br.portfolio_compare(
        [br.PortfolioRow("A", "flaky", "correct", sc_cont_a)],
        [br.PortfolioRow("A", "flaky", "correct", sc_cont_b)],
    )
    assert comp_cont.unmeasured_benchmarks == ("flaky",)
    assert comp_cont.contested_benchmarks == ("flaky",)

    # Null-treatment identity: comparing a portfolio against itself yields exact 0 delta, 0 CRV, empty backfill.
    comp_null = br.portfolio_compare(rows_a, rows_a)
    assert comp_null.delta_skill.mean == pytest.approx(0.0)
    assert comp_null.crv_triggered == ()
    assert comp_null.backfill_plan == {}

    # Markdown formatter surfaces key signals cleanly.
    md = br.format_portfolio_compare(comp)
    assert "CRV VETO triggered: b_catastrophic" in md
    assert "LOW OVERLAP (<75%): b_drift" in md
    assert "Backfill required:" in md


def test_paired_cohort_compare_on_non_decomposable_pr_auc_and_macro_f1():
    """`paired_cohort_compare` detects real PR-AUC / macro-F1 gains, respects exact vs MC permutations, and satisfies symmetry."""

    def _pr_auc(items: Any) -> float:
        """Exact area under precision-recall curve (step-wise average precision) over `(y_true, y_score)` pairs."""
        ranked = sorted(items, key=lambda pair: (-pair[1], pair[0]))
        total_pos = sum(1 for y, _ in ranked if y == 1)
        if total_pos == 0:
            return float("nan")
        tp = 0
        ap = 0.0
        for idx, (y, _) in enumerate(ranked, 1):
            if y == 1:
                tp += 1
                ap += tp / idx
        return ap / total_pos

    # 1. Exact permutation test on G = 8 independent entity cohorts (2^8 = 256 <= 2000).
    rng = np.random.default_rng(7)
    units_a: dict[str, list[tuple[int, float]]] = {}
    units_b: dict[str, list[tuple[int, float]]] = {}
    for g in range(8):
        ys = [1, 1, 0, 0, 0, 0, 0, 0]
        # System A is barely above noise; System B strongly ranks positives above negatives in every entity.
        scores_a = [float(0.55 + rng.normal(0, 0.20)) if y == 1 else float(0.45 + rng.normal(0, 0.20)) for y in ys]
        scores_b = [float(0.92 + rng.normal(0, 0.05)) if y == 1 else float(0.15 + rng.normal(0, 0.08)) for y in ys]
        units_a[f"entity-{g:02d}"] = list(zip(ys, scores_a, strict=True))
        units_b[f"entity-{g:02d}"] = list(zip(ys, scores_b, strict=True))
    units_a["only-a"] = [(1, 0.5), (0, 0.5)]
    units_b["only-b"] = [(1, 0.9), (0, 0.1)]

    res = br.paired_cohort_compare(units_a, units_b, _pr_auc, higher_is_better=True, resamples=500, permutations=2000, seed=0)
    assert isinstance(res, br.CohortComparison)
    assert res.n_units == 8
    assert res.exact_permutation is True
    assert res.only_in_a == ("only-a",)
    assert res.only_in_b == ("only-b",)
    assert res.metric_b > res.metric_a + 0.20
    assert res.delta.mean == pytest.approx(res.metric_b - res.metric_a)
    assert res.delta.low > 0.0
    assert res.p_value < 0.05

    # Exact antisymmetry under A <-> B swap!
    res_swap = br.paired_cohort_compare(units_b, units_a, _pr_auc, higher_is_better=True, resamples=500, permutations=2000, seed=0)
    assert res_swap.delta.mean == pytest.approx(-res.delta.mean)
    assert res_swap.delta.low == pytest.approx(-res.delta.high)
    assert res_swap.delta.high == pytest.approx(-res.delta.low)
    assert res_swap.p_value == pytest.approx(res.p_value)

    # Null-treatment identity: comparing A against A gives delta == 0 and p == 1.0.
    res_null = br.paired_cohort_compare(units_a, units_a, _pr_auc, resamples=200, permutations=500, seed=0)
    assert res_null.delta.mean == pytest.approx(0.0)
    assert res_null.p_value == pytest.approx(1.0)

    # 2. Monte-Carlo permutation regime (G = 14 -> 2^14 = 16384 > 500) on macro F1.
    def _macro_f1(items: Any) -> float:
        tp = sum(1 for y, p in items if y == 1 and p == 1)
        fp = sum(1 for y, p in items if y == 0 and p == 1)
        fn = sum(1 for y, p in items if y == 1 and p == 0)
        tn = sum(1 for y, p in items if y == 0 and p == 0)
        f1_pos = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        f1_neg = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
        return 0.5 * (f1_pos + f1_neg)

    mc_a = {f"blk-{g:02d}": [(1, 1), (1, 0), (0, 1), (0, 0)] for g in range(14)}
    mc_b = {f"blk-{g:02d}": [(1, 1), (1, 1), (0, 0), (0, 0)] for g in range(14)}
    res_mc = br.paired_cohort_compare(mc_a, mc_b, _macro_f1, resamples=300, permutations=500, seed=0)
    assert res_mc.exact_permutation is False
    assert res_mc.metric_a == pytest.approx(0.5)
    assert res_mc.metric_b == pytest.approx(1.0)
    assert res_mc.p_value < 0.01

    # No shared units raises ValueError loudly.
    with pytest.raises(ValueError, match="no shared independent units"):
        br.paired_cohort_compare({"a": [(1, 1)]}, {"b": [(1, 1)]}, _macro_f1)
