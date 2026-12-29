"""Check shared closed/upstream metric calculations against independent reference implementations."""

from __future__ import annotations

from statistics import mean

import pytest

from benchrunner import audit, closed, score
from benchrunner.runner import Record, Status
from benchrunner.sets import dispatch, forecastbench, musr
from benchrunner.types import ProvenanceClass, UpstreamPin


def test_forecastbench_matches_binary_brier_and_constant_reference():
    cases, answers, records, losses = [], {}, {}, []
    # Check both outcomes, wrong certainties and the neutral prediction on a decline.
    for i, (event, p) in enumerate([(1, 0.82), (0, 0.7), (0, 1), (1, 0), (0, None)]):
        case, key = closed.pair(str(i), "", [("?", ["Yes", "No"], 1 - event)])
        cases.append(case)
        answers[case.id] = key
        output = None if p is None else {"probs": [[p, 1 - p]]}
        records[case.id] = Record(case=case.id, status=Status.DECLINED if p is None else Status.ANSWERED, output=output)
        losses.append(((0.5 if p is None else p) - event) ** 2)
    scored = score.scored(
        cases,
        answers,
        records,
        forecastbench.grade,
        "brier",
        summary=forecastbench.BENCHMARK.summary,
        scale=forecastbench.BENCHMARK.scale,
    )
    assert [scored.values[c.id]["brier"] for c in cases] == pytest.approx(losses)
    assert scored.metrics["brier"].mean == pytest.approx(mean(losses))
    # One imputed forecast of five (20%) is over upstream's 5% cutoff: the round is dropped and the
    # leaderboard figures are withheld rather than approximated.
    assert scored.upstream == pytest.approx({"imputed_pct": 20.0, "rounds_dropped": 1.0})
    answered = [c for c in cases if records[c.id].status is Status.ANSWERED]
    kept = score.scored(answered, answers, records, forecastbench.grade, "brier", summary=forecastbench.BENCHMARK.summary)
    brier = mean(losses[:4])
    assert kept.upstream == pytest.approx(
        {"imputed_pct": 0.0, "rounds_dropped": 0.0, "difficulty_adjusted_brier_dataset": brier, "brier_index_dataset": (1 - brier**0.5) * 100}
    )


def test_local_scorer_disclosures_do_not_certify_upstream_code(tmp_path):
    """`diagnose_benchmark` surfaces `scorer_note` and does NOT mark dataset-only pins as code-pinned."""
    local_only = closed.benchmark(
        "local_scorer_demo",
        lambda _r: (),
        area="Test",
        licence="MIT",
        scorer_note="Local scorer approximation; upstream leaderboard remains unmeasured.",
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="example/demo",
            dataset_revision="demo@v1",
            scorer_symbol="demo.grade",
        ),
    )
    profile = audit.diagnose_benchmark(local_only, tmp_path, run_baselines=False)
    assert local_only.scorer_note and local_only.scorer_note in profile.notes
    assert not profile.upstream_pinned

    # Active benchmarks with explicit `scorer_note` disclosures always surface them in diagnostics.
    for task in (musr.BENCHMARK, dispatch.BENCHMARK):
        prof = audit.diagnose_benchmark(task, tmp_path, run_baselines=False)
        assert task.scorer_note and task.scorer_note in prof.notes
