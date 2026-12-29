"""Comparison evidence should stay consistent from raw grades through portfolio reports."""

from dataclasses import replace
from statistics import mean

import pytest

import benchrunner as br
from benchrunner import grades, score
from benchrunner.audit import Audit


def _run(rows, *, group=""):
    cases = [br.Case(str(i), {"item": i}, group=group or str(i)) for i in range(len(rows))]
    attempts = [
        br.Record(case=case.id, repeat=rep, status=br.Status.TRUNCATED if val is None else br.Status.ANSWERED, output=val)
        for case, row in zip(cases, rows, strict=True)
        for rep, val in enumerate(row)
    ]
    return score.scored(
        cases,
        dict.fromkeys(c.id for c in cases),
        {},
        lambda c, output, key: {"correct": output},
        all_attempts=attempts,
        repeats=len(rows[0]),
    )


def _row(run, **kw):
    return br.PortfolioRow("area", "task", "correct", run, **kw)


def test_weighted_table_and_macro_agree_and_anchor_only_vetoes():
    weights = {"0": 8, "1": 1, "2": 1}
    active = _row(_run([[1], [0], [0]]), case_weights=weights)
    # All ten independent groups regress identically, even though one has high weight.
    guard = br.PortfolioRow(
        "other", "guard", "correct", _run([[0]] * 10), weight=0, case_weights={str(i): (91 if i == 0 else 1) for i in range(10)}
    )
    before = [replace(active, scored=_run([[0]] * 3)), replace(guard, scored=_run([[1]] * 10))]
    after = [active, guard]
    summary = br.portfolio_summary(after)
    assert summary["macro_skill"] == pytest.approx(0.8)
    assert summary["macro_ci"].n == 3
    assert summary["cases"] == 13
    table = br.portfolio_report(after)
    assert "correct | 0.800 (" in table and "| +0.800 |" in table
    assert "regression anchor" in table
    comp = br.portfolio_compare(before, after)
    assert comp.delta_skill.mean == pytest.approx(0.8)
    assert comp.delta_skill.n == 3
    assert (comp.wins, comp.losses, comp.ties) == (1, 0, 0)
    assert comp.crv_triggered == ("guard",)
    assert comp.per_benchmark["guard"]["p_value"] == pytest.approx(2**-10)


def test_missing_high_weight_repeat_can_flip_an_otherwise_certain_win():
    a = _run([[0.8, 0.8], [0, 0], [0, 0]])
    b = _run([[1, None], [1, 1], [1, 1]])
    assert not score.paired_test(a, b, "correct").contested
    # Completing the missing repeat with a zero gives 6.5/11 versus 7.2/11.
    weights = {"0": 9, "1": 1, "2": 1}
    ra, rb = _row(a, case_weights=weights), _row(b, case_weights=weights)
    comp = br.portfolio_compare([ra], [rb], overlap_threshold=0.9)
    assert comp.contested_benchmarks == ("task",)
    assert comp.overlap_rates["task"] == pytest.approx(5 / 6)
    assert comp.backfill_plan["task"] == {"missing_in_a": [], "missing_in_b": ["0"]}
    assert "LOW OVERLAP (<90%)" in br.format_portfolio_compare(comp)
    assert br.portfolio_compare([rb], [ra]).contested_benchmarks == ("task",)


def test_disjoint_repeats_or_missing_grades_cannot_form_a_pair():
    a, b = _run([[1, None]]), _run([[None, 0]])
    comp = br.portfolio_compare([_row(a)], [_row(b)])
    assert comp.delta_skill.n == 0
    assert comp.overlap_rates["task"] == 0
    assert comp.backfill_plan["task"] == {"missing_in_a": ["0"], "missing_in_b": ["0"]}
    assert "not compared" in score.report({"a": a, "b": b})
    missing = _run([[None]])
    assert "not compared" in score.report({"a": missing, "b": missing})
    with pytest.raises(ValueError, match="no shared graded cases"):
        score.paired_test(missing, missing, "correct")


def test_extra_unpaired_repeats_do_not_create_a_measured_difference():
    a = _run([[1, 0]] * 6)
    b = _run([[1, None]] * 6)
    assert score.compare(a, b, "correct").mean == 0
    assert score.paired_test(a, b, "correct").ties == 6
    comp = br.portfolio_compare([_row(a)], [_row(b)])
    assert comp.delta_skill.mean == 0
    assert comp.overlap_rates["task"] == 0.5


def test_pairing_validates_comparability_before_computing_evidence():
    a = replace(_run([[0], [0]]), grading_revision="rev1", disclosures=("Derived scorer.",))
    assert "Derived scorer." in score.report({"a": a})
    assert "Derived scorer." in br.portfolio_report([_row(a)])
    for b, reason in (
        (replace(a, groups={"0": "same", "1": "same"}), "group"),
        (replace(a, repeats=2), "repeat"),
        (replace(a, grading_revision="rev2"), "grading revision"),
    ):
        with pytest.raises(ValueError, match=reason):
            score.compare(a, b, "correct")
        with pytest.raises(ValueError, match=reason):
            score.paired_test(a, b, "correct")
        with pytest.raises(ValueError, match=reason):
            br.portfolio_compare([_row(a)], [_row(b)])
    with pytest.raises(ValueError, match="drifted"):
        score.compare(a, replace(a, case_digests={}), "correct")
    with pytest.raises(ValueError, match="floor"):
        br.portfolio_compare([_row(a)], [_row(a, floor=0.25)])
    with pytest.raises(ValueError, match="weight"):
        _row(a, weight=-1)


def test_one_independent_group_cannot_supply_a_confidence_interval():
    a = _run([[0]] * 10, group="source")
    b = _run([[1]] * 10, group="source")
    comp = br.portfolio_compare([_row(a)], [_row(b)])
    assert comp.delta_skill.spans(0)
    assert "insufficient groups" in br.format_portfolio_compare(comp)
    assert "insufficient groups" in score.report({"a": a, "b": b})
    cohort = br.paired_cohort_compare({"source": [0] * 10}, {"source": [1] * 10}, mean)
    assert cohort.p_value == 1 and cohort.delta.mean == 1 and cohort.delta.spans(0)
    with pytest.raises(ValueError, match="contain observations"):
        br.paired_cohort_compare({"source": []}, {"source": [1]}, mean)
    with pytest.raises(ValueError, match="non-finite"):
        br.paired_cohort_compare({"source": [0]}, {"source": [float("inf")]}, mean)


def test_missing_repeats_prevent_an_unearned_above_floor_claim():
    run = _run([[1, None]] * 12)
    assert run.metrics["correct"].low > 0.6
    text = score.report({"a": run}, audits={"a": Audit({"chance": 0.6}, 0)})
    assert "NOT shown to be above" in text


def test_cached_and_joined_grades_respect_the_same_metric_limits_as_live_grades():
    case = br.Case("c", {})
    attempt = br.Record(case="c", status=br.Status.ANSWERED)
    book = grades.GradeBook(revision="r", header={}, results={grades.digest(attempt): grades.Grade(metrics={"correct": 2.0})})
    for rec, cache in ((attempt, None), (attempt, book), (book.join(attempt), None)):
        run = score.scored([case], {"c": {}}, {"c": rec}, lambda *_: {"correct": 2.0}, book=cache, scale=br.Scale(domain=(0, 1)))
        assert run.scoring_errors == 1 and not run.metrics and not run.complete


def test_upstream_summary_receives_only_latest_measured_attempts_even_with_one_repeat():
    cases = [br.Case("measured", {}), br.Case("error", {})]
    attempts = [
        br.Record(case="measured", status=br.Status.ANSWERED, output=0),
        br.Record(case="measured", status=br.Status.ANSWERED, output=1),
        br.Record(case="error", status=br.Status.ANSWERED, output=0),
    ]

    def summarize(selected, answers, records):
        assert [c.id for c in selected] == list(records) == ["measured"]
        return {"mean_score": records["measured"].output}

    run = score.scored(
        cases,
        dict.fromkeys(c.id for c in cases),
        records={},
        all_attempts=attempts,
        grade=lambda c, output, key: {"correct": output} if c.id == "measured" else {},
        summary=summarize,
    )
    assert run.upstream["mean_score"] == run.metrics["correct"].mean == 1
    assert run.unmeasured == 1
