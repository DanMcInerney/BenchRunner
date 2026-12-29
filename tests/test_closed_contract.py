"""One interpretation of a closed answer across local, HTTP and offline grading."""

from dataclasses import replace

import pytest

import benchrunner as br
from benchrunner import benchmark as b
from benchrunner import score
from benchrunner.sets import forecastbench
from benchrunner.types import CleanupStatus


def _fixture(root):
    case, key = br.closed.pair("q", "", [("Event?", ["yes", "no"], 0)], fixed=True, split="dev")
    def _binary_brier(cases, answers, records):
        vals = [
            forecastbench.grade(c, records[c.id].output, answers[c.id])["brier"]
            for c in cases
            if c.id in records and records[c.id].status is br.Status.ANSWERED
        ]
        return {"brier": sum(vals) / len(vals)} if vals else {}

    bench = br.closed.benchmark(
        "forecast",
        lambda _: [(case, key)],
        metric="brier",
        grade_fn=forecastbench.grade,
        scale=forecastbench.BENCHMARK.scale,
        summary=_binary_brier,
    )
    br.ingest(bench, root)
    return bench, root / bench.name, case, key


def test_reporting_an_updated_scoring_note_does_not_rewrite_history(tmp_path):
    task, data, _, _ = _fixture(tmp_path)
    out = tmp_path / "run"
    solver = b.uninformed_solver()
    b.run_portfolio([b.Selection(task, data, out)], solver)
    before = (out / "run.json").read_bytes()
    updated = replace(task, scorer_note="Local binary forecast.")
    assert b.run_portfolio([b.Selection(updated, data, out)], solver)[updated.name].resumed == 1
    assert before == (out / "run.json").read_bytes()
    assert updated.scorer_note in b.table(updated, data, [out])


def test_binary_probability_mass_agrees_across_all_paths(tmp_path):
    task, data, case, key = _fixture(tmp_path)
    output = {"probs": [[3, 1]]}
    local, remote = tmp_path / "local", tmp_path / "remote"
    b.run_portfolio([b.Selection(task, data, local)], br.FunctionSolver("p", closed_fn=lambda *_: br.SolveResult(output)))
    with br.BenchServer([b.Selection(task, data, remote)], sim_workers=0) as server:
        assert server.served[task.name].submit_closed(case.id, output)[0] == 200
    for run in (local, remote):
        assert b.records(run)[case.id].output["probs"] == [[0.75, 0.25]]
    archive = br.Record(case=case.id, status=br.Status.ANSWERED, output=output)
    old = score.scored([case], {case.id: key}, {case.id: archive}, task.grade, task.metric, summary=task.summary)
    for report in (b.judged(task, data, local), b.judged(task, data, remote), old):
        assert report.metrics["brier"].mean == report.upstream["brier"] == 0.0625
    assert output == {"probs": [[3, 1]]}


@pytest.mark.parametrize("row", [[2, -1], [0, 0], [float("inf"), 1], ["NaN", 1], [None, 1], [1], []])
def test_invalid_probabilities_keep_cost_and_cannot_create_a_success(tmp_path, row):
    task, data, case, key = _fixture(tmp_path)
    output = {"probs": [row]}
    out = tmp_path / "local"
    result = br.SolveResult(output, usage=br.Usage(requests=2), cleanup_status=CleanupStatus.FAILED, observed_model="actual")
    b.run_portfolio([b.Selection(task, data, out)], br.FunctionSolver("p", closed_fn=lambda *_: result))
    rec = b.records(out)[case.id]
    assert rec.status is br.Status.INVALID and rec.usage.requests == 2
    assert rec.cleanup_status is CleanupStatus.FAILED and rec.observed_model == "actual"
    assert b.judged(task, data, out).metrics["brier"].mean == 0.25
    malformed = br.Record(case=case.id, status=br.Status.ANSWERED, output=output)
    sc = score.scored([case], {case.id: key}, {case.id: malformed}, task.grade, task.metric, summary=task.summary)
    assert sc.unmeasured == 1 and not sc.metrics and not sc.upstream


def test_tie_tolerance_applies_to_probabilities_not_unnormalized_masses():
    questions = [(f"Has class-{i}?", ["yes", "no"], 0) for i in range(19)]
    case, key = br.closed.pair("q", "", questions, fixed=True)
    output = {"probs": [[3e-15, 1e-15] for _ in questions]}
    graded = br.closed.grade(case, output, key)
    assert graded["correct"] == 1.0


def test_the_solvers_own_weights_are_kept_beside_the_probabilities_on_every_path(tmp_path):
    """A benchmark whose upstream reads ratings rather than a distribution grades the rows as they were submitted."""
    task, data, case, _key = _fixture(tmp_path)
    ratings = {"probs": [[9, 3]], "weights": [[1000, 1]]}  # a solver cannot plant its own `weights`
    local, remote = tmp_path / "local", tmp_path / "remote"
    b.run_portfolio([b.Selection(task, data, local)], br.FunctionSolver("p", closed_fn=lambda *_: br.SolveResult(dict(ratings))))
    with br.BenchServer([b.Selection(task, data, remote)], sim_workers=0) as server:
        assert server.served[task.name].submit_closed(case.id, ratings)[0] == 200
    for run in (local, remote):
        recorded = b.records(run)[case.id].output
        assert (recorded["probs"], recorded["weights"]) == ([[0.75, 0.25]], [[9.0, 3.0]])
        assert br.closed.weights(case, recorded) == [[9.0, 3.0]]

    # A row that already is a distribution is recorded exactly as before, and reads back as its own weights.
    plain = br.closed.with_probabilities(case, {"probs": [[0.75, 0.25]], "declined": []})
    assert plain == {"probs": [[0.75, 0.25]], "declined": []}
    assert br.closed.weights(case, plain) == [[0.75, 0.25]]
    with pytest.raises(br.ScoringError):
        br.closed.weights(case, {"probs": [[0.5, 0.5]], "weights": [[1, -1]]})
