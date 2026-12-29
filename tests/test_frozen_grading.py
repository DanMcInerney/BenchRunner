"""Checks against the public runner and HTTP interfaces, with no external models."""

import json
from dataclasses import replace

import httpx
import pytest
from test_server_and_cli import _TinyEnv

import benchrunner as br
from benchrunner import benchmark as b
from benchrunner import grades, runner, score
from benchrunner.types import ModelRole, ScoringError


def _fixture(root, **kwargs):
    def read(_):
        return [(br.Case(name, {"prompt": name}, split="dev"), 1) for name in ("keep", "drop")]

    task = br.Benchmark("fixture", "generate", read, lambda _, output, key: {"correct": int(output == key)}, **kwargs)
    br.ingest(task, root)
    return br.Selection(task, root / task.name, root / "run")


def _run(sel, name="solver"):
    solver = br.FunctionSolver(name, generate_fn=lambda *_: br.SolveResult(1))
    b.run_portfolio([sel], solver, workers=1)


def test_unattempted_cases_cannot_disappear_from_grading_or_autopsy(tmp_path):
    sel = _fixture(tmp_path)
    _run(sel)
    path = b.shard_file(sel.out)
    first = path.read_text().splitlines()[0]
    path.write_text(first + "\n")
    assert b.judged(sel.benchmark, sel.directory, sel.out).unmeasured == 1
    header = sel.out / "run.json"
    original = json.loads(header.read_text())
    for change in [{"limit": 1}, {"limit": 1, "ids": [json.loads(first)["case"]]}, {"solver": "different"}]:
        for legacy in [False, True]:
            doc = original | change
            if legacy:
                doc.pop("execution_sha256")
            header.write_text(json.dumps(doc))
            with pytest.raises(b.Mismatch, match="frozen plan"):
                b.judged(sel.benchmark, sel.directory, sel.out, regrade=True)
            with pytest.raises(b.Mismatch, match="frozen plan"):
                b.autopsy(sel.benchmark, sel.directory, sel.out, json.loads(first)["case"])


def test_grade_evidence_is_bound_to_the_plan(tmp_path):
    sel = _fixture(tmp_path)
    _run(sel)
    b.judged(sel.benchmark, sel.directory, sel.out)
    path = sel.out / "plan.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps(doc | {"role_bindings": {"judge": "other"}}))
    with pytest.raises(b.Mismatch):
        grades.GradeBook.load(sel.out)
    path.unlink()
    with pytest.raises(b.Mismatch):
        b.judged(sel.benchmark, sel.directory, sel.out)


@pytest.mark.parametrize("report", ["judged", "table", "portfolio"])
def test_failed_grades_are_recorded_and_retried_next_time(tmp_path, report):
    calls = []

    def transient(case, output, key):
        calls.append(case.id)
        if case.id == "keep" and calls.count(case.id) == 1:
            raise ScoringError("judge unavailable")
        return {"correct": int(output == key)}

    sel = _fixture(tmp_path)
    task = replace(sel.benchmark, grade=transient)
    sel = replace(sel, benchmark=task)
    _run(sel)
    if report == "judged":
        sc = b.judged(task, sel.directory, sel.out)
        assert sc.cases == 2 and sc.unmeasured == 1
    elif report == "table":
        assert "scoring_errors=1" in b.table(task, sel.directory, [sel.out])
    else:
        assert "fixture" in b.portfolio_table([sel])
    assert sorted(calls) == ["drop", "keep"]
    assert b.judged(task, sel.directory, sel.out).complete
    assert calls.count("keep") == 2 and calls.count("drop") == 1


def test_comparisons_require_one_judge_and_disclose_departures(tmp_path):
    sel = _fixture(tmp_path, roles=(ModelRole(name="judge", grading=True, official_model="official"),))
    scores = []
    for name, judge in (("a", "official"), ("b", "official"), ("c", "substitute")):
        arm = replace(sel, out=tmp_path / name, focal_model=name, role_bindings={"judge": judge})
        _run(arm, name)
        scores.append(b.judged(arm.benchmark, arm.directory, arm.out))
    assert score.compare(scores[0], scores[1], "correct").mean == 0
    with pytest.raises(ValueError, match="grading revision"):
        score.compare(scores[0], scores[2], "correct")
    assert "substitute" in b.table(arm.benchmark, arm.directory, [arm.out])
    baseline = replace(sel.benchmark, baselines={"zero": lambda case: br.SolveResult(0)})
    with pytest.raises(runner.Stopped, match="judge"):
        b.run_portfolio([b.Selection(baseline, sel.directory, sel.out, baseline="zero")], None)


def test_grader_defaults_and_external_revisions_invalidate_cached_grades(tmp_path):
    sel = _fixture(tmp_path)
    _run(sel)

    def configured(value, revision=""):
        def grade(case, output, answer, *, weight=value):
            return {"correct": weight}

        return replace(sel.benchmark, grade=grade, grading_revision=revision)

    tasks = [configured(1), configured(0), configured(0, "new prompt")]
    results = [b.judged(task, sel.directory, sel.out) for task in tasks]
    assert [r.metrics["correct"].mean for r in results] == [1, 0, 0]
    assert len({r.grading_revision for r in results}) == 3


@pytest.mark.slow
def test_invalid_http_measurements_leave_trial_retryable(tmp_path):
    def read(_):
        yield br.closed.pair("q", "Pick", [("Q", ["a", "b"], 0)], split="dev", fixed=True)

    task = br.closed.benchmark("choice", read, area="Test")
    br.ingest(task, tmp_path)
    sel = br.Selection(task, tmp_path / task.name, tmp_path / "run")
    with br.BenchServer([sel], sim_workers=0) as server, httpx.Client() as http:
        url = server.benchmark_url(task.name) + "/trials/q/submit"
        good = {"probs": [[1, 0]]}
        for bad in [
            [],
            *[
                good | extra
                for extra in [
                    {"probs": [[-1, 2]]},
                    {"probs": [[None, 1]]},
                    {"probs": [["NaN", 1]]},
                    {"probs": [[1e308, 1e308]]},
                    {"usage": {"requests": -1}},
                    {"usage": {"cost_usd": "Infinity"}},
                    {"limit_stop": {"owner": "unknown"}},
                    {"exchanges": [{"reply": {"answers": [{}, "bad"]}}]},
                    {"seconds": "nan"},
                    {"seconds": -1},
                ]
            ],
        ]:
            assert http.post(url, json=bad).status_code == 400
        assert not b.all_records(sel.out)
        assert http.post(url, json=good).status_code == 200
    assert b.judged(task, sel.directory, sel.out).metrics["correct"].mean == 1


def test_serial_sample_and_trial_resets_take_the_same_lease(tmp_path, monkeypatch):
    task = br.episode.episode_benchmark("tiny", area="Sim", make_env=_TinyEnv, mission="score", dev=(1, 2), heldout=(3,))
    task = replace(task, max_parallel=1)
    br.ingest(task, tmp_path)
    sel = br.Selection(task, tmp_path / task.name, tmp_path / "run", limit=1)
    with br.BenchServer([sel], sim_workers=0) as server:
        live = server.served[task.name]
        lease = tmp_path / ".locks/tiny.lock"
        acquired = []
        original = br.resources.QuotaPool.acquire

        def acquire(self, *, timeout_s: float | None = None):
            acquired.append(self._lock_path)
            return original(self, timeout_s=timeout_s)

        monkeypatch.setattr(br.resources.QuotaPool, "acquire", acquire)
        assert live.samples_payload()
        assert acquired == [lease]
        assert live.reset_episode(live.cases[0].id, sample=False)[0] == 200
        assert acquired == [lease, lease]


def test_environment_revision_freezes_trials_but_allows_old_grader_replay(tmp_path):
    from benchrunner.plan import RunPlan

    original = _fixture(tmp_path, baselines={"zero": lambda case: br.SolveResult(0)})
    plans, scores, keys = [], [], set()
    for index, revision in enumerate(("", "dom-v1", "dom-v2")):
        task = replace(original.benchmark, environment_revision=revision)
        arm = replace(original, benchmark=task, out=tmp_path / str(index))
        _run(arm)
        header = json.loads((arm.out / "run.json").read_text())
        plans.append(RunPlan.for_run(arm.out, header))
        assert header.get("environment_revision", "") == revision
        assert plans[-1].environment_revisions == ({"fixture": revision} if revision else {})
        if not revision:
            assert "environment_revisions" not in json.loads((arm.out / "plan.json").read_text())
            assert "environment_revision" not in header
        keys.add(b.baseline_cache_key(task, "zero", arm.directory, arm.split, 0, None))
        scores.append(b.judged(task, arm.directory, arm.out))
        assert scores[-1].environment_revision == revision
        if index:
            with pytest.raises(b.Mismatch, match="environment revisions"):
                _run(replace(arm, out=tmp_path / str(index - 1)))
            with pytest.raises(ValueError, match="environment revision"):
                score.compare(scores[-2], scores[-1], "correct")
            with pytest.raises(ValueError, match="environment revision"):
                score.paired_case_diffs(scores[-2], scores[-1], "correct")
    assert len(keys) == 3 and None not in keys
    assert len({p.run_id for p in plans}) == len({p.coordinates[0].coordinate_id for p in plans}) == 3
    assert len({sc.grading_revision for sc in scores}) == 1
    assert "dom-v2" in b.table(task, arm.directory, [arm.out])
    legacy = b.judged(task, arm.directory, tmp_path / "0", regrade=True)
    assert legacy.values == scores[0].values and not legacy.environment_revision
    assert any("Legacy run" in note for note in legacy.disclosures)
