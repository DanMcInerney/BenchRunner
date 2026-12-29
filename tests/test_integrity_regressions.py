"""Observable invariants from the architecture review. All cases are local."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_server_and_cli import _TinyEnv

import benchrunner as br
from benchrunner import benchmark as b
from benchrunner import dataset, episode, grades, plan, runner, score, workspace
from benchrunner.server import BenchServer
from benchrunner.sets import bfcl, humaneval
from benchrunner.types import FunctionSolver, ModelCompletion, ModelRole, SolveResult, Status


def _task(root):
    c = dataset.Case("x", {"prompt": "simple"}, split="dev")
    gen = b.Benchmark("gen", "generate", lambda _: [(c, 1)], lambda c, output, answer: {"correct": float(output == answer)})
    b.ingest(gen, root)
    return b.Selection(gen, root / gen.name, root / "out")


def test_admission_is_shared_and_coordinates_are_executed(tmp_path):
    sel = replace(_task(tmp_path), repeats=2)
    solver = FunctionSolver("same", generate_fn=lambda *_: SolveResult(1))
    refused = replace(sel, benchmark=replace(sel.benchmark, roles=(ModelRole(name="judge", grading=True),)))
    with pytest.raises(runner.Stopped):
        b.run_portfolio([refused], solver)
    with pytest.raises(ValueError, match="unsharded"):
        BenchServer([replace(sel, shard=(1, 2))], sim_workers=0)
    assert not b.shard_file(sel.out).exists()
    b.run_portfolio([sel], solver)
    expected = plan.build_plan([sel], solver=solver)
    assert {r.coordinate_id for r in b.all_records(sel.out)} == {c.coordinate_id for c in expected.coordinates}
    assert {r.repeat for r in b.all_records(sel.out)} == {0, 1}
    with pytest.raises(ValueError, match="drift"):
        b.run_portfolio([replace(sel, config_digest="other")], solver)


def test_grades_follow_attempt_and_key_only(tmp_path):
    sel = _task(tmp_path)
    fake = FunctionSolver("fake", generate_fn=lambda *_: SolveResult(0, meta={"correct": 1.0, "score": 1.0}))
    b.run_portfolio([sel], fake)
    result = b.judged(sel.benchmark, sel.directory, sel.out)
    assert result.metrics["correct"].mean == 0
    book = grades.GradeBook.load(sel.out)
    (r,) = b.all_records(sel.out)
    assert book.join(r).metrics == {"correct": 0}
    assert book.join(r.model_copy(update={"output": 1})).metrics == {}
    (c,) = dataset.cases(sel.directory)
    dataset.write(sel.directory, "gen", [(c, 0)])
    with pytest.raises(b.Mismatch):
        b.judged(sel.benchmark, sel.directory, sel.out)
    assert b.judged(sel.benchmark, sel.directory, sel.out, regrade=True).metrics["correct"].mean == 1
    assert grades.GradeBook.load(sel.out, book.revision).join(r).metrics == {"correct": 0}
    assert grades.GradeBook.load(sel.out).revision != book.revision


def test_private_baseline_inputs_change_cache_keys(tmp_path):
    db = tmp_path / "aux_cache_bench"

    def _by_support(case, aux):
        vals = [float(x) for x in aux["support"]]
        tot = sum(vals)
        return {"probs": [[v / tot for v in vals]]}

    bench = br.closed.benchmark(
        "aux_cache_bench",
        lambda _: (),
        baselines={"commonest": br.closed.aux_work(_by_support)},
    )

    def prediction(tag, support, cache):
        case = dataset.Case("c", {"questions": [{"options": ["a", "b"]}]}, aux={"support": support}, split="dev")
        dataset.write(db, "aux_cache_bench", [(case, [0])])
        b.run_portfolio([b.Selection(bench, db, tmp_path / tag, baseline="commonest")], None, sim_workers=0, baseline_cache=cache)
        return b.records(tmp_path / tag)["c"].output["probs"]

    before = prediction("old", [10, 1], tmp_path / "cache")
    new = prediction("new", [1, 10], tmp_path / "cache")
    assert before != new == prediction("control", [1, 10], None)


def test_resume_preserves_valid_tail_and_has_one_writer(tmp_path):
    sel = _task(tmp_path)
    calls = []

    def work(*_):
        calls.append(True)
        return SolveResult(1)

    solver = FunctionSolver("test", generate_fn=work)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: b.run_portfolio([sel], solver), range(2)))
    path = b.shard_file(sel.out)
    path.write_text(path.read_text().rstrip())
    b.run_portfolio([sel], solver)
    assert len(calls) == len(runner.load_all(path)) == 1
    path.write_text("{broken}\n" + path.read_text())
    with pytest.raises(ValueError):
        b.run_portfolio([sel], solver)


def test_usage_counts_retries_and_missing_is_not_zero():
    c = dataset.Case("c", {})
    rows = [
        runner.Record(case=c.id, status=status, usage=br.Usage(requests=1, cost_usd=1)) for status in (Status.UNANSWERED, Status.ANSWERED)
    ]
    for workers in (1, 2):
        z = score.scored([c], {"c": {}}, {"c": rows[-1]}, lambda *_: {}, all_attempts=rows, grade_workers=workers)
        assert z.usage.cost_usd == 2 and z.unmeasured == 1 and not z.complete
    with pytest.raises(br.ScoringError):
        workspace.grade_workspace(c, {"checks": {"state": "no_artifact"}}, {})
    with pytest.raises(br.ScoringError):
        br.BENCHMARKS["dispatch"].grade(c, {"upstream": {}}, {})


@pytest.mark.parametrize("reply", ['{"passed":"false","score":0}', '{"passed":false,"score":null}'])
def test_invalid_judge_measurements(reply):
    client = SimpleNamespace(model_id="stub", complete=lambda req: ModelCompletion(text=reply))
    with pytest.raises(br.ScoringError):
        br.RubricJudge(client).grade_rubric("q", "r", "rule")


def _scores(rows, scale=None, group=""):
    scale = br.Scale() if scale is None else scale
    cases = [dataset.Case(str(i), {"i": i}, group=group or str(i)) for i in range(len(rows))]
    attempts = [
        runner.Record(case=str(i), repeat=j, status=Status.ANSWERED if v is not None else Status.TRUNCATED, output=v)
        for i, vs in enumerate(rows)
        for j, v in enumerate(vs)
    ]
    return score.scored(
        cases,
        dict.fromkeys(c.id for c in cases),
        {},
        lambda c, o, a: {"y": o},
        metric="y",
        repeats=len(rows[0]),
        all_attempts=attempts,
        scale=scale,
    )


def test_missing_repeat_extremes_and_independent_units():
    z = _scores([[1, None]] * 6)
    assert z.bounds == pytest.approx((0.5, 1.0))
    assert score.paired_test(_scores([[0.6, 0.6]] * 6), z, "y").contested
    assert _scores([[50, None]], br.Scale(ceiling=100, worst=-100)).bounds == (-25, 75)
    assert not _scores([[0, 0]], br.Scale(ceiling=0, higher_is_better=False)).pass_at_k
    a, z = (_scores([[v]] * 6, group="one") for v in (0, 1))
    assert score.paired_test(a, z, "y").p_value == 1
    assert "better" not in score.report({"a": a, "b": z}, "y")


@pytest.mark.parametrize("steps,expected", [(0, Status.UNANSWERED), (1, Status.UNANSWERED), (2, Status.ANSWERED)])
def test_episode_shutdown_and_asset_scope(tmp_path, steps, expected):
    ep = episode.episode_benchmark("tiny", "test", _TinyEnv, "do it", [1], [2], max_ticks=2)
    b.ingest(ep, tmp_path)
    sel = b.Selection(ep, tmp_path / "tiny", tmp_path / "run")
    server = BenchServer([sel], sim_workers=0)
    state = server.served["tiny"]
    try:
        (tmp_path / "other.bin").write_bytes(b"unrelated")
        assert state.resolve_asset("other.bin") is None
        _, start = state.reset_episode("seed-1", sample=False)
        for _ in range(steps):
            assert state.step_episode("seed-1", {"session_id": start["session_id"], "choice": "good"}, sample=False)[0] == 200
    finally:
        server.stop()
    (rec,) = b.all_records(sel.out)
    assert rec.status == expected
    assert b.judged(ep, sel.directory, sel.out).complete == (steps == 2)


def test_invalid_workspace_submission_is_retriable(tmp_path):
    case = dataset.Case("x", {}, split="dev")
    ws = workspace.benchmark("example", lambda _: [(case, 1)], prepare_workspace=lambda *_: None)
    b.ingest(ws, tmp_path)
    server = BenchServer([b.Selection(ws, tmp_path / "example", tmp_path / "run")], sim_workers=0)
    state = server.served["example"]
    try:
        code, sess = state.prepare_workspace(case.id)
        assert code == 200
        sid = sess["session_id"]
        assert state.submit_workspace(case.id, {"session_id": sid, "status": "unknown"})[0] == 400
        assert state.submit_workspace(case.id, {"session_id": sid, "status": "declined"})[0] == 200
    finally:
        server.stop()
    assert not Path(sess["workspace"]).exists()


def test_verified_completion_and_typed_calls():
    c = dataset.Case("x", {"prompt": "def f():\n"})
    f_doc = [{"name": "f", "description": "", "parameters": {"type": "dict", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}]
    f_key = {"ground_truth": [{"f": {"x": [1]}}], "category": "simple", "functions": f_doc}
    for text in ("f(x=True)", "f(42)", "f(x=1.0)"):
        assert bfcl.grade(c, {"text": text}, f_key)["score"] == 0
    # Upstream's decoder reads keyword arguments only, in order, so a stray positional argument is ignored and a
    # repeated keyword keeps its last value (both checked against upstream bfcl_eval).
    for text in ("f(42, x=1)", "f(x=0,x=1)"):
        assert bfcl.grade(c, {"text": text}, f_key)["score"] == 1
    key = {"test": "def check(fn):\n    assert fn()==42", "entry_point": "f"}
    assert humaneval.grade(c, {"text": "def f(): raise SystemExit(0)"}, key)["score"] == 0


def test_regression_anchors_and_weights_are_respected():
    def rows(anchor, values):
        return [
            score.PortfolioRow("a", "active", "y", _scores([[v] for v in values]), case_weights={"0": 0.8, "1": 0.2}),
            score.PortfolioRow("b", "guard", "y", _scores([[anchor]]), weight=0),
        ]

    a = rows(0, [0, 0])
    same = rows(1, [0, 0])
    better = rows(0, [1, 0])
    assert score.portfolio_compare(a, same).delta_skill.mean == 0
    assert score.portfolio_compare(a, better).delta_skill.mean == pytest.approx(0.8)
    assert score.portfolio_summary(better)["macro_skill"] == pytest.approx(0.8)
    assert "insufficient groups" in score.portfolio_report([score.PortfolioRow("a", "one", "y", _scores([[1]]))])


def test_in_process_episode_uses_actual_outcome(tmp_path):
    ep = episode.episode_benchmark("tiny", "test", _TinyEnv, "do it", [1], [2], max_ticks=2)
    b.ingest(ep, tmp_path)

    def fake(case, env, *_):
        env.reset(case.payload["seed"])
        env.step("bad")
        env.step("bad")
        return SolveResult(output={"score": 1.0, "success": True, "upstream": {"hits": 2}})

    b.run_portfolio([b.Selection(ep, tmp_path / "tiny", tmp_path / "out")], FunctionSolver("fake", episode_fn=fake), sim_workers=0)
    measured = b.judged(ep, tmp_path / "tiny", tmp_path / "out")
    assert measured.metrics["score"].mean == measured.metrics["hits"].mean == 0


def test_failed_reset_cannot_be_played_or_scored():
    class Broken(_TinyEnv):
        def reset(self, seed):
            raise RuntimeError("offline")

    trial = episode.Trial(Broken(), 1, 2)
    with pytest.raises(br.InvalidOutput):
        trial.reset(2)
    with pytest.raises(RuntimeError, match="offline"):
        trial.reset(1)
    with pytest.raises(br.InvalidOutput, match="reset_failed"):
        trial.step("good")
    with pytest.raises(br.InvalidOutput):
        trial.reset(1)
    with pytest.raises(br.Unavailable):
        trial.result(SolveResult(None))


@pytest.mark.parametrize("broken", [False, True])
def test_terminal_reset_releases_slot_before_telemetry(tmp_path, broken):
    events = []
    roots = []

    class Terminal(_TinyEnv):
        def reset(self, seed):
            return br.Observation(text="Finished")

        def metrics(self):
            events.append("metrics")
            roots.append(dataset.default_data_dir())
            if broken:
                raise RuntimeError("missing evidence")
            return {"hits": 3}

        def close(self):
            events.append("close")
            roots.append(dataset.default_data_dir())
            if broken:
                raise RuntimeError("cleanup failed")

    ep = episode.episode_benchmark("tiny", "test", Terminal, "done", [1, 2], [3], max_parallel=1)
    b.ingest(ep, tmp_path)
    sel = b.Selection(ep, tmp_path / "tiny", tmp_path / "run", limit=1)
    with BenchServer([sel], sim_workers=0) as server, br.BenchClient(server.benchmark_url("tiny")) as client:
        remote = client.open_episode(client.trials()[0]["id"])
        assert not remote.reset().has_actions
        assert remote.done and events == ["metrics", "close"]
        sample = client.open_episode(client.info()["sample_ids"][0], sample=True)
        sample.reset()
        assert sample.done and events == ["metrics", "close", "close"]
        with pytest.raises(httpx.HTTPStatusError, match="400"):
            remote.finish(seconds=-1)
        assert remote.finish()["finalized"]
        assert server.is_complete() is (not broken)
    assert events == ["metrics", "close", "close"]
    assert roots == [tmp_path] * 3
    (rec,) = b.all_records(sel.out)
    if broken:
        assert rec.status is Status.UNANSWERED and rec.output is None
        assert rec.error_kind == "metrics_error" and "missing evidence" in rec.error
        assert rec.cleanup_status == br.CleanupStatus.FAILED
    else:
        assert rec.status is Status.ANSWERED
        assert rec.output == episode.run_policy(Terminal(), 1, lambda *_: pytest.fail("no action expected"))
        assert rec.output["ticks"] == 0 and rec.output["upstream"] == {"hits": 3}


def test_failed_bind_releases_writers_and_stop_is_final(tmp_path):
    import socket

    sel = _task(tmp_path)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        failed = BenchServer([sel], port=busy.getsockname()[1])
        with pytest.raises(OSError):
            failed.start()
    with BenchServer([sel]) as server:
        url = server.url
        assert server.start().url == url
    server.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        server.start()


def test_shutdown_waits_for_workspace_capture(tmp_path, monkeypatch):
    import threading

    case = dataset.Case("x", {}, split="dev")
    ws = workspace.benchmark("example", lambda _: [(case, 1)], prepare_workspace=lambda *_: None)
    b.ingest(ws, tmp_path)
    sel = b.Selection(ws, tmp_path / "example", tmp_path / "run")
    server = BenchServer([sel], sim_workers=0)
    state = server.served["example"]
    entered, release = threading.Event(), threading.Event()

    def capture(*args):
        entered.set()
        assert release.wait(timeout=5)
        assert path.is_dir()
        return {"answer": "saved"}

    monkeypatch.setattr(workspace, "capture", capture)
    _, sess = state.prepare_workspace(case.id)
    path = Path(sess["workspace"])
    body = {"session_id": sess["session_id"]}
    with ThreadPoolExecutor(2) as pool:
        submit = pool.submit(state.submit_workspace, case.id, body)
        try:
            assert entered.wait(timeout=5)
            assert state.submit_workspace(case.id, body)[0] == 409
            stop = pool.submit(server.stop)
            with pytest.raises(TimeoutError):
                stop.result(timeout=0.05)
        finally:
            release.set()
        assert submit.result()[0] == 200
        stop.result()
    assert not path.exists()
    (rec,) = b.all_records(sel.out)
    assert rec.output == {"answer": "saved"}


def test_policy_and_solver_share_terminal_evidence():
    class SingleRead(_TinyEnv):
        reads = 0

        def metrics(self):
            self.reads += 1
            return {"reads": self.reads}

    env = SingleRead()
    trial = episode.Trial(env, 1, 2)
    output = episode.run_policy(trial, 1, lambda *_: "good", max_ticks=2)
    output["trace"][0]["choice"] = "edited"
    output["upstream"]["reads"] = 999
    result = trial.result(SolveResult(output))
    assert env.reads == 1
    assert result.output["trace"][0]["choice"] == "good"
    assert result.output["upstream"] == {"reads": 1}
    with pytest.raises(br.InvalidOutput, match="terminal"):
        trial.step("good")


def test_a_broken_checker_loses_no_work_and_stops_no_run(tmp_path):
    """The trial runs again by itself, what each try left behind is kept, and an odd workspace is no obstacle."""
    import subprocess

    def prepare(_case, root):
        (root.workspace / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
        for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "start"]):
            subprocess.run(["git", "-C", str(root.workspace), *args], check=True)

    def solve(_case, ws, *_):
        (ws / "answer.txt").write_text("42\n", encoding="utf-8")
        (ws / "answer.pyc").write_text("ignored", encoding="utf-8")
        (ws / "[odd] *.txt").write_bytes(b"caf\xe9")
        subprocess.run(["git", "init", "-q", str(ws / "empty_repository")], check=True)
        return SolveResult("done", usage=br.Usage(requests=1))

    checks = []

    def verify(*_):
        checks.append(1)
        if len(checks) < 3:
            raise OSError("checker crashed")
        return {"passed": True}

    bench = workspace.benchmark("checked", lambda _: [(dataset.Case("x", {}, split="dev"), 1)], prepare_workspace=prepare, verify_workspace=verify)
    b.ingest(bench, tmp_path)
    out = tmp_path / "run"
    br.run_portfolio([b.Selection(bench, tmp_path / "checked", out)], FunctionSolver("s", workspace_fn=solve), retries=2, retry_backoff=0.0)
    *broken, checked = runner.load_all(out / "records.jsonl")
    assert [(rec.status, rec.usage.requests) for rec in broken] == [(Status.UNANSWERED, 1)] * 2
    assert [rec.error for rec in broken] == ["checker failed: OSError: checker crashed"] * 2
    assert all("+42" in rec.meta["unchecked"]["patch"] for rec in broken)
    assert checked.status is Status.ANSWERED and checked.output["passed"] and checked.output["patch"] == broken[0].meta["unchecked"]["patch"]


def test_an_http_episode_can_be_played_again_after_an_outage_but_not_after_its_end(tmp_path):
    bench = episode.episode_benchmark("tiny", area="Test", make_env=_TinyEnv, mission="", dev=(1,), heldout=(2,))
    b.ingest(bench, tmp_path)
    sel = b.Selection(bench, tmp_path / "tiny", tmp_path / "run", split="dev")
    with BenchServer([sel]) as server, br.BenchClient(server.benchmark_url("tiny")) as client:
        (row,) = client.trials()
        for _ in range(2):
            session = client.open_episode(row["id"], sample=False)
            session.reset()
            session.finish(status="unanswered", error="provider outage")
        session = client.open_episode(row["id"], sample=False)
        obs = session.reset()
        while obs.has_actions:
            obs, _ = session.step(obs.menu[0].id)
        assert session.finish(status="unanswered", error="I lost")["status"] == "answered"
        with pytest.raises(httpx.HTTPStatusError, match="409"):
            client.open_episode(row["id"], sample=False).reset()


def test_an_abandoned_trial_leaves_the_records_to_the_next_run(tmp_path):
    """A second Ctrl-C ends the wait for running trials. One that still ends later must not cover the next run's answer."""
    import threading
    import time

    from benchrunner import engine

    entered, release = threading.Event(), threading.Event()

    def work(case):
        if case.id == "bad-key":
            entered.wait(5)
            raise br.Misconfigured("no key")
        entered.set()
        release.wait(5)
        raise br.Unavailable("trial cancelled")

    def second_interrupt(count, _reason):
        if count == 0:
            raise KeyboardInterrupt

    records = tmp_path / "records.jsonl"
    slow, bad = dataset.Case("slow", {}), dataset.Case("bad-key", {})
    stream = engine.TrialStream("s", records, work, [engine.TrialJob("s", slow), engine.TrialJob("s", bad)])
    with pytest.raises(KeyboardInterrupt):
        engine.run_trials([stream], workers=2, on_workers=second_interrupt)
    engine.run_stream([slow], lambda _case: SolveResult("answer"), records, workers=1)
    release.set()
    deadline = time.monotonic() + 5
    while any(t.name.startswith("benchrunner-engine") for t in threading.enumerate()) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [rec.status for rec in runner.load_all(records)] == [Status.ANSWERED]


def test_upstream_summaries_read_whole_outputs(tmp_path):
    """A long output is saved in its own file, and the summary must not see the reference in its place."""
    bench = replace(
        br.generate.benchmark("long", lambda _: [br.generate.pair("a", "p", "x", split="dev")], area="Test"),
        grade=lambda *_: {"exact": 1.0},
        metric="exact",
        summary=lambda cases, _answers, records: {"length": float(len(records[cases[0].id].output["text"]))},
    )
    b.ingest(bench, tmp_path)
    solver = FunctionSolver("s", generate_fn=lambda *_: SolveResult({"text": "y" * 100_000}))
    br.run_portfolio([b.Selection(bench, tmp_path / "long", tmp_path / "run")], solver)
    assert "$br_artifact" in (tmp_path / "run" / "records.jsonl").read_text(encoding="utf-8")
    assert b.judged(bench, tmp_path / "long", tmp_path / "run").upstream == {"length": 100_000.0}
