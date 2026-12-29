"""End-to-end tests for BenchRunner's universal 4-modality architecture, parity guards, sandbox, and proxy."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import benchrunner as br


def test_upstream_pin_enforces_parity_rules():
    """Upstream benchmarks forbid HARNESS_DERIVED and require reviewed_at==commit on UPSTREAM_DERIVED."""
    with pytest.raises(ValueError, match="HARNESS_DERIVED"):
        br.UpstreamPin(provenance=br.ProvenanceClass.HARNESS_DERIVED, repo="org/repo", commit="abc123", upstream=True)

    with pytest.raises(ValueError, match="reviewed_at==commit"):
        br.UpstreamPin(
            provenance=br.ProvenanceClass.UPSTREAM_DERIVED,
            repo="org/repo",
            commit="deadbeef",
            reviewed_at="oldcommit",
        )

    valid = br.UpstreamPin(
        provenance=br.ProvenanceClass.UPSTREAM_DERIVED,
        repo="org/repo",
        commit="deadbeef",
        reviewed_at="deadbeef",
        official_judge="gpt-4o-2024-08-06",
    )
    assert valid.commit == valid.reviewed_at


def test_checks_ingest_formats_absence_never_zero_and_recount_disagreement(tmp_path):
    """Ingests CTRF, JUnit, JSONL, keyed booleans; absence/0-tests never become 0.0; flags scalar contradictions."""
    # Missing artifact -> NO_ARTIFACT, aggregate is None, scalar claim flagged.
    missing = br.ingest_checks(tmp_path / "missing.json", br.CheckFormat.CTRF)
    assert missing.state is br.CheckState.NO_ARTIFACT
    assert missing.aggregate() is None
    assert br.check_scalar_agreement(missing, 0.0) is not None

    # CTRF with 0 tests (e.g. pytest collection crash) -> countable == 0 -> aggregate is None, scalar 0.0 flagged!
    empty_ctrf = tmp_path / "empty.ctrf.json"
    empty_ctrf.write_text(json.dumps({"results": {"tests": []}}))
    s_empty = br.ingest_checks(empty_ctrf, br.CheckFormat.CTRF)
    assert s_empty.state is br.CheckState.READ and s_empty.aggregate() is None
    assert "0 executed tests" in (br.check_scalar_agreement(s_empty, 0.0) or "")

    # CTRF with 2 passed, 1 failed -> fraction=2/3, all_or_nothing=0.0; scalar 1.0 flagged as disagreement.
    ctrf = tmp_path / "out.ctrf.json"
    ctrf.write_text(json.dumps({"results": {"tests": [{"status": "passed"}, {"status": "passed"}, {"status": "failed"}]}}))
    s_ctrf = br.ingest_checks(ctrf, br.CheckFormat.CTRF)
    assert s_ctrf.passed == 2 and s_ctrf.failed == 1 and s_ctrf.artifact_sha256
    assert s_ctrf.aggregate("fraction") == pytest.approx(2 / 3)
    assert br.check_scalar_agreement(s_ctrf, 2 / 3, aggregate="fraction") is None
    assert "disagrees" in (br.check_scalar_agreement(s_ctrf, 1.0, aggregate="fraction") or "")

    # JUnit XML, JSONL asserts, keyed-booleans.
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuite><testcase name="a"/><testcase name="b"><failure/></testcase><testcase name="c"><skipped/></testcase></testsuite>')
    s_junit = br.ingest_checks(junit, br.CheckFormat.JUNIT)
    assert (s_junit.passed, s_junit.failed, s_junit.skipped) == (1, 1, 1)

    jsonl = tmp_path / "asserts.jsonl"
    jsonl.write_text('{"passed": true}\n{"passed": true}\n')
    s_jsonl = br.ingest_checks(jsonl, br.CheckFormat.JSONL_ASSERTS)
    assert s_jsonl.aggregate("all_or_nothing") == 1.0

    keyed = tmp_path / "keyed.json"
    keyed.write_text(json.dumps({"t1": True, "t2": False}))
    s_keyed = br.ingest_checks(keyed, br.CheckFormat.KEYED_BOOLEANS)
    assert s_keyed.aggregate("fraction") == pytest.approx(0.5)


def test_judge_self_judging_guard_caching_pairwise_and_parse_error(tmp_path):
    """Refuses cross-provider self-judging, permits counterparty self-play, caches rubric verdicts, and neutralizes swap bias."""
    roles = (
        br.ModelRole(name="judge", grading=True, official_model="gpt-4o"),
        br.ModelRole(name="counterparty", grading=False),
    )
    # Cross-provider same engine MUST be refused by default.
    with pytest.raises(br.SelfJudgingError):
        br.validate_role_bindings(
            "demo",
            "openrouter:anthropic/claude-sonnet-4",
            roles,
            {"judge": "vertex:claude-sonnet-4", "counterparty": "anthropic/claude-sonnet-4"},
        )

    # Distinct judge + self-play counterparty is allowed, with official-judge divergence disclosure.
    disclosures = br.validate_role_bindings(
        "demo",
        "openrouter:anthropic/claude-sonnet-4",
        roles,
        {"judge": "openai/gpt-5", "counterparty": "anthropic/claude-sonnet-4"},
    )
    assert len(disclosures) == 1 and disclosures[0].kind == "judge_diverges_from_official"

    # Opt-in self-judging works but ALWAYS emits a warning disclosure.
    opt_in = br.validate_role_bindings(
        "demo",
        "gpt-4o",
        (br.ModelRole(name="judge", grading=True, official_model="gpt-4o"),),
        {"judge": "openai/gpt-4o"},
        allow_self_judging=True,
    )
    assert any(d.kind == "self_judging" for d in opt_in)

    # Deterministic RubricJudge with SQLite cache + pairwise position-swap bias neutralization + ScoringError on bad JSON.
    calls = 0

    class _FakeJudgeClient:
        model_id = "judge-v1"

        def complete(self, request: br.ModelRequest) -> br.ModelCompletion:
            nonlocal calls
            calls += 1
            text = request.messages[-1]["content"]
            if "BAD_JSON" in text:
                return br.ModelCompletion(text="not json at all", requested_model=self.model_id, observed_model=self.model_id)
            if "Response A" in text:
                # Position-biased judge always picks A -> swap must detect disagreement and return tie!
                return br.ModelCompletion(
                    text='{"winner": "A", "reason": "always first"}',
                    requested_model=self.model_id,
                    observed_model=self.model_id,
                    usage=br.Usage(requests=1),
                )
            return br.ModelCompletion(
                text='{"passed": true, "score": 0.85, "reason": "solid"}',
                requested_model=self.model_id,
                observed_model=self.model_id,
                usage=br.Usage(requests=1),
            )

    judge = br.RubricJudge(_FakeJudgeClient(), cache_path=tmp_path / "judge.sqlite")
    try:
        v1 = judge.grade_rubric("task", "answer", "be accurate")
        v2 = judge.grade_rubric("task", "answer", "be accurate")
        assert v1.passed and v1.score == pytest.approx(0.85)
        assert v2.usage.cache_hits == 1 and calls == 1  # second call served from SQLite cache

        pw = judge.grade_pairwise("task", "cand1", "cand2", "quality", swap=True)
        assert pw.winner == "tie" and pw.score == pytest.approx(0.5) and not pw.swapped_agreed

        with pytest.raises(br.ScoringError):
            judge.grade_rubric("BAD_JSON", "x", "y")
    finally:
        judge.close()


def test_three_axis_outcomes_never_coerce_infra_truncation_or_scoring_errors_to_zero(tmp_path):
    """Harness truncation, swallowed inner exceptions, and ScoringError stay unmeasured (never 0.0)."""
    def read(_raw: Path):
        for i in range(4):
            yield br.generate.pair(f"q-{i}", f"Prompt {i}", "42")

    def flaky_grade(case: br.Case, output: Any, answer: Any) -> dict[str, float]:
        if case.id == "q-3":
            raise br.ScoringError("judge API 503")
        return br.generate.exact_match_grade(case, output, answer)

    bench = br.generate.benchmark("gen_iso", read, grade_fn=flaky_grade)
    br.ingest(bench, tmp_path)

    def _solve(case: br.Case, _root: Path) -> br.SolveResult:
        if case.id == "q-0":
            return br.SolveResult(output={"text": "42"})
        if case.id == "q-1":
            raise br.Truncated("harness wall hit")
        if case.id == "q-2":
            # Inner harness swallowed API error and returned empty output -> must NOT score 0.0!
            return br.SolveResult(output={"text": ""}, named_exception="RateLimitError")
        return br.SolveResult(output={"text": "42"})

    solver = br.FunctionSolver(name="mixed", generate_fn=_solve)
    out = tmp_path / "run"
    br.run_portfolio([br.Selection(bench, tmp_path / "gen_iso", out, split=None)], solver, workers=2)
    sc = br.judged(bench, tmp_path / "gen_iso", out)

    assert sc.ended[br.Status.ANSWERED] == 2  # q-0 and q-3 executed; q-3 failed in grader
    assert sc.ended[br.Status.TRUNCATED] == 1  # q-1
    assert sc.ended[br.Status.UNANSWERED] == 1  # q-2 (named_exception)
    assert sc.scoring_errors == 1  # q-3
    assert sc.unmeasured == 3
    # Only q-0 was validly graded -> mean is 1.0 (NOT dragged to 0.25 by 3 infra/judge failures!), bounds show [0.25, 1.0].
    assert sc.metrics["score"].mean == pytest.approx(1.0)
    assert sc.bounds == pytest.approx((0.25, 1.0))


def test_frozen_plan_refusals_wall_headroom_and_case_digest_drift(tmp_path):
    """Frozen plans emit explicit Refusals for modality/role/wall violations and refuse drifted comparisons."""
    b_gen = br.generate.benchmark(
        "g1",
        lambda _r: [br.generate.pair(f"id-{i}", f"Q {i}", "yes") for i in range(6)],
        roles=(br.ModelRole(name="judge", grading=True),),
    )
    b_ep = br.episode.episode_benchmark(
        "e1",
        area="Sim",
        make_env=lambda: None,  # type: ignore[return-value]
        mission="act",
        dev=(1, 2),
        heldout=(3,),
        max_ticks=50,
    )
    br.ingest(b_gen, tmp_path)
    br.ingest(b_ep, tmp_path)

    closed_only_solver = br.FunctionSolver(name="closed-only", closed_fn=lambda c, r: br.SolveResult(output={"probs": []}))
    sels = [
        br.Selection(b_gen, tmp_path / "g1", tmp_path / "out" / "g1", split=None),
        br.Selection(b_ep, tmp_path / "e1", tmp_path / "out" / "e1", split="dev"),
    ]
    plan = br.build_plan(sels, solver=closed_only_solver)
    assert len(plan.refusals) == 2 and not plan.coordinates

    # Wall headroom refusal: 50 ticks * 10s * 1.5 = 750s required > 300s provided.
    ep_solver = br.FunctionSolver(name="ep-only", episode_fn=lambda c, e, m, q, mt: br.SolveResult(output={}))
    p_wall = br.build_plan([sels[1]], solver=ep_solver, wall_seconds=300.0, per_step_seconds=10.0)
    assert len(p_wall.refusals) == 1 and "wall_seconds" in p_wall.refusals[0].reason

    # Valid plan persists, reloads, and verifies run_id deterministically.
    gen_solver = br.FunctionSolver(name="gen-only", generate_fn=lambda c, r: br.SolveResult(output={"text": "yes"}))
    p_ok = br.build_plan([sels[0]], solver=gen_solver, focal_model="model-a", role_bindings={"judge": "model-b"}, repeats=2)
    assert not p_ok.refusals and len(p_ok.coordinates) == 12
    p_ok.save(tmp_path / "plan.json")
    p_loaded = br.RunPlan.load(tmp_path / "plan.json")
    p_loaded.verify_matches(p_ok)

    # Case digest drift guard in compare().
    c_a = [br.Case(id="x1", payload={"prompt": "original"})]
    c_b = [br.Case(id="x1", payload={"prompt": "silently edited"})]
    recs = {"x1": br.Record(case="x1", status=br.Status.ANSWERED, output={"text": "yes"})}
    sc_a = br.score.scored(c_a, {"x1": "yes"}, recs, br.generate.exact_match_grade, "score")
    sc_b = br.score.scored(c_b, {"x1": "yes"}, recs, br.generate.exact_match_grade, "score")
    with pytest.raises(ValueError, match="drifted in content"):
        br.score.compare(sc_a, sc_b, "score")


def test_multi_repeat_pass_at_k_pass_pow_k_exact_mcnemar_and_generate_check(tmp_path):
    """Multi-repeat runs emit exact pass@k / pass^k; paired_test computes exact sign test and resolution floor."""
    bench = br.generate.benchmark(
        "math_mini",
        lambda _r: [br.generate.pair(f"m-{i}", f"Compute {i}+1", str(i + 1)) for i in range(10)],
        area="Math",
    )
    br.ingest(bench, tmp_path)

    # Built-in check() runs gold ceiling (1.0) and empty_floor (0.0).
    checks = br.check(bench, tmp_path / "math_mini", tmp_path / "chk", workers=4)
    assert all(c.passed for c in checks), checks

    # Multi-repeat run: 4 repeats per case, passing on even repeats (c=2 of n=4 -> pass@1=0.5, pass@2=5/6, pass^2=1/6).
    counter: dict[str, int] = {}
    lock = threading.Lock()

    def _half_solver(case: br.Case, _root: Path) -> br.SolveResult:
        with lock:
            k = counter.get(case.id, 0)
            counter[case.id] = k + 1
        idx = int(case.id.split("-")[1])
        return br.SolveResult(output={"text": str(idx + 1) if k % 2 == 0 else "wrong"}, usage=br.Usage(requests=1))

    out = tmp_path / "rep_run"
    br.run_portfolio([br.Selection(bench, tmp_path / "math_mini", out, split=None, repeats=4)], br.FunctionSolver(name="half", generate_fn=_half_solver), workers=1)
    sc = br.judged(bench, tmp_path / "math_mini", out)
    assert sc.repeats == 4
    assert sc.pass_at_k[1] == pytest.approx(0.5)
    assert sc.pass_at_k[2] == pytest.approx(5 / 6)
    assert sc.pass_pow_k[2] == pytest.approx(1 / 6)
    assert sc.usage.requests == 40

    # Exact McNemar/sign test + Resolution Floor verification.
    assert br.exact_sign_test(6, 0) == pytest.approx(2 / 64)  # 0.03125 < 0.05
    assert br.exact_sign_test(5, 0) == pytest.approx(2 / 32)  # 0.0625 > 0.05
    assert br.resolution_floor(5) is None
    assert br.resolution_floor(10) == pytest.approx(0.6)


@pytest.mark.slow
def test_hermetic_sandbox_git_seal_managed_tree_kill_and_host_lease(tmp_path):
    """Git-frame sealing destroys future fix commits; run_managed reaps idle process trees; safe_path blocks escapes."""
    root = br.ExecutionRoot.create(tmp_path, prefix="test")
    try:
        # 1. Path traversal escape refused.
        with pytest.raises(ValueError, match=r"escapes|forbidden"):
            root.path_in_workspace("../home/secret.txt")
        with pytest.raises(ValueError, match="absolute"):
            root.path_in_workspace("/etc/passwd")

        # 2. Deny-by-default env strips host secrets and isolates HOME/TMPDIR.
        env = br.clean_env(root, extra={"ALLOWED_VAR": "ok"})
        assert env["HOME"] == str(root.home) and env["PYTHONUTF8"] == "1" and env["ALLOWED_VAR"] == "ok"
        assert br.scrub_secrets("token=sk-secret-123456!", ["sk-secret-123456"]) == "token=[REDACTED]!"

        # 3. Git-frame sealing strips branches, tags, remotes, reflogs, and unreachable fix commits.
        repo = root.workspace / "repo"
        repo.mkdir()
        git_env = {**env, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}

        def _git(*args: str) -> str:
            return subprocess.run(["git", "-C", str(repo), *args], env=git_env, capture_output=True, text=True, check=True).stdout.strip()

        _git("init", "-b", "main")
        (repo / "app.py").write_text("x = 1\n")
        _git("add", "app.py")
        _git("commit", "-m", "base")
        base_sha = _git("rev-parse", "HEAD")

        (repo / "app.py").write_text("x = 2  # gold fix\n")
        _git("add", "app.py")
        _git("commit", "-m", "gold fix")
        fix_sha = _git("rev-parse", "HEAD")
        _git("tag", "v-fix")
        _git("remote", "add", "origin", "https://example.invalid/repo.git")

        head = br.seal_git_repo(repo, base_sha, forbidden_commits=(fix_sha,))
        assert head == base_sha
        assert (repo / "app.py").read_text() == "x = 1\n"
        assert _git("remote") == ""
        assert _git("tag") == ""

        # 4. Managed subprocess with progress-content idle timeout kills parent + grandchild cleanly.
        mrun = br.run_managed(
            [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(30)"],
            cwd=root.workspace,
            env=env,
            scratch=root.scratch,
            hard_timeout_s=10.0,
            idle_timeout_s=0.3,
            name="idle_test",
        )
        assert mrun.timed_out
        assert mrun.limit_stop is not None and mrun.limit_stop.name == "idle_timeout" and mrun.limit_stop.owner == "harness"
        assert mrun.cleanup_status is br.CleanupStatus.OK

        # 5. Cross-process HostLease serializes access cleanly.
        events: list[str] = []
        lock_file = root.scratch / "docker.lock"

        def _worker(tag: str) -> None:
            with br.HostLease(lock_file):
                events.append(f"enter-{tag}")
                time.sleep(0.08)
                events.append(f"exit-{tag}")

        t1 = threading.Thread(target=_worker, args=("1",))
        t2 = threading.Thread(target=_worker, args=("2",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert events in (["enter-1", "exit-1", "enter-2", "exit-2"], ["enter-2", "exit-2", "enter-1", "exit-1"])
    finally:
        assert root.cleanup() is br.CleanupStatus.OK


def test_workspace_benchmark_in_process_and_over_http_server(tmp_path):
    """WORKSPACE modality works both in-process (`launch`) and over cheat-proof `BenchServer` (`/prepare` + `/submit`)."""
    def read(_raw: Path):
        for i in range(4):
            yield br.Case(id=f"bug-{i}", payload={"target": i + 10}), {"expected": i + 10}

    def prepare(case: br.Case, root: br.ExecutionRoot) -> None:
        (root.workspace / "value.txt").write_text("0\n")
        (root.workspace / "README.txt").write_text(f"Set value.txt to {case.payload['target']}\n")

    def verify(case: br.Case, root: br.ExecutionRoot, changes: Any, _solver_out: Any) -> dict[str, Any]:
        got = (root.workspace / "value.txt").read_text().strip()
        passed = got == str(case.payload["target"])
        # Write CTRF artifact into scratch and ingest via CheckSummary.
        ctrf = root.scratch / "verdict.ctrf.json"
        ctrf.write_text(json.dumps({"results": {"tests": [{"name": "check_value", "status": "passed" if passed else "failed"}]}}))
        summary = br.ingest_checks(ctrf, br.CheckFormat.CTRF)
        return {"passed": passed, "score": 1.0 if passed else 0.0, "checks": summary.model_dump()}

    bench = br.workspace.benchmark(
        "fix_val",
        read,
        prepare_workspace=prepare,
        verify_workspace=verify,
        area="Software",
        upstream=br.UpstreamPin(provenance=br.ProvenanceClass.UPSTREAM_CHECKS, repo="demo/fix_val", commit="abc"),
        gold_solver=lambda ans: br.FunctionSolver(
            name="gold-ws",
            workspace_fn=lambda case, ws, _m, _s: ((ws / "value.txt").write_text(f"{ans[case.id]['expected']}\n") and br.SolveResult(output="fixed")),
        ),
    )
    br.ingest(bench, tmp_path)

    # 1. Automated gold ceiling check passes!
    checks = br.check(bench, tmp_path / "fix_val", tmp_path / "chk", workers=2)
    assert checks[0].impostor == "gold" and checks[0].passed

    # 2. Live cheat-proof HTTP BenchServer /prepare -> agent edits workspace -> /submit (verifier runs server-side!).
    sel = br.Selection(bench, tmp_path / "fix_val", tmp_path / "http_out" / "fix_val", split=None, limit=2)
    with br.BenchServer([sel]) as srv, br.BenchClient(srv.benchmark_url("fix_val")) as client:
        for row in client.trials():
            prep = client.prepare_workspace(row["id"])
            ws_dir = Path(prep["workspace"])
            (ws_dir / "value.txt").write_text(f"{prep['payload']['target']}\n")
            ack = client.submit_workspace(row["id"], prep["session_id"], usage=br.Usage(requests=1))
            assert ack["ok"] is True
            # Workspace was cleaned up after server verification and replay is blocked (409).
            assert not ws_dir.exists()
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                client.prepare_workspace(row["id"])
            assert exc_info.value.response.status_code == 409
        assert srv.is_complete()

    sc = br.judged(bench, tmp_path / "fix_val", sel.out)
    assert sc.metrics["score"].mean == pytest.approx(1.0)
    assert sc.cleanup_failures == 0


def test_loopback_proxy_role_routing_tool_calls_and_downgrade_detection():
    """LoopbackProxy routes focal vs judge by header/alias, preserves tool calls, and detects silent model downgrades."""
    class _StubClient:
        def __init__(self, model_id: str, observed: str, reply: str, tool_call: bool = False) -> None:
            self.model_id = model_id
            self._observed = observed
            self._reply = reply
            self._tool_call = tool_call

        def complete(self, request: br.ModelRequest) -> br.ModelCompletion:
            tcs = (br.ToolCall(id="tc_1", name="lookup", arguments={"q": "x"}),) if self._tool_call else ()
            return br.ModelCompletion(
                text=self._reply,
                tool_calls=tcs,
                requested_model=self.model_id,
                observed_model=self._observed,
                finish_reason="tool_calls" if tcs else "stop",
                usage=br.Usage(requests=1, input_tokens=10, output_tokens=5, cost_usd=0.001),
            )

    focal = _StubClient("claude-sonnet-4", "claude-haiku-3.5", "", tool_call=True)  # simulated silent downgrade!
    judge = _StubClient("gpt-5", "gpt-5", '{"passed": true, "score": 1.0}')

    with br.LoopbackProxy({"focal": focal, "judge": judge}) as proxy, httpx.Client() as http:
        # 1. Focal request (default role) with tool_calls.
        r1 = http.post(f"{proxy.url}/chat/completions", json={"model": "ignored", "messages": [{"role": "user", "content": "hi"}]})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"

        # 2. Judge request routed via X-BenchRunner-Role header.
        r2 = http.post(
            f"{proxy.url}/chat/completions",
            headers={"X-BenchRunner-Role": "judge"},
            json={"model": "ignored", "messages": [{"role": "user", "content": "grade"}]},
        )
        assert r2.status_code == 200 and '"passed": true' in r2.json()["choices"][0]["message"]["content"]

        # 3. Judge request routed via `role:judge` model alias.
        r3 = http.post(f"{proxy.url}/chat/completions", json={"model": "role:judge", "messages": [{"role": "user", "content": "grade2"}]})
        assert r3.status_code == 200

        assert proxy.usage("focal").requests == 1
        assert proxy.usage("judge").requests == 2
        assert proxy.downgrades() == [("focal", "claude-sonnet-4", "claude-haiku-3.5")]
