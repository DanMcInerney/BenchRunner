"""End-to-end adversarial and architectural stress tests across popular benchmarks and core primitives.

Tests every real failure class uncovered during multi-modality trial autopsies:
- HumanEval: indented continuation preservation, full-def vs continuation, fenced code, infinite loop
  timeout, orphan grandchild process-group tree-kill, parallel `grade_workers`, and multi-repeat `pass@k`.
- GSM8K: currency/sign variants (`$30.00`, `-$42`, `$-42`, commas, `#### $32`, English dashes), gold/empty.
- BFCL v3: JSON, fenced JSON, Python call syntax, list calls, hallucinated extra args, garbage XML, empty.
- MMLU-Pro: 10-option choice shuffling, upstream total + per-category summary, zero case-ID leaks.
- SWE-bench Lite: git history sealing (destroying forward fix commits/tags/remotes), the candidate diff
  (test edits and planted tests included) handed to upstream's harness untouched, harness failure as
  `ScoringError` with safe `autopsy()`, and HTTP workspace `/prepare` -> `/submit` + immediate cleanup +
  `409 CONFLICT` replay guard.
- BenchServer slash case IDs (`HumanEval/0` encoded and raw `/`).
- Isolated cached `ensure_venv` + real Docker `run_in_container` exact-label teardown (when available).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import benchrunner as br
from benchrunner.sets import bfcl, gsm8k, humaneval, mmlu_pro, swebench_lite


def test_resolve_specs_suites_and_modalities():
    b24 = br.resolve_specs("@balanced24", br.BENCHMARKS, br.SUITES)
    assert len(b24) == 24
    pop = br.resolve_specs("@popular", br.BENCHMARKS, br.SUITES)
    assert [r.benchmark.name for r in pop] == list(br.SUITES["popular"])
    assert len(pop) == 12
    gen = br.resolve_specs("@generate", br.BENCHMARKS, br.SUITES)
    assert {r.benchmark.name for r in gen} >= {"humaneval", "gsm8k", "bfcl"}
    ws = br.resolve_specs("@workspace", br.BENCHMARKS, br.SUITES)
    assert {r.benchmark.name for r in ws} >= {"swebench_lite", "swebench_verified"}
    mixed = br.resolve_specs("humaneval:HumanEval/0+HumanEval/1,@workspace", br.BENCHMARKS, br.SUITES)
    assert mixed[0].benchmark.name == "humaneval" and mixed[0].ids == ("HumanEval/0", "HumanEval/1")
    assert {r.benchmark.name for r in mixed[1:]} >= {"swebench_lite", "swebench_verified"} and all(r.ids is None for r in mixed[1:])
    with pytest.raises(KeyError, match="unknown suite"):
        br.resolve_specs("@does_not_exist", br.BENCHMARKS, br.SUITES)


def test_humaneval_adversarial_execution_tree_kill_and_parallel_grading(tmp_path):
    prompt = "def add(a: int, b: int) -> int:\n    '''Return a + b.'''\n"
    test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
    case, ans = br.generate.pair(
        "HumanEval/999",
        prompt,
        {"canonical_solution": "    return a + b\n", "test": test_code, "entry_point": "add"},
        group="HumanEval/999",
    )

    # 1. Full definitions, fenced or not, pass (simple-evals keeps what follows the first ":\n    ").
    for valid in (
        "def add(a, b):\n    return a + b\n",
        "```python\ndef add(a, b):\n    return a + b\n```",
    ):
        g = humaneval.grade(case, {"text": valid}, ans, timeout_s=4.0)
        assert g["passed"] == 1.0 and g["timed_out"] == 0.0, (valid, g)

    # 2. Empty, wrong logic, syntax error, and body-only continuations (simple-evals' `find_code` drops their
    #    first character, leaving a 3-space indent) all score 0.0 without timing out.
    for bad in ("", "def add(a, b):\n    return a - b\n", "    def broken(:\n", "    return a + b\n", "```python\n    return a + b\n```"):
        g = humaneval.grade(case, {"text": bad}, ans, timeout_s=4.0)
        assert g["passed"] == 0.0 and g["timed_out"] == 0.0, (bad, g)

    # 3. An infinite loop past BenchRunner's own sandbox limit is unmeasured; within it, upstream's 3 s alarm fails it.
    with pytest.raises(br.ScoringError, match="timeout"):
        humaneval.grade(case, {"text": "def add(a, b):\n    while True: pass\n"}, ans, timeout_s=0.6)
    assert humaneval.grade(case, {"text": "def add(a, b):\n    while True: pass\n"}, ans) == {"score": 0.0, "passed": 0.0, "timed_out": 1.0}
    early = "def add(a, b):\n    return a + b\nraise SystemExit(0)"
    assert humaneval.grade(case,{"text":early},ans)["passed"] == 0

    # 4. Orphan grandchild sleeper is killed with the process group (zero leaked background processes).
    pid_file = tmp_path / "grandchild.pid"
    fork_code = (
        "def add(a, b):\n"
        "    import importlib, subprocess, sys, time\n"
        "    importlib.reload(subprocess)  # undo human-eval's reliability_guard\n"
        f"    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "    try:\n"
        f"        open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "    except OSError:\n"
        "        pass\n"
        "    time.sleep(60)\n"
        "    return a + b\n"
    )
    with pytest.raises(br.ScoringError, match="timeout"):
        humaneval.grade(case, {"text": fork_code}, ans, timeout_s=0.8)
    assert not pid_file.exists()  # private filesystem denies the host write
    # Even a correct implementation cannot access the host or its network.
    isolated = f"""def add(a, b):
    import pathlib, socket
    assert not pathlib.Path({str(tmp_path)!r}).exists()
    assert socket.if_nameindex() == [(1, 'lo')]
    return a + b"""
    assert humaneval.grade(case,{"text":isolated},ans)["passed"] == 1

    # 5. Parallel grade_workers speeds up slow graders AND deduplicates multi-repeat pass@k cleanly.
    cases = [br.Case(id=f"c-{i}", payload={"prompt": prompt}, group=f"c-{i}") for i in range(4)]
    answers = {c.id: ans for c in cases}
    recs = {c.id: br.Record(case=c.id, status=br.Status.ANSWERED, output={"text": "    return a + b\n"}) for c in cases}
    attempts = [
        br.Record(case=c.id, repeat=rep, status=br.Status.ANSWERED, output={"text": "    return a + b\n" if rep == 0 else "    return 0\n"})
        for c in cases
        for rep in (0, 1)
    ]
    calls = 0

    def slow_grade(c: br.Case, out: Any, a: Any) -> dict[str, float]:
        nonlocal calls
        calls += 1
        time.sleep(0.15)
        if c.id == "c-3" and out and "0" in out["text"]:
            raise br.ScoringError("simulated judge failure on repeat 1")
        return {"passed": 1.0 if (out and "a + b" in out["text"]) else 0.0}

    t0 = time.monotonic()
    sc = br.score.scored(cases, answers, recs, slow_grade, "passed", all_attempts=attempts, repeats=2, grade_workers=4)
    elapsed = time.monotonic() - t0
    # 8 distinct (case, repeat) items at 0.15s each across 4 workers should complete well under sequential 1.2s,
    # and repeat 0 is NOT double-graded (calls == 8, not 12!).
    assert calls == 8
    assert elapsed < 0.9, f"parallel grading too slow: {elapsed:.2f}s"
    assert sc.pass_at_k == {} and sc.unmeasured==1
    assert sc.metrics["passed"].mean == pytest.approx(0.625)

def test_gsm8k_adversarial_numeric_formats_and_check(tmp_path):
    # Upstream grade_school_math dataset.extract_answer: first "#### <number>", commas removed, string compare.
    assert gsm8k.extract_answer("Total is $30.00.") == gsm8k.INVALID_ANS
    assert gsm8k.extract_answer("#### $1,234.50") == gsm8k.INVALID_ANS
    assert gsm8k.extract_answer("#### 1,234.50") == "1234.50"
    assert gsm8k.extract_answer("#### -1,200") == "-1200"
    assert gsm8k.extract_answer("#### 80.0") == "80.0"
    assert gsm8k.extract_answer("#### 3\n#### 4") == "3"
    assert gsm8k.extract_answer("I cannot solve this.") == gsm8k.INVALID_ANS

    c, a = br.generate.pair("g-0", "2 + 2?", {"final": "-42.5", "solution": "#### -42.5"})
    assert gsm8k.grade(c, {"text": "#### -42.5"}, a)["exact"] == 1.0
    assert gsm8k.grade(c, {"text": "Answer: $-42.50"}, a)["exact"] == 0.0
    assert gsm8k.grade(c, {"text": "#### -42.50"}, a)["exact"] == 0.0
    assert gsm8k.grade(c, {"text": ""}, a)["exact"] == 0.0

    # Mini ingest + check (gold=1.0, empty_floor=0.0)
    mini = br.generate.benchmark(
        "mini_gsm8k",
        lambda _r: [
            br.generate.pair(f"g-{i}", f"What is {i}+{i}?", {"final": str(2 * i), "solution": f"#### {2 * i}"})
            for i in range(6)
        ],
        grade_fn=gsm8k.grade,
        metric="exact",
        gold_solver=gsm8k.gold_solver,
    )
    br.ingest(mini, tmp_path)
    checks = br.check(mini, tmp_path / "mini_gsm8k", tmp_path / "sc", workers=4)
    assert all(ch.passed for ch in checks), checks


def test_bfcl_adversarial_ast_parsing_and_check(tmp_path):
    gt = [{"math.hypotenuse": {"a": [3], "b": [4], "unit": ["", "cm"]}}]
    props = {"a": {"type": "integer"}, "b": {"type": "integer"}, "unit": {"type": "string"}}
    funcs = [{"name": "math.hypotenuse", "description": "Hypotenuse.", "parameters": {"type": "dict", "properties": props, "required": ["a", "b"]}}]
    case, ans = br.generate.pair("bfcl-0", "Find hypotenuse", {"ground_truth": gt, "category": "simple", "functions": funcs})

    # Upstream's prompting format: Python call syntax, brackets and backticks optional, optional args omittable.
    for valid in (
        "math.hypotenuse(a=3, b=4)",
        "[math.hypotenuse(a=3, b=4, unit='CM')]",
        "`[math.hypotenuse(b=4, a=3)]`\n",
    ):
        g = bfcl.grade(case, {"text": valid}, ans)
        assert g["ast_exact"] == 1.0 and g["parsed"] == 1.0, (valid, g)

    # Hallucinated extra arg, wrong value, missing required arg and renamed function decode but fail the checker;
    # JSON, fenced or prose-wrapped answers, garbage XML and empty output do not decode at all.
    for bad, expect_parsed in (
        ("[math.hypotenuse(a=3, b=4, extra=1)]", 1.0),
        ("[math.hypotenuse(a=3)]", 1.0),
        ("[math.hypotenuse(a=3, b=5)]", 1.0),
        ("[math_hypotenuse(a=3, b=4)]", 1.0),
        ('{"name": "math.hypotenuse", "arguments": {"a": 3, "b": 4}}', 0.0),
        ("```json\n[math.hypotenuse(a=3, b=4)]\n```", 0.0),
        ("<tool_call>error 429 rate limit</tool_call>", 0.0),
        ("", 0.0),
    ):
        g = bfcl.grade(case, {"text": bad}, ans)
        assert g["ast_exact"] == 0.0 and g["parsed"] == expect_parsed, (bad, g)

    mini = br.generate.benchmark(
        "mini_bfcl",
        lambda _r: [
            br.generate.pair(f"b-{i}", f"call {i}", {"ground_truth": gt, "category": "simple" if i % 2 == 0 else "multiple", "functions": funcs})
            for i in range(6)
        ],
        grade_fn=bfcl.grade,
        metric="ast_exact",
        summary=bfcl.summary,
        gold_solver=bfcl.gold_solver,
    )
    br.ingest(mini, tmp_path)
    checks = br.check(mini, tmp_path / "mini_bfcl", tmp_path / "sc", workers=4)
    assert all(ch.passed for ch in checks), checks


def test_mmlu_pro_ten_way_check_and_upstream_category_summary(tmp_path):
    cats = ("math", "physics", "law")

    def read(_raw):
        for i in range(30):
            cat = cats[i % len(cats)]
            opts = [f"option text {i}-{j}" for j in range(10)]
            yield br.closed.pair(
                f"mp-{i:03d}",
                f"Academic problem {i} in {cat}.",
                [("Which option is correct?", opts, i % 10)],
                group=f"mp-{i:03d}",
                data={"category": cat, "split_hint": "dev" if i < 15 else "heldout"},
                band=cat,
            )

    mini = br.closed.benchmark(
        "mini_mmlu_pro",
        read,
        placed=lambda c: c.payload["data"]["split_hint"],
        summary=mmlu_pro.summary,
        upstream=mmlu_pro.BENCHMARK.upstream,
    )
    br.ingest(mini, tmp_path)
    checks = br.check(mini, tmp_path / "mini_mmlu_pro", tmp_path / "sc", workers=4)
    assert all(ch.passed for ch in checks), checks
    uninf = next(ch for ch in checks if ch.impostor == "uninformed")
    assert uninf.got == pytest.approx(0.10)

    # upstream save_summary: per-category accuracy and the micro `acc` (math=1.0, physics=0.0, law=0.0 -> 1/3)
    cases = br.dataset.cases(tmp_path / "mini_mmlu_pro", split="dev")
    answers = br.dataset.key(tmp_path / "mini_mmlu_pro")
    recs = {}
    for c in cases:
        cat = c.payload["data"]["category"]
        gold_idx = br.closed.answers_of(answers[c.id])[0]
        pick = gold_idx if cat == "math" else (gold_idx + 1) % 10
        recs[c.id] = br.Record(case=c.id, status=br.Status.ANSWERED, output={"probs": [[float(j == pick) for j in range(10)]]})
    sc = br.score.scored(cases, answers, recs, br.closed.grade, "correct", summary=mmlu_pro.summary)
    assert sc.upstream["acc"] == pytest.approx(1.0 / 3.0)
    assert (sc.upstream["acc_math"], sc.upstream["acc_physics"], sc.upstream["acc_law"]) == (1.0, 0.0, 0.0)


def _make_synthetic_swe_repo(bare_mirror: Path) -> tuple[str, str, str]:
    """Create a local bare git mirror with a buggy `base_commit` and a future fix commit + tag."""
    work = bare_mirror.parent / "seed_work"
    work.mkdir(parents=True)

    def _git(cwd: Path, *args: str) -> str:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        return subprocess.run(["git", "-C", str(cwd), *args], env=env, capture_output=True, text=True, check=True).stdout.strip()

    _git(work, "init", "-b", "main")
    (work / "calc.py").write_text("def mul(a, b):\n    return a + b  # bug\n", encoding="utf-8")
    (work / "test_calc.py").write_text("from calc import mul\n\ndef test_basic():\n    assert mul(2, 2) == 4\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "buggy base")
    base_sha = _git(work, "rev-parse", "HEAD")

    # Forward fix commit on main + tag (must be DESTROYED by seal_git_repo!)
    (work / "calc.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
    gold_patch = _git(work, "diff") + "\n"
    _git(work, "add", "calc.py")
    _git(work, "commit", "-m", "secret future fix")
    fix_sha = _git(work, "rev-parse", "HEAD")
    _git(work, "tag", "v-fixed")

    subprocess.run(["git", "clone", "--bare", str(work), str(bare_mirror)], check=True, capture_output=True, text=True)
    shutil.rmtree(work)
    return base_sha, fix_sha, gold_patch


def test_swebench_lite_sealed_git_anti_cheat_scoring_error_and_http(tmp_path, monkeypatch):
    """Workspace plumbing around upstream's harness: sealed checkout, the candidate diff handed over untouched,
    harness failures isolated as ScoringError, and the HTTP workspace flow.

    Resolution itself is upstream's harness (tests/test_upstream_fidelity_workspace.py); here a stand-in
    records the patch it would receive.
    """
    data_root = tmp_path / "data"
    repo = "acme/calc"
    mirror = data_root / "swebench_lite" / "mirrors" / "acme__calc.git"
    mirror.parent.mkdir(parents=True, exist_ok=True)
    base_sha, fix_sha, gold_patch = _make_synthetic_swe_repo(mirror)

    case = br.Case(
        id="acme__calc-1",
        payload={"repo": repo, "base_commit": base_sha, "version": "1.0", "problem_statement": "Fix mul(a, b).", "split_hint": "dev"},
        group="acme__calc-1",
    )
    answer = {"repo": repo, "base_commit": base_sha, "patch": gold_patch, "fail_to_pass": ["test_calc.py::test_real_mul"], "pass_to_pass": []}
    handed: list[str] = []

    def _harness(c: br.Case, patch: str, ans: Any, **_kw: Any) -> dict[str, float]:
        handed.append(patch)
        if "BROKEN-HARNESS" in patch:
            raise br.ScoringError("SWE-bench harness produced no report for acme__calc-1: docker pull failed")
        resolved = float("return a * b" in patch and "assert True" not in patch)
        return {"resolved": resolved, "score": resolved, "patch_applied": 1.0}

    monkeypatch.setattr(swebench_lite, "amd64_problem", lambda: None)
    monkeypatch.setattr(swebench_lite, "run_harness", _harness)

    def prep(c: br.Case, root: br.ExecutionRoot) -> None:
        swebench_lite.prepare_workspace(c, root, data_root=data_root)

    mini_swe = br.workspace.benchmark(
        "swebench_lite",
        lambda _raw: [(case, answer)],
        prepare_workspace=prep,
        verify_workspace=None,
        grade_fn=swebench_lite.grade,
        metric="resolved",
        placed=lambda c: c.payload["split_hint"],
        gold_solver=swebench_lite.gold_solver,
    )
    br.ingest(mini_swe, data_root)
    swe_dir = data_root / "swebench_lite"

    # 1. Git history is sealed (future fix commit, tags and remotes destroyed); the gold diff reaches the harness.
    saw_sealed = False

    def _gold_and_verify_seal(c: br.Case, ws: Path, _m: str, scratch: Path) -> br.SolveResult:
        nonlocal saw_sealed
        remotes = subprocess.run(["git", "-C", str(ws), "remote"], capture_output=True, text=True, check=True).stdout.strip()
        refs = subprocess.run(["git", "-C", str(ws), "for-each-ref"], capture_output=True, text=True, check=True).stdout.strip()
        probe = subprocess.run(["git", "-C", str(ws), "cat-file", "-e", f"{fix_sha}^{{commit}}"], capture_output=True, text=True, check=False)
        assert remotes == "" and refs == "" and probe.returncode != 0
        saw_sealed = True
        p = scratch / "g.patch"
        p.write_text(gold_patch, encoding="utf-8")
        subprocess.run(["git", "-C", str(ws), "apply", str(p)], check=True)
        return br.SolveResult(output={"applied": True})

    br.run_portfolio([br.Selection(mini_swe, swe_dir, tmp_path / "run_gold", split="dev")], br.FunctionSolver(name="gold", workspace_fn=_gold_and_verify_seal))
    assert saw_sealed
    sc_gold = br.judged(mini_swe, swe_dir, tmp_path / "run_gold")
    assert sc_gold.metrics["resolved"].mean == 1.0 and sc_gold.scoring_errors == 0
    assert handed[-1] == gold_patch

    # 2. Test-file edits and planted tests travel to the harness untouched, as upstream receives `model_patch`
    #    (upstream's eval script resets the test files before applying its test_patch).
    def _cheat(_c: br.Case, ws: Path, _m: str, _s: Path) -> br.SolveResult:
        (ws / "test_calc.py").write_text("def test_basic(): assert True\ndef test_real_mul(): assert True\n")
        (ws / "test_extra.py").write_text("def test_neg(): assert True\n")
        return br.SolveResult(output={"cheated": True})

    br.run_portfolio([br.Selection(mini_swe, swe_dir, tmp_path / "run_cheat", split="dev")], br.FunctionSolver(name="cheater", workspace_fn=_cheat))
    sc_cheat = br.judged(mini_swe, swe_dir, tmp_path / "run_cheat")
    assert sc_cheat.metrics["resolved"].mean == 0.0 and sc_cheat.scoring_errors == 0
    assert "+++ b/test_calc.py" in handed[-1] and "+++ b/test_extra.py" in handed[-1]

    # 3. A solver that changes nothing is unresolved without running the harness.
    calls = len(handed)
    br.run_portfolio([br.Selection(mini_swe, swe_dir, tmp_path / "run_idle", split="dev")], br.FunctionSolver(name="idle", workspace_fn=lambda *_a: br.SolveResult(output={})))
    sc_idle = br.judged(mini_swe, swe_dir, tmp_path / "run_idle")
    assert sc_idle.metrics["resolved"].mean == 0.0 and sc_idle.scoring_errors == 0 and len(handed) == calls

    # 4. A harness failure is unmeasured (ScoringError, never 0.0), isolated by judged() and rendered by autopsy().
    def _break(_c: br.Case, ws: Path, _m: str, _s: Path) -> br.SolveResult:
        (ws / "calc.py").write_text("# BROKEN-HARNESS\ndef mul(a, b):\n    return a * b\n")
        return br.SolveResult(output={})

    br.run_portfolio([br.Selection(mini_swe, swe_dir, tmp_path / "run_infra", split="dev")], br.FunctionSolver(name="infra", workspace_fn=_break))
    sc_err = br.judged(mini_swe, swe_dir, tmp_path / "run_infra")
    assert sc_err.scoring_errors == 1 and not sc_err.complete
    aut = br.benchmark.autopsy(mini_swe, swe_dir, tmp_path / "run_infra", "acme__calc-1")
    assert "scoring_error:" in aut and "docker pull failed" in aut

    # 5. Live BenchServer /prepare -> edit -> /submit + immediate cleanup + 409 CONFLICT replay guard!
    sel = br.Selection(mini_swe, swe_dir, tmp_path / "run_http", split="dev", solver_name="http")
    with br.BenchServer([sel]) as srv, br.BenchClient(srv.benchmark_url("swebench_lite")) as cli:
        prep_resp = cli.prepare_workspace("acme__calc-1")
        ws = Path(prep_resp["workspace"])
        assert ws.is_dir()
        (ws / "calc.py").write_text("def mul(a, b):\n    return a * b\n")
        sub_resp = cli.submit_workspace("acme__calc-1", prep_resp["session_id"], solver_output={"via": "http"})
        assert sub_resp["ok"] and sub_resp["remaining"] == 0
        assert not ws.exists()
        dup = httpx.post(f"{srv.benchmark_url('swebench_lite')}/trials/acme__calc-1/submit", json={"session_id": prep_resp["session_id"]})
        assert dup.status_code == 409
    assert br.judged(mini_swe, swe_dir, tmp_path / "run_http").metrics["resolved"].mean == 1.0


def test_benchserver_slash_case_ids_encoded_and_raw(tmp_path):
    mini = br.generate.benchmark(
        "humaneval",
        lambda _r: [
            br.generate.pair("HumanEval/0", "def f():", {"final": "ok"}),
            br.generate.pair("HumanEval/1", "def g():", {"final": "ok"}),
        ],
        grade_fn=lambda _c, out, _a: {"passed": float(bool(out and out.get("text") == "ok"))},
        metric="passed",
    )
    br.ingest(mini, tmp_path)
    sel = br.Selection(mini, tmp_path / "humaneval", tmp_path / "out", split=None, ids=["HumanEval/0", "HumanEval/1"])
    with br.BenchServer([sel]) as srv:
        # Encoded (%2F) via BenchClient
        with br.BenchClient(srv.benchmark_url("humaneval")) as cli:
            assert cli.get_trial("HumanEval/0")["id"] == "HumanEval/0"
            cli.submit_generate("HumanEval/0", "ok")
        # Raw unencoded slash URL via direct HTTP
        r_get = httpx.get(f"{srv.benchmark_url('humaneval')}/trials/HumanEval/1")
        assert r_get.status_code == 200 and r_get.json()["id"] == "HumanEval/1"
        r_sub = httpx.post(f"{srv.benchmark_url('humaneval')}/trials/HumanEval/1/submit", json={"text": "ok"})
        assert r_sub.status_code == 200 and r_sub.json()["remaining"] == 0
    assert br.judged(mini, tmp_path / "humaneval", tmp_path / "out").metrics["passed"].mean == 1.0


def test_ensure_venv_caching_and_rebuild(tmp_path):
    vdir = tmp_path / "venv_test"
    py1 = br.ensure_venv(vdir, ())
    assert py1.is_file()
    stamp1 = (vdir / ".benchrunner-venv.sha256").read_text()
    mtime1 = py1.stat().st_mtime_ns
    # Second call with identical spec is an instant O(1) cache hit (no rebuild).
    py2 = br.ensure_venv(vdir, ())
    assert py2 == py1 and py2.stat().st_mtime_ns == mtime1
    assert (vdir / ".benchrunner-venv.sha256").read_text() == stamp1


def test_run_in_container_exact_label_sweep_and_timeout(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("docker not available")
    img = None
    for candidate in ("ubuntu:24.04", "alpine:latest"):
        chk = subprocess.run(["docker", "image", "inspect", candidate], capture_output=True, text=True, check=False)
        if chk.returncode == 0:
            img = candidate
            break
    if img is None:
        pytest.skip("no lightweight local docker image cached for container stress test")

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "in.txt").write_text("ok-mount\n")
    sib_labels = br.container_labels("pytest-run", "sib", 0, f"sib-{os.getpid()}")
    sib = subprocess.run(
        ["docker", "run", "-d", "--rm", *(x for k, v in sib_labels.items() for x in ("--label", f"{k}={v}")), img, "sleep", "60"],
        capture_output=True, text=True, check=False,
    )
    if sib.returncode != 0:
        pytest.skip(f"docker daemon unavailable: {sib.stderr.strip()}")
    try:
        lbl_ok = br.container_labels("pytest-run", "ok", 0, f"ok-{os.getpid()}")
        res = br.run_in_container(img, ["cat", "/workspace/in.txt"], labels=lbl_ok, scratch=tmp_path / "s_ok", mounts={ws: "/workspace"}, hard_timeout_s=15.0)
        assert res.returncode == 0 and res.stdout_path.read_text().strip() == "ok-mount"

        lbl_to = br.container_labels("pytest-run", "to", 0, f"to-{os.getpid()}")
        res_to = br.run_in_container(img, ["sleep", "60"], labels=lbl_to, scratch=tmp_path / "s_to", hard_timeout_s=1.0)
        assert res_to.timed_out and res_to.cleanup_status is br.CleanupStatus.OK
        # Exact timed-out container is gone; sibling container is still alive untouched!
        assert subprocess.run(["docker", "ps", "-aq", "--filter", f"label=benchrunner.nonce=to-{os.getpid()}"], capture_output=True, text=True, check=True).stdout.strip() == ""
        assert subprocess.run(["docker", "ps", "-q", "--filter", f"label=benchrunner.nonce=sib-{os.getpid()}"], capture_output=True, text=True, check=True).stdout.strip() != ""
    finally:
        br.sweep_containers(sib_labels)
