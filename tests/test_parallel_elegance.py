"""Focused tests for SimPool auto-parallelism, headless MuJoCo GL, fast WorkBench, clean Py4J teardown, and cancellable runner aborts."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner import engine, episode, pool, runner
from benchrunner.envs.workbench import (
    MAX_TICKS,
    REQUIRED_RAW_FILES,
    WorkBenchEnv,
    default_raw_dir,
    load_bundle,
)
from benchrunner.types import Choice, Misconfigured, Observation, Outcome, SolveResult, Status, Unavailable, Usage


class _TopLevelSimpleEnv:
    """Picklable top-level Env for BenchServer auto-parallelism sizing tests."""

    def reset(self, seed: int) -> Observation:
        return Observation(text=f"seed={seed}", menu=(Choice(id="go", text="Go"),))

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        return Observation(text="done", menu=()), Outcome(done=True, success=True, reward=1.0)


def _write_workbench_fixture(raw_dir: Path) -> Path:
    """Minimal self-contained WorkBench fixture with CRM, PM, Calendar, Email, and Multi-Domain tasks."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "email_addresses.csv").write_text("alice.chen@atlas.com\nbob.lee@atlas.com\n", encoding="utf-8")

    def _csv(name: str, header: list[str], rows: list[list[str]]) -> None:
        with (raw_dir / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    _csv(
        "analytics_data.csv",
        ["date_of_visit", "visitor_id", "page_views", "session_duration_seconds", "traffic_source", "user_engaged"],
        [["2023-11-29", "001", "3", "20.0", "direct", "True"]],
    )
    _csv(
        "calendar_events.csv",
        ["event_id", "event_name", "participant_email", "event_start", "duration"],
        [["00000001", "Sync", "alice.chen@atlas.com", "2023-12-01 09:00:00", "30"]],
    )
    _csv(
        "customer_relationship_manager_data.csv",
        [
            "customer_id",
            "assigned_to_email",
            "customer_name",
            "customer_email",
            "customer_phone",
            "last_contact_date",
            "product_interest",
            "status",
            "follow_up_by",
            "notes",
        ],
        [
            [
                "00000001",
                "alice.chen@atlas.com",
                "Morgan Wilson",
                "morgan@example.com",
                "555-0100",
                "2023-11-01",
                "Software",
                "Lead",
                "2023-12-05",
                "",
            ]
        ],
    )
    _csv(
        "emails.csv",
        ["email_id", "inbox/outbox", "sender/recipient", "subject", "sent_datetime", "body"],
        [["00000001", "inbox", "alice.chen@atlas.com", "Hello", "2023-11-28 10:00:00", "Hi"]],
    )
    _csv(
        "project_tasks.csv",
        ["task_id", "task_name", "assigned_to_email", "list_name", "due_date", "board"],
        [["00000001", "Ship API", "alice.chen@atlas.com", "In Review", "2023-11-25", "Back end"]],
    )

    hdr = ["task", "outcome", "base_template", "chosen_template", "domains"]
    _csv(
        "customer_relationship_manager_tasks_and_outcomes.csv",
        hdr,
        [
            [
                "Update the status of Morgan Wilson to qualified in the crm",
                '[\'customer_relationship_manager.update_customer.func(customer_id="00000001", field="status", new_value="Qualified")\']',
                "Update status of {customer}",
                "Update status of {customer}",
                "['customer_relationship_manager']",
            ],
            [
                "Delete Morgan Wilson from the crm",
                '[\'customer_relationship_manager.delete_customer.func(customer_id="00000001")\']',
                "Delete {customer}",
                "Delete {customer}",
                "['customer_relationship_manager']",
            ],
        ],
    )
    _csv(
        "project_management_tasks_and_outcomes.csv",
        hdr,
        [
            [
                "Move all of bob's tasks that are in progress to in review",
                "[]",
                "Noop {name}",
                "Noop {name}",
                "['project_management']",
            ],
        ],
    )
    _csv(
        "calendar_tasks_and_outcomes.csv",
        hdr,
        [
            [
                "Cancel my next meeting with alice",
                '[\'calendar.delete_event.func(event_id="00000001")\']',
                "Cancel {name}",
                "Cancel {name}",
                "['calendar']",
            ],
        ],
    )
    _csv(
        "email_tasks_and_outcomes.csv",
        hdr,
        [
            [
                "Delete the email from alice",
                '[\'email.delete_email.func(email_id="00000001")\']',
                "Delete email {name}",
                "Delete email {name}",
                "['email']",
            ],
        ],
    )
    _csv(
        "multi_domain_tasks_and_outcomes.csv",
        hdr,
        [
            [
                "Cancel my next meeting with alice and delete the email from alice",
                '[\'calendar.delete_event.func(event_id="00000001")\', \'email.delete_email.func(email_id="00000001")\']',
                "Cancel and delete {name}",
                "Cancel and delete {name}",
                "['calendar', 'email']",
            ],
        ],
    )
    _csv("analytics_tasks_and_outcomes.csv", hdr, [])
    return raw_dir


def _subprocess_env(*, strip_display: bool = False, strip_mujoco_gl: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    if strip_display:
        env.pop("DISPLAY", None)
    if strip_mujoco_gl:
        env.pop("MUJOCO_GL", None)
    return env


@pytest.mark.slow
def test_workbench_max_ticks_terminal_score_and_grade_agreement(tmp_path: Path) -> None:
    """The 20th model turn without a final answer ends the run with upstream's iteration-limit error (score 0)."""
    raw = _write_workbench_fixture(tmp_path / "wb_raw")
    crm_task = next(t for t in load_bundle(raw).tasks if "Update the status of Morgan Wilson" in t.query)
    gold = json.dumps(
        {"tool": "customer_relationship_manager.update_customer", "arguments": {"customer_id": "00000001", "field": "status", "new_value": "Qualified"}}
    )

    def _gold_then_finish(_env: Any, obs: Observation) -> str:
        return gold if obs.data["iteration"] == 0 else "finish"

    out_ok = episode.run_policy(WorkBenchEnv(raw_dir=raw), crm_task.seed, _gold_then_finish, max_ticks=MAX_TICKS)
    assert (out_ok["ticks"], out_ok["score"], out_ok["success"], out_ok["upstream"]["score"]) == (2, 1.0, True, 1.0)
    graded_ok = episode.grade_episode(br.Case("wb-ok", {"seed": crm_task.seed}), out_ok, {})
    assert graded_ok["score"] == pytest.approx(1.0) and graded_ok["success"] == pytest.approx(1.0)

    # Same correct state, but the agent never gives a final answer: upstream's error makes it incorrect.
    out_cap = episode.run_policy(WorkBenchEnv(raw_dir=raw), crm_task.seed, lambda _e, _o: gold, max_ticks=MAX_TICKS)
    assert out_cap["ticks"] == MAX_TICKS and out_cap["trace"][-1]["done"] is True
    assert (out_cap["score"], out_cap["success"], out_cap["upstream"]["score"]) == (0.0, False, 0.0)
    assert out_cap["upstream"]["error"] == "Agent stopped due to iteration limit or time limit."

    # The Trial wrapper sees the same terminal outcome and an empty action set.
    env = WorkBenchEnv(raw_dir=raw)
    trial = episode.Trial(env, crm_task.seed, MAX_TICKS)
    trial.reset(crm_task.seed)
    for _ in range(MAX_TICKS):
        obs, outcome = trial.step(gold)
    assert trial.done and outcome.done and outcome.success is False and outcome.reward == pytest.approx(0.0)
    assert obs.menu == () and not obs.has_actions
    res = trial.result(SolveResult(output=None))
    assert res.output["score"] == pytest.approx(0.0) and res.output["upstream"]["correct"] == 0.0


@pytest.mark.slow
def test_workbench_lazy_single_task_loading_speed_and_parity(tmp_path: Path) -> None:
    """WorkBenchEnv resets quickly in a cold process; the bundle is shared across resets."""
    raw = _write_workbench_fixture(tmp_path / "wb_lazy_raw")
    env = WorkBenchEnv(raw_dir=raw)
    for task in load_bundle(raw).tasks:
        obs = env.reset(task.seed)
        assert obs.data["task"] == task.query and [c.id for c in obs.menu] == ["finish"]

    real_raw = default_raw_dir()
    if all((real_raw / fn).is_file() for fn in REQUIRED_RAW_FILES):
        script = (
            "import time\n"
            "from pathlib import Path\n"
            "from benchrunner.envs.workbench import WorkBenchEnv\n"
            f"raw = Path({str(real_raw)!r})\n"
            "t0 = time.perf_counter()\n"
            "env = WorkBenchEnv(raw_dir=raw)\n"
            "obs = env.reset(0)\n"
            "dt = time.perf_counter() - t0\n"
            "assert obs.menu and obs.tools\n"
            "print(f'{dt:.4f}')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=_subprocess_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed = float(proc.stdout.strip())
        assert elapsed < 3.0, f"cold WorkBenchEnv.reset(0) took {elapsed:.3f}s (expected < 3s)"


@pytest.mark.skipif(
    not importlib.util.find_spec("textworld_express") or not shutil.which("java"),
    reason="requires textworld-express and Java",
)
def test_twc_clean_py4j_teardown_zero_stderr_and_preserves_runtime_errors() -> None:
    """TWC close/GC emits zero py4j ConnectionRefusedError tracebacks while real runtime errors still propagate."""
    script = (
        "import gc, logging\n"
        "logging.basicConfig(level=logging.ERROR)\n"
        "from benchrunner.envs.twc import TWC, _simulator\n"
        "env = TWC()\n"
        "obs = env.reset(10000)\n"
        "env.step(obs.menu[0].id)\n"
        "env.close()\n"
        "del env\n"
        "gc.collect()\n"
        "with _simulator() as srv:\n"
        "    srv.loadJSON('twc', 'dev', 10000, 'numLocations=3,numItemsToPutAway=2,includeDoors=0', False)\n"
        "del srv\n"
        "gc.collect()\n"
        "def _drop_unclosed():\n"
        "    e = TWC()\n"
        "    e.reset(10001)\n"
        "_drop_unclosed()\n"
        "gc.collect()\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"
    assert proc.stderr == "", f"unexpected py4j stderr during TWC teardown:\n{proc.stderr}"

    # Real runtime errors (e.g. calling a non-existent method on active JVM) are NOT suppressed.
    from py4j.protocol import Py4JError

    from benchrunner.envs.twc import _simulator

    with _simulator() as srv, pytest.raises(Py4JError):
        srv.nonexistentMethodShouldStillRaise()


@pytest.mark.skipif(not importlib.util.find_spec("dm_control"), reason="requires dm_control")
def test_simpool_dm_control_headless_zero_glfw_error_and_worker_sizing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless SimPool defaults MUJOCO_GL cleanly (zero GLFWError), resolves builtins lazily, and sizes workers smartly."""
    script = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "import benchrunner as br\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    root = Path(td)\n"
        "    with br.SimPool(2) as sp:\n"
        "        env = sp.open_env(br.BENCHMARKS['dm_control'], root)\n"
        "        assert env is not None\n"
        "        obs = env.reset(5)\n"
        "        obs, _ = env.step(obs.menu[0].id)\n"
        "        env.close()\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(strip_display=True, strip_mujoco_gl=True),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"
    assert "GLFWError" not in proc.stderr, proc.stderr
    assert proc.stderr == "", f"unexpected headless dm_control stderr:\n{proc.stderr}"

    # Smart amortized worker sizing: 0 for serial/tiny, full parallelism for 2..4, amortized for medium, full CPUs for large.
    monkeypatch.setattr(os, "cpu_count", lambda: 20)
    assert pool.recommended_sim_workers(1, 10) == 0
    assert pool.recommended_sim_workers(8, 1) == 0
    assert pool.recommended_sim_workers(8, 2) == 2
    assert pool.recommended_sim_workers(8, 4) == 4
    assert pool.recommended_sim_workers(32, 21) == 11
    assert pool.recommended_sim_workers(32, 32) == 16
    assert pool.recommended_sim_workers(64, 40) == 20
    assert pool.recommended_sim_workers(64, 100) == 20
    assert pool.recommended_sim_workers(64, 100, cap=12) == 12


def test_engine_nonblocking_backoff_releases_slot_and_aborts_immediately(tmp_path: Path) -> None:
    """Retryable `Unavailable` enters non-blocking `backoff_heap` (freeing its worker slot) and flushes immediately on abort."""
    calls: dict[str, int] = {"c-0": 0, "c-1": 0}
    c1_ran = threading.Event()

    def _work(case: br.Case) -> SolveResult:
        calls[case.id] = calls.get(case.id, 0) + 1
        if case.id == "c-0":
            raise Unavailable("transient 503")
        if case.id == "c-1":
            c1_ran.set()
            return SolveResult(output={"ok": True})
        raise Misconfigured("stop now")

    cases = [br.Case("c-0", {"q": 0}), br.Case("c-1", {"q": 1}), br.Case("c-2", {"q": 2})]
    rec_path = tmp_path / "nonblocking.jsonl"
    t0 = time.monotonic()
    with pytest.raises(br.Stopped, match="misconfigured"):
        engine.run_stream(cases, _work, rec_path, workers=1, retries=3, retry_backoff=30.0)
    dt = time.monotonic() - t0
    assert dt < 1.0, f"abort did not flush backoff_heap promptly ({dt:.2f}s)"
    assert c1_ran.is_set(), "c-0 backoff blocked the single worker instead of releasing it!"
    assert calls["c-0"] == 1
    saved = {r.case: r for r in runner.load_all(rec_path)}
    assert saved["c-1"].status is Status.ANSWERED
    assert saved["c-0"].status is Status.UNANSWERED


def test_runner_early_abort_cancels_retry_sleeps_and_drains_inflight_records(tmp_path: Path) -> None:
    """On Misconfigured or patience abort, `engine.run_stream` flushes backoff_heap immediately and drains in-flight records."""
    cases = [br.Case(f"c-{i}", {"i": i}) for i in range(8)]

    # 1. Misconfigured abort while c-0 waits in 30s backoff_heap (releasing its slot to c-3) and c-1 finishes a billed ANSWERED trial.
    c0_entered = threading.Event()
    c1_entered = threading.Event()
    c3_entered = threading.Event()
    started_cases: list[str] = []
    started_lock = threading.Lock()

    def _work_misconfig(case: br.Case) -> SolveResult:
        with started_lock:
            started_cases.append(case.id)
        if case.id == "c-0":
            c0_entered.set()
            raise Unavailable("503 blip -> enters 30s backoff_heap")
        if case.id == "c-1":
            c1_entered.set()
            time.sleep(0.12)
            return SolveResult(output={"ok": True}, usage=Usage(requests=1, cost_usd=0.05))
        if case.id == "c-3":
            c3_entered.set()
            time.sleep(0.12)
            return SolveResult(output={"ok": True})
        if case.id == "c-2":
            c0_entered.wait(timeout=2.0)
            c1_entered.wait(timeout=2.0)
            c3_entered.wait(timeout=2.0)
            raise Misconfigured("revoked api key")
        return SolveResult(output={"ok": True})

    rec_path_1 = tmp_path / "misconfig.jsonl"
    t0 = time.monotonic()
    with pytest.raises(br.Stopped, match="misconfigured"):
        engine.run_stream(cases, _work_misconfig, rec_path_1, workers=3, retries=3, retry_backoff=30.0)
    dt = time.monotonic() - t0
    assert dt < 2.0, f"engine.run_stream hung on retry backoff during Misconfigured abort ({dt:.2f}s)"

    saved_1 = {r.case: r for r in runner.load_all(rec_path_1)}
    assert "c-3" in started_cases  # c-0 released its worker immediately during backoff
    assert "c-1" in saved_1 and saved_1["c-1"].status is Status.ANSWERED
    assert saved_1["c-1"].usage.cost_usd == pytest.approx(0.05)
    assert "c-0" in saved_1 and saved_1["c-0"].status is Status.UNANSWERED
    # Queued tail cases never started after abort.
    assert "c-7" not in started_cases

    # 2. Patience abort (`Stopped`) while sibling waits in 30s backoff_heap and another sibling completes ANSWERED.
    p0_sleeping = threading.Event()
    p1_running = threading.Event()
    p3_running = threading.Event()
    p_started: list[str] = []

    def _work_patience(case: br.Case) -> SolveResult:
        with started_lock:
            p_started.append(case.id)
        if case.id == "c-0":
            p0_sleeping.set()
            raise Unavailable("enters 30s backoff_heap")
        if case.id == "c-1":
            p1_running.set()
            time.sleep(0.15)
            return SolveResult(output={"billed": True}, usage=Usage(requests=1, cost_usd=0.07))
        if case.id == "c-3":
            p3_running.set()
            time.sleep(0.15)
            return SolveResult(output={"ok": True})
        if case.id == "c-2":
            p0_sleeping.wait(timeout=2.0)
            p1_running.wait(timeout=2.0)
            p3_running.wait(timeout=2.0)
            # InvalidOutput is not retried, immediately increments failure streak to patience=1 -> raises Stopped.
            raise br.InvalidOutput("unparseable")
        return SolveResult(output={"ok": True})

    rec_path_2 = tmp_path / "patience.jsonl"
    t1 = time.monotonic()
    with pytest.raises(br.Stopped, match="1 trials in a row failed"):
        engine.run_stream(cases, _work_patience, rec_path_2, workers=3, patience=1, retries=3, retry_backoff=30.0)
    dt2 = time.monotonic() - t1
    assert dt2 < 2.0, f"engine.run_stream hung on retry backoff during patience abort ({dt2:.2f}s)"

    saved_2 = {r.case: r for r in runner.load_all(rec_path_2)}
    assert "c-2" in saved_2 and saved_2["c-2"].status is Status.INVALID
    assert "c-1" in saved_2 and saved_2["c-1"].status is Status.ANSWERED
    assert saved_2["c-1"].usage.cost_usd == pytest.approx(0.07)
    assert "c-0" in saved_2 and saved_2["c-0"].status is Status.UNANSWERED
    assert "c-7" not in p_started


def test_bench_server_auto_parallelism_scales_above_16_cores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BenchServer with `sim_workers=None` scales cleanly beyond 16 cores via `recommended_sim_workers`."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)

    ep_big = episode.episode_benchmark(
        "big_ep",
        area="Sim",
        make_env=_TopLevelSimpleEnv,
        mission="m",
        dev=tuple(range(48)),
        heldout=(999,),
        max_ticks=4,
    )
    ep_capped = episode.episode_benchmark(
        "capped_ep",
        area="Sim",
        make_env=_TopLevelSimpleEnv,
        mission="m",
        dev=tuple(range(48)),
        heldout=(999,),
        max_ticks=4,
        max_parallel=4,
    )
    br.ingest(ep_big, tmp_path)
    br.ingest(ep_capped, tmp_path)

    sel_big = br.Selection(ep_big, tmp_path / "big_ep", tmp_path / "out_big", split="dev")
    srv_big = br.BenchServer([sel_big])
    try:
        assert srv_big._sim_pool is not None
        assert srv_big._sim_pool.max_workers == 24
    finally:
        srv_big.stop()

    sel_capped = br.Selection(ep_capped, tmp_path / "capped_ep", tmp_path / "out_capped", split="dev")
    srv_capped = br.BenchServer([sel_capped])
    try:
        assert srv_capped._sim_pool is not None
        assert srv_capped._sim_pool.max_workers == 4
    finally:
        srv_capped.stop()

    srv_disabled = br.BenchServer([sel_big], sim_workers=0)
    try:
        assert srv_disabled._sim_pool is None
    finally:
        srv_disabled.stop()


def test_run_portfolio_early_abort_cancels_retry_sleeps_and_exports_work(tmp_path: Path) -> None:
    """`run_portfolio` wakes sleeping sibling retries on early abort, and top-level exports work."""
    assert br.compare_portfolios is br.benchmark.compare_portfolios
    assert br.effective_floor is br.score.effective_floor
    assert br.benchmark._effective_floor(br.Scale(floor=0.51), 0.51, 0.45) == pytest.approx(0.51)

    bench = br.closed.benchmark(
        "cancel_port",
        lambda _raw: [
            br.closed.pair(f"c-{i}", f"evidence {i}", [(f"q{i}?", ["A", "B"], 0)], split="dev") for i in range(6)
        ],
        area="Reasoning",
    )
    br.ingest(bench, tmp_path)

    c0_sleeping = threading.Event()
    c1_running = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()

    def _work(case: br.Case) -> SolveResult:
        with started_lock:
            started.append(case.id)
        if case.id == "c-0":
            c0_sleeping.set()
            raise Unavailable("enters 30s backoff")
        if case.id == "c-1":
            c1_running.set()
            time.sleep(0.12)
            return SolveResult(output={"probs": [[1.0, 0.0]], "declined": []}, usage=Usage(requests=1, cost_usd=0.04))
        if case.id == "c-2":
            c0_sleeping.wait(timeout=2.0)
            c1_running.wait(timeout=2.0)
            time.sleep(0.04)
            raise Misconfigured("revoked portfolio key")
        time.sleep(0.15)
        return SolveResult(output={"probs": [[1.0, 0.0]], "declined": []})

    out = tmp_path / "out_port"
    sel = br.Selection(bench, tmp_path / "cancel_port", out, split="dev", work_override=_work, solver_name="custom")
    t0 = time.monotonic()
    with pytest.raises(br.Stopped, match="misconfigured"):
        br.run_portfolio([sel], None, workers=3, retries=3, retry_backoff=30.0)
    dt = time.monotonic() - t0
    assert dt < 2.0, f"run_portfolio hung on sibling retry backoff during abort ({dt:.2f}s)"

    saved = br.benchmark.records(out)
    assert "c-1" in saved and saved["c-1"].status is Status.ANSWERED
    assert saved["c-1"].usage.cost_usd == pytest.approx(0.04)
    assert "c-0" in saved and saved["c-0"].status is Status.UNANSWERED
    assert len(started) < 6, f"abort did not prevent queued tail cases from starting: {started}"
