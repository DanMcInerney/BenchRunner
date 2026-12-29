"""End-to-end tests for the @robotics suite (RTB, LIBERO, Meta-World, Gym-Robotics, dm_control),
suite levels, custom trial runs, external-venv SimPool parallelism, continuous actions, and honest multi-repeat scoring.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import episode, pool
from benchrunner.cli import app
from benchrunner.types import Choice, Observation, Outcome, Status, Unavailable


def test_robotics_suite_dedup_and_duplicate_guards(tmp_path: Path) -> None:
    """`@robotics` resolves cleanly, merges custom specs in order, and rejects duplicate selections."""
    assert br.SUITES["robotics"] == ("rtb", "libero", "metaworld", "gym_robotics", "dm_control")

    resolved = br.resolve_specs("@robotics", br.BENCHMARKS, br.SUITES)
    assert [r.benchmark.name for r in resolved] == ["rtb", "libero", "metaworld", "gym_robotics", "dm_control"]

    # Exact statistical resolution floor helper.
    assert br.resolution_floor(24) == pytest.approx(0.25)
    assert br.resolution_floor(24 * 5) == pytest.approx(0.05)

    # Repeated custom ID specs merge in order; custom ID overrides suite entry for the same benchmark.
    merged = br.resolve_specs("rtb:a+b,rtb:b+c", br.BENCHMARKS, br.SUITES)
    assert len(merged) == 1 and merged[0].ids == ("a", "b", "c")

    overridden = br.resolve_specs("@robotics,rtb:task-28-city-evasive-pursuit-s0", br.BENCHMARKS, br.SUITES)
    assert [r.benchmark.name for r in overridden] == ["rtb", "libero", "metaworld", "gym_robotics", "dm_control"]
    assert overridden[0].ids == ("task-28-city-evasive-pursuit-s0",)
    assert overridden[1].ids is None

    # `run_portfolio` and `BenchServer` loudly reject duplicate benchmark names instead of silently overwriting.
    br.ingest(br.BENCHMARKS["dm_control"], tmp_path)
    s1 = br.Selection(br.BENCHMARKS["dm_control"], tmp_path / "dm_control", tmp_path / "out1" / "dm_control", split="dev", limit=1)
    s2 = br.Selection(br.BENCHMARKS["dm_control"], tmp_path / "dm_control", tmp_path / "out2" / "dm_control", split="dev", limit=1)
    with pytest.raises(ValueError, match="duplicate benchmark"):
        br.run_portfolio([s1, s2], br.benchmark.uninformed_solver(), workers=2)
    with pytest.raises(ValueError, match="duplicate benchmark"):
        br.BenchServer([s1, s2])


def test_allocate_group_caps_proportional_and_starvation_free() -> None:
    """`allocate_group_caps` distributes workers fairly across groups without ever starving an active group."""
    # Demand <= budget: exact demand.
    assert pool.allocate_group_caps(16, {"default": 4, "rtb": 2, "libero": 2}) == {"default": 4, "rtb": 2, "libero": 2}
    # Budget tight (< number of active groups): every active group still receives 1 worker (zero starvation).
    assert pool.allocate_group_caps(2, {"default": 10, "rtb": 10, "libero": 10}) == {"default": 1, "rtb": 1, "libero": 1}
    # Proportional allocation summing strictly to total_workers.
    caps = pool.allocate_group_caps(10, {"default": 60, "rtb": 20, "libero": 20})
    assert sum(caps.values()) == 10
    assert caps["default"] > caps["rtb"] >= 1 and caps["libero"] >= 1
    assert caps == {"default": 6, "libero": 2, "rtb": 2}
    # Weighted water-filling respects per-group demand ceilings and shifts surplus to uncapped heavy groups.
    wf = pool.allocate_group_caps(
        20,
        {"libero": 8, "rtb": 20},
        weights_by_group={"libero": 200.0, "rtb": 100.0},
    )
    assert wf == {"libero": 8, "rtb": 12}


def test_multi_repeat_independent_trajectories_honest_scoring_and_autopsy(tmp_path: Path) -> None:
    """Multi-repeat runs vary solver RNG cleanly, aggregate metrics across all repeats, and render all repeats in autopsy."""

    class _StochasticChoiceEnv:
        def reset(self, seed: int) -> Observation:
            self._seed = seed
            self._step = 0
            self._picks: list[str] = []
            return Observation(
                text=f"seed={seed}",
                menu=tuple(Choice(id=f"a{i}", text=f"Act {i}") for i in range(8)),
            )

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            self._picks.append(choice)
            self._step += 1
            done = self._step >= 12
            score_val = 1.0 if (self._picks[0] in ("a0", "a1", "a2", "a3")) else 0.0
            return (
                Observation(text=f"s={self._step}", menu=() if done else tuple(Choice(id=f"a{i}", text=f"Act {i}") for i in range(8))),
                Outcome(done=done, success=(score_val >= 1.0) if done else None, reward=score_val if done else None),
            )

    def _summary(cases, _answers, recs):
        vals = [float((recs[c.id].output or {}).get("score", 0.0)) for c in cases if c.id in recs]
        return {"mean_score": sum(vals) / len(vals) if vals else 0.0}

    bench = episode.episode_benchmark(
        "rep_ep",
        area="Test",
        make_env=_StochasticChoiceEnv,
        mission="Test repeats",
        scale=br.Scale(pass_value=1.0),
        dev=(10, 11, 12, 13),
        heldout=(99,),
        max_ticks=12,
        summary=_summary,
    )
    br.ingest(bench, tmp_path)
    out = tmp_path / "run_rep"
    br.run_portfolio([br.Selection(bench, tmp_path / "rep_ep", out, split="dev", repeats=4)], episode.uninformed_episode_solver(), workers=2, sim_workers=0)

    all_recs = br.benchmark.all_records(out)
    assert len(all_recs) == 16
    # Repeat 0..3 for the same case must NOT all pick the exact same random trajectory!
    by_case: dict[str, list[list[str]]] = {}
    for rec in all_recs:
        by_case.setdefault(rec.case, []).append([step["choice"] for step in rec.output["trace"]])
    assert any(len({tuple(t) for t in traces}) >= 3 for traces in by_case.values())

    # Scored metric mean AND upstream summary across all repeats equal pass@1 exactly (not just last repeat!).
    sc = br.judged(bench, tmp_path / "rep_ep", out)
    assert sc.repeats == 4
    assert sc.ended[Status.ANSWERED] == 16
    assert sc.unmeasured == 0
    assert sc.metrics["score"].mean == pytest.approx(sc.pass_at_k[1])
    assert sc.upstream["mean_score"] == pytest.approx(sc.metrics["score"].mean)

    # Portfolio summary & report distinguish unique cases from total multi-repeat attempts.
    row = br.score.PortfolioRow(area="Test", benchmark="rep_ep", metric="score", scored=sc)
    ps = br.score.portfolio_summary([row])
    assert ps["cases"] == 4 and ps["attempts"] == 16 and ps["answered"] == 16
    rep_md = br.score.portfolio_report([row])
    assert "4×4" in rep_md and "4 cases (16 attempts)" in rep_md

    # Autopsy renders every repeat + episode_summary + bounded trace_preview with explicit omitted_steps.
    aut = br.benchmark.autopsy(bench, tmp_path / "rep_ep", out, "seed-10")
    assert "repeats: 4 attempt(s)" in aut
    assert "=== repeat 0 ===" in aut and "=== repeat 3 ===" in aut
    assert "episode_summary:" in aut
    assert "trace_preview" in aut and '"omitted_steps": 6' in aut


def test_cli_run_exits_nonzero_on_unmeasured_unless_waived(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI `run` exits non-zero (code 2) when unmeasured trials exist unless `--allow-incomplete` is passed."""
    from benchrunner.sets.planted import planted

    flaky_bench = br.closed.benchmark("flaky_cli", lambda _r: planted(cases=6, seed=11), area="Test")
    monkeypatch.setitem(br.BENCHMARKS, "flaky_cli", flaky_bench)
    br.ingest(flaky_bench, tmp_path)

    # Create a tiny solver module that returns Truncated on case 0 and answers the rest.
    mod_file = tmp_path / "flaky_solver_mod.py"
    mod_file.write_text(
        "import benchrunner as br\n"
        "def make_solver():\n"
        "    seen = [0]\n"
        "    def _s(case, _root):\n"
        "        seen[0] += 1\n"
        "        if seen[0] == 1:\n"
        "            raise br.Truncated('wall limit')\n"
        "        return br.SolveResult(output={'probs': [[1.0/len(q['options'])]*len(q['options']) for q in case.payload['questions']], 'declined': []})\n"
        "    return br.FunctionSolver(name='flaky', closed_fn=_s)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    cli = CliRunner()

    r_fail = cli.invoke(
        app,
        [
            "run",
            "flaky_cli",
            "--solver",
            "flaky_solver_mod:make_solver",
            "--split",
            "dev",
            "--limit",
            "2",
            "--workers",
            "1",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--tag",
            "strict",
        ],
    )
    assert r_fail.exit_code == 2, r_fail.output
    assert "incomplete run: 1 unmeasured trial(s)" in r_fail.output and "1 x " in r_fail.output and "wall limit" in r_fail.output

    r_waived = cli.invoke(
        app,
        [
            "run",
            "flaky_cli",
            "--solver",
            "flaky_solver_mod:make_solver",
            "--split",
            "dev",
            "--limit",
            "2",
            "--workers",
            "1",
            "--allow-incomplete",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--tag",
            "waived",
        ],
    )
    assert r_waived.exit_code == 0, r_waived.output

    # `run-agent` also exits 2 when the agent leaves trials unanswered unless `--allow-incomplete` is passed.
    r_agent_fail = cli.invoke(
        app,
        [
            "run-agent",
            "flaky_cli",
            "--cmd",
            "true",
            "--split",
            "dev",
            "--limit",
            "2",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--tag",
            "agent_strict",
        ],
    )
    assert r_agent_fail.exit_code == 2, r_agent_fail.output

    r_agent_waived = cli.invoke(
        app,
        [
            "run-agent",
            "flaky_cli",
            "--cmd",
            "true",
            "--split",
            "dev",
            "--limit",
            "2",
            "--allow-incomplete",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--tag",
            "agent_waived",
        ],
    )
    assert r_agent_waived.exit_code == 0, r_agent_waived.output


def test_simpool_elastic_reclamation_and_lpt_external_weighting(tmp_path: Path) -> None:
    """Drained worker groups yield idle workers to busy groups via `set_group_caps`; external episodes sort first in LPT."""
    # Tiny real external subprocess worker using BenchRunner's prefixed IPC protocol.
    worker_py = tmp_path / "tiny_ext_worker.py"
    worker_py.write_text(
        "import json, sys\n"
        "PREFIX = '\\x02BRIPC '\n"
        "for raw in sys.stdin:\n"
        "    req = json.loads(raw)\n"
        "    op = req['op']\n"
        "    if op == 'shutdown':\n"
        "        break\n"
        "    if op in ('open', 'reset'):\n"
        "        rep = {'ok': True, 'obs': {'text': 'hi', 'menu': [{'id': 'go', 'text': 'go'}], 'question': 'q', 'data': {}}}\n"
        "    elif op == 'step':\n"
        "        rep = {'ok': True, 'obs': {'text': 'done', 'menu': [], 'question': 'q', 'data': {}}, 'outcome': {'done': True, 'success': True, 'reward': 1.0, 'progress': 1.0, 'note': ''}}\n"
        "    elif op == 'metrics':\n"
        "        rep = {'ok': True, 'metrics': {'ok': 1.0}}\n"
        "    else:\n"
        "        rep = {'ok': True}\n"
        "    sys.stdout.write(PREFIX + json.dumps(rep) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    ext_spec = pool.EnvSpec(external_cmd=(sys.executable, str(worker_py)), worker_group="ext_heavy")
    def_spec = pool.resolve_env_spec(br.BENCHMARKS["dm_control"])
    assert def_spec is not None and def_spec.worker_group == "default"

    with pool.SimPool(2, group_caps={"default": 1, "ext_heavy": 1}) as sim_pool:
        p_def = pool.ProcessEnv(sim_pool, def_spec, tmp_path, name="dm_control")
        p_ext1 = pool.ProcessEnv(sim_pool, ext_spec, tmp_path, name="ext1")
        p_def.reset(5)
        p_ext1.reset(0)
        assert sim_pool.active_workers == 2
        default_pid = next(s.proc.pid for s in sim_pool._slots if s.worker_group == "default")
        assert default_pid is not None

        # Drain the default group completely and shift full budget to ext_heavy.
        p_def.close()
        sim_pool.set_group_caps({"default": 0, "ext_heavy": 2})

        # Opening a 2nd concurrent ext_heavy session must evict & reap the idle default worker and stay at max_workers=2.
        p_ext2 = pool.ProcessEnv(sim_pool, ext_spec, tmp_path, name="ext2")
        p_ext2.reset(1)
        assert sim_pool.active_workers == 2
        assert all(s.worker_group == "ext_heavy" for s in sim_pool._slots)
        assert all(s.active_sessions == 1 for s in sim_pool._slots)
        with pytest.raises(ProcessLookupError):
            os.kill(default_pid, 0)
        p_ext1.close()
        p_ext2.close()

    # LPT weighting ranks whole sealed trials and external-venv robotics episodes ahead of fast in-venv episodes.
    assert pool.estimated_trial_weight(br.BENCHMARKS["rtb"]) > pool.estimated_trial_weight(br.BENCHMARKS["dm_control"])
    assert pool.estimated_trial_weight(br.BENCHMARKS["libero"]) > pool.estimated_trial_weight(br.BENCHMARKS["dm_control"])


def test_robotics_continuous_vectors_zero_free_lunch_and_solvability() -> None:
    """Verify continuous `vec:[...]` control, strict invalid-vector refusal, zero-free-lunch `hold`, and Observation-only solvability."""
    # 1. FetchReach-v4: `hold` fails (0.0) while Observation-only `reach_goal` solves it (1.0)!
    gr_env = br.BENCHMARKS["gym_robotics"].make_env()
    assert gr_env is not None
    try:
        obs0 = gr_env.reset(0)  # FetchReach-v4
        assert obs0.data["env_id"] == "FetchReach-v4"
        # Invalid continuous vectors MUST fail loudly with ValueError.
        for bad in ("vec:[0.0, 0.0]", "vec:[NaN, 0, 0, 0]", "vec:[9.5, 0, 0, 0]", "vec:[true, 0, 0, 0]", "vec:[1, 2"):
            with pytest.raises(ValueError):
                gr_env.step(bad)
        res_hold = episode.run_policy(gr_env, 0, br.BENCHMARKS["gym_robotics"].baselines["hold"].policy_fn, max_ticks=50)
        res_solve = episode.run_policy(gr_env, 0, br.BENCHMARKS["gym_robotics"].baselines["reach_goal"].policy_fn, max_ticks=50)
        assert res_hold["score"] == pytest.approx(0.0)
        assert res_solve["score"] == pytest.approx(1.0)
    finally:
        gr_env.close()

    # Fresh subprocess import of GymRoboticsEnv must emit zero Farama notification banner noise on stdout/stderr.
    clean_proc = subprocess.run(
        [sys.executable, "-c", "from benchrunner.envs.gym_robotics import GymRoboticsEnv; e = GymRoboticsEnv(); e.reset(0); e.close()"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert clean_proc.stdout == "" and clean_proc.stderr == "", (clean_proc.stdout, clean_proc.stderr)

    # 2. Meta-World reach-v3 (seed 40): `hold` fails (0.0) while Observation-only `toward_goal` solves it (1.0)!
    mw_env = br.BENCHMARKS["metaworld"].make_env()
    assert mw_env is not None
    try:
        obs0 = mw_env.reset(40)  # reach-v3
        assert obs0.data["task"] == "reach-v3"
        with pytest.raises(ValueError):
            mw_env.step("vec:[0.0, 0.0, 0.0]")
        res_hold = episode.run_policy(mw_env, 40, br.BENCHMARKS["metaworld"].baselines["hold"].policy_fn, max_ticks=100)
        res_solve = episode.run_policy(mw_env, 40, br.BENCHMARKS["metaworld"].baselines["toward_goal"].policy_fn, max_ticks=100)
        assert res_hold["score"] == pytest.approx(0.0)
        assert res_solve["score"] == pytest.approx(1.0)
    finally:
        mw_env.close()

    # 3. DeepMind Control Suite: valid continuous vec accepted; invalid vec rejected; finite score in [0, 1].
    dmc_env = br.BENCHMARKS["dm_control"].make_env()
    assert dmc_env is not None
    try:
        obs0 = dmc_env.reset(7)  # cheetah/run (6-DoF)
        assert obs0.data["domain"] == "cheetah" and obs0.data["action_dim"] == 6
        with pytest.raises(ValueError):
            dmc_env.step("vec:[0.0]")
        obs1, out1 = dmc_env.step("vec:[0.5, -0.5, 0.25, -0.25, 0.1, -0.1]")
        assert obs1.data["tick"] == 1 and not out1.done
    finally:
        dmc_env.close()


def test_external_worker_crash_recovery_and_clean_process_group_reap() -> None:
    """Killing an external SimPool worker raises Unavailable, prunes the dead slot, and spawns a fresh worker on retry."""
    libero = br.BENCHMARKS["libero"]
    try:
        libero.check_ready()
    except br.Misconfigured:
        pytest.skip("LIBERO runtime not installed locally")

    with pool.SimPool(2) as sim_pool:
        env1 = sim_pool.open_env(libero, Path.cwd())
        assert env1 is not None
        obs = env1.reset(0)
        assert obs.menu
        assert sim_pool.active_workers == 1
        slot = sim_pool._slots[0]
        killed_pid = slot.proc.pid
        # Force-kill the worker process group mid-episode to simulate OOM / native segfault.
        os.killpg(killed_pid, signal.SIGKILL)
        with pytest.raises(Unavailable):
            env1.step("hold")
        env1.close()
        assert not slot.alive

        # Next episode must prune the dead slot and spawn a fresh replacement worker cleanly!
        env2 = sim_pool.open_env(libero, Path.cwd())
        assert env2 is not None
        obs2 = env2.reset(0)
        assert obs2.menu
        assert sim_pool.active_workers == 1
        new_pid = sim_pool._slots[0].proc.pid
        assert new_pid != killed_pid
        env2.close()
    # After exiting SimPool, replacement worker process must also be completely reaped.
    assert sim_pool.phase is pool.PoolPhase.CLOSED
    with pytest.raises(ProcessLookupError):
        os.kill(new_pid, 0)


def test_robotics_portfolio_parallel_parity_custom_trials_and_http_server(tmp_path: Path) -> None:
    """Full E2E test of `@robotics:smoke`, custom trial specs, SimPool parity, and concurrent HTTP `BenchServer`."""
    # Determine which stepped simulators are ready locally (always >= 3 in-venv MuJoCo). RTB plays whole trials itself, in real time.
    ready_names: list[str] = []
    for name in br.SUITES["robotics"][1:]:
        bench = br.BENCHMARKS[name]
        try:
            if bench.check_ready is not None:
                bench.check_ready()
            ready_names.append(name)
        except br.Misconfigured:
            continue
    assert {"metaworld", "gym_robotics", "dm_control"}.issubset(set(ready_names))

    for name in ready_names:
        br.ingest(br.BENCHMARKS[name], tmp_path)

    # 1. Parallel portfolio run with SimPool vs in-process parity on a fast custom multi-benchmark slice.
    custom_spec = "metaworld:reach-v3-s40+push-v3-s38,gym_robotics:FetchReach-v4-s0+AdroitHandDoor-v1-s4,dm_control:cartpole-swingup-s5+cheetah-run-s7"
    if "libero" in ready_names:
        custom_spec += ",libero:libero_spatial-00-i0+libero_goal-00-i0"

    parsed = br.resolve_specs(custom_spec, br.BENCHMARKS, br.SUITES)
    sels_pooled = [
        br.Selection(item.benchmark, tmp_path / item.benchmark.name, tmp_path / "pooled" / item.benchmark.name, split=None, ids=item.ids)
        for item in parsed
    ]
    sels_serial = [
        br.Selection(item.benchmark, tmp_path / item.benchmark.name, tmp_path / "serial" / item.benchmark.name, split=None, ids=item.ids)
        for item in parsed
    ]

    br.run_portfolio(sels_pooled, episode.uninformed_episode_solver(), workers=8, sim_workers=4)
    br.run_portfolio(sels_serial, episode.uninformed_episode_solver(), workers=1, sim_workers=0)

    for sp, ss in zip(sels_pooled, sels_serial, strict=True):
        scp = br.judged(sp.benchmark, sp.directory, sp.out)
        scs = br.judged(ss.benchmark, ss.directory, ss.out)
        assert scp.complete and scs.complete
        assert scp.unmeasured == 0 and scs.unmeasured == 0
        assert scp.values.keys() == scs.values.keys()
        for cid in scp.values:
            assert scp.values[cid][sp.benchmark.metric] == pytest.approx(scs.values[cid][ss.benchmark.metric], abs=1e-6)

    # 2. Live concurrent HTTP BenchServer driving both menu actions and continuous `vec:[...]` across benchmarks!
    http_sels = [
        br.Selection(item.benchmark, tmp_path / item.benchmark.name, tmp_path / "http_out" / item.benchmark.name, split=None, ids=item.ids[:1])
        for item in parsed
    ]
    with br.BenchServer(http_sels, sample_count=1) as srv:
        def _drive_bench(bname: str) -> None:
            with br.BenchClient(srv.benchmark_url(bname), max_connections=16) as client:
                trials = client.trials()
                assert len(trials) == 1
                env = client.open_episode(trials[0]["id"], sample=False)
                obs = env.reset()
                dim = int(obs.data["action_dim"])
                # First step sends a valid continuous zero vector over HTTP; second sends a menu choice; then finish.
                zero_vec = "vec:[" + ", ".join(["0.0"] * dim) + "]"
                obs, out = env.step(zero_vec)
                if not out.done and obs.menu:
                    env.step(obs.menu[0].id)
                env.finish(usage=br.Usage(requests=2))

        with ThreadPoolExecutor(max_workers=len(http_sels)) as ex:
            futs = [ex.submit(_drive_bench, s.benchmark.name) for s in http_sels]
            for fut in futs:
                fut.result()
        assert srv.is_complete()

    for sel in http_sels:
        sc = br.judged(sel.benchmark, sel.directory, sel.out)
        assert sc.complete and sc.cases == 1 and sc.unmeasured == 0

    # 3. Neutral diagnostics (`diagnose_benchmark` + parallel CLI `diagnose`) verify zero hygiene issues & exact order!
    cli = CliRunner()
    diag_res = cli.invoke(
        app,
        [
            "diagnose",
            ",".join(ready_names),
            "--format",
            "json",
            "--episode-limit",
            "2",
            "--workers",
            "6",
            "--data",
            str(tmp_path),
        ],
    )
    assert diag_res.exit_code == 0, diag_res.output
    profiles = json.loads(diag_res.output)
    assert [p["benchmark"] for p in profiles] == ready_names
    for prof in profiles:
        assert prof["ingested"]
        assert prof["group_overlap"] == 0 and prof["content_overlap"] == 0
        assert prof["payload_hygiene_issues"] == []
        assert prof["upstream_pinned"]
        assert all(not b["error"] for b in prof["baselines"]), prof["baselines"]


def test_gym_robotics_concurrent_first_resets_keep_process_streams_and_all_succeed() -> None:
    """Trial threads racing their first `reset` must neither hijack `sys.stdout`/`sys.stderr` nor fail on lazy imports.

    Runs in a fresh interpreter because both races only exist before the first import completes.
    Regression: `benchrunner verify @episode` used to exit 0 printing nothing at all.
    """
    pytest.importorskip("gymnasium_robotics")
    pytest.importorskip("mujoco")
    script = """
import sys, threading
from benchrunner.envs.gym_robotics import GymRoboticsEnv

out, err = sys.stdout, sys.stderr
n = 16
barrier = threading.Barrier(n)
errors = []

def work(seed):
    env = GymRoboticsEnv()
    try:
        barrier.wait(timeout=120)
        env.reset(seed)
    except Exception as exc:
        errors.append(repr(exc))
    finally:
        env.close()

threads = [threading.Thread(target=work, args=(seed,)) for seed in range(n)]
for t in threads:
    t.start()
for t in threads:
    t.join()
intact = sys.stdout is out and sys.stderr is err
sys.stdout, sys.stderr = out, err
print("streams_intact=%s errors=%r" % (intact, errors))
"""
    # Each race fired in well under half of fresh interpreters before the fix; three attempts make a miss unlikely.
    for _ in range(3):
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().splitlines()[-1] == "streams_intact=True errors=[]", done.stdout[-2000:]


def test_metaworld_concurrent_resets_build_the_same_tasks_as_serial_ones() -> None:
    """Meta-World draws a task's goals from numpy's global generator, so unguarded parallel builds corrupt each other.

    Regression: `benchrunner verify metaworld` failed about every other run with upstream's own
    "Only generated 49 unique goals, not 50"; when that assertion did not fire the goals were silently different.
    """
    pytest.importorskip("metaworld")
    pytest.importorskip("mujoco")
    from benchrunner.envs.metaworld import MetaWorldEnv

    def first_observation(seed: int) -> dict:
        env = MetaWorldEnv()
        try:
            return env.reset(seed).data
        finally:
            env.close()

    seeds = list(range(40, 52))
    serial = [first_observation(seed) for seed in seeds]
    for _ in range(3):
        with ThreadPoolExecutor(max_workers=len(seeds)) as ex:
            assert list(ex.map(first_observation, seeds)) == serial
