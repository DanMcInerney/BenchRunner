"""End-to-end tests for BenchRunner's cheat-proof HTTP server, RemoteEnv client, and standalone CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner.cli import app
from benchrunner.sets.planted import planted


class _TinyEnv:
    """Deterministic 2-step environment for real HTTP server & RemoteEnv E2E tests."""

    def __init__(self) -> None:
        self._seed = 0
        self._step = 0
        self._hits = 0

    def reset(self, seed: int) -> br.Observation:
        self._seed = seed
        self._step = 0
        self._hits = 0
        return br.Observation(
            text=f"Step 0 on seed {seed}. Pick 'good' to score.",
            menu=(br.Choice(id="good", text="Take good action"), br.Choice(id="bad", text="Take bad action")),
            question="Which action?",
            data={"seed": seed, "step": 0},
        )

    def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
        self._step += 1
        if choice == "good":
            self._hits += 1
        done = self._step >= 2
        score = self._hits / 2.0 if done else None
        return (
            br.Observation(
                text=f"Step {self._step} on seed {self._seed}.",
                menu=() if done else (br.Choice(id="good", text="Take good action"), br.Choice(id="bad", text="Take bad action")),
                data={"seed": self._seed, "step": self._step},
            ),
            br.Outcome(done=done, success=(self._hits == 2) if done else None, reward=score, note=f"picked {choice}"),
        )

    def metrics(self) -> dict[str, float]:
        return {"hits": float(self._hits)}


@pytest.mark.slow
def test_http_server_closed_cheat_proof_and_one_shot(tmp_path):
    """Server hides key.jsonl, rejects traversal/JSONL assets, validates widths, and enforces one-shot submissions."""
    img_path = tmp_path / "imgbench" / "patch.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
        b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    img_path.write_bytes(img_bytes)

    def read(_raw: Path):
        for case, ans in planted(cases=20, seed=7):
            yield (
                br.Case(
                    id=case.id,
                    payload={**case.payload, "images": ["imgbench/patch.png"]},
                    group=case.group,
                ),
                ans,
            )

    bench = br.closed.benchmark("imgbench", read, area="Test")
    br.ingest(bench, tmp_path)
    sel = br.Selection(benchmark=bench, directory=tmp_path / "imgbench", out=tmp_path / "out" / "imgbench", split="dev", limit=3)

    with br.BenchServer([sel], sample_count=2) as srv:
        burl = srv.benchmark_url("imgbench")
        with br.BenchClient(burl) as client:
            info = client.info()
            assert info["kind"] == "closed" and info["total_trials"] == 3 and len(info["sample_ids"]) == 2
            assert info["question"] == "" and "max_ticks" not in info
            trials = client.trials()
            eval_ids = {t["id"] for t in trials}
            samples = client.samples()
            assert {s["id"] for s in samples}.isdisjoint(eval_ids)

            # Asset serving works for PNGs, refuses key.jsonl and path traversal.
            first = client.get_trial(trials[0]["id"])
            assert first["payload"]["image_urls"]
            assert client.fetch_asset(first["payload"]["image_urls"][0]) == img_bytes
            with httpx.Client() as raw_http:
                assert raw_http.get(f"{burl}/assets/imgbench/key.jsonl").status_code == 403
                assert raw_http.get(f"{burl}/assets/../etc/passwd").status_code in (403, 404)

                # Invalid probability width rejected with 400.
                bad = raw_http.post(f"{burl}/trials/{trials[0]['id']}/submit", json={"probs": [[1.0]]})
                assert bad.status_code == 400

            # Submit every trial once with valid probabilities and full model provenance.
            for row in trials:
                c = client.get_trial(row["id"])
                probs = [[1.0 / len(q["options"])] * len(q["options"]) for q in c["payload"]["questions"]]
                ack = client.submit_closed(
                    row["id"],
                    probs,
                    usage=br.Usage(requests=1, questions=len(probs), cost_usd=0.001),
                    requested_model="provider/model-a",
                    observed_model="provider/model-a-2026",
                )
                assert ack["ok"] is True

            # Replay submission on finalized trial MUST fail with 409 Conflict (cheat-proof one-shot).
            with httpx.Client() as raw_http:
                dup = raw_http.post(
                    f"{burl}/trials/{trials[0]['id']}/submit",
                    json={"probs": [[1.0 / len(q["options"])] * len(q["options"]) for q in first["payload"]["questions"]]},
                )
                assert dup.status_code == 409
            assert srv.is_complete()

    sc = br.judged(bench, tmp_path / "imgbench", sel.out)
    assert sc.complete and sc.cases == 3
    assert sc.usage.requests == 3 and sc.usage.cost_usd == pytest.approx(0.003)
    recs = br.benchmark.records(sel.out)
    assert all(r.requested_model == "provider/model-a" and r.observed_model == "provider/model-a-2026" and r.case_digest for r in recs.values())


@pytest.mark.slow
def test_http_server_episode_remote_env_and_sample_replay(tmp_path):
    """RemoteEnv drives episodes over HTTP; samples replay freely without records; eval trials are strictly one-shot."""
    bench = br.episode.episode_benchmark("tinyep", area="Sim", make_env=_TinyEnv, mission="Score 1.0", dev=(1, 2, 3, 4, 5), heldout=(10, 11))
    br.ingest(bench, tmp_path)
    sel = br.Selection(benchmark=bench, directory=tmp_path / "tinyep", out=tmp_path / "out" / "tinyep", split="dev", limit=2)

    with br.BenchServer([sel], sample_count=2) as srv:
        burl = srv.benchmark_url("tinyep")
        with br.BenchClient(burl) as client:
            info = client.info()
            sample_id = info["sample_ids"][0]
            # Samples can be replayed multiple times freely without consuming evaluation trials.
            for _ in range(2):
                s_env = client.open_episode(sample_id, sample=True)
                obs = s_env.reset()
                assert obs.menu
                while not s_env.done:
                    obs, out = s_env.step("good")
                    if out.done:
                        break
            assert not br.benchmark.records(sel.out)

            # Play each evaluation trial once with full telemetry (exchanges + model IDs).
            for row in client.trials():
                env = client.open_episode(row["id"], sample=False)
                obs = env.reset()
                while not env.done and obs.menu:
                    obs, out = env.step("good")
                    if out.done:
                        break
                env.finish(
                    usage=br.Usage(requests=2, cost_usd=0.002),
                    exchanges=[{"ask": {"tick": 0}, "reply": {"served": "model-x"}}],
                    requested_model="model-x",
                    observed_model="model-x",
                    meta={"harness": "test-h"},
                )

                # Duplicate finish and replay reset on finalized trial must both fail with 409.
                with pytest.raises(httpx.HTTPStatusError) as fin_exc:
                    env.finish(usage=br.Usage(requests=1))
                assert fin_exc.value.response.status_code == 409
                with pytest.raises(httpx.HTTPStatusError) as exc_info:
                    client.open_episode(row["id"], sample=False).reset()
                assert exc_info.value.response.status_code == 409

    # Exactly ONE record per evaluation episode (zero duplicate lines in records.jsonl!).
    raw_lines = (sel.out / "records.jsonl").read_text().splitlines()
    assert len(raw_lines) == 2
    recs = br.benchmark.records(sel.out)
    assert all(len(r.exchanges) == 1 and r.requested_model == "model-x" and r.observed_model == "model-x" for r in recs.values())
    sc = br.judged(bench, tmp_path / "tinyep", sel.out)
    assert sc.complete and sc.cases == 2
    assert sc.metrics["score"].mean == pytest.approx(1.0)
    assert sc.metrics["hits"].mean == pytest.approx(2.0)
    assert sc.usage.requests == 4 and sc.usage.cost_usd == pytest.approx(0.004)


def test_http_server_episode_error_status_and_invalid_choice(tmp_path):
    """HTTP episode server rejects invalid choices with 400 and preserves non-ANSWERED status on finish()."""

    class _StrictEnv(_TinyEnv):
        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            if choice not in ("good", "bad"):
                raise ValueError(f"illegal action {choice!r}")
            return super().step(choice)

    bench = br.episode.episode_benchmark("strictep", area="Sim", make_env=_StrictEnv, mission="Score", dev=(1, 2, 3), heldout=(4,))
    br.ingest(bench, tmp_path)
    sel = br.Selection(benchmark=bench, directory=tmp_path / "strictep", out=tmp_path / "out" / "strictep", split="dev", limit=2)

    with br.BenchServer([sel], sample_count=1) as srv, br.BenchClient(srv.benchmark_url("strictep")) as client:
        trials = client.trials()
        # Trial 0: invalid choice rejected with 400, then aborted with status=unanswered (never coerced to ANSWERED 0.0).
        env0 = client.open_episode(trials[0]["id"], sample=False)
        env0.reset()
        with pytest.raises(httpx.HTTPStatusError) as bad_choice:
            env0.step("bogus")
        assert bad_choice.value.response.status_code == 400
        env0.finish(status=br.Status.UNANSWERED.value, error="oracle timeout", requested_model="m1", observed_model="m2")

        # Trial 1: finishes cleanly without calling /finish -> flushed once on server stop.
        env1 = client.open_episode(trials[1]["id"], sample=False)
        env1.reset()
        env1.step("good")
        env1.step("good")

    raw_lines = (sel.out / "records.jsonl").read_text().splitlines()
    assert len(raw_lines) == 2
    recs = br.benchmark.records(sel.out)
    r0 = recs[trials[0]["id"]]
    assert r0.status is br.Status.UNANSWERED and r0.output is None and r0.model_downgraded
    r1 = recs[trials[1]["id"]]
    assert r1.status is br.Status.ANSWERED and r1.output["score"] == pytest.approx(1.0)


@pytest.mark.slow
def test_cli_run_and_run_agent_real_subprocess(tmp_path):
    """CLI `run`, `run-agent` (real subprocess against live HTTP server), `score`, and `autopsy` work end-to-end."""
    # Ingest planted into tmp_path so the test is 100% offline and self-contained.
    br.ingest(br.BENCHMARKS["planted"], tmp_path)
    cli = CliRunner()

    # 1. `benchrunner run` with built-in uninformed solver.
    r1 = cli.invoke(app, ["run", "planted", "--solver", "uninformed", "--split", "dev", "--limit", "4", "--data", str(tmp_path), "--out-dir", str(tmp_path / "runs"), "--tag", "u"])
    assert r1.exit_code == 0, r1.output
    assert "planted" in r1.output and "Balanced cross-domain mean skill" in r1.output

    # 2. `benchrunner run-agent` executing a real subprocess client over HTTP.
    agent_script = tmp_path / "fake_agent.py"
    agent_script.write_text(
        "import sys, benchrunner as br\n"
        "url = sys.argv[1]\n"
        "with br.BenchClient(url) as c:\n"
        "    for t in c.trials():\n"
        "        case = c.get_trial(t['id'])\n"
        "        probs = [[1.0/len(q['options'])]*len(q['options']) for q in case['payload']['questions']]\n"
        "        c.submit_closed(t['id'], probs, usage=br.Usage(requests=1))\n"
    )
    r2 = cli.invoke(
        app,
        [
            "run-agent",
            "planted",
            "--cmd",
            f"{sys.executable} {agent_script} {{url}}",
            "--split",
            "dev",
            "--limit",
            "4",
            "--data",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "runs"),
            "--tag",
            "agent",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert "planted" in r2.output

    # 3. `benchrunner score`, `compare`, and `autopsy`.
    r3 = cli.invoke(app, ["score", str(tmp_path / "runs" / "agent"), "--data", str(tmp_path)])
    assert r3.exit_code == 0 and "planted" in r3.output

    r4 = cli.invoke(app, ["compare", str(tmp_path / "runs" / "u" / "planted"), str(tmp_path / "runs" / "agent" / "planted"), "--data", str(tmp_path)])
    assert r4.exit_code == 0 and "no difference shown" in r4.output

    first_id = json.loads((tmp_path / "runs" / "agent" / "planted" / "records.jsonl").read_text().splitlines()[0])["case"]
    r5 = cli.invoke(app, ["autopsy", str(tmp_path / "runs" / "agent" / "planted"), first_id, "--data", str(tmp_path)])
    assert r5.exit_code == 0 and f"case {first_id}" in r5.output


def test_episode_score_tracks_latest_non_none_reward_for_negative_and_non_monotone_scores(tmp_path):
    """Both `episode.run_policy` and `BenchServer` track the latest non-None `outcome.reward` (never `max`), preserving penalties."""

    class _NonMonotoneEnv:
        def __init__(self, rewards: tuple[float | None, ...]) -> None:
            self._rewards = rewards
            self._idx = 0

        def reset(self, seed: int) -> br.Observation:
            self._idx = 0
            return br.Observation(text=f"seed={seed}", menu=(br.Choice(id="go", text="go"),))

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            rew = self._rewards[self._idx]
            self._idx += 1
            done = self._idx >= len(self._rewards)
            return (
                br.Observation(text=f"step={self._idx}", menu=() if done else (br.Choice(id="go", text="go"),)),
                br.Outcome(done=done, success=(rew is not None and rew > 0.0) if done else None, reward=rew),
            )

    # 1. Negative final penalty after an earlier positive reward: 0.8 -> -0.5 => score == -0.5 (NOT 0.8!).
    res_neg = br.episode.run_policy(_NonMonotoneEnv((0.8, -0.5)), 0, lambda _e, _o: "go", max_ticks=5)
    assert res_neg["score"] == pytest.approx(-0.5)

    # 2. Trailing None preserves latest non-None reward (0.9 -> 0.2 -> None => score == 0.2, NOT 0.9!).
    res_drop = br.episode.run_policy(_NonMonotoneEnv((0.9, 0.2, None)), 0, lambda _e, _o: "go", max_ticks=5)
    assert res_drop["score"] == pytest.approx(0.2)

    # 3. Same non-monotone reward sequence through live HTTP `BenchServer` + `RemoteEnv`!
    bench = br.episode.episode_benchmark(
        "penalty_ep",
        area="Sim",
        make_env=lambda: _NonMonotoneEnv((0.8, -0.5)),
        mission="test",
        dev=(1,),
        heldout=(2,),
        scale=br.Scale(floor=-1.0, ceiling=1.0),
    )
    br.ingest(bench, tmp_path)
    sel = br.Selection(benchmark=bench, directory=tmp_path / "penalty_ep", out=tmp_path / "out" / "penalty_ep", split="dev", limit=1)
    with br.BenchServer([sel], sample_count=0) as srv, br.BenchClient(srv.benchmark_url("penalty_ep")) as client:
        for row in client.trials():
            env = client.open_episode(row["id"], sample=False)
            obs = env.reset()
            while not env.done and obs.menu:
                obs, out = env.step("go")
                if out.done:
                    break
            env.finish()
    sc = br.judged(bench, tmp_path / "penalty_ep", sel.out)
    assert sc.metrics["score"].mean == pytest.approx(-0.5)


def test_server_exposes_episode_seed_merges_confidences_and_score_annotates_cache_hits(tmp_path: Path):
    """`BenchServer` exposes episode seeds on `/trials`, merges `meta.confidences` into `output.trace`, and `score.report` annotates cache hits."""
    from benchrunner import score as score_mod
    from benchrunner.types import Status, Usage

    class _TwoStepEnv(br.Env):
        name = "two_step"

        def reset(self, seed: int) -> br.Observation:
            self._seed = seed
            return br.Observation(text=f"seed={seed}", menu=(br.Choice(id="go", text="go"),))

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            return br.Observation(text="done", menu=()), br.Outcome(done=True, success=True, reward=1.0, note="ok")

        def metrics(self) -> dict[str, float]:
            return {"score": 1.0}

    bench = br.episode.episode_benchmark(
        "two_step",
        area="Test",
        make_env=_TwoStepEnv,
        mission="Go.",
        dev=(7, 13),
        heldout=(99,),
        max_ticks=5,
        metric="score",
    )
    br.ingest(bench, tmp_path)
    out_dir = tmp_path / "run_two_step"
    sel = br.Selection(bench, tmp_path / "two_step", out_dir, split="dev", limit=2, solver_name="test-client")

    with br.BenchServer([sel]) as srv:
        client = br.BenchClient(srv.benchmark_url("two_step"))
        try:
            trials = client.trials()
            assert {(t["id"], t["seed"]) for t in trials} == {("seed-7", 7), ("seed-13", 13)}
            for t in trials:
                remote = client.open_episode(t["id"])
                remote.reset(t["seed"])
                remote.step("go")
                remote.finish(
                    usage=Usage(requests=0, questions=1, input_tokens=0, cache_hits=1, cost_usd=0.0),
                    meta={"confidences": [0.875]},
                )
        finally:
            client.close()

    recs = {r.case: r for r in br.runner.load_all(br.benchmark.shard_file(out_dir))}
    assert recs["seed-7"].output["trace"][0]["confidence"] == pytest.approx(0.875)
    assert recs["seed-13"].output["trace"][0]["confidence"] == pytest.approx(0.875)

    sc = br.judged(bench, tmp_path / "two_step", out_dir)
    assert sc.ended[Status.ANSWERED] == 2
    rep = score_mod.report({"cached_run": sc}, metric="score", scale=bench.scale)
    assert "2 (2 cached)" in rep
    port_rep = score_mod.portfolio_report([score_mod.PortfolioRow("Test", "two_step", "score", sc, bench.scale)])
    assert "2 (2 cached)" in port_rep and "(2 cached)" in port_rep
