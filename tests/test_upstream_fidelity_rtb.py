"""RTB standard suite. Replay sealed verdicts offline, and drive the launcher against a stand-in for `rtb play`."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_fleet import Fleet

import benchrunner as br
from benchrunner import episode
from benchrunner.envs import rtb

BENCH = br.BENCHMARKS["rtb"]
FIXTURE = Path(__file__).parent / "fixtures" / "upstream_fidelity" / "rtb.jsonl"
HEADER, *PROBES = map(json.loads, FIXTURE.read_text().splitlines())

# What the launcher relies on: `rtb play` hears of trials, says when each fits, plays it once told to, and tells its record.
# Its behavior here follows the solver's image name, so every test says in one word what RTB is to do. It holds 4 trials.
STAND_IN = textwrap.dedent("""
    import json, os, queue, sys, threading, time
    from pathlib import Path
    assert sys.argv[1:] == ["play"]
    here, heard = Path(__file__).parents[1], queue.SimpleQueue()
    print("stand-in", flush=True, file=sys.stderr)

    def say(id_, **word):
        print(json.dumps({"id": id_, **word}), flush=True)

    def listen():
        for line in sys.stdin:
            heard.put(json.loads(line))
        heard.put(None)

    threading.Thread(target=listen, daemon=True).start()
    waiting, offered, playing = {}, {}, {}  # by trial: its folder and bench, and when it ends
    while True:
        try:
            word = heard.get(timeout=0.02)
        except queue.Empty:
            word = {"id": None}
        if word is None:
            (here.parent / f"input-ended-{os.getpid()}").touch()
            break
        id_ = word["id"]
        if "bench" in word:
            does = word["bench"]["solver"].get("image", "still")
            if does == "crashes":
                sys.exit("rtb: a bug of its own")
            if does == "unfit":
                say(id_, never="this machine has no camera")
            else:
                waiting[id_] = (Path(word["folder"]), word["bench"], does)
        elif "go" in word:
            folder, bench, does = offered.pop(id_)
            (entry,) = bench["trials"]
            folder.mkdir(parents=True)
            (folder / "bench.json").write_text(json.dumps(bench))
            (folder / "env.json").write_text(json.dumps(dict(os.environ)))
            with (here.parent / "played").open("a") as log:
                print(Path(entry["case"]).stem, *entry["seeds"], len(playing) + 1, file=log)
            playing[id_] = (folder, does, time.time() + (300 if does == "hangs" else 0.1))
        elif "stop" in word:
            waiting.pop(id_, None), offered.pop(id_, None)
            if id_ in playing:
                playing[id_] = (*playing[id_][:2], 0)
        for id_, (folder, does, ends) in list(playing.items()):
            if ends > time.time():
                continue
            del playing[id_]
            if does == "refused":
                say(id_, refused="rate_limit: 429")
            void = {"void": "camera_late", "spent": "upstream_quota_exhausted"}.get(does) or ("" if ends else "stopped")
            lost = does == "still"
            result = {"status": "ok", "score": {"value": 0.0 if lost else 0.95, "progress": 1.0 - lost}, "success": not lost,
                      "sides": {"a": {"cost": {"usd": 0.2}}, "b": {}}, "sim_time_s": 90.0, "time_to_success_s": None if lost else 80.0}
            for side in result["sides"].values():
                side["safety"] = {"factor": 1.0, "disqualified_by": None}
            result["score"]["safety_factor"] = 1.0
            say(id_, ended={"valid": not void, "problems": [f"the run is void: {void}"] * bool(void), "solver_version": does,
                            "result": result | ({"void": {"failure": void}} if void else {}) if ends else None,
                            "sides": {"a": {}, "b": {"upstream": {"kind": "rate_limit"}} if does == "refused" else {}}})
        while waiting and len(offered) + len(playing) < 4:
            id_, trial = waiting.popitem()
            offered[id_] = trial
            say(id_, fits=True)
""")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "rtb-checkout"
    (root / "rtb").mkdir(parents=True)
    (root / "suites" / "standard").mkdir(parents=True)
    (root / "rtb" / "__init__.py").touch()
    (root / "rtb" / "__main__.py").write_text(STAND_IN)
    tasks = [asdict(t) for t in rtb.TASKS]
    (root / "suites" / "standard" / "manifest.json").write_text(json.dumps({"tasks": tasks}))
    (root / "README.md").write_text("docs")
    (root / ".gitignore").write_text("__pycache__/\n")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "pin"], check=True)
    monkeypatch.setattr(
        rtb, "COMMIT", subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    )
    monkeypatch.setenv("RTB_REPO", str(root))
    monkeypatch.setenv("RTB_PYTHON", sys.executable)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(rtb._Player, "playing", {})
    return root


def until(true, seconds: float = 20.0) -> bool:
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.05)
    return bool(true())


def play(choice: str, seed: int = 0):
    trial = episode.Trial(rtb.MAKE_ENV(), seed, 1)
    trial.reset(seed)
    trial.step(choice)
    return trial.snapshot_output()


def test_rtb_catalog_and_sealed_verdicts(tmp_path, monkeypatch):
    monkeypatch.delenv("RTB_REPO", raising=False)
    assert HEADER["evidence"] == "executed"
    assert (HEADER["upstream_commit"], HEADER["scorer_symbol"]) == (rtb.COMMIT, BENCH.upstream.scorer_symbol)
    assert BENCH.upstream.commit == rtb.COMMIT and BENCH.upstream.dataset_revision == f"standard:{rtb.COMMIT}"
    assert len(rtb.TASKS) == 40 and len(rtb.DOMAINS) == 7 and BENCH.max_ticks == 1
    cases = {c.payload["seed"]: c for c, _ in BENCH.read(tmp_path)}
    assert len(cases) == 80
    for seed, case in cases.items():
        assert (case.id, case.split) == (f"{rtb.TASKS[seed % 40].id}-s{seed // 40}", ("dev", "heldout")[seed // 40])
    for row in PROBES:
        metrics = rtb.metrics_of(row["result"])
        output = {"score": metrics["score"], "success": bool(metrics["success"]), "upstream": metrics}
        grades = BENCH.grade(cases[0], output, {})
        assert (grades["score"], grades["success"]) == (row["score"], row["success"]), row["id"]
        assert grades["disqualified"] == row["disqualified"], row["id"]
    assert any(row["success"] for row in PROBES) and any("sides" in row["result"] for row in PROBES)
    assert any(row["disqualified"] and row["score"] == 0 for row in PROBES)


def test_the_solver_can_only_enter_through_its_own_container():
    """RTB's in-process plant hands out positions no robot could measure. Nothing in the package may build one."""
    root = Path(br.__file__).parent
    assert not [p for p in root.rglob("*.py") if "direct_dev" in p.read_text() or "MujocoPlant" in p.read_text()]


def test_rtb_refuses_changed_code_and_stale_cases(tmp_path, checkout):
    data = tmp_path / "data"
    br.ingest(BENCH, data)
    prior = br.dataset.snapshot(data / "rtb")
    with br.dataset.using_data_dir(data):
        BENCH.check_ready()
    (checkout / "README.md").write_text("other docs do not matter")
    rtb.check_ready()
    stale = list(BENCH.read(tmp_path))
    stale[0] = (replace(stale[0][0], id="v1-01-desk-thin-knife-align-s0"), stale[0][1])
    br.dataset.write(tmp_path / "old" / "rtb", "rtb", stale)
    with br.dataset.using_data_dir(tmp_path / "old"), pytest.raises(br.Misconfigured, match="Stale RTB cases"):
        BENCH.check_ready()
    added = checkout / "rtb" / "extra.py"
    added.touch()
    with pytest.raises(br.Misconfigured, match="differs from the pin"):
        br.ingest(BENCH, data)
    added.unlink()
    (checkout / "rtb" / "__main__.py").write_text("pass")
    with pytest.raises(br.Misconfigured, match="differs from the pin"):
        play("still")
    assert br.dataset.snapshot(data / "rtb") == prior


def records(home: Path) -> Path:
    return home / ".cache" / "benchrunner"


def test_a_trial_is_played_by_rtb_and_read_from_its_record(tmp_path, checkout):
    lost = play("still", seed=40 + 12)
    assert (lost["score"], lost["success"]) == (0.0, False)
    bench = json.loads((records(tmp_path / "home") / lost["upstream"]["record"] / "bench.json").read_text())
    assert bench["trials"] == [{"case": str(checkout / "suites/standard/cases/task-13-office-blind-lidar-mail.yaml"), "seeds": [1]}]
    assert bench["solver"] == rtb.STILL
    won = play('{"image": "refused"}')
    assert (won["score"], won["success"], won["upstream"]["cost_usd"]) == (0.95, True, 0.2)
    assert (won["upstream"]["model_refused"], lost["upstream"]["model_refused"]) == (1.0, 0.0), "whose model's provider refused calls"
    for does, why, raised in (("void", "camera_late", br.Unavailable), ("spent", "quota", br.Misconfigured),
                              ("unfit", "no camera", br.Unavailable), ("crashes", "a bug of its own", br.Unavailable)):
        with pytest.raises(raised, match=why) as failed:
            play(json.dumps({"image": does}))
        assert (failed.value.usage.cost_usd if failed.value.usage else 0) == (0.2 if does in ("void", "spent") else 0)


def test_only_the_operator_can_give_a_container_credentials(tmp_path, checkout, monkeypatch):
    monkeypatch.setenv("MODEL_KEY", "a-long-enough-secret")
    monkeypatch.setenv("OTHER_KEY", "never-to-be-seen")
    spec = {"image": "wins", "secrets": ["MODEL_KEY"], "reach": ["host:7310"]}
    for wrong in ("", "hold", "[]", '{"command": ["true"]}', json.dumps(spec), '{"image": "wins", "mount": "/"}'):
        with pytest.raises(br.InvalidOutput):
            play(wrong)
    file = tmp_path / "solver.yaml"
    file.write_text(json.dumps(spec))
    solver = rtb.Container(str(file))
    monkeypatch.setattr(rtb.Container, "configuration_for", lambda *_: {"image": "sha256:0"})
    data = tmp_path / "data"
    br.ingest(BENCH, data)
    case = br.dataset.cases(data / "rtb", split="dev")[0]
    out = BENCH.work_for(solver, data_root=data)(case)
    assert out.output["success"] and out.usage.cost_usd == 0.2
    record = records(tmp_path / "home") / out.output["upstream"]["record"]
    env = json.loads((record / "env.json").read_text())
    assert env["MODEL_KEY"] == "a-long-enough-secret" and "OTHER_KEY" not in env
    assert "a-long-enough-secret" not in (record / "bench.json").read_text() + json.dumps(out.output)
    file.write_text(json.dumps(spec | {"mount": "/"}))
    with pytest.raises(br.Misconfigured, match="not sealed"):
        rtb.Container(str(file))
    with pytest.raises(br.Misconfigured, match="cannot be read"):
        rtb.Container(str(tmp_path / "none.yaml"))


def test_rtb_hears_that_benchrunner_was_killed_outright(tmp_path, checkout):
    code = "import sys; from benchrunner import episode; from benchrunner.envs import rtb; rtb.COMMIT = sys.argv[1]; "
    code += "trial = episode.Trial(rtb.MAKE_ENV(), 0, 1); trial.reset(0); trial.step(sys.argv[2])"
    ours = subprocess.Popen([sys.executable, "-c", code, rtb.COMMIT, '{"image": "hangs"}'])
    assert until((tmp_path / "played").exists)
    ours.kill()
    assert until(lambda: list(tmp_path.glob("input-ended-*")))


@pytest.mark.parametrize(("workers", "sig", "raised"), [(None, signal.SIGINT, KeyboardInterrupt), (3, signal.SIGHUP, br.engine.Stopped)])
def test_rtb_has_the_whole_suite_and_says_how_much_of_it_goes_at_once(tmp_path, checkout, monkeypatch, workers, sig, raised):
    """It holds 4 trials here, unless the operator sets a lower limit. A stop lets those end, and the same run then goes on."""
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setattr(rtb.Container, "configuration_for", lambda *_: {"image": "sha256:0"})
    br.ingest(BENCH, data)
    (tmp_path / "solver.yaml").write_text('{"image": "wins"}')
    seen: list[br.Record] = []
    began = time.monotonic()

    def stop_soon(_bench, record):
        seen.append(record)
        if len(seen) == 9:
            os.kill(os.getpid(), sig)

    def run():
        selection = br.Selection(BENCH, data / "rtb", Path("out"), split=None)
        return br.run_portfolio([selection], rtb.Container(str(tmp_path / "solver.yaml")), workers=workers, on_record=stop_soon)

    with pytest.raises(raised):
        run()
    kept = br.runner.finished_attempts(tmp_path / "out" / "records.jsonl")
    played = [line.split() for line in (tmp_path / "played").read_text().splitlines()]
    assert 9 <= len(kept) == len(played) <= 24 and max(int(n) for *_, n in played) == (workers or 4)
    assert run()["rtb"].complete
    assert sum(record.seconds for record in seen) < 8 * (time.monotonic() - began), "a trial's wait for room is no part of it"
    played = [line.split()[:2] for line in (tmp_path / "played").read_text().splitlines()]
    assert len(played) == 80 == len(set(map(tuple, played)))
    assert len(list((tmp_path / "out" / "trials").glob("*/bench.json"))) == 80


@pytest.mark.slow
def test_machines_share_the_suite_and_each_trial_is_played_once(tmp_path, checkout):
    """Each has RTB in a place of its own. The one that starts the run has none."""
    fleet = Fleet(tmp_path / "fleet", f"from benchrunner.envs import rtb; rtb.COMMIT = '{rtb.COMMIT}'; ", {"RTB_PYTHON": sys.executable}, "rtb")
    for name in ("box", "bay"):
        shutil.copytree(checkout, fleet.root / "homes" / name / f"rtb-{name}")
        with (fleet.root / "homes" / name / ".profile").open("a") as profile:
            print(f"\nexport RTB_REPO=$HOME/rtb-{name}", file=profile)
    del fleet.env["RTB_REPO"]
    said = fleet.cli("run", "rtb", "--solver", "baseline:still", "--split", "all", "--limit", "0", "--tag", "t", "--data", "~/mine",
                     "--on", "box:same", "--on", "bay:same", "--on", "nowhere:same")
    played = [line.split()[:2] for file in fleet.root.glob("homes/*/played") for line in file.read_text().splitlines()]
    assert len(played) == 80 == len(set(map(tuple, played))) and "nowhere left (255)" in said
    assert len(list(fleet.root.glob("runs/benchrunner/t/rtb/trials/*/bench.json"))) == 80 and not fleet.left()


def test_rtb_incomplete_verdicts_are_unmeasured():
    result = PROBES[0]["result"]
    for update in (
        {"void": {"failure": "camera_failed"}},
        {"status": "n/a"},
        {"score": {}},
        {"score": {"value": float("nan"), "progress": 0}},
    ):
        with pytest.raises(br.Unavailable):
            rtb.metrics_of(result | update)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("RTB_REPO"), reason="RTB external runtime not configured")
def test_rtb_sealed_trial_of_a_solver_that_does_nothing_scores_zero():
    rtb.check_ready()
    assert rtb.tasks_of(Path(os.environ["RTB_REPO"]) / "suites" / "standard" / "manifest.json") == rtb.TASKS
    out = play("still", seed=13)  # the rover on the parking lot, the shortest mission without Docker images of its own
    assert (out["score"], out["success"]) == (0.0, False) and out["upstream"]["sim_time_s"] > 1
