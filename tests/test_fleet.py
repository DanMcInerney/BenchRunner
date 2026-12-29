"""`benchrunner run --on`: one run on several machines, each at the end of an SSH line. SSH is stood in for by a script that
starts the command here, as another machine would: with an environment and a home of its own. No two hold their data in one place."""

from __future__ import annotations

import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path

import pytest

from benchrunner.fleet import Host, _with_files
from benchrunner.parallelism import TrialLimit

SRC = Path(__file__).parents[1] / "src"

SOLVER = textwrap.dedent("""
    import json, os, signal, time
    from pathlib import Path
    from benchrunner.context import current_trial_context
    from benchrunner.types import FunctionSolver, SolveResult, Unavailable

    ME = os.environ.get("MACHINE", "here")

    def make(file):
        does = json.loads(Path(file).read_text())
        mine = does.get(ME, "")
        shared = Path(does["shared"])

        def call(trial):
            # The model's provider takes so many calls at once and refuses any other, which is then made again.
            while most := does.get("provider_takes"):
                for slot in (shared / "calls" / str(n) for n in range(most)):
                    try:
                        slot.touch(exist_ok=False)
                    except FileExistsError:
                        continue
                    time.sleep(does["seconds"])
                    return slot.unlink()
                with (shared / "refusals").open("a") as log:
                    print(time.time(), file=log)
                trial.refused()
                time.sleep(0.2)
            time.sleep(does.get("seconds", 0.02))

        def solve(case, _data):
            trial = current_trial_context().trial_scope
            with (shared / "played").open("a") as log:
                print(ME, case.id, os.environ.get("A_KEY"), os.environ.get("ANOTHER_KEY"), file=log)
            while len({line.split()[0] for line in (shared / "played").read_text().splitlines()}) < does.get("machines", 1):
                time.sleep(0.02)  # so that a quick one does not play them all
            call(trial)
            if mine == "breaks":
                raise Unavailable("no such thing here")
            if mine == "dies":
                os.kill(os.getpid(), signal.SIGKILL)
            if does.get("keeps"):
                trial.folder.mkdir(parents=True)
                (trial.folder / "said").write_text(f"{ME} {case.id}")
            return SolveResult(output={"choices": [0] * len(case.payload["questions"])})

        return FunctionSolver("fleet", closed_fn=solve)
""")
SSH = """#!/bin/bash
while [ "$1" = -o ]; do shift 2; done
name=$1; shift
[ "$name" = nowhere ] && { echo "ssh: no route to nowhere" >&2; exit 255; }
exec env -i {env} PATH="$PATH" HOME="{home}/$name" PYTHONPATH="{path}" MACHINE="$name" bash -c "$*"
"""


class Fleet:
    def __init__(self, root: Path, before: str = "", env: dict[str, str] | None = None, bench: str = "planted"):
        """`before`: what every machine's Python does first."""
        self.root, self.before = root, before
        (root / "bin").mkdir(parents=True)
        (root / "shared" / "calls").mkdir(parents=True)
        (root / "fleet_solver.py").write_text(SOLVER)
        path = f"{SRC}:{root}"
        self.script(root / "bin" / "ssh", SSH.replace("{home}", str(root / "homes")).replace("{path}", path)
                    .replace("{env}", shlex.join(f"{k}={v}" for k, v in (env or {}).items())))
        for checkout, wrong in (("same", ""), ("other", "from benchrunner import fleet; fleet.code = lambda: 'other'; ")):
            code = f"{before}{wrong}from benchrunner.cli import app; app()"
            self.script(root / checkout / ".venv/bin/benchrunner", f'#!/bin/bash\nexec {sys.executable} -c "{code}" "$@"\n')
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("BENCHRUNNER_")} | {
            "PATH": f"{root / 'bin'}:{os.environ['PATH']}", "PYTHONPATH": path, "HOME": str(root / "homes/here"),
            "A_KEY": "given", "ANOTHER_KEY": "kept",
        } | (env or {})
        self.cli("ingest", bench, "--data", "~/mine")
        for name in ("box", "bay"):
            home = root / "homes" / name
            self.script(home / ".profile", f"export BENCHRUNNER_DATA_DIR={home / name}")
            self.cli("ingest", bench, "--data", str(home / name))

    def script(self, file: Path, text: str) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        file.chmod(file.stat().st_mode | stat.S_IXUSR)

    def start(self, *args: str, **env: str) -> subprocess.Popen[str]:
        return subprocess.Popen([sys.executable, "-c", f"{self.before}from benchrunner.cli import app; app()", *args], cwd=self.root, env=self.env | env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def cli(self, *args: str, code: int = 0, **env: str) -> str:
        proc = self.start(*args, **env)
        said, _ = proc.communicate(timeout=60)
        assert proc.returncode == code, said
        return said

    def run_args(self, *on: str, limit: int = 40, **does: object) -> list[str]:
        file = self.root / "does.json"
        file.write_text(json.dumps({"shared": str(self.root / "shared"), **does}))
        return ["run", "planted", "--data", "~/mine", "--solver", "fleet_solver:make", "--solver-arg", f"file={file}", "--split", "dev", "--limit", str(limit),
                "--tag", "t", "--retry-backoff", "0.1", *(word for machine in on for word in ("--on", machine))]

    def played(self) -> list[list[str]]:
        log = self.root / "shared" / "played"
        return [line.split() for line in log.read_text().splitlines()] if log.exists() else []

    def records(self) -> list[dict]:
        return [json.loads(line) for line in (self.root / "runs/benchrunner/t/planted/records.jsonl").read_text().splitlines()]

    def measured(self) -> Counter[str]:
        return Counter(r["case"] for r in self.records() if r["status"] == "answered")

    def left(self) -> list[Path]:
        return [f for f in self.root.glob("homes/*/.cache/benchrunner/joined/*")]


@pytest.fixture
def fleet(tmp_path):
    return Fleet(tmp_path)


def until(true, seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.05)


@pytest.mark.slow
def test_each_trial_is_played_once_on_one_of_the_machines_and_all_it_left_is_here(fleet):
    args = [*fleet.run_args("here", "box:same", "bay:same", keeps=True, machines=3), "--workers", "4", "--pass-env", "A_KEY"]
    fleet.cli(*args)
    played = fleet.played()
    assert len(played) == 40 == len({case for _, case, *_ in played}) and {name for name, *_ in played} == {"here", "box", "bay"}
    assert {(name, *keys) for name, _, *keys in played} == {("here", "given", "kept"), ("box", "given", "None"), ("bay", "given", "None")}
    assert set(fleet.measured().values()) == {1} and len(fleet.records()) == 40
    kept = [file.read_text() for file in fleet.root.glob("runs/benchrunner/t/planted/trials/*/said")]
    assert sorted(kept) == sorted(f"{name} {case}" for name, case, *_ in played) and not fleet.left()
    fleet.cli(*args)
    assert len(fleet.played()) == 40, "nothing is left to play"


@pytest.mark.slow
@pytest.mark.parametrize("box", ["dies", "breaks"])
def test_a_trial_that_its_machine_lost_or_broke_is_played_on_another(fleet, box):
    said = fleet.cli(*fleet.run_args("here", "box:same", box=box, machines=2), "--workers", "4")
    assert set(fleet.measured().values()) == {1} and len(fleet.measured()) == 40
    assert {r["status"] for r in fleet.records()} == {"answered", "unanswered"} and ("box left (-9)" in said) == (box == "dies")


@pytest.mark.slow
def test_a_machine_that_cannot_join_is_left_out_and_the_run_says_why(fleet):
    said = fleet.cli(*fleet.run_args("box:other", "nowhere:same"), code=1)
    assert "no machine is left to play 40 trial(s)" in said and "box left (1)" in said and "nowhere left (255)" in said
    logs = fleet.root / "runs/benchrunner/t/machines"
    assert "code is not the run's" in (logs / "box.log").read_text() and "no route" in (logs / "nowhere.log").read_text()
    fleet.cli(*fleet.run_args("here", "box:other", "nowhere:same"))
    assert len(fleet.measured()) == 40


@pytest.mark.slow
def test_a_call_refused_on_one_machine_holds_them_all(fleet):
    said = fleet.cli(*fleet.run_args("here", "box:same", provider_takes=4, seconds=0.1), "--workers", "8")
    assert set(fleet.measured().values()) == {1} and len(fleet.measured()) == 40
    assert "the provider refused planted's solver a call" in said


@pytest.mark.slow
def test_ctrl_c_lets_the_trials_under_way_end_and_the_same_command_goes_on(fleet):
    args = fleet.run_args("here", "box:same", seconds=1)
    proc = fleet.start(*args)
    until(lambda: {"here", "box"} <= {name for name, *_ in fleet.played()})
    proc.send_signal(signal.SIGINT)
    said, _ = proc.communicate(timeout=30)
    begun = len(fleet.played())
    assert proc.returncode == 130 and len(fleet.measured()) == begun < 40, said
    fleet.cli(*args)
    assert len(fleet.played()) == 40 == len(fleet.measured()) and not fleet.left()


@pytest.mark.slow
@pytest.mark.parametrize("ends", ["two Ctrl-C", "killed"])
def test_machines_end_with_a_run_that_waits_for_nothing(fleet, ends):
    proc = fleet.start(*fleet.run_args("here", "box:same", seconds=300))
    until(lambda: {"here", "box"} <= {name for name, *_ in fleet.played()} and fleet.left())
    if ends == "killed":
        proc.kill()
    else:
        proc.send_signal(signal.SIGINT)
        time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
    assert proc.wait(10) in (130, -signal.SIGKILL)
    until(lambda: not fleet.left())


def test_a_machine_is_named_with_its_checkout():
    for wrong in ("box", ":co", "box:", "-oProxyCommand=x:co", ""):
        with pytest.raises(ValueError, match="NAME:CHECKOUT"):
            Host.parse(wrong)


def test_a_list_of_cases_longer_than_a_file_s_name_may_be_is_no_file():
    cases = "rtb:" + "+".join(f"task-{n:02}-s0" for n in range(40))
    assert _with_files([cases]) == ([cases], [])


def test_a_refusal_leaves_room_for_one_fewer_and_a_trial_that_ends_without_one_for_one_more():
    limit = TrialLimit()
    for _ in range(9):
        assert limit.room()
        limit.start()
    assert limit.refused() and not limit.refused(), "a burst of refusals is one"
    assert limit.most == 8 and not limit.room()
    limit.ended(refused=True)
    limit.ended(refused=True)
    assert limit.room() and limit.most == 8
    limit.ended(refused=False)
    assert limit.most == 9


def test_a_provider_with_a_ceiling_is_kept_near_it():
    """It takes 12 trials at once, and the machines hold 21 of the 200, of about a minute: started together, they end together
    too, which is the worst case."""
    limit, now, playing, refused, left, late = TrialLimit(), 0, {}, set(), 200, []
    while left or playing:
        for trial in [trial for trial, ends in playing.items() if ends <= now]:
            del playing[trial]
            limit.ended(trial in refused)
        while left and len(playing) < 21 and limit.room():
            limit.start()
            playing[left] = now + 60 + left % 7
            left -= 1
        if over := list(playing)[12:]:
            refused.update(over)
            limit.refused()
        late += [len(playing)] if now > 180 and left else []
        now += 1
    assert 12 <= sum(late) / len(late) <= 12 * 1.25 and now < 1.05 * 200 * 63 / 12
