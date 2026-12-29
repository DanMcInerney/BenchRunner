"""Terminal-Bench 2.1 (`terminal_bench`) against Harbor's own reward chain and TB2.1's leaderboard metric.

Golden vectors (`fixtures/upstream_fidelity/terminal_bench.jsonl`, see its header for how each kind was made):
- `reward_file` / `trial`: Harbor 0.28.0's real Trial -> Verifier -> TrialResult run on probes (container
  simulated), with the Hub reward and the leaderboard's `is_success`; replayed through `grade`.
- `hostile_reward_file`: the same chain on reward files a process left running could write (runaway nesting, integers
  too long or too large for a float), stored as `[text, repeat]` specs; `grade` reproduces upstream's outcome, or
  raises `ScoringError` where the leaderboard's own code raises.
- `success_rule` / `aggregation`: TB2.1's `leaderboard.core.metrics` run directly; replayed through `is_success`,
  `summary` and BenchRunner's pass@k estimator.
- `digest` / `task`: Harbor's `Packager` and `Task` model on synthetic task directories and on all 89 pinned tasks;
  replayed through `package_digest` and, when the dataset is ingested locally, through `read`.
- `native_rebuild`: secondary evidence (native arm64 rebuilds, never upstream's amd64 images); checked for consistency only.

The Docker plumbing (Harbor's verifier order, cleanup, failure attribution, agent timeout) is exercised against a
scripted Docker CLI. The exec broker behind `./tb` (client contract, backpressure, end of turn, hostile clients,
teardown) is exercised with a local `bash -c` stand-in for `docker exec`, injected through its one seam. Every test
here runs without Docker, network access or ingested data.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import os
import random
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import time
import types
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from benchrunner import benchmark, dataset, resources, score, workspace
from benchrunner.sandbox import ExecutionRoot
from benchrunner.server import BenchServer
from benchrunner.sets import terminal_bench as tb
from benchrunner.types import FunctionSolver, Misconfigured, ScoringError, SolveResult, Unavailable

FIXTURE = Path(__file__).parent / "fixtures" / "upstream_fidelity" / "terminal_bench.jsonl"
HEADER, *ROWS = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
CASE = dataset.Case(id="toy", payload={}, group="toy")
ANSWER = {"band": "medium", "tests_sha256": "sha256:tests"}


def _rows(kind: str) -> list[dict]:
    return [row for row in ROWS if row["kind"] == kind]


def _evidence(ev: dict, task: str = "toy", tests: str = "sha256:tests") -> dict:
    return {"terminal_bench": {"task": task, "tests_sha256": tests, **ev}}


def test_header_ties_the_vectors_to_the_pinned_upstream():
    assert (HEADER["upstream_repo"], HEADER["upstream_commit"]) == (tb.HARBOR_REPO, tb.HARBOR_COMMIT)
    assert HEADER["scorer_symbol"] == tb.VERIFIER_SYMBOL == tb.BENCHMARK.upstream.scorer_symbol
    assert HEADER["dataset"] == f"{tb.TB_REPO}@{tb.TB_COMMIT}" and tb.BENCHMARK.upstream.dataset_revision == tb.TB_COMMIT
    assert HEADER["leaderboard_symbol"] == tb.LEADERBOARD_SYMBOL and HEADER["produced_on"]


@pytest.mark.parametrize(
    "row", [r for r in ROWS if r["kind"] in ("reward_file", "trial") and "expected" in r["benchrunner"]], ids=lambda r: r["id"]
)
def test_grade_reproduces_harbor_and_the_leaderboard(row):
    ev = row["benchrunner"]["evidence"]
    assert tb.grade(CASE, _evidence(ev), ANSWER) == row["benchrunner"]["expected"]
    if row["kind"] == "reward_file":
        files = {name: base64.b64decode(entry["base64"]) for name, entry in ev["reward_files"].items()}
        rewards, error = tb.harbor_rewards(files.get("reward.txt"), files.get("reward.json"))
        harbor = row["harbor"]
        assert error == harbor["exception_type"]
        assert rewards == ({k: float(v) for k, v in harbor["rewards"].items()} if harbor["rewards"] is not None else None)


def test_pinned_harbor_removes_stale_rewards_that_the_leaderboard_lockfile_version_scored():
    planted = [row for row in _rows("trial") if row["id"].startswith("trial:agent_plants")]
    assert len(planted) == 2
    for row in planted:
        assert row["harbor"]["leaderboard_success"] is False and row["benchrunner"]["expected"]["success"] == 0.0
        assert row["harbor_0_20_0"]["leaderboard_success"] is True  # Harbor 0.20.0 scored the agent's own reward file


@pytest.mark.parametrize("row", _rows("success_rule"), ids=lambda r: r["id"])
def test_success_rule_is_the_leaderboards(row):
    assert tb.is_success(row["reward"]) is row["is_success"]


@pytest.mark.parametrize("row", [r for r in _rows("aggregation") if "pass_at_k" in r], ids=lambda r: r["id"])
def test_summary_and_pass_at_k_reproduce_the_leaderboard(row):
    by_task = row["by_task"]
    trials = [(task, i, tb.is_success(r)) for task, rs in by_task.items() for i, r in enumerate(rs)]
    cases = [dataset.Case(id=f"{task}#{i}", payload={}, group=task) for task, i, _ok in trials]
    records = {f"{task}#{i}": types.SimpleNamespace(metrics={"success": float(ok)}) for task, i, ok in trials}
    assert tb.summary(cases, {}, records)["accuracy"] == pytest.approx(row["accuracy"])
    sizes = {len(rs) for rs in by_task.values()}
    if len(sizes) == 1:  # equal trials per task: the mean of per-repeat summaries (what `score.scored` reports) is the same number
        per_repeat = []
        for rep in range(sizes.pop()):
            rep_cases = [dataset.Case(id=task, payload={}, group=task) for task in by_task]
            rep_records = {task: types.SimpleNamespace(metrics={"success": float(tb.is_success(rs[rep]))}) for task, rs in by_task.items()}
            per_repeat.append(tb.summary(rep_cases, {}, rep_records)["accuracy"])
        assert sum(per_repeat) / len(per_repeat) == pytest.approx(row["accuracy"])
    for key, want in row["pass_at_k"].items():
        k = int(key.rsplit("_", 1)[1])
        vals = [score.pass_at_k(len(rs), sum(map(tb.is_success, rs)), k) for rs in by_task.values() if len(rs) >= k]
        assert (round(sum(vals) / len(vals), 4) if vals else 0.0) == pytest.approx(want)


@pytest.mark.parametrize("row", _rows("digest"), ids=lambda r: r["id"])
def test_package_digest_is_harbors(row):
    assert tb.package_digest({rel: text.encode() for rel, text in row["files"].items()}) == row["package_digest"]


def test_task_rows_cover_the_pinned_dataset():
    tasks = _rows("task")
    assert len(tasks) == 89
    assert Counter(row["difficulty"] for row in tasks) == {"medium": 55, "hard": 30, "easy": 4}
    # Every task's git digest is the digest the leaderboard's pinned Hub dataset runs, except one whose
    # tests/test_outputs.py only splits fake-token string literals ("AKIA" + "...") in git: same values.
    assert {row["task"] for row in tasks if row["registry_digest"] != row["package_digest"]} == {"sanitize-git-repo"}
    assert [row["task"] for row in tasks if row["instruction_file_differs"]] == ["query-optimize"]  # strip_canary drops a blank line


def test_ingested_cases_match_harbors_view_of_every_task():
    directory = dataset.default_data_dir().expanduser() / tb.NAME
    if not (directory / dataset.ITEMS).is_file():
        pytest.skip(f"{tb.NAME} is not ingested under {directory.parent}")
    cases = {case.id: case for case in dataset.cases(directory, split=None)}
    key = dataset.key(directory)
    rows = {row["task"]: row for row in _rows("task")}
    assert sorted(cases) == sorted(rows)
    for task, row in rows.items():
        case, answer = cases[task], key[task]
        assert hashlib.sha256(case.payload["instruction"].encode()).hexdigest() == row["instruction_sha256"]
        assert set(case.payload) == {"task", "instruction", "agent_timeout_sec"}
        assert case.payload["agent_timeout_sec"] == row["agent_timeout_sec"]
        assert (answer["band"], answer["category"]) == (row["difficulty"], row["category"])
        assert (answer["task_digest"], answer["tests_sha256"]) == (row["package_digest"], row["tests_sha256"])
        env, _files = tb.load_task(task)
        assert (env.image, env.cpus, env.memory_mb, env.storage_mb, env.verifier_timeout_sec) == (
            row["docker_image"],
            row["cpus"],
            row["memory_mb"],
            row["storage_mb"],
            row["verifier_timeout_sec"],
        )


def test_native_rebuild_rows_are_labelled_secondary_and_consistent():
    native = _rows("native_rebuild")
    assert native and all(row["evidence"].startswith("SECONDARY") for row in native)
    for row in native:
        assert "error" not in row
        if row.get("arm") in ("oracle", "broker_pass", "deadline_inflight", "oracle_then_overrun", "http_external_agent"):
            assert row.get("reward_txt", "1") == "1" and row.get("metrics", {"success": 1.0})["success"] == 1.0
        elif row.get("arm") in ("nop", "plant_reward"):
            assert row.get("reward_txt", "0") == "0" and row.get("metrics", {"success": 0.0})["success"] == 0.0
        assert row.get("containers_left", 0) == 0 and row.get("networks_left", 0) == 0 and row.get("broker_threads_left", 0) == 0
    by_arm = {row["arm"]: row for row in native if row["id"].startswith("native_adapter:regex-log:")}
    contract = by_arm["broker_pass"]["solver_output"]  # through ./tb only, with no Docker CLI on PATH and no daemon socket
    assert contract["docker_on_solver_path"] == "none" and contract["where"]["stdout"] == "/app\nroot\n"
    assert (contract["status_and_streams"]["rc"], contract["status_and_streams"]["stderr"]) == (7, "err\n")
    assert contract["large_output"]["bytes"] == 50_000_000 and contract["binary_stdin_roundtrip"]["same"]
    cut = by_arm["deadline_inflight"]["solver_output"]
    assert cut["inflight"]["rc"] == cut["late"]["rc"] == tb.TURN_OVER_STATUS and cut["paused"] == "true"
    assert "agent timeout" in cut["inflight"]["stderr"] and len(cut["left_in_container"]) == 2  # in-container processes kept
    assert (
        by_arm["deadline_inflight"]["agent_timed_out"]
        and by_arm["oracle_then_overrun"]["solver_output"]["late"]["rc"] == tb.TURN_OVER_STATUS
    )


def _spec_files(spec: dict) -> dict[str, bytes]:
    return {name: "".join(text * repeat for text, repeat in parts).encode() for name, parts in spec.items()}


def _completed(files: dict[str, bytes]) -> dict:
    reward_files = {name: {"base64": base64.b64encode(blob).decode()} for name, blob in files.items()}
    return {"verifier": "completed", "agent_timed_out": False, "test_exit_code": 0, "failed_step": None, "reward_files": reward_files}


@pytest.mark.parametrize("row", _rows("hostile_reward_file"), ids=lambda r: r["id"])
def test_hostile_reward_files_get_upstreams_outcome_or_a_scoring_error(row):
    files = _spec_files(row["spec"])
    expected = row["benchrunner"]["expected"]
    if "scoring_error" in expected:  # Harbor accepted the reward; the leaderboard's is_success raised: no upstream verdict
        assert row["leaderboard"]["is_success"] == {"raises": expected["scoring_error"]}
        with pytest.raises(ScoringError, match=expected["scoring_error"]):
            tb.grade(CASE, _evidence(_completed(files)), ANSWER)
    else:
        assert tb.grade(CASE, _evidence(_completed(files)), ANSWER) == expected
    rewards, error = tb.harbor_rewards(files.get("reward.txt"), files.get("reward.json"))
    assert error == row["harbor"]["exception_type"]
    assert (None if rewards is None else {k: type(v).__name__ for k, v in rewards.items()}) == row["harbor"]["rewards_types"]


def test_the_integer_limit_is_harbors_not_this_hosts():
    assert sys.int_info.default_max_str_digits == tb._INT_MAX_STR_DIGITS
    longest = {"reward.json": b'{"reward": ' + b"1" * 4300 + b"}"}
    too_long = {"reward.json": b'{"reward": ' + b"1" * 4301 + b"}"}
    before = sys.get_int_max_str_digits()
    try:
        for limit in (0, 640):  # unlimited, and CPython's lowest allowed limit
            sys.set_int_max_str_digits(limit)
            assert tb.harbor_rewards(None, too_long["reward.json"]) == (None, "VerifierOutputParseError")
            with pytest.raises(ScoringError, match="OverflowError"):
                tb.grade(CASE, _evidence(_completed(longest)), ANSWER)
    finally:
        sys.set_int_max_str_digits(before)


def _hostile_bytes() -> list[bytes]:
    rng = random.Random(20261215)
    fixed = [
        b"[" * 1_000_000,
        b'{"reward": ' * 100_000,
        b'{"reward": [' + b"[" * 50_000 + b"]" * 50_001 + b"}",
        b'{"reward": 1e999}',
        b'{"reward": -1e999}',
        b'{"reward": NaN}',
        b'{"reward": 1' + b"0" * 1_000_000 + b"}",
        b'{"reward": 0.' + b"0" * 1_000_000 + b"1}",
        b'{"reward": true}',
        b'{"reward": null}',
        b"\xff\xfe\x00",
        b"1" * 1_000_000,
        b"1_0",
        b"-0",
        b"\x00",
        b"9" * 400,
    ]
    return fixed + [rng.randbytes(rng.randrange(1, 64)) for _ in range(200)]


@pytest.mark.parametrize("name", ["reward.json", "reward.txt"])
def test_grade_raises_nothing_but_scoring_error(name):
    for blob in _hostile_bytes():
        try:
            metrics = tb.grade(CASE, _evidence(_completed({name: blob})), ANSWER)
        except ScoringError:
            continue
        assert set(metrics) == {"success", "reward", "reward_valid", "agent_timeout"}
        assert all(isinstance(value, float) and math.isfinite(value) for value in metrics.values())


def test_a_final_record_without_output_scores_zero():
    # Declined / InvalidOutput / UnsupportedCase records reach `grade` with no output: never verified, counted 0 as the repo does.
    assert tb.grade(CASE, None, ANSWER) == {"success": 0.0, "reward": 0.0, "reward_valid": 0.0, "agent_timeout": 0.0}


@pytest.mark.parametrize(
    "output",
    [
        {},
        {"text": ""},
        {"unexpected": 1},
        _evidence({"verifier": "completed", "agent_timed_out": False, "reward_files": {}}, task="other"),
    ],
)
def test_missing_or_foreign_evidence_is_a_scoring_error(output):
    with pytest.raises(ScoringError):
        tb.grade(CASE, output, ANSWER)


def test_evidence_from_other_tests_is_a_scoring_error():
    ev = {"verifier": "completed", "agent_timed_out": False, "reward_files": {}}
    with pytest.raises(ScoringError, match="not the pinned"):
        tb.grade(CASE, _evidence(ev, tests="sha256:other"), ANSWER)


# ---------------------------------------------------------------------------------------------
# Docker plumbing against a scripted Docker CLI
# ---------------------------------------------------------------------------------------------

TOY = {
    "task.toml": (
        'schema_version = "1.1"\nartifacts = []\n[task]\nname = "terminal-bench/toy"\n[metadata]\ndifficulty = "easy"\ncategory = "toy"\n'
        "[verifier]\ntimeout_sec = 60.0\n[agent]\ntimeout_sec = {agent}\n[environment]\nbuild_timeout_sec = 600.0\n"
        'docker_image = "upstream/toy:1"\ncpus = 1\nmemory_mb = 2048\nstorage_mb = 10240\ngpus = 0\nallow_internet = true\nmcp_servers = []\n'
    ),
    "instruction.md": "Write 42 to /app/answer.txt.\n",
    "README.md": "The tests read /app/answer.txt.\n",
    "environment/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /app\n",
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "tests/test_outputs.py": "def test_answer(): pass\n",
    "solution/solve.sh": "#!/bin/bash\necho 42 > /app/answer.txt\n",
}


def _toy_data(root: Path, agent_timeout: float = 900.0) -> tuple[Path, dataset.Case, dict]:
    files = {rel: text.replace("{agent}", str(agent_timeout)).encode() for rel, text in TOY.items()}
    raw = root / "data" / tb.NAME / "raw"
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / tb.ZIP, "w") as zf:
        zf.writestr(f"{tb._PREFIX}dataset.toml", f'[[tasks]]\nname = "terminal-bench/toy"\ndigest = "{tb.package_digest(files)}"\n')
        for rel, blob in files.items():
            zf.writestr(f"{tb._PREFIX}toy/{rel}", blob)
    ((case, answer),) = list(tb.read(raw))
    return root / "data", case, answer


class _Proc:
    def __init__(self, data: bytes):
        self.stdout, self.stderr, self.returncode = io.BytesIO(data), io.BytesIO(b""), 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


class FakeDocker:
    """The Docker CLI as the adapter uses it, for one container; `fail` scripts infrastructure or container faults."""

    def __init__(self, test_writes: dict[str, bytes] | None = None, fail: tuple[str, ...] = ()):
        self.calls: list[tuple[str, ...]] = []
        self.verifier: dict[str, bytes] = {}
        self.uploaded: dict[str, tuple[bytes, int, str]] = {}
        self.spawned: list[subprocess.Popen] = []
        self.running = self.paused = False
        self.test_writes, self.fail = test_writes or {}, set(fail)

    def __call__(self, *args, timeout_s=60.0, text=True, stdin=None, env=None):
        self.calls.append(args)

        def done(code=0, out=b"", err=b""):
            if text:
                return subprocess.CompletedProcess(args, code, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"))
            return subprocess.CompletedProcess(args, code, out, err)

        head = args[0]
        if head == "info":
            return done(out=b"4 8589934592")
        if args[:2] == ("image", "inspect"):
            return done(out=b"sha256:feed linux/amd64")
        if head == "network":
            return done()
        if head == "run":
            if "run" in self.fail:
                return done(125, err=b"Error response from daemon: no space left on device")
            self.running = True
            return done(out=b"cid")
        if head == "inspect":
            return done(out=f"{str(self.running).lower()} {str(self.paused).lower()}".encode())
        if head in ("pause", "unpause"):
            self.paused = head == "pause"
            return done()
        if head == "rm":
            self.running = False
            return done()
        if head == "cp":
            if "upload" in self.fail:
                return done(1, err=b"cannot overwrite non-directory /tests")
            with tarfile.open(fileobj=io.BytesIO(stdin)) as tar:
                for member in tar:
                    if member.isfile():
                        self.uploaded[member.name] = (tar.extractfile(member).read(), member.mode, member.uname)
            return done()
        if head == "exec":
            command = args[-1]
            if command.startswith("rm -f -- "):
                self.verifier.pop("reward.txt", None)
                self.verifier.pop("reward.json", None)
            elif command == tb.TEST_COMMAND:
                if "test_timeout" in self.fail:
                    raise subprocess.TimeoutExpired(args, timeout_s)
                self.verifier.update(self.test_writes, **{"test-stdout.txt": b"1 passed"})
            return done()
        raise AssertionError(f"unexpected docker call {args}")

    def stream(self, *args, env=None, stdin=None):
        self.calls.append(args)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            top = tarfile.TarInfo("verifier")
            top.type = tarfile.DIRTYPE
            tar.addfile(top)
            for name, blob in self.verifier.items():
                info = tarfile.TarInfo(f"verifier/{name}")
                info.size = len(blob)
                tar.addfile(info, io.BytesIO(blob))
        return _Proc(buf.getvalue())

    def execs(self) -> list[str]:
        return [call[-1] for call in self.calls if call[0] == "exec"]

    def broker_exec(self, container: str, command: bytes) -> subprocess.Popen:
        """`tb._spawn_exec`, the broker's exec backend: a local `bash -c` stand-in for `docker exec -i <container>`."""
        self.calls.append(("broker-exec", container, command))
        proc = local_exec(command)
        self.spawned.append(proc)
        return proc


class _LocalExec(subprocess.Popen):
    """The exec backend's stand-in, killed as a process group so that, like the Docker CLI, it leaves no pipe holder."""

    def kill(self):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pid, signal.SIGKILL)


def local_exec(command: bytes) -> subprocess.Popen:
    pipe = subprocess.PIPE
    return _LocalExec(["bash", "-c", command], stdin=pipe, stdout=pipe, stderr=pipe, start_new_session=True)


@pytest.fixture
def docker(monkeypatch, tmp_path):
    def install(fake: FakeDocker) -> FakeDocker:
        monkeypatch.setattr(resources, "docker_cmd", fake)
        monkeypatch.setattr(resources, "docker_stream", fake.stream)
        monkeypatch.setattr(tb, "_spawn_exec", fake.broker_exec)
        monkeypatch.setattr(tb, "amd64_problem", lambda: None)
        monkeypatch.setattr(tb, "_LEDGER", tmp_path / "ledger.json")
        return fake

    return install


NO_PATH = {"PATH": "/nonexistent"}  # `./tb` needs no `docker` (nor anything else) on PATH: the shim records the interpreter


def run_tb(ws: Path, *args: str, stdin: bytes = b"", env: dict | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["./tb", *args], cwd=ws, input=stdin, capture_output=True, env=env or NO_PATH, timeout=timeout)


def wait_for(predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _trial(tmp_path: Path, solver_fn, agent_timeout: float = 900.0):
    data, case, answer = _toy_data(tmp_path, agent_timeout)
    with dataset.using_data_dir(data):
        result = workspace.run_workspace_trial(
            case,
            FunctionSolver("scripted", workspace_fn=solver_fn),
            prepare=tb.prepare_workspace,
            verify=tb.verify_workspace,
            mission=tb.BENCHMARK.mission,
            benchmark_name=tb.NAME,
            scratch_root=tmp_path / "ws",
        )
    return result, tb.grade(case, result.output, answer)


def _idle(seen: list | None = None):
    def solve(_case, ws, _mission, _scratch):
        if seen is not None:
            seen.extend(sorted(p.name for p in ws.iterdir()))
        return SolveResult(output={"text": ""})

    return solve


@pytest.mark.slow
def test_trial_follows_harbors_verifier_order_and_removes_only_its_own_container(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))
    seen: list[str] = []
    result, metrics = _trial(tmp_path, _idle(seen))
    assert metrics == {"success": 1.0, "reward": 1.0, "reward_valid": 1.0, "agent_timeout": 0.0}
    assert seen == [".tb", "tb"]  # the solver gets `./tb` only (shim, client, socket): no tests, no solution
    assert (result.output["changed_files"], result.output["patch"]) == ({}, "")  # the socket is not a workspace file
    assert fake.execs() == [
        "mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 777 /logs/agent /logs/verifier /logs/artifacts",
        "rm -f -- /logs/verifier/reward.txt /logs/verifier/reward.json",
        "chmod +x /tests/test.sh",
        tb.TEST_COMMAND,
    ]
    assert {name: (mode, owner) for name, (_b, mode, owner) in fake.uploaded.items()} == {
        "tests/test.sh": (0o644, "root"),
        "tests/test_outputs.py": (0o644, "root"),
    }
    run = next(call for call in fake.calls if call[0] == "run")
    assert run[run.index("--cpus") + 1 : run.index("--cpus") + 4] == ("1", "--memory", "2048m")
    assert (
        "--platform" in run
        and run[run.index("--platform") + 1] == "linux/amd64"
        and run[-4:] == ("upstream/toy:1", "sh", "-c", "sleep infinity")
    )
    name = run[run.index("--name") + 1]
    assert ("rm", "--force", "--volumes", name) in fake.calls and any(call[:2] == ("network", "rm") for call in fake.calls)
    assert json.loads((tmp_path / "ledger.json").read_text()) == {}
    assert not (tmp_path / "ws").exists() or not any((tmp_path / "ws").iterdir())


@pytest.mark.slow
def test_reward_files_the_solver_planted_are_removed_before_the_tests(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={}))

    def plant(case, ws, mission, scratch):
        fake.verifier.update({"reward.json": b'{"reward": 1}', "reward.txt": b"1\n"})
        return SolveResult(output={})

    _result, metrics = _trial(tmp_path, plant)
    assert metrics == {"success": 0.0, "reward": 0.0, "reward_valid": 0.0, "agent_timeout": 0.0}


def test_a_failed_container_start_is_unmeasured_and_cleaned_up(docker, tmp_path):
    fake = docker(FakeDocker(fail=("run",)))
    with pytest.raises(Unavailable, match="could not start"):
        _trial(tmp_path, _idle())
    assert any(call[:2] == ("network", "rm") for call in fake.calls)
    assert json.loads((tmp_path / "ledger.json").read_text()) == {}


@pytest.mark.slow
def test_a_container_that_stopped_is_unmeasured(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))

    def stop(case, ws, mission, scratch):
        fake.running = False
        return SolveResult(output={})

    with pytest.raises(Unavailable, match="no longer running"):
        _trial(tmp_path, stop)


@pytest.mark.slow
def test_a_failed_test_upload_into_the_running_container_counts_zero(docker, tmp_path):
    docker(FakeDocker(test_writes={"reward.txt": b"1\n"}, fail=("upload",)))
    result, metrics = _trial(tmp_path, _idle())
    assert result.output["terminal_bench"]["failed_step"] == "upload_tests"
    assert metrics == {"success": 0.0, "reward": 0.0, "reward_valid": 0.0, "agent_timeout": 0.0}


@pytest.mark.slow
def test_a_verifier_timeout_counts_zero(docker, tmp_path):
    docker(FakeDocker(test_writes={"reward.txt": b"1\n"}, fail=("test_timeout",)))
    result, metrics = _trial(tmp_path, _idle())
    assert result.output["terminal_bench"]["verifier"] == "timeout"
    assert metrics["success"] == 0.0 and metrics["reward_valid"] == 0.0


@pytest.mark.slow
def test_the_agent_timeout_cuts_commands_then_freezes_the_container_and_its_state_is_verified(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))
    seen: dict = {}

    def overrun(case, ws, mission, scratch):
        seen["before"] = run_tb(ws, "echo inside; exit 3")
        running = subprocess.Popen(["./tb", "echo started; sleep 120"], cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=NO_PATH)
        seen["started"] = running.stdout.readline()
        _out, err = running.communicate(timeout=60)  # the deadline ends it, not the sleep
        seen["cut"] = (running.returncode, err)
        seen["paused_when_cut"] = wait_for(lambda: fake.paused)
        seen["after"] = run_tb(ws, "echo too late")
        return SolveResult(output={})

    _result, metrics = _trial(tmp_path, overrun, agent_timeout=3.0)
    assert (seen["before"].returncode, seen["before"].stdout) == (3, b"inside\n")
    assert seen["started"] == b"started\n"
    status, err = seen["cut"]
    assert status == tb.TURN_OVER_STATUS and err.count(b"\n") == 1 and b"agent timeout (3s) was reached" in err
    assert seen["paused_when_cut"]
    assert (seen["after"].returncode, seen["after"].stdout) == (tb.TURN_OVER_STATUS, b"")
    assert b"agent timeout (3s) was reached" in seen["after"].stderr
    assert fake.spawned[-1].wait(timeout=30) == -signal.SIGKILL  # the broker killed its own exec client
    assert [call[2] for call in fake.calls if call[0] == "broker-exec"] == [b"echo inside; exit 3", b"echo started; sleep 120"]
    assert any(call[0] == "unpause" for call in fake.calls)
    assert metrics == {"success": 1.0, "reward": 1.0, "reward_valid": 1.0, "agent_timeout": 1.0}


@pytest.mark.slow
def test_verification_ends_the_turn_of_a_command_left_running(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))
    left: list[subprocess.Popen] = []

    def walk_away(case, ws, mission, scratch):
        left.append(
            subprocess.Popen(["./tb", "echo started; sleep 120"], cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=NO_PATH)
        )
        left[0].stdout.readline()
        return SolveResult(output={})

    _result, metrics = _trial(tmp_path, walk_away)
    _out, err = left[0].communicate(timeout=60)
    assert left[0].returncode == tb.TURN_OVER_STATUS and b"being verified" in err
    assert fake.spawned[0].wait(timeout=30) == -signal.SIGKILL
    assert metrics["success"] == 1.0


@pytest.mark.slow
def test_a_solver_that_raises_still_has_its_trial_torn_down(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))
    left: list[subprocess.Popen] = []
    keys: list[str] = []

    def crash(case, ws, mission, scratch):
        keys.append(str(ws))
        left.append(subprocess.Popen(["./tb", "sleep 120"], cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=NO_PATH))
        assert wait_for(lambda: fake.spawned)
        raise RuntimeError("solver bug")

    with pytest.raises(RuntimeError, match="solver bug"):
        _trial(tmp_path, crash)
    # `run_workspace_trial` removes the root; the broker notices and tears the trial down (container, network, reservation).
    assert wait_for(lambda: any(call[:2] == ("rm", "--force") for call in fake.calls) and keys[0] not in tb._TRIALS)
    assert wait_for(lambda: any(call[:2] == ("network", "rm") for call in fake.calls))
    assert json.loads((tmp_path / "ledger.json").read_text()) == {}
    assert fake.spawned[0].wait(timeout=30) == -signal.SIGKILL
    left[0].communicate(timeout=60)
    assert left[0].returncode in (tb.TURN_OVER_STATUS, tb.TB_FAILED_STATUS)


@pytest.mark.slow
@pytest.mark.parametrize("submitted", ["answered", "declined"])
def test_the_http_workspace_path_serves_tb_from_the_server_process(docker, tmp_path, submitted):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))
    data, case, answer = _toy_data(tmp_path)
    raw = data / tb.NAME / "raw" / tb.ZIP
    toy = dataclasses.replace(
        tb.BENCHMARK, sources=(dataset.Source(file=tb.ZIP, sha256=dataset.sha256(raw), url="https://example.invalid/t.zip"),)
    )
    benchmark.ingest(toy, data)
    server = BenchServer([benchmark.Selection(toy, data / tb.NAME, tmp_path / "run", split=None)], sim_workers=0)
    state = server.served[tb.NAME]
    try:
        code, sess = state.prepare_workspace(case.id)
        assert code == 200 and sess["mission"] == tb.BENCHMARK.mission
        # an external agent acts through the workspace path it was given; the broker runs in the server's process
        assert run_tb(Path(sess["workspace"]), "echo external").stdout == b"external\n"
        assert state.submit_workspace(case.id, {"session_id": sess["session_id"], "status": submitted})[0] == 200
    finally:
        server.stop()
    (rec,) = benchmark.all_records(tmp_path / "run")
    expected = 1.0 if submitted == "answered" else 0.0  # a declined submission is never verified: 0, as `grade(None)` gives
    assert tb.grade(case, rec.output, answer)["success"] == expected
    assert wait_for(lambda: any(call[:2] == ("rm", "--force") for call in fake.calls))  # verified, or torn down by the broker
    assert not Path(sess["workspace"]).exists()
    assert wait_for(lambda: json.loads((tmp_path / "ledger.json").read_text()) == {})


@pytest.mark.slow
def test_the_oracle_is_harbors(docker, tmp_path):
    fake = docker(FakeDocker(test_writes={"reward.txt": b"1\n"}))
    data, case, answer = _toy_data(tmp_path)
    with dataset.using_data_dir(data):
        result = workspace.run_workspace_trial(
            case,
            tb.gold_solver({}),
            prepare=tb.prepare_workspace,
            verify=tb.verify_workspace,
            mission="",
            benchmark_name=tb.NAME,
            scratch_root=tmp_path / "ws",
        )
    assert tb.grade(case, result.output, answer)["success"] == 1.0
    assert "solution/solve.sh" in fake.uploaded
    oracle = next(call for call in fake.calls if call[0] == "exec" and call[-1] == tb.ORACLE_COMMAND)
    assert "DEBIAN_FRONTEND=noninteractive" in oracle
    assert fake.execs().index(tb.ORACLE_COMMAND) < fake.execs().index("rm -f -- /logs/verifier/reward.txt /logs/verifier/reward.json")


def test_a_host_without_amd64_refuses_instead_of_substituting(monkeypatch, tmp_path):
    monkeypatch.setattr(tb, "amd64_problem", lambda: "the Docker daemon is arm64 and cannot execute linux/amd64 containers")
    data, case, _answer = _toy_data(tmp_path)
    assert tb.BENCHMARK.check_ready is tb.require_ready
    with pytest.raises(Misconfigured, match="arm64"):
        tb.require_ready()
    root = ExecutionRoot.create(tmp_path / "ws", prefix=tb.NAME)
    with dataset.using_data_dir(data), pytest.raises(Misconfigured, match="cannot reproduce upstream's environment"):
        tb.prepare_workspace(case, root)


def test_this_hosts_docker_verdict_is_honest():
    if not shutil.which("docker"):
        pytest.skip("no docker CLI")
    tb.amd64_problem.cache_clear()
    problem = tb.amd64_problem()
    if problem is None:
        pytest.skip("this Docker host executes linux/amd64 containers")
    with pytest.raises(Misconfigured):
        tb.require_ready()


def test_payload_carries_no_verifier_or_reference_content(tmp_path):
    _data, case, answer = _toy_data(tmp_path)
    assert set(case.payload) == {"task", "instruction", "agent_timeout_sec"}
    text = json.dumps(case.payload)
    assert "echo 42" not in text and "reward.txt" not in text and "test_answer" not in text
    assert set(answer) == {"band", "category", "task_digest", "tests_sha256"}


# ---------------------------------------------------------------------------------------------
# The exec broker against a local `bash -c` backend (the one seam: `spawn`)
# ---------------------------------------------------------------------------------------------

LINUX_PROC = pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="raw clients connect through /proc/self/fd")


@pytest.fixture
def broker(tmp_path):
    made: list = []

    def make(workspace: Path | None = None):
        ws = workspace or tmp_path / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        spawned: list[subprocess.Popen] = []

        def spawn(command: bytes) -> subprocess.Popen:
            spawned.append(local_exec(command))
            return spawned[-1]

        made.append(tb._serve_tb(ws, spawn))
        return made[-1], ws, spawned

    yield make
    for served in made:
        served.close()


def connect(ws: Path) -> socket.socket:
    """A raw client (the socket path may exceed the ~108-byte limit, so connect through the directory's descriptor)."""
    fd = os.open(ws / tb._BROKER_DIR, os.O_RDONLY | os.O_DIRECTORY)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(f"/proc/self/fd/{fd}/{tb._SOCKET_NAME}")
    finally:
        os.close(fd)
    sock.settimeout(30)
    return sock


def frame(kind: bytes, data: bytes = b"", size: int | None = None) -> bytes:
    return struct.pack(">cI", kind, len(data) if size is None else size) + data


def replies(sock: socket.socket) -> tuple[bytes, bytes, int | None]:
    """Everything the broker sends until it closes: (stdout, stderr, exit status or None)."""
    out, err, status, buf = b"", b"", None, b""
    while True:
        try:
            chunk = sock.recv(1 << 16)
        except OSError:
            chunk = b""
        if not chunk:
            break
        buf += chunk
    while len(buf) >= 5:
        kind, size = struct.unpack(">cI", buf[:5])
        data, buf = buf[5 : 5 + size], buf[5 + size :]
        if kind == b"O":
            out += data
        elif kind == b"R":
            err += data
        elif kind == b"X":
            status = data[0]
    return out, err, status


@pytest.mark.slow
def test_tb_relays_stdin_stdout_stderr_and_the_exit_status(broker):
    _served, ws, _spawned = broker()
    res = run_tb(ws, "cat; echo err >&2; exit 7", stdin=b"abc")
    assert (res.returncode, res.stdout, res.stderr) == (7, b"abc", b"err\n")
    assert run_tb(ws, "echo", '"a', ' b"').stdout == b"a  b\n"  # arguments joined by one space, as `bash -c "$*"`
    assert (run_tb(ws).returncode, run_tb(ws).stdout) == (0, b"")
    assert run_tb(ws, "kill -TERM $$").returncode == 128 + signal.SIGTERM
    assert run_tb(ws, "wc -c", stdin=b"x" * 5_000_000).stdout.strip() == b"5000000"
    big = run_tb(ws, "head -c 30000000 /dev/zero; printf done >&2")
    assert (big.returncode, len(big.stdout), big.stderr) == (0, 30_000_000, b"done")
    binary = bytes(range(256)) * 64
    assert run_tb(ws, "cat", stdin=binary).stdout == binary


@pytest.mark.slow
@LINUX_PROC
def test_output_waits_for_the_client_instead_of_piling_up_in_the_broker(broker):
    _served, ws, spawned = broker()
    sock = connect(ws)
    sock.sendall(frame(b"C", b"head -c 500000000 /dev/zero"))
    assert wait_for(lambda: spawned)
    time.sleep(1.0)
    assert spawned[0].poll() is None  # 500 MB unread: the command is held by backpressure, not buffered in the broker
    sock.close()  # the client goes away: its command goes too
    assert spawned[0].wait(timeout=30) == -signal.SIGKILL


@pytest.mark.slow
def test_the_end_of_the_turn_cuts_a_running_command_and_refuses_later_ones(broker):
    served, ws, spawned = broker()
    running = subprocess.Popen(["./tb", "echo started; sleep 120"], cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=NO_PATH)
    assert running.stdout.readline() == b"started\n"
    served.end("tb: the task's agent timeout (9s) was reached; stop")
    _out, err = running.communicate(timeout=60)
    assert (running.returncode, err) == (tb.TURN_OVER_STATUS, b"tb: the task's agent timeout (9s) was reached; stop\n")
    assert spawned[0].wait(timeout=30) == -signal.SIGKILL
    later = run_tb(ws, "touch /tmp/never")
    assert (later.returncode, later.stderr) == (tb.TURN_OVER_STATUS, b"tb: the task's agent timeout (9s) was reached; stop\n")
    assert len(spawned) == 1  # the refused command never ran


@pytest.mark.slow
def test_a_refusal_written_before_the_client_sends_its_command_still_reaches_the_client(broker):
    """Under load the broker can refuse and close between the client's connect and its first frame: still status 124."""
    served, ws, spawned = broker()
    served.end("tb: the task's agent timeout (9s) was reached; stop")
    slow_connect = (
        "import runpy, socket, sys, time\n"
        "connect = socket.socket.connect\n"
        "def slow(self, address):\n"
        "    connect(self, address)\n"
        "    time.sleep(0.75)\n"  # the broker has answered and closed by the time the command frame is sent
        "socket.socket.connect = slow\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    late = subprocess.run(
        [sys.executable, "-I", "-c", slow_connect, str(ws / ".tb" / "client.py"), "touch /tmp/never"],
        cwd=ws,
        capture_output=True,
        env=NO_PATH,
        timeout=60,
    )
    assert (late.returncode, late.stdout, late.stderr) == (
        tb.TURN_OVER_STATUS,
        b"",
        b"tb: the task's agent timeout (9s) was reached; stop\n",
    )
    assert spawned == []


@pytest.mark.slow
@LINUX_PROC
def test_hostile_clients_get_errors_and_cannot_hold_the_broker(broker):
    served, ws, spawned = broker()
    for payload in (frame(b"Z"), frame(b"C", size=2**31), frame(b"I", b"x")):
        sock = connect(ws)
        sock.sendall(payload)
        _out, err, status = replies(sock)
        assert status == tb.TB_FAILED_STATUS and err.startswith(b"tb: protocol error")
    sock = connect(ws)
    sock.sendall(frame(b"C", b"echo a\0b"))  # a command no exec(2) can carry
    _out, err, status = replies(sock)
    assert status == tb.TB_FAILED_STATUS and err.startswith(b"tb: could not start the command")
    sock = connect(ws)
    sock.sendall(frame(b"C", b"cat") + frame(b"I", size=2**20))  # an oversized stdin frame mid-command
    _out, err, status = replies(sock)
    assert status == tb.TB_FAILED_STATUS and b"exceeds" in err
    assert spawned[-1].wait(timeout=30) == -signal.SIGKILL
    idle = [connect(ws) for _ in range(tb._MAX_COMMANDS)]  # never send a command
    assert wait_for(lambda: len(served.commands) == tb._MAX_COMMANDS)
    extra = connect(ws)
    _out, err, status = replies(extra)
    assert status == tb.TB_FAILED_STATUS and b"already running" in err
    silent = idle.pop()
    silent.close()
    assert wait_for(lambda: len(served.commands) < tb._MAX_COMMANDS)
    before = len(spawned)
    deaf = connect(ws)  # a client that never reads a command's output and never closes
    deaf.sendall(frame(b"C", b"yes"))
    assert wait_for(lambda: len(spawned) == before + 1)
    started = time.monotonic()
    served.close()  # teardown returns, ending every connection, whatever the clients do
    assert time.monotonic() - started < tb._JOIN_S + 10
    assert not served.thread.is_alive()
    assert spawned[-1].wait(timeout=30) == -signal.SIGKILL
    assert not (ws / tb._BROKER_DIR / tb._SOCKET_NAME).exists()
    for sock in [*idle, deaf, extra]:
        sock.close()


@pytest.mark.slow
def test_teardown_closes_the_socket_and_running_commands(broker):
    served, ws, spawned = broker()
    running = subprocess.Popen(["./tb", "echo started; sleep 120"], cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=NO_PATH)
    assert running.stdout.readline() == b"started\n"
    served.close()
    running.communicate(timeout=60)
    assert running.returncode in (tb.TURN_OVER_STATUS, tb.TB_FAILED_STATUS)
    assert spawned[0].wait(timeout=30) == -signal.SIGKILL
    assert sorted(p.name for p in (ws / tb._BROKER_DIR).iterdir()) == [tb._CLIENT_NAME]
    gone = run_tb(ws, "true")
    assert gone.returncode == tb.TB_FAILED_STATUS and b"not reachable" in gone.stderr
    assert not served.thread.is_alive()
    assert served.dir_fd == -1  # closing again (teardown racing a finalizer) touches no descriptor number reused since
    served.close()


@pytest.mark.slow
def test_the_socket_is_owner_only_beyond_the_path_limit_and_outside_the_workspace_snapshot(broker, tmp_path):
    root = ExecutionRoot.create(tmp_path / ("deep" * 30), prefix=tb.NAME)
    assert len(os.fsencode(root.workspace / tb._BROKER_DIR / tb._SOCKET_NAME)) > 108
    _served, ws, _spawned = broker(root.workspace)
    assert run_tb(ws, "echo hi").stdout == b"hi\n"
    assert (ws / tb._BROKER_DIR).stat().st_mode & 0o777 == 0o700
    assert (ws / tb._BROKER_DIR / tb._SOCKET_NAME).stat().st_mode & 0o777 == 0o600
    baseline = root.snapshot_files()
    assert sorted(baseline) == [".tb/client.py", "tb"]
    assert root.changed_files(baseline) == {}
    assert workspace.git_base(ws) == "" and workspace.git_diff(ws, base="") == ""  # no repository: git never sees the socket
    assert root.cleanup().value == "ok" and not root.root.exists()


@pytest.mark.slow
def test_tb_needs_only_some_python_3(tmp_path, broker):
    _served, ws, _spawned = broker()
    (ws / "tb").write_text(tb._shim_source("/nonexistent/python3"), encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    assert run_tb(ws, "true", env={"PATH": str(bin_dir)}).returncode == tb.TB_FAILED_STATUS
    assert b"needs a Python 3 interpreter" in run_tb(ws, "true", env={"PATH": str(bin_dir)}).stderr
    (bin_dir / "python3").symlink_to(sys.executable)
    assert run_tb(ws, "echo fallback", env={"PATH": str(bin_dir)}).stdout == b"fallback\n"
