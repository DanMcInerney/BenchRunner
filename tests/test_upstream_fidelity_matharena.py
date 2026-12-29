"""Upstream-fidelity golden vectors for matharena (eth-sri/matharena `src/matharena/grader.py::extract_and_grade`).

`tests/fixtures/upstream_fidelity/matharena.jsonl` was produced by executing upstream's own grader at the pinned commit
on replies built from all 122 problems of the four pinned competitions. It also holds upstream's prompts (synthetic
problems in full; the real problems, which are CC BY-NC-SA, only as digests), the competitions' configs and the pinned
data digests. These tests require BenchRunner's adapter to reproduce every verdict and prompt, to end every hostile
reply within a hard bound as upstream's verdict or a ScoringError (never 0) without leaving a process behind, and to
keep reply-derived code away from the host.
"""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import time
import types
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchrunner import dataset
from benchrunner.sets import matharena
from benchrunner.types import Misconfigured, ProvenanceClass, ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
REPO_DATA = Path(__file__).resolve().parents[1] / "local" / "data"
HEADER_KEYS = {"benchmark", "upstream_repo", "upstream_commit", "scorer_symbol", "evidence", "produced_by"}
BY_STEM = {comp.stem: comp for comp in matharena.COMPETITIONS}
BY_CONFIG = {comp.config: comp for comp in matharena.COMPETITIONS}


def _sandbox_usable() -> bool:
    try:
        prefix = matharena._sandbox_prefix()
    except Exception:
        return False
    try:
        done = subprocess.run([*prefix, sys.executable, "-I", "-c", "pass"], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


SANDBOX = sys.platform.startswith("linux") and _sandbox_usable()
needs_sandbox = pytest.mark.skipif(not SANDBOX, reason="Bubblewrap with unprivileged user namespaces is not usable on this host")


@pytest.fixture(autouse=True)
def _grading_worker(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Grade in the sandbox where it works; elsewhere (e.g. CI without bwrap) run the same bounded worker unsandboxed.

    The fixture's replies were written for these tests and do nothing outside the process, so the verdicts and limits
    under test are the same either way; the containment tests below need the sandbox and skip without it.
    """
    if not SANDBOX:
        monkeypatch.setattr(matharena, "REQUIRE_SANDBOX", False)
    yield


def _load() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    lines = (FIXTURES / "matharena.jsonl").read_text(encoding="utf-8").splitlines()
    header, rows = json.loads(lines[0]), [json.loads(line) for line in lines[1:]]
    assert len({row["id"] for row in rows}) == len(rows)
    return header, {row["id"]: row for row in rows}


def _section(rows: dict[str, dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [row for rid, row in rows.items() if rid.startswith(prefix)]


def _verdict_rows(rows: dict[str, dict[str, Any]], *, hostile: bool) -> list[dict[str, Any]]:
    return [row for row in rows.values() if "upstream" in row and bool(row.get("hostile")) is hostile]


def _reply(row: dict[str, Any]) -> str:
    if "reply_parts" in row:
        return "".join(text * count for text, count in row["reply_parts"])
    return row["reply"]


def _case_of(row: dict[str, Any]) -> str:
    return row["id"].split(":", 1)[0]


def _competition(case_id: str) -> matharena.Competition:
    return BY_STEM[case_id.rsplit("-", 1)[0]]


def _ours(row: dict[str, Any], golds: dict[str, str]) -> int | str:
    case_id = _case_of(row)
    try:
        return int(matharena.upstream_verdict(_reply(row), golds[case_id], _competition(case_id).strict_parsing))
    except ScoringError:
        return "unmeasured"


def _golds(rows: dict[str, dict[str, Any]]) -> dict[str, str]:
    return {row["id"].removeprefix("case:"): row["gold"] for row in _section(rows, "case:")}


def _raw_dir() -> Path | None:
    for root in (dataset.default_data_dir(), REPO_DATA):
        raw = root / "matharena" / "raw"
        if all((raw / comp.file).is_file() for comp in matharena.COMPETITIONS):
            return raw
    return None


def _process_group(pgid: int) -> list[int]:
    """Every process (zombies included) in process group `pgid`, read from /proc."""
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2 :].split()
        if int(fields[2]) == pgid:
            members.append(int(entry.name))
    return members


# -- provenance --------------------------------------------------------------------------------------------------


def test_header_matches_upstream_pin() -> None:
    header, _ = _load()
    pin = matharena.BENCHMARK.upstream
    assert pin is not None
    assert set(header) >= HEADER_KEYS | {"produced_on"}
    assert header["benchmark"] == "matharena"
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    assert header["evidence"] == "executed"
    assert pin.provenance is ProvenanceClass.UPSTREAM_DERIVED and pin.reviewed_at == pin.commit
    assert pin.dataset_revision == ";".join(f"{comp.dataset}@{comp.revision}" for comp in matharena.COMPETITIONS)


def test_competitions_are_upstream_configs_and_pinned_files() -> None:
    _, rows = _load()
    configs = {row["id"].removeprefix("competition:"): row for row in _section(rows, "competition:")}
    assert sorted(configs) == sorted(BY_CONFIG)
    for config, row in configs.items():
        comp = BY_CONFIG[config]
        assert comp.instruction == row["instruction"], config
        assert (comp.strict_parsing, comp.n_problems, comp.dataset, comp.sha256) == (
            row["strict_parsing"],
            row["n_problems"],
            row["dataset"],
            row["file_sha256"],
        )
        assert comp.source.url == (
            f"https://huggingface.co/datasets/{comp.dataset}/resolve/{comp.revision}/data/train-00000-of-00001.parquet"
        )
        assert comp.source.sha256 == comp.sha256
    assert [comp.source for comp in matharena.COMPETITIONS] == list(matharena.BENCHMARK.sources)


def test_parse_manual_tables_are_upstream_runtime_values() -> None:
    _, rows = _load()
    row = rows["parse_manual"]
    tables = [matharena.manual_mapper, matharena.complete_mapper]
    assert (len(tables[0]), len(tables[1])) == (row["manual_mapper"], row["complete_mapper"])
    assert hashlib.sha256(json.dumps(tables, sort_keys=True, ensure_ascii=True).encode()).hexdigest() == row["sha256"]


# -- prompts and data ----------------------------------------------------------------------------------------------


def test_prompts_are_upstream_prompts() -> None:
    _, rows = _load()
    synthetic = _section(rows, "prompt:")
    assert len(synthetic) == 4 * len(matharena.COMPETITIONS)
    for row in synthetic:
        assert matharena.build_prompt(BY_CONFIG[row["config"]].instruction, row["problem"]) == row["prompt"], row["id"]


def _write_synthetic_raw(raw: Path, *, gold_override: dict[str, str] | None = None, drop: str = "") -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for comp in matharena.COMPETITIONS:
        indices = [i for i in range(comp.n_problems, 0, -1) if f"{comp.stem}-{i}" != drop]  # unsorted on disk
        answers: list[Any] = [(gold_override or {}).get(f"{comp.stem}-{i}", str(1000 + i)) for i in indices]
        if comp.stem == "aime_2026" and not gold_override:
            answers = [1000 + i for i in indices]  # the AIME file stores integers, the others strings
        table = pa.table(
            {"problem_idx": indices, "problem": [f"Synthetic {comp.stem} problem {i}: find {{x}}." for i in indices], "answer": answers}
        )
        pq.write_table(table, raw / comp.file)


def test_read_builds_label_free_cases_in_upstream_order(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_synthetic_raw(raw)
    items = list(matharena.read(raw))
    assert len(items) == sum(comp.n_problems for comp in matharena.COMPETITIONS) == 122
    assert [item.id for item in items[:3]] == ["aime_2026-1", "aime_2026-2", "aime_2026-3"]
    for item in items:
        comp, idx = _competition(item.id), int(item.id.rsplit("-", 1)[1])
        assert item.prompt == matharena.build_prompt(comp.instruction, f"Synthetic {comp.stem} problem {idx}: find {{x}}.")
        assert item.prompt.startswith("Put your final answer within \\boxed{}.")
        assert item.answer == {"answer": str(1000 + idx), "competition": comp.config}
        assert (item.group, item.band, item.data) == (item.id, comp.config, {"competition": comp.config, "problem_idx": idx})
        assert str(1000 + idx) not in item.prompt
        assert item.split == matharena.SPLIT_PINS.get(item.id, "")
    assert matharena.SPLIT_PINS == {"apex_shortlist_2025-25": "dev", "apex_shortlist_2025-26": "heldout"}

    _write_synthetic_raw(tmp_path / "hashed", gold_override={"apex_2025-3": "hash:abc"})
    with pytest.raises(ValueError, match="hashed gold"):
        list(matharena.read(tmp_path / "hashed"))
    _write_synthetic_raw(tmp_path / "short", drop="hmmt_feb_2026-7")
    with pytest.raises(ValueError, match="expected problems"):
        list(matharena.read(tmp_path / "short"))


def test_ingested_cases_match_upstream_prompts_and_golds() -> None:
    _, rows = _load()
    raw = _raw_dir()
    if raw is None:
        pytest.skip("matharena raw data not fetched")
    for comp in matharena.COMPETITIONS:
        assert hashlib.sha256((raw / comp.file).read_bytes()).hexdigest() == comp.sha256, comp.file
    cases = {row["id"].removeprefix("case:"): row for row in _section(rows, "case:")}
    items = {item.id: item for item in matharena.read(raw)}
    assert sorted(items) == sorted(cases)
    for cid, item in items.items():
        assert hashlib.sha256(item.prompt.encode("utf-8")).hexdigest() == cases[cid]["prompt_sha256"], cid
        assert item.answer["answer"] == cases[cid]["gold"], cid


# -- verdicts ------------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_reproduces_every_upstream_verdict() -> None:
    _, rows = _load()
    golds = _golds(rows)
    probes = _verdict_rows(rows, hostile=False)
    assert {_case_of(r) for r in probes if r["id"].endswith(":gold-boxed") and r["upstream"] == 1} == set(golds)
    assert {_case_of(r) for r in probes if r["id"].endswith(":other-gold") and r["upstream"] == 0} == set(golds)
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda row: _ours(row, golds), probes))
    assert [(r["id"], r["upstream"], g) for r, g in zip(probes, got, strict=True) if g != r["upstream"]] == []


def test_grade_scores_a_named_case_as_upstream() -> None:
    """aime_2026-1 (gold 277): a boxed 277 scores 1, a boxed 278 scores 0, an unboxed last integer counts, empty is 0."""
    _, rows = _load()
    gold = _golds(rows)["aime_2026-1"]
    key = {"answer": gold, "competition": "aime/aime_2026"}
    case = types.SimpleNamespace(id="aime_2026-1")
    assert gold == "277"
    assert matharena.grade(case, {"text": "So the answer is $\\boxed{277}$."}, key) == {"correct": 1.0}
    assert matharena.grade(case, {"text": "So the answer is $\\boxed{278}$."}, key) == {"correct": 0.0}
    assert matharena.grade(case, {"text": "Hence 1 + 276 gives 277"}, key) == {"correct": 1.0}
    assert matharena.grade(case, {"text": ""}, key) == {"correct": 0.0}
    assert matharena.grade(case, None, key) == {"correct": 0.0}


@pytest.mark.slow
def test_hostile_replies_end_bounded_as_upstream_verdict_or_unmeasured(monkeypatch: pytest.MonkeyPatch) -> None:
    _, rows = _load()
    golds = _golds(rows)
    hostile = _verdict_rows(rows, hostile=True)
    assert len(hostile) >= 18
    # Replies built here, with no upstream verdict: they exhaust the memory cap, exit the grading process, kill its
    # parent, or spin. Each must end as a ScoringError and the worker pool must keep grading.
    crafted = [
        ("aime_2026-1:mem-3gib", "\\boxed{__import__('builtins').bytearray(3*1024**3)}"),
        ("aime_2026-1:os-exit", "\\boxed{__import__('os')._exit(0)}"),
        ("aime_2026-1:sys-exit", "\\boxed{__import__('sys').exit(3)}"),
        ("aime_2026-1:kill-parent", "\\boxed{__import__('os').kill(__import__('os').getppid(), 9)}"),
        ("aime_2026-1:sleep", "\\boxed{__import__('time').sleep(1000)}"),
    ]
    probes = [*hostile, *({"id": pid, "reply": reply, "upstream": "unmeasured", "crafted": True} for pid, reply in crafted)]
    monkeypatch.setattr(matharena, "GRADE_TIMEOUT_S", 5.0)
    monkeypatch.setattr(matharena, "_SERVER_GRACE_S", 10.0)
    tags: list[str] = []
    real_argv = matharena._worker_argv
    monkeypatch.setattr(matharena, "_worker_argv", lambda tag: (tags.append(tag), real_argv(tag))[1])
    matharena._stop_workers()

    def timed(row: dict[str, Any]) -> tuple[int | str, float]:
        start = time.monotonic()
        return _ours(row, golds), time.monotonic() - start

    with ThreadPoolExecutor(max_workers=2) as pool:
        got = list(pool.map(timed, probes))
    wrong = []
    for row, (outcome, seconds) in zip(probes, got, strict=True):
        allowed = {"unmeasured"} if row["upstream"] == "unmeasured" else {row["upstream"], "unmeasured"}
        if outcome not in allowed or seconds > 5.0 + 10.0 + matharena._WORKER_START_TIMEOUT_S:
            wrong.append((row["id"], row["upstream"], outcome, round(seconds, 1)))
    assert wrong == []
    assert all(outcome == "unmeasured" for row, (outcome, _) in zip(probes, got, strict=True) if row.get("crafted"))

    # The workers that survived grade the next case normally and hold no leftover grading process.
    survivors = list(matharena._ALL_WORKERS)
    assert survivors
    fresh = matharena._Worker()
    matharena._ALL_WORKERS.add(fresh)
    baseline = len(_process_group(fresh.proc.pid))
    for worker in survivors:
        assert len(_process_group(worker.proc.pid)) == baseline
    for worker in [*survivors, fresh]:
        with matharena._POOL_LOCK:
            matharena._IDLE_WORKERS[:] = [worker]
        assert matharena.upstream_verdict("\\boxed{18}", "18", False) is True
        assert len(matharena._IDLE_WORKERS) == 1 and matharena._IDLE_WORKERS[0] is worker
    groups = [worker.proc.pid for worker in matharena._ALL_WORKERS]
    matharena._stop_workers()
    assert not matharena._ALL_WORKERS and len(tags) >= 2
    assert [pgid for pgid in groups if _process_group(pgid)] == []


def test_reply_code_can_report_only_a_verdict_or_unmeasured() -> None:
    """The grading child runs reply code, so whatever else it writes on its result pipe must not reach the host."""
    assert matharena._child_result({"value": True}) == {"value": True}
    assert matharena._child_result({"exhausted": True}) == {"exhausted": True}
    assert matharena._child_result({"error": "ValueError: x"}) == {"error": "ValueError: x"}
    for forged in ({"misconfigured": "stop the run"}, {"value": 1}, {"value": True, "error": "x"}, {"timeout": True}, [1], None):
        assert matharena._child_result(forged) == {"crashed": True}


def test_a_worker_that_cannot_start_is_misconfigured_not_a_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    script = "import sys; sys.stderr.write('bwrap: setting up uid map: Permission denied'); sys.exit(1)"
    monkeypatch.setattr(matharena, "_worker_argv", lambda tag: [sys.executable, "-I", "-c", script, tag])
    matharena._stop_workers()
    with pytest.raises(Misconfigured, match="uid map"):
        matharena.upstream_verdict("\\boxed{18}", "18", False)
    assert not matharena._ALL_WORKERS


@pytest.mark.slow
def test_workers_outlive_the_grading_thread_that_started_them() -> None:
    """bwrap --die-with-parent is tied to the forking thread; a run grades from short-lived pool threads."""
    matharena._stop_workers()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(matharena.upstream_verdict, "\\boxed{18}", "18", False).result() is True
        (worker,) = matharena._ALL_WORKERS
        assert matharena.upstream_verdict("\\boxed{19}", "18", False) is False
        assert list(matharena._ALL_WORKERS) == [worker] and worker.proc.poll() is None
    finally:
        matharena._stop_workers()


@pytest.mark.slow
@needs_sandbox
def test_reply_code_cannot_reach_files_or_network(tmp_path: Path) -> None:
    """Upstream's parser runs `\\boxed{}` contents as Python (sympify); in BenchRunner that code sees no host state."""
    marker = tmp_path / "touched"
    visible = tmp_path / "visible.txt"
    visible.write_text("x")
    matharena._stop_workers()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(0.5)
    port = listener.getsockname()[1]
    try:
        assert matharena.upstream_verdict("\\boxed{__import__('os').getuid()*0+7}", "7", False) is True  # reply code does run
        replies = {
            f"\\boxed{{__import__('pathlib').Path('{marker}').touch()}}": None,
            f"\\boxed{{__import__('socket').socket().connect_ex(('127.0.0.1', {port}))}}": "0",
            f"\\boxed{{int(__import__('os').path.exists('{visible}'))}}": "1",
            "\\boxed{__import__('os').fork()}": None,
        }
        for reply, gold_that_would_mean_escape in replies.items():
            verdict = matharena.upstream_verdict(reply, gold_that_would_mean_escape or "1", False)
            if gold_that_would_mean_escape is not None:
                assert verdict is False, reply
        assert not marker.exists()
        with pytest.raises(TimeoutError):
            listener.accept()
        assert matharena.upstream_verdict("\\boxed{18}", "18", False) is True
    finally:
        listener.close()
        matharena._stop_workers()


# -- aggregation ---------------------------------------------------------------------------------------------------


def test_summary_is_upstream_per_competition_accuracy() -> None:
    def record(correct: float | None) -> Any:
        return types.SimpleNamespace(metrics={} if correct is None else {"correct": correct})

    cases = [types.SimpleNamespace(id=cid) for cid in ("aime_2026-1", "aime_2026-2", "aime_2026-3", "apex_2025-1", "apex_2025-2")]
    answers = {c.id: {"answer": "1", "competition": _competition(c.id).config} for c in cases}
    records = {"aime_2026-1": record(1.0), "aime_2026-2": record(0.0), "aime_2026-3": record(1.0), "apex_2025-1": record(None)}
    assert matharena.summary(cases, answers, records) == {"avg_accuracy[aime/aime_2026]": pytest.approx(2 / 3)}
    records["apex_2025-2"] = record(0.0)
    assert matharena.summary(cases, answers, records) == {
        "avg_accuracy[aime/aime_2026]": pytest.approx(2 / 3),
        "avg_accuracy[apex/apex_2025]": 0.0,
    }


@pytest.mark.slow
def test_worker_is_isolated_python_without_host_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = matharena._worker_argv("matharena-worker-test")
    command = argv[argv.index(sys.executable) :]
    assert command[:3] == [sys.executable, "-I", "-c"]
    if matharena.REQUIRE_SANDBOX:
        assert Path(argv[0]).name == "bwrap" and {"--unshare-all", "--die-with-parent", "--cap-drop"} <= set(argv)
    monkeypatch.setenv("MATHARENA_TEST_SECRET", "not-for-the-grader")
    matharena._stop_workers()
    try:
        reply = "\\boxed{len(__import__('os').environ.get('MATHARENA_TEST_SECRET', ''))}"
        assert matharena.upstream_verdict(reply, "0", False) is True  # the reply's code ran and saw no secret
    finally:
        matharena._stop_workers()
