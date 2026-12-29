"""Unit and end-to-end tests for the content-addressed artifact store (`benchrunner.artifacts`)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner import artifacts, evaluate, grades, runner
from benchrunner.dataset import Case
from benchrunner.types import FunctionSolver, SolveResult, Status


def _make_har_trace(tag: str, approx_bytes: int = 3_000_000) -> list[dict[str, Any]]:
    """Build a realistic HAR-shaped `network_trace` (~3 MB) that encodes rapidly in unit tests."""
    chunk = (f"{tag}-" + ("abcdefghij" * 15_000))[:150_000]
    n_entries = max(1, approx_bytes // len(chunk))
    return [
        {
            "request": {"method": "GET", "url": f"http://localhost:7770/item/{tag}/{i}", "headers": []},
            "response": {"status": 200, "content": {"mimeType": "text/html", "size": len(chunk), "text": chunk}},
        }
        for i in range(n_entries)
    ]


def _make_screenshots(tag: str, approx_bytes: int = 1_500_000) -> list[str]:
    """Build a realistic `screenshots_b64` list (~1.5 MB) with 10 base64 frames."""
    frame_len = approx_bytes // 10
    prefix = f"iVBORw0KGgo{tag}"
    return [(prefix + ("A" * frame_len))[:frame_len] for _ in range(10)]


def test_webarena_30_case_run_offloads_har_dedups_and_grades_identically(tmp_path: Path) -> None:
    """Simulated 30-case WebArena-Verified run (~90 MB HAR inline) stays <100 KB in records.jsonl and grades verbatim."""
    # 10 distinct ~3 MB HAR traces shared across 30 cases -> ~90 MB inline, 10 deduplicated blobs on disk.
    har_pool = [_make_har_trace(f"har{i}", approx_bytes=3_000_000) for i in range(10)]
    expected_len = len(har_pool[0])
    seen_traces: dict[str, tuple[int, str]] = {}

    def _read(_raw: Path):
        for i in range(30):
            cid = f"task-{i:03d}"
            yield Case(id=cid, payload={"task_id": i, "har_idx": i % 10}, split="dev"), {"task_id": i, "tag": f"har{i % 10}"}

    def _grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
        assert isinstance(output, dict)
        upstream = output["upstream"]
        trace = upstream["network_trace"]
        assert isinstance(trace, list) and len(trace) == expected_len
        first_url = trace[0]["request"]["url"]
        assert f"/{answer['tag']}/0" in first_url
        seen_traces[case.id] = (len(trace), first_url)
        return {"success": 1.0 if upstream["submitted"] else 0.0}

    def _solve(case: Case, _data_root: Path) -> SolveResult:
        idx = int(case.payload["har_idx"])
        return SolveResult(
            output={
                "score": 1.0,
                "success": True,
                "ticks": 8,
                "trace": [{"tick": t, "choice": f"click_{t}", "note": "ok", "reward": 0.0, "done": t == 7} for t in range(8)],
                "upstream": {
                    "submitted": True,
                    "agent_response": {"task_type": "retrieve", "status": "SUCCESS", "retrieved_data": [case.id]},
                    "environment_urls": {"shopping": "http://localhost:7770"},
                    "network_trace": har_pool[idx],
                },
            }
        )

    bench = br.Benchmark(
        name="sim_webarena",
        area="Software and digital systems",
        kind=br.TaskKind.GENERATE,
        read=_read,
        grade=_grade,
        metric="success",
        scale=br.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
        sources=(),
    )
    br.ingest(bench, tmp_path)
    out = tmp_path / "run_wa"
    solver = FunctionSolver(name="sim-wa", generate_fn=_solve)
    br.run_portfolio([br.Selection(bench, tmp_path / "sim_webarena", out, split="dev")], solver, sim_workers=0)

    rec_path = out / "records.jsonl"
    assert rec_path.stat().st_size < 100_000, f"records.jsonl bloated to {rec_path.stat().st_size} bytes"

    # Exactly 10 deduplicated blobs under artifacts/ for 30 trials sharing 10 distinct HARs.
    blob_files = sorted((out / artifacts.ARTIFACTS_DIR).glob("*.json"))
    assert len(blob_files) == 10

    # Inline structure preserved on disk (fast metadata inspection without blob reads).
    compact_recs = runner.load_all(rec_path)
    assert len(compact_recs) == 30
    by_case = {r.case: r for r in compact_recs}
    sample_out = by_case["task-000"].output
    assert sample_out["score"] == 1.0
    assert sample_out["success"] is True
    assert sample_out["ticks"] == 8
    assert sample_out["upstream"]["submitted"] is True
    assert sample_out["upstream"]["agent_response"]["retrieved_data"] == ["task-000"]
    assert sample_out["upstream"]["environment_urls"] == {"shopping": "http://localhost:7770"}
    assert artifacts.is_artifact_ref(sample_out["upstream"]["network_trace"])

    # Grade through evaluate._grade_run -> verbatim hydrated network_trace + exact GradeBook join.
    scored = evaluate._grade_run(bench, tmp_path / "sim_webarena", out, grade_workers=1)
    assert scored.scoring_errors == 0
    assert scored.metrics["success"].mean == pytest.approx(1.0)
    assert len(seen_traces) == 30

    book = grades.GradeBook.load(out)
    for rec in compact_recs:
        joined = book.join(rec)
        assert joined.scoring_status is br.ScoringStatus.OK
        assert joined.metrics == {"success": 1.0}


def test_online_mind2web_33_case_run_offloads_screenshots_and_resolves(tmp_path: Path) -> None:
    """Simulated 33-case Online-Mind2Web run (~50 MB screenshots inline) stays <100 KB and resolves transparently."""
    shots_pool = [_make_screenshots(f"s{i}", approx_bytes=1_500_000) for i in range(11)]
    expected_frame_len = len(shots_pool[0][0])

    def _read(_raw: Path):
        for i in range(33):
            cid = f"om2w-{i:03d}"
            yield Case(id=cid, payload={"idx": i % 11}, split="dev"), {"tag": f"s{i % 11}"}

    def _grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
        upstream = output["upstream"]
        shots = upstream["screenshots_b64"]
        assert isinstance(shots, list) and len(shots) == 10
        assert all(len(s) == expected_frame_len for s in shots)
        assert shots[0].startswith(f"iVBORw0KGgo{answer['tag']}")
        assert upstream["action_history"] == ["goto https://example.com", "click #buy", "stop"]
        return {"success": 1.0}

    def _solve(case: Case, _data_root: Path) -> SolveResult:
        idx = int(case.payload["idx"])
        return SolveResult(
            output={
                "score": 0.0,
                "success": True,
                "ticks": 3,
                "trace": [{"tick": 0, "choice": "goto"}, {"tick": 1, "choice": "click"}, {"tick": 2, "choice": "stop"}],
                "upstream": {
                    "action_history": ["goto https://example.com", "click #buy", "stop"],
                    "screenshots_b64": shots_pool[idx],
                },
            }
        )

    bench = br.Benchmark(
        name="sim_om2w",
        area="Software and digital systems",
        kind=br.TaskKind.GENERATE,
        read=_read,
        grade=_grade,
        metric="success",
        scale=br.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
        sources=(),
    )
    br.ingest(bench, tmp_path)
    out = tmp_path / "run_om2w"
    br.run_portfolio([br.Selection(bench, tmp_path / "sim_om2w", out, split="dev")], FunctionSolver(name="sim-om2w", generate_fn=_solve), sim_workers=0)

    rec_path = out / "records.jsonl"
    assert rec_path.stat().st_size < 100_000
    assert len(list((out / artifacts.ARTIFACTS_DIR).glob("*.json"))) == 11

    compact = runner.load_all(rec_path)
    assert compact[0].output["upstream"]["action_history"] == ["goto https://example.com", "click #buy", "stop"]
    assert artifacts.is_artifact_ref(compact[0].output["upstream"]["screenshots_b64"])

    scored = evaluate._grade_run(bench, tmp_path / "sim_om2w", out, grade_workers=2)
    assert scored.scoring_errors == 0
    assert scored.metrics["success"].mean == pytest.approx(1.0)

    # load_all(..., resolve_artifacts=True) hydrates full screenshots verbatim.
    hydrated = {r.case: r for r in runner.load_all(rec_path, resolve_artifacts=True)}
    assert hydrated["om2w-000"].output["upstream"]["screenshots_b64"] == shots_pool[0]


def test_deduplication_and_canonical_key_ordering(tmp_path: Path) -> None:
    """Identical canonical JSON payloads (regardless of dict key order) deduplicate to one blob file."""
    v1 = {"b": [1, 2, 3], "a": "x" * 6_000}
    v2 = {"a": "x" * 6_000, "b": [1, 2, 3]}
    r1 = artifacts.write_blob(tmp_path, v1)
    r2 = artifacts.write_blob(tmp_path, v2)

    assert r1 == r2
    assert artifacts.is_artifact_ref(r1)
    files = list((tmp_path / artifacts.ARTIFACTS_DIR).glob("*.json"))
    assert len(files) == 1
    assert artifacts.read_blob(tmp_path, r1) == v1

    # Non-finite floats are rejected by canonical JSON encoding.
    with pytest.raises(ValueError):
        artifacts.write_blob(tmp_path, {"bad": float("nan")})


def test_tamper_and_path_traversal_rejection(tmp_path: Path) -> None:
    """Forged paths, symlinks, missing blobs, and corrupted bytes all fail loudly."""
    secret = tmp_path / "secret.json"
    secret.write_text('{"secret": true}', encoding="utf-8")

    # 1. Path traversal / malformed refs rejected by is_artifact_ref, read_blob, and resolve_value.
    fake_sha = "a" * 64
    bad_refs: list[dict[str, Any]] = [
        {artifacts.ARTIFACT_REF_KEY: {"sha256": fake_sha, "path": "../secret.json", "media_type": "application/json", "bytes": 16}},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": fake_sha, "path": str(secret), "media_type": "application/json", "bytes": 16}},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": fake_sha, "path": f"artifacts/{'b' * 64}.json", "media_type": "application/json", "bytes": 16}},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": "A" * 64, "path": f"artifacts/{'A' * 64}.json"}},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": "short", "path": "artifacts/short.json"}},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": fake_sha, "path": f"artifacts/{fake_sha}.json"}, "extra": 1},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": fake_sha, "path": f"artifacts/{fake_sha}.json", "bytes": True}},
        {artifacts.ARTIFACT_REF_KEY: {"sha256": fake_sha, "path": f"artifacts/{fake_sha}.json", "media_type": "text/plain"}},
    ]
    for bad in bad_refs:
        assert not artifacts.is_artifact_ref(bad)
        with pytest.raises(ValueError):
            artifacts.read_blob(tmp_path, bad)
        with pytest.raises(ValueError):
            artifacts.resolve_value({"upstream": {"network_trace": bad}}, tmp_path)

    # 2. Valid blob tampered in-place (same byte length -> SHA-256 mismatch).
    ref = artifacts.write_blob(tmp_path, {"payload": "hello-world-" + "z" * 5000})
    blob_path = tmp_path / ref[artifacts.ARTIFACT_REF_KEY]["path"]
    raw = blob_path.read_bytes()
    tampered = raw.replace(b"hello", b"HELLO", 1)
    assert len(tampered) == len(raw)
    blob_path.write_bytes(tampered)
    with pytest.raises(ValueError, match="digest mismatch"):
        artifacts.read_blob(tmp_path, ref)

    # 3. Size mismatch rejected.
    blob_path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="size mismatch"):
        artifacts.read_blob(tmp_path, ref)

    # 4. Symlink inside artifacts/ pointing outside rejected.
    sym_sha = hashlib.sha256(secret.read_bytes()).hexdigest()
    sym_path = tmp_path / artifacts.ARTIFACTS_DIR / f"{sym_sha}.json"
    sym_path.symlink_to(secret)
    sym_ref = {artifacts.ARTIFACT_REF_KEY: {"sha256": sym_sha, "path": f"artifacts/{sym_sha}.json", "bytes": secret.stat().st_size}}
    with pytest.raises(ValueError, match="symlink"):
        artifacts.read_blob(tmp_path, sym_ref)

    # 5. Missing blob raises FileNotFoundError.
    blob_path.unlink()
    with pytest.raises(FileNotFoundError):
        artifacts.read_blob(tmp_path, ref)


def test_offload_record_exchanges_meta_nested_refs_and_idempotency(tmp_path: Path) -> None:
    """Bulky fields in output, exchanges, meta, and nested dicts offload cleanly, stay idempotent, and resolve verbatim."""
    # Nested dict: child `screenshot_b64` offloads AND remaining sibling keys still exceed 16 KB -> nested ref!
    nested_parent = {
        "screenshot_b64": "B" * 5_000,
        **{f"k{i:03d}": "v" * 80 for i in range(250)},
    }
    rec = runner.Record(
        case="c-1",
        status=Status.ANSWERED,
        output={"score": 0.5, "nested": nested_parent, "big_text": "T" * 20_000},
        exchanges=({"role": "user", "image_b64": "I" * 6_000, "prompt": "hi"},),
        meta={"retries": 2, "har": [{"url": "http://x", "body": "H" * 5_000}]},
    )

    rec_path = tmp_path / "run_a" / "records.jsonl"
    compacted = runner.append_record(rec_path, rec)

    # Idempotent re-offload produces identical compacted record and zero extra writes.
    assert artifacts.offload_record(compacted, rec_path.parent) == compacted

    # Inline scalars remain directly accessible; bulky fields are refs.
    assert compacted.output["score"] == 0.5
    assert artifacts.is_artifact_ref(compacted.output["nested"])
    assert artifacts.is_artifact_ref(compacted.output["big_text"])
    assert compacted.exchanges[0]["prompt"] == "hi"
    assert artifacts.is_artifact_ref(compacted.exchanges[0]["image_b64"])
    assert compacted.meta["retries"] == 2
    assert artifacts.is_artifact_ref(compacted.meta["har"])

    # Transitive copy_referenced_artifacts copies both outer and inner nested blobs!
    dst_dir = tmp_path / "run_b"
    copied = artifacts.copy_referenced_artifacts([compacted], rec_path.parent, dst_dir)
    # 5 unique blobs: screenshot_b64 (inner), nested_parent (outer), big_text, image_b64, har.
    assert copied == 5

    # Full hydration from destination directory reproduces exact original record.
    hydrated = artifacts.resolve_record(compacted, dst_dir)
    assert hydrated.output == rec.output
    assert hydrated.exchanges == rec.exchanges
    assert hydrated.meta == rec.meta


def test_baseline_cache_preserves_artifacts_across_runs(tmp_path: Path) -> None:
    """Baseline cache store/seed copies referenced blobs so cached runs grade identically with zero re-execution."""
    calls = [0]
    big_har = _make_har_trace("cached", approx_bytes=500_000)

    def _baseline_work(case: Case) -> SolveResult:
        calls[0] += 1
        return SolveResult(
            output={
                "score": 1.0,
                "success": True,
                "ticks": 2,
                "upstream": {"submitted": True, "case": case.id, "network_trace": big_har},
            }
        )

    def _read(_raw: Path):
        for i in range(4):
            yield Case(id=f"bc-{i}", payload={"i": i}, split="dev"), {"i": i}

    def _grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
        assert output["upstream"]["case"] == case.id
        assert len(output["upstream"]["network_trace"]) == len(big_har)
        return {"success": 1.0}

    bench = br.Benchmark(
        name="cached_art",
        area="Test",
        kind=br.TaskKind.GENERATE,
        read=_read,
        grade=_grade,
        metric="success",
        scale=br.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
        baselines={"rule": _baseline_work},
        sources=(),
    )
    br.ingest(bench, tmp_path)
    cache_dir = tmp_path / ".baseline_cache"

    out1 = tmp_path / "run1"
    br.run_portfolio([br.Selection(bench, tmp_path / "cached_art", out1, split="dev", baseline="rule")], None, sim_workers=0, baseline_cache=cache_dir)
    assert calls[0] == 4
    assert len(list((out1 / artifacts.ARTIFACTS_DIR).glob("*.json"))) == 1

    out2 = tmp_path / "run2"
    br.run_portfolio([br.Selection(bench, tmp_path / "cached_art", out2, split="dev", baseline="rule")], None, sim_workers=0, baseline_cache=cache_dir)
    assert calls[0] == 4  # 100% cache hit!
    assert len(list((out2 / artifacts.ARTIFACTS_DIR).glob("*.json"))) == 1

    # Remove run1 entirely to prove out2 is completely self-contained.
    for p in (out1 / artifacts.ARTIFACTS_DIR).glob("*.json"):
        p.unlink()

    scored2 = br.judged(bench, tmp_path / "cached_art", out2)
    assert scored2.scoring_errors == 0
    assert scored2.metrics["success"].mean == pytest.approx(1.0)


def test_autopsy_and_check_handle_offloaded_artifacts_cleanly(tmp_path: Path) -> None:
    """`autopsy()` hydrates trace previews while summarizing giant blobs, and `check()` hydrates offloaded gold outputs."""
    long_trace = [
        {"tick": i, "choice": f"act_{i % 5}", "note": "step-detail-" + ("x" * 120), "reward": float(i == 149), "done": i == 149}
        for i in range(150)
    ]
    giant_har = _make_har_trace("autopsy", approx_bytes=300_000)

    def _read(_raw: Path):
        yield Case(id="ep-0", payload={"n": 1}, split="dev"), {"expected": "ok"}

    def _grade(_case: Case, output: Any, _answer: Any) -> dict[str, float]:
        if not isinstance(output, dict) or "trace" not in output:
            return {"score": 0.0}
        assert len(output["trace"]) == 150
        assert len(output["upstream"]["network_trace"]) == len(giant_har)
        return {"score": 1.0}

    def _gold(_answers: dict[str, Any]) -> FunctionSolver:
        def _solve(_case: Case, _data_root: Path) -> SolveResult:
            return SolveResult(
                output={
                    "score": 1.0,
                    "success": True,
                    "ticks": 150,
                    "trace": long_trace,
                    "upstream": {"submitted": True, "network_trace": giant_har},
                },
                exchanges=({"role": "assistant", "screenshot_b64": "S" * 10_000, "text": "done"},),
            )

        return FunctionSolver(name="gold", generate_fn=_solve)

    bench = br.Benchmark(
        name="autopsy_art",
        area="Test",
        kind=br.TaskKind.GENERATE,
        read=_read,
        grade=_grade,
        metric="score",
        scale=br.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
        gold_solver=_gold,
        sources=(),
    )
    br.ingest(bench, tmp_path)

    # 1. Run, score, and autopsy a dev run with both offloaded `trace` and offloaded `network_trace`.
    out = tmp_path / "run_aut"
    br.run_portfolio([br.Selection(bench, tmp_path / "autopsy_art", out, split="dev")], _gold({}), sim_workers=0)
    rec = runner.load_all(out / "records.jsonl")[0]
    assert artifacts.is_artifact_ref(rec.output["trace"])
    assert artifacts.is_artifact_ref(rec.output["upstream"]["network_trace"])

    br.judged(bench, tmp_path / "autopsy_art", out)
    text = evaluate.autopsy(bench, tmp_path / "autopsy_art", out, "ep-0")
    assert "episode_summary: ticks=150 trace_len=150 score=1.0 success=True unique_choices=5" in text
    assert "trace_preview" in text
    assert "omitted_steps" in text
    assert "<artifact artifacts/" in text
    assert "grade: score 1.0000" in text
    assert text.index("grade: score 1.0000") < text.index("raw episode_summary:")
    # Must NOT dump the 300 KB HAR or 10 KB screenshot inline into autopsy output!
    assert len(text) < 10_000

    # 2. `check()` hydrates offloaded gold output transparently.
    checks = evaluate.check(bench, tmp_path / "autopsy_art", tmp_path / "scratch_check", workers=1)
    assert all(c.passed for c in checks), checks

    # 3. Corrupting a blob during `_grade_run` surfaces as a ScoringError (never coerced to 0.0).
    har_ref = rec.output["upstream"]["network_trace"][artifacts.ARTIFACT_REF_KEY]["path"]
    har_file = out / har_ref
    har_file.write_bytes(b"X" * har_file.stat().st_size)
    regraded = evaluate._grade_run(bench, tmp_path / "autopsy_art", out, grade_workers=1, regrade=True)
    assert regraded.scoring_errors == 1
    assert "ep-0" not in regraded.values
