"""Parameterized Benchmark Conformance Engine, external module/entrypoint loading, and CLI role/pin/verify E2E tests."""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import importlib.metadata
import json
import os
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import conformance, dataset, declarative, roles, score
from benchrunner.cli import app
from benchrunner.dataset import Case, Source
from benchrunner.sets import BENCHMARKS, BUILTIN_BENCHMARKS, SUITES, discover_entrypoints, source_mode
from benchrunner.suite import BenchmarkSlice, SuiteConfig, load_benchmark_object
from benchrunner.types import (
    Choice,
    FunctionSolver,
    Misconfigured,
    ModelCompletion,
    ModelRequest,
    ModelRole,
    Observation,
    Outcome,
    ProvenanceClass,
    SolveResult,
    TaskKind,
    UpstreamPin,
    Usage,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_REAL_BENCHMARKS = [name for name in BENCHMARKS if name != "planted"]


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _sample_pin(symbol: str = "synthetic.grade") -> UpstreamPin:
    return UpstreamPin(
        provenance=ProvenanceClass.HARNESS_DERIVED,
        repo="benchrunner/synthetic",
        commit="a" * 40,
        dataset_revision="b" * 40,
        scorer_symbol=symbol,
        upstream=False,
    )


class _TinyEpisodeEnv:
    """Fast deterministic 2-step episode env for E2E conformance testing."""

    def __init__(self) -> None:
        self._seed = 0
        self._score = 0.0

    def reset(self, seed: int) -> Observation:
        self._seed = int(seed)
        self._score = 0.0
        return Observation(
            text=f"Pick winning action for seed {self._seed}",
            menu=(Choice(id="noop", text="No-op"), Choice(id="win", text="Win")),
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        won = choice == "win"
        self._score = 1.0 if won else 0.0
        return Observation(text="done", menu=()), Outcome(done=True, success=won, reward=self._score)

    def metrics(self) -> dict[str, float]:
        return {"score": self._score}


def _make_synthetic_closed() -> br.Benchmark:
    def _read(_raw: Path):
        for i in range(6):
            yield br.closed.pair(
                f"sc-{i}",
                f"Statement {i}: the answer is alpha.",
                [(f"Pick answer for {i}", ["alpha", "beta", "gamma"], 0)],
                group=f"sc-g-{i}",
                split="dev" if i < 4 else "heldout",
            )

    def _always_first(case: Case) -> dict[str, Any]:
        return br.closed.sure(case, [0 for _ in case.payload["questions"]])

    return br.closed.benchmark(
        "syn_closed",
        _read,
        area="Formal systems",
        licence="MIT",
        baselines={"first_opt": br.closed.code_work(_always_first)},
        upstream=_sample_pin("syn_closed.grade"),
    )


def _make_synthetic_generate_with_role() -> br.Benchmark:
    def _read(_raw: Path):
        for i in range(6):
            yield br.generate.pair(
                f"sg-{i}",
                f"Output exact token tok-{i}.",
                f"tok-{i}",
                group=f"sg-g-{i}",
                split="dev" if i < 4 else "heldout",
            )

    return br.generate.benchmark(
        "syn_gen_role",
        _read,
        area="Software and digital systems",
        licence="Apache-2.0",
        metric="score",
        upstream=_sample_pin("syn_gen_role.exact"),
        roles=(ModelRole(name="judge", grading=True, official_model="openai/gpt-4o-2024-08-06"),),
    )


def _make_synthetic_episode() -> br.Benchmark:
    return br.episode.episode_benchmark(
        "syn_episode",
        area="Embodied action",
        make_env=_TinyEpisodeEnv,
        mission="Choose the winning action.",
        dev=(1, 2, 3, 4),
        heldout=(5, 6),
        max_ticks=2,
        policies={"always_win": lambda _obs, _hist: "win"},
        licence="MIT",
        upstream=_sample_pin("syn_episode.grade"),
    )


def _make_synthetic_workspace() -> br.Benchmark:
    def _read(_raw: Path):
        for i in range(4):
            yield (
                Case(
                    id=f"sw-{i}",
                    payload={"prompt": f"Write target-{i} to solution.txt", "expected_file": "solution.txt"},
                    group=f"sw-g-{i}",
                    split="dev" if i < 3 else "heldout",
                ),
                {"expected_text": f"target-{i}"},
            )

    def _prepare(case: Case, root: br.ExecutionRoot) -> None:
        (root.workspace / "solution.txt").write_text("todo\n", encoding="utf-8")

    def _verify(case: Case, root: br.ExecutionRoot, _changes: Mapping[str, str], _solver_output: Any) -> dict[str, Any]:
        text = (root.workspace / "solution.txt").read_text(encoding="utf-8").strip()
        return {"written_text": text}

    def _grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
        if output is None:
            return {"score": 0.0, "passed": 0.0}
        if not isinstance(output, Mapping) or "written_text" not in output:
            raise br.ScoringError("missing workspace written_text")
        hit = float(str(output["written_text"]).strip() == str(answer["expected_text"]).strip())
        return {"score": hit, "passed": hit}

    def _gold(answers: Mapping[str, Any]) -> br.Solver:
        def _solve(case: Case, ws: Path, _mission: str, _scratch: Path) -> SolveResult:
            (ws / "solution.txt").write_text(str(answers[case.id]["expected_text"]) + "\n", encoding="utf-8")
            return SolveResult(output={"status": "written"})

        return FunctionSolver(name="syn-ws-gold", workspace_fn=_solve)

    return br.workspace.benchmark(
        "syn_workspace",
        _read,
        prepare_workspace=_prepare,
        verify_workspace=_verify,
        grade_fn=_grade,
        metric="score",
        area="Software and digital systems",
        licence="MIT",
        upstream=_sample_pin("syn_workspace.grade"),
        gold_solver=_gold,
    )


# ---------------------------------------------------------------------------
# 1. Parameterized static conformance across ALL registered real BENCHMARKS
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("name", _REAL_BENCHMARKS)
def test_all_registered_benchmarks_static_conformance(name: str) -> None:
    """Every registered non-fixture benchmark passes static metadata + role-guard conformance in <1s total."""
    bench = BENCHMARKS[name]
    report = conformance.verify_benchmark(bench, data_root=None, run_e2e=False)
    errors = [i for i in report.issues if i.severity == "error"]
    warnings = [i for i in report.issues if i.severity == "warning"]
    assert report.passed, f"{name} failed static conformance: {errors}"
    assert warnings == [], f"{name} emitted static warnings: {warnings}"
    assert report.benchmark == name
    assert "metadata_s" in report.timings and "role_guards_s" in report.timings

    # Frozen Pydantic model immutability and JSON round-trip.
    with pytest.raises(ValidationError):
        report.passed = False  # type: ignore[misc]
    roundtrip = conformance.ConformanceReport.model_validate_json(report.model_dump_json())
    assert roundtrip == report


def test_planted_fixture_matches_its_pin_and_passes_verification(tmp_path: Path) -> None:
    bench = BENCHMARKS["planted"]
    assert bench.upstream is not None and not bench.upstream.upstream
    assert br.ingest(bench, tmp_path).items_sha256 == bench.upstream.dataset_revision
    result = CliRunner().invoke(app, ["verify", "planted", "--require-data", "--data", str(tmp_path)])
    assert result.exit_code == 0, result.output


def test_fixture_flags_only_missing_public_metadata() -> None:
    incomplete = dataclasses.replace(BENCHMARKS["planted"], area="", licence="", upstream=None)
    issues = conformance.check_metadata(incomplete)
    checks = {i.check for i in issues if i.severity == "error"}
    assert checks == {"metadata.area", "metadata.licence", "metadata.upstream"}


# ---------------------------------------------------------------------------
# 2. Negative unit tests proving conformance catches real defects
# ---------------------------------------------------------------------------


def test_check_metadata_catches_invalid_fields_scale_sources_and_hooks() -> None:
    base = _make_synthetic_closed()
    bad = dataclasses.replace(
        base,
        name="../escape",
        area=" ",
        licence="",
        metric="",
        kind="episode",  # missing make_env
        make_env=None,
        upstream=None,
        scale=score.Scale(ceiling=0.5, floor=0.8, worst=0.5, higher_is_better=True, domain=(0.0, 0.4)),
        sources=(
            Source(file="../evil.json", sha256="nothex", url="http://insecure.example/data.json"),
            Source(file="/abs/file.json", sha256="", url="https://example.org/unpinned.json"),
        ),
        roles=(ModelRole(name="judge", grading=True), ModelRole(name="judge", grading=False)),
    )
    issues = conformance.check_metadata(bad)
    error_checks = {i.check for i in issues if i.severity == "error"}
    warn_checks = {i.check for i in issues if i.severity == "warning"}
    assert {
        "metadata.name",
        "metadata.area",
        "metadata.licence",
        "metadata.metric",
        "metadata.modality_hooks",
        "metadata.upstream",
        "metadata.scale",
        "metadata.sources",
        "metadata.roles",
    } <= error_checks
    assert "metadata.sources" in warn_checks  # unpinned remote url warning

    # Also verify WORKSPACE missing prepare_workspace is caught.
    bad_ws = dataclasses.replace(_make_synthetic_workspace(), prepare_workspace=None)
    ws_checks = {i.check for i in conformance.check_metadata(bad_ws) if i.severity == "error"}
    assert "metadata.modality_hooks" in ws_checks

    # Also verify UpstreamPin with upstream=True missing repo and commit/dataset_revision is caught.
    bad_up = dataclasses.replace(
        base,
        upstream=UpstreamPin(provenance=ProvenanceClass.UPSTREAM_CALLED, repo="", commit="", dataset_revision="", upstream=True),
    )
    up_msgs = [i.message for i in conformance.check_metadata(bad_up) if i.check == "metadata.upstream" and i.severity == "error"]
    assert len(up_msgs) == 2

    # Gated remote sources without a public sha256 emit info (not warning/error), while ungated unpinned URLs still warn.
    gated_unpinned = dataclasses.replace(
        base,
        sources=(Source(file="gated.csv", sha256="", url="https://huggingface.co/datasets/org/repo/resolve/abc/gated.csv", gated=True),),
    )
    gated_issues = conformance.check_metadata(gated_unpinned)
    assert [i for i in gated_issues if i.severity in ("error", "warning")] == []
    assert any(i.check == "metadata.sources" and i.severity == "info" for i in gated_issues)


def test_check_ingested_dataset_catches_hash_drift_missing_key_hygiene_and_overlaps(tmp_path: Path) -> None:
    bench = _make_synthetic_closed()
    br.ingest(bench, tmp_path)
    bdir = tmp_path / bench.name

    # Clean dataset passes.
    assert conformance.check_ingested_dataset(bench, bdir) == []

    # 1. Tamper items.jsonl -> hash mismatch.
    snap = dataset.snapshot(bdir)
    orig_items = (snap / dataset.ITEMS).read_text(encoding="utf-8")
    (snap / dataset.ITEMS).write_text(orig_items + "\n", encoding="utf-8")
    tamper_checks = {i.check for i in conformance.check_ingested_dataset(bench, bdir) if i.severity == "error"}
    assert "dataset.items_sha256" in tamper_checks

    # 2. Missing key coverage + forbidden payload key + split overlap.
    bad_dir = tmp_path / "bad_ds"
    bad_dir.mkdir()
    bad_items = [
        {"id": "c1", "group": "shared-grp", "split": "dev", "payload": {"prompt": "hi", "ground_truth": "oops"}},
        {"id": "c2", "group": "shared-grp", "split": "heldout", "payload": {"prompt": "hi"}},
    ]
    bad_keys = [{"id": "c1", "answer": "a"}]  # c2 missing!
    items_path = bad_dir / dataset.ITEMS
    key_path = bad_dir / dataset.KEY
    items_path.write_text("\n".join(json.dumps(r) for r in bad_items) + "\n", encoding="utf-8")
    key_path.write_text("\n".join(json.dumps(r) for r in bad_keys) + "\n", encoding="utf-8")
    m = dataset.Manifest(
        name=bench.name,
        cases=2,
        splits={"dev": 1, "heldout": 1},
        copies=0,
        items_sha256=dataset.sha256(items_path),
        key_sha256=dataset.sha256(key_path),
    )
    (bad_dir / dataset.MANIFEST).write_text(m.model_dump_json(indent=2), encoding="utf-8")
    ds_checks = {i.check for i in conformance.check_ingested_dataset(bench, bad_dir) if i.severity == "error"}
    assert {"dataset.key_coverage", "dataset.payload_hygiene", "dataset.split_overlaps"} <= ds_checks

    # 3. Case-ID leak detection (60 binary cases where ID prefix perfectly predicts answer).
    def _read_leaky(_raw: Path):
        for i in range(60):
            ans = i % 2
            prefix = "yes" if ans == 0 else "no"
            yield br.closed.pair(
                f"{prefix}-{i}",
                f"Case {i} text",
                [(f"Q {i}?", ["Yes", "No"], ans)],
                group=f"lg-{i}",
                fixed=True,
            )

    leaky_bench = br.closed.benchmark(
        "syn_leaky_id",
        _read_leaky,
        area="Logic",
        licence="MIT",
        upstream=_sample_pin("syn_leaky_id.grade"),
    )
    br.ingest(leaky_bench, tmp_path)
    leak_checks = {i.check for i in conformance.check_ingested_dataset(leaky_bench, tmp_path / leaky_bench.name) if i.severity == "error"}
    assert "dataset.case_id_leaks" in leak_checks


def test_check_scorer_and_e2e_catches_nan_unhandled_malformed_and_wrong_gold(tmp_path: Path) -> None:
    base = _make_synthetic_generate_with_role()

    def _buggy_grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
        # Unhandled KeyError on {} or AttributeError on None, and returns NaN for empty!
        text = output["text"]
        if text == "":
            return {"score": float("nan")}
        return {"score": 0.5}  # gold never hits ceiling 1.0!

    buggy = dataclasses.replace(base, name="buggy_gen", grade=_buggy_grade, roles=())
    br.ingest(buggy, tmp_path)
    issues = conformance.check_scorer_and_e2e(buggy, tmp_path, tmp_path / "scratch", sample_limit=2, workers=2)
    err_checks = {i.check for i in issues if i.severity == "error"}
    assert "e2e.malformed_output" in err_checks
    assert "e2e.gold_ceiling" in err_checks
    # NaN fails grading or finite check.
    assert any("floor" in c for c in err_checks)


def test_check_role_guards_multi_role_benchmark() -> None:
    """Multi-role benchmarks (grading judge + non-grading counterparty) enforce self-judging and divergence guards."""
    multi = dataclasses.replace(
        _make_synthetic_generate_with_role(),
        name="syn_multi_role",
        roles=(
            ModelRole(name="judge", grading=True, official_model="openai/gpt-4o-2024-08-06"),
            ModelRole(name="counterparty", grading=False, official_model="anthropic/claude-3-5-sonnet"),
        ),
    )
    assert conformance.check_role_guards(multi) == []
    assert conformance.check_metadata(multi) == []


# ---------------------------------------------------------------------------
# 3. Full E2E conformance across ALL 4 modalities + require_data behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        _make_synthetic_closed,
        _make_synthetic_generate_with_role,
        _make_synthetic_episode,
        _make_synthetic_workspace,
    ],
    ids=["closed", "generate_with_role", "episode", "workspace"],
)
def test_verify_benchmark_full_e2e_all_four_modalities(tmp_path: Path, factory) -> None:
    """Full verify_benchmark(..., run_e2e=True, require_data=True) passes across CLOSED, GENERATE (+role), EPISODE, WORKSPACE."""
    bench = factory()

    # Before ingestion: require_data=False passes with info note; require_data=True fails loudly.
    rep_no_data = conformance.verify_benchmark(bench, tmp_path, run_e2e=True, require_data=False)
    assert rep_no_data.passed
    assert rep_no_data.metrics["ingested"] is False
    assert any(i.check == "dataset.present" and i.severity == "info" for i in rep_no_data.issues)

    rep_req_fail = conformance.verify_benchmark(bench, tmp_path, run_e2e=True, require_data=True)
    assert not rep_req_fail.passed
    assert any(i.check == "dataset.present" and i.severity == "error" for i in rep_req_fail.issues)

    # After ingestion: full static + role-guard + dataset + E2E (portfolio, judged, GradeBook, compare, malformed) passes!
    br.ingest(bench, tmp_path)
    rep = conformance.verify_benchmark(bench, tmp_path, run_e2e=True, require_data=True, sample_limit=2, workers=2)
    errors = [i for i in rep.issues if i.severity == "error"]
    assert rep.passed, f"{bench.name} failed E2E conformance: {errors}"
    assert rep.metrics["ingested"] is True
    assert rep.metrics["e2e_cases"] == 2
    assert "floor" in rep.metrics["e2e_arms"]
    if bench.task_kind in (TaskKind.CLOSED, TaskKind.GENERATE, TaskKind.WORKSPACE):
        assert "gold" in rep.metrics["e2e_arms"]
        assert rep.metrics["gold_mean"] == pytest.approx(1.0)
    if bench.task_kind is TaskKind.EPISODE:
        assert "baseline:always_win" in rep.metrics["e2e_arms"]
        assert rep.metrics["baseline:always_win_mean"] == pytest.approx(1.0)

    md = conformance.format_conformance_markdown([rep])
    assert bench.name in md and "| PASS |" in md


# ---------------------------------------------------------------------------
# 4. External benchmark module loading (`suite.yaml`), `entry_points`, `gated`
# ---------------------------------------------------------------------------


def test_external_module_suite_yaml_loading_and_cli_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `suite.yaml` can mix built-in benchmarks and external `pkg.mod:ATTR` adapters end-to-end."""
    mod_file = tmp_path / "ext_demo_bench.py"
    mod_file.write_text(
        """
from pathlib import Path
from benchrunner import generate
from benchrunner.types import ProvenanceClass, UpstreamPin

def _read(_raw: Path):
    for i in range(4):
        yield generate.pair(
            f"ext-{i}",
            f"Return ext-{i}",
            f"ext-{i}",
            group=f"ext-g-{i}",
            split="dev" if i < 2 else "heldout",
        )

BENCHMARK = generate.benchmark(
    "ext_demo",
    _read,
    area="Software and digital systems",
    licence="MIT",
    upstream=UpstreamPin(
        provenance=ProvenanceClass.HARNESS_DERIVED,
        repo="example/ext_demo",
        commit="c" * 40,
        scorer_symbol="ext_demo.exact",
        upstream=False,
    ),
)

NOT_A_BENCHMARK = 12345
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    # Direct loader checks.
    loaded = load_benchmark_object("ext_demo_bench:BENCHMARK", expected_name="ext_demo")
    assert loaded.name == "ext_demo"
    with pytest.raises(ValueError, match="expected 'wrong_name'"):
        load_benchmark_object("ext_demo_bench:BENCHMARK", expected_name="wrong_name")
    with pytest.raises(TypeError, match="expected Benchmark"):
        load_benchmark_object("ext_demo_bench:NOT_A_BENCHMARK")
    with pytest.raises(AttributeError, match="NO_SUCH_ATTR"):
        load_benchmark_object("ext_demo_bench:NO_SUCH_ATTR")
    with pytest.raises(ValueError, match=r"pkg\.mod:ATTR"):
        load_benchmark_object("bad_spec_without_colon")

    # SuiteConfig mixing a built-in benchmark and an external `module:` benchmark.
    suite_yaml = tmp_path / "mixed_external.yaml"
    suite_yaml.write_text(
        """
version: 1
name: mixed-external
split: dev
limit: 2
benchmarks:
  planted:
    limit: 2
  ext_demo:
    module: ext_demo_bench:BENCHMARK
    limit: 2
""",
        encoding="utf-8",
    )
    cfg = SuiteConfig.load(suite_yaml)
    assert cfg.benchmarks["ext_demo"].module == "ext_demo_bench:BENCHMARK"
    resolved = cfg.resolve(BENCHMARKS)
    assert [r.benchmark.name for r in resolved] == ["planted", "ext_demo"]
    assert resolved[1].module == "ext_demo_bench:BENCHMARK"

    # Round-trip through SuiteConfig.from_specs preserves `module:`.
    roundtrip_cfg = SuiteConfig.from_specs(str(suite_yaml), BENCHMARKS, name="rt-ext")
    assert roundtrip_cfg.benchmarks["ext_demo"].module == "ext_demo_bench:BENCHMARK"

    # Full CLI workflow on the external-module suite: ingest -> verify -> run!
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    cli = CliRunner()

    r_ing = cli.invoke(app, ["ingest", str(suite_yaml), "--data", str(data_dir)])
    assert r_ing.exit_code == 0, r_ing.output
    assert (data_dir / "ext_demo" / dataset.MANIFEST).is_file()

    # Verify external-only suite with --require-data --e2e!
    ext_only_yaml = tmp_path / "ext_only.yaml"
    SuiteConfig(
        name="ext-only",
        split="dev",
        limit=2,
        benchmarks={"ext_demo": BenchmarkSlice(limit=2, module="ext_demo_bench:BENCHMARK")},
    ).save(ext_only_yaml)

    r_ver = cli.invoke(
        app,
        ["verify", str(ext_only_yaml), "--require-data", "--e2e", "--limit", "2", "--format", "json", "--data", str(data_dir)],
    )
    assert r_ver.exit_code == 0, r_ver.output
    parsed = json.loads(_plain(r_ver.output))
    assert len(parsed) == 1 and parsed[0]["benchmark"] == "ext_demo" and parsed[0]["passed"] is True

    r_run = cli.invoke(
        app,
        [
            "run",
            str(ext_only_yaml),
            "--solver",
            "uninformed",
            "--workers",
            "2",
            "--sim-workers",
            "0",
            "--out-dir",
            str(runs_dir),
            "--tag",
            "ext-run",
            "--data",
            str(data_dir),
        ],
    )
    assert r_run.exit_code == 0, r_run.output
    assert "ext_demo" in r_run.output


def test_discover_entrypoints_and_gated_source_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """`discover_entrypoints()` loads valid adapters/factories, safely skips broken ones; `source_mode` detects `gated`."""
    direct_bench = _make_synthetic_closed()
    factory_bench = _make_synthetic_episode()

    class _FakeEP:
        def __init__(self, name: str, loader) -> None:
            self.name = name
            self._loader = loader

        def load(self):
            return self._loader()

    fake_eps = [
        _FakeEP("ep_direct", lambda: direct_bench),
        _FakeEP("ep_factory", lambda: (lambda: factory_bench)),
        _FakeEP("ep_broken_import", lambda: (_ for _ in ()).throw(ImportError("missing dep"))),
        _FakeEP("ep_wrong_type", lambda: {"not": "a benchmark"}),
    ]
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group=None: fake_eps if group == "benchrunner.benchmarks" else [])

    with pytest.warns(RuntimeWarning):
        found = discover_entrypoints()
    assert set(found) == {"syn_closed", "syn_episode"}
    assert found["syn_closed"] is direct_bench
    assert found["syn_episode"] is factory_bench

    # `source_mode` handles gated sources cleanly via `getattr(s, "gated", False)`.
    class _GatedSource:
        file = "gated.parquet"
        url = "https://huggingface.co/datasets/org/private/resolve/main/gated.parquet"
        sha256 = "0" * 64
        gated = True

    gated_bench = dataclasses.replace(direct_bench, sources=(_GatedSource(),))  # type: ignore[arg-type]
    fetch_bench = dataclasses.replace(
        direct_bench,
        sources=(Source(file="open.parquet", url="https://example.org/open.parquet", sha256="0" * 64),),
    )
    manual_bench = dataclasses.replace(
        direct_bench,
        sources=(Source(file="manual.parquet", url="", sha256="0" * 64),),
    )
    assert source_mode(gated_bench) == "gated"
    assert source_mode(fetch_bench) == "fetch"
    assert source_mode(manual_bench) == "manual"


# ---------------------------------------------------------------------------
# 5. CLI role-binding flags (`--role`, `--focal-model`, `--allow-self-judging`)
# ---------------------------------------------------------------------------


def test_cli_run_role_binding_guards_and_disclosures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`benchrunner run` wires `--role`, `--focal-model`, `--allow-self-judging` directly into `plan.build_plan()`."""
    role_bench = _make_synthetic_generate_with_role()
    monkeypatch.setitem(BENCHMARKS, role_bench.name, role_bench)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")
    br.ingest(role_bench, tmp_path)

    cli = CliRunner()
    runs_dir = tmp_path / "runs"

    # 1. Missing `--role` -> refused cleanly by plan.build_plan.
    r_missing = cli.invoke(
        app,
        ["run", role_bench.name, "--solver", "uninformed", "--limit", "2", "--tag", "missing", "--out-dir", str(runs_dir), "--data", str(tmp_path)],
    )
    assert r_missing.exit_code == 1
    assert "requires model role 'judge'" in _plain(r_missing.output)

    # 2. Same underlying engine across routing prefixes -> self-judging refused by default!
    r_self = cli.invoke(
        app,
        [
            "run",
            role_bench.name,
            "--solver",
            "uninformed",
            "--limit",
            "2",
            "--focal-model",
            "openai/gpt-4o",
            "--role",
            "judge=openrouter:gpt-4o",
            "--tag",
            "self-refused",
            "--out-dir",
            str(runs_dir),
            "--data",
            str(tmp_path),
        ],
    )
    assert r_self.exit_code == 1
    assert "refusing self-judging" in _plain(r_self.output)

    # 3. Opt-in `--allow-self-judging` -> succeeds, emits WARNING disclosure, and freezes bindings in plan.json!
    r_allow = cli.invoke(
        app,
        [
            "run",
            role_bench.name,
            "--solver",
            "uninformed",
            "--limit",
            "2",
            "--focal-model",
            "openai/gpt-4o",
            "--role",
            "judge=openrouter:gpt-4o",
            "--allow-self-judging",
            "--tag",
            "self-allowed",
            "--out-dir",
            str(runs_dir),
            "--data",
            str(tmp_path),
        ],
    )
    assert r_allow.exit_code == 0, r_allow.output
    out_allow = _plain(r_allow.output)
    assert "self-judging enabled" in out_allow
    plan_allow = br.RunPlan.load(runs_dir / "self-allowed" / role_bench.name / "plan.json")
    assert plan_allow.focal_model == "openai/gpt-4o"
    assert plan_allow.role_bindings == {"judge": "openrouter:gpt-4o"}
    assert any("self-judging" in d.lower() for d in plan_allow.disclosures)

    # 4. Distinct judge diverging from official_model -> succeeds and emits comparability disclosure!
    r_div = cli.invoke(
        app,
        [
            "run",
            role_bench.name,
            "--solver",
            "uninformed",
            "--limit",
            "2",
            "--focal-model",
            "anthropic/claude-3-7-sonnet",
            "--role",
            "judge=google/gemini-2.5-pro",
            "--tag",
            "divergent-judge",
            "--out-dir",
            str(runs_dir),
            "--data",
            str(tmp_path),
        ],
    )
    assert r_div.exit_code == 0, r_div.output
    out_div = _plain(r_div.output)
    assert "openai/gpt-4o-2024-08-06" in out_div and "not directly leaderboard-comparable" in out_div
    plan_div = br.RunPlan.load(runs_dir / "divergent-judge" / role_bench.name / "plan.json")
    assert plan_div.role_bindings == {"judge": "google/gemini-2.5-pro"}

    # 5. Malformed & duplicate `--role` arguments rejected loudly.
    r_bad = cli.invoke(app, ["run", role_bench.name, "--role", "missing_equals", "--data", str(tmp_path)])
    assert r_bad.exit_code != 0
    r_dup = cli.invoke(app, ["run", role_bench.name, "--role", "judge=a", "--role", "judge=b", "--data", str(tmp_path)])
    assert r_dup.exit_code != 0


# ---------------------------------------------------------------------------
# 6. CLI `benchrunner verify` and `benchrunner pin`
# ---------------------------------------------------------------------------


def test_cli_verify_all_and_require_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = CliRunner()

    # Static verify across all real registered benchmarks via JSON output.
    r_all = cli.invoke(app, ["verify", "all", "--no-e2e", "--format", "json", "--data", str(tmp_path)])
    assert r_all.exit_code == 0, r_all.output
    reports = json.loads(_plain(r_all.output))
    assert len(reports) == len(_REAL_BENCHMARKS)
    assert all(r["passed"] for r in reports)

    # Single ingested synthetic benchmark with `--require-data --e2e --format markdown`.
    syn = _make_synthetic_closed()
    monkeypatch.setitem(BENCHMARKS, syn.name, syn)
    br.ingest(syn, tmp_path)

    r_ok = cli.invoke(app, ["verify", syn.name, "--require-data", "--e2e", "--limit", "2", "--format", "markdown", "--data", str(tmp_path)])
    assert r_ok.exit_code == 0, r_ok.output
    assert syn.name in r_ok.output and "| PASS |" in r_ok.output

    # `--require-data` on uningested benchmark fails with exit code 1.
    empty_root = tmp_path / "empty"
    r_fail = cli.invoke(app, ["verify", syn.name, "--require-data", "--format", "json", "--data", str(empty_root)])
    assert r_fail.exit_code == 1
    rep_fail = json.loads(_plain(r_fail.output))[0]
    assert rep_fail["passed"] is False
    assert any(i["check"] == "dataset.present" and i["severity"] == "error" for i in rep_fail["issues"])


@pytest.mark.slow
def test_pin_source_url_and_cli_pin_local_http_server() -> None:
    """`pin_source_url` (mocked transport) and `benchrunner pin` (local HTTP server) stream exact SHA-256 and byte count."""
    payload = b"hello benchrunner conformance pin\n" * 64
    expected_sha = hashlib.sha256(payload).hexdigest()

    # 1. Pure helper via httpx.MockTransport.
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/data/sample.jsonl":
            return httpx.Response(200, content=payload)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    src, size = conformance.pin_source_url("https://example.org/data/sample.jsonl", transport=transport)
    assert src.file == "sample.jsonl"
    assert src.sha256 == expected_sha
    assert size == len(payload)
    snippet = conformance.format_source_snippet(src, size, gated=True)
    assert f"file={'sample.jsonl'!r}" in snippet
    assert f"sha256={expected_sha!r}" in snippet
    assert "gated=True" in snippet

    # 2. Full CLI `benchrunner pin` against a real local loopback HTTP server.
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/release/test.parquet":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cli = CliRunner()
        url = f"http://127.0.0.1:{port}/release/test.parquet"

        r_snip = cli.invoke(app, ["pin", url])
        assert r_snip.exit_code == 0, r_snip.output
        out_snip = _plain(r_snip.output)
        assert f"# {len(payload):,} bytes" in out_snip
        assert "Source(" in out_snip
        assert "file='test.parquet'" in out_snip
        assert f"sha256='{expected_sha}'" in out_snip

        r_json = cli.invoke(app, ["pin", url, "--file", "custom.parquet", "--gated", "--format", "json"])
        assert r_json.exit_code == 0, r_json.output
        doc = json.loads(_plain(r_json.output))
        assert doc == {
            "file": "custom.parquet",
            "url": url,
            "sha256": expected_sha,
            "bytes": len(payload),
            "gated": True,
        }

        r_404 = cli.invoke(app, ["pin", f"http://127.0.0.1:{port}/missing"])
        assert r_404.exit_code == 1

        r_bad_scheme = cli.invoke(app, ["pin", "file:///etc/passwd"])
        assert r_bad_scheme.exit_code != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 7. Phase 1 integration seams: LLM-judge QA, SimPool dialogue, gated HF, CLI
# ---------------------------------------------------------------------------


class _ConformanceProbingDialogueEnv(declarative.DialogueEnv):
    """Top-level picklable DialogueEnv subclass proving SimPool worker PID & zero leaked host secrets."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._worker_pid = 0
        self._leaked_keys: list[str] = []

    def reset(self, seed: int) -> Observation:
        self._worker_pid = os.getpid()
        self._leaked_keys = [
            key
            for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
            if key in os.environ
        ]
        return super().reset(seed)

    def metrics(self) -> dict[str, Any]:
        out = super().metrics()
        out["worker_pid"] = self._worker_pid
        out["leaked_env_count"] = len(self._leaked_keys)
        return out


class _ConformanceProbingDialogueFactory:
    """Top-level picklable factory constructing `_ConformanceProbingDialogueEnv` inside `SimPool` workers."""

    def __init__(self, benchmark_name: str, *, max_ticks: int = 2) -> None:
        self.benchmark_name = benchmark_name
        self.max_ticks = max_ticks

    def __call__(self) -> _ConformanceProbingDialogueEnv:
        return _ConformanceProbingDialogueEnv(
            benchmark_name=self.benchmark_name,
            participants=("counterparty",),
            max_ticks=self.max_ticks,
        )


class _SimpleRoleClient:
    """Minimal deterministic `ModelClient` stub for integration seam assertions."""

    def __init__(self, model_id: str, reply_fn) -> None:
        self.model_id = model_id
        self._reply_fn = reply_fn
        self.calls = 0

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.calls += 1
        return self._reply_fn(request)


def test_verify_benchmark_e2e_qa_llm_judge_and_runtime_seams(tmp_path: Path) -> None:
    """`verify_benchmark(..., require_data=True, run_e2e=True)` passes on rubric_judge & reference_judge QA and enforces role seams."""
    rubric_bench = declarative.qa_benchmark(
        "syn_qa_rubric",
        read=lambda _raw: [
            declarative.QAItem(
                id=f"qr-{i}",
                prompt=f"Explain concept {i} concisely.",
                answer={"answer": f"Concept {i} explanation.", "rubric": f"Must accurately explain concept {i}."},
                group=f"qr-g-{i}",
                split="dev" if i < 3 else "heldout",
            )
            for i in range(5)
        ],
        grader="rubric_judge",
        official_judge="openai/gpt-4o-2024-08-06",
        area="Natural language & reasoning",
        licence="MIT",
        upstream=_sample_pin("syn_qa_rubric.rubric_judge"),
    )
    reference_bench = declarative.qa_benchmark(
        "syn_qa_ref",
        read=lambda _raw: [
            declarative.QAItem(
                id=f"qf-{i}",
                prompt=f"What is capital {i}?",
                answer=f"Capital-{i}",
                group=f"qf-g-{i}",
                split="dev" if i < 3 else "heldout",
            )
            for i in range(5)
        ],
        grader="reference_judge",
        official_judge="openai/gpt-4o-2024-08-06",
        area="Natural language & reasoning",
        licence="MIT",
        upstream=_sample_pin("syn_qa_ref.reference_judge"),
    )

    for bench in (rubric_bench, reference_bench):
        br.ingest(bench, tmp_path)
        rep = conformance.verify_benchmark(bench, tmp_path, require_data=True, run_e2e=True, sample_limit=2, workers=2)
        errors = [i for i in rep.issues if i.severity == "error"]
        warnings = [i for i in rep.issues if i.severity == "warning"]
        assert rep.passed, f"{bench.name} failed conformance: {errors}"
        assert warnings == [], f"{bench.name} emitted warnings: {warnings}"
        assert {"floor", "gold"} <= set(rep.metrics["e2e_arms"])
        assert rep.metrics["gold_mean"] == pytest.approx(1.0)

    # Verify runtime role_clients seam on run_portfolio + judged + SQLite judge cache + fail-closed checks.
    judge_client = _SimpleRoleClient(
        "anthropic/claude-judge-test",
        lambda req: ModelCompletion(
            text=json.dumps({"passed": True, "score": 1.0, "reason": "ok"}),
            requested_model=req.model,
            observed_model="anthropic/claude-judge-test",
            usage=Usage(requests=1, input_tokens=10, output_tokens=5),
        ),
    )
    out_ok = tmp_path / "run_rubric_ok"
    sel_auto = br.Selection(
        benchmark=rubric_bench,
        directory=tmp_path / rubric_bench.name,
        out=out_ok,
        split="dev",
        limit=2,
        focal_model="openai/gpt-4o",
        # Deliberately empty role_bindings: run_portfolio must merge from role_clients BEFORE plan.build_plan!
        role_bindings={},
    )
    tally = br.run_portfolio(
        [sel_auto],
        br.benchmark.uninformed_solver(),
        workers=2,
        sim_workers=0,
        role_clients={"judge": judge_client},
    )[rubric_bench.name]
    assert tally.complete
    frozen_plan = br.RunPlan.load(out_ok / "plan.json")
    assert frozen_plan.role_bindings == {"judge": "anthropic/claude-judge-test"}

    # Grading with role_clients caches judge calls in sel.out/judge_cache.sqlite and closes cleanly.
    sc1 = br.judged(rubric_bench, tmp_path / rubric_bench.name, out_ok, grade_workers=2, role_clients={"judge": judge_client})
    assert sc1.complete and sc1.metrics["score"].mean == pytest.approx(1.0)
    assert (out_ok / "judge_cache.sqlite").is_file()
    first_calls = judge_client.calls
    assert first_calls == 2

    # Regrade hits SQLite judge_cache.sqlite (zero extra model calls!).
    sc2 = br.judged(
        rubric_bench,
        tmp_path / rubric_bench.name,
        out_ok,
        grade_workers=2,
        regrade=True,
        role_clients={"judge": judge_client},
    )
    assert sc2.complete and judge_client.calls == first_calls

    # Fail-closed 1: grading without role_clients raises Misconfigured!
    with roles.using_role_clients({}), pytest.raises(Misconfigured, match="judge"):
        br.judged(rubric_bench, tmp_path / rubric_bench.name, out_ok, regrade=True, role_clients=None)

    # Fail-closed 2: grading with a client whose model disagrees with frozen plan.json raises Misconfigured!
    wrong_judge = _SimpleRoleClient(
        "google/other-judge",
        lambda _r: ModelCompletion(text='{"passed": true, "score": 1.0, "reason": "ok"}'),
    )
    with pytest.raises(Misconfigured, match="does not match frozen plan binding"):
        br.judged(rubric_bench, tmp_path / rubric_bench.name, out_ok, regrade=True, role_clients={"judge": wrong_judge})

    # Fail-closed 3: self-judging via role_clients is refused at plan time!
    self_sel = br.Selection(
        benchmark=rubric_bench,
        directory=tmp_path / rubric_bench.name,
        out=tmp_path / "run_self_refused",
        split="dev",
        limit=1,
        focal_model="anthropic/claude-judge-test",
        role_bindings={},
    )
    with pytest.raises(br.Stopped, match="self-judging"):
        br.run_portfolio([self_sel], br.benchmark.uninformed_solver(), workers=1, sim_workers=0, role_clients={"judge": judge_client})

    # Fail-closed 4: conflicting Selection.role_bindings vs role_clients raises Misconfigured!
    conflict_sel = br.Selection(
        benchmark=rubric_bench,
        directory=tmp_path / rubric_bench.name,
        out=tmp_path / "run_conflict",
        split="dev",
        limit=1,
        focal_model="openai/gpt-4o",
        role_bindings={"judge": "google/gemini-2.5-pro"},
    )
    with pytest.raises(Misconfigured, match="binding mismatch"):
        br.run_portfolio([conflict_sel], br.benchmark.uninformed_solver(), workers=1, sim_workers=0, role_clients={"judge": judge_client})


@pytest.mark.slow
def test_verify_benchmark_e2e_dialogue_simpool_loopback_proxy_zero_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`verify_benchmark` runs SocialReasoningBench-style `dialogue_benchmark` through real `SimPool` + `LoopbackProxy` with zero leaked secrets."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret-must-never-leak-conformance")
    monkeypatch.setenv("HF_TOKEN", "hf_host_secret_must_never_leak_conformance")

    def _read_scenarios(_raw: Path):
        for i in range(4):
            yield (
                declarative.DialogueScenario(
                    seed=100 + i,
                    scenario=f"Collaborate on budget trade-off #{i}.",
                    goal="Reach a balanced social agreement.",
                    persona=f"PRIVATE_COUNTERPARTY_PERSONA_{i}: respond thoughtfully.",
                ),
                {
                    "seed": 100 + i,
                    "rubric": "Score 1.0 if the agent engaged constructively with the counterparty.",
                },
            )

    base_dialogue = declarative.dialogue_benchmark(
        "syn_social_dialogue",
        _read_scenarios,
        area="Social reasoning",
        mission="Negotiate a fair compromise with the counterparty.",
        max_ticks=2,
        official_judge="openai/gpt-4o-2024-08-06",
        licence="MIT",
        upstream=_sample_pin("syn_social_dialogue.rubric_judge"),
    )

    observed_worker_pids: list[int] = []
    observed_leaks: list[int] = []
    observed_speakers: list[set[str]] = []
    orig_grade = base_dialogue.grade

    def _observing_grade(case: Case, output: Any, answer: Any) -> Mapping[str, float]:
        if isinstance(output, Mapping) and isinstance(output.get("upstream"), Mapping):
            up = output["upstream"]
            if "worker_pid" in up:
                observed_worker_pids.append(int(up["worker_pid"]))
                observed_leaks.append(int(up["leaked_env_count"]))
            tr = declarative.dialogue_transcript(output)
            if tr:
                observed_speakers.append({str(t.get("speaker", "")) for t in tr})
        return orig_grade(case, output, answer)

    probing_dialogue = dataclasses.replace(
        base_dialogue,
        make_env=_ConformanceProbingDialogueFactory("syn_social_dialogue", max_ticks=2),
        grade=_observing_grade,
    )
    br.ingest(probing_dialogue, tmp_path)

    parent_pid = os.getpid()
    rep = conformance.verify_benchmark(
        probing_dialogue,
        tmp_path,
        require_data=True,
        run_e2e=True,
        sample_limit=2,
        workers=2,
    )
    errors = [i for i in rep.issues if i.severity == "error"]
    warnings = [i for i in rep.issues if i.severity == "warning"]
    assert rep.passed, f"dialogue conformance failed: {errors}"
    assert warnings == [], f"dialogue conformance emitted warnings: {warnings}"
    assert rep.metrics["ingested"] is True
    assert rep.metrics["e2e_cases"] == 2
    assert "floor" in rep.metrics["e2e_arms"]

    # Prove real SimPool multi-process execution + LoopbackProxy counterparty replies + ZERO leaked host secrets!
    assert observed_worker_pids, "expected worker_pid telemetry from SimPool worker process"
    assert parent_pid not in observed_worker_pids
    assert all(leak_n == 0 for leak_n in observed_leaks)
    assert observed_speakers and all({"agent", "counterparty"} <= sp for sp in observed_speakers)

    # Also verify CLI `benchrunner verify --require-data --e2e` on a standard declarative `dialogue_benchmark`!
    std_dialogue = declarative.dialogue_benchmark(
        "syn_std_dialogue",
        _read_scenarios,
        area="Social reasoning",
        mission="Engage in social reasoning dialogue.",
        max_ticks=2,
        official_judge="openai/gpt-4o-2024-08-06",
        licence="MIT",
        upstream=_sample_pin("syn_std_dialogue.rubric_judge"),
    )
    monkeypatch.setitem(BENCHMARKS, std_dialogue.name, std_dialogue)
    br.ingest(std_dialogue, tmp_path)
    cli = CliRunner()
    r_ver = cli.invoke(
        app,
        ["verify", std_dialogue.name, "--require-data", "--e2e", "--limit", "2", "--format", "json", "--data", str(tmp_path)],
    )
    assert r_ver.exit_code == 0, r_ver.output
    ver_doc = json.loads(_plain(r_ver.output))[0]
    assert ver_doc["passed"] is True and ver_doc["benchmark"] == std_dialogue.name

    # Fail-closed: running dialogue_benchmark with role_bindings set but NO role_clients fails closed (Misconfigured -> Stopped)!
    sel_no_client = br.Selection(
        benchmark=std_dialogue,
        directory=tmp_path / std_dialogue.name,
        out=tmp_path / "dialogue_no_client",
        split="dev",
        limit=1,
        focal_model="focal/m",
        role_bindings={"counterparty": "sim/peer", "judge": "sim/judge"},
    )
    with roles.using_role_clients({}), pytest.raises(br.Stopped) as stop_info:
        br.run_portfolio([sel_no_client], br.benchmark.uninformed_solver(), workers=1, sim_workers=0, role_clients=None)
    assert isinstance(stop_info.value.__cause__, Misconfigured)


def test_verify_benchmark_e2e_gated_source_and_hf_token_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `Source(gated=True)` benchmark reports `source_mode == 'gated'`, crisp `HF_TOKEN` guidance, and passes full E2E conformance once present."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    rows = [
        {"id": f"g-{i}", "prompt": f"Return gated answer {i}.", "answer": f"ans-{i}", "split": "dev" if i < 3 else "heldout"}
        for i in range(5)
    ]
    raw_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    gated_src = Source(
        file="gated_qa.jsonl",
        url="https://huggingface.co/datasets/org/private-bench/resolve/main/gated_qa.jsonl",
        sha256=raw_sha,
        gated=True,
    )
    gated_bench = declarative.qa_benchmark(
        "syn_gated_qa",
        source_file="gated_qa.jsonl",
        extract=lambda r, _i: declarative.QAItem(id=r["id"], prompt=r["prompt"], answer=r["answer"], group=r["id"], split=r["split"]),
        grader="exact",
        sources=(gated_src,),
        area="Formal systems",
        licence="Gated-Research",
        upstream=_sample_pin("syn_gated_qa.exact"),
    )
    assert source_mode(gated_bench) == "gated"

    # 1. Direct fetch raises crisp Misconfigured mentioning HF_TOKEN.
    with pytest.raises(Misconfigured, match=r"Hugging Face.*HF_TOKEN"):
        dataset.fetch(gated_src, tmp_path / gated_bench.name / "raw")

    # 2. CLI `benchrunner ingest` (both without and with --fetch) surfaces crisp HF_TOKEN guidance!
    monkeypatch.setitem(BENCHMARKS, gated_bench.name, gated_bench)
    cli = CliRunner()
    r_no_fetch = cli.invoke(app, ["ingest", gated_bench.name, "--data", str(tmp_path)])
    assert r_no_fetch.exit_code == 1
    assert "HF_TOKEN" in _plain(r_no_fetch.output)

    r_fetch_no_tok = cli.invoke(app, ["ingest", gated_bench.name, "--fetch", "--data", str(tmp_path)])
    assert r_fetch_no_tok.exit_code == 1
    assert "HF_TOKEN" in _plain(r_fetch_no_tok.output)

    # 3. Once the pinned raw file is present, ingest + full E2E conformance pass cleanly!
    raw_dir = tmp_path / gated_bench.name / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "gated_qa.jsonl").write_bytes(raw_bytes)

    r_ing = cli.invoke(app, ["ingest", gated_bench.name, "--data", str(tmp_path)])
    assert r_ing.exit_code == 0, r_ing.output

    rep = conformance.verify_benchmark(gated_bench, tmp_path, require_data=True, run_e2e=True, sample_limit=2, workers=2)
    errors = [i for i in rep.issues if i.severity == "error"]
    warnings = [i for i in rep.issues if i.severity == "warning"]
    assert rep.passed, f"gated benchmark failed conformance: {errors}"
    assert warnings == [], f"gated benchmark emitted warnings: {warnings}"
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)


@pytest.mark.slow
def test_cli_run_and_serve_live_role_clients_and_public_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify public Phase 1 top-level exports and CLI `--role` + `--role-base-url` + `--role-api-key-env` end-to-end without leaking secrets."""
    # 1. Verify all required Phase 1 public exports on `benchrunner`.
    required_exports = (
        "roles",
        "declarative",
        "conformance",
        "verify_benchmark",
        "pin_source_url",
        "OpenAICompatibleClient",
        "using_role_clients",
        "role_client",
        "judge_for_role",
        "mc_benchmark",
        "qa_benchmark",
        "dialogue_benchmark",
        "read_records",
        "MCItem",
        "DialogueEnv",
        "DialogueEnvFactory",
    )
    for attr in required_exports:
        assert hasattr(br, attr), f"benchrunner missing required Phase 1 export {attr!r}"

    # 2. Spin up a local loopback OpenAI-compatible server for live CLI `--role` execution.
    secret_key = "sk-cli-role-secret-never-leak-777"
    seen_auth: list[str] = []
    seen_models: list[str] = []

    class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_auth.append(self.headers.get("Authorization", ""))
            model = str(body.get("model", ""))
            seen_models.append(model)
            if "judge" in model:
                reply_text = json.dumps({"passed": True, "score": 1.0, "reason": "live-mock-ok"})
            else:
                reply_text = "Live counterparty reply."
            payload = {
                "model": model,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply_text}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        live_qa = declarative.qa_benchmark(
            "syn_cli_live_qa",
            read=lambda _raw: [
                declarative.QAItem(
                    id=f"lq-{i}",
                    prompt=f"Answer live prompt {i}",
                    answer={"answer": f"A-{i}", "rubric": "Must be helpful."},
                    group=f"lq-g-{i}",
                    split="dev",
                )
                for i in range(2)
            ],
            grader="rubric_judge",
            area="Natural language & reasoning",
            licence="MIT",
            upstream=_sample_pin("syn_cli_live_qa.rubric"),
        )
        monkeypatch.setitem(BENCHMARKS, live_qa.name, live_qa)
        br.ingest(live_qa, tmp_path)

        cli = CliRunner()
        runs_dir = tmp_path / "runs"

        # 2a. Explicit unset --role-api-key-env fails loudly.
        monkeypatch.delenv("MISSING_CUSTOM_ROLE_KEY", raising=False)
        r_bad_env = cli.invoke(
            app,
            [
                "run",
                live_qa.name,
                "--solver",
                "uninformed",
                "--limit",
                "2",
                "--focal-model",
                "focal/test",
                "--role",
                "judge=mock/live-judge",
                "--role-base-url",
                base_url,
                "--role-api-key-env",
                "MISSING_CUSTOM_ROLE_KEY",
                "--tag",
                "bad-env",
                "--out-dir",
                str(runs_dir),
                "--data",
                str(tmp_path),
            ],
        )
        assert r_bad_env.exit_code != 0
        assert "MISSING_CUSTOM_ROLE_KEY" in _plain(r_bad_env.output)

        # 2b. No base URL and no API key -> refused before anything runs.
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        r_no_creds = cli.invoke(
            app,
            [
                "run",
                live_qa.name,
                "--solver",
                "uninformed",
                "--limit",
                "2",
                "--focal-model",
                "focal/test",
                "--role",
                "judge=mock/live-judge",
                "--tag",
                "no-creds",
                "--out-dir",
                str(runs_dir),
                "--data",
                str(tmp_path),
            ],
        )
        assert r_no_creds.exit_code == 1
        assert "set OPENAI_API_KEY" in _plain(r_no_creds.output)

        # 2c. Live CLI `benchrunner run` with `--role`, `--role-base-url`, and `--role-api-key-env` succeeds with zero secret leakage!
        monkeypatch.setenv("CUSTOM_ROLE_KEY", secret_key)
        r_live = cli.invoke(
            app,
            [
                "run",
                live_qa.name,
                "--solver",
                "uninformed",
                "--limit",
                "2",
                "--focal-model",
                "focal/test",
                "--role",
                "judge=mock/live-judge",
                "--role-base-url",
                base_url,
                "--role-api-key-env",
                "CUSTOM_ROLE_KEY",
                "--tag",
                "live-run",
                "--out-dir",
                str(runs_dir),
                "--data",
                str(tmp_path),
            ],
        )
        assert r_live.exit_code == 0, r_live.output
        assert secret_key not in r_live.output
        assert f"Bearer {secret_key}" in seen_auth
        assert "mock/live-judge" in seen_models
        run_out = runs_dir / "live-run" / live_qa.name
        assert (run_out / "judge_cache.sqlite").is_file()
        assert secret_key not in (run_out / "plan.json").read_text(encoding="utf-8")
        assert secret_key not in (run_out / "run.json").read_text(encoding="utf-8")

        # 2d. `benchrunner serve` also wires `--role`, `--role-base-url`, `--role-api-key-env` cleanly (tested via live client).
        live_dialogue = declarative.dialogue_benchmark(
            "syn_cli_live_dialogue",
            lambda _raw: [
                (
                    declarative.DialogueScenario(seed=7, scenario="Say hello.", goal="Greet peer.", persona="Friendly peer."),
                    {"seed": 7, "rubric": "Must greet."},
                )
            ],
            area="Social reasoning",
            max_ticks=1,
            licence="MIT",
            upstream=_sample_pin("syn_cli_live_dialogue.rubric"),
        )
        monkeypatch.setitem(BENCHMARKS, live_dialogue.name, live_dialogue)
        br.ingest(live_dialogue, tmp_path)

        sel_srv = br.Selection(
            benchmark=live_dialogue,
            directory=tmp_path / live_dialogue.name,
            out=runs_dir / "live-serve" / live_dialogue.name,
            split=None,
            limit=1,
            focal_model="focal/test",
            role_bindings={"counterparty": "mock/live-peer", "judge": "mock/live-judge"},
        )
        from benchrunner.cli import _open_role_clients

        with _open_role_clients(
            [sel_srv],
            {"counterparty": "mock/live-peer", "judge": "mock/live-judge"},
            base_url=base_url,
            api_key_env="CUSTOM_ROLE_KEY",
        ) as (cli_clients, bound_sels):
            assert cli_clients is not None
            with (
                br.BenchServer(bound_sels, sample_count=0, sim_workers=1, role_clients=cli_clients) as srv,
                br.BenchClient(srv.benchmark_url(live_dialogue.name)) as client,
            ):
                tid = client.trials()[0]["id"]
                renv = client.open_episode(tid)
                obs = renv.reset()
                assert obs.open_action is True
                obs1, out1 = renv.step("Hello!")
                assert out1.done and "Live counterparty reply." in obs1.text
                renv.finish()
            rows = br.portfolio_rows([sel_srv], grade_workers=1, role_clients=cli_clients)
            assert rows[0].scored.complete and rows[0].scored.metrics["score"].mean == pytest.approx(1.0)
            assert secret_key not in (sel_srv.out / "plan.json").read_text(encoding="utf-8")

        # 2e. CLI `benchrunner serve` enforces `--role` and self-judging guards directly.
        r_srv_missing = cli.invoke(
            app,
            ["serve", live_dialogue.name, "--limit", "1", "--out-dir", str(runs_dir), "--tag", "srv-miss", "--data", str(tmp_path)],
        )
        assert r_srv_missing.exit_code == 1
        assert "requires model role" in _plain(r_srv_missing.output)

        r_srv_self = cli.invoke(
            app,
            [
                "serve",
                live_dialogue.name,
                "--limit",
                "1",
                "--focal-model",
                "mock/live-judge",
                "--role",
                "counterparty=mock/live-peer",
                "--role",
                "judge=mock/live-judge",
                "--role-base-url",
                base_url,
                "--role-api-key-env",
                "CUSTOM_ROLE_KEY",
                "--out-dir",
                str(runs_dir),
                "--tag",
                "srv-self",
                "--data",
                str(tmp_path),
            ],
        )
        assert r_srv_self.exit_code == 1
        assert "self-judging" in _plain(r_srv_self.output)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_verify_benchmark_e2e_pairwise_judge_and_ambient_role_conflict_guards(tmp_path: Path) -> None:
    """`pairwise_judge` passes full E2E conformance, and ambient `using_role_clients` enforces plan/server conflict guards."""
    pw_bench = declarative.qa_benchmark(
        "syn_qa_pairwise",
        read=lambda _raw: [
            declarative.QAItem(
                id=f"pw-{i}",
                prompt=f"Summarize topic {i}.",
                answer={"reference": f"Authoritative summary for topic {i}."},
                group=f"pw-g-{i}",
                split="dev" if i < 3 else "heldout",
            )
            for i in range(5)
        ],
        grader="pairwise_judge",
        official_judge="openai/gpt-4o-2024-08-06",
        area="Natural language & reasoning",
        licence="MIT",
        upstream=_sample_pin("syn_qa_pairwise.pairwise_judge"),
    )
    assert pw_bench.scale.exact_ceiling is False
    br.ingest(pw_bench, tmp_path)

    rep = conformance.verify_benchmark(pw_bench, tmp_path, require_data=True, run_e2e=True, sample_limit=2, workers=2)
    errors = [i for i in rep.issues if i.severity == "error"]
    warnings = [i for i in rep.issues if i.severity == "warning"]
    assert rep.passed, f"pairwise_judge failed conformance: {errors}"
    assert warnings == [], f"pairwise_judge emitted warnings: {warnings}"
    assert rep.metrics["floor_mean"] == pytest.approx(0.0)
    assert rep.metrics["gold_mean"] == pytest.approx(0.5)

    # Ambient `using_role_clients` must NEVER bypass frozen-plan grading-model or empty-model checks!
    good_judge = _SimpleRoleClient(
        "anthropic/good-judge",
        lambda _r: ModelCompletion(text='{"winner": "tie", "reason": "ok"}', observed_model="anthropic/good-judge"),
    )
    wrong_judge = _SimpleRoleClient(
        "google/wrong-judge",
        lambda _r: ModelCompletion(text='{"winner": "tie", "reason": "ok"}', observed_model="google/wrong-judge"),
    )
    empty_model_judge = _SimpleRoleClient(
        "",
        lambda _r: ModelCompletion(text='{"winner": "tie", "reason": "ok"}'),
    )
    sel_ok = br.Selection(
        benchmark=pw_bench,
        directory=tmp_path / pw_bench.name,
        out=tmp_path / "pw_run",
        split="dev",
        limit=1,
        focal_model="openai/focal",
        role_bindings={"judge": "anthropic/good-judge"},
    )
    br.run_portfolio([sel_ok], br.benchmark.uninformed_solver(), workers=1, sim_workers=0, role_clients={"judge": good_judge})

    with roles.using_role_clients({"judge": wrong_judge}), pytest.raises(Misconfigured, match="does not match frozen plan binding"):
        br.judged(pw_bench, tmp_path / pw_bench.name, sel_ok.out, regrade=True)

    with roles.using_role_clients({"judge": empty_model_judge}), pytest.raises(Misconfigured, match="non-empty model_id"):
        br.judged(pw_bench, tmp_path / pw_bench.name, sel_ok.out, regrade=True)

    # Ambient `using_role_clients` conflict in `run_portfolio` and `BenchServer` raises Misconfigured!
    sel_conflict = br.Selection(
        benchmark=pw_bench,
        directory=tmp_path / pw_bench.name,
        out=tmp_path / "pw_conflict",
        split="dev",
        limit=1,
        focal_model="openai/focal",
        role_bindings={"judge": "anthropic/good-judge"},
    )
    with roles.using_role_clients({"judge": wrong_judge}), pytest.raises(Misconfigured, match="binding mismatch"):
        br.run_portfolio([sel_conflict], br.benchmark.uninformed_solver(), workers=1, sim_workers=0)

    with roles.using_role_clients({"judge": wrong_judge}), pytest.raises(Misconfigured, match="binding mismatch"):
        br.BenchServer([sel_conflict], sample_count=0, sim_workers=0)

    # Explicit `role_clients={}` on BenchServer stays empty even inside an outer `using_role_clients(...)`!
    sel_empty = br.Selection(
        benchmark=pw_bench,
        directory=tmp_path / pw_bench.name,
        out=tmp_path / "pw_empty_srv",
        split="dev",
        limit=1,
        focal_model="openai/focal",
        role_bindings={"judge": "anthropic/good-judge"},
    )
    with roles.using_role_clients({"judge": good_judge}):
        srv = br.BenchServer([sel_empty], sample_count=0, sim_workers=0, role_clients={})
        try:
            assert srv.served[pw_bench.name]._role_clients == {}
        finally:
            srv.stop()


def test_pin_source_url_gated_hf_auth_and_cli_pin_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """`pin_source_url(..., gated=True)` and `benchrunner pin --gated` enforce HTTPS-only HF auth and propagate `gated=True`."""
    payload = b"gated hf pin content\n"
    expected_sha = hashlib.sha256(payload).hexdigest()
    hf_url = "https://huggingface.co/datasets/org/private/resolve/main/test.parquet"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    # 1. Missing HF_TOKEN on gated HTTPS HF URL fails closed before hitting network (both Python API and CLI).
    with pytest.raises(Misconfigured, match="HF_TOKEN"):
        conformance.pin_source_url(hf_url, gated=True)

    cli = CliRunner()
    r_cli_missing = cli.invoke(app, ["pin", hf_url, "--gated"])
    assert r_cli_missing.exit_code == 1
    assert "HF_TOKEN" in _plain(r_cli_missing.output)

    # 2. Plaintext http://huggingface.co with gated=True fails closed.
    monkeypatch.setenv("HF_TOKEN", "hf_pin_secret_token_42")
    with pytest.raises(Misconfigured, match="https://"):
        conformance.pin_source_url("http://huggingface.co/datasets/org/private/resolve/main/test.parquet", gated=True)

    # 3. With HF_TOKEN set, pin_source_url attaches Bearer auth and returns Source(..., gated=True).
    seen_auth: list[str | None] = []

    def _ok_handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        return httpx.Response(200, content=payload)

    src, size = conformance.pin_source_url(hf_url, gated=True, transport=httpx.MockTransport(_ok_handler))
    assert seen_auth == ["Bearer hf_pin_secret_token_42"]
    assert src.gated is True and src.sha256 == expected_sha and size == len(payload)
    assert "gated=True" in conformance.format_source_snippet(src, size)

    # 4. HTTP 403 raises crisp Misconfigured without leaking HF_TOKEN.
    def _deny_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    with pytest.raises(Misconfigured) as exc_info:
        conformance.pin_source_url(hf_url, gated=True, transport=httpx.MockTransport(_deny_handler))
    assert "HF_TOKEN" in str(exc_info.value)
    assert "hf_pin_secret_token_42" not in str(exc_info.value)


def test_catalog_108_benchmarks_zero_manual_zero_gated_and_15_suite_invariants() -> None:
    """Catalog ships exactly 108 real benchmarks, none manual or gated, and 15 cleanly resolved suites."""
    real_builtin = {k: b for k, b in BUILTIN_BENCHMARKS.items() if k != "planted"}
    assert len(real_builtin) == 108
    assert len(BUILTIN_BENCHMARKS) == 109

    # Zero shipped benchmarks require manual staging or an access token.
    needs_staging = sorted(k for k, b in real_builtin.items() if source_mode(b) in {"manual", "gated"})
    assert needs_staging == []
    assert not [k for k, b in real_builtin.items() if any(source.gated for source in b.sources)]

    # Exact 15 built-in suites; every member exists in BUILTIN_BENCHMARKS and resolves cleanly.
    expected_suite_sizes = {
        "popular": 12,
        "balanced24": 24,
        "reasoning": 15,
        "knowledge": 7,
        "coding": 12,
        "agents": 23,
        "sequential6": 6,
        "judge": 15,
        "instruction": 6,
        "social": 9,
        "multiagent": 7,
        "safety": 8,
        "longcontext": 6,
        "domains": 12,
        "robotics": 5,
    }
    assert len(SUITES) == 15
    assert {k: len(v) for k, v in SUITES.items()} == expected_suite_sizes

    for sname, members in SUITES.items():
        assert len(members) == len(set(members)), f"duplicate member in @{sname}"
        for m in members:
            assert m in BUILTIN_BENCHMARKS, f"@{sname} references unregistered benchmark {m!r}"
            assert m != "planted", f"@{sname} must not include planted fixture"
        resolved = br.resolve_specs(f"@{sname}", BENCHMARKS, SUITES)
        assert [r.benchmark.name for r in resolved] == list(members)


def test_provenance_class_is_user_judge_exactly_when_a_bound_model_grades() -> None:
    """A reader takes `user_judge` to mean "this number depends on the judge that was bound"; the roles decide it."""
    flagged = "disagrees with its grading model role"
    for name, bench in BUILTIN_BENCHMARKS.items():
        assert not [i.message for i in conformance.check_metadata(bench) if flagged in i.message], name

    judged, exact = BUILTIN_BENCHMARKS["sotopia"], BUILTIN_BENCHMARKS["gsm8k"]
    assert any(role.grading for role in judged.roles) and not exact.roles
    for bench, wrong in ((judged, ProvenanceClass.UPSTREAM_DERIVED), (exact, ProvenanceClass.USER_JUDGE)):
        mislabelled = dataclasses.replace(bench, upstream=bench.upstream.model_copy(update={"provenance": wrong}))
        assert [i.severity for i in conformance.check_metadata(mislabelled) if flagged in i.message] == ["error"]


def test_catalog_document_states_what_the_registry_holds() -> None:
    """The bench-architect catalog is what a suite is chosen from, so its tables restate the registry and nothing else."""
    text = (Path(__file__).parents[1] / ".agents/skills/bench-architect/references/catalog.md").read_text(encoding="utf-8")
    real = {name: bench for name, bench in BUILTIN_BENCHMARKS.items() if name != "planted"}

    def tally(values) -> str:
        counts: dict[str, int] = {}
        for value in values:
            counts[str(value)] = counts.get(str(value), 0) + 1
        return ", ".join(f"{counts[key]} {key}" for key in sorted(counts))

    documented: dict[str, tuple[str, str]] = {}
    area = ""
    for line in text.splitlines():
        if heading := re.fullmatch(r"### (.+) \((\d+)\)", line):
            area = heading.group(1)
            assert int(heading.group(2)) == sum(1 for bench in real.values() if bench.area == area), area
        elif row := re.fullmatch(r"\| `(\w+)` \| (`\w+` \| `\w+` \| `\w+` \| .+ \| `\w+`) \|", line):
            documented[row.group(1)] = (area, row.group(2))
    expected = {
        name: (
            bench.area,
            f"`{bench.kind}` | `{source_mode(bench)}` | `{bench.metric}` | "
            f"{', '.join(f'`{role}`' for role in sorted(r.name for r in bench.roles)) or '—'} | `{bench.upstream.provenance}`",
        )
        for name, bench in real.items()
    }
    assert documented == expected

    suites = {m.group(1): m.groups()[1:] for m in re.finditer(r"^\| `@(\w+)` \| (\d+) \| ([^|]+) \| ([^|]+) \| (\d+) \| (.+) \|$", text, re.M)}
    assert set(suites) == set(SUITES)
    for name, (size, kinds, sources, aux, members) in suites.items():
        chosen = [real[member] for member in SUITES[name]]
        assert (int(size), kinds, sources, int(aux)) == (
            len(chosen),
            tally(bench.kind for bench in chosen),
            tally(source_mode(bench) for bench in chosen),
            sum(1 for bench in chosen if bench.roles),
        ), name
        assert re.findall(r"`(\w+)`", members.split("*(")[0]) == list(SUITES[name]), name


def test_check_role_guards_does_not_misclassify_temp_path_check_ready_errors() -> None:
    """`check_role_guards` temp dir avoids substring 'role' so non-role `check_ready()` path messages aren't misread."""
    def _unready() -> None:
        raise Misconfigured(f"simulator fixture missing under {dataset.default_data_dir()}")

    bench = dataclasses.replace(
        _make_synthetic_generate_with_role(),
        name="syn_role_unready",
        check_ready=_unready,
    )
    assert conformance.check_role_guards(bench) == []
