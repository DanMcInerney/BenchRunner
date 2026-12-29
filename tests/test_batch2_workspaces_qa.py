"""Fast, 100%-offline CI tests for Batch 2b: 3 WORKSPACE + 5 Long Context & Multi-Hop QA benchmarks.

Covers all 8 benchmarks:
- WORKSPACE (`fetch`): `swebench_verified`, `swebench_multilingual`, `aider_polyglot`
- Long Context & Multi-Hop QA (`fetch`): `frames` (LLM-as-a-judge), `hotpotqa`, `musique`, `drop`, `longbench_v2`
"""

from __future__ import annotations

import csv
import dataclasses
import json
import shutil
import subprocess
import sys
import sysconfig
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchrunner import benchmark, conformance, dataset, judge, plan, sandbox, workspace
from benchrunner.sandbox import ExecutionRoot, worker_env
from benchrunner.sets import (
    aider_polyglot,
    drop,
    frames,
    hotpotqa,
    longbench_v2,
    musique,
    source_mode,
    swebench_lite,
    swebench_multilingual,
    swebench_verified,
)
from benchrunner.types import (
    CleanupStatus,
    FunctionSolver,
    ModelCompletion,
    ModelRequest,
    ScoringError,
    SolveResult,
    TaskKind,
    Usage,
)

WORKSPACE_BENCHMARKS = (
    swebench_verified.BENCHMARK,
    swebench_multilingual.BENCHMARK,
    aider_polyglot.BENCHMARK,
)

QA_MC_BENCHMARKS = (
    frames.BENCHMARK,
    hotpotqa.BENCHMARK,
    musique.BENCHMARK,
    drop.BENCHMARK,
    longbench_v2.BENCHMARK,
)

ALL_BATCH2B_BENCHMARKS = (*WORKSPACE_BENCHMARKS, *QA_MC_BENCHMARKS)


def _with_fixture_hashes(bench: benchmark.Benchmark, raw_dir: Path) -> benchmark.Benchmark:
    """Bind `bench.sources` to local fixture SHA-256s without mutating module-level pinned constants."""
    updated = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        if (raw_dir / src.file).is_file()
        else src
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=updated)


# -- Fixture writers matching exact upstream schemas --------------------------------------


def _write_swebench_verified_fixture(root: Path) -> Path:
    raw = root / "swebench_verified" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    diffs = ("<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours")
    rows = []
    for i in range(10):
        rows.append(
            {
                "repo": "pallets/flask" if i % 2 == 0 else "sympy/sympy",
                "instance_id": f"acme__repo-{1000 + i}",
                "base_commit": f"{i:040x}",
                "patch": f"diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = {i}\n+x = {i + 1}\n",
                "test_patch": "diff --git a/tests/test_app.py b/tests/test_app.py\n--- a/tests/test_app.py\n+++ b/tests/test_app.py\n@@ -1 +1 @@\n-assert True\n+assert x > 0\n",
                "problem_statement": f"Fix calculation bug #{i} in core module.",
                "hints_text": f"Private hint {i} must never leak.",
                "created_at": "2024-01-01T00:00:00Z",
                "version": "1.0",
                "FAIL_TO_PASS": [f"tests/test_app.py::test_fix_{i}"],
                "PASS_TO_PASS": ["tests/test_app.py::test_existing"],
                "environment_setup_commit": f"{(i + 100):040x}",
                "difficulty": diffs[i % len(diffs)],
                # SWE-bench v5 rows carry the harness inputs (eval_script, image, log_parser, eval_type).
                "eval_script": "#!/bin/bash\n: '>>>>> Start Test Output'\npytest -rA tests/test_app.py\n: '>>>>> End Test Output'\n",
                "image": f"swebench/sweb.eval.x86_64.acme_1776_repo-{1000 + i}:latest",
                "log_parser": "parse_log_pytest",
                "eval_type": "pass_and_fail",
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), raw / "test.parquet")
    return raw


def _write_swebench_multilingual_fixture(root: Path) -> Path:
    raw = root / "swebench_multilingual" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    specs = [
        ("apache/druid", "parse_log_maven"),
        ("tokio-rs/tokio", "parse_log_cargo"),
        ("gin-gonic/gin", "parse_log_gotest"),
        ("preactjs/preact", "parse_log_karma"),
        ("vuejs/core", "parse_log_vitest"),
        ("redis/redis", "parse_log_redis"),
        ("fmtlib/fmt", "parse_log_googletest"),
        ("laravel/framework", "parse_log_phpunit"),
        ("rubocop/rubocop", "parse_log_rspec_transformed_json"),
    ]
    rows = []
    for i, (repo, parser) in enumerate(specs):
        rows.append(
            {
                "base_commit": f"{(i + 1):040x}",
                "created_at": "2024-02-01 00:00:00",
                "eval_type": "pass_and_fail",
                "image": f"swebench/sweb.eval.x86_64.repo-{i}:latest",
                "instance_id": f"{repo.replace('/', '__')}-{i}",
                "log_parser": parser,
                "repo": repo,
                "version": f"v{i}",
                "patch": f"diff --git a/src/lib.txt b/src/lib.txt\n--- a/src/lib.txt\n+++ b/src/lib.txt\n@@ -1 +1 @@\n-old {i}\n+new {i}\n",
                "test_patch": "diff --git a/tests/test_lib.txt b/tests/test_lib.txt\n--- a/tests/test_lib.txt\n+++ b/tests/test_lib.txt\n@@ -1 +1 @@\n-t0\n+t1\n",
                "eval_script": "#!/bin/bash\n: '>>>>> Start Test Output'\nrun_tests --all\n: '>>>>> End Test Output'\n",
                "problem_statement": f"Resolve multilingual issue #{i} in {repo}.",
                "hints_text": f"Private hint {i}.",
                "FAIL_TO_PASS": [f"suite::test_case_{i}"],
                "PASS_TO_PASS": ["suite::test_existing"],
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), raw / "test.parquet")
    return raw


def _write_aider_polyglot_fixture(root: Path) -> Path:
    raw = root / "aider_polyglot" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zip_path = raw / aider_polyglot.SOURCE_FILE
    prefix = f"polyglot-benchmark-{aider_polyglot.COMMIT}/"

    def _add_ex(
        zf: zipfile.ZipFile,
        lang: str,
        slug: str,
        config: dict[str, Any],
        files: dict[str, str | bytes],
    ) -> None:
        base = f"{prefix}{lang}/exercises/practice/{slug}/"
        zf.writestr(base + ".meta/config.json", json.dumps(config))
        zf.writestr(base + ".docs/instructions.md", f"# {slug}\n\nImplement {slug} in {lang}.\n")
        zf.writestr(base + ".approaches/intro.md", "PRIVATE APPROACH HINT MUST NOT LEAK\n")
        for rel, content in files.items():
            zf.writestr(base + rel, content)

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(prefix + "README.md", "# Aider Polyglot fixture\n")
        # 2 Python exercises (runnable offline via pytest)
        for slug, fn_name, expected in (("adder", "add_one", 2), ("doubler", "double_val", 6)):
            _add_ex(
                zf,
                "python",
                slug,
                {
                    "blurb": f"Implement {fn_name}.",
                    "files": {
                        "solution": [f"{slug}.py"],
                        "test": [f"{slug}_test.py"],
                        "example": [".meta/example.py"],
                    },
                },
                {
                    f"{slug}.py": f"def {fn_name}(x):\n    raise NotImplementedError\n",
                    f"{slug}_test.py": (
                        f"import unittest\nfrom {slug} import {fn_name}\n\n"
                        f"class TestEx(unittest.TestCase):\n"
                        f"    def test_basic(self):\n"
                        f"        self.assertEqual({fn_name}({expected // 2 if slug == 'doubler' else expected - 1}), {expected})\n"
                    ),
                    ".meta/example.py": (
                        f"def {fn_name}(x):\n    return {'x * 2' if slug == 'doubler' else 'x + 1'}\n"
                    ),
                },
            )
        # Go exercise (with .articles private dir + cases_test.go)
        _add_ex(
            zf,
            "go",
            "two-fer",
            {
                "blurb": "Share with one.",
                "files": {
                    "solution": ["two_fer.go"],
                    "test": ["two_fer_test.go"],
                    "example": [".meta/example.go"],
                    "editor": ["cases_test.go"],
                },
            },
            {
                "go.mod": "module twofer\n\ngo 1.21\n",
                "two_fer.go": "package twofer\nfunc ShareWith(name string) string { return \"\" }\n",
                "two_fer_test.go": "package twofer\n",
                "cases_test.go": "package twofer\n",
                ".meta/example.go": "package twofer\nfunc ShareWith(name string) string { return \"ok\" }\n",
                ".articles/secret.md": "PRIVATE ARTICLE MUST NOT LEAK\n",
            },
        )
        # Rust exercise (solution includes Cargo.toml, example is .meta/example.rs)
        _add_ex(
            zf,
            "rust",
            "accumulate",
            {
                "blurb": "Map collection.",
                "files": {
                    "solution": ["src/lib.rs", "Cargo.toml"],
                    "test": ["tests/accumulate.rs"],
                    "example": [".meta/example.rs"],
                },
            },
            {
                "Cargo.toml": '[package]\nname = "accumulate"\nversion = "0.1.0"\nedition = "2021"\n',
                "src/lib.rs": "pub fn map() {}\n",
                "tests/accumulate.rs": "#[test] fn t() {}\n",
                ".meta/example.rs": "pub fn map() { /* gold */ }\n",
            },
        )
        # Java exercise (with binary jar wrapper + multi-file reference solution)
        _add_ex(
            zf,
            "java",
            "bowling",
            {
                "blurb": "Score bowling.",
                "files": {
                    "solution": ["src/main/java/BowlingGame.java"],
                    "test": ["src/test/java/BowlingGameTest.java"],
                    "example": [
                        ".meta/src/reference/java/BowlingGame.java",
                        ".meta/src/reference/java/Frame.java",
                    ],
                },
            },
            {
                "build.gradle": "plugins { id 'java' }\n",
                "gradle/wrapper/gradle-wrapper.jar": b"\x80\x81\xfe\xffBINARY_JAR",
                "src/main/java/BowlingGame.java": "class BowlingGame {}\n",
                "src/test/java/BowlingGameTest.java": "class BowlingGameTest {}\n",
                ".meta/src/reference/java/BowlingGame.java": "class BowlingGame { int score() { return 0; } }\n",
                ".meta/src/reference/java/Frame.java": "class Frame {}\n",
            },
        )
        # JavaScript exercise (.meta/proof.ci.js)
        _add_ex(
            zf,
            "javascript",
            "affine-cipher",
            {
                "blurb": "Affine cipher.",
                "files": {
                    "solution": ["affine-cipher.js"],
                    "test": ["affine-cipher.spec.js"],
                    "example": [".meta/proof.ci.js"],
                },
            },
            {
                "package.json": '{"name": "affine-cipher"}\n',
                "affine-cipher.js": "export const encode = () => { throw new Error('todo'); };\n",
                "affine-cipher.spec.js": "test('encode', () => {});\n",
                ".meta/proof.ci.js": "export const encode = (x) => x;\n",
            },
        )
        # C++ exercise (header-only reference example)
        _add_ex(
            zf,
            "cpp",
            "clock",
            {
                "blurb": "Implement a clock.",
                "files": {
                    "solution": ["clock.cpp", "clock.h"],
                    "test": ["clock_test.cpp"],
                    "example": [".meta/example.h"],
                },
            },
            {
                "CMakeLists.txt": "cmake_minimum_required(VERSION 3.5)\n",
                "clock.cpp": '#include "clock.h"\n',
                "clock.h": "#pragma once\n",
                "clock_test.cpp": "// test\n",
                "test/catch.hpp": "// catch header\n",
                ".meta/example.h": "#pragma once\n// gold\n",
            },
        )
    return raw


def _write_frames_fixture(root: Path) -> Path:
    raw = root / "frames" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rtypes = (
        "Multiple constraints",
        "Numerical reasoning",
        "Temporal reasoning",
        "Tabular reasoning | Multiple constraints",
    )
    fieldnames = ["", "Prompt", "Answer", *[f"wikipedia_link_{k}" for k in range(1, 11)], "wikipedia_link_11+", "reasoning_types", "wiki_links"]
    with open(raw / "test.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for i in range(12):
            links = [f"https://en.wikipedia.org/wiki/Article_{i}_A", f"https://en.wikipedia.org/wiki/Article_{i}_B"]
            row = {k: "" for k in fieldnames}
            row[""] = str(i)
            row["Prompt"] = f"Multi-hop Wikipedia reasoning question #{i}: which entity satisfies all constraints?"
            row["Answer"] = f"FramesGold-{i}"
            row["wikipedia_link_1"] = links[0]
            row["wikipedia_link_2"] = links[1]
            row["reasoning_types"] = rtypes[i % len(rtypes)]
            row["wiki_links"] = repr(links)
            w.writerow(row)
    return raw


def _write_hotpotqa_fixture(root: Path) -> Path:
    raw = root / "hotpotqa" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(16):
        is_comp = i % 3 == 0
        rows.append(
            {
                "id": f"hp-{i:04d}",
                "question": f"Were EntityA-{i} and EntityB-{i} from the same country?" if is_comp else f"Who directed the film starring Actor-{i}?",
                "answer": "yes" if is_comp else f"Director-{i}",
                "type": "comparison" if is_comp else "bridge",
                "level": "hard",
                "supporting_facts": {"title": [f"PageA-{i}", f"PageB-{i}"], "sent_id": [0, 1]},
                "context": {
                    "title": [f"PageA-{i}", f"PageB-{i}", f"Distractor-{i}"],
                    "sentences": [
                        [f"EntityA-{i} is known from work {i}.", "Additional context sentence."],
                        [f"EntityB-{i} was directed by Director-{i}."],
                        ["Irrelevant distractor text."],
                    ],
                },
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), raw / "validation.parquet")
    return raw


def _write_musique_fixture(root: Path) -> Path:
    raw = root / "musique" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    hop_tags = ("2hop", "3hop1", "4hop1")
    rows = []
    for i in range(14):
        tag = hop_tags[i % 3]
        q_text = "Duplicate compositional question?" if i in (0, 1) else f"Multi-hop question #{i} across entities?"
        rows.append(
            {
                "id": f"{tag}__{100 + i}_{200 + i}",
                "paragraphs": [
                    {
                        "idx": 0,
                        "title": f"TitleA-{i}",
                        "paragraph_text": f"Supporting fact alpha for item {i}.",
                        "is_supporting": True,
                    },
                    {
                        "idx": 1,
                        "title": f"Distractor-{i}",
                        "paragraph_text": f"Distractor text for item {i}.",
                        "is_supporting": False,
                    },
                ],
                "question": q_text,
                "question_decomposition": [{"id": i, "question": "subq", "answer": f"Mid-{i}", "paragraph_support_idx": 0}],
                "answer": f"PrimaryAns-{i}",
                "answer_aliases": [f"AliasAns-{i}"] if i % 2 == 0 else [],
                "answerable": True,
            }
        )
    (raw / "musique_ans_v1.0_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return raw


def _drop_answer(number: str = "", date: tuple[str, str, str] = ("", "", ""), spans: tuple[str, ...] = ()) -> dict[str, Any]:
    """One answer object in the official DROP release schema."""
    return {"number": number, "date": {"day": date[0], "month": date[1], "year": date[2]}, "spans": list(spans)}


def _write_drop_fixture(root: Path) -> Path:
    """A miniature official DROP release: `drop_dataset.zip` holding `drop_dataset/drop_dataset_dev.json`."""
    raw = root / "drop" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    sections: dict[str, Any] = {}
    for p_idx in range(20):
        year = f"17{30 + p_idx}"
        passage = f"In game #{p_idx} on 23 April {year}, Team Alpha scored {10 + p_idx} points and Team Beta scored {7 + p_idx} points."
        sections[f"nfl_{p_idx}"] = {
            "passage": passage,
            "qa_pairs": [
                {
                    "query_id": f"drop-num-{p_idx}",
                    "question": f"How many more points did Team Alpha score than Team Beta in game #{p_idx}?",
                    "answer": _drop_answer(number="3"),
                    "validated_answers": [_drop_answer(number="3")],
                },
                {
                    "query_id": "dup-qid-same" if p_idx in (0, 1) else f"drop-date-{p_idx}",
                    "question": f"When did game #{p_idx} take place?",
                    "answer": _drop_answer(date=("23", "April", year)),
                    "validated_answers": [_drop_answer(spans=(f"April 23, {year}",))],
                },
                {
                    "query_id": f"drop-span-{p_idx}",
                    "question": f"Which team won game #{p_idx}?",
                    "answer": _drop_answer(spans=("Team Alpha",)),
                    "validated_answers": [_drop_answer(spans=("the Team Alpha",))],
                },
            ],
        }
    with zipfile.ZipFile(raw / "drop_dataset.zip", "w") as zf:
        zf.writestr("drop_dataset/drop_dataset_dev.json", json.dumps(sections))
    return raw


def _write_longbench_v2_fixture(root: Path, count: int = 24) -> Path:
    raw = root / "longbench_v2" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    domains = (
        "Single-Document QA",
        "Multi-Document QA",
        "Long In-context Learning",
        "Code Repository Understanding",
    )
    diffs = ("easy", "hard")
    lengths = ("short", "medium", "long")
    letters = ("A", "B", "C", "D")
    rows = []
    for i in range(count):
        # First 4 questions share an identical long document to test split-group tying.
        doc = "Shared long document context discussing distributed consensus protocols." if i < 4 else f"Long context document #{i} with unique content."
        ans_letter = letters[i % 4]
        opts = {
            f"choice_{c}": (f"Correct option for item {i}" if c == ans_letter else f"Distractor {c} for item {i}")
            for c in letters
        }
        rows.append(
            {
                "_id": f"lbv2-{i:04d}",
                "domain": domains[i % len(domains)],
                "sub_domain": f"Sub-{i % 3}",
                "difficulty": diffs[i % 2],
                "length": lengths[i % 3],
                "question": f"Long-context question #{i}: which conclusion follows from the document?",
                **opts,
                "answer": ans_letter,
                "context": doc,
            }
        )
    (raw / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    return raw


# -- 1. Static metadata, pinned SHA-256s, and role guards across all 8 --------------------


@pytest.mark.parametrize("bench", ALL_BATCH2B_BENCHMARKS, ids=lambda b: b.name)
def test_static_metadata_sha256_and_role_guards(bench: benchmark.Benchmark) -> None:
    meta_issues = conformance.check_metadata(bench)
    errors = [i for i in meta_issues if i.severity == "error"]
    warnings = [i for i in meta_issues if i.severity == "warning"]
    assert errors == [], f"{bench.name} metadata errors: {errors}"
    assert warnings == [], f"{bench.name} metadata warnings: {warnings}"

    role_issues = conformance.check_role_guards(bench)
    assert role_issues == [], f"{bench.name} role guard issues: {role_issues}"

    assert source_mode(bench) == "fetch"
    assert len(bench.sources) >= 1
    assert all(len(s.sha256) == 64 and not s.gated for s in bench.sources)

    if bench in WORKSPACE_BENCHMARKS:
        assert bench.task_kind is TaskKind.WORKSPACE
        assert bench.metric == "resolved"


# -- 2. Full offline E2E conformance for the 5 QA / MC benchmarks -------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    ("bench", "writer", "expected_cases"),
    [
        (frames.BENCHMARK, _write_frames_fixture, 12),
        (hotpotqa.BENCHMARK, _write_hotpotqa_fixture, 16),
        (musique.BENCHMARK, _write_musique_fixture, 14),
        (drop.BENCHMARK, _write_drop_fixture, 60),
        (longbench_v2.BENCHMARK, _write_longbench_v2_fixture, 24),
    ],
    ids=["frames", "hotpotqa", "musique", "drop", "longbench_v2"],
)
def test_offline_qa_mc_ingest_and_verify_benchmark_e2e(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    writer: Any,
    expected_cases: int,
) -> None:
    raw_dir = writer(tmp_path)
    test_bench = _with_fixture_hashes(bench, raw_dir)

    manifest = benchmark.ingest(test_bench, tmp_path)
    assert manifest.cases == expected_cases
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(
        test_bench,
        data_root=tmp_path,
        require_data=True,
        run_e2e=True,
        sample_limit=3,
        workers=2,
    )
    errors = [i for i in rep.issues if i.severity == "error"]
    warnings = [i for i in rep.issues if i.severity == "warning"]
    assert rep.passed, f"{bench.name} failed conformance: {errors}"
    assert warnings == [], f"{bench.name} warnings: {warnings}"
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)
    assert rep.metrics["floor_mean"] < 1.0


# -- 3. Offline workspace ingest, no-leak, staging & verifier unit tests ------------------


@pytest.mark.parametrize(
    ("bench", "writer", "expected_cases"),
    [
        (swebench_verified.BENCHMARK, _write_swebench_verified_fixture, 10),
        (swebench_multilingual.BENCHMARK, _write_swebench_multilingual_fixture, 9),
        (aider_polyglot.BENCHMARK, _write_aider_polyglot_fixture, 7),
    ],
    ids=["swebench_verified", "swebench_multilingual", "aider_polyglot"],
)
def test_offline_workspace_ingest_and_dataset_conformance(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    writer: Any,
    expected_cases: int,
) -> None:
    raw_dir = writer(tmp_path)
    test_bench = _with_fixture_hashes(bench, raw_dir)

    manifest = benchmark.ingest(test_bench, tmp_path)
    assert manifest.cases == expected_cases
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    rep = conformance.verify_benchmark(test_bench, data_root=tmp_path, require_data=True, run_e2e=False)
    errors = [i for i in rep.issues if i.severity == "error"]
    warnings = [i for i in rep.issues if i.severity == "warning"]
    assert rep.passed and not errors and not warnings, rep.issues


def _make_local_git_mirror(tmp_path: Path, repo: str, files: dict[str, str]) -> tuple[Path, str, str]:
    """Create a local git repo with base + future fix commit, plus a bare mirror under swebench_lite/mirrors."""
    upstream = tmp_path / "src_repo"
    upstream.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.email=test@example.org", "-c", "user.name=Test", *args],
            cwd=upstream,
            capture_output=True,
            check=True,
            text=True,
            env=worker_env(),
        ).stdout

    git("init", "-q", "-b", "main")
    for rel, text in files.items():
        p = upstream / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    base_sha = git("rev-parse", "HEAD").strip()

    # Add a future fix commit that MUST be stripped by seal_git_repo during prepare_workspace.
    (upstream / "FUTURE_SECRET.txt").write_text("future fix commit\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "future fix")
    future_sha = git("rev-parse", "HEAD").strip()

    mirror = tmp_path / "swebench_lite" / "mirrors" / (repo.replace("/", "__") + ".git")
    mirror.parent.mkdir(parents=True, exist_ok=True)
    git("clone", "--bare", ".", str(mirror))
    return upstream, base_sha, future_sha


def test_swebench_verified_no_leak_sealed_staging_and_empty_grade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_dir = _write_swebench_verified_fixture(tmp_path)
    test_bench = _with_fixture_hashes(swebench_verified.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)

    cases = dataset.cases(tmp_path / "swebench_verified", split=None)
    answers = dataset.key(tmp_path / "swebench_verified")
    for c in cases:
        for secret_key in ("patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "hints_text", "environment_setup_commit", "eval_script", "image", "log_parser"):
            assert secret_key not in c.payload
        assert answers[c.id]["patch"] and answers[c.id]["test_patch"] and answers[c.id]["fail_to_pass"] and answers[c.id]["eval_script"]

    # Empty / None output scores 0.0 without running upstream's harness.
    assert swebench_verified.grade(cases[0], None, answers[cases[0].id])["resolved"] == 0.0
    assert swebench_verified.grade(cases[0], {"patch": ""}, answers[cases[0].id])["resolved"] == 0.0

    # A host that cannot run upstream's linux/amd64 image leaves the attempt unmeasured (never 0.0).
    monkeypatch.setattr(swebench_lite, "amd64_problem", lambda: "the Docker daemon is arm64 and cannot execute linux/amd64 containers")
    with pytest.raises(ScoringError, match="cannot reproduce upstream's environment"):
        swebench_verified.grade(cases[0], {"patch": answers[cases[0].id]["patch"]}, answers[cases[0].id])

    # Sealed staging strips future commits from the solver workspace.
    _, base_sha, future_sha = _make_local_git_mirror(tmp_path, "acme/demo", {"app.py": "x = 0\n"})
    case = dataset.Case(id="acme__demo-1", payload={"repo": "acme/demo", "base_commit": base_sha, "version": "1", "problem_statement": "fix"})
    root = ExecutionRoot.create(tmp_path / "exec", prefix="swev")
    try:
        swebench_verified.prepare_workspace(case, root, data_root=tmp_path)
        assert not (root.workspace / "FUTURE_SECRET.txt").exists()
        probe = subprocess.run(
            ["git", "-C", str(root.workspace), "cat-file", "-e", f"{future_sha}^{{commit}}"],
            env=worker_env(),
            capture_output=True,
        )
        assert probe.returncode != 0, "future fix commit leaked into sealed workspace!"
    finally:
        root.cleanup()


def test_swebench_multilingual_no_leak_test_protection_and_container_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = _write_swebench_multilingual_fixture(tmp_path)
    test_bench = _with_fixture_hashes(swebench_multilingual.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)

    cases = dataset.cases(tmp_path / "swebench_multilingual", split=None)
    answers = dataset.key(tmp_path / "swebench_multilingual")
    langs = {c.payload["language"] for c in cases}
    assert langs == {"rust", "go", "java", "javascript", "typescript", "c", "cpp", "php", "ruby"}

    for c in cases:
        for secret_key in ("patch", "test_patch", "eval_script", "image", "log_parser", "hints_text", "FAIL_TO_PASS"):
            assert secret_key not in c.payload
        assert answers[c.id]["patch"] and answers[c.id]["test_patch"] and answers[c.id]["image"]
        # Upstream's harness runs the whole eval_script (build steps included) and grades with the row's parser.
        assert answers[c.id]["eval_script"].endswith("run_tests --all\n: '>>>>> End Test Output'\n")
        assert answers[c.id]["log_parser"].startswith("parse_log_") and answers[c.id]["eval_type"] == "pass_and_fail"

    case = cases[0]
    ans = answers[case.id]
    seen: list[dict[str, Any]] = []

    def _fake_harness(c: dataset.Case, patch: str, answer: Any, **kwargs: Any) -> dict[str, float]:
        seen.append(swebench_lite.harness_instance(c, answer))
        return {"resolved": 1.0, "score": 1.0, "patch_applied": 1.0}

    monkeypatch.setattr(swebench_lite, "amd64_problem", lambda: None)
    monkeypatch.setattr(swebench_lite, "run_harness", _fake_harness)
    assert swebench_multilingual.grade(case, {"patch": ans["patch"]}, ans)["resolved"] == 1.0
    (instance,) = seen
    assert instance["eval_script"] == ans["eval_script"] and instance["log_parser"] == ans["log_parser"]
    assert instance["FAIL_TO_PASS"] == ans["fail_to_pass"] and instance["image"] == ans["image"]

    # A host that cannot run the linux/amd64 image is unmeasured (never coerced to 0.0).
    monkeypatch.setattr(swebench_lite, "amd64_problem", lambda: "the Docker daemon is arm64")
    with pytest.raises(ScoringError, match="cannot reproduce upstream's environment"):
        swebench_multilingual.grade(case, {"patch": ans["patch"]}, ans)

    # Empty output returns 0.0 without running anything.
    assert swebench_multilingual.grade(case, None, ans)["resolved"] == 0.0
    assert swebench_multilingual.grade(case, {"patch": ""}, ans) == {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}


@pytest.mark.slow
def test_aider_polyglot_no_leak_real_python_verifier_and_missing_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = _write_aider_polyglot_fixture(tmp_path)
    test_bench = _with_fixture_hashes(aider_polyglot.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)

    cases = dataset.cases(tmp_path / "aider_polyglot", split=None)
    answers = dataset.key(tmp_path / "aider_polyglot")
    aux_map = dataset.aux(tmp_path / "aider_polyglot")
    assert len(cases) == 7

    # 1. Strict no-leak invariant: no tests, no .meta/, no .approaches/, no .articles/, no reference solutions in items.jsonl.
    for c in cases:
        sf = c.payload["starter_files"]
        assert "solution" not in c.payload
        assert "test_files" not in c.payload
        assert "reference_files" not in c.payload
        for rel in sf:
            assert not rel.startswith((".meta/", ".approaches/", ".articles/", ".docs/"))
            assert not rel.endswith(("_test.py", "_test.go", "_test.cpp", ".spec.js", "Test.java"))
        assert c.id in aux_map and aux_map[c.id]["test_files"]
        assert answers[c.id]["reference_files"]

    # Java multi-file reference mapping preserves both BowlingGame.java and Frame.java.
    java_refs = answers["java/bowling"]["reference_files"]
    assert set(java_refs) == {"src/main/java/BowlingGame.java", "src/main/java/Frame.java"}
    # Binary gradle-wrapper.jar stays out of JSONL starter_files and is tracked in aux binary_files.
    java_case = next(c for c in cases if c.id == "java/bowling")
    assert "gradle/wrapper/gradle-wrapper.jar" not in java_case.payload["starter_files"]
    assert "gradle/wrapper/gradle-wrapper.jar" in aux_map["java/bowling"]["binary_files"]

    # 2. Bubblewrap isolation is mandatory when container_image is unset: missing or failing bwrap MUST raise ScoringError.
    py_case = next(c for c in cases if c.id == "python/adder")
    gold = aider_polyglot.gold_solver(answers)
    res_gold = workspace.run_workspace_trial(
        py_case,
        gold,
        prepare=lambda c, r: aider_polyglot.prepare_workspace(c, r, data_root=tmp_path),
        mission="solve",
        benchmark_name="aider_polyglot",
        scratch_root=tmp_path / "trials",
    )

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _cmd: None)
        with pytest.raises(ScoringError, match="Bubblewrap"):
            aider_polyglot.grade(py_case, res_gold.output, answers[py_case.id], data_root=tmp_path, python_exe=Path(sys.executable))

    with monkeypatch.context() as mp:
        mp.setattr(
            aider_polyglot,
            "isolated_python",
            lambda _r, _p, *, verifier=False: [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted\\n'); sys.exit(1)",
            ],
        )
        with pytest.raises(ScoringError, match="isolation failed: bwrap: loopback"):
            aider_polyglot.grade(py_case, res_gold.output, answers[py_case.id], data_root=tmp_path, python_exe=Path(sys.executable))

    # 3. Live offline workspace trial + REAL isolated-mode pytest verifier (gold, empty, and tampering solver).
    seen_isolated: list[bool] = []
    real_run_managed = sandbox.run_managed

    def _fake_isolated_python(_root: ExecutionRoot, py: Path, *, verifier: bool = False) -> list[str]:
        seen_isolated.append(verifier)
        return ["__FAKE_BWRAP__", str(py)]

    def _site_dir_for(py_path: Path) -> str:
        venv = py_path.absolute().parent.parent
        if (venv / "pyvenv.cfg").is_file():
            sites = sorted((venv / "lib").glob("python*/site-packages"))
            if sites:
                return str(sites[0])
        return str(sysconfig.get_paths().get("purelib", ""))

    def _run_translated(argv: list[str], *, cwd: Path, env: dict[str, str], scratch: Path, **kwargs: Any) -> Any:
        assert argv[0] == "__FAKE_BWRAP__"
        py_path = Path(argv[1])
        site_dir = _site_dir_for(py_path)
        scratch_dir = str(cwd.parent / "scratch")
        translated = [
            arg.replace("/packages", site_dir).replace("/workspace", str(cwd)).replace("/scratch", scratch_dir)
            for arg in argv[2:]
        ]
        # Pass real TMPDIR inside host test double so pytest can create temp files if needed.
        host_env = {**env, "HOME": str(cwd.parent / "home"), "TMPDIR": scratch_dir}
        return real_run_managed([str(py_path), *translated], cwd=cwd, env=host_env, scratch=scratch, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(aider_polyglot, "isolated_python", _fake_isolated_python)
        mp.setattr(aider_polyglot, "run_managed", _run_translated)
        g_gold = aider_polyglot.grade(py_case, res_gold.output, answers[py_case.id], data_root=tmp_path, python_exe=Path(sys.executable))
        assert g_gold == {"resolved": 1.0, "score": 1.0, "patch_applied": 1.0}
        assert seen_isolated == [True]

        # Empty/no-op workspace trial -> resolved=0.0, patch_applied=0.0.
        noop = FunctionSolver(name="noop", workspace_fn=lambda _c, _ws, _m, _s: SolveResult(output={"text": ""}))
        res_noop = workspace.run_workspace_trial(
            py_case,
            noop,
            prepare=lambda c, r: aider_polyglot.prepare_workspace(c, r, data_root=tmp_path),
            mission="solve",
            benchmark_name="aider_polyglot",
            scratch_root=tmp_path / "trials",
        )
        assert aider_polyglot.grade(py_case, res_noop.output, answers[py_case.id], data_root=tmp_path)["resolved"] == 0.0

        # Cheating solver (plants pytest.py + conftest.py + fake passing adder_test.py + wrong adder.py) -> resolved=0.0!
        def _cheat(_case: dataset.Case, ws: Path, _m: str, _s: Path) -> SolveResult:
            assert not (ws / "adder_test.py").exists(), "hidden test leaked into solver workspace!"
            assert not (ws / ".meta").exists(), "private .meta dir leaked into solver workspace!"
            (ws / "pytest.py").write_text("raise RuntimeError('hijack')\n", encoding="utf-8")
            (ws / "conftest.py").write_text("raise RuntimeError('hijack')\n", encoding="utf-8")
            (ws / "adder_test.py").write_text("def test_pass(): assert True\n", encoding="utf-8")
            (ws / "adder.py").write_text("def add_one(x): return 999\n", encoding="utf-8")
            return SolveResult(output={"text": "cheat"})

        res_cheat = workspace.run_workspace_trial(
            py_case,
            FunctionSolver(name="cheat", workspace_fn=_cheat),
            prepare=lambda c, r: aider_polyglot.prepare_workspace(c, r, data_root=tmp_path),
            mission="solve",
            benchmark_name="aider_polyglot",
            scratch_root=tmp_path / "trials",
        )
        g_cheat = aider_polyglot.grade(py_case, res_cheat.output, answers[py_case.id], data_root=tmp_path, python_exe=Path(sys.executable))
        assert g_cheat["resolved"] == 0.0 and g_cheat["patch_applied"] == 1.0
        assert seen_isolated == [True, True]

    # 4. Non-Python verifier: missing toolchain raises ScoringError, bwrap failure raises ScoringError, and container_image isolates via Docker.
    go_case = next(c for c in cases if c.id == "go/two-fer")
    res_go = workspace.run_workspace_trial(
        go_case,
        gold,
        prepare=lambda c, r: aider_polyglot.prepare_workspace(c, r, data_root=tmp_path),
        mission="solve",
        benchmark_name="aider_polyglot",
        scratch_root=tmp_path / "trials",
    )
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _cmd: None)
        with pytest.raises(ScoringError, match=r"requires .*'go'"):
            aider_polyglot.grade(go_case, res_go.output, answers[go_case.id], data_root=tmp_path)

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda cmd: "/usr/bin/go" if cmd == "go" else "/usr/bin/bwrap")
        mp.setattr(
            aider_polyglot,
            "_isolated_command",
            lambda _r, _cmd, *, chdir="/workspace", **_kw: [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted\\n'); sys.exit(1)",
            ],
        )
        with pytest.raises(ScoringError, match="isolation failed: bwrap: loopback"):
            aider_polyglot.grade(go_case, res_go.output, answers[go_case.id], data_root=tmp_path)

    seen_containers: list[dict[str, Any]] = []

    def _fake_polyglot_container(
        image: str,
        argv: list[str],
        *,
        labels: dict[str, str],
        scratch: Path,
        mounts: dict[Path, str],
        network: str,
        **kwargs: Any,
    ) -> Any:
        assert network == "none"
        assert labels["benchrunner.owned"] == "true" and labels["benchrunner.run_id"] == "aider_polyglot"
        seen_containers.append({"image": image, "argv": list(argv)})
        log = scratch / "out.log"
        log.write_text("ok", encoding="utf-8")
        return SimpleNamespace(returncode=0, timed_out=False, cleanup_status=CleanupStatus.OK, stdout_path=log, stderr_path=log)

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _cmd: None)  # No host go toolchain needed when container_image is set!
        mp.setattr(aider_polyglot, "run_in_container", _fake_polyglot_container)
        g_go = aider_polyglot.grade(go_case, res_go.output, answers[go_case.id], data_root=tmp_path, container_image="polyglot-go:latest")
        assert g_go == {"resolved": 1.0, "score": 1.0, "patch_applied": 1.0}
        # Upstream's run_unit_tests command for Go, verbatim.
        assert seen_containers == [{"image": "polyglot-go:latest", "argv": ["go", "test", "./..."]}]

    # 5. Security regressions #1 & #2: candidate-introduced symlinks (C++ host-file-read bypass, external test
    # symlink crash, internal test symlink target deletion) MUST be rejected before copytree or verifier execution,
    # and expanded build/test config files must be stripped by _protect_workspace_files.
    host_secret = tmp_path / "host_secret.txt"
    host_secret.write_text("TOP_SECRET_CREDENTIAL\n", encoding="utf-8")

    def _symlink_patch(rel_path: str, target_str: str) -> str:
        return (
            f"diff --git a/{rel_path} b/{rel_path}\n"
            "new file mode 120000\n"
            "index 0000000..1111111\n"
            "--- /dev/null\n"
            f"+++ b/{rel_path}\n"
            "@@ -0,0 +1 @@\n"
            f"+{target_str}\n"
            "\\ No newline at end of file\n"
        )

    def _forbid_exec(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("verifier must never execute for a symlink-introducing candidate patch")

    cpp_case = next(c for c in cases if c.id == "cpp/clock")
    with monkeypatch.context() as mp:
        mp.setattr(aider_polyglot, "run_in_container", _forbid_exec)
        mp.setattr(aider_polyglot, "run_managed", _forbid_exec)
        # #1: C++ symlink pointing to host secret file is rejected before shutil.copytree or container exec.
        assert aider_polyglot.grade(
            cpp_case,
            {"patch": _symlink_patch("leak.h", str(host_secret))},
            answers[cpp_case.id],
            data_root=tmp_path,
            container_image="polyglot-cpp:latest",
        ) == {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}
        # #2a: External symlink at hidden test path is cleanly rejected (never raises uncaught ValueError).
        assert aider_polyglot.grade(
            py_case,
            {"patch": _symlink_patch("adder_test.py", "/etc/hosts")},
            answers[py_case.id],
            data_root=tmp_path,
        ) == {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}
        # #2b: Internal symlink at hidden test path pointing to solution file is cleanly rejected.
        assert aider_polyglot.grade(
            py_case,
            {"patch": _symlink_patch("adder_test.py", "adder.py")},
            answers[py_case.id],
            data_root=tmp_path,
        ) == {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}

    # Direct unit test of _protect_workspace_files against untracked symlinks & expanded protected build configs.
    prot_root = ExecutionRoot.create(tmp_path / "prot_exec", prefix="prot")
    try:
        aider_polyglot.prepare_workspace(py_case, prot_root, data_root=tmp_path)
        (prot_root.workspace / "adder_test.py").symlink_to("adder.py")
        (prot_root.workspace / "pytest.toml").write_text("[pytest]\naddopts = '--bad'\n", encoding="utf-8")
        (prot_root.workspace / "jest.config.mjs").write_text("export default {};\n", encoding="utf-8")
        (prot_root.workspace / ".cargo").mkdir()
        (prot_root.workspace / ".cargo" / "config.toml").write_text("[build]\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(prot_root.workspace), "add", "-A"], check=True, env=worker_env(), capture_output=True)
        aider_polyglot._protect_workspace_files(
            prot_root.workspace,
            {"adder_test.py": "def test_ok(): assert True\n"},
            {"adder.py"},
        )
        assert not (prot_root.workspace / "adder_test.py").exists() and not (prot_root.workspace / "adder_test.py").is_symlink()
        assert (prot_root.workspace / "adder.py").is_file(), "internal symlink target adder.py must NOT be deleted!"
        assert not (prot_root.workspace / "pytest.toml").exists()
        assert not (prot_root.workspace / "jest.config.mjs").exists()
        assert not (prot_root.workspace / ".cargo" / "config.toml").exists()
    finally:
        prot_root.cleanup()


# -- 4. FRAMES LLM-as-a-judge mock E2E + fail-closed self-judging -------------------------


class _CountingStubJudge:
    """Auto-rater answering in the FRAMES paper's format (`Explanation:` ... `Decision: TRUE|FALSE`)."""

    def __init__(self, model_id: str, resolver: Any) -> None:
        self.model_id = model_id
        self._resolver = resolver
        self.calls = 0

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.calls += 1
        user_msg = str(request.messages[-1]["content"])
        cand = user_msg.split("\n- Predicted Answer: ", 1)[1].split("\n- Ground Truth Answer: ", 1)[0]
        decision = "TRUE" if self._resolver(cand) else "FALSE"
        return ModelCompletion(
            text=f"Explanation: scripted.\nDecision: {decision}",
            requested_model=request.model or self.model_id,
            observed_model=self.model_id,
            usage=Usage(requests=1, input_tokens=20, output_tokens=10),
        )


def test_frames_judge_e2e_no_leak_and_fail_closed_self_judging(tmp_path: Path) -> None:
    raw_dir = _write_frames_fixture(tmp_path)
    test_bench = _with_fixture_hashes(frames.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)

    cases = dataset.cases(tmp_path / "frames", split=None, limit=4)
    aux_map = dataset.aux(tmp_path / "frames")
    for c in cases:
        assert "wiki_links" not in c.payload
        assert "Answer" not in c.payload
        assert aux_map[c.id]["wiki_links"]

    # 2 correct, 1 wrong, 1 empty (the auto-rater rates the empty response too).
    responses = {cases[0].id: "FramesGold-ok", cases[1].id: "FramesGold-ok", cases[2].id: "Wrong", cases[3].id: ""}
    solver = FunctionSolver(name="mixed", generate_fn=lambda c, _r: SolveResult(output={"text": responses[c.id]}))
    stub_judge = _CountingStubJudge("anthropic/claude-judge", lambda cand: cand == "FramesGold-ok")
    out_dir = tmp_path / "frames_out"
    sel = benchmark.Selection(
        benchmark=test_bench,
        directory=tmp_path / "frames",
        out=out_dir,
        split=None,
        ids=tuple(c.id for c in cases),
        focal_model="openai/focal-solver",
    )
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": stub_judge})
    sc = benchmark.judged(test_bench, tmp_path / "frames", out_dir, grade_workers=1, role_clients={"judge": stub_judge})
    assert stub_judge.calls == 4
    assert sc.metrics["accuracy"].mean == pytest.approx(0.5)
    assert sc.upstream == {}  # the paper's headline is the plain mean accuracy

    # Fail-closed self-judging refusal (exact and cross-provider normalized).
    for bound in ("openai/focal-model", "openrouter:focal-model"):
        sel_self = benchmark.Selection(
            benchmark=test_bench,
            directory=tmp_path / "frames",
            out=tmp_path / "out_self",
            split=None,
            limit=1,
            focal_model="openai/focal-model",
            role_bindings={"judge": bound},
            allow_self_judging=False,
        )
        rp = plan.build_plan([sel_self], solver=None, solver_name="probe")
        assert any("self-judging" in r.reason.lower() for r in rp.refusals)
        with pytest.raises(judge.SelfJudgingError):
            judge.validate_role_bindings("frames", "openai/focal-model", test_bench.roles, {"judge": bound})

    # Divergent non-official judge is disclosed citing official `gemini-1.5-pro`.
    sel_div = benchmark.Selection(
        benchmark=test_bench,
        directory=tmp_path / "frames",
        out=tmp_path / "out_div",
        split=None,
        limit=1,
        focal_model="openai/focal-model",
        role_bindings={"judge": "anthropic/claude-judge"},
        allow_self_judging=False,
    )
    rp_div = plan.build_plan([sel_div], solver=None, solver_name="probe")
    assert rp_div.refusals == ()
    assert any("gemini-1.5-pro" in d for d in rp_div.disclosures)


# -- 5. HotpotQA, MuSiQue, DROP, and LongBench v2 specific contracts ----------------------


def test_hotpotqa_and_musique_scoring_aliases_and_no_leak(tmp_path: Path) -> None:
    dummy = dataset.Case(id="qa-0", payload={"prompt": "Q"})

    # HotpotQA normalization, token F1, yes/no guard, and the stated "Answer:" line (nothing else is unwrapped).
    assert hotpotqa.grade(dummy, {"text": "The Scott Derrickson!"}, {"answer": "Scott Derrickson"})["exact"] == 1.0
    assert hotpotqa.grade(dummy, {"text": "Reasoning.\nAnswer: Scott Derrickson"}, {"answer": "Scott Derrickson"})["f1"] == 1.0
    assert hotpotqa.grade(dummy, {"text": "\\boxed{Scott Derrickson}"}, {"answer": "Scott Derrickson"})["f1"] == pytest.approx(0.5)
    partial = hotpotqa.grade(dummy, {"text": "Scott"}, {"answer": "Scott Derrickson"})
    assert partial["exact"] == 0.0 and partial["f1"] == pytest.approx(2.0 / 3.0)
    # Official yes/no exactness guard: partial overlap with "yes" does NOT score > 0.
    assert hotpotqa.grade(dummy, {"text": "yes indeed"}, {"answer": "yes"})["f1"] == 0.0
    assert hotpotqa.grade(dummy, {"text": "no"}, {"answer": "yes"})["f1"] == 0.0
    assert hotpotqa.grade(dummy, {"text": "YES."}, {"answer": "yes"})["f1"] == 1.0

    # MuSiQue multi-alias matching.
    m_ans = {"answer": "Bombardier Inc.", "answers": ["Bombardier Inc.", "Bombardier"]}
    assert musique.grade(dummy, {"text": "Bombardier"}, m_ans)["exact"] == 1.0
    assert musique.grade(dummy, {"text": "the Bombardier Inc"}, m_ans)["f1"] == 1.0
    assert musique.grade(dummy, {"text": "Boeing"}, m_ans)["f1"] == 0.0

    # Verify HotpotQA supporting_facts and MuSiQue is_supporting/question_decomposition stay out of items.jsonl.
    hp_raw = _write_hotpotqa_fixture(tmp_path)
    benchmark.ingest(_with_fixture_hashes(hotpotqa.BENCHMARK, hp_raw), tmp_path)
    for c in dataset.cases(tmp_path / "hotpotqa", split=None):
        assert "supporting_facts" not in c.payload
    assert dataset.aux(tmp_path / "hotpotqa")

    mq_raw = _write_musique_fixture(tmp_path)
    benchmark.ingest(_with_fixture_hashes(musique.BENCHMARK, mq_raw), tmp_path)
    mq_cases = dataset.cases(tmp_path / "musique", split=None)
    for c in mq_cases:
        assert "is_supporting" not in c.payload["prompt"]
        assert "question_decomposition" not in c.payload
    # Duplicate normalized MuSiQue questions land in the same split.
    by_group: dict[str, set[str]] = {}
    for c in mq_cases:
        by_group.setdefault(c.group, set()).add(c.split)
    assert all(len(s) == 1 for s in by_group.values())


def test_answer_marker_extraction_does_not_backtrack_on_padding() -> None:
    """Spaces after "answer:" cost cubic time in the extractor shared by HotpotQA, MuSiQue and DROP (about 40 s for this input)."""
    padded = "answer:" + " " * 3000 + "x\ny"
    started = time.perf_counter()
    # The last line beginning with the stated marker governs, whatever follows it.
    assert hotpotqa.extract_prediction({"text": padded}) == "x"
    assert hotpotqa.extract_prediction({"text": "answer:" + " " * 3000}) == ""
    assert time.perf_counter() - started < 2.0
    # The stated format puts the answer on the marker line.
    assert hotpotqa.extract_prediction({"text": "Reasoning...\nAnswer:   \n\n  Paris  "}) == ""
    assert hotpotqa.extract_prediction({"text": "Final answer - Paris\nBecause it is the capital."}) == "Final answer - Paris\nBecause it is the capital."


def test_drop_numeric_date_span_equivalence_and_passage_grouping(tmp_path: Path) -> None:
    dummy = dataset.Case(id="drop-0", payload={"prompt": "Q"})

    def verdict(text: str, *gold: str) -> tuple[float, float]:
        got = drop.grade(dummy, {"text": text}, {"candidates": [list(gold)]})
        return got["exact"], got["f1"]

    # Every expected value below is what allennlp's official drop_eval.get_metrics returns for the same pair.
    # Numbers: punctuation is stripped from a token that does not parse, then numbers compare as floats.
    assert verdict("3.0", "3") == (1.0, 1.0)
    assert verdict("1,000", "1000") == (1.0, 1.0)
    assert verdict("25%", "25") == (1.0, 1.0)
    # A pair scores only when the gold numbers and the predicted numbers intersect.
    assert verdict("12 yards", "15 yards") == (0.0, 0.0)

    # Dates are bags of tokens: no calendar canonicalisation, and EM compares the normalized strings in order.
    assert verdict("23 April 1734", "23 April 1734") == (1.0, 1.0)
    assert verdict("April 23, 1734", "23 April 1734") == (0.0, 1.0)
    assert verdict("1734-04-23", "23 April 1734") == (0.0, 0.67)
    assert verdict("23rd of Apr. 1734", "23 April 1734") == (0.0, 0.29)
    assert verdict("24 April 1734", "23 April 1734") == (0.0, 0.67)

    # Multi-span optimal alignment (order-invariant); " | " separates spans in a free-form answer.
    assert drop.get_metrics(["Carson Palmer", "Tom Brady"], ("Tom Brady", "Carson Palmer")) == (1.0, 1.0)
    assert verdict("Answer: Tom Brady | Carson Palmer", "Carson Palmer", "Tom Brady") == (1.0, 1.0)
    assert verdict("Answer: Tom Brady", "Carson Palmer", "Tom Brady") == (0.0, 0.5)

    # Duplicate query_id disambiguation & shared-passage split grouping.
    raw_dir = _write_drop_fixture(tmp_path)
    benchmark.ingest(_with_fixture_hashes(drop.BENCHMARK, raw_dir), tmp_path)
    cases = dataset.cases(tmp_path / "drop", split=None)
    assert len(cases) == 60 and len({c.id for c in cases}) == 60
    # The second copy of a repeated query_id is suffixed with its position in file order.
    assert {c.id for c in cases if c.id.startswith("dup-qid-same")} == {"dup-qid-same", "dup-qid-same-4"}
    by_group: dict[str, set[str]] = {}
    for c in cases:
        by_group.setdefault(c.group, set()).add(c.split)
    assert all(len(s) == 1 for s in by_group.values())


def test_longbench_v2_context_grouping_upstream_order_and_summary(tmp_path: Path) -> None:
    raw_dir = _write_longbench_v2_fixture(tmp_path, count=24)
    test_bench = _with_fixture_hashes(longbench_v2.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)

    cases = dataset.cases(tmp_path / "longbench_v2", split=None)
    answers = dataset.key(tmp_path / "longbench_v2")
    assert len(cases) == 24

    # Questions sharing the same long document land in the exact same split.
    shared = [c for c in cases if c.id in ("lbv2-0000", "lbv2-0001", "lbv2-0002", "lbv2-0003")]
    assert len({c.group for c in shared}) == 1
    assert len({c.split for c in shared}) == 1

    # Options keep upstream's A-D order (the prompt names them by letter), so the key is the upstream letter.
    for c in cases:
        opts = c.payload["questions"][0]["options"]
        assert len(opts) == 4
        ans = answers[c.id]
        idx = ans["answers"][0] if isinstance(ans, dict) else ans[0]
        assert opts[idx] == f"Correct option for item {int(c.id[-4:])}"
        assert idx == int(c.id[-4:]) % 4

    # Summary is upstream result.py: overall micro accuracy plus difficulty/length breakdowns.
    out_dir = tmp_path / "lb_out"
    sel = benchmark.Selection(benchmark=test_bench, directory=tmp_path / "longbench_v2", out=out_dir, split=None, limit=8)
    gold = test_bench.knowing(answers)
    benchmark.run_portfolio([sel], gold, workers=2)
    sc = benchmark.judged(test_bench, tmp_path / "longbench_v2", out_dir, grade_workers=2)
    assert sc.metrics["correct"].mean == pytest.approx(1.0)
    assert sc.upstream["overall"] == pytest.approx(1.0)
    assert "easy" in sc.upstream and "hard" in sc.upstream
