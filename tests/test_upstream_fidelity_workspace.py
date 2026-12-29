"""Upstream fidelity for the workspace group: SWE-bench (Lite / Verified / Multilingual) and Aider Polyglot.

SWE-bench is graded by upstream's own harness (`swebench_lite.run_harness`). These tests pin the parts
BenchRunner owns around it: the upstream schema it hands the harness, how it reads the harness's
outcome, the environment gate, and the secret boundary. The golden vectors in
`tests/fixtures/upstream_fidelity/swebench_*.jsonl` were produced by executing upstream code (see each
file's `produced_by`).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

import benchrunner as br
from benchrunner.sets import aider_polyglot, swebench_lite, swebench_multilingual, swebench_verified

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
HEADER_KEYS = {"benchmark", "upstream_repo", "upstream_commit", "scorer_symbol", "evidence", "produced_by"}


def _vectors(name: str) -> tuple[dict, list[dict]]:
    lines = (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


SWE_BENCHMARKS = {b.name: b for b in (swebench_lite.BENCHMARK, swebench_verified.BENCHMARK, swebench_multilingual.BENCHMARK)}
SWE_VECTORS = {name: _vectors(name) for name in SWE_BENCHMARKS}
SWE_HEADER, SWE_ROWS = SWE_VECTORS["swebench_verified"]
ALL_SWE_ROWS = [row for _header, rows in SWE_VECTORS.values() for row in rows]


@pytest.mark.parametrize("bench", list(SWE_BENCHMARKS.values()), ids=lambda b: b.name)
def test_swebench_pins_name_upstream_harness(bench):
    up = bench.upstream
    assert up.provenance is br.ProvenanceClass.UPSTREAM_CALLED
    assert (up.repo, up.commit, up.scorer_symbol) == ("SWE-bench/SWE-bench", swebench_lite.HARNESS_COMMIT, swebench_lite.HARNESS_SYMBOL)
    assert bench.check_ready is not None and bench.grading_revision.endswith(swebench_lite.HARNESS_COMMIT)
    assert "infra_failure" in bench.scorer_note and "linux/amd64" in bench.scorer_note


@pytest.mark.parametrize("name", list(SWE_BENCHMARKS))
def test_swebench_vector_header_matches_pin(name):
    header, rows = SWE_VECTORS[name]
    up = SWE_BENCHMARKS[name].upstream
    assert set(header) == HEADER_KEYS
    assert (header["benchmark"], header["upstream_repo"], header["upstream_commit"]) == (name, up.repo, up.commit)
    assert header["scorer_symbol"] == up.scorer_symbol and header["evidence"] == "executed"
    assert rows and len({row["id"] for row in rows}) == len(rows)


def test_swebench_required_outcomes_were_executed_through_upstream_harness():
    """Gold resolves, empty does not, gold-plus-PASS_TO_PASS-break does not: real upstream runs, two parsers."""
    for iid in ("sympy__sympy-20590", "pallets__flask-5014"):
        runs = {row["id"].split(":", 1)[1]: row["expected"]["resolved"] for row in SWE_ROWS if row["instance_id"] == iid}
        assert runs["gold"] == 1.0 and runs["empty"] == 0.0 and runs["gold_break_p2p"] == 0.0 and runs["noop"] == 0.0


@pytest.mark.parametrize("row", [r for r in ALL_SWE_ROWS if "report" in r or "run_instance_log" in r], ids=lambda r: r["id"])
def test_swebench_reads_upstream_outcome_exactly(row, tmp_path):
    """Replay upstream's own report.json / run_instance.log and require upstream's verdict."""
    if "report" in row:
        (tmp_path / "report.json").write_text(json.dumps({row["instance_id"]: row["report"]}))
        assert row["expected"]["resolved"] == float(row["report"]["resolved"])
    else:
        (tmp_path / "run_instance.log").write_text(row["run_instance_log"])
    assert swebench_lite.interpret_run(tmp_path, row["instance_id"]) == row["expected"]


@pytest.mark.parametrize("row", [r for r in ALL_SWE_ROWS if r["kind"] == "empty_patch"], ids=lambda r: r["id"])
def test_swebench_empty_patch_is_unresolved_without_running(row, monkeypatch):
    monkeypatch.setattr(swebench_lite, "run_harness", lambda *a, **k: pytest.fail("empty patch must not run"))
    case = br.Case(row["instance_id"], {})
    for output in (None, {}, {"patch": ""}, {"patch": " \n"}, {"text": "x"}):
        assert swebench_lite.grade(case, output, {}) == row["expected"]


_UPSTREAM_REGRADE = textwrap.dedent(
    """
    import json, sys, tempfile, pathlib
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from swebench.harness.grading import get_eval_report
    from swebench.harness.utils import make_test_spec
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, row in enumerate(json.load(sys.stdin)):
            log = pathlib.Path(tmp) / f"{i}.log"
            log.write_text(row["log"])
            iid = row["instance"]["instance_id"]
            pred = {"instance_id": iid, "model_name_or_path": "probe", "model_patch": "x"}
            out[row["id"]] = get_eval_report(make_test_spec(row["instance"]), pred, str(log), include_tests_status=True)[iid]
    print(json.dumps(out))
    """
)


def test_swebench_vectors_regrade_with_upstream_harness(tmp_path):
    """Differential check: upstream's `get_eval_report` re-grades every stored log to the stored report."""
    py = swebench_lite.harness_python()
    if py is None:
        pytest.skip("pinned SWE-bench harness venv not installed (python -m benchrunner.sets.swebench_lite setup)")
    rows = [r for r in ALL_SWE_ROWS if "log" in r]
    res = subprocess.run(
        [str(py), "-I", "-c", _UPSTREAM_REGRADE],
        input=json.dumps([{**row, "id": str(i)} for i, row in enumerate(rows)]),
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    regraded = json.loads(res.stdout)
    for i, row in enumerate(rows):
        assert regraded[str(i)]["resolved"] == row["report"]["resolved"], row["id"]
        assert regraded[str(i)].get("tests_status") == row["report"].get("tests_status"), row["id"]


def test_swebench_standin_harness_end_to_end():
    """Opt-in (BENCHRUNNER_SWE_STANDIN=1): gold resolves, gold+P2P break does not, via upstream's real harness.

    Runs on the arm64 stand-in image built from upstream's Dockerfile (a plumbing check, not upstream's
    environment).
    """
    if os.environ.get("BENCHRUNNER_SWE_STANDIN") != "1":
        pytest.skip("set BENCHRUNNER_SWE_STANDIN=1 to run the docker stand-in end-to-end check")
    py = swebench_lite.harness_python()
    if py is None:
        pytest.skip("pinned SWE-bench harness venv not installed")
    directory = br.dataset.default_data_dir() / "swebench_verified"
    if not (directory / "key.jsonl").is_file():
        pytest.skip("swebench_verified not ingested")
    answer = br.dataset.key(directory)["sympy__sympy-20590"]
    for name in ("gold", "gold_break_p2p"):
        row = next(r for r in SWE_ROWS if r["id"] == f"sympy__sympy-20590:{name}")
        verdict = swebench_lite.run_harness(br.Case("sympy__sympy-20590", {}), row["patch"], answer, image=row["standin_image"], python=py)
        assert verdict == row["expected"]


# ---------------------------------------------------------------------------------------------
# What BenchRunner owns around the harness
# ---------------------------------------------------------------------------------------------


def test_swebench_reads_v5_rows_into_upstream_schema(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = {
        "instance_id": "acme__calc-1",
        "repo": "acme/calc",
        "base_commit": "abc",
        "version": "1.0",
        "problem_statement": "Fix it.",
        "patch": "gold",
        "test_patch": "tests",
        "FAIL_TO_PASS": ["t1"],
        "PASS_TO_PASS": ["t2", "t3"],
        "environment_setup_commit": "def",
        "eval_script": "#!/bin/bash\n: '>>>>> Start Test Output'\n",
        "image": "swebench/sweb.eval.x86_64.acme_1776_calc-1:latest",
        "log_parser": "parse_log_pytest",
        "eval_type": "pass_and_fail",
        "difficulty": "<15 min fix",
    }
    pq.write_table(pa.Table.from_pylist([row]), tmp_path / "test.parquet")
    ((case, answer),) = list(swebench_verified.read(tmp_path))
    assert case.payload == {"repo": "acme/calc", "base_commit": "abc", "version": "1.0", "problem_statement": "Fix it."}
    assert answer["band"] == "<15 min fix"
    instance = swebench_lite.harness_instance(case, answer)
    assert instance == {
        "instance_id": "acme__calc-1",
        "repo": "acme/calc",
        "version": "1.0",
        "base_commit": "abc",
        "patch": "gold",
        "test_patch": "tests",
        "FAIL_TO_PASS": ["t1"],
        "PASS_TO_PASS": ["t2", "t3"],
        "environment_setup_commit": "def",
        "eval_script": row["eval_script"],
        "image": row["image"],
        "log_parser": "parse_log_pytest",
        "eval_type": "pass_and_fail",
    }
    assert swebench_lite.harness_instance(case, answer, image="local:tag")["image"] == "local:tag"


@pytest.mark.parametrize(
    ("files", "match"),
    [
        ({"report.json": json.dumps({"x": {"resolved": False, "infra_failure": True, "infra_failure_reason": "network_unreachable"}})}, "environment failure"),
        ({"report.json": "{"}, "unreadable"),
        ({"report.json": json.dumps({"x": {"resolved": "yes"}})}, "malformed"),
        ({"run_instance.log": "Error creating container for x: 404 Client Error"}, "no report"),
        ({}, "no report"),
    ],
)
def test_swebench_harness_failures_are_unmeasured(files, match, tmp_path):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    with pytest.raises(br.ScoringError, match=match):
        swebench_lite.interpret_run(tmp_path, "x")


def test_swebench_upstream_test_timeout_scores_unresolved(tmp_path):
    (tmp_path / "run_instance.log").write_text("EvaluationError: Error in evaluation for x: Test timed out after 1800 seconds.\n")
    assert swebench_lite.interpret_run(tmp_path, "x") == {"resolved": 0.0, "score": 0.0, "patch_applied": 1.0, "timed_out": 1.0}


def test_swebench_refuses_hosts_without_amd64(monkeypatch, tmp_path):
    monkeypatch.setattr(swebench_lite, "amd64_problem", lambda: "the Docker daemon is arm64 and cannot execute linux/amd64 containers")
    monkeypatch.setattr(swebench_lite, "run_harness", lambda *a, **k: pytest.fail("must not grade in a substitute environment"))
    with pytest.raises(br.ScoringError, match="cannot reproduce upstream's environment"):
        swebench_lite.grade(br.Case("x", {}), {"patch": "diff --git a/a b/a\n"}, {})
    with br.dataset.using_data_dir(tmp_path), pytest.raises(br.Misconfigured, match=r"linux/amd64.*swebench_lite setup swebench_verified"):
        swebench_verified.BENCHMARK.check_ready()


def test_swebench_readiness_lists_missing_mirrors_and_harness(monkeypatch, tmp_path):
    monkeypatch.setattr(swebench_lite, "amd64_problem", lambda: None)
    directory = tmp_path / "swebench_verified"
    directory.mkdir()
    (directory / "items.jsonl").write_text(json.dumps({"id": "a__b-1", "group": "a__b-1", "split": "dev", "payload": {"repo": "a/b"}}) + "\n")
    problems = swebench_lite.readiness_problems("swebench_verified", tmp_path)
    assert problems[0].startswith("1 bare git mirror(s) missing (e.g. a/b)") and "harness venv" in problems[1]
    (swebench_lite._mirror_dir("a/b", tmp_path)).mkdir(parents=True)
    (swebench_lite._mirror_dir("a/b", tmp_path) / "HEAD").write_text("ref: refs/heads/main\n")
    venv = swebench_lite.harness_dir(tmp_path) / "venv"
    stamp = venv / "lib" / "python3.12" / "site-packages" / "swebench-5.0.2.dist-info" / "direct_url.json"
    stamp.parent.mkdir(parents=True)
    (venv / "bin").mkdir()
    (venv / "bin" / "python").write_text("")
    stamp.write_text(json.dumps({"vcs_info": {"commit_id": "0" * 40}}))
    assert swebench_lite.readiness_problems("swebench_verified", tmp_path) == [
        f"the SWE-bench harness venv at commit {swebench_lite.HARNESS_COMMIT[:12]} is not installed"
    ]
    stamp.write_text(json.dumps({"vcs_info": {"commit_id": swebench_lite.HARNESS_COMMIT}}))
    assert swebench_lite.readiness_problems("swebench_verified", tmp_path) == []


_FAKE_HARNESS = """#!{python}
import json, os, pathlib, sys
args = sys.argv[sys.argv.index("-c") + 2:]
opt = {{args[i]: args[i + 1] for i in range(0, len(args), 2)}}
assert opt["--max_workers"] == "1" and opt["--split"] == "test" and opt["--timeout"] == "1800", opt
leaked = sorted(k for k in os.environ if "SECRET" in k or k.endswith("_API_KEY"))
(instance,) = json.loads(pathlib.Path(opt["--dataset_name"]).read_text())
(pred,) = json.loads(pathlib.Path(opt["--predictions_path"]).read_text())
log_dir = pathlib.Path("logs/evaluation") / opt["--run_id"] / pred["model_name_or_path"] / opt["--instance_ids"]
log_dir.mkdir(parents=True)
resolved = pred["model_patch"] == instance["patch"] and not leaked and os.environ.get("PYTHON_DOTENV_DISABLED") == "1"
(log_dir / "report.json").write_text(json.dumps({{instance["instance_id"]: {{"resolved": resolved, "patch_successfully_applied": True}}}}))
"""


def test_swebench_run_harness_hands_upstream_one_row_and_no_secrets(tmp_path, monkeypatch):
    fake = tmp_path / "fake-harness-python"
    fake.write_text(_FAKE_HARNESS.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    monkeypatch.setenv("BENCH_SECRET_TOKEN", "must-not-leak")
    monkeypatch.setattr(swebench_lite, "_remove_container", lambda name: None)
    answer = {
        "repo": "acme/calc",
        "base_commit": "abc",
        "patch": "GOLD",
        "test_patch": "",
        "fail_to_pass": ["t"],
        "pass_to_pass": [],
        "eval_script": "",
        "image": "img",
        "log_parser": "parse_log_pytest",
        "eval_type": "pass_and_fail",
    }
    case = br.Case("acme__calc-1", {})
    assert swebench_lite.run_harness(case, "GOLD", answer, python=fake)["resolved"] == 1.0
    assert swebench_lite.run_harness(case, "OTHER", answer, python=fake)["resolved"] == 0.0


def test_swebench_bootstrap_never_loads_dotenv(tmp_path):
    pkg = tmp_path / "swebench" / "harness"
    pkg.mkdir(parents=True)
    (tmp_path / "swebench" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "run_evaluation.py").write_text("from dotenv import load_dotenv\nassert load_dotenv() is False\nimport sys\nprint(sys.argv[1:])\n")
    (tmp_path / "dotenv.py").write_text("def load_dotenv(*a, **k):\n    raise SystemExit('read .env')\n")
    res = subprocess.run(
        [sys.executable, "-c", swebench_lite._HARNESS_BOOTSTRAP, "--run_id", "r"],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "['--run_id', 'r']"


# ---------------------------------------------------------------------------------------------
# Aider Polyglot: upstream benchmark/benchmark.py::run_unit_tests
# ---------------------------------------------------------------------------------------------

AIDER_HEADER, AIDER_ROWS = _vectors("aider_polyglot")
_AIDER_DATA = br.dataset.default_data_dir() / "aider_polyglot"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_aider_vector_header_matches_pin():
    up = aider_polyglot.BENCHMARK.upstream
    assert set(AIDER_HEADER) == HEADER_KEYS and AIDER_HEADER["evidence"] == "executed"
    assert (AIDER_HEADER["benchmark"], AIDER_HEADER["upstream_repo"], AIDER_HEADER["upstream_commit"]) == ("aider_polyglot", up.repo, up.commit)
    assert AIDER_HEADER["scorer_symbol"] == up.scorer_symbol == "benchmark/benchmark.py::run_unit_tests"
    assert up.dataset_revision == aider_polyglot.COMMIT
    assert len({row["id"] for row in AIDER_ROWS}) == len(AIDER_ROWS)


def test_aider_test_scripts_are_upstream_verbatim():
    scripts = {row["file"]: row["sha256"] for row in AIDER_ROWS if row["kind"] == "script"}
    assert scripts == {"benchmark/npm-test.sh": _sha(aider_polyglot.NPM_TEST_SH), "benchmark/cpp-test.sh": _sha(aider_polyglot.CPP_TEST_SH)}
    assert "sed -i 's/\\bxtest(/test(/g' *.spec.js" in aider_polyglot.NPM_TEST_SH


def test_aider_upstream_outcomes_map_onto_verdicts():
    runs = [row for row in AIDER_ROWS if row["kind"] == "test_run"]
    assert {row["upstream_outcome"] for row in runs} == {"pass", "fail", "timeout"}
    for row in runs:
        assert row["expected"]["resolved"] == float(row["upstream_outcome"] == "pass"), row["id"]
        assert bool(row["expected"].get("timed_out")) == (row["upstream_outcome"] == "timeout"), row["id"]


@pytest.mark.parametrize("row", [r for r in AIDER_ROWS if "upstream_text" in r], ids=lambda r: r["id"])
def test_aider_java_unskip_matches_upstream(row):
    assert row["removed"] > 0
    assert aider_polyglot._DISABLED.sub("", row["original"]) == row["upstream_text"]


def test_aider_java_unskip_matches_upstream_on_every_exercise():
    zip_path = _AIDER_DATA / "raw" / aider_polyglot.SOURCE_FILE
    if not zip_path.is_file():
        pytest.skip("aider_polyglot raw archive not ingested")
    import zipfile

    rows = [row for row in AIDER_ROWS if row["kind"] == "java_unskip"]
    assert len({row["case"] for row in rows}) == 47 and sum(row["removed"] for row in rows) > 0
    with zipfile.ZipFile(zip_path) as zf:
        prefix = zf.namelist()[0].split("/")[0]
        for row in rows:
            original = zf.read(f"{prefix}/java/exercises/practice/{row['case'].split('/')[1]}/{row['test_file']}").decode()
            assert _sha(original) == row["original_sha256"]
            assert _sha(aider_polyglot._DISABLED.sub("", original)) == row["upstream_sha256"], row["id"]


_SLOW_AIDER = os.environ.get("BENCHRUNNER_POLYGLOT_SLOW") == "1"


@pytest.mark.parametrize("row", [r for r in AIDER_ROWS if r["kind"] == "test_run"], ids=lambda r: r["id"])
def test_aider_grade_reproduces_upstream_run_unit_tests(row):
    """Replay each probe through BenchRunner's grade on this host (Python always; C++ and the 180 s hang opt-in)."""
    language = row["case"].split("/")[0]
    if (language != "python" or row["probe"] == "hangs") and not _SLOW_AIDER:
        pytest.skip("set BENCHRUNNER_POLYGLOT_SLOW=1 to replay C++ builds and the 180 s timeout probe")
    if not (_AIDER_DATA / "key.jsonl").is_file():
        pytest.skip("aider_polyglot not ingested")
    case = next(c for c in br.dataset.cases(_AIDER_DATA, split=None) if c.id == row["case"])
    missing = aider_polyglot.missing_toolchain(language, case.payload["starter_files"])
    if missing:
        pytest.skip(f"host lacks {missing}")
    answer = br.dataset.key(_AIDER_DATA)[row["case"]]
    assert aider_polyglot.grade(case, {"patch": row["patch"]}, answer) == row["expected"]


def _aider_zip(tmp_path: Path) -> Path:
    import zipfile

    raw = tmp_path / "raw"
    raw.mkdir()
    base = f"polyglot-benchmark-{aider_polyglot.COMMIT}/rust/exercises/practice/demo/"
    with zipfile.ZipFile(raw / aider_polyglot.SOURCE_FILE, "w") as zf:
        zf.writestr(base + ".meta/config.json", json.dumps({"files": {"solution": ["src/lib.rs", "Cargo.toml"], "test": ["tests/demo.rs"], "example": [".meta/example.rs"]}}))
        zf.writestr(base + ".docs/introduction.md", "Intro.\n")
        zf.writestr(base + ".docs/instructions.md", "Do it.\n")
        zf.writestr(base + ".docs/instructions.append.md", "Also this.\n")
        zf.writestr(base + ".docs/hints.md", "HINT: not part of upstream's prompt\n")
        zf.writestr(base + "src/lib.rs", "pub fn f() {}\n")
        zf.writestr(base + "Cargo.toml", '[package]\nname = "demo"\n')
        zf.writestr(base + "tests/demo.rs", "#[test]\n#[ignore]\nfn t() {}\n")
        zf.writestr(base + ".meta/example.rs", "pub fn f() { }\n")
    return raw


def test_aider_prompt_and_editable_files_follow_run_test_real(tmp_path):
    ((case, answer),) = list(aider_polyglot.read(_aider_zip(tmp_path)))
    assert case.payload["instructions"] == "Intro.\nDo it.\nAlso this.\n" + aider_polyglot.INSTRUCTIONS_ADDENDUM.format(file_list="lib.rs")
    assert case.payload["editable_files"] == answer["editable_files"] == ["src/lib.rs"]
    assert "Cargo.toml" in case.payload["starter_files"] and answer["reference_files"] == {"src/lib.rs": "pub fn f() { }\n"}
    assert aider_polyglot._cargo_needs_crates('[package]\nname = "x"\n\n[dependencies]\nrand = "0.8"\n')
    assert not aider_polyglot._cargo_needs_crates('[package]\nname = "x"\n\n[dependencies]\n\n[dev-dependencies]\n')


def test_aider_published_splits_are_pinned():
    held, dev = aider_polyglot._PUBLISHED_HELDOUT, aider_polyglot._PUBLISHED_DEV
    assert (len(held), len(dev), held & dev) == (95, 130, frozenset())
    placed = aider_polyglot.BENCHMARK.placed
    assert placed(br.Case("python/proverb", {})) == "heldout" and placed(br.Case("python/zipper", {})) == "dev"
    assert placed(br.Case("python/not-in-this-revision", {})) is None


def test_aider_timeout_is_a_failed_attempt_and_exit_code_decides(tmp_path, monkeypatch):
    case = br.Case("python/demo", {"language": "python", "exercise": "demo", "editable_files": ["demo.py"], "starter_files": {"demo.py": "x = 0\n"}})
    answer = {"language": "python", "exercise": "demo", "editable_files": ["demo.py"], "test_files": {"demo_test.py": "def test(): pass\n"}}
    patch = "diff --git a/demo.py b/demo.py\n--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-x = 0\n+x = 1\n"
    seen: list[str] = []
    now = {"outcome": ""}

    def fake_run(case, root, language, slug, test_files, **kw):
        seen.append((root.workspace / "demo_test.py").read_text())
        log = root.scratch / "log"
        log.write_text("")
        outcome = now["outcome"]
        return types.SimpleNamespace(timed_out=outcome == "timeout", returncode={"pass": 0, "fail": 1, "timeout": -9}[outcome], stdout_path=log, stderr_path=log)

    monkeypatch.setattr(aider_polyglot, "run_unit_tests", fake_run)
    for outcome, verdict in (
        ("pass", {"resolved": 1.0, "score": 1.0, "patch_applied": 1.0}),
        ("fail", {"resolved": 0.0, "score": 0.0, "patch_applied": 1.0}),
        ("timeout", {"resolved": 0.0, "score": 0.0, "patch_applied": 1.0, "timed_out": 1.0}),
    ):
        now["outcome"] = outcome
        assert aider_polyglot.grade(case, {"patch": patch}, answer, container_image="unused", data_root=tmp_path) == verdict
    assert seen == ["def test(): pass\n"] * 3


def test_aider_check_ready_names_each_missing_toolchain(monkeypatch, tmp_path):
    monkeypatch.setattr(aider_polyglot.shutil, "which", lambda name: "/usr/bin/" + name if name in ("bwrap", "bash", "cmake", "make", "c++") else None)
    with br.dataset.using_data_dir(tmp_path), pytest.raises(br.Misconfigured) as err:
        aider_polyglot.BENCHMARK.check_ready()
    text = str(err.value)
    for needle in ("go: 'go'", "rust: 'cargo'", "'rustc'", "offline crate cache", "javascript: 'node'", "upstream's npm package set", "java: 'sh'", "'javac'", "offline Gradle home"):
        assert needle in text
    # A C++ exercise without Boost or TBB needs only the compilers; one that finds Boost needs its headers.
    monkeypatch.setattr(aider_polyglot, "_BOOST_HEADER", tmp_path / "absent.hpp")
    assert aider_polyglot.missing_toolchain("cpp", {"CMakeLists.txt": "project(clock)\n"}) == []
    assert aider_polyglot.missing_toolchain("cpp", {"CMakeLists.txt": "find_package(Boost 1.58 REQUIRED)\n"}) == ["Boost headers (libboost-all-dev)"]
    with pytest.raises(br.ScoringError, match="requires 'go'"):
        aider_polyglot.grade(br.Case("go/x", {"language": "go", "starter_files": {}}), {"patch": "diff"}, {"language": "go"})


def test_aider_toolchains_inside_home_are_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(aider_polyglot.Path, "home", classmethod(lambda cls: tmp_path))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "node").write_text("")
    monkeypatch.setattr(aider_polyglot.shutil, "which", lambda name: str(tmp_path / "bin" / name) if name == "node" else None)
    assert aider_polyglot._system_tool("node") is None
