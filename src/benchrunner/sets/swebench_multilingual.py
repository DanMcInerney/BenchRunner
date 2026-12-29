"""SWE-bench Multilingual: 300 GitHub issues across 9 languages, graded by SWE-bench's own harness.

Upstream of record: `SWE-bench/SWE-bench` @ `02e7a74ffd0b707aab73d203fe87bdc7c76afc8e` (MIT),
`swebench/harness/run_evaluation.py::run_instance` -> `swebench/harness/grading.py::get_eval_report`,
run on each instance's official `swebench/sweb.eval.x86_64.<id>` image.
Data: `SWE-bench/SWE-bench_Multilingual` @ `846e647b` (Rust, Go, Java, JavaScript, TypeScript, C, C++,
PHP and Ruby across 41 repositories). Every row carries its own `eval_script` (including any build steps
before the test block), `log_parser` (19 parsers: cargo, gotest, maven, gradle, jest, karma, ...) and
`eval_type`; upstream's harness runs the whole script and grades per test with that parser.

The workspace, the harness driver, the outcome mapping, the setup command and the readiness gate are
shared with `swebench_lite` (see its docstring). Run
`python -m benchrunner.sets.swebench_lite setup swebench_multilingual` after ingesting.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ..dataset import Case, Source
from . import swebench_lite

COMMIT = "846e647b9f33c0b51b739d005d13d85493c9af09"
SOURCES = (
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual/resolve/{COMMIT}/data/test-00000-of-00001.parquet",
        sha256="92abca7cb527b41a9f66d03a26ce441ff7319e3a49f985998fd56be4bb9b08b2",
    ),
)

ensure_mirror = swebench_lite.ensure_mirror
prepare_workspace = swebench_lite.prepare_workspace
gold_solver = swebench_lite.gold_solver
grade = swebench_lite.grade

# Solver-visible language label, derived from the upstream log parser that grades the instance.
_PARSER_TO_LANGUAGE: Mapping[str, str] = {
    "parse_log_ant": "java",
    "parse_log_cargo": "rust",
    "parse_log_doctest": "cpp",
    "parse_log_googletest": "cpp",
    "parse_log_gotest": "go",
    "parse_log_gradle_custom": "java",
    "parse_log_immutable_js": "typescript",
    "parse_log_jekyll": "ruby",
    "parse_log_jest": "typescript",
    "parse_log_jq": "c",
    "parse_log_karma": "javascript",
    "parse_log_maven": "java",
    "parse_log_micropython_test": "c",
    "parse_log_phpunit": "php",
    "parse_log_redis": "c",
    "parse_log_rspec_transformed_json": "ruby",
    "parse_log_ruby_unit": "ruby",
    "parse_log_tap": "javascript",
    "parse_log_vitest": "typescript",
}


def infer_language(log_parser: str, repo: str = "") -> str:
    """Map an upstream SWE-bench Multilingual `log_parser` to its canonical programming language."""
    lang = _PARSER_TO_LANGUAGE.get(log_parser.strip())
    if lang:
        return lang
    lower_repo = repo.lower()
    if any(k in lower_repo for k in ("rust", "tokio", "ruff", "ripgrep")):
        return "rust"
    return "other"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    for row in pq.read_table(raw / "test.parquet").to_pylist():
        iid = str(row["instance_id"])
        repo = str(row["repo"])
        language = infer_language(str(row.get("log_parser") or ""), repo)
        payload = {
            "repo": repo,
            "base_commit": str(row["base_commit"]),
            "version": str(row.get("version") or ""),
            "language": language,
            "problem_statement": str(row["problem_statement"]),
        }
        yield Case(id=iid, payload=payload, group=iid), swebench_lite.harness_answer(row, language=language, band=language)


BENCHMARK = swebench_lite.harness_benchmark("swebench_multilingual", read, sources=SOURCES, dataset_revision=COMMIT)
