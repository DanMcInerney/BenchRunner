"""SWE-bench Verified: 500 human-validated GitHub issues, graded by SWE-bench's own evaluation harness.

Upstream of record: `SWE-bench/SWE-bench` @ `02e7a74ffd0b707aab73d203fe87bdc7c76afc8e` (MIT),
`swebench/harness/run_evaluation.py::run_instance` -> `swebench/harness/grading.py::get_eval_report`,
run on each instance's official `swebench/sweb.eval.x86_64.<id>` image.
Data: `SWE-bench/SWE-bench_Verified` @ `78f471bf` (the v5 release the harness reads: each row carries
`eval_script`, `log_parser`, `eval_type` and `image`). Against the earlier `princeton-nlp` revision
`c104f840` it changes only PASS_TO_PASS of astropy__astropy-7606 and django__django-10097.

The workspace, the harness driver, the outcome mapping, the setup command and the readiness gate are
shared with `swebench_lite` (see its docstring). Run
`python -m benchrunner.sets.swebench_lite setup swebench_verified` after ingesting.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..dataset import Case, Source
from . import swebench_lite

COMMIT = "78f471bf655a3137b2e8a75af1501690ec009ec3"
SOURCES = (
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/resolve/{COMMIT}/data/test-00000-of-00001.parquet",
        sha256="030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25",
    ),
)

ensure_mirror = swebench_lite.ensure_mirror
prepare_workspace = swebench_lite.prepare_workspace
gold_solver = swebench_lite.gold_solver
grade = swebench_lite.grade


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    for row in pq.read_table(raw / "test.parquet").to_pylist():
        iid = str(row["instance_id"])
        payload = {
            "repo": str(row["repo"]),
            "base_commit": str(row["base_commit"]),
            "version": str(row["version"]),
            "problem_statement": str(row["problem_statement"]),
        }
        band = str(row.get("difficulty") or "").strip() or "unknown"
        yield Case(id=iid, payload=payload, group=iid), swebench_lite.harness_answer(row, band=band)


BENCHMARK = swebench_lite.harness_benchmark("swebench_verified", read, sources=SOURCES, dataset_revision=COMMIT)
