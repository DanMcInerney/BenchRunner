"""Offline unit, synthetic-ingest, sandbox-isolation, and E2E conformance tests for Batch 2a Coding benchmarks.

Covers:
- `humaneval_plus` (EvalPlus HumanEval+: upstream sanitize + untrusted_check executed in the sandbox)
- `mbpp_plus` (EvalPlus MBPP+: upstream sanitize + untrusted_check executed in the sandbox)
- `livecodebench` (LiveCodeBench v6 stdin + functional, sandboxed `isolated_python`)
- `bigcodebench` (BigCodeBench v0.1.4 unittest, sandboxed `isolated_python`)
- `ds1000` (DS-1000 test_string + test_execution, sandboxed `isolated_python`)
- `cruxeval` (CRUXEval-O + CRUXEval-I, upstream `evaluate_score` executed in the sandbox)
- `spider` (Spider Text-to-SQL with DDL schema context, upstream execution + exact-set-match evaluation)
"""

from __future__ import annotations

import base64
import gzip
import json
import pickle
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import conformance, dataset, sandbox
from benchrunner.dataset import Case
from benchrunner.grades import GradedRecord
from benchrunner.sets import (
    _evalplus,
    bigcodebench,
    cruxeval,
    ds1000,
    humaneval_plus,
    livecodebench,
    mbpp_plus,
    source_mode,
    spider,
)
from benchrunner.sets._code_utils import (
    extract_code,
    extract_output_text,
)
from benchrunner.types import ScoringError, Status, TaskKind

ALL_BATCH2_CODING = (
    humaneval_plus.BENCHMARK,
    mbpp_plus.BENCHMARK,
    livecodebench.BENCHMARK,
    bigcodebench.BENCHMARK,
    ds1000.BENCHMARK,
    cruxeval.BENCHMARK,
    spider.BENCHMARK,
)

CODE_EXEC_BENCHMARKS = (
    humaneval_plus.BENCHMARK,
    mbpp_plus.BENCHMARK,
    livecodebench.BENCHMARK,
    bigcodebench.BENCHMARK,
    ds1000.BENCHMARK,
)

MALFORMED_OUTPUTS: tuple[Any, ...] = (
    None,
    {},
    {"unexpected": "garbage"},
    {"text": None},
    {"text": ""},
    {"text": "   \n\t  "},
)


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _ingest_from_raw(bench: br.Benchmark, raw: Path, data_root: Path) -> dataset.Manifest:
    """Ingest a benchmark from synthetic local fixtures while preserving pinned source metadata."""
    return dataset.write(
        data_root / bench.name,
        bench.name,
        bench.read(raw),
        heldout=bench.heldout,
        vault=bench.vault,
        sources=bench.sources,
        licence=bench.licence,
        placed=bench.placed,
        preserve_groups=bench.preserve_groups,
    )


def _direct_python(_root: sandbox.ExecutionRoot, python: Path, *, verifier: bool = False) -> list[str]:
    """Test double for `sandbox.isolated_python` executing inside the current venv without bwrap."""
    return [str(python)]


def _bwrap_failure_cmd(_root: sandbox.ExecutionRoot, _python: Path, *, verifier: bool = False) -> list[str]:
    """Test double simulating Bubblewrap container namespace failure (`RTM_NEWADDR`)."""
    return [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted\\n'); sys.exit(1)",
    ]


# -- 1. Static Metadata, Fetch Pinning, and Lazy-Import Hygiene ---------------------------


@pytest.mark.parametrize("bench", ALL_BATCH2_CODING, ids=lambda b: b.name)
def test_static_metadata_and_fetch_sources(bench: br.Benchmark) -> None:
    report = conformance.verify_benchmark(bench, data_root=None, run_e2e=False)
    errors = [i for i in report.issues if i.severity == "error"]
    warnings = [i for i in report.issues if i.severity == "warning"]
    assert report.passed, f"{bench.name} failed static conformance: {errors}"
    assert errors == []
    assert warnings == []
    assert bench.task_kind is TaskKind.GENERATE
    assert source_mode(bench) == "fetch"
    assert bench.area == "Software and digital systems"
    assert bench.roles == ()
    assert bench.scale.floor == 0.0
    assert bench.scale.ceiling == 1.0
    assert bench.scale.pass_value == 1.0
    assert len(bench.sources) >= 1
    for src in bench.sources:
        assert src.url.startswith("https://")
        assert len(src.sha256) == 64
        assert not src.gated


@pytest.mark.slow
def test_modules_import_cleanly_without_pyarrow() -> None:
    """Importing Batch 2a coding modules must not eagerly import pyarrow at module load time."""
    script = """
import sys
sys.modules["pyarrow"] = None
from benchrunner.sets import (
    humaneval_plus,
    mbpp_plus,
    livecodebench,
    bigcodebench,
    cruxeval,
    ds1000,
    spider,
)
names = [
    humaneval_plus.BENCHMARK.name,
    mbpp_plus.BENCHMARK.name,
    livecodebench.BENCHMARK.name,
    bigcodebench.BENCHMARK.name,
    cruxeval.BENCHMARK.name,
    ds1000.BENCHMARK.name,
    spider.BENCHMARK.name,
]
assert names == [
    "humaneval_plus",
    "mbpp_plus",
    "livecodebench",
    "bigcodebench",
    "cruxeval",
    "ds1000",
    "spider",
]
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


# -- 2. Shared Code Extraction & Assembly Helpers -----------------------------------------


def test_code_utils_extraction_and_assembly() -> None:
    assert extract_output_text(None) == ""
    assert extract_output_text({}) == ""
    assert extract_output_text({"text": None}) == ""
    assert extract_output_text({"unexpected": "x"}) == ""
    assert extract_output_text({"text": "ok"}) == "ok"

    fenced = "<think>draft ```python\nwrong()\n```</think>\n```python\n    return x + 1\n```"
    assert extract_code(fenced) == "    return x + 1"


# -- 3. Code-Execution Benchmarks (Synthetic Ingest + Mocked-Sandbox Grader Verification) -


def _write_evalplus_release(path: Path, rows: list[dict[str, Any]]) -> None:
    """Synthetic EvalPlus release file (`*.jsonl.gz`, one task per line), as `humaneval_plus`/`mbpp_plus` read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))


EVALPLUS_ZERO = {"score": 0.0, "passed": 0.0, "base_passed": 0.0, "timed_out": 0.0}


@pytest.mark.slow
def test_humaneval_plus_ingest_and_grader_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "humaneval_plus" / "raw"
    rows = [
        {
            "task_id": f"HumanEval/{i}",
            "prompt": (
                "from typing import List\n\n"
                "def _shift(v: int) -> int:\n    return v + 1\n\n"
                f"def add_k_{i}(nums: List[int]) -> int:\n"
                f'    """Return sum of _shift(x) + {i}."""\n'
            ),
            "canonical_solution": f"    return sum(_shift(x) + {i} for x in nums)\n",
            "entry_point": f"add_k_{i}",
            "base_input": [[[1, 2]], [[]]],
            "plus_input": [[[5]], [[-3, 4, 9]]],
            "atol": 0,
            "contract": "",
            "test": "unused by EvalPlus's evaluator",
        }
        for i in range(6)
    ]
    _write_evalplus_release(raw / humaneval_plus.SOURCE_FILE, rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(humaneval_plus.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(humaneval_plus.BENCHMARK, raw, data_root)
    assert manifest.cases == 6
    rep = conformance.verify_benchmark(humaneval_plus.BENCHMARK, data_root=data_root, require_data=True, run_e2e=False)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    cases = dataset.cases(data_root / "humaneval_plus", split=None)
    ans = dataset.key(data_root / "humaneval_plus")
    c0 = cases[0]
    a0 = ans[c0.id]
    assert c0.payload["prompt"].startswith(_evalplus.INSTRUCTION_PREFIX + "\n```python\nfrom typing import List")
    assert "base_input" not in json.dumps(c0.payload) and "canonical_solution" not in json.dumps(c0.payload)
    gold = humaneval_plus.gold_solver(ans)

    # (e) Malformed / None / whitespace outputs return 0.0 without touching subprocess.
    monkeypatch.setattr(sandbox, "isolated_python", _bwrap_failure_cmd)
    for bad in MALFORMED_OUTPUTS:
        assert humaneval_plus.grade(c0, bad, a0) == EVALPLUS_ZERO

    # (d) Sandbox/bwrap failure raises ScoringError (NEVER coerced to 0.0).
    with pytest.raises(ScoringError, match=r"sandbox failed to start|RTM_NEWADDR"):
        humaneval_plus.grade(c0, gold.generate_fn(c0, data_root).output, a0)

    def _missing_bwrap(*_a: Any, **_kw: Any) -> list[str]:
        raise ScoringError("untrusted Python requires Bubblewrap")

    monkeypatch.setattr(sandbox, "isolated_python", _missing_bwrap)
    with pytest.raises(ScoringError, match="Bubblewrap"):
        humaneval_plus.grade(c0, gold.generate_fn(c0, data_root).output, a0)

    # (a, b, c) Monkeypatched isolated_python -> real execution through upstream's sanitize + untrusted_check.
    monkeypatch.setattr(sandbox, "isolated_python", _direct_python)
    passed = {"score": 1.0, "passed": 1.0, "base_passed": 1.0, "timed_out": 0.0}
    assert humaneval_plus.grade(c0, gold.generate_fn(c0, data_root).output, a0) == passed
    ep = a0["entry_point"]
    k = int(ep.rsplit("_", 1)[1])
    # sanitize keeps the helper the entry point calls and drops the top-level noise.
    full_fn = f"Sure:\n```python\ndef _shift(v):\n    return v + 1\n\ndef {ep}(nums):\n    return sum(_shift(x) + {k} for x in nums)\n\nprint({ep}([1]))\n```"
    assert humaneval_plus.grade(c0, {"text": full_fn}, a0) == passed
    # Right on the base inputs, wrong on a plus input: HumanEval passes, HumanEval+ does not.
    base_only = f"```python\ndef {ep}(nums):\n    return 0 if nums == [5] else sum(x + 1 + {k} for x in nums)\n```"
    assert humaneval_plus.grade(c0, {"text": base_only}, a0) == {"score": 0.0, "passed": 0.0, "base_passed": 1.0, "timed_out": 0.0}
    assert humaneval_plus.grade(c0, {"text": f"```python\ndef {ep}(nums):\n    return -999\n```"}, a0) == EVALPLUS_ZERO
    # A body-only continuation is not a self-contained script: it does not define the entry point.
    assert humaneval_plus.grade(c0, {"text": "    return sum(_shift(x) for x in nums)"}, a0) == EVALPLUS_ZERO
    assert humaneval_plus.grade(c0, {"text": "    def syntax(((:"}, a0) == EVALPLUS_ZERO
    # Hostile early exit never passes: the worker reports nothing, which upstream records as a timeout.
    hostile = f"```python\ndef {ep}(nums):\n    import os\n    os._exit(0)\n```"
    assert humaneval_plus.grade(c0, {"text": hostile}, a0) == {"score": 0.0, "passed": 0.0, "base_passed": 0.0, "timed_out": 1.0}


@pytest.mark.slow
def test_mbpp_plus_ingest_and_grader_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "mbpp_plus" / "raw"
    rows = [
        {
            "task_id": f"Mbpp/{100 + i}",
            "prompt": f'"""\nWrite a function to multiply a number by {i + 2}.\nassert scale_{i}(3) == {3 * (i + 2)}\n"""\n',
            "canonical_solution": f"import math\ndef scale_{i}(x):\n    return x * {i + 2}\n",
            "entry_point": f"scale_{i}",
            "base_input": [[0], [3], [-2]],
            "plus_input": [[0.5], [1e6]],
            "atol": 0,
            "contract": "",
            "assertion": "unused by EvalPlus's evaluator",
        }
        for i in range(6)
    ]
    _write_evalplus_release(raw / mbpp_plus.SOURCE_FILE, rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(mbpp_plus.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(mbpp_plus.BENCHMARK, raw, data_root)
    assert manifest.cases == 6
    rep = conformance.verify_benchmark(mbpp_plus.BENCHMARK, data_root=data_root, require_data=True, run_e2e=False)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    cases = dataset.cases(data_root / "mbpp_plus", split=None)
    ans = dataset.key(data_root / "mbpp_plus")
    c0 = cases[0]
    a0 = ans[c0.id]
    assert a0["entry_point"] in c0.payload["prompt"]
    assert c0.payload["data"] == {"task_id": int(c0.id.split("/")[1]), "entry_point": a0["entry_point"]}
    gold = mbpp_plus.gold_solver(ans)

    monkeypatch.setattr(sandbox, "isolated_python", _bwrap_failure_cmd)
    for bad in MALFORMED_OUTPUTS:
        assert mbpp_plus.grade(c0, bad, a0) == EVALPLUS_ZERO
    with pytest.raises(ScoringError, match=r"sandbox failed to start|RTM_NEWADDR"):
        mbpp_plus.grade(c0, gold.generate_fn(c0, data_root).output, a0)

    monkeypatch.setattr(sandbox, "isolated_python", _direct_python)
    assert mbpp_plus.grade(c0, gold.generate_fn(c0, data_root).output, a0) == {
        "score": 1.0,
        "passed": 1.0,
        "base_passed": 1.0,
        "timed_out": 0.0,
    }
    ep = a0["entry_point"]
    factor = int(c0.payload["prompt"].split("multiply a number by ")[1].split(".")[0])
    assert mbpp_plus.grade(c0, {"text": f"def {ep}(x):\n    return 0\n"}, a0) == EVALPLUS_ZERO
    # Floats are compared with np.allclose (atol 1e-6 when the task sets none); ints use ==.
    close = f"def {ep}(x):\n    return x * {factor} * (1 + 1e-9) if isinstance(x, float) else x * {factor}\n"
    assert mbpp_plus.grade(c0, {"text": close}, a0)["passed"] == 1.0
    int_only = f"def {ep}(x):\n    return int(x) * {factor}\n"
    assert mbpp_plus.grade(c0, {"text": int_only}, a0) == {"score": 0.0, "passed": 0.0, "base_passed": 1.0, "timed_out": 0.0}
    # A candidate's own `assertion` helper has no say: upstream compares outputs in the worker.
    cheat = f"def assertion(*a, **kw): pass\ndef {ep}(x): return 999999\n"
    assert mbpp_plus.grade(c0, {"text": cheat}, a0)["passed"] == 0.0


@pytest.mark.slow
def test_livecodebench_ingest_and_grader_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "livecodebench" / "raw"

    def _zpriv(tests: list[dict[str, str]]) -> str:
        return base64.b64encode(zlib.compress(json.dumps(tests).encode("utf-8"))).decode("ascii")

    rows = [
        {
            "question_title": f"Double Integer {i}",
            "question_content": f"Read integer N and print 2*N + {i}.",
            "platform": "atcoder",
            "question_id": f"abc_syn_{i}",
            "contest_id": "abc_syn",
            "contest_date": "2025-01-01T00:00:00",
            "starter_code": "",
            "difficulty": "easy",
            "public_test_cases": json.dumps([{"input": "3\n", "output": f"{6 + i}\n", "testtype": "stdin"}]),
            "private_test_cases": _zpriv(
                [
                    {"input": "10\n", "output": f"{20 + i}\n", "testtype": "stdin"},
                    {"input": "1000000000000000000\n", "output": f"{2000000000000000000 + i}\n", "testtype": "stdin"},
                ]
            ),
            "metadata": "{}",
        }
        for i in range(3)
    ] + [
        {
            "question_title": f"Sum Grid {i}",
            "question_content": f"Return sum of integers in 2D grid plus {i}.",
            "platform": "leetcode",
            "question_id": f"lc_syn_{i}",
            "contest_id": "lc_syn",
            "contest_date": "2025-01-02T00:00:00",
            "starter_code": "class Solution:\n    def sumGrid(self, grid: List[List[int]], k: int) -> int:\n        ",
            "difficulty": "medium",
            "public_test_cases": json.dumps(
                [{"input": "[[1, 2], [3, 4]]\n5", "output": str(15 + i), "testtype": "functional"}]
            ),
            "private_test_cases": json.dumps(
                [{"input": "[[0], [10]]\n2", "output": str(12 + i), "testtype": "functional"}]
            ),
            "metadata": json.dumps({"func_name": "sumGrid"}),
        }
        for i in range(3)
    ]
    _write_jsonl(raw / livecodebench.SOURCE_FILE, rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(livecodebench.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(livecodebench.BENCHMARK, raw, data_root)
    assert manifest.cases == 6
    rep = conformance.verify_benchmark(livecodebench.BENCHMARK, data_root=data_root, require_data=True, run_e2e=False)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    cases_by_id = {c.id: c for c in dataset.cases(data_root / "livecodebench", split=None)}
    ans = dataset.key(data_root / "livecodebench")
    c_stdin = cases_by_id["lcb-atcoder-abc_syn_1"]
    c_func = cases_by_id["lcb-leetcode-lc_syn_2"]

    monkeypatch.setattr(sandbox, "isolated_python", _bwrap_failure_cmd)
    for bad in MALFORMED_OUTPUTS:
        assert livecodebench.grade(c_stdin, bad, ans[c_stdin.id]) == {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    with pytest.raises(ScoringError, match=r"sandbox failed to start|RTM_NEWADDR"):
        livecodebench.grade(c_stdin, {"text": "```python\nprint(2 * int(input()) + 1)\n```"}, ans[c_stdin.id])
    # Upstream `extract_code` needs two fence lines: an unfenced program is never run and scores 0.
    assert livecodebench.grade(c_stdin, {"text": "print(2 * int(input()) + 1)"}, ans[c_stdin.id])["passed"] == 0.0

    monkeypatch.setattr(sandbox, "isolated_python", _direct_python)
    # Stdin pass & big-int precision check (off-by-1 at 2e18 must fail, exact must pass).
    assert livecodebench.grade(
        c_stdin,
        {"text": "```python\nn = int(input())\nprint(2 * n + 1)\n```"},
        ans[c_stdin.id],
    ) == {"score": 1.0, "passed": 1.0, "timed_out": 0.0}
    assert livecodebench.grade(
        c_stdin,
        {"text": "```python\nn = int(input())\nprint(2 * n + 2 if n > 100 else 2 * n + 1)\n```"},
        ans[c_stdin.id],
    ) == {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    # Upstream compares integer tokens as `Decimal`s: `2e18 + 1` printed as `...1.0` passes, a near miss fails.
    assert livecodebench.grade(c_stdin, {"text": "```python\nprint(f'{2 * int(input()) + 1}.0')\n```"}, ans[c_stdin.id])["passed"] == 1.0
    assert livecodebench.grade(c_stdin, {"text": "```python\nprint(f'{2 * int(input()) + 1}.000001')\n```"}, ans[c_stdin.id])["passed"] == 0.0

    # Functional pass (uses implicit LeetCode `List` typing!) and assertion failure.
    func_ok = (
        "```python\n"
        "class Solution:\n"
        "    def sumGrid(self, grid: List[List[int]], k: int) -> int:\n"
        "        return sum(sum(r) for r in grid) + k + 2\n"
        "```"
    )
    assert livecodebench.grade(c_func, {"text": func_ok}, ans[c_func.id]) == {
        "score": 1.0,
        "passed": 1.0,
        "timed_out": 0.0,
    }
    func_bad = "```python\nclass Solution:\n    def sumGrid(self, grid, k):\n        return 0\n```"
    assert livecodebench.grade(c_func, {"text": func_bad}, ans[c_func.id]) == {
        "score": 0.0,
        "passed": 0.0,
        "timed_out": 0.0,
    }

    # Security regression #3: _RestrictedUnpickler blocks arbitrary pickle globals on host.
    class _Exploit:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (eval, ("1 + 1",))

    malicious_b64 = base64.b64encode(zlib.compress(pickle.dumps(_Exploit()))).decode("ascii")
    with pytest.raises(pickle.UnpicklingError, match="disallowed pickle global"):
        livecodebench._decode_private_tests_to_json_str(malicious_b64)

    # Security regression (bonus): hidden test spec is passed on stdin, never written to /workspace/_spec.json.
    cheat_read_spec = (
        "```python\n"
        "import os, sys\n"
        "assert not os.path.exists('_spec.json'), 'hidden _spec.json leaked into workspace!'\n"
        "print(int(sys.stdin.read().strip()) * 2 + 1)\n"
        "```"
    )
    assert livecodebench.grade(c_stdin, {"text": cheat_read_spec}, ans[c_stdin.id])["passed"] == 1.0
    cheat_steal_spec = (
        "```python\n"
        "import json\n"
        "spec = json.load(open('_spec.json'))\n"
        "print(spec['public_tests'][0]['output'])\n"
        "```"
    )
    assert livecodebench.grade(c_stdin, {"text": cheat_steal_spec}, ans[c_stdin.id])["passed"] == 0.0


@pytest.mark.slow
def test_bigcodebench_ingest_and_grader_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "bigcodebench" / "raw"
    rows = [
        {
            "task_id": f"BigCodeBench/{i}",
            "complete_prompt": (
                "from collections import Counter\n"
                f"OFFSET = {i}\n\n"
                "def task_func(items):\n"
                '    """Count items and add OFFSET to a key."""\n'
            ),
            "instruct_prompt": f"Count items with offset {i}.",
            "canonical_solution": "    c = Counter(items)\n    c['__offset__'] = OFFSET\n    return c\n",
            "code_prompt": f"from collections import Counter\nOFFSET = {i}\ndef task_func(items):\n",
            "test": (
                "import unittest\n"
                "class TestCases(unittest.TestCase):\n"
                "    def test_counts(self):\n"
                "        res = task_func(['a', 'b', 'a'])\n"
                "        self.assertIsInstance(res, Counter)\n"
                "        self.assertEqual(res['a'], 2)\n"
                "        self.assertEqual(res['__offset__'], OFFSET)\n"
            ),
            "entry_point": "task_func",
            "doc_struct": "{}",
            "libs": "['collections']",
        }
        for i in range(6)
    ]
    _write_parquet(raw / bigcodebench.SOURCE_FILE, rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(bigcodebench.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(bigcodebench.BENCHMARK, raw, data_root)
    assert manifest.cases == 6
    rep = conformance.verify_benchmark(bigcodebench.BENCHMARK, data_root=data_root, require_data=True, run_e2e=False)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    cases = dataset.cases(data_root / "bigcodebench", split=None)
    ans = dataset.key(data_root / "bigcodebench")
    c0 = cases[0]
    a0 = ans[c0.id]
    gold = bigcodebench.gold_solver(ans)

    # Upstream executes every response, an empty one included (as `code_prompt` + `pass`), so a sandbox that
    # cannot start leaves even malformed outputs unmeasured.
    monkeypatch.setattr(sandbox, "isolated_python", _bwrap_failure_cmd)
    for bad in (*MALFORMED_OUTPUTS, gold.generate_fn(c0, data_root).output):
        with pytest.raises(ScoringError, match=r"sandbox failed to start|RTM_NEWADDR"):
            bigcodebench.grade(c0, bad, a0)

    monkeypatch.setattr(sandbox, "isolated_python", _direct_python)
    for bad in MALFORMED_OUTPUTS:
        assert bigcodebench.grade(c0, bad, a0) == {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    assert bigcodebench.grade(c0, gold.generate_fn(c0, data_root).output, a0) == {
        "score": 1.0,
        "passed": 1.0,
        "timed_out": 0.0,
    }
    # Upstream's sanitizer keeps only parseable code: an indented body alone extracts to nothing.
    assert bigcodebench.grade(c0, {"text": "    return Counter()"}, a0) == {
        "score": 0.0,
        "passed": 0.0,
        "timed_out": 0.0,
    }
    # Missing required runtime library in code_prompt -> ScoringError (never coerced to 0.0).
    missing_lib_ans = dict(a0, code_prompt="import _nonexistent_bench_dep_xyz\ndef task_func(items):\n")
    with pytest.raises(ScoringError, match="missing BigCodeBench task library: _nonexistent_bench_dep_xyz"):
        bigcodebench.grade(c0, gold.generate_fn(c0, data_root).output, missing_lib_ans)


@pytest.mark.slow
def test_ds1000_ingest_and_grader_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "ds1000" / "raw"
    rows = [
        {
            "prompt": f"Problem {i}: multiply numpy array `a` by {i + 2}.\nBEGIN SOLUTION\n<code>\n",
            "reference_code": f"result = np.multiply(a, {i + 2})\n",
            "metadata": {
                "problem_id": i,
                "library_problem_id": i,
                "library": "Numpy" if i < 3 else "Pandas",
                "test_case_cnt": 1,
                "perturbation_type": "Origin" if i % 2 == 0 else "Semantic",
                "perturbation_origin_id": i // 2,
            },
            "code_context": (
                "import io\nimport tokenize\nimport numpy as np\n\n"
                'exec_context = r"""\nimport numpy as np\na = test_input\n[insert]\n"""\n\n'
                "def test_string(solution: str):\n"
                "    toks = [t.string for t in tokenize.tokenize(io.BytesIO(solution.encode('utf-8')).readline)]\n"
                "    assert 'multiply' in toks\n\n"
                "def test_execution(solution: str):\n"
                "    code = exec_context.replace('[insert]', solution)\n"
                "    env = {'test_input': np.array([1, 2, 3])}\n"
                "    exec(code, env)\n"
                f"    assert np.array_equal(env['result'], np.array([{i + 2}, {2 * (i + 2)}, {3 * (i + 2)}]))\n"
            ),
        }
        for i in range(6)
    ]
    _write_jsonl(raw / ds1000.SOURCE_FILE, rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(ds1000.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(ds1000.BENCHMARK, raw, data_root)
    assert manifest.cases == 6
    rep = conformance.verify_benchmark(ds1000.BENCHMARK, data_root=data_root, require_data=True, run_e2e=False)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]

    cases = dataset.cases(data_root / "ds1000", split=None)
    ans = dataset.key(data_root / "ds1000")
    c0 = cases[0]
    a0 = ans[c0.id]
    gold = ds1000.gold_solver(ans)

    # Upstream executes every response, an empty one included, so a sandbox that cannot start leaves even
    # malformed outputs unmeasured.
    monkeypatch.setattr(sandbox, "isolated_python", _bwrap_failure_cmd)
    for bad in (*MALFORMED_OUTPUTS, gold.generate_fn(c0, data_root).output):
        with pytest.raises(ScoringError, match=r"sandbox failed to start|RTM_NEWADDR"):
            ds1000.grade(c0, bad, a0)

    monkeypatch.setattr(sandbox, "isolated_python", _direct_python)
    for bad in MALFORMED_OUTPUTS:
        assert ds1000.grade(c0, bad, a0) == {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    assert ds1000.grade(c0, gold.generate_fn(c0, data_root).output, a0) == {
        "score": 1.0,
        "passed": 1.0,
        "timed_out": 0.0,
    }
    # Fails `test_string` (does not use `multiply`) even though value is right!
    k = int(c0.payload["data"]["problem_id"]) + 2
    assert ds1000.grade(c0, {"text": f"result = a * {k}"}, a0) == {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    # Missing required library inside code_context -> ScoringError (never 0.0).
    missing_ctx = dict(a0, code_context="import _nonexistent_ds_lib_xyz\ndef test_execution(s): pass\n")
    with pytest.raises(ScoringError, match="missing DS-1000 problem library: _nonexistent_ds_lib_xyz"):
        ds1000.grade(c0, gold.generate_fn(c0, data_root).output, missing_ctx)


# -- 4. Pure-Deterministic Benchmarks (CRUXEval & Spider: Full Offline E2E Conformance) ---


@pytest.mark.slow
@pytest.mark.skipif(__import__("shutil").which("bwrap") is None, reason="CRUXEval executes the predicted assertion under Bubblewrap")
def test_cruxeval_grading_edge_cases_and_safety() -> None:
    case_out = Case(id="sample_0-output", payload={"prompt": "...", "data": {"subtask": "output"}})
    case_in = Case(id="sample_0-input", payload={"prompt": "...", "data": {"subtask": "input"}})
    ref = {"code": "def f(a, b):\n    return {b: a, a: b}", "input": "1, 2", "output": "{2: 1, 1: 2}", "sample_id": "sample_0"}
    out_key = {**ref, "answer": ref["output"], "subtask": "output"}
    in_key = {**ref, "answer": ref["input"], "subtask": "input"}

    # Upstream executes `assert <output> == <generation>`: Python equality, so key order and spelling do not matter.
    assert cruxeval.grade(case_out, {"text": "assert f(1, 2) == {1: 2, 2: 1}\n[/ANSWER]"}, out_key) == {"score": 1.0, "passed": 1.0}
    assert cruxeval.grade(case_out, {"text": "[ANSWER]\nassert f(1, 2) == {2: 1, 1: 2}\n[/ANSWER]"}, out_key)["passed"] == 1.0
    assert cruxeval.grade(case_out, {"text": "assert f(1, 2) == {1: 1}"}, out_key)["passed"] == 0.0
    # Only text before the first stop sequence counts.
    assert cruxeval.grade(case_out, {"text": "assert f(1, 2) == {1: 1}\n[/ANSWER]\nassert f(1, 2) == {1: 2, 2: 1}"}, out_key)["passed"] == 0.0
    # Copying the call is skipped; a differently spaced call is not (upstream's substring rule).
    assert cruxeval.grade(case_out, {"text": "assert f(1, 2) == f(1, 2)"}, out_key)["passed"] == 0.0
    assert cruxeval.grade(case_out, {"text": "assert f(1, 2) == f(1,2)"}, out_key)["passed"] == 1.0

    # Input prediction: any input that reproduces the output passes; an answer without "f(" is never run.
    assert cruxeval.grade(case_in, {"text": "assert f(1, 2) == {2: 1, 1: 2}"}, in_key)["passed"] == 1.0
    assert cruxeval.grade(case_in, {"text": "assert f(b=2, a=1) == {2: 1, 1: 2}"}, in_key)["passed"] == 1.0
    assert cruxeval.grade(case_in, {"text": "assert f(1, 3) == {2: 1, 1: 2}"}, in_key)["passed"] == 0.0
    assert cruxeval.grade(case_in, {"text": "1, 2"}, in_key)["passed"] == 0.0
    # The prompt ends in "[ANSWER]": a repeated tag stays in the generation and breaks the assertion.
    assert cruxeval.grade(case_in, {"text": "[ANSWER]f(1, 2)[/ANSWER]"}, in_key)["passed"] == 0.0
    for bad in MALFORMED_OUTPUTS:
        assert cruxeval.grade(case_in, bad, in_key) == {"score": 0.0, "passed": 0.0}
        assert cruxeval.grade(case_out, bad, out_key) == {"score": 0.0, "passed": 0.0}

    # Predictions run only inside the sandbox, under upstream's reliability_guard (os.system is None there).
    assert cruxeval.grade(case_out, {"text": "assert f(1, 2) == __import__('os').system('echo pwn')"}, out_key)["passed"] == 0.0
    with pytest.raises(ScoringError, match="timeout"):
        cruxeval.grade(case_out, {"text": "assert f(1, 2) == [x for x in iter(int, 1)]"}, out_key, timeout_s=0.8)


def test_cruxeval_synthetic_ingest_and_full_e2e_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "cruxeval" / "raw"
    rows = [
        {"id": "sample_0", "code": "def f(nums):\n    return sorted(nums)", "input": "[3, 1, 2]", "output": "[1, 2, 3]"},
        {"id": "sample_1", "code": "def f(a, b):\n    return {a: b}", "input": "'x', 10", "output": "{'x': 10}"},
        {"id": "sample_2", "code": "def f():\n    return ['A', 'B']", "input": "", "output": "['A', 'B']"},
        {"id": "sample_3", "code": "def f(s):\n    return len(s)", "input": "''.join(['A'] * 5)", "output": "5"},
        {"id": "sample_4", "code": "def f(x):\n    return x * x", "input": "7", "output": "49"},
        {"id": "sample_5", "code": "def f(d):\n    return list(d.keys())", "input": "dict(k=1, m=2)", "output": "['k', 'm']"},
    ]
    _write_jsonl(raw / cruxeval.SOURCE_FILE, rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(cruxeval.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(cruxeval.BENCHMARK, raw, data_root)
    assert manifest.cases == 12  # 6 functions * 2 subtasks (output + input)

    rep = conformance.verify_benchmark(
        cruxeval.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=6,
    )
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)
    assert rep.metrics["floor_mean"] == pytest.approx(0.0)

    # Verify summary computes separate output_acc and input_acc cleanly.
    all_cases = dataset.cases(data_root / "cruxeval", split=None)
    ans = dataset.key(data_root / "cruxeval")
    recs = {
        c.id: GradedRecord(
            case=c.id,
            status=Status.ANSWERED,
            output={"text": "graded elsewhere"},
            metrics={"score": float(ans[c.id]["subtask"] == "output"), "passed": float(ans[c.id]["subtask"] == "output")},
        )
        for c in all_cases
    }
    # The summary aggregates the grades it is handed; it never grades again.
    summ = cruxeval.summary(all_cases, ans, recs)
    assert summ["output_acc"] == pytest.approx(1.0)
    assert summ["input_acc"] == pytest.approx(0.0)


def _write_spider_artefacts(raw: Path, dbs: dict[str, str], tables: list[dict[str, Any]]) -> None:
    """Stand-ins for spider's pinned grading artefacts: SQLite databases zipped as in spider_data.zip, an empty Punkt model."""
    import sqlite3
    import zipfile

    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / spider.DATA_ZIP, "w") as zf:
        for db_id, script in dbs.items():
            path = raw / f"{db_id}.sqlite"
            con = sqlite3.connect(path)
            con.executescript(script)
            con.commit()
            con.close()
            zf.write(path, f"spider_data/database/{db_id}/{db_id}.sqlite")
            path.unlink()
    with zipfile.ZipFile(raw / spider.PUNKT_ZIP, "w") as zf:
        for name in ("collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab"):
            zf.writestr(f"punkt_tab/english/{name}", "")
    (raw / spider.TABLES_FILE).write_text(json.dumps(tables), encoding="utf-8")


_SPIDER_CONCERT_DB = """
CREATE TABLE stadium (stadium_id INTEGER PRIMARY KEY, name TEXT, location TEXT);
CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, stadium_id INTEGER REFERENCES stadium(stadium_id));
INSERT INTO stadium VALUES (1, 'Stade', 'Paris'), (2, 'Arena', 'London'), (3, 'Dome', 'Tokyo');
INSERT INTO concert VALUES (1, 2), (2, 2), (3, 3), (4, 1);
"""


@pytest.mark.slow
def test_spider_execution_and_exact_set_match_edge_cases(tmp_path: Path) -> None:
    tables = [
        {
            "db_id": "concert_singer",
            "table_names_original": ["stadium", "concert"],
            "table_names": ["stadium", "concert"],
            "column_names_original": [[-1, "*"], [0, "stadium_id"], [0, "name"], [0, "location"], [1, "concert_id"], [1, "stadium_id"]],
            "column_names": [[-1, "*"], [0, "stadium id"], [0, "name"], [0, "location"], [1, "concert id"], [1, "stadium id"]],
            "column_types": ["text", "number", "text", "text", "number", "number"],
            "primary_keys": [1, 4],
            "foreign_keys": [[5, 1]],
        }
    ]
    _write_spider_artefacts(tmp_path / "spider" / "raw", {"concert_singer": _SPIDER_CONCERT_DB}, tables)
    case = Case(id="spider-test-0", payload={"prompt": "Schema..."})
    gold = {
        "query": "SELECT T2.name , count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.location != \"Paris\" GROUP BY T2.stadium_id ORDER BY count(*) ASC;",
        "db_id": "concert_singer",
    }
    with dataset.using_data_dir(tmp_path):
        # Same parse and same denotation: case, whitespace, quotes, aliases, join sides, fences, prose and comments.
        equiv_variants = [
            gold["query"],
            "```sql\n-- count concerts per stadium\nselect s.name, COUNT(*) from concert as c join stadium as s on c.stadium_id = s.stadium_id where s.location != 'Paris' group by s.stadium_id order by count(*)\n```",
            "Here is the SQL query:\nSELECT t2.Name, count( * ) FROM concert AS t1 JOIN stadium AS t2 ON t2.stadium_id = t1.stadium_id WHERE t2.Location != 'Paris' GROUP BY t2.stadium_id ORDER BY count(*) asc",
        ]
        for pred in equiv_variants:
            assert spider.grade(case, {"text": pred}, gold) == {"score": 1.0, "exec": 1.0, "exact": 1.0}, pred
        # Upstream's tokenizer keeps "a=b" as one token, so the prediction does not parse: exact 0 (checked upstream).
        unspaced = "SELECT T2.name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id=T2.stadium_id WHERE T2.location != 'Paris' GROUP BY T2.stadium_id ORDER BY count(*) ASC"
        assert spider.grade(case, {"text": unspaced}, gold) == {"score": 1.0, "exec": 1.0, "exact": 0.0}

        # Upstream's parser has no INNER JOIN: execution still matches, exact set match does not.
        inner = "SELECT T2.name, count(*) FROM concert AS T1 INNER JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.location <> 'Paris' GROUP BY T2.stadium_id ORDER BY count(*)"
        assert spider.grade(case, {"text": inner}, gold) == {"score": 1.0, "exec": 1.0, "exact": 0.0}
        # Exact set match ignores values; execution does not.
        london = "SELECT T2.name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.location != 'London' GROUP BY T2.stadium_id ORDER BY count(*) ASC"
        assert spider.grade(case, {"text": london}, gold) == {"score": 0.0, "exec": 0.0, "exact": 1.0}
        # ORDER BY direction changes both the parse and (gold has ORDER BY) the ordered denotation.
        desc = gold["query"].replace("ASC", "DESC")
        assert spider.grade(case, {"text": desc}, gold) == {"score": 0.0, "exec": 0.0, "exact": 0.0}
        assert spider.grade(case, {"text": "SELECT name FROM stadium"}, gold) == {"score": 0.0, "exec": 0.0, "exact": 0.0}

        for bad in MALFORMED_OUTPUTS:
            assert spider.grade(case, bad, gold) == {"score": 0.0, "exec": 0.0, "exact": 0.0}


@pytest.mark.slow
def test_spider_synthetic_ingest_schema_context_and_full_e2e_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "spider" / "raw"
    raw.mkdir(parents=True)
    dbs = ["db_alpha", "db_beta", "db_gamma", "db_delta", "db_epsilon"]
    tables = [
        {
            "db_id": db,
            "table_names": ["items", "orders"],
            "table_names_original": ["Items", "Orders"],
            "column_names": [[-1, "*"], [0, "id"], [0, "name"], [1, "order id"], [1, "item id"]],
            "column_names_original": [[-1, "*"], [0, "Item_ID"], [0, "Name"], [1, "Order_ID"], [1, "Item_ID"]],
            "column_types": ["text", "number", "text", "number", "number"],
            "primary_keys": [1, 3],
            "foreign_keys": [[4, 1]],
        }
        for db in dbs
    ]
    (raw / spider.TABLES_FILE).write_text(json.dumps(tables), encoding="utf-8")

    val_rows = []
    for db in dbs:
        val_rows.append(
            {
                "db_id": db,
                "question": f"How many items exist in {db}?",
                "query": "SELECT count(*) FROM Items",
                "query_toks": ["SELECT", "count", "(", "*", ")", "FROM", "Items"],
                "query_toks_no_value": ["select", "count", "(", "*", ")", "from", "items"],
                "question_toks": ["How", "many", "items", "exist", "in", db, "?"],
            }
        )
        val_rows.append(
            {
                "db_id": db,
                "question": f"List all item names ordered in {db}.",
                "query": "SELECT T1.Name FROM Items AS T1 JOIN Orders AS T2 ON T1.Item_ID = T2.Item_ID",
                "query_toks": [],
                "query_toks_no_value": [],
                "question_toks": [],
            }
        )
    _write_parquet(raw / spider.VAL_FILE, val_rows)

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(spider.BENCHMARK, tmp_path)

    data_root = tmp_path / "data"
    manifest = _ingest_from_raw(spider.BENCHMARK, raw, data_root)
    assert manifest.cases == 10
    items_db = """
CREATE TABLE Items (Item_ID INTEGER PRIMARY KEY, Name TEXT);
CREATE TABLE Orders (Order_ID INTEGER PRIMARY KEY, Item_ID INTEGER);
INSERT INTO Items VALUES (1, 'bolt'), (2, 'nut');
INSERT INTO Orders VALUES (10, 1), (11, 2), (12, 1);
"""
    _write_spider_artefacts(data_root / "spider" / "raw", dict.fromkeys(dbs, items_db), tables)

    # Verify full schema context is included in prompts without leaking gold SQL.
    all_cases = dataset.cases(data_root / "spider", split=None)
    ans = dataset.key(data_root / "spider")
    for c in all_cases:
        prompt = c.payload["prompt"]
        assert "CREATE TABLE Items" in prompt
        assert "CREATE TABLE Orders" in prompt
        assert "Orders.Item_ID = Items.Item_ID" in prompt
        assert ans[c.id]["query"] not in prompt

    rep = conformance.verify_benchmark(
        spider.BENCHMARK,
        data_root=data_root,
        require_data=True,
        run_e2e=True,
        sample_limit=4,
    )
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)
    assert rep.metrics["floor_mean"] == pytest.approx(0.0)
