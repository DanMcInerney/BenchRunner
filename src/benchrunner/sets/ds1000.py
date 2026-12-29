"""DS-1000: 1,000 realistic data-science Python code generation tasks across 7 libraries.

Upstream: Lai et al. ICML 2023 (`xlangai/DS-1000` dataset, CC-BY-SA-4.0). Evaluator of record:
`xlang-ai/DS-1000` @ cddd24520f374c6cdf3497adf058467394f3cf0b (CC-BY-SA-4.0), reproduced step by step:

1. Prompt: the dataset `prompt`, sent as is (`run_inference.py`).
2. Extraction: `run_inference.py` cuts the generation at its stop words (`</code>`, `# SOLUTION END`), then
   `test_ds1000.py::postprocess` (transcribed below) cuts at `</code>`, drops "```python", cuts at "```", cuts at
   "\\nEND SOLUTION" and drops `<code>`. Nothing else: leading prose stays in, and indentation is kept.
3. Program: `eval_ds1000` runs `code_context + "\\n" + f"code = {repr(answer)}\\n" + "test_execution(code)\\n"`, plus
   `"test_string(code)\\n"` when the context defines it.
4. Verdict: `execution.py::check_correctness(program, timeout=120)`: `exec(program, {})` in a forked worker inside a
   temporary directory under `swallow_io()` and `time_limit(120)` (no reliability guard); the parent joins for 121 s
   and anything but "passed" scores 0. The mean over problems is pass@1.

Perturbation variants of the same origin problem share a `Case.group` so they never split across `dev` and
`heldout`. Upstream pins its environment (`environment.yml`: Python 3.10, numpy 1.26.4, pandas 1.5.3, scipy 1.12.0,
matplotlib 3.8.4, scikit-learn 1.4.0, torch 2.2.0, tensorflow-cpu 2.16.1, ...). Where this host cannot reproduce it the
verdict is unmeasured (`ScoringError`), never 0: a problem whose own imports are missing here; a response failing on a
module upstream's environment has and this host lacks; and a failing response to a problem whose reference solution
also fails here (checked once per problem).
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import generate, score
from ..dataset import Case, Source
from ..declarative import read_records
from ..types import FunctionSolver, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin
from ._code_utils import FORK_JOIN_SOURCE, HUMAN_EVAL_EXECUTION_SOURCE, extract_output_text, run_upstream_check, strip_thinking
from ._scorer_deps import require_scorer_modules

COMMIT = "5971d92ccc491efd513c72e5f80e1e97a07a269b"
EVAL_REPO = "xlang-ai/DS-1000"
EVAL_COMMIT = "cddd24520f374c6cdf3497adf058467394f3cf0b"
SOURCE_FILE = "test.jsonl"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://huggingface.co/datasets/xlangai/DS-1000/resolve/{COMMIT}/{SOURCE_FILE}",
        sha256="57b93fbde78ba5d0cc622648b1f0770a29c8cede9ad50d6cfc2d6598f8140702",
    ),
)

TIMEOUT_S = 120.0
"""`eval_ds1000`: `check_correctness(test_program, timeout=120)`; the parent joins for `timeout + 1`."""
_SANDBOX_MARGIN_S = 30.0
STOP_WORDS = ("</code>", "# SOLUTION END")
"""`run_inference.py`: each generation is cut at these, in order."""

# Top-level import names in upstream's environment: the `uv pip compile --python-version 3.10` closure of
# environment.yml's packages, mapped from distribution to import name, plus the Python 3.10 standard-library
# modules removed by 3.12.
_UPSTREAM_ENV_MODULE_NAMES = """
    _distutils_hack absl astunparse asynchat asyncore certifi charset_normalizer clang contourpy cycler distutils
    filelock flatbuffers fontTools fsspec functorch gast gensim google grpc h5py idna imp isympy jinja2 joblib keras
    kiwisolver markdown markdown_it markupsafe matplotlib mdurl ml_dtypes mpl_toolkits mpmath namex networkx numpy
    nvidia opt_einsum optree packaging pandas pasta patsy PIL pkg_resources pygments pylab pyparsing dateutil pytz yaml
    requests rich scipy seaborn setuptools six sklearn smart_open smtpd statsmodels sympy tensorboard
    tensorboard_data_server tensorflow tensorflow_io_gcs_filesystem termcolor threadpoolctl torch torchgen triton
    typing_extensions urllib3 werkzeug wheel wrapt xgboost
"""
UPSTREAM_ENV_MODULES = frozenset(_UPSTREAM_ENV_MODULE_NAMES.split())


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


GRADING_REVISION = ";".join(
    [f"{EVAL_REPO}@{EVAL_COMMIT}"]
    + [f"{n}=={_dist_version(n)}" for n in ("numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "torch", "tensorflow")]
)


def postprocess(code: list | str) -> str:
    """`test_ds1000.py::postprocess` @ cddd245 (xlang-ai/DS-1000, CC-BY-SA-4.0), verbatim."""
    # whereas Codex002 naturally followed the given format, GPT3.5/GPT4 generates all kinds of tags despite being asked not to
    if type(code) is list:
        code = code[0]
    code = code.split("</code>")[0]
    code = code.replace("```python", "")
    code = code.split("```")[0]
    code = code.split("\nEND SOLUTION")[0]
    code = code.replace("<code>", "")
    return code


def extract_answer(text: str) -> str:
    """The answer upstream executes for a response: run_inference.py's stop words, then `postprocess`."""
    code = strip_thinking(text)
    for stop_word in STOP_WORDS:
        code = code.split(stop_word)[0]
    return postprocess(code)


def test_program(code_context: str, answer: str) -> str:
    """`eval_ds1000`'s per-problem program, verbatim."""
    return (
        code_context
        + "\n"
        + f"code = {answer!r}\n"
        + "test_execution(code)\n"
        + ("test_string(code)\n" if "test_string(" in code_context else "\n")
    )


# execution.py::_unsafe_execute and check_correctness @ cddd245 around BenchRunner's environment checks. The helpers
# are human-eval's (HUMAN_EVAL_EXECUTION_SOURCE), which execution.py copies; the fork and `p.join(timeout + 1)` are
# `_br_fork_join`, and a worker that reports nothing is upstream's empty result: "timed out".
_HARNESS_DRIVER = r"""
import ast as _ast
import importlib.util as _importlib_util
import json as _json
import re as _re

_MISSING_RE = _re.compile(r"No module named '([^']+)'")


def _imports(src):
    try:
        tree = _ast.parse(src)
    except SyntaxError:
        return set()
    mods = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            mods.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, _ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return mods


def _context_imports(code_context):
    mods = _imports(code_context)
    try:
        tree = _ast.parse(code_context)
    except SyntaxError:
        return mods
    for node in tree.body:
        if isinstance(node, _ast.Assign) and any(isinstance(t, _ast.Name) and t.id == "exec_context" for t in node.targets):
            if isinstance(node.value, _ast.Constant) and isinstance(node.value.value, str):
                mods |= _imports(node.value.value.replace("[insert]", "pass"))
    return mods


def _absent(name):
    try:
        return _importlib_util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def run(InfraError, TestTimeoutError, spec_bytes):
    spec = _json.loads(spec_bytes.decode("utf-8"))
    del spec_bytes
    program = spec["program"]
    timeout = float(spec["timeout"])

    # BenchRunner: a problem whose own imports are not installed here is not measurable on this host.
    missing = sorted(m for m in _context_imports(spec["code_context"]) if _absent(m))
    if missing:
        raise InfraError(f"missing DS-1000 problem library: {', '.join(missing)}")

    def child():
        # execution.py::_unsafe_execute (verbatim apart from returning its result string).
        with create_tempdir():

            # These system calls are needed when cleaning up tempdir.
            import os
            import shutil
            rmtree = shutil.rmtree
            rmdir = os.rmdir
            chdir = os.chdir

            # Disable functionalities that can make destructive changes to the test.
            # reliability_guard()

            try:
                exec_globals = {}
                with swallow_io():
                    with time_limit(timeout):
                        exec(program, exec_globals)
                result = "passed"
            except TimeoutException:
                result = "timed out"
            except BaseException as e:
                result = f"failed: {e}"

            # Needed for cleaning up.
            shutil.rmtree = rmtree
            os.rmdir = rmdir
            os.chdir = chdir
        return result.encode("utf-8", "replace")

    # check_correctness: p.join(timeout=timeout + 1); no result -> "timed out".
    payload, _overran = _br_fork_join(child, timeout + 1)
    result = payload.decode("utf-8") if payload is not None else "timed out"
    if result == "passed":
        return
    # BenchRunner: a failure on a module upstream's environment installs but this host lacks is an environment gap.
    upstream_env = set(spec["upstream_env_modules"])
    for name in _MISSING_RE.findall(result):
        top = name.split(".")[0]
        if top in upstream_env and _absent(top):
            raise InfraError(f"response needs `{top}`, which upstream's environment installs and this host lacks")
    if result == "timed out":
        raise TestTimeoutError(result)
    raise AssertionError(result[:300])
"""

_HARNESS_SOURCE = HUMAN_EVAL_EXECUTION_SOURCE + FORK_JOIN_SOURCE + _HARNESS_DRIVER


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = read_records(raw, SOURCE_FILE)
    for row in rows:
        meta = dict(row["metadata"])
        pid = int(meta["problem_id"])
        library = str(meta["library"]).strip()
        origin_id = int(meta.get("perturbation_origin_id", pid))
        perturbation = str(meta.get("perturbation_type") or "Origin").strip()
        cid = f"ds1000-{library.lower()}-{pid:04d}"
        group = f"ds1000-{library.lower()}-origin-{origin_id}"
        yield generate.pair(
            cid,
            str(row["prompt"]),
            {
                "reference_code": str(row["reference_code"]),
                "code_context": str(row["code_context"]),
                "library": library,
                "perturbation_type": perturbation,
                "band": library,
            },
            group=group,
            data={
                "problem_id": pid,
                "library": library,
                "perturbation_type": perturbation,
            },
        )


def check_correctness(answer: Mapping[str, Any], code: str, *, sandbox_timeout_s: float | None = None) -> Any:
    """`check_correctness(test_program(code_context, code), timeout=120)` inside the sandbox."""
    code_context = str(answer["code_context"])
    spec = {
        "program": test_program(code_context, code),
        "code_context": code_context,
        "timeout": TIMEOUT_S,
        "upstream_env_modules": sorted(UPSTREAM_ENV_MODULES),
    }
    return run_upstream_check(
        {},
        _HARNESS_SOURCE,
        prefix="ds1000",
        name="ds1000",
        timeout_s=sandbox_timeout_s if sandbox_timeout_s is not None else TIMEOUT_S + 1 + _SANDBOX_MARGIN_S,
        needs_packages=True,
        stdin_bytes=json.dumps(spec).encode("utf-8"),
    )


_REFERENCE_LOCK = threading.Lock()
_REFERENCE_TASK_LOCKS: dict[str, threading.Lock] = {}
_REFERENCE_PASSES: dict[str, bool] = {}


def reference_passes_here(answer: Mapping[str, Any]) -> bool:
    """Does the problem's `reference_code` pass on this host? Cached per problem."""
    key = hashlib.sha256(json.dumps([str(answer["code_context"]), str(answer["reference_code"])]).encode("utf-8")).hexdigest()
    with _REFERENCE_LOCK:
        task_lock = _REFERENCE_TASK_LOCKS.setdefault(key, threading.Lock())
    with task_lock:
        if key not in _REFERENCE_PASSES:
            _REFERENCE_PASSES[key] = check_correctness(answer, str(answer["reference_code"])).passed
        return _REFERENCE_PASSES[key]


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """run_inference stop words -> `postprocess` -> `check_correctness`; `passed` is upstream's per-problem score."""
    del case
    verdict = check_correctness(answer, extract_answer(extract_output_text(output)))
    if not verdict.passed and not reference_passes_here(answer):
        raise ScoringError(
            "ds1000: the problem's reference solution fails on this host (upstream's pinned environment passes it), "
            "so this failure cannot be told apart from an environment difference"
        )
    passed = float(verdict.passed)
    return {"score": passed, "passed": passed, "timed_out": float(verdict.timed_out)}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver returning each problem's official `reference_code`."""
    return FunctionSolver(
        name="ds1000-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": answers[case.id]["reference_code"]}),
    )


def measurable_here(case: Case, answer: Mapping[str, Any]) -> bool:
    """Can this host grade the task? Only where its own reference solution passes: otherwise a library the task imports is
    missing or behaves differently from upstream's environment, and `grade` leaves every failure on it unmeasured."""
    del case
    try:
        return reference_passes_here(answer)
    except ScoringError:
        return False


def check_ready() -> None:
    """Most problems need numpy, pandas, scipy or matplotlib; without them every case would be unmeasured."""
    require_scorer_modules("ds1000", "numpy", "pandas", "scipy", "matplotlib")


SCORER_NOTE = (
    "Per-problem pass/fail of upstream's pipeline: run_inference stop words -> test_ds1000.postprocess -> "
    "eval_ds1000 program -> execution.check_correctness(timeout=120); the mean is pass@1. Departures: (1) code runs on "
    "this host's Python and libraries, not upstream's environment.yml (Python 3.10, numpy 1.26.4, pandas 1.5.3, scipy "
    "1.12.0, matplotlib 3.8.4, scikit-learn 1.4.0, torch 2.2.0, tensorflow-cpu 2.16.1); problems whose imports are "
    "missing here, responses failing on a module only upstream's environment has, and failures on problems whose "
    "reference solution also fails here are unmeasured, not 0; (2) the sandbox has no network; (3) upstream decodes "
    "greedily with max_new_tokens=1024, which this harness does not impose on solvers; (4) <think> blocks are removed "
    "before extraction (API providers return reasoning separately)."
)

_BENCHMARK = generate.benchmark(
    "ds1000",
    read,
    grade_fn=grade,
    metric="passed",
    area="Software and digital systems",
    mission="Write the Python data-science solution snippet that satisfies the prompt constraints and passes all hidden execution tests.",
    sources=SOURCES,
    licence="CC-BY-SA-4.0",
    heldout=0.8,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo=EVAL_REPO,
        commit=EVAL_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=EVAL_COMMIT,
        scorer_symbol="test_ds1000.py::eval_ds1000",
    ),
    gold_solver=gold_solver,
)

BENCHMARK = dataclasses.replace(
    _BENCHMARK,
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
    grading_revision=GRADING_REVISION,
    measurable_here=measurable_here,
)
