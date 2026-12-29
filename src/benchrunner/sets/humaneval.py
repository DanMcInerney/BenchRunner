"""OpenAI HumanEval: 164 Python function-synthesis problems, graded the way OpenAI grades chat models.

Upstream of record: `openai/simple-evals` @ 652c89d0ca9df547706735883097e9537d40dc47 (MIT, Copyright (c)
2024 OpenAI), `humaneval_eval.py::HumanEval`. HumanEval's own repository (`openai/human-eval`) scores raw
completions and has no rule for turning a chat response into one; simple-evals is the evaluator the
benchmark's authors publish chat-model HumanEval results with, and it calls human-eval's scorer:
- Prompt: `instruction + sample["prompt"]`, `INSTRUCTION` verbatim.
- Extraction: `find_code`, verbatim: the first ```python block (else the whole response), then
  everything after the first ":\\n    " (meant to drop the signature; with no match it drops only
  the first character, and a helper or import placed before the function is lost).
- Verdict: `human_eval/execution.py::check_correctness(problem, completion, timeout=3.0)` from
  `openai/human-eval` @ b9453e8f1865df0a0057a1383767caa400acfbcf (MIT, Copyright (c) OpenAI): the
  program `prompt + completion + "\\n" + test + "\\n" + f"check({entry_point})"` runs in a forked
  worker under `reliability_guard()`, `swallow_io()`, `time_limit(3.0)` in a temporary directory;
  the parent waits `timeout + 1` seconds and anything but "passed" fails.
- Aggregate: pass@1 averaged over problems (`metric="passed"`).
Data: `openai/openai_humaneval` @ 7dce605, field-for-field identical to human-eval's `data/HumanEval.jsonl.gz`.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import generate, score
from ..dataset import Case, Source
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin
from ._code_utils import (
    FORK_JOIN_SOURCE,
    HUMAN_EVAL_EXECUTION_SOURCE,
    extract_output_text,
    run_upstream_check,
    sandbox_check_ready,
)

COMMIT = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
UPSTREAM_REPO = "openai/simple-evals"
UPSTREAM_COMMIT = "652c89d0ca9df547706735883097e9537d40dc47"
HUMAN_EVAL_COMMIT = "b9453e8f1865df0a0057a1383767caa400acfbcf"
SOURCES = (
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/openai/openai_humaneval/resolve/{COMMIT}/openai_humaneval/test-00000-of-00001.parquet",
        sha256="2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    ),
)

TIMEOUT_S = 3.0
"""simple-evals `evaluate_functional_correctness(..., timeout=3.0)`, passed to `check_correctness`."""
_SANDBOX_MARGIN_S = 30.0

# humaneval_eval.py::HumanEval.__call__ (verbatim).
INSTRUCTION = (
    "Read the following function signature and docstring, and fully implement the function described. "
    "Your response should only contain the code for this function.\n"
)


def find_code(completion: str) -> str:
    """`humaneval_eval.py::HumanEval.__call__.find_code` (verbatim)."""
    pattern = re.compile(r"```python\n(.*?)```", re.DOTALL)
    matches = pattern.findall(completion)
    extracted_answer = matches[0] if len(matches) >= 1 else completion
    extracted_answer = extracted_answer[extracted_answer.find(":\n    ") + 2 :]  # remove signature
    return extracted_answer


def problem_prompt(case: Case) -> str:
    """The HumanEval `prompt` field: the case prompt minus simple-evals' instruction."""
    return str(case.payload["prompt"]).removeprefix(INSTRUCTION)


_HARNESS_DRIVER = r'''
import json as _json


def run(InfraError, TestTimeoutError, spec_bytes):
    try:
        # human_eval/evaluation.py imports numpy in the process that forks every worker, so a candidate's
        # `import numpy` is a cache hit there; a first import under `reliability_guard()` would fail.
        import numpy  # noqa: F401
    except ImportError as exc:
        raise InfraError(f"numpy is unavailable in the sandbox: {exc}")
    spec = _json.loads(spec_bytes.decode("utf-8"))
    del spec_bytes
    problem = {"prompt": spec["prompt"], "test": spec["test"], "entry_point": spec["entry_point"]}
    completion = spec["completion"]
    timeout = float(spec["timeout"])

    def child():
        # human_eval/execution.py::unsafe_execute, verbatim except that `result.append(x)` is
        # `_br_report(x)`: delivered at the same point, before the cleanup that follows can fail.
        with create_tempdir():

            # These system calls are needed when cleaning up tempdir.
            import os
            import shutil

            rmtree = shutil.rmtree
            rmdir = os.rmdir
            chdir = os.chdir

            # Disable functionalities that can make destructive changes to the test.
            reliability_guard()

            # Construct the check program and run it.
            check_program = (
                problem["prompt"]
                + completion
                + "\n"
                + problem["test"]
                + "\n"
                + f"check({problem['entry_point']})"
            )

            try:
                exec_globals = {}
                with swallow_io():
                    with time_limit(timeout):
                        exec(check_program, exec_globals)
                _br_report("passed".encode())
            except TimeoutException:
                _br_report("timed out".encode())
            except BaseException as e:
                _br_report(f"failed: {e}".encode("utf-8", "replace"))

            # Needed for cleaning up.
            shutil.rmtree = rmtree
            os.rmdir = rmdir
            os.chdir = chdir

    # check_correctness: p.join(timeout=timeout + 1); no result -> "timed out".
    payload, _overran = _br_fork_join(child, timeout + 1)
    result = payload.decode("utf-8") if payload is not None else "timed out"
    if result == "passed":
        return
    if result == "timed out":
        raise TestTimeoutError(result)
    raise AssertionError(result[:300])
'''

_HARNESS_SOURCE = HUMAN_EVAL_EXECUTION_SOURCE + FORK_JOIN_SOURCE + _HARNESS_DRIVER


# Dev cases as published before this adapter adopted upstream's prompts (the split is a hash of the prompt).
# Pinned so that a prompt change never moves a case developers have already seen into heldout, or back.
_PUBLISHED_DEV = frozenset(
    f"HumanEval/{n}"
    for n in (
        0, 1, 5, 10, 17, 35, 41, 59, 64, 67, 70, 74, 81, 93, 95, 102, 105, 110, 112, 113, 117, 128, 135, 139, 141,
        144, 151
    )
)


def _published_split(case: Case) -> str:
    return "dev" if case.id in _PUBLISHED_DEV else "heldout"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(raw / "test.parquet").to_pylist()
    for row in rows:
        tid = str(row["task_id"])
        prompt = str(row["prompt"])
        yield generate.pair(
            tid,
            INSTRUCTION + prompt,
            {
                "canonical_solution": str(row["canonical_solution"]),
                "test": str(row["test"]),
                "entry_point": str(row["entry_point"]),
            },
            group=tid,
            data={"entry_point": str(row["entry_point"])},
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, float]:
    """simple-evals `find_code` then human-eval `check_correctness`, inside the sandbox.

    `timeout_s` overrides BenchRunner's sandbox limit (default: upstream's `timeout + 1` plus a margin).
    """
    text = extract_output_text(output)
    if not text:
        # find_code("") == "": the prompt's bare docstring returns None, which fails every check.
        return {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    spec = {
        "prompt": problem_prompt(case),
        "completion": find_code(text),
        "test": str(answer["test"]),
        "entry_point": str(answer["entry_point"]),
        "timeout": TIMEOUT_S,
    }
    verdict = run_upstream_check(
        {},
        _HARNESS_SOURCE,
        prefix="he",
        name="humaneval",
        timeout_s=float(timeout_s) if timeout_s is not None else TIMEOUT_S + 1 + _SANDBOX_MARGIN_S,
        needs_packages=True,
        stdin_bytes=json.dumps(spec).encode("utf-8"),
    )
    passed = float(verdict.passed)
    return {"score": passed, "passed": passed, "timed_out": float(verdict.timed_out)}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver: the problem prompt completed by its `canonical_solution`, as one fenced block.

    `find_code` keeps what follows the first ":\\n    ", so the prompt's own docstring (or a helper's body)
    lands after the prompt and the full definition follows; human-eval then runs the canonical body.
    """

    def _solve(case: Case, _root: Path) -> SolveResult:
        return SolveResult(output={"text": f"```python\n{problem_prompt(case)}{answers[case.id]['canonical_solution']}```"})

    return FunctionSolver(name="humaneval-gold", generate_fn=_solve)


BENCHMARK = dataclasses.replace(
    generate.benchmark(
        "humaneval",
        read,
        grade_fn=grade,
        metric="passed",
        area="Software and digital systems",
        mission="Complete the Python function body so it satisfies the docstring specification and all edge cases.",
        sources=SOURCES,
        licence="MIT",
        heldout=0.8,
        placed=_published_split,
        scale=score.Scale(floor=0.0, ceiling=1.0, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="humaneval_eval.py::HumanEval.__call__",
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=(
        "Headline is pass@1, the mean of `passed`. Grading is simple-evals' `find_code` plus human-eval's "
        f"`check_correctness` (openai/human-eval@{HUMAN_EVAL_COMMIT[:7]}). Departures: one sample per problem unless "
        "repeats are requested (simple-evals draws 5; pass@1 estimates the same quantity); the sandbox's Python "
        "packages stand in for upstream's environment."
    ),
    check_ready=sandbox_check_ready,
    grading_revision=f"python{sys.version_info.major}.{sys.version_info.minor}",
)
