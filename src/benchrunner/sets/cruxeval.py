"""CRUXEval: 800 Python functions × 2 execution-prediction subtasks (Output + Input = 1,600 cases).

Upstream of record: `facebookresearch/cruxeval` @ 190faf16d175b5847b0af05d937872b1fb395942 (MIT,
Copyright (c) 2023 Meta), Gu et al. ICML 2024. Each function yields one output-prediction case
(`<id>-output`, CRUXEval-O) and one input-prediction case (`<id>-input`, CRUXEval-I) sharing
`Case.group=<id>` so no function spans `dev`/`heldout`. Reproduced from upstream's chat-model path,
direct (non-CoT) prompting, the configuration its `openai/openai_run.py` runs first:
- Prompt: `prompts.py::make_direct_output_prompt` / `make_direct_input_prompt` verbatim, preceded by
  the system prompt of `openai/openai_prompt.py::prompt_openai_general` as its own first paragraph.
- Response: cut at the first "[/ANSWER]" (upstream's stop sequence), then
  `extract_answer_direct_output` / `extract_answer_direct_input` verbatim.
- Verdict: `evaluation/utils_general.py::evaluate_score`: an input answer without "f(" or an output
  answer containing `f(<input>)` is not run; otherwise `f"{code}\\nassert {output} == {answer}"` runs
  under `evaluation/utils_execute.py::check_correctness(program, 3)` (human-eval's harness: forked
  worker, `reliability_guard()`, 3 s alarm, parent waits 4 s), and only "passed" counts.
- Aggregate: pass@1 per subtask (`summary`: `output_acc` = CRUXEval-O, `input_acc` = CRUXEval-I).
Data: `cruxeval-org/cruxeval` @ b96af04 on Hugging Face, row-for-row identical to upstream's `data/cruxeval.jsonl`.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import score
from ..dataset import Case, Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..grades import GradedRecord
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin
from ._code_utils import (
    FORK_JOIN_SOURCE,
    HUMAN_EVAL_EXECUTION_SOURCE,
    extract_output_text,
    run_upstream_check,
    sandbox_check_ready,
)

COMMIT = "b96af0450242eb4da433032b90998f25588a5d0f"
UPSTREAM_REPO = "facebookresearch/cruxeval"
UPSTREAM_COMMIT = "190faf16d175b5847b0af05d937872b1fb395942"
SOURCE_FILE = "test.jsonl"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/{COMMIT}/{SOURCE_FILE}",
        sha256="8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96",
    ),
)

TIMEOUT_S = 3.0
"""`evaluate_score` calls `check_correctness(code_to_execute, 3)`."""
_SANDBOX_MARGIN_S = 30.0
STOP = "[/ANSWER]"
"""`openai_run.py::run_openai(..., stop=["[/ANSWER]"])`: the response ends before its first occurrence."""

# openai/openai_prompt.py::prompt_openai_general (verbatim).
SYSTEM_PROMPT = "You are an expert at Python programming, code execution, test case generation, and fuzzing."


def make_direct_output_prompt(s: tuple[str, str]) -> str:
    """prompts.py::make_direct_output_prompt (verbatim)."""
    code, input = s
    return f"""You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({input}) == ??
[/PYTHON]
[ANSWER]
"""


def make_direct_input_prompt(s: tuple[str, str]) -> str:
    """prompts.py::make_direct_input_prompt (verbatim)."""
    code, output = s
    return f"""You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the assertion with one such input that will produce the output when executing the function.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {output}
[/PYTHON]
[ANSWER]
"""


def extract_answer_direct_output(gen: str) -> str:
    """openai/openai_prompt.py::extract_answer_direct_output (verbatim)."""
    if "==" in gen:
        gen = gen.split("==")[1]
    return gen.strip()


def extract_answer_direct_input(gen: str) -> str:
    """openai/openai_prompt.py::extract_answer_direct_input (verbatim)."""
    if "==" in gen:
        gen = gen.split("==")[0].strip()
    if "assert f" in gen:
        gen = "f" + gen.split("assert f")[1].strip()
    return gen.strip()


def answer_of(text: str, subtask: str) -> str:
    """The generation upstream scores: the response up to its stop sequence, then the direct extractor."""
    response = text.split(STOP, 1)[0]
    return extract_answer_direct_input(response) if subtask == "input" else extract_answer_direct_output(response)


def program_for(generation: str, *, subtask: str, code: str, input: str, output: str) -> str | None:
    """`evaluate_score`'s skip rules and program for one generation; None when upstream does not run it."""
    if subtask == "input" and "f(" not in generation:
        return None
    if subtask == "output" and f"f({input})" in generation:
        return None
    return f"{code}\nassert {output} == {generation}"


_HARNESS_DRIVER = r'''
import json as _json


def run(InfraError, TestTimeoutError, spec_bytes):
    try:
        # evaluation/utils_general.py imports numpy in the process whose workers run every check.
        import numpy  # noqa: F401
    except ImportError as exc:
        raise InfraError(f"numpy is unavailable in the sandbox: {exc}")
    spec = _json.loads(spec_bytes.decode("utf-8"))
    del spec_bytes
    check_program = spec["program"]
    timeout = float(spec["timeout"])

    def child():
        # evaluation/utils_execute.py::unsafe_execute, verbatim except that `result.append(x)` is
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

            # Run program.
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

    # check_correctness: p.join(timeout=timeout + 1); no result -> "timed out"; verdict result[0] == "passed".
    payload, _overran = _br_fork_join(child, timeout + 1)
    result = payload.decode("utf-8") if payload is not None else "timed out"
    if result == "passed":
        return
    if result == "timed out":
        raise TestTimeoutError(result)
    raise AssertionError(result[:300])
'''

_HARNESS_SOURCE = HUMAN_EVAL_EXECUTION_SOURCE + FORK_JOIN_SOURCE + _HARNESS_DRIVER


# Dev samples (both subtasks) as published before this adapter adopted upstream's prompts (the split is a hash of the prompt).
# Pinned so that a prompt change never moves a case developers have already seen into heldout, or back.
_PUBLISHED_DEV_SAMPLES = frozenset(
    (
        4, 12, 14, 19, 21, 28, 35, 36, 38, 39, 45, 46, 48, 51, 56, 60, 61, 69, 74, 77, 80, 83, 85, 96, 98, 101, 102,
        103, 104, 111, 112, 116, 127, 130, 135, 144, 148, 149, 153, 154, 166, 171, 185, 201, 205, 206, 214, 216,
        219, 221, 224, 228, 230, 236, 238, 240, 241, 248, 251, 256, 261, 264, 268, 280, 285, 293, 297, 299, 302,
        304, 307, 315, 320, 321, 326, 327, 328, 342, 344, 350, 353, 354, 357, 359, 363, 371, 378, 379, 387, 398,
        400, 401, 409, 411, 412, 421, 423, 426, 431, 435, 442, 443, 452, 457, 460, 466, 467, 474, 476, 493, 497,
        506, 518, 526, 530, 532, 554, 556, 558, 561, 564, 568, 570, 574, 581, 582, 587, 588, 589, 590, 595, 603,
        608, 609, 614, 616, 624, 630, 640, 641, 644, 649, 661, 662, 676, 679, 704, 706, 709, 713, 717, 722, 728,
        731, 737, 743, 753, 757, 766, 770, 785, 786, 790, 791, 794
    )
)


def _published_split(case: Case) -> str:
    sample = int(case.id.removeprefix("sample_").rsplit("-", 1)[0])
    return "dev" if sample in _PUBLISHED_DEV_SAMPLES else "heldout"


def read(raw: Path) -> Iterator[QAItem]:
    rows = read_records(raw, SOURCE_FILE)
    for row in rows:
        base_id = str(row["id"]).strip()
        code = str(row["code"])
        inp = str(row["input"])
        out = str(row["output"])
        reference = {"code": code, "input": inp, "output": out, "sample_id": base_id}
        yield QAItem(
            id=f"{base_id}-output",
            prompt=f"{SYSTEM_PROMPT}\n\n{make_direct_output_prompt((code, inp))}",
            answer={"answer": out, "subtask": "output", **reference},
            group=base_id,
            band="output",
            data={"sample_id": base_id, "subtask": "output"},
        )
        yield QAItem(
            id=f"{base_id}-input",
            prompt=f"{SYSTEM_PROMPT}\n\n{make_direct_input_prompt((code, out))}",
            answer={"answer": inp, "subtask": "input", **reference},
            group=base_id,
            band="input",
            data={"sample_id": base_id, "subtask": "input"},
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, float]:
    """Upstream `evaluate_score` on one generation, run inside the sandbox.

    `timeout_s` overrides BenchRunner's sandbox limit (default: upstream's `timeout + 1` plus a margin).
    """
    subtask = str(answer["subtask"])
    generation = answer_of(extract_output_text(output), subtask)
    program = program_for(generation, subtask=subtask, code=str(answer["code"]), input=str(answer["input"]), output=str(answer["output"]))
    if program is None or not generation:
        # Skipped by upstream, or `assert <output> == ` with nothing after it: a SyntaxError before anything runs.
        return {"score": 0.0, "passed": 0.0}
    verdict = run_upstream_check(
        {},
        _HARNESS_SOURCE,
        prefix="crux",
        name="cruxeval",
        timeout_s=float(timeout_s) if timeout_s is not None else TIMEOUT_S + 1 + _SANDBOX_MARGIN_S,
        needs_packages=True,
        stdin_bytes=json.dumps({"program": program, "timeout": TIMEOUT_S}).encode("utf-8"),
    )
    passed = float(verdict.passed)
    return {"score": passed, "passed": passed}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver: the dataset's own assertion `assert f(<input>) == <output>`, as the prompt's examples show."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        ans = answers[case.id]
        return SolveResult(output={"text": f"assert f({ans['input']}) == {ans['output']}\n{STOP}"})

    return FunctionSolver(name="cruxeval-gold", generate_fn=_solve)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, GradedRecord]) -> dict[str, float]:
    """CRUXEval-O (`output_acc`) and CRUXEval-I (`input_acc`) pass@1, from the grades already measured."""
    by_subtask: dict[str, list[float]] = {"output": [], "input": []}
    for case in cases:
        by_subtask[str(answers[case.id]["subtask"])].append(float(records[case.id].metrics["passed"]))
    return {f"{name}_acc": sum(vals) / len(vals) for name, vals in by_subtask.items() if vals}


BENCHMARK = dataclasses.replace(
    qa_benchmark(
        "cruxeval",
        read,
        grader=grade,
        metric="passed",
        area="Software and digital systems",
        mission="Predict the exact Python execution output (CRUXEval-O) or input call (CRUXEval-I) for the given function.",
        sources=SOURCES,
        licence="MIT",
        heldout=0.8,
        placed=_published_split,
        summary=summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="evaluation/utils_general.py::evaluate_score",
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=(
        "Upstream reports CRUXEval-O and CRUXEval-I separately (`summary`: `output_acc`, `input_acc`); the headline "
        "`passed` pools both subtasks. Direct prompting as in upstream's chat-model runner; its system prompt is the "
        "prompt's first paragraph. Departures: one sample per case unless repeats are requested (upstream draws 10 "
        "at temperature 0.2); upstream's 100-token cap is not applied; the sandbox's Python packages stand in for "
        "upstream's environment."
    ),
    check_ready=sandbox_check_ready,
    grading_revision=f"python{sys.version_info.major}.{sys.version_info.minor}",
)
