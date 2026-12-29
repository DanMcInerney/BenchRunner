"""LiveCodeBench code generation, `v6` release tag: AtCoder and LeetCode problems graded as upstream grades them.

Upstream of record: `LiveCodeBench/LiveCodeBench` @ 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 (MIT,
Copyright (c) 2024 LiveCodeBench), transcribed with attribution:
- Verdict: `lcb_runner/evaluation/testing_util.py`, the whole module verbatim in `_UPSTREAM_TESTING_UTIL`
  (stdin programs wrapped by `make_function` and fed through its stdin mocks, line-wise then
  `Decimal` token-wise output comparison; LeetCode `Solution` methods compared with `==` after a
  top-level tuple -> list conversion; `sys.setrecursionlimit(50000)` and the star imports of
  `import_string`; `reliability_guard()` with no memory limit). It runs as
  `compute_code_generation_metrics.py::check_correctness` runs it: in a forked worker, per-test
  timeout 6 s (`runner/parser.py --timeout`), parent budget `(timeout + 1) * n_tests + 5` s after
  which the attempt counts as failed, `sys.set_int_max_str_digits(50000)`; a problem passes when
  `np.all(np.array(results) > 0)` (`pass_k_utils.compute_metrics_from_results`).
- Answer extraction: `lcb_runner/utils/extraction_utils.py::extract_code` for chat styles: the
  lines between the last two lines that contain a code fence, or "" (scored as a failure).
- Prompt: `lcb_runner/prompts/code_generation.py`, `SYSTEM_MESSAGE_GENERIC + "\\n\\n" +
  get_generic_question_template_answer(question)`, the one-user-message form upstream sends for
  `LMStyle.OpenAIReasonPreview` and `LMStyle.Grok` (a generate case has no system channel).
- Data: `livecodebench/code_generation_lite` @ 0fe84c39 `test6.jsonl`, which is upstream's
  `version_tag="v6"` (`code_generation_lite.py`: "v6" -> ["test6.jsonl"], the 175 problems that
  `release_v6` added). `release_v6` itself is test.jsonl..test6.jsonl. Private tests decode with a
  global-free unpickler at ingest and are stored as plain zlib JSON.

BenchRunner's own sandbox limit is that budget plus `_SANDBOX_MARGIN_S`; reaching it is unmeasured.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import pickle
import sys
import zlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import generate, score
from ..dataset import Case, Source
from ..declarative import read_records
from ..types import ProvenanceClass, ScoringError, UpstreamPin
from ._code_utils import FORK_JOIN_SOURCE, extract_output_text, run_upstream_check
from ._scorer_deps import require_scorer_modules

COMMIT = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
UPSTREAM_REPO = "LiveCodeBench/LiveCodeBench"
UPSTREAM_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
SOURCE_FILE = "test6.jsonl"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{COMMIT}/{SOURCE_FILE}",
        sha256="bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
    ),
)

TIMEOUT_S = 6
"""`lcb_runner/runner/parser.py`: `--timeout` default, the per-test limit `run_test` receives."""
_SANDBOX_MARGIN_S = 60.0

# lcb_runner/prompts/code_generation.py::PromptConstants (verbatim).
SYSTEM_MESSAGE_GENERIC = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
FORMATTING_MESSAGE_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
)
FORMATTING_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample "
    "inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the "
    "inputs, runs the algorithm and writes output to STDOUT."
)


def get_generic_question_template_answer(question_content: str, starter_code: str) -> str:
    """`lcb_runner/prompts/code_generation.py::get_generic_question_template_answer` (verbatim)."""
    prompt = f"### Question:\n{question_content}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def format_prompt(question_content: str, starter_code: str) -> str:
    """`format_prompt_generation` for `LMStyle.OpenAIReasonPreview` / `LMStyle.Grok`: one user message."""
    return SYSTEM_MESSAGE_GENERIC + "\n\n" + get_generic_question_template_answer(question_content, starter_code)


def extract_code(model_output: str) -> str:
    """`lcb_runner/utils/extraction_utils.py::extract_code` for every chat `LMStyle` (verbatim branch)."""
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])


# lcb_runner/evaluation/testing_util.py @ 28fef95 (MIT, Copyright (c) 2024 LiveCodeBench), verbatim except that a
# missing numpy is reported instead of crashing the import.
_UPSTREAM_TESTING_UTIL = r'''
import ast
import json
import sys
import faulthandler
import platform

# used for debugging to time steps
from datetime import datetime

# to run the solution files we're using a timing based approach
import signal

try:  # BenchRunner: a missing numpy is reported as an infra error, not a candidate failure
    import numpy as np
except ImportError:
    np = None

from io import StringIO

# used for testing the code that reads from input
from unittest.mock import patch, mock_open

# from pyext import RuntimeModule
from types import ModuleType

from enum import Enum
from decimal import Decimal
import time

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"


def truncatefn(s, length=300):
    if isinstance(s, str):
        pass
    else:
        s = str(s)
    if len(s) <= length:
        return s

    return s[: length // 2] + "...(truncated) ..." + s[-length // 2 :]


class CODE_TYPE(Enum):
    call_based = 0
    standard_input = 1


# stuff for setting up signal timer
class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    print("timeout occured: alarm went off")
    raise TimeoutException


# used to capture stdout as a list
# from https://stackoverflow.com/a/16571630/6416660
# alternative use redirect_stdout() from contextlib
class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        # Make closing the StringIO a no-op
        self._stringio.close = lambda x: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio  # free up some memory
        sys.stdout = self._stdout


# Custom mock for sys.stdin that supports buffer attribute
class MockStdinWithBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs
        self._stringio = StringIO(inputs)
        self.buffer = MockBuffer(inputs)

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self._stringio.readline(*args)

    def readlines(self, *args):
        return self.inputs.split("\n")

    def __getattr__(self, name):
        # Delegate other attributes to StringIO
        return getattr(self._stringio, name)


class MockBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs.encode("utf-8")  # Convert to bytes

    def read(self, *args):
        # Return as byte strings that can be split
        return self.inputs

    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"


def clean_if_name(code: str) -> str:
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = (
                    ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)  # type: ignore
                )
    except:
        pass

    return code


def make_function(code: str) -> str:
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)

        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(
                posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
            ),
            body=all_other_stmts,
            decorator_list=[],
            lineno=-1,
        )
        main_code = (
            import_string
            + "\n"
            + ast.unparse(import_stmts)  # type: ignore
            + "\n"
            + ast.unparse(function_ast)  # type: ignore
        )
        return main_code
    except Exception as e:
        return code


def call_method(method, inputs):

    if isinstance(inputs, list):
        inputs = "\n".join(inputs)

    inputs_line_iterator = iter(inputs.split("\n"))

    # Create custom stdin mock with buffer support
    mock_stdin = MockStdinWithBuffer(inputs)

    # sys.setrecursionlimit(10000)

    # @patch('builtins.input', side_effect=inputs.split("\n"))
    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", mock_stdin)  # Use our custom mock instead of StringIO
    @patch("sys.stdin.readline", lambda *args: next(inputs_line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    # @patch('sys.stdout.write', print)
    def _inner_call_method(_method):
        try:
            return _method()
        except SystemExit as e:
            pass
        finally:
            pass

    return _inner_call_method(method)


def get_function(compiled_sol, fn_name: str):  # type: ignore
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception as e:
        return


def compile_code(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        if "class Solution" in code:
            # leetcode wraps solutions in `Solution`
            # this is a hack to check if it is leetcode solution or not
            # currently livecodebench only supports LeetCode but
            # else condition allows future extensibility to other platforms
            compiled_sol = tmp_sol.Solution()
        else:
            # do nothing in the other case since function is accesible
            compiled_sol = tmp_sol

        assert compiled_sol is not None
    finally:
        signal.alarm(0)

    return compiled_sol


def convert_line_to_decimals(line: str) -> tuple[bool, list[Decimal]]:
    try:
        decimal_line = [Decimal(elem) for elem in line.split()]
    except:
        return False, []
    return True, decimal_line


def get_stripped_lines(val: str):
    ## you don't want empty lines to add empty list after splitlines!
    val = val.strip()

    return [val_line.strip() for val_line in val.split("\n")]


def grade_call_based(
    code: str, all_inputs: list, all_outputs: list, fn_name: str, timeout: int
):
    # call-based clean up logic
    # need to wrap in try-catch logic after to catch the correct errors, but for now this is fine.
    code = import_string + "\n\n" + code
    compiled_sol = compile_code(code, timeout)

    if compiled_sol is None:
        return

    method = get_function(compiled_sol, fn_name)

    if method is None:
        return

    all_inputs = [
        [json.loads(line) for line in inputs.split("\n")] for inputs in all_inputs
    ]

    all_outputs = [json.loads(output) for output in all_outputs]

    total_execution = 0
    all_results = []
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()
        try:
            # can lock here so time is useful
            start = time.time()
            prediction = method(*gt_inp)
            total_execution += time.time() - start
            signal.alarm(0)

            # don't penalize model if it produces tuples instead of lists
            # ground truth sequences are not tuples
            if isinstance(prediction, tuple):
                prediction = list(prediction)

            tmp_result = prediction == gt_out

            # handle floating point comparisons

            all_results.append(tmp_result)

            if not tmp_result:
                return all_results, {
                    "output": truncatefn(prediction),
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                    "error_code": -2,
                    "error_message": "Wrong Answer",
                }
        except Exception as e:
            signal.alarm(0)
            if "timeoutexception" in repr(e).lower():
                all_results.append(-3)
                return all_results, {
                    "error": repr(e),
                    "error_code": -3,
                    "error_message": "Time Limit Exceeded",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }
            else:
                all_results.append(-4)
                return all_results, {
                    "error": repr(e),
                    "error_code": -4,
                    "error_message": "Runtime Error",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }

        finally:
            signal.alarm(0)
            faulthandler.disable()

    return all_results, {"execution time": total_execution}


def grade_stdio(
    code: str,
    all_inputs: list,
    all_outputs: list,
    timeout: int,
):
    ## runtime doesn't interact well with __name__ == '__main__'
    code = clean_if_name(code)

    ## we wrap the given code inside another function
    code = make_function(code)

    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return

    method = get_function(compiled_sol, "wrapped_function")

    if method is None:
        return

    all_results = []
    total_execution_time = 0
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()

        signal.alarm(timeout)
        with Capturing() as captured_output:
            try:
                start = time.time()
                call_method(method, gt_inp)
                total_execution_time += time.time() - start
                # reset the alarm
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                if "timeoutexception" in repr(e).lower():
                    all_results.append(-3)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -3,
                        "error_message": "Time Limit Exceeded",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                    }
                else:
                    all_results.append(-4)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -4,
                        "error_message": "Runtime Error",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                    }

            finally:
                signal.alarm(0)
                faulthandler.disable()

        prediction = captured_output[0]

        stripped_prediction_lines = get_stripped_lines(prediction)
        stripped_gt_out_lines = get_stripped_lines(gt_out)

        ## WA happens in multiple circumstances
        ## so cache the return to make it clean!
        WA_send_args = {
            "output": truncatefn(prediction),
            "inputs": truncatefn(gt_inp),
            "expected": truncatefn(gt_out),
            "error_code": -2,
        }

        if len(stripped_prediction_lines) != len(stripped_gt_out_lines):
            all_results.append(-2)
            WA_send_args["error_message"] = "Wrong answer: mismatched output length"
            return all_results, WA_send_args

        for output_line_idx, (
            stripped_prediction_line,
            stripped_gt_out_line,
        ) in enumerate(zip(stripped_prediction_lines, stripped_gt_out_lines)):
            WA_send_args["error_message"] = (
                f"Wrong answer at {output_line_idx=}: {truncatefn(stripped_prediction_line)} != {truncatefn(stripped_gt_out_line)}"
            )

            ## CASE 1: exact match
            if stripped_prediction_line == stripped_gt_out_line:
                continue

            ## CASE 2: element-wise comparision
            ## if there are floating elements
            ## use `decimal` library for good floating point comparision
            ## otherwise gotcha: np.isclose(50000000000000000, 50000000000000001) = True
            ## note that we should always be able to convert to decimals

            success, decimal_prediction_line = convert_line_to_decimals(
                stripped_prediction_line
            )
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            success, decimal_gtout_line = convert_line_to_decimals(stripped_gt_out_line)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args

            if decimal_prediction_line == decimal_gtout_line:
                continue

            all_results.append(-2)
            return all_results, WA_send_args
        all_results.append(True)

    return all_results, {"execution time": total_execution_time}


def run_test(sample, test=None, debug=False, timeout=6):
    """
    if test(generated_code) is not None it'll try to run the code.
    otherwise it'll just return an input and output pair.
    """
    signal.signal(signal.SIGALRM, timeout_handler)

    # Disable functionalities that can make destructive changes to the test.
    # max memory is set to 4GB
    reliability_guard()

    if debug:
        print(f"start = {datetime.now().time()}")

    try:
        in_outs = json.loads(sample["input_output"])
    except ValueError as e:
        raise e
        in_outs = None

    if in_outs:
        if in_outs.get("fn_name") is None:
            which_type = CODE_TYPE.standard_input  # Standard input
            method_name = None

        else:
            which_type = CODE_TYPE.call_based  # Call-based
            method_name = in_outs["fn_name"]

    if debug:
        print(f"loaded input_output = {datetime.now().time()}")

    if test is None:
        assert False, "should not happen: test code is none"
        return in_outs, {"error": "no test code provided"}
    elif test is not None:
        results = []
        sol = import_string
        if debug:
            print(f"loading test code = {datetime.now().time()}")

        if which_type == CODE_TYPE.call_based:
            signal.alarm(timeout)
            try:
                results, metadata = grade_call_based(
                    code=test,
                    all_inputs=in_outs["inputs"],
                    all_outputs=in_outs["outputs"],
                    fn_name=method_name,
                    timeout=timeout,
                )
                return results, metadata
            except Exception as e:
                return [-4], {
                    "error_code": -4,
                    "error_message": f"Error during testing: {e}",
                }
            finally:
                signal.alarm(0)
        elif which_type == CODE_TYPE.standard_input:
            # sol
            # if code has if __name__ == "__main__": then remove it

            signal.alarm(timeout)
            try:
                results, metadata = grade_stdio(
                    code=test,
                    all_inputs=in_outs["inputs"],
                    all_outputs=in_outs["outputs"],
                    timeout=timeout,
                )
                return results, metadata
            except Exception as e:
                return [-4], {
                    "error_code": -4,
                    "error_message": f"Error during testing: {e}",
                }
            finally:
                signal.alarm(0)


def reliability_guard(maximum_memory_bytes=None):
    """
    This disables various destructive functions and prevents the generated code
    from interfering with the test (e.g. fork bomb, killing other processes,
    removing filesystem files, etc.)
    WARNING
    This function is NOT a security sandbox. Untrusted code, including, model-
    generated code, should not be blindly executed outside of one. See the
    Codex paper for more information about OpenAI's code sandbox, and proceed
    with caution.
    """

    if maximum_memory_bytes is not None:
        import resource

        resource.setrlimit(
            resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes)
        )
        resource.setrlimit(
            resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes)
        )
        if not platform.uname().system == "Darwin":
            resource.setrlimit(
                resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes)
            )

    faulthandler.disable()

    import builtins

    # builtins.exit = None
    builtins.quit = None

    import os

    os.environ["OMP_NUM_THREADS"] = "1"

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess

    subprocess.Popen = None  # type: ignore

    __builtins__["help"] = None

    import sys

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
'''

# BenchRunner driver around the transcription: `compute_code_generation_metrics.py::check_correctness`
# and the verdict of `evaluate_generations_by_problem` + `pass_k_utils.compute_metrics_from_results`.
_HARNESS_DRIVER = r'''

def _br_run_test_worker(sample, generation, timeout):
    def child():
        # `_temp_run`: the worker appends `run_test`'s results for the parent.
        res, _metadata = run_test(sample, test=generation, debug=False, timeout=timeout)
        fixed = []
        for e in res:  # evaluate_generations_by_problem
            if isinstance(e, np.ndarray):
                e = e.item(0)
            if isinstance(e, np.bool_):
                e = bool(e)
            fixed.append(e)
        return json.dumps(fixed).encode("utf-8")

    return child


def run(InfraError, TestTimeoutError, spec_bytes):
    spec = json.loads(spec_bytes.decode("utf-8"))
    del spec_bytes
    if np is None:
        raise InfraError("LiveCodeBench's testing_util needs numpy")
    tests = list(spec["public_tests"])
    if spec["private_tests_z"]:
        tests.extend(json.loads(zlib.decompress(base64.b64decode(spec["private_tests_z"].encode("ascii"))).decode("utf-8")))
    if not tests:
        raise InfraError("LiveCodeBench case has 0 test cases")
    # CodeGenerationProblem.get_evaluation_sample
    sample = {
        "input_output": json.dumps(
            {
                "inputs": [t["input"] for t in tests],
                "outputs": [t["output"] for t in tests],
                "fn_name": spec["fn_name"] or None,
            }
        )
    }
    timeout = int(spec["timeout"])
    sys.set_int_max_str_digits(50000)  # compute_code_generation_metrics.py, module level
    budget = (timeout + 1) * len(json.loads(sample["input_output"])["inputs"]) + 5
    payload, overran = _br_fork_join(_br_run_test_worker(sample, spec["generation"], timeout), budget)
    if payload is None:
        # check_correctness: no result (worker died or overran the budget) -> [-1] * n_tests, a failure.
        if overran:
            raise TestTimeoutError("global timeout: no result within (timeout + 1) * n_tests + 5 seconds")
        raise AssertionError("worker exited without a result")
    curr_res = json.loads(payload.decode("utf-8"))
    try:
        passed = bool(np.all(np.array(curr_res) > 0))
    except Exception:
        # Upstream's own aggregation would crash on a result it cannot compare; such a result is no pass.
        passed = False
    if passed:
        return
    if -3 in curr_res:
        raise TestTimeoutError("Time Limit Exceeded")
    raise AssertionError(f"results {curr_res[-1:]!r}")
'''

_DARWIN_RLIMIT_SHIM = """import sys as _br_sys
if _br_sys.platform == "darwin":
    import resource as _br_resource
    _br_orig_setrlimit = _br_resource.setrlimit
    def _br_darwin_setrlimit(res, limits):
        if res in (_br_resource.RLIMIT_AS, _br_resource.RLIMIT_DATA, _br_resource.RLIMIT_STACK):
            return None
        return _br_orig_setrlimit(res, limits)
    _br_resource.setrlimit = _br_darwin_setrlimit
"""

_HARNESS_SOURCE = "import base64\nimport zlib\n" + _DARWIN_RLIMIT_SHIM + _UPSTREAM_TESTING_UTIL + FORK_JOIN_SOURCE + _HARNESS_DRIVER


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler permitting only built-in primitive containers/strings (blocks all globals/callables)."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"disallowed pickle global: {module}.{name}")


def _decode_private_tests_to_json_str(raw_value: Any) -> str:
    """Decode pinned upstream LiveCodeBench `private_test_cases` into a pure JSON string."""
    if isinstance(raw_value, list):
        return json.dumps(raw_value)
    text = str(raw_value or "").strip()
    if not text:
        return "[]"
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return json.dumps(parsed)
    except json.JSONDecodeError:
        pass
    decompressed = zlib.decompress(base64.b64decode(text.encode("ascii")))
    try:
        as_text = decompressed.decode("utf-8")
        parsed = json.loads(as_text)
        if isinstance(parsed, list):
            return json.dumps(parsed)
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    # Upstream pinned LiveCodeBench `test6.jsonl` encodes JSON text inside zlib(pickle(str)).
    # Decoded strictly via _RestrictedUnpickler (zero global/callable imports allowed) during ingest
    # and re-encoded as pure JSON.
    unpacked = _RestrictedUnpickler(io.BytesIO(decompressed)).load()
    if isinstance(unpacked, str):
        parsed = json.loads(unpacked)
        if not isinstance(parsed, list):
            raise ValueError("LiveCodeBench private_test_cases did not decode to a JSON list")
        return json.dumps(parsed)
    if isinstance(unpacked, list):
        return json.dumps(unpacked)
    raise ValueError(f"unexpected LiveCodeBench private_test_cases payload type: {type(unpacked).__name__}")


def _compress_json_b64(json_str: str) -> str:
    return base64.b64encode(zlib.compress(json_str.encode("utf-8"), level=6)).decode("ascii")


# Dev cases as published before this adapter adopted upstream's prompts (the split is a hash of the prompt).
# Pinned so that a prompt change never moves a case developers have already seen into heldout, or back.
_PUBLISHED_DEV = frozenset(
    {
        "lcb-atcoder-abc387_a",
        "lcb-atcoder-abc388_e",
        "lcb-atcoder-abc389_d",
        "lcb-atcoder-abc389_f",
        "lcb-atcoder-abc390_d",
        "lcb-atcoder-abc390_e",
        "lcb-atcoder-abc391_g",
        "lcb-atcoder-abc393_b",
        "lcb-atcoder-abc394_b",
        "lcb-atcoder-abc394_f",
        "lcb-atcoder-abc396_b",
        "lcb-atcoder-abc396_c",
        "lcb-atcoder-abc396_f",
        "lcb-atcoder-abc397_c",
        "lcb-atcoder-abc398_d",
        "lcb-atcoder-abc399_a",
        "lcb-atcoder-abc400_e",
        "lcb-atcoder-arc190_a",
        "lcb-atcoder-arc190_c",
        "lcb-atcoder-arc192_a",
        "lcb-leetcode-3705",
        "lcb-leetcode-3720",
        "lcb-leetcode-3731",
        "lcb-leetcode-3748",
        "lcb-leetcode-3759",
        "lcb-leetcode-3771",
        "lcb-leetcode-3779",
        "lcb-leetcode-3784",
        "lcb-leetcode-3788",
        "lcb-leetcode-3805",
        "lcb-leetcode-3809",
    }
)


def _published_split(case: Case) -> str:
    return "dev" if case.id in _PUBLISHED_DEV else "heldout"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = read_records(raw, SOURCE_FILE)
    for row in rows:
        qid = str(row["question_id"]).strip()
        platform = str(row.get("platform") or "unknown").strip().lower()
        difficulty = str(row.get("difficulty") or "unknown").strip().lower()
        contest_id = str(row.get("contest_id") or "").strip()
        contest_date = str(row.get("contest_date") or "").strip()
        content = str(row.get("question_content") or "")
        starter_code = str(row.get("starter_code") or "")
        meta_raw = row.get("metadata")
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) and meta_raw.strip() else dict(meta_raw or {})
        func_name = str(meta.get("func_name") or "").strip()

        pub_raw = row.get("public_test_cases")
        public_tests = json.loads(pub_raw) if isinstance(pub_raw, str) and pub_raw.strip() else list(pub_raw or [])
        private_json = _decode_private_tests_to_json_str(row.get("private_test_cases"))
        private_z = _compress_json_b64(private_json)

        cid = f"lcb-{platform}-{qid}"
        band = f"{platform}:{difficulty}"
        mode = "functional" if func_name else "stdin"

        yield generate.pair(
            cid,
            format_prompt(content, starter_code),
            {
                "public_tests": public_tests,
                "private_tests_z": private_z,
                "func_name": func_name,
                "starter_code": starter_code,
                "platform": platform,
                "difficulty": difficulty,
                "band": band,
            },
            group=cid,
            data={
                "question_id": qid,
                "platform": platform,
                "difficulty": difficulty,
                "contest_id": contest_id,
                "contest_date": contest_date,
                "mode": mode,
                "func_name": func_name,
            },
        )


def grade(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Mapping[str, Any],
    *,
    timeout_s: float | None = None,
    per_test_timeout_s: int = TIMEOUT_S,
) -> dict[str, float]:
    """Upstream `check_correctness` on upstream's `extract_code` of the response, inside the sandbox.

    `timeout_s` overrides BenchRunner's sandbox limit (default: upstream's budget plus a margin).
    """
    generation = extract_code(extract_output_text(output))
    if not generation:
        # Upstream runs "" too and `run_test` returns [-4]: a compile error (stdin) or a missing method (functional).
        return {"score": 0.0, "passed": 0.0, "timed_out": 0.0}
    public_tests = list(answer.get("public_tests") or ())
    private_z = str(answer.get("private_tests_z") or "")
    n_tests = len(public_tests) + (len(json.loads(zlib.decompress(base64.b64decode(private_z)))) if private_z else 0)
    if n_tests == 0:
        raise ScoringError("LiveCodeBench case has 0 test cases")
    spec = {
        "public_tests": public_tests,
        "private_tests_z": private_z,
        "fn_name": str(answer.get("func_name") or ""),
        "timeout": int(per_test_timeout_s),
        "generation": generation,
    }
    budget = (int(per_test_timeout_s) + 1) * n_tests + 5
    verdict = run_upstream_check(
        {},
        _HARNESS_SOURCE,
        prefix="lcb",
        name="livecodebench",
        timeout_s=float(timeout_s) if timeout_s is not None else budget + _SANDBOX_MARGIN_S,
        needs_packages=True,
        stdin_bytes=json.dumps(spec).encode("utf-8"),
    )
    passed = float(verdict.passed)
    return {"score": passed, "passed": passed, "timed_out": float(verdict.timed_out)}


BENCHMARK = dataclasses.replace(
    generate.benchmark(
        "livecodebench",
        read,
        grade_fn=grade,
        metric="passed",
        area="Software and digital systems",
        mission="Solve the competitive programming problem in Python 3 so it passes all public and hidden test cases within time limits.",
        sources=SOURCES,
        licence="MIT",
        heldout=0.8,
        placed=_published_split,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="lcb_runner/evaluation/compute_code_generation_metrics.py::check_correctness",
        ),
        gold_solver=None,
    ),
    scorer_note=(
        "Headline is upstream's pass@1: the mean of `passed`. Departures: one sample per problem unless repeats are "
        "requested (upstream's default is n=10 at temperature 0.2, max_tokens 2000; pass@1 estimates the same quantity); "
        "upstream's system message is the first paragraph of the user message (its OpenAIReasonPreview/Grok form); "
        "the sandbox's Python packages stand in for upstream's environment (numpy, pandas, networkx and scipy are "
        "importable; upstream's torch/vllm install also ships sympy). No reference solutions ship with the data, so "
        "the benchmark has no gold solver."
    ),
    check_ready=lambda: require_scorer_modules("livecodebench", "numpy"),
    grading_revision=f"python{sys.version_info.major}.{sys.version_info.minor}",
)
