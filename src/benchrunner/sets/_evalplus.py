"""EvalPlus (HumanEval+ and MBPP+) graded the way `evalplus/evalplus` grades a chat model.

Upstream of record: `evalplus/evalplus` @ 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e (Apache-2.0; its
`eval/utils.py` and `eval/__init__.py` carry human-eval's MIT notice, Copyright (c) OpenAI). Pipeline:
- Data: the pinned releases `HumanEvalPlus.jsonl.gz` v0.1.10 and `MbppPlus.jsonl.gz` v0.2.0 that
  `data/utils.py::get_dataset_metadata` downloads (MBPP+ inputs through `mbpp_deserialize_inputs`).
- Prompt (`codegen.py` + `provider/openai.py`): `INSTRUCTION_PREFIX + "\\n```python\\n" + prompt.strip() + "\\n```"`.
- Response: `sanitize(response, entrypoint)` (`sanitize.py`, tree-sitter), as `codegen.py` stores it.
- Ground truth (`evaluate.py::get_groundtruth`): `trusted_exec(prompt + canonical_solution, inputs,
  record_time=True)` for the base and the plus inputs, recomputed in the sandbox for each grade.
- Verdict (`evaluate.py::check_correctness`, `fast_check=True`): `untrusted_check` on the base inputs,
  then on the plus inputs: a forked worker under `reliability_guard` with a 4 GiB address-space limit
  (`min(4 GiB, RAM)`), a per-input limit of `max(4 s, 4 x ground-truth time)`, and a parent budget of
  `min(60, sum(limits)) + 2` s; outputs compared by `==`, the special oracles, then `np.allclose`.
  Upstream's `pass@1` for HumanEval+/MBPP+ counts a sample when base and plus both pass (`passed`);
  `base_passed` is the original-tests figure.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import sys
from collections.abc import Mapping
from typing import Any

from ..types import ScoringError
from ._code_utils import FORK_JOIN_SOURCE, extract_output_text, run_upstream_check
from ._scorer_deps import require_scorer_modules

EVALPLUS_REPO = "evalplus/evalplus"
EVALPLUS_COMMIT = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"

# codegen.py::run_codegen (verbatim).
INSTRUCTION_PREFIX = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"

SANITIZE_BUDGET_S = 120
"""BenchRunner's budget for upstream's `sanitize`, whose search parses many line ranges of a long response."""
GROUND_TRUTH_BUDGET_S = 120
"""BenchRunner's budget for recomputing one task's ground truth (upstream: about 9 s for all of HumanEval+, 53 s for MBPP+)."""
_CHECK_BUDGET_S = 2 * (60 + 2)
"""Two `untrusted_check` calls, each joined for at most `min(60, sum(limits)) + 1 + 1` s."""
_SANDBOX_MARGIN_S = 30.0
_ANSWER_FIELDS = ("task_id", "prompt", "canonical_solution", "entry_point", "atol", "inputs_json")
_VERDICT_RE = re.compile(r"evalplus base=(\w+) plus=(\w+)")


def chat_prompt(task_prompt: str) -> str:
    """`provider/openai.py::OpenAIChatDecoder.codegen` on `codegen.py`'s `task["prompt"].strip() + "\\n"`."""
    prompt = task_prompt.strip() + "\n"
    return INSTRUCTION_PREFIX + f"\n```python\n{prompt.strip()}\n```"


def grading_revision() -> str:
    """The interpreter and the tree-sitter grammar `sanitize` parses with: either can change a verdict."""
    try:
        grammar = importlib.metadata.version("tree-sitter-python")
    except importlib.metadata.PackageNotFoundError:
        grammar = "absent"
    return f"python{sys.version_info.major}.{sys.version_info.minor}+tree-sitter-python{grammar}"


def check_ready(benchmark: str) -> None:
    """`sanitize` needs tree-sitter and its Python grammar; the comparisons need numpy."""
    require_scorer_modules(benchmark, "numpy", "tree_sitter", "tree_sitter_python")


def problem_of(task: Mapping[str, Any]) -> dict[str, Any]:
    """The release fields `check_correctness` reads, as stored in the answer key.

    The test inputs stay JSON text: the key file sorts object keys, and an input dict's order is test data.
    """
    inputs = {"base_input": task["base_input"], "plus_input": task["plus_input"]}
    return {
        **{k: task[k] for k in ("task_id", "prompt", "canonical_solution", "entry_point", "atol")},
        "inputs_json": json.dumps(inputs, ensure_ascii=False),
    }

# Imports and stand-ins the verbatim segments below expect from their modules.
_PRELUDE_SOURCE = r'''
import ast
import contextlib
import json as _br_json
import os as _br_os_for_meminfo
import re
import signal
import time
import traceback
from copy import deepcopy
from typing import Any, Dict, Generator, List, Optional, Set, Tuple, Union

try:  # BenchRunner: missing libraries are reported as infra errors by `run`, never as candidate failures
    import numpy as np
except ImportError:
    np = None
try:
    import tree_sitter_python
    from tree_sitter import Language, Node, Parser
except ImportError:
    tree_sitter_python = Language = Node = Parser = None


class psutil:
    """BenchRunner: `psutil.virtual_memory().total` (MemTotal) from sysconf, the same kernel figure."""

    class _Memory:
        def __init__(self, total):
            self.total = total

    @staticmethod
    def virtual_memory():
        try:
            total = _br_os_for_meminfo.sysconf("SC_PAGE_SIZE") * _br_os_for_meminfo.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            import ctypes
            import ctypes.util
            total = 0
            libc_name = ctypes.util.find_library("c")
            if libc_name:
                libc = ctypes.CDLL(libc_name)
                val = ctypes.c_uint64(0)
                sz = ctypes.c_size_t(ctypes.sizeof(val))
                if libc.sysctlbyname(b"hw.memsize", ctypes.byref(val), ctypes.byref(sz), None, 0) == 0:
                    total = int(val.value)
        return psutil._Memory(total or (8 << 30))


import sys as _br_sys

if _br_sys.platform == "darwin":
    import resource as _br_resource

    _br_orig_setrlimit = _br_resource.setrlimit

    def _br_darwin_setrlimit(res, limits):
        if res in (_br_resource.RLIMIT_AS, _br_resource.RLIMIT_DATA, _br_resource.RLIMIT_STACK):
            return None
        return _br_orig_setrlimit(res, limits)

    _br_resource.setrlimit = _br_darwin_setrlimit

'''

# evalplus/config.py, lines 1-3 @ 26d6d00, verbatim.
_CONFIG_SOURCE = r'''
## EvalPlus
DEFAULT_GT_TIME_LIMIT_FACTOR = 4.0
DEFAULT_MIN_TIME_LIMIT = 4.0
'''

# evalplus/eval/utils.py, whole file (CRLF line endings read as LF) @ 26d6d00, verbatim.
_EVAL_UTILS_SOURCE = r'''
# The MIT License
#
# Copyright (c) OpenAI (https://openai.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import contextlib
import faulthandler
import io
import os
import platform
import signal
import tempfile
from typing import Optional


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def time_limit(seconds: float):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")

    signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, signal_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


@contextlib.contextmanager
def chdir(root):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    except BaseException as exc:
        raise exc
    finally:
        os.chdir(cwd)


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    """StringIO that throws an exception when it's read from"""

    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        """Returns True if the IO object can be read."""
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore
    _stream = "stdin"


def reliability_guard(maximum_memory_bytes: Optional[int] = None):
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
        underlying_platform = platform.uname().system

        if underlying_platform != "Windows":
            import resource

            resource.setrlimit(
                resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes)
            )
            resource.setrlimit(
                resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes)
            )
            if not underlying_platform == "Darwin":
                resource.setrlimit(
                    resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes)
                )
        else:
            """
            WARNING
            Memory limit enforcement (setrlimit) is not supported on Windows.
            The code will run without restricting memory usage.
            """

    faulthandler.disable()

    import builtins

    builtins.exit = None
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
    builtins.open = None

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

# evalplus/eval/_special_oracle.py, whole file @ 26d6d00, verbatim.
_SPECIAL_ORACLE_SOURCE = r'''
"""Special oracle handlings for problems where direct differential testing is not applicable."""

import math

# For tasks whose output are not serializable, we only check the output is not None, which
# is also consistent with the original dataset.
MBPP_OUTPUT_NOT_NONE_TASKS = ["check_str", "text_match_three", "text_starta_endb"]

# Tasks that needs to perform set comparison over two lists
MBPP_OUTPUT_SET_EQ_TASKS = [
    "similar_elements",  # Mbpp/2
    "find_char_long",  # Mbpp/7
    "common_in_nested_lists",  # Mbpp/111
    "extract_singly",  # Mbpp/140
    "larg_nnum",  # Mbpp/232
    "intersection_array",  # Mbpp/249
    "find_dissimilar",  # Mbpp/579
    "Diff",  # Mbpp/769
]


# oracle for Mbpp/581
def _surface_Area(base_edge, height):
    """
    Recognizes the "height" as the perpendicular distance from the base to the apex of the pyramid
    """
    slant_height = math.sqrt((base_edge / 2) ** 2 + height**2)
    base_area = base_edge**2
    lateral_area = 4 * (base_edge * slant_height) / 2
    total_surface_area = base_area + lateral_area
    return round(total_surface_area)


# oracle for Mbpp/558
def _digit_distance_nums(num1, num2):
    """
    Preprocesses the two numbers to have the same length by padding with zeros
    """
    str_num1, str_num2 = str(num1), str(num2)
    max_length = max(len(str_num1), len(str_num2))
    str_num1, str_num2 = str_num1.zfill(max_length), str_num2.zfill(max_length)
    total_difference = 0
    for digit1, digit2 in zip(str_num1, str_num2):
        difference = abs(int(digit1) - int(digit2))
        total_difference += difference
    return total_difference


# oracle for HumaneEval/032
def _poly(xs: list, x: float):
    """
    Evaluates polynomial with coefficients xs at point x.
    return xs[0] + xs[1] * x + xs[1] * x^2 + .... xs[n] * x^n
    """
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])
'''

# evalplus/eval/__init__.py, `PASS = "pass"` through `unsafe_execute` @ 26d6d00, verbatim.
_EVAL_CORE_SOURCE = r'''
PASS = "pass"
FAIL = "fail"
TIMEOUT = "timeout"

_SUCCESS = 0
_FAILED = 1
_TIMEOUT = 2
_UNKNOWN = 3

_mapping = {_SUCCESS: PASS, _FAILED: FAIL, _TIMEOUT: TIMEOUT, _UNKNOWN: None}


def query_maximum_memory_bytes() -> Optional[int]:
    # Disable functionalities that can make destructive changes to the test.
    # allow only 4GB memory usage
    maximum_memory_bytes = os.getenv(
        "EVALPLUS_MAX_MEMORY_BYTES", 4 * 1024 * 1024 * 1024
    )
    maximum_memory_bytes = min(int(maximum_memory_bytes), psutil.virtual_memory().total)
    if maximum_memory_bytes == -1:
        return None
    return maximum_memory_bytes


def is_floats(x) -> bool:
    # check if it is float; List[float]; Tuple[float]
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False


def unsafe_execute(
    dataset: str,
    entry_point: str,
    code: str,
    inputs,
    expected: List,
    time_limits,
    atol,
    fast_check,
    stat,  # Value
    details,  # Array
    progress,  # Value
):
    with create_tempdir():
        # These system calls are needed when cleaning up tempdir.
        import os
        import shutil

        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir = os.chdir
        reliability_guard(maximum_memory_bytes=query_maximum_memory_bytes())
        exec_globals = {}
        try:
            with swallow_io():
                exec(code, exec_globals)
                fn = exec_globals[entry_point]

            for i, inp in enumerate(inputs):
                try:
                    with time_limit(time_limits[i]):
                        with swallow_io():
                            out = fn(*inp)

                    exp = expected[i]
                    exact_match = out == exp

                    # ================================================ #
                    # ============== special oracles ================= #
                    if dataset == "mbpp":
                        if "are_equivalent" == entry_point:  # Mbpp/164 special oracle
                            exact_match = exact_match or True
                        elif "sum_div" == entry_point:  # Mbpp/295 special oracle
                            exact_match = exact_match or out == 0
                        elif "surface_Area" == entry_point:  # Mbpp/581 special oracle
                            exact_match = (
                                exact_match or abs(out - _surface_Area(*inp)) <= atol
                            )
                        elif (
                            "digit_distance_nums" == entry_point
                        ):  # Mbpp/558 special oracle
                            exact_match = exact_match or out == _digit_distance_nums(
                                *inp
                            )
                        elif entry_point in MBPP_OUTPUT_SET_EQ_TASKS:
                            exact_match = set(out) == set(exp)
                        elif entry_point in MBPP_OUTPUT_NOT_NONE_TASKS:
                            # exp is True  if not None
                            #        False if None
                            if isinstance(out, bool):
                                exact_match = out == exp
                            else:
                                exact_match = exp == (out is not None)

                    if dataset == "humaneval":
                        if "find_zero" == entry_point:
                            assert abs(_poly(*inp, out)) <= atol
                            details[i] = True
                            progress.value += 1
                            continue
                    # ============== special oracles ================= #
                    # ================================================ #

                    if atol == 0 and is_floats(exp):
                        atol = 1e-6  # enforce atol for float comparison
                    if not exact_match and atol != 0:
                        # explicitly set rtol=1e-07
                        # to match `np.testing.assert_allclose`'s default values
                        assert type(out) == type(exp)
                        if isinstance(exp, (list, tuple)):
                            assert len(out) == len(exp)
                        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
                    else:
                        assert exact_match
                except BaseException:
                    details[i] = False
                    progress.value += 1
                    if fast_check:
                        raise
                    continue

                details[i] = True
                progress.value += 1

            stat.value = _SUCCESS
        except BaseException:
            stat.value = _FAILED
        # Needed for cleaning up.
        shutil.rmtree = rmtree
        os.rmdir = rmdir
        os.chdir = chdir
'''

# evalplus/syncheck.py::syntax_check @ 26d6d00, verbatim.
_SYNTAX_CHECK_SOURCE = r'''
def syntax_check(code, verbose=False):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, MemoryError):
        if verbose:
            traceback.print_exc()
        return False
'''

# evalplus/sanitize.py, `CLASS_TYPE` through `sanitize`, minus `code_extract` (below) @ 26d6d00, verbatim.
_SANITIZE_SOURCE = r'''
CLASS_TYPE = "class_definition"
FUNCTION_TYPE = "function_definition"
IMPORT_TYPE = ["import_statement", "import_from_statement"]
IDENTIFIER_TYPE = "identifier"
ATTRIBUTE_TYPE = "attribute"
RETURN_TYPE = "return_statement"
EXPRESSION_TYPE = "expression_statement"
ASSIGNMENT_TYPE = "assignment"




def get_deps(nodes: List[Tuple[str, Node]]) -> Dict[str, Set[str]]:
    def dfs_get_deps(node: Node, deps: Set[str]) -> None:
        for child in node.children:
            if child.type == IDENTIFIER_TYPE:
                deps.add(child.text.decode("utf8"))
            else:
                dfs_get_deps(child, deps)

    name2deps = {}
    for name, node in nodes:
        deps = set()
        dfs_get_deps(node, deps)
        name2deps[name] = deps
    return name2deps


def get_function_dependency(entrypoint: str, call_graph: Dict[str, str]) -> Set[str]:
    queue = [entrypoint]
    visited = {entrypoint}
    while queue:
        current = queue.pop(0)
        if current not in call_graph:
            continue
        for neighbour in call_graph[current]:
            if not (neighbour in visited):
                visited.add(neighbour)
                queue.append(neighbour)
    return visited


def get_definition_name(node: Node) -> str:
    for child in node.children:
        if child.type == IDENTIFIER_TYPE:
            return child.text.decode("utf8")


def traverse_tree(node: Node) -> Generator[Node, None, None]:
    cursor = node.walk()
    depth = 0

    visited_children = False
    while True:
        if not visited_children:
            yield cursor.node
            if not cursor.goto_first_child():
                depth += 1
                visited_children = True
        elif cursor.goto_next_sibling():
            visited_children = False
        elif not cursor.goto_parent() or depth == 0:
            break
        else:
            depth -= 1


def has_return_statement(node: Node) -> bool:
    traverse_nodes = traverse_tree(node)
    for node in traverse_nodes:
        if node.type == RETURN_TYPE:
            return True
    return False


def extract_target_code_or_empty(code: str, entrypoint: Optional[str] = None) -> str:
    code = code_extract(code)
    code_bytes = bytes(code, "utf8")
    parser = Parser(Language(tree_sitter_python.language()))
    tree = parser.parse(code_bytes)
    class_names = set()
    function_names = set()
    variable_names = set()

    root_node = tree.root_node
    import_nodes = []
    definition_nodes = []

    for child in root_node.children:
        if child.type in IMPORT_TYPE:
            import_nodes.append(child)
        elif child.type == CLASS_TYPE:
            name = get_definition_name(child)
            if not (
                name in class_names or name in variable_names or name in function_names
            ):
                definition_nodes.append((name, child))
                class_names.add(name)
        elif child.type == FUNCTION_TYPE:
            name = get_definition_name(child)
            if not (
                name in function_names or name in variable_names or name in class_names
            ) and has_return_statement(child):
                definition_nodes.append((name, child))
                function_names.add(get_definition_name(child))
        elif (
            child.type == EXPRESSION_TYPE and child.children[0].type == ASSIGNMENT_TYPE
        ):
            subchild = child.children[0]
            name = get_definition_name(subchild)
            if not (
                name in variable_names or name in function_names or name in class_names
            ):
                definition_nodes.append((name, subchild))
                variable_names.add(name)

    if entrypoint:
        name2deps = get_deps(definition_nodes)
        reacheable = get_function_dependency(entrypoint, name2deps)

    sanitized_output = b""

    for node in import_nodes:
        sanitized_output += code_bytes[node.start_byte : node.end_byte] + b"\n"

    for pair in definition_nodes:
        name, node = pair
        if entrypoint and not (name in reacheable):
            continue
        sanitized_output += code_bytes[node.start_byte : node.end_byte] + b"\n"
    return sanitized_output[:-1].decode("utf8")


def sanitize(code: str, entrypoint: Optional[str] = None) -> str:
    sanitized_code = extract_target_code_or_empty(code, entrypoint).strip()
    if not sanitized_code:
        return code_extract(code)
    return sanitized_code
'''

# evalplus/gen/util/__init__.py::trusted_exec @ 26d6d00, verbatim.
_TRUSTED_EXEC_SOURCE = r'''
def trusted_exec(code, inputs, entry_point, record_time=False, output_not_none=False):
    """Execute trusted code in place."""
    exec_globals = {}
    exec(code, exec_globals)
    fn = exec_globals[entry_point]

    rtime = []
    ret = []
    for inp in inputs:
        inp = deepcopy(inp)
        if record_time:
            start = time.time()
            ret.append(fn(*inp))
            rtime.append(time.time() - start)
        else:
            ret.append(fn(*inp))

    if output_not_none:
        ret = [i is not None for i in ret]

    if record_time:
        return ret, rtime
    else:
        return ret
'''

# evalplus/data/mbpp.py::mbpp_deserialize_inputs @ 26d6d00, verbatim.
_MBPP_DESERIALIZE_SOURCE = r'''
def mbpp_deserialize_inputs(task_id: str, inputs: list) -> list:
    task_id = int(task_id.split("/")[-1])
    if task_id in [
        2,
        116,
        132,
        143,
        222,
        261,
        273,
        394,
        399,
        421,
        424,
        429,
        470,
        560,
        579,
        596,
        616,
        630,
        726,
        740,
        744,
        809,
    ]:
        modified_inputs = [[tuple(lst) for lst in inp] for inp in inputs]

    elif task_id in [
        63,
        64,
        70,
        94,
        120,
        237,
        272,
        299,
        400,
        409,
        417,
        438,
        473,
        614,
        780,
    ]:
        modified_inputs = [
            [[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs
        ]

    elif task_id in [75, 413, 444, 753]:
        modified_inputs = [
            [[tuple(lst) for lst in inp[0]]] + [inp[1]] for inp in inputs
        ]

    elif task_id == 106 or task_id == 750:
        modified_inputs = [[inp[0]] + [tuple(inp[1])] for inp in inputs]

    elif task_id == 115:
        modified_inputs = [
            [
                [
                    set(item) if isinstance(item, list) and len(item) else {}
                    for item in inp[0]
                ]
            ]
            for inp in inputs
        ]

    elif task_id == 124:
        modified_inputs = [(float(inp[0]), complex(inp[1])) for inp in inputs]

    elif task_id in [250, 405, 446, 617, 720, 763, 808]:
        modified_inputs = [[tuple(inp[0])] + [inp[1]] for inp in inputs]

    elif task_id in [259, 401, 445]:
        modified_inputs = [
            [[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs
        ]
        modified_inputs = [[tuple(lst) for lst in inp] for inp in modified_inputs]

    elif task_id == 278:
        modified_inputs = [
            [[tuple(item) if isinstance(item, list) else item for item in inp[0]]]
            for inp in inputs
        ]
        modified_inputs = [[tuple(lst) for lst in inp] for inp in modified_inputs]

    elif task_id == 307:
        modified_inputs = [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]

    elif task_id == 722:
        modified_inputs = [
            [{key: tuple(value) for key, value in inp[0].items()}] + inp[1:]
            for inp in inputs
        ]

    elif task_id == 252:
        modified_inputs = [[complex(inp[0])] for inp in inputs]

    elif task_id in [580, 615, 791]:

        def turn_all_list_into_tuple(inp):
            if isinstance(inp, list):
                return tuple([turn_all_list_into_tuple(item) for item in inp])
            return inp

        modified_inputs = [turn_all_list_into_tuple(inp) for inp in inputs]

    else:
        modified_inputs = inputs

    return modified_inputs
'''

# eval/__init__.py::untrusted_check, with the `multiprocessing.Process` + `join(timeout + 1)` + shared
# `Value`/`Array` replaced by `_br_fork_join` and a `stat` whose assignment reaches the parent at once,
# exactly where upstream's worker writes its shared `stat` (before its cleanup can fail or hang).
_UNTRUSTED_CHECK_SOURCE = r'''
class _BrValue:
    def __init__(self, value):
        self.value = value


class _BrReportedStat:
    """`stat` for `unsafe_execute`: setting `.value` delivers (stat, progress, all(details[:progress]))."""

    def __init__(self, details, progress):
        self._details = details
        self._progress = progress
        self._value = _UNKNOWN

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        self._value = value
        n = self._progress.value
        _br_report(_br_json.dumps([value, n, all(self._details[:n])]).encode("utf-8"))


def untrusted_check(
    dataset: str,
    code: str,
    inputs: List[Any],
    entry_point: str,
    expected,
    atol,
    ref_time: List[float],
    fast_check: bool = False,
    min_time_limit: float = DEFAULT_MIN_TIME_LIMIT,
    gt_time_limit_factor: float = DEFAULT_GT_TIME_LIMIT_FACTOR,
) -> str:
    time_limits = [max(min_time_limit, gt_time_limit_factor * t) for t in ref_time]
    timeout = min(os.getenv("EVALPLUS_TIMEOUT_PER_TASK", 60), sum(time_limits)) + 1
    if not fast_check:
        timeout += 1  # extra time for data collection

    def child():
        progress = _BrValue(0)
        details = [False for _ in range(len(inputs))]
        stat = _BrReportedStat(details, progress)
        unsafe_execute(dataset, entry_point, code, inputs, expected, time_limits, atol, fast_check, stat, details, progress)

    payload, _overran = _br_fork_join(child, timeout + 1)
    stat_value, n_progress, details_ok = _br_json.loads(payload) if payload is not None else (_UNKNOWN, 0, True)

    stat = _mapping[stat_value]

    if not stat:
        stat = TIMEOUT

    if stat == PASS:
        if n_progress != len(inputs) or not details_ok:
            stat = FAIL

    return stat
'''

# sanitize.py::code_extract returns the first (i, j), i < j, in row-major order whose lines[i..j] parse with
# the most non-blank lines (lines[0] when none has any). Upstream parses every pair; this search parses only
# pairs that could still win: per row the most non-blank lines sit at the largest parseable j, and a row or
# tail with no more non-blank lines than the best so far cannot replace it.
_CODE_EXTRACT_SOURCE = r'''
def code_extract(text: str) -> str:
    # Remove ANSI escape sequences, which was caused by ollama (small qwen3 models, but may be others as well)
    ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
    text = ansi_escape.sub("", text)

    lines = text.split("\n")
    n = len(lines)
    prefix = [0]
    for line in lines:
        prefix.append(prefix[-1] + (1 if line.strip() else 0))

    def nonblank(i, j):
        return prefix[j + 1] - prefix[i]

    longest_line_pair = (0, 0)
    longest_so_far = 0
    for i in range(n - 1):
        if nonblank(i, n - 1) <= longest_so_far:
            break
        j = n - 1
        while j > i and nonblank(i, j) > longest_so_far:
            if syntax_check("\n".join(lines[i : j + 1])):
                best, first = nonblank(i, j), j
                k = j - 1
                while k > i and nonblank(i, k) == best:
                    if syntax_check("\n".join(lines[i : k + 1])):
                        first = k
                    k -= 1
                longest_so_far = best
                longest_line_pair = (i, first)
                break
            j -= 1

    return "\n".join(lines[longest_line_pair[0] : longest_line_pair[1] + 1])
'''

_DRIVER_SOURCE = r'''
@contextlib.contextmanager
def _br_budget(seconds, what, InfraError):
    def _over(signum, frame):
        raise InfraError(f"upstream {what} ran past BenchRunner's {seconds} s budget")

    previous = signal.signal(signal.SIGALRM, _over)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def run(InfraError, TestTimeoutError, spec_bytes):
    spec = _br_json.loads(spec_bytes.decode("utf-8"))
    del spec_bytes
    if np is None:
        raise InfraError("numpy is unavailable in the sandbox")
    dataset = spec["dataset"]
    problem = spec["problem"]
    task_id = problem["task_id"]
    entry_point = problem["entry_point"]
    inputs = _br_json.loads(problem["inputs_json"])  # data/utils.py::stream_jsonl's json.loads, in release order
    base_input, plus_input = inputs["base_input"], inputs["plus_input"]
    if dataset == "mbpp":  # data/mbpp.py::get_mbpp_plus
        base_input = mbpp_deserialize_inputs(task_id, base_input)
        plus_input = mbpp_deserialize_inputs(task_id, plus_input)

    # codegen.py: a chat model's output is sanitized before it is stored.
    if Parser is None:
        raise InfraError("tree_sitter / tree_sitter_python are unavailable in the sandbox")
    with _br_budget(spec["sanitize_budget_s"], "sanitize", InfraError):
        try:
            solution = sanitize(spec["response"], entrypoint=entry_point)
        except InfraError:
            raise
        except BaseException as exc:  # upstream's codegen run dies here: no verdict exists
            raise InfraError(f"upstream sanitize raised {type(exc).__name__}: {exc}")

    # evaluate.py::get_groundtruth, for this task.
    not_none = dataset == "mbpp" and entry_point in MBPP_OUTPUT_NOT_NONE_TASKS
    with _br_budget(spec["ground_truth_budget_s"], "ground truth", InfraError):
        try:
            base_expected, base_time = trusted_exec(
                problem["prompt"] + problem["canonical_solution"], base_input, entry_point, record_time=True, output_not_none=not_none
            )
            plus_expected, plus_time = trusted_exec(
                problem["prompt"] + problem["canonical_solution"], plus_input, entry_point, record_time=True, output_not_none=not_none
            )
        except InfraError:
            raise
        except BaseException as exc:
            raise InfraError(f"ground truth for {task_id} raised {type(exc).__name__}: {exc}")

    # evaluate.py::check_correctness(fast_check=True). Plus is not run once base fails: neither figure
    # depends on it (`pass@1` for the plus tests needs base == plus == PASS).
    base = untrusted_check(dataset, solution, base_input, entry_point, expected=base_expected, atol=problem["atol"], ref_time=base_time, fast_check=True)
    plus = None
    if base == PASS:
        plus = untrusted_check(dataset, solution, plus_input, entry_point, expected=plus_expected, atol=problem["atol"], ref_time=plus_time, fast_check=True)
    summary = f"evalplus base={base} plus={plus}"
    if base == PASS and plus == PASS:
        return
    if TIMEOUT in (base, plus):
        raise TestTimeoutError(summary)
    raise AssertionError(summary)
'''

HARNESS_SOURCE = (
    _PRELUDE_SOURCE
    + _CONFIG_SOURCE
    + _EVAL_UTILS_SOURCE
    + _SPECIAL_ORACLE_SOURCE
    + _EVAL_CORE_SOURCE
    + _SYNTAX_CHECK_SOURCE
    + _CODE_EXTRACT_SOURCE
    + _SANITIZE_SOURCE
    + _TRUSTED_EXEC_SOURCE
    + _MBPP_DESERIALIZE_SOURCE
    + FORK_JOIN_SOURCE
    + _UNTRUSTED_CHECK_SOURCE
    + _DRIVER_SOURCE
)


def grade(
    output: Mapping[str, Any] | None,
    answer: Mapping[str, Any],
    *,
    dataset: str,
    name: str,
    timeout_s: float | None = None,
) -> dict[str, float]:
    """Upstream's sanitize -> ground truth -> `check_correctness` for one response, inside the sandbox.

    `timeout_s` overrides BenchRunner's hard limit on the whole sandbox run.
    """
    if not isinstance(answer, Mapping) or any(k not in answer for k in _ANSWER_FIELDS):
        raise ScoringError(f"{name}: answer key lacks {_ANSWER_FIELDS}; re-ingest the benchmark")
    text = extract_output_text(output)
    if not text.strip():
        # sanitize keeps only whole lines of a whitespace-only text, so the program defines no `entry_point`
        # and upstream's first base input fails (KeyError): no sandbox run can change that verdict.
        return {"score": 0.0, "passed": 0.0, "base_passed": 0.0, "timed_out": 0.0}
    spec = {
        "dataset": dataset,
        "problem": {k: answer[k] for k in _ANSWER_FIELDS},
        "response": text,
        "sanitize_budget_s": SANITIZE_BUDGET_S,
        "ground_truth_budget_s": GROUND_TRUTH_BUDGET_S,
    }
    hard = SANITIZE_BUDGET_S + GROUND_TRUTH_BUDGET_S + _CHECK_BUDGET_S + _SANDBOX_MARGIN_S
    verdict = run_upstream_check(
        {},
        HARNESS_SOURCE,
        prefix="evalplus",
        name=name,
        timeout_s=float(timeout_s) if timeout_s is not None else hard,
        needs_packages=True,
        stdin_bytes=json.dumps(spec).encode("utf-8"),
    )
    if verdict.passed:
        return {"score": 1.0, "passed": 1.0, "base_passed": 1.0, "timed_out": 0.0}
    found = _VERDICT_RE.search(verdict.reason)
    if found is None:
        raise ScoringError(f"{name}: unexpected harness verdict {verdict.reason!r}")
    return {"score": 0.0, "passed": 0.0, "base_passed": float(found.group(1) == "pass"), "timed_out": float(verdict.timed_out)}
