"""BigCodeBench (v0.1.4, Complete split): 1,140 multi-library Python software-engineering tasks.

Upstream of record: `bigcode-project/bigcodebench` @ 09dd993f46c3fbf3a799465bb96d524edcb0b199 (Apache-2.0;
`bigcodebench/eval/__init__.py` also carries OpenAI's MIT header). A chat model's response is scored the way
upstream's pipeline scores it, transcribed below:

1. Prompt: `provider/utility.py::make_raw_chat_prompt(split="complete", tokenizer=None)` with `generate.py`'s
   default instruction prefix, i.e. the user message upstream sends API models.
2. Extraction: `generate.py` stores `sanitize(completion, entry_point)` (`sanitize.py`, tree-sitter).
3. Calibration: `evaluate.py` (`calibrated=True`) runs `code_prompt + "\\n    pass\\n" + solution`.
4. Execution: `eval/__init__.py::untrusted_check` forks `unsafe_execute`, which execs solution and tests as one
   module `__test__` (pre-seeded with `os`, `sys`, `environ`, then registered in `sys.modules`) inside
   `safe_environment()`, `create_tempdir()`, `reliability_guard(30 GiB, 30 GiB, 10 MiB)` and `swallow_io()`, and
   runs the `TestCases` suite under `time_limit(241)`; the parent joins for 242 s. "pass" iff the suite ran and no
   test failed or errored; a worker that never reports is "timeout"; the mean of per-task passes is greedy pass@1.

Upstream evaluates in a pinned image (`Docker/Evaluate.Dockerfile`: Python 3.10 + `requirements-eval.txt`, e.g.
numpy 1.21.2, pandas 2.0.3, scipy 1.7.2, matplotlib 3.7.0, scikit-learn 1.3.1, tensorflow 2.11.0). Where this host
cannot reproduce that environment the verdict is unmeasured (`ScoringError`), never 0: a task whose own imports
are not installed here; a response failing on a module that upstream's image installs and this host lacks; and a
failing response to a task whose canonical solution also fails here (upstream's `get_groundtruth` check, once per
task).
"""

from __future__ import annotations

import ast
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
from ._code_utils import FORK_JOIN_SOURCE, extract_output_text, run_upstream_check, strip_thinking
from ._scorer_deps import require_scorer_modules

COMMIT = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
EVAL_REPO = "bigcode-project/bigcodebench"
EVAL_COMMIT = "09dd993f46c3fbf3a799465bb96d524edcb0b199"
SOURCE_FILE = "v0.1.4-00000-of-00001.parquet"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://huggingface.co/datasets/bigcode/bigcodebench/resolve/{COMMIT}/data/{SOURCE_FILE}",
        sha256="d9a4965821c9507ebdfb551c288656b2d5fe553234f5183044333ca8a4018267",
    ),
)

# generate.py::run_codegen default.
INSTRUCTION_PREFIX = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
# eval/utils.py::TIMEOUT_LIMIT and evaluate.py::evaluate defaults (limits in MiB).
TIMEOUT_LIMIT = 240.0
MAX_AS_LIMIT = 30 * 1024
MAX_DATA_LIMIT = 30 * 1024
MAX_STACK_LIMIT = 10
MIN_TIME_LIMIT = 1.0
# untrusted_check: timeout = max(TIMEOUT_LIMIT, max(min_time_limit, gt_time_limit)) + 1, where gt_time_limit is the
# canonical solution's measured run time (or 20 s when it failed), far below 240 s for every task.
UNTRUSTED_TIMEOUT = max(TIMEOUT_LIMIT, MIN_TIME_LIMIT) + 1
SANITIZE_BUDGET_S = 120
_SANDBOX_MARGIN_S = 30.0

# Top-level import names present in upstream's evaluation image: the `uv pip compile --python-version 3.10`
# closure of the Dockerfile's `pip install` lines (requirements-eval.txt and the package's own dependencies),
# mapped from distribution to import name, plus the Python 3.10 standard-library modules removed by 3.12.
_UPSTREAM_IMAGE_MODULE_NAMES = """
    _distutils_hack _pytest absl accelerate aiohappyeyeballs aiohttp aiosignal aniso8601 annotated_types anthropic anyio
    appdirs asgiref astunparse async_timeout asynchat asyncore attr attrs audioread blake3 blinker bounded_pool_executor
    branca bs4 cachetools certifi cffi chardet charset_normalizer clang click click_plugins cligj contourpy Crypto
    cryptography cssselect cv2 cycler datasets DateTime dateutil decorator dill distro distutils django dns docx docxtpl
    e2b ellipticcurve et_xmlfile eval_type_backport exceptiongroup faker filelock fiona fire flask flask_login flask_mail
    flask_restful flask_wtf flatbuffers folium fontTools frozenlist fsspec gast gensim geographiclib geopandas geopy
    google google_auth_oauthlib gradio_client grpc h11 h5py hf_xet holidays html5lib httpcore httpx huggingface_hub idna
    imageio imp iniconfig isympy itsdangerous jinja2 jiter joblib keras kiwisolver lazy_loader Levenshtein librosa
    llvmlite lxml markdown markdown_it markupsafe matplotlib mdurl mechanize mistralai mpl_toolkits mpmath msgpack
    multidict multipledispatch multiprocess natsort networkx nltk numba numpy nvidia oauthlib openai openpyxl opt_einsum
    outcome packaging pandas pasta patsy PIL pkg_resources platformdirs pluggy pooch pqdm prettytable propcache psutil
    py pyarrow pyarrow_hotfix pyasn1 pyasn1_modules pycparser pydantic pydantic_core pyfakefs pygments pylab pyparsing
    pyproj pyquery pytesseract pytest python_http_client pytz pywt rapidfuzz regex requests requests_mock
    requests_oauthlib rich rsa safetensors scipy seaborn selenium sendgrid setuptools shapely six skimage sklearn
    smart_open smtpd sniffio socks sockshandler sortedcontainers soundfile soupsieve soxr sqlparse statsmodels sympy
    tempdir tensorboard tensorboard_data_server tensorboard_plugin_wit tensorflow tensorflow_estimator
    tensorflow_io_gcs_filesystem termcolor textblob texttable threadpoolctl tifffile tokenizers tomli torch tqdm
    transformers tree_sitter tree_sitter_python trio trio_websocket triton typing_extensions typing_inspection tzdata
    urllib3 wcwidth webencodings websockets werkzeug wget wheel wikipedia wordcloud wordninja wrapt wsproto wtforms xlrd
    xlwt xmltodict xxhash xyzservices yaml yarl zope
"""
UPSTREAM_IMAGE_MODULES = frozenset(_UPSTREAM_IMAGE_MODULE_NAMES.split())


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


GRADING_REVISION = ";".join(
    [f"{EVAL_REPO}@{EVAL_COMMIT}"]
    + [f"{n}=={_dist_version(n)}" for n in ("tree-sitter", "tree-sitter-python", "numpy", "pandas", "scipy", "matplotlib")]
)


def make_raw_chat_prompt(task_prompt: str) -> str:
    """`provider/utility.py::make_raw_chat_prompt(split="complete", tokenizer=None)`: the user message for API models."""
    return f"""\
{INSTRUCTION_PREFIX}
```
{task_prompt.strip()}
```
"""


# bigcodebench/syncheck.py::syntax_check and bigcodebench/sanitize.py @ 09dd993 (Apache-2.0), verbatim except
# `code_extract`, which returns upstream's result without upstream's O(n^2) parse attempts.
_SANITIZE_SOURCE = r'''
import ast


def syntax_check(code, verbose=False):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, MemoryError):
        return False


def code_extract(text):
    """Upstream: the first (i, j), i < j, in row-major order whose lines[i..j] parse with the most non-blank lines
    (lines[0] when none has any). Equivalent search: per row, the parseable j with the most non-blank lines is the
    largest parseable j, so rows and tails that cannot beat the best so far are never parsed."""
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


CLASS_TYPE = "class_definition"
FUNCTION_TYPE = "function_definition"
IMPORT_TYPE = ["import_statement", "import_from_statement"]
IDENTIFIER_TYPE = "identifier"
ATTRIBUTE_TYPE = "attribute"
RETURN_TYPE = "return_statement"
EXPRESSION_TYPE = "expression_statement"
ASSIGNMENT_TYPE = "assignment"


def get_deps(nodes):

    def dfs_get_deps(node, deps):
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


def get_function_dependency(entrypoint, call_graph):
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


def get_definition_name(node):
    for child in node.children:
        if child.type == IDENTIFIER_TYPE:
            return child.text.decode("utf8")


def extract_target_code_or_empty(code, entrypoint=None):
    import tree_sitter_python
    from tree_sitter import Language, Parser

    code = code_extract(code.strip())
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
            ):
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

    sanitized_output = sanitized_output[:-1].decode("utf8")

    # ad-hoc approach to remove unnecessary lines, but it works
    lines = sanitized_output.splitlines()
    outer_lines = []
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith(" "):
            break
        if not lines[i].startswith(" ") and entrypoint in lines[i]:
            outer_lines.append(i)
    if outer_lines:
        sanitized_output = "\n".join(lines[: outer_lines[-1]])
    return sanitized_output


def sanitize(code, entrypoint=None):
    sanitized_code = extract_target_code_or_empty(code, entrypoint).strip()
    if not sanitized_code:
        return code_extract(code)
    return sanitized_code
'''

# bigcodebench/eval/utils.py @ 09dd993 (Apache-2.0; human-eval parts MIT, Copyright (c) OpenAI), verbatim.
_EVAL_UTILS_SOURCE = r'''
import contextlib
import faulthandler
import io
import multiprocessing
import os
import platform
import signal
import subprocess
import tempfile
import time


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


@contextlib.contextmanager
def swallow_subprocess_output():
    """Context manager to swallow stdout and stderr for subprocesses."""
    original_popen = subprocess.Popen
    original_run = subprocess.run

    def _popen_patch(*args, **kwargs):
        if 'capture_output' in kwargs and kwargs['capture_output']:
            # Avoid setting stdout or stderr if capture_output is set
            kwargs.pop('stdout', None)
            kwargs.pop('stderr', None)
        else:
            kwargs.setdefault('stdout', subprocess.PIPE)
            kwargs.setdefault('stderr', subprocess.PIPE)
        return original_popen(*args, **kwargs)

    def _run_patch(*args, **kwargs):
        if 'capture_output' in kwargs and kwargs['capture_output']:
            # Avoid setting stdout or stderr if capture_output is set
            kwargs.pop('stdout', None)
            kwargs.pop('stderr', None)
        else:
            kwargs.setdefault('stdout', subprocess.PIPE)
            kwargs.setdefault('stderr', subprocess.PIPE)
        return original_run(*args, **kwargs)

    subprocess.Popen = _popen_patch
    subprocess.run = _run_patch
    try:
        yield
    finally:
        subprocess.Popen = original_popen
        subprocess.run = original_run


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                with swallow_subprocess_output():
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


@contextlib.contextmanager
def safe_environment():
    # Save original functions
    original_kill = os.kill
    original_killpg = os.killpg
    original_system = os.system
    original_subprocess_call = subprocess.call
    original_subprocess_check_output = subprocess.check_output
    original_subprocess_run = subprocess.run
    original_subprocess_popen = subprocess.Popen
    original_os_popen = os.popen
    original_os_execv = os.execv
    original_os_execvp = os.execvp
    original_os_execvpe = os.execvpe

    current_pid = os.getpid()
    current_pgid = os.getpgid(current_pid)
    manager = multiprocessing.Manager()
    child_pids = manager.list()

    def safe_kill(pid, sig):
        try:
            pgid = os.getpgid(pid)
            if pid == current_pid or pid in child_pids:
                original_kill(pid, sig)
            else:
                print(f"Prevented attempt to kill PID {pid} with signal {sig}")
        except ProcessLookupError:
            pass

    def safe_killpg(pgid, sig):
        if pgid == current_pgid or pgid in {os.getpgid(pid) for pid in child_pids}:
            original_killpg(pgid, sig)
        else:
            print(f"Prevented attempt to kill PGID {pgid} with signal {sig}")

    def safe_system(command):
        print(f"Intercepted system command: {command}")
        if 'kill' in command or 'killall' in command:
            return 0  # Simulate successful execution without doing anything
        return original_system(command)

    def safe_subprocess_call(command, *args, **kwargs):
        print(f"Intercepted subprocess call: {command}")
        if 'kill' in command or 'killall' in command:
            return 0  # Simulate successful execution without doing anything
        return original_subprocess_call(command, *args, **kwargs)

    def safe_subprocess_check_output(command, *args, **kwargs):
        print(f"Intercepted command: {command}")
        if 'ps' in command:
            return b""  # Simulate no processes found
        return original_subprocess_check_output(command, *args, **kwargs)

    def safe_subprocess_run(*args, **kwargs):
        print(f"Intercepted subprocess run command: {args}")
        if 'kill' in args[0] or 'killall' in args[0]:
            return subprocess.CompletedProcess(args, 0, b'', b'')  # Simulate successful execution
        return original_subprocess_run(*args, **kwargs)

    class SafePopen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            print(f"Intercepted Popen command: {args}")
            kwargs['preexec_fn'] = os.setsid  # Start the process in a new session
            super().__init__(*args, **kwargs)
            child_pids.append(self.pid)

        def communicate(self, *args, **kwargs):
            try:
                return super().communicate(*args, **kwargs)
            except subprocess.TimeoutExpired:
                print("Timeout expired, intercepted and returning None")
                return None, None

        def kill(self):
            print(f"Intercepted kill call for PID {self.pid}")
            safe_kill(self.pid, signal.SIGTERM)

        def terminate(self):
            print(f"Intercepted terminate call for PID {self.pid}")
            safe_kill(self.pid, signal.SIGTERM)

    def safe_os_popen(command):
        print(f"Intercepted os.popen command: {command}")
        if 'kill' in command or 'killall' in command:
            return os.popen('echo Intercepted')
        return original_os_popen(command)

    def safe_exec(*args, **kwargs):
        print(f"Intercepted exec command: {args}")

    # Override the risky functions with the safe versions
    os.kill = safe_kill
    os.killpg = safe_killpg
    os.system = safe_system
    subprocess.call = safe_subprocess_call
    subprocess.check_output = safe_subprocess_check_output
    subprocess.run = safe_subprocess_run
    subprocess.Popen = SafePopen
    os.popen = safe_os_popen
    os.execv = safe_exec
    os.execvp = safe_exec
    os.execvpe = safe_exec

    try:
        yield
    finally:
        for pid in child_pids:
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(10):
                    time.sleep(0.1)
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                else:
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as e:
                print(f"Error handling process {pid}: {e}")

        os.kill = original_kill
        os.killpg = original_killpg
        os.system = original_system
        subprocess.call = original_subprocess_call
        subprocess.check_output = original_subprocess_check_output
        subprocess.run = original_subprocess_run
        subprocess.Popen = original_subprocess_popen
        os.popen = original_os_popen
        os.execv = original_os_execv
        os.execvp = original_os_execvp
        os.execvpe = original_os_execvpe


def reliability_guard(max_as_limit, max_data_limit, max_stack_limit):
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

    import os
    import time
    from datetime import datetime

    os.environ['TZ'] = 'UTC'
    time.tzset()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = "3"
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = "0"

    if max_as_limit and max_data_limit and max_stack_limit and platform.uname().system != "Darwin":
        import resource

        max_as_limit = max_as_limit * 1024 * 1024
        max_data_limit = max_data_limit * 1024 * 1024
        max_stack_limit = max_stack_limit * 1024 * 1024

        resource.setrlimit(
            resource.RLIMIT_AS, (max_as_limit, max_as_limit)
        )
        resource.setrlimit(
            resource.RLIMIT_DATA, (max_data_limit, max_data_limit)
        )
        resource.setrlimit(
            resource.RLIMIT_STACK, (max_stack_limit, max_stack_limit)
        )

    faulthandler.disable()

    import builtins

    builtins.exit = None
    builtins.quit = None

    import matplotlib.pyplot as plt
    plt.close('all')
'''

# untrusted_check / unsafe_execute (eval/__init__.py @ 09dd993) around BenchRunner's environment checks. The fork
# and `p.join(timeout + 1)` are `_br_fork_join`; a worker that delivers nothing is upstream's `_UNKNOWN` -> TIMEOUT.
# Like upstream's join (the Manager that `safe_environment` forks holds the sentinel), a worker that dies without
# reporting is waited out to the budget.
_HARNESS_DRIVER = r"""
import importlib.util as _importlib_util
import json as _json
import re as _re
import sys as _sys
import types as _types
import unittest as _unittest


PASS = "pass"
FAIL = "fail"
TIMEOUT = "timeout"
_SUCCESS = 0
_FAILED = 1
_UNKNOWN = 3
_mapping = {_SUCCESS: PASS, _FAILED: FAIL, _UNKNOWN: None}
_MISSING_RE = _re.compile(r"No module named '([^']+)'")


class _Value:
    def __init__(self, value):
        self.value = value


def _top_level_imports(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return mods


def _absent(name):
    try:
        return _importlib_util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def unsafe_execute(entry_point, code, test_code, timeout, max_as_limit, max_data_limit, max_stack_limit, stat, details, raised):
    with safe_environment(), create_tempdir():
        # These system calls are needed when cleaning up tempdir.
        import os
        import shutil
        import builtins

        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir = os.chdir
        # Disable functionalities that can make destructive changes to the test.
        reliability_guard(max_as_limit, max_data_limit, max_stack_limit)
        module_name = "__test__"
        new_module = _types.ModuleType(module_name)
        # Set necessary attributes for the module
        new_module.__dict__.update({
            '__builtins__': builtins,
            '__file__': f"{module_name}.py",
            '__package__': None,
            '__doc__': None,
            'sys': _sys,
            'os': os,
            'environ': os.environ,
        })

        try:
            full_code = code + "\n" + test_code

            with swallow_io():
                exec(compile(full_code, f"{module_name}.py", 'exec'), new_module.__dict__)
                _sys.modules[module_name] = new_module
                TestCases = getattr(new_module, 'TestCases')
                loader = _unittest.TestLoader()
                suite = loader.loadTestsFromTestCase(TestCases)
                test_result = _unittest.TestResult()
                with time_limit(timeout):
                    suite.run(test_result)

            issues = test_result.failures + test_result.errors
            for test, trace in issues:
                details[test.id().split(".")[-1]] = trace
            stat.value = _SUCCESS
        except BaseException as e:
            details["ALL"] = str(e)
            raised.append(getattr(e, "name", None) if isinstance(e, ModuleNotFoundError) else None)  # BenchRunner
            stat.value = _FAILED
        # Needed for cleaning up.
        shutil.rmtree = rmtree
        os.rmdir = rmdir
        os.chdir = chdir


def run(InfraError, TestTimeoutError, spec_bytes):
    spec = _json.loads(spec_bytes.decode("utf-8"))
    del spec_bytes
    entry_point = spec["entry_point"]
    test_code = spec["test"]

    # BenchRunner: a task whose own imports are not installed here is not measurable on this host.
    task_imports = _top_level_imports(spec["code_prompt"] + "\n    pass\n") | _top_level_imports(test_code)
    missing = sorted(m for m in task_imports if _absent(m))
    if missing:
        raise InfraError(f"missing BigCodeBench task library: {', '.join(missing)}")

    if spec["response"] is None:
        code = spec["solution"]
    else:
        def _over_budget(signum, frame):
            raise InfraError(f"upstream sanitize ran past BenchRunner's {spec['sanitize_budget_s']} s budget")

        signal.signal(signal.SIGALRM, _over_budget)
        signal.alarm(int(spec["sanitize_budget_s"]))
        try:
            solution = sanitize(spec["response"], entry_point)
        except InfraError:
            raise
        except Exception as exc:
            raise AssertionError(f"upstream sanitize raised {type(exc).__name__}: {exc}")
        finally:
            signal.alarm(0)
        # evaluate.py, calibrated=True
        code = spec["code_prompt"] + "\n    pass\n" + solution

    timeout = float(spec["timeout"])

    def child():
        stat = _Value(_UNKNOWN)
        details = {}
        raised = []
        unsafe_execute(entry_point, code, test_code, timeout, spec["max_as_limit"], spec["max_data_limit"],
                       spec["max_stack_limit"], stat, details, raised)
        return _json.dumps({"stat": stat.value, "details": {k: str(v)[-2000:] for k, v in details.items()},
                            "missing": [n for n in raised if n]}).encode("utf-8")

    payload, _overran = _br_fork_join(child, timeout + 1)
    result = _json.loads(payload.decode("utf-8")) if payload is not None else {"stat": _UNKNOWN, "details": {}, "missing": []}
    stat = _mapping[result["stat"]]
    details = result["details"]
    if not stat:
        stat = TIMEOUT
    if stat == PASS:
        if details:
            stat = FAIL
    if stat == PASS:
        return

    # BenchRunner: a failure on a module upstream's image installs but this host lacks is an environment gap.
    names = list(result["missing"])
    for trace in details.values():
        names.extend(_MISSING_RE.findall(trace))
    upstream_image = set(spec["upstream_image_modules"])
    for name in names:
        top = name.split(".")[0]
        if top in upstream_image and _absent(top):
            raise InfraError(f"response needs `{top}`, which upstream's evaluation image installs and this host lacks")
    if stat == TIMEOUT:
        raise TestTimeoutError("BigCodeBench untrusted_check: timeout")
    first = next(iter(details), "")
    raise AssertionError(f"{len(details)} failing ({first}): {str(details.get(first, '')).strip()[-300:]}")
"""

_HARNESS_SOURCE = "import signal\n" + _SANITIZE_SOURCE + _EVAL_UTILS_SOURCE + FORK_JOIN_SOURCE + _HARNESS_DRIVER


def _parse_libs(raw_libs: Any) -> list[str]:
    if isinstance(raw_libs, list | tuple):
        return [str(x) for x in raw_libs]
    if isinstance(raw_libs, str) and raw_libs.strip():
        try:
            parsed = ast.literal_eval(raw_libs)
            if isinstance(parsed, list | tuple):
                return [str(x) for x in parsed]
        except (SyntaxError, ValueError):
            pass
    return []


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = read_records(raw, SOURCE_FILE)
    for row in rows:
        tid = str(row["task_id"])
        entry_point = str(row["entry_point"])
        libs = _parse_libs(row.get("libs"))
        band = libs[0].split(".")[0] if libs else "stdlib"
        yield generate.pair(
            tid,
            make_raw_chat_prompt(str(row["complete_prompt"])),
            {
                "complete_prompt": str(row["complete_prompt"]),
                "canonical_solution": str(row["canonical_solution"]),
                "test": str(row["test"]),
                "code_prompt": str(row["code_prompt"]),
                "entry_point": entry_point,
                "libs": libs,
                "band": band,
            },
            group=tid,
            data={"entry_point": entry_point, "libs": libs},
        )


def untrusted_check(answer: Mapping[str, Any], *, response: str | None, solution: str = "", sandbox_timeout_s: float | None = None) -> Any:
    """Run upstream's pipeline in the sandbox: `response` is sanitized and calibrated; `response=None` runs `solution`."""
    spec = {
        "response": response,
        "solution": solution,
        "test": str(answer["test"]),
        "code_prompt": str(answer["code_prompt"]),
        "entry_point": str(answer["entry_point"]),
        "timeout": UNTRUSTED_TIMEOUT,
        "sanitize_budget_s": SANITIZE_BUDGET_S,
        "max_as_limit": MAX_AS_LIMIT,
        "max_data_limit": MAX_DATA_LIMIT,
        "max_stack_limit": MAX_STACK_LIMIT,
        "upstream_image_modules": sorted(UPSTREAM_IMAGE_MODULES),
    }
    budget = UNTRUSTED_TIMEOUT + 1 + (SANITIZE_BUDGET_S if response is not None else 0) + _SANDBOX_MARGIN_S
    return run_upstream_check(
        {},
        _HARNESS_SOURCE,
        prefix="bcb",
        name="bigcodebench",
        timeout_s=sandbox_timeout_s if sandbox_timeout_s is not None else budget,
        needs_packages=True,
        stdin_bytes=json.dumps(spec).encode("utf-8"),
    )


_GOLD_LOCK = threading.Lock()
_GOLD_TASK_LOCKS: dict[str, threading.Lock] = {}
_GOLD_PASSES: dict[str, bool] = {}


def canonical_passes_here(answer: Mapping[str, Any]) -> bool:
    """`get_groundtruth`'s check on this host: does `complete_prompt + "\\n" + canonical_solution` pass? Cached per task."""
    fields = ("complete_prompt", "canonical_solution", "test", "code_prompt", "entry_point")
    key = hashlib.sha256(json.dumps([str(answer[f]) for f in fields]).encode("utf-8")).hexdigest()
    with _GOLD_LOCK:
        task_lock = _GOLD_TASK_LOCKS.setdefault(key, threading.Lock())
    with task_lock:
        if key not in _GOLD_PASSES:
            solution = str(answer["complete_prompt"]) + "\n" + str(answer["canonical_solution"])
            _GOLD_PASSES[key] = untrusted_check(answer, response=None, solution=solution).passed
        return _GOLD_PASSES[key]


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """sanitize -> calibrate -> `untrusted_check`; `passed` is upstream's `status == "pass"`."""
    del case
    verdict = untrusted_check(answer, response=strip_thinking(extract_output_text(output)))
    if not verdict.passed and not canonical_passes_here(answer):
        raise ScoringError(
            "bigcodebench: the task's canonical solution fails on this host (upstream's evaluation image passes it), "
            "so this failure cannot be told apart from an environment difference"
        )
    passed = float(verdict.passed)
    return {"score": passed, "passed": passed, "timed_out": float(verdict.timed_out)}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver answering with the full canonical program (prompt + `canonical_solution`) in a fenced block."""
    return FunctionSolver(
        name="bigcodebench-gold",
        generate_fn=lambda case, _root: SolveResult(
            output={"text": f"```python\n{answers[case.id]['complete_prompt']}\n{answers[case.id]['canonical_solution']}\n```"}
        ),
    )


def measurable_here(case: Case, answer: Mapping[str, Any]) -> bool:
    """Can this host grade the task? Only where its own canonical solution passes: otherwise a library the task imports is
    missing or behaves differently from upstream's environment, and `grade` leaves every failure on it unmeasured."""
    del case
    try:
        return canonical_passes_here(answer)
    except ScoringError:
        return False


def check_ready() -> None:
    """Upstream's sanitizer needs tree-sitter and its Python grammar; reliability_guard imports matplotlib."""
    require_scorer_modules("bigcodebench", "tree_sitter", "tree_sitter_python", "matplotlib")


SCORER_NOTE = (
    "Per-task pass/fail of upstream's chat-model pipeline (Complete split, calibrated, greedy pass@1): "
    "make_raw_chat_prompt -> sanitize -> code_prompt + pass + solution -> untrusted_check (one __test__ module, "
    "TestCases only, 241 s time_limit, 30 GiB rlimits). Departures: (1) code runs on this host's Python and libraries, "
    "not upstream's image (Python 3.10, numpy 1.21.2, pandas 2.0.3, scipy 1.7.2, matplotlib 3.7.0, scikit-learn 1.3.1, "
    "tensorflow 2.11.0, ...); tasks whose imports are missing here, responses failing on a module only upstream's image "
    "has, and failures on tasks whose canonical solution also fails here are unmeasured, not 0; (2) the sandbox has no "
    "network; (3) the Instruct split is not ingested; (4) upstream decodes greedily with max_new_tokens=1280, which "
    "this harness does not impose on solvers; (5) <think> blocks are removed before sanitize (API providers return "
    "reasoning separately); (6) a response whose sanitize exceeds 120 s is unmeasured, and one the sanitizer raises on "
    "scores 0 (upstream's generate.py would abort)."
)

_BENCHMARK = generate.benchmark(
    "bigcodebench",
    read,
    grade_fn=grade,
    metric="passed",
    area="Software and digital systems",
    mission="Complete the Python function using the specified libraries so it passes all hidden unittest specifications.",
    sources=SOURCES,
    licence="Apache-2.0",
    heldout=0.8,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo=EVAL_REPO,
        commit=EVAL_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=EVAL_COMMIT,
        scorer_symbol="bigcodebench/eval/__init__.py::untrusted_check",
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
