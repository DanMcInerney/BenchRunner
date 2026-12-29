"""MedCalc-Bench Verified: compute a clinical score, value or date from a patient note.

Upstream of record: `nikhilk7153/MedCalc-Bench-Verified` @ 801592132bfd833f049b517a4e013e00a5fc40fa (CC BY-SA 4.0),
`evaluation/run.py` (`zero_shot`, `extract_answer`, the `llm.answer` whitespace collapse, the `except Exception`
that turns any failure into "Incorrect") and `evaluation/evaluate.py::check_correctness`. The pinned
`test_data.csv` (HF `nsk7153/MedCalc-Bench-Verified` @ 58fc3de) is byte-identical to the repository's
`datasets/test_data.csv`; all 1,100 rows are cases, the headline is upstream's "overall" (the plain mean of
Correct over all rows) and `summary` reports the per-Category means upstream also prints.

The licence is share-alike, so the zero-shot prompt is not copied here: `run.py` is fetched at ingest (pinned by
SHA-256) and `zero_shot`'s two templates are read from its syntax tree, never executed. Scoring is a
re-implementation of upstream's behaviour, verified against upstream's own functions run on the pinned data and
on adversarial probes (`tests/fixtures/upstream_fidelity/medcalc.jsonl`):

- the reply's whitespace runs become one space; the answer is the last `[Aa]nswer":\\s*(.*?)\\}` capture, stripped
  of whitespace and `"`; no capture or a template placeholder is "Not Found";
- calculators 13/68 (dates) read a leading M/D/YYYY and compare calendar dates; 69 (gestational age) reads
  `(weeks, days)` and fails outright when the raw answer has no such pair; integer calculators take "N out of",
  else the length of a comma list, else the last number, and compare `round(value)` with the gold; decimal
  calculators evaluate a `str(...)` expression after upstream's text substitutions, else take the number before
  `mL/min/1.73`, else the last percentage / 100, else the last number, and require Lower <= value <= Upper;
- upstream's patterns are matched by linear scans with the same leftmost/greedy results (several of its regexes
  backtrack quadratically on long digit or space runs), and upstream's two `eval` calls are replaced by a
  restricted interpreter with upstream's namespaces: what the interpreter will not execute raises
  `ScoringError` (unmeasured), never a verdict.
"""

from __future__ import annotations

import ast
import builtins
import csv
import dataclasses
import json
import math
import operator
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .. import declarative, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import FunctionSolver, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "58fc3de568bfc53a68f32327e58f60dc6eaa17f8"
UPSTREAM_REPO = "nikhilk7153/MedCalc-Bench-Verified"
UPSTREAM_COMMIT = "801592132bfd833f049b517a4e013e00a5fc40fa"
DATA_FILE = "test_data.csv"
RUN_FILE = "run.py"

SOURCES = (
    Source(
        file=DATA_FILE,
        url=f"https://huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified/resolve/{COMMIT}/test_data.csv",
        sha256="9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d",
    ),
    Source(
        file=RUN_FILE,
        url=f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/evaluation/run.py",
        sha256="edc1725bceb993340a0ff7474173530e3988b356590d3fb8c97f04d83eedc9ac",
    ),
)

# Upstream dispatches on the calculator id, not on the CSV's "Output Type" (they disagree on 40 rows).
DATE_IDS = frozenset({13, 68})
WEEKS_DAYS_IDS = frozenset({69})
INTEGER_IDS = frozenset({4, 15, 16, 17, 18, 20, 21, 25, 27, 28, 29, 32, 33, 36, 43, 45, 48, 51, 69})
DECIMAL_IDS = frozenset(
    {2, 3, 5, 6, 7, 8, 9, 10, 11, 19, 22, 23, 24, 26, 30, 31, 38, 39, 40, 44, 46, 49, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67}
)
_PLACEHOLDERS = ("str(short_and_direct_answer_of_the_question)", "str(value which is the answer to the question)", "X.XX")
# `str.replace` chain upstream applies to a `str(...)` expression before evaluating it.
_SUBSTITUTIONS = (
    ("^", "**"),
    ("is odd", "% 2 == 1"),
    ("is even", "% 2 == 0"),
    ("sqrt", "math.sqrt"),
    (".math", ""),
    ("weight", ""),
    ("height", ""),
    ("mg/dl", ""),
    ("g/dl", ""),
    ("mmol/L", ""),
    ("kg", ""),
    ("g", ""),
    ("mEq/L", ""),
)

# Rows in `dev` before the date calculators were admitted; the 60 date rows are placed by hash.
_DEV_ROWS = frozenset(
    {
        8, 32, 35, 61, 67, 82, 94, 98, 101, 104, 108, 124, 139, 145, 146, 152, 153, 163, 170, 172, 173, 195, 202, 210,
        232, 236, 252, 262, 269, 274, 301, 302, 313, 338, 343, 344, 360, 390, 391, 410, 421, 424, 431, 438, 441, 457,
        464, 465, 470, 476, 485, 491, 497, 507, 513, 537, 539, 558, 580, 606, 610, 615, 625, 675, 695, 715, 735, 744,
        745, 751, 756, 767, 785, 789, 795, 807, 816, 824, 841, 850, 852, 853, 860, 865, 872, 895, 915, 935, 955, 975,
        1015, 1035, 1055,
    }
)


# -- the zero-shot prompt, read from the fetched run.py ---------------------------------------------------------


def zero_shot_template(run_py: Path) -> tuple[str, tuple[tuple[str, str], ...]]:
    """`run.py::zero_shot`'s system message and its user f-string as ("text", s) / ("field", "note"|"question") parts."""
    tree = ast.parse(run_py.read_text(encoding="utf-8"))
    func = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "zero_shot"), None)
    if func is None:
        raise ValueError(f"{run_py}: no zero_shot function")
    found: dict[str, ast.expr] = {}
    for stmt in func.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            found[stmt.targets[0].id] = stmt.value
    system, user = found.get("system_msg"), found.get("user_temp")
    if not (isinstance(system, ast.Constant) and isinstance(system.value, str) and isinstance(user, ast.JoinedStr)):
        raise ValueError(f"{run_py}: zero_shot no longer builds a constant system_msg and an f-string user_temp")
    parts: list[tuple[str, str]] = []
    for value in user.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            parts.append(("text", value.value))
        elif (
            isinstance(value, ast.FormattedValue)
            and isinstance(value.value, ast.Name)
            and value.value.id in ("note", "question")
            and value.conversion == -1
            and value.format_spec is None
        ):
            parts.append(("field", value.value.id))
        else:
            raise ValueError(f"{run_py}: unexpected placeholder in zero_shot's user_temp")
    if sorted(name for kind, name in parts if kind == "field") != ["note", "question"]:
        raise ValueError(f"{run_py}: zero_shot's user_temp must interpolate note and question once each")
    return system.value, tuple(parts)


def render_prompt(system: str, user_parts: Sequence[tuple[str, str]], *, note: str, question: str) -> str:
    """Upstream's system turn, a blank line, then its user turn (GENERATE solvers receive one prompt)."""
    fields = {"note": note, "question": question}
    return system + "\n\n" + "".join(fields[value] if kind == "field" else value for kind, value in user_parts)


# -- linear scans with the results of upstream's patterns ---------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_LEADING_DATE = re.compile(r"^(0?[1-9]|1[0-2])\/(0?[1-9]|[12][0-9]|3[01])\/(\d{4})")
_QUOTES = "\"'"


def answer_field(text: str) -> str:
    """`extract_answer`'s answer: the last `[Aa]nswer":\\s*(.*?)\\}` capture (whitespace already collapsed)."""
    last: str | None = None
    start = 0  # where findall may begin its next match
    while True:
        i = text.find('nswer":', start + 1)
        if i < 0:
            break
        if text[i - 1] not in "Aa":
            start = i
            continue
        j = i + 7
        while j < len(text) and text[j].isspace():
            j += 1
        k = text.find("}", j)
        if k < 0:  # no later candidate can reach a "}" either
            break
        last, start = text[j:k], k + 1
    if last is None:
        return "Not Found"
    value = last.strip().strip('"')
    return "Not Found" if value in _PLACEHOLDERS else value


def _runs(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _DIGITS.finditer(text)]


def _number(text: str, start: int, end: int, floor: int) -> tuple[int, int]:
    """Span of `-?\\d+(\\.\\d+)?` whose digits begin at the run [start, end); the sign only if at or after `floor`."""
    lead = start - 1 if start - 1 >= floor and text[start - 1] == "-" else start
    if end + 1 < len(text) and text[end] == "." and text[end + 1].isdecimal():
        end = _DIGITS.match(text, end + 1).end()  # type: ignore[union-attr]
    return lead, end


def _out_of(text: str) -> str | None:
    """`re.search(r"(\\d+) out of", text).group(1)`."""
    for start, end in _runs(text):
        if text.startswith(" out of", end):
            return text[start:end]
    return None


def _comma_list_length(text: str) -> int | None:
    """`len(re.search(r"-?\\d+(, ?-?\\d+)+", text).group(0).split(","))`."""
    for _, end in _runs(text):
        items = 1
        while end < len(text) and text[end] == ",":
            j = end + 1
            if j < len(text) and text[j] == " ":
                j += 1
            if j < len(text) and text[j] == "-":
                j += 1
            if j < len(text) and text[j].isdecimal():
                end = _DIGITS.match(text, j).end()  # type: ignore[union-attr]
                items += 1
            else:
                break
        if items > 1:
            return items
    return None


def _numbers_before(text: str, accept: Callable[[int], bool], *, first: bool) -> str | None:
    """First (`re.search`) or last (`re.findall`) `(-?\\d+(\\.\\d+)?)` followed by what `accept(end)` allows.

    A match must take the whole digit run and the whole fraction (what follows a shorter one is a digit), so each
    run is tried once, in order; a run swallowed by an earlier match is skipped."""
    found: str | None = None
    pos = 0
    for start, end in _runs(text):
        if start < pos:
            continue
        lead, stop = _number(text, start, end, pos)
        if accept(stop):
            found = text[lead:stop]
            if first:
                return found
            pos = stop
    return found


def _last_number(text: str) -> str | None:
    """`re.findall(r"(-?\\d+(\\.\\d+)?)", text)[-1][0]`."""
    return _numbers_before(text, lambda _end: True, first=False)


def _percent(text: str) -> str | None:
    """`re.findall(r"(-?\\d+(\\.\\d+)?)\\%", text)[-1][0]`."""
    return _numbers_before(text, lambda end: text.startswith("%", end), first=False)


def _egfr(text: str) -> str | None:
    """`re.search(r"(-?\\d+(\\.\\d+)?)\\s*mL/min/1.73", text).group(1)`."""

    def accept(end: int) -> bool:
        while end < len(text) and text[end].isspace():
            end += 1
        return text.startswith("mL/min/1", end) and end + 11 <= len(text) and text[end + 8] != "\n" and text.startswith("73", end + 9)

    return _numbers_before(text, accept, first=True)


def _str_call(text: str) -> str | None:
    """`re.search(r"str\\((.*)\\)", text).group(1)` for text without newlines."""
    start = text.find("str(")
    if start < 0:
        return None
    stop = text.rfind(")")
    return text[start + 4 : stop] if stop >= start + 4 else None


def _weeks_days_gap(gap: str) -> bool:
    """Whether `gap` fully matches `\\s*(weeks?)?["']?,?\\s*["']?` (each part optional, in order)."""
    i, n = 0, len(gap)
    while i < n and gap[i].isspace():
        i += 1
    if gap.startswith("weeks", i):
        i += 5
    elif gap.startswith("week", i):
        i += 4
    if i < n and gap[i] in _QUOTES:
        i += 1
    if i < n and gap[i] == ",":
        i += 1
    while i < n and gap[i].isspace():
        i += 1
    if i < n and gap[i] in _QUOTES:
        i += 1
    return i == n


def weeks_days(text: str) -> tuple[str, str] | None:
    """Groups 1 and 3 of upstream's `\\(?["']?(\\d+)\\s*(weeks?)?["']?,?\\s*["']?(\\d+)\\s*(days?)?["']?\\s*\\)?` search.

    The leftmost match starts at the first digit run that is either followed (through an allowed gap) by another
    run, giving (run, next run), or is two or more digits long, giving (run minus its last digit, last digit)."""
    runs = _runs(text)
    for idx, (start, end) in enumerate(runs):
        if idx + 1 < len(runs) and _weeks_days_gap(text[end : runs[idx + 1][0]]):
            nxt = runs[idx + 1]
            return text[start:end], text[nxt[0] : nxt[1]]
        if end - start >= 2:
            return text[start : end - 1], text[end - 1 : end]
    return None


# -- upstream's eval, restricted ---------------------------------------------------------------------------------


class _Unsupported(Exception):
    """The reply needs Python behaviour this grader will not execute, so upstream's verdict is unknown."""


_MAX_BITS = 1 << 17
_MAX_ITEMS = 1 << 20
_MAX_DEPTH = 400
_MAX_COMBINATORIAL = 10_000

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
    ast.MatMult: operator.matmul,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}
_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_SEQUENCES = (str, bytes, list, tuple)

# numpy names upstream (numpy 1.26.4) resolves and this grader evaluates; 1.26-only aliases map to their targets.
_NUMPY_NAMES = (
    "abs", "absolute", "add", "all", "amax", "amin", "any", "arccos", "arccosh", "arcsin", "arcsinh", "arctan",
    "arctan2", "arctanh", "around", "array", "average", "cbrt", "ceil", "clip", "cos", "cosh", "cumprod", "cumsum",
    "deg2rad", "degrees", "divide", "e", "euler_gamma", "exp", "exp2", "expm1", "fabs", "float16", "float32",
    "float64", "float_power", "floor", "floor_divide", "fmax", "fmin", "fmod", "hypot", "inf", "int16", "int32",
    "int64", "int8", "int_", "isfinite", "isinf", "isnan", "log", "log10", "log1p", "log2", "max", "maximum",
    "mean", "median", "min", "minimum", "mod", "multiply", "nan", "negative", "pi", "positive", "power", "prod",
    "rad2deg", "radians", "reciprocal", "remainder", "rint", "round", "sign", "sin", "sinh", "sort", "sqrt",
    "square", "std", "subtract", "sum", "tan", "tanh", "true_divide", "trunc", "var",
)
_NUMPY: dict[str, Any] = {name: getattr(np, name) for name in _NUMPY_NAMES}
_NUMPY.update(
    {
        "float_": np.float64,
        "complex_": np.complex128,
        "NaN": np.nan,
        "NAN": np.nan,
        "Inf": np.inf,
        "Infinity": np.inf,
        "infty": np.inf,
        "PINF": np.inf,
        "NINF": -np.inf,
        "PZERO": 0.0,
        "NZERO": -0.0,
        "round_": np.round,
        "product": np.prod,
        "cumproduct": np.cumprod,
        "alltrue": np.all,
        "sometrue": np.any,
    }
)
_MATH: dict[str, Any] = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
_LIBRARY_CALLABLES = frozenset(id(v) for v in (*_NUMPY.values(), *_MATH.values()) if callable(v))


def _too_large(value: Any) -> Any:
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > _MAX_BITS:
        raise _Unsupported("integer result beyond the evaluation bound")
    if isinstance(value, (*_SEQUENCES, set, frozenset, dict)) and len(value) > _MAX_ITEMS:
        raise _Unsupported("sequence result beyond the evaluation bound")
    if isinstance(value, np.ndarray) and value.size > _MAX_ITEMS:
        raise _Unsupported("array result beyond the evaluation bound")
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _argument(args: Sequence[Any], kwargs: Mapping[str, Any], index: int, name: str) -> Any:
    return args[index] if len(args) > index else kwargs.get(name)


def _guard_pow(args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    base, exp, mod = (_argument(args, kwargs, i, name) for i, name in enumerate(("base", "exp", "mod")))
    if not (_is_int(base) and _is_int(exp)) or exp <= 0:
        return
    if mod is None:
        if abs(base) > 1 and exp * base.bit_length() > _MAX_BITS:
            raise _Unsupported("power beyond the evaluation bound")
    elif _is_int(mod) and exp.bit_length() * max(mod.bit_length(), 1) > (1 << 22):
        raise _Unsupported("modular power beyond the evaluation bound")


def _guard_round(args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    number, digits = _argument(args, kwargs, 0, "number"), _argument(args, kwargs, 1, "ndigits")
    if _is_int(number) and _is_int(digits) and digits < -_MAX_COMBINATORIAL:
        raise _Unsupported("rounding beyond the evaluation bound")


def _guard_combinatorial(args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    if any(_is_int(a) and a > _MAX_COMBINATORIAL for a in (*args, *kwargs.values())):
        raise _Unsupported("combinatorial function beyond the evaluation bound")


_GUARDS: dict[int, Callable[[Sequence[Any], Mapping[str, Any]], None]] = {
    id(pow): _guard_pow,
    id(round): _guard_round,
    id(math.factorial): _guard_combinatorial,
    id(math.comb): _guard_combinatorial,
    id(math.perm): _guard_combinatorial,
}


def _binary(op: ast.operator, left: Any, right: Any) -> Any:
    func = _BINARY.get(type(op))
    if func is None:
        raise _Unsupported(f"operator {type(op).__name__}")
    if isinstance(op, ast.Pow):
        _guard_pow((left, right), {})
    elif isinstance(op, ast.LShift) and _is_int(left) and _is_int(right) and left and right > _MAX_BITS:
        raise _Unsupported("shift beyond the evaluation bound")
    elif isinstance(op, ast.Mult):
        for seq, times in ((left, right), (right, left)):
            if isinstance(seq, _SEQUENCES) and _is_int(times) and len(seq) * times > _MAX_ITEMS:
                raise _Unsupported("repetition beyond the evaluation bound")
    elif isinstance(op, ast.Mod) and isinstance(left, (str, bytes)):
        raise _Unsupported("printf-style formatting")
    return _too_large(func(left, right))


class _Evaluator:
    """Evaluates one expression as `eval` would in `names`, refusing (`_Unsupported`) what it will not run.

    `names` maps a name to its value; `refused` names exist upstream but are not evaluated here."""

    def __init__(self, names: Mapping[str, Any], refused: frozenset[str]) -> None:
        self.names = names
        self.refused = refused
        self.callables = {id(v) for v in names.values() if callable(v)} | _LIBRARY_CALLABLES

    def __call__(self, source: str) -> Any:
        text = source.lstrip(" \t")  # builtin eval() strips leading spaces and tabs; compile() would not
        compile(text, "<answer>", "eval")  # the syntax and compile-time errors upstream's eval raises
        tree = ast.parse(text, mode="eval")
        with np.errstate(all="ignore"):
            return self._eval(tree.body, 0)

    def _eval(self, node: ast.expr, depth: int) -> Any:
        if depth > _MAX_DEPTH:
            raise _Unsupported("expression nested beyond the evaluation bound")
        depth += 1
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.names:
                return self.names[node.id]
            if node.id in self.refused:
                raise _Unsupported(f"name {node.id!r}")
            raise NameError(f"name {node.id!r} is not defined")
        if isinstance(node, ast.BinOp):
            spine: list[ast.BinOp] = []
            while isinstance(node, ast.BinOp):
                spine.append(node)
                node = node.left
            value = self._eval(node, depth)
            for link in reversed(spine):
                value = _binary(link.op, value, self._eval(link.right, depth))
            return value
        if isinstance(node, ast.UnaryOp):
            return _too_large(_UNARY[type(node.op)](self._eval(node.operand, depth)))
        if isinstance(node, ast.BoolOp):
            value = None
            for item in node.values:
                value = self._eval(item, depth)
                if isinstance(node.op, ast.And) != bool(value):
                    return value
            return value
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, depth)
            result: Any = True
            for position, (op, comparator) in enumerate(zip(node.ops, node.comparators, strict=True)):
                func = _COMPARE.get(type(op))
                if func is None:
                    raise _Unsupported(f"comparison {type(op).__name__}")
                right = self._eval(comparator, depth)
                result = func(left, right)
                if position + 1 < len(node.ops) and not result:  # only links of a chain are truth-tested
                    return result
                left = right
            return result
        if isinstance(node, ast.IfExp):
            return self._eval(node.body if self._eval(node.test, depth) else node.orelse, depth)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            if any(isinstance(item, ast.Starred) for item in node.elts):
                raise _Unsupported("unpacking")
            items = [self._eval(item, depth) for item in node.elts]
            return tuple(items) if isinstance(node, ast.Tuple) else items if isinstance(node, ast.List) else set(items)
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise _Unsupported("unpacking")
            return {self._eval(k, depth): self._eval(v, depth) for k, v in zip(node.keys, node.values, strict=True)}  # type: ignore[arg-type]
        if isinstance(node, ast.Subscript):
            value = self._eval(node.value, depth)
            index = node.slice
            if isinstance(index, ast.Slice):
                parts = [None if p is None else self._eval(p, depth) for p in (index.lower, index.upper, index.step)]
                return value[slice(*parts)]
            return value[self._eval(index, depth)]
        if isinstance(node, ast.Attribute):
            owner = self._eval(node.value, depth)
            if node.attr.startswith("_"):
                raise _Unsupported(f"attribute {node.attr!r}")
            if owner is math:
                return getattr(math, node.attr)
            if owner is np:
                if node.attr in _NUMPY:
                    return _NUMPY[node.attr]
                if hasattr(np, node.attr):
                    raise _Unsupported(f"numpy attribute {node.attr!r}")
                raise AttributeError(f"module 'numpy' has no attribute {node.attr!r}")
            raise _Unsupported(f"attribute {node.attr!r} of a value")
        if isinstance(node, ast.Call):
            func = self._eval(node.func, depth)
            if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                raise _Unsupported("argument unpacking")
            args = [self._eval(a, depth) for a in node.args]
            kwargs = {k.arg: self._eval(k.value, depth) for k in node.keywords}
            if not callable(func):
                raise TypeError(f"'{type(func).__name__}' object is not callable")
            if id(func) not in self.callables:
                raise _Unsupported("call of an object outside upstream's namespace")
            if any(callable(v) for v in (*args, *kwargs.values())):
                raise _Unsupported("callable passed as an argument")
            guard = _GUARDS.get(id(func))
            if guard is not None:
                guard(args, kwargs)
            return _too_large(func(*args, **kwargs))  # type: ignore[arg-type]
        raise _Unsupported(f"{type(node).__name__} expression")


# extract_answer: eval(expression, {"__builtins__": None}, {...}); plain eval() of a number elsewhere in run.py.
_EXPRESSION = _Evaluator(
    {"__builtins__": None, "min": min, "pow": pow, "round": round, "abs": abs, "int": int, "float": float, "math": math, "np": np, "numpy": np},
    frozenset(),
)
_NUMBER = _EXPRESSION

_SAFE_BUILTINS: dict[str, Any] = {
    f.__name__: f for f in (abs, all, any, bool, complex, divmod, float, int, len, list, max, min, pow, round, sorted, str, sum, tuple)
}
_SAFE_BUILTINS.update({"True": True, "False": False, "None": None})
_EVALUATE_GLOBALS = frozenset(
    {"re", "os", "argparse", "pd", "datetime", "check_correctness", "__name__", "__doc__", "__package__", "__loader__"}
    | {"__spec__", "__file__", "__cached__", "__builtins__"}
    | set(dir(builtins))
)
_CATEGORIES = ["lab test", "physical", "date", "dosage", "risk", "severity", "diagnosis"]


def _check_eval(source: str, locals_: Mapping[str, Any]) -> Any:
    """`eval(source)` inside evaluate.py's check_correctness: its locals, evaluate.py's globals and the builtins."""
    names = {**_SAFE_BUILTINS, "np": np, "categories": list(_CATEGORIES), **locals_}
    return _Evaluator(names, _EVALUATE_GLOBALS)(source)


def output_kind(calculator_id: int) -> str | None:
    for kind, ids in (("date", DATE_IDS), ("weeks_days", WEEKS_DAYS_IDS), ("integer", INTEGER_IDS), ("decimal", DECIMAL_IDS)):
        if calculator_id in ids:
            return kind
    return None


def extract_answer(text: str, calculator_id: int) -> str:
    """`run.py::extract_answer(...)[0]` on a reply whose whitespace runs are already single spaces."""
    field = answer_field(text)
    kind = output_kind(calculator_id)
    if kind == "date":
        match = _LEADING_DATE.search(field)
        return f"{int(match.group(1)):02}/{int(match.group(2)):02}/{match.group(3)}" if match else "N/A"
    if kind == "weeks_days":
        if weeks_days(field) is None:
            raise ValueError("upstream reads the groups of a failed match")
        pair = weeks_days(field.replace("[", "(").replace("]", ")").replace("'", "").replace('"', ""))
        return f"({pair[0]}, {pair[1]})" if pair else "N/A"
    if kind == "integer":
        if (count := _out_of(field)) is not None:
            return count
        if (items := _comma_list_length(field)) is not None:
            return str(items)
        return _last_number(field) or "N/A"
    if kind == "decimal":
        expression = _str_call(field)
        value: Any
        if expression is not None:
            for old, new in _SUBSTITUTIONS:
                expression = expression.replace(old, new)
            expression = expression.split("#")[0]
            opened, closed = expression.count("("), expression.count(")")
            expression = expression + ")" * (opened - closed) if opened > closed else "(" * (closed - opened) + expression
            try:
                value = _EXPRESSION(expression)
            except _Unsupported:
                raise
            except Exception:
                value = "N/A"
        elif (number := _egfr(field)) is not None:
            value = _NUMBER(number)
        elif (number := _percent(field)) is not None:
            value = _NUMBER(number) / 100
        elif (number := _last_number(field)) is not None:
            value = _NUMBER(number)
        else:
            value = "N/A"
        return str(value) if value != "N/A" else value
    raise ValueError(f"unknown calculator id {calculator_id}")


def check_correctness(answer: str, ground_truth: str, calculator_id: int, upper_limit: str, lower_limit: str) -> bool:
    """`evaluate.py::check_correctness` (raises where upstream raises; callers map that to Incorrect)."""
    kind = output_kind(calculator_id)
    local = {"answer": answer, "ground_truth": ground_truth, "calid": calculator_id, "upper_limit": upper_limit, "lower_limit": lower_limit}
    if kind == "date":
        return datetime.strptime(answer, "%m/%d/%Y").date() == datetime.strptime(ground_truth, "%m/%d/%Y").date()
    if kind == "weeks_days":
        gold, got = weeks_days(ground_truth), weeks_days(answer)
        if gold is None:
            raise ValueError("upstream reads the groups of a failed match")
        if got is None:
            return False
        return bool(_check_eval(f"({got[0]}, {got[1]})", local) == _check_eval(f"({gold[0]}, {gold[1]})", local))
    if kind == "integer":
        value = round(_check_eval(answer, local))
        return bool(value == _check_eval(ground_truth, {**local, "answer": value}))
    if kind == "decimal":
        value = _check_eval(answer, local)
        local["answer"] = value
        return bool(value >= _check_eval(lower_limit, local) and value <= _check_eval(upper_limit, local))
    raise ValueError(f"Unknown calculator ID: {calculator_id}")


def is_correct(response: str, calculator_id: int, ground_truth: str, lower_limit: str, upper_limit: str) -> bool:
    """Upstream's verdict on one raw model reply: `llm.answer`'s collapse, extract_answer, check_correctness.

    Raises `_Unsupported` when the verdict depends on Python behaviour the restricted evaluator will not run."""
    text = _WHITESPACE.sub(" ", response)
    try:
        return check_correctness(extract_answer(text, calculator_id), ground_truth, calculator_id, upper_limit, lower_limit)
    except _Unsupported:
        raise
    except Exception:  # run.py records any exception as "Incorrect"
        return False


# -- benchmark --------------------------------------------------------------------------------------------------


def read(raw: Path) -> Iterator[declarative.QAItem]:
    system, user_parts = zero_shot_template(raw / RUN_FILE)
    csv.field_size_limit(1 << 30)
    with open(raw / DATA_FILE, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        calculator_id = int(row["Calculator ID"])
        if output_kind(calculator_id) is None:
            raise ValueError(f"row {row['Row Number']}: calculator {calculator_id} is not in upstream's id lists")
        number = int(row["Row Number"])
        split = "dev" if number in _DEV_ROWS else "heldout" if row["Output Type"] != "date" else ""
        yield declarative.QAItem(
            id=f"note-{row['Row Number']}",
            prompt=render_prompt(system, user_parts, note=row["Patient Note"], question=row["Question"]),
            answer={
                "calculator_id": calculator_id,
                "ground_truth": row["Ground Truth Answer"],
                "lower_limit": row["Lower Limit"],
                "upper_limit": row["Upper Limit"],
            },
            group=row["Note ID"],
            split=split,
            band=row["Calculator Name"],
            data={"calculator": row["Calculator Name"], "calculator_id": calculator_id, "category": row["Category"]},
        )


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    try:
        key = (int(answer["calculator_id"]), str(answer["ground_truth"]), str(answer["lower_limit"]), str(answer["upper_limit"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ScoringError(f"medcalc {case.id}: malformed key ({exc})") from None
    try:
        verdict = is_correct(_response_text(output), *key)
    except _Unsupported as exc:
        raise ScoringError(f"medcalc {case.id}: cannot reproduce upstream's eval of this answer ({exc})") from None
    return {"correct": float(verdict)}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    def _solve(case: Case, _root: Path) -> SolveResult:
        gold = str(answers[case.id]["ground_truth"])
        return SolveResult(output={"text": json.dumps({"step_by_step_thinking": "", "answer": gold})})

    return FunctionSolver(name="medcalc-gold", generate_fn=_solve)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Per-Category accuracy, as upstream's table_stats reports beside "overall" (the headline mean)."""
    by_category: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        if metrics is None or "correct" not in metrics:
            continue
        by_category[str(case.payload.get("data", {}).get("category", "other"))].append(float(metrics["correct"]))
    return {f"accuracy_{cat.replace(' ', '_')}": sum(v) / len(v) for cat, v in sorted(by_category.items())}


SCORER_NOTE = (
    "Reproduces MedCalc-Bench-Verified run.py (zero_shot prompt, llm.answer whitespace collapse, extract_answer, any "
    "exception = Incorrect) and evaluate.py::check_correctness on all 1,100 test rows; headline = upstream's overall "
    "mean, per-Category means in the summary. Departures: the system message is the first paragraph of the single "
    "prompt (GENERATE has no system turn); only zero_shot is offered (not direct_answer or one_shot); upstream's "
    "decoding settings are not imposed. Upstream's two eval() calls run in a restricted interpreter with upstream's "
    "names (including the reply-reachable check_correctness locals such as upper_limit, which upstream lets a reply "
    "name): a reply needing anything it will not execute (dunder or non-numpy/math attributes, builtins outside a "
    "numeric whitelist, numpy names outside a whitelist, comprehensions, lambdas, callables as arguments, `is`, "
    "%-formatting, ints over 2^17 bits, sequences over 2^20 items, nesting over 200) is a ScoringError, not a verdict; "
    "numpy expressions use the installed numpy (upstream pins 1.26.4; its removed aliases are mapped)."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "medcalc",
        read,
        grader=grade,
        metric="correct",
        area="Living systems and medicine",
        mission=(
            "Compute the requested score, value or date from the patient note and output the JSON dict "
            '{"step_by_step_thinking": ..., "answer": ...} the task asks for.'
        ),
        sources=SOURCES,
        licence="CC BY-SA 4.0",
        heldout=0.9,
        summary=summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        gold_solver=gold_solver,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="evaluation/evaluate.py::check_correctness",
        ),
    ),
    scorer_note=SCORER_NOTE,
    # Expressions in replies are evaluated with this interpreter's numpy and int/compile limits.
    grading_revision=f"python{sys.version_info[0]}.{sys.version_info[1]};numpy=={np.__version__}",
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "DATA_FILE",
    "RUN_FILE",
    "SOURCES",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "answer_field",
    "check_correctness",
    "extract_answer",
    "grade",
    "is_correct",
    "read",
    "render_prompt",
    "weeks_days",
    "zero_shot_template",
]
