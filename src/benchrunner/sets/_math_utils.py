"""Upstream math answer scorers, transcribed verbatim, and a time-bounded process that runs the sympy ones.

Each benchmark in this family reproduces the evaluator its published numbers were produced with:

- `math500` grades with OpenAI PRM800K `grading/grader.py::grade_answer` (MIT, openai/prm800k @ `PRM800K_COMMIT`,
  files `prm800k/grading/grader.py` and `prm800k/grading/math_normalize.py`), transcribed below as `prm800k_*`.
- `aime_2024` / `aime_2025` grade with lm-evaluation-harness `lm_eval/tasks/aime/utils.py::process_results`
  (MIT, EleutherAI/lm-evaluation-harness @ `LM_EVAL_COMMIT`), transcribed below as `lm_eval_aime_*`.
- `olympiadbench` grades with OlympiadBench `inference/judge.py::extract_answer` and
  `inference/code/math_judger.py::MathJudger.judge` (MIT, OpenBMB/OlympiadBench @ `OLYMPIADBENCH_COMMIT`),
  transcribed below as `olympiad_*` / `_MathJudger`.

Upstream quirks are kept (each is marked `quirk:`); names follow upstream so a reviewer can diff line by line.

PRM800K and MathJudger call sympy, which can run for hours or exhaust memory on some inputs (upstream's own
comment: "sympy might hang"). Those two scorers therefore run in a separate worker process with no host
secrets in its environment, a memory cap and a per-call deadline (`call_upstream`). A call that exceeds the
deadline or the memory cap has no verdict, since the bound is ours and not upstream's. Like any exception escaping
the upstream function, it is a grader failure (`ScoringError`, unmeasured).
"""

# Verbatim transcriptions keep upstream's control flow so they diff line by line against the pinned files.
# ruff: noqa: B005, RUF005, RUF046, SIM102, SIM103, SIM108, SIM110, SIM114, UP032

from __future__ import annotations

import atexit
import functools
import json
import math
import os
import re
import select
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..dataset import Case
from ..types import FunctionSolver, Misconfigured, ScoringError, Solver, SolveResult
from ._scorer_deps import scorer_module

PRM800K_COMMIT = "7ecc794703b2877f63226f2477a49b34f9b25163"
LM_EVAL_COMMIT = "9da15d3c8b63e9558c30623c84eded26d27d6fb2"
OLYMPIADBENCH_COMMIT = "ba5b26a7e2849940b598a9159c1190daa2b9175f"


def output_text(output: Any) -> str:
    """Raw response text of a `GENERATE` solver output (`{"text": ...}`), `""` when absent."""
    if output is None:
        return ""
    if isinstance(output, Mapping):
        if "text" in output:
            return "" if output["text"] is None else str(output["text"])
        if "output" in output:
            return "" if output["output"] is None else str(output["output"])
        return ""
    return str(output)


def scorer_versions(*names: str) -> str:
    """Installed versions of the libraries an upstream scorer runs on, for `Benchmark.grading_revision`."""
    from importlib import metadata

    parts = []
    for name in names:
        try:
            parts.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            parts.append(f"{name}==missing")
    return ";".join(parts)


# -- openai/prm800k grading (MATH-500) ---------------------------------------------------
# Transcribed from prm800k/grading/math_normalize.py and prm800k/grading/grader.py at PRM800K_COMMIT
# (MIT License, Copyright (c) 2023 OpenAI). String literals keep upstream's runtime values: upstream writes
# several regexes without the raw prefix (e.g. "\^[0-9]+\^"), whose value is the raw string used here.


def prm800k_normalize_answer(answer: str | None) -> str | None:
    """`math_normalize.normalize_answer`."""
    if answer is None:
        return None
    answer = answer.strip()
    try:
        # Remove enclosing `\text{}`.
        m = re.search(r"^\\text\{(?P<text>.+?)\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return prm800k_strip_string(answer)
    except:  # noqa: E722  (upstream: bare except)
        return answer


def _prm_fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except:  # noqa: E722
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def _prm_fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a_int = int(a)
        b_int = int(b)
        assert string == "{}/{}".format(a_int, b_int)
        new_string = "\\frac{" + str(a_int) + "}{" + str(b_int) + "}"
        return new_string
    except:  # noqa: E722
        return string


def _prm_remove_right_units(string: str) -> str:
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def _prm_fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def prm800k_strip_string(string: str) -> str:
    """`math_normalize._strip_string` (Hendrycks MATH normalisation); PRM800K's ground truths are its output."""
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _prm_remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace(r"\%", "")  # quirk: same literal as the line above in upstream
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
    string = _prm_fix_sqrt(string)
    string = string.replace(" ", "")
    string = _prm_fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _prm_fix_a_slash_b(string)
    return string


# grader.py: "sympy might hang -- we don't care about trying to be lenient in these cases"
_PRM_BAD_SUBSTRINGS = ["^{", "^("]
_PRM_BAD_REGEXES = [r"\^[0-9]+\^", r"\^[0-9][0-9]+"]
_PRM_TUPLE_CHARS = "()[]"


def _prm_sympy_parse(expr: str) -> Any:
    sympy_parser = scorer_module("sympy.parsing.sympy_parser", benchmark="math500", package="sympy")
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(sympy_parser.standard_transformations + (sympy_parser.implicit_multiplication_application,)),
    )


def _prm_parse_latex(expr: str) -> str:
    latex2text = scorer_module("pylatexenc.latex2text", benchmark="math500", package="pylatexenc")
    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")  # Play nice with mixed numbers.
    expr = latex2text.LatexNodes2Text().latex_to_text(expr)
    expr = expr.replace("√", "sqrt")
    expr = expr.replace("π", "pi")
    expr = expr.replace("∞", "inf")
    expr = expr.replace("∪", "U")
    expr = expr.replace("·", "*")
    expr = expr.replace("×", "*")
    return expr.strip()


def _prm_is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _prm_is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except:  # noqa: E722
        return False


def _prm_is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


def _prm_str_is_int(x: str) -> bool:
    try:
        x = _prm_strip_properly_formatted_commas(x)
        value = float(x)
        return abs(value - int(round(value))) <= 1e-7
    except:  # noqa: E722
        return False


def _prm_str_to_int(x: str) -> int:
    x = x.replace(",", "")
    return int(float(x))  # quirk: goes through float, so integers above 2**53 lose digits


def _prm_inject_implicit_mixed_number(step: str) -> str:
    p1 = re.compile("([0-9]) +([0-9])")
    step = p1.sub("\\1+\\2", step)  ## implicit mults
    return step


def _prm_strip_properly_formatted_commas(expr: str) -> str:
    # We want to be careful because we don't want to strip tuple commas
    p1 = re.compile(r"(\d)(,)(\d\d\d)($|\D)")
    while True:
        next_expr = p1.sub("\\1\\3\\4", expr)
        if next_expr == expr:
            break
        expr = next_expr
    return next_expr


def _prm_normalize(expr: str | None) -> str | None:
    """`grader._normalize`."""
    if expr is None:
        return None
    m = re.search(r"^\\text\{(?P<text>.+?)\}$", expr)
    if m is not None:
        expr = m.group("text")
    expr = expr.replace("\\%", "%")
    expr = expr.replace("\\$", "$")
    expr = expr.replace("$", "")
    expr = expr.replace("%", "")
    expr = expr.replace(" or ", " , ")
    expr = expr.replace(" and ", " , ")
    expr = expr.replace("million", "*10^6")
    expr = expr.replace("billion", "*10^9")
    expr = expr.replace("trillion", "*10^12")
    for unit in [
        "degree",
        "cm",
        "centimeter",
        "meter",
        "mile",
        "second",
        "minute",
        "hour",
        "day",
        "week",
        "month",
        "year",
        "foot",
        "feet",
        "inch",
        "yard",
    ]:
        expr = re.sub(rf"{unit}(es)?(s)? *(\^[0-9]+)?", "", expr)
    expr = re.sub(r"\^ *\\circ", "", expr)
    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]
    expr = re.sub(r",\\! *", "", expr)
    if _prm_is_float(expr) and _prm_is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        try:
            expr = _prm_parse_latex(expr)
        except Misconfigured:
            raise
        except:  # noqa: E722
            pass
    # edge case with mixed numbers and negative signs
    expr = re.sub("- *", "-", expr)
    expr = _prm_inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "")
    # if we somehow still have latex braces here, just drop them
    expr = expr.replace("{", "")
    expr = expr.replace("}", "")
    # don't be case sensitive for text answers
    expr = expr.lower()
    if _prm_str_is_int(expr):
        expr = str(_prm_str_to_int(expr))
    return expr


def _prm_count_unknown_letters_in_expr(expr: str) -> int:
    expr = expr.replace("sqrt", "")
    expr = expr.replace("frac", "")
    letters_in_expr = set([x for x in expr if x.isalpha()])
    return len(letters_in_expr)


def _prm_should_allow_eval(expr: str) -> bool:
    # we don't want to try parsing unknown text or functions of more than two variables
    if _prm_count_unknown_letters_in_expr(expr) > 2:
        return False
    for bad_string in _PRM_BAD_SUBSTRINGS:
        if bad_string in expr:
            return False
    for bad_regex in _PRM_BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False
    return True


def _prm_are_equal_under_sympy(ground_truth_normalized: str, given_normalized: str) -> bool:
    sympy = scorer_module("sympy", benchmark="math500")
    are_equal = False
    try:
        expr = f"({ground_truth_normalized})-({given_normalized})"
        if _prm_should_allow_eval(expr):
            sympy_diff = _prm_sympy_parse(expr)
            simplified = sympy.simplify(sympy_diff)
            if simplified == 0:
                are_equal = True
    except Misconfigured:
        raise
    except:  # noqa: E722
        pass
    return are_equal


def _prm_split_tuple(expr: str) -> list[str]:
    """Split the elements in a tuple/interval, while handling well-formatted commas in large numbers."""
    expr = _prm_strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if (
        len(expr) > 2
        and expr[0] in _PRM_TUPLE_CHARS
        and expr[-1] in _PRM_TUPLE_CHARS
        and all([ch not in expr[1:-1] for ch in _PRM_TUPLE_CHARS])
    ):
        elems = [elem.strip() for elem in expr[1:-1].split(",")]
    else:
        elems = [expr]
    return elems


def prm800k_grade_answer(given_answer: str | None, ground_truth: str) -> bool:
    """`grader.grade_answer`: normalised string match, else elementwise sympy equality. Runs sympy: call via the worker."""
    if given_answer is None:
        return False
    ground_truth_normalized_mathd = prm800k_normalize_answer(ground_truth)
    given_answer_normalized_mathd = prm800k_normalize_answer(given_answer)
    # be at least as lenient as mathd
    if ground_truth_normalized_mathd == given_answer_normalized_mathd:
        return True
    ground_truth_normalized = _prm_normalize(ground_truth)
    given_normalized = _prm_normalize(given_answer)
    if ground_truth_normalized is None:
        return False
    if ground_truth_normalized == given_normalized:
        return True
    if len(given_normalized) == 0:  # type: ignore[arg-type]
        return False
    ground_truth_elems = _prm_split_tuple(ground_truth_normalized)
    given_elems = _prm_split_tuple(given_normalized)
    if len(ground_truth_elems) > 1 and (
        ground_truth_normalized[0] != given_normalized[0] or ground_truth_normalized[-1] != given_normalized[-1]
    ):
        is_correct = False
    elif len(ground_truth_elems) != len(given_elems):
        is_correct = False
    else:
        for ground_truth_elem, given_elem in zip(ground_truth_elems, given_elems, strict=False):
            if _prm_is_frac(ground_truth_elem) and _prm_is_frac(given_elem):
                # if fractions aren't reduced, then shouldn't be marked as correct
                # so, we don't want to allow sympy.simplify in this case
                is_correct = ground_truth_elem == given_elem
            elif _prm_str_is_int(ground_truth_elem) != _prm_str_is_int(given_elem):
                # if the ground truth answer is an integer, we require the given answer to be a strict match (no sympy.simplify)
                is_correct = False
            else:
                is_correct = _prm_are_equal_under_sympy(ground_truth_elem, given_elem)
            if not is_correct:
                break
    return is_correct


PRM800K_ANSWER_MARKER = "# Answer"


def prm800k_extract_answer(text: str) -> str | None:
    """The PRM800K solution format ends `...\\n\\n# Answer\\n\\n<answer>`; the graded answer is what follows the marker.

    PRM800K publishes no extraction code. This rule reproduces the released `answer` field from the
    released solution text on every sample checked (see tests/fixtures/upstream_fidelity/math500.jsonl).
    The generator emits one marker; with several, the last one is used. No marker: no answer (incorrect).
    """
    if PRM800K_ANSWER_MARKER not in text:
        return None
    return text.rsplit(PRM800K_ANSWER_MARKER, 1)[1].strip()


# -- EleutherAI lm-evaluation-harness `aime` task (AIME 2024 / 2025) -------------------------
# Transcribed from lm_eval/tasks/aime/utils.py at LM_EVAL_COMMIT (MIT License, Copyright (c) 2020 EleutherAI).
# This copy of the Hendrycks normalisation differs from PRM800K's: `fix_a_slash_b` catches only
# AssertionError, so `int()` failing on e.g. "a/2" escapes to `is_equiv`, which then compares raw strings.

LM_EVAL_AIME_UNTIL = ("Question:", "</s>", "<|im_end|>", "<|eot_id|>")
"""`generation_kwargs.until` of aime24.yaml / aime25.yaml: the response ends before the first of these."""


def lm_eval_apply_until(text: str, until: tuple[str, ...] = LM_EVAL_AIME_UNTIL) -> str:
    """lm-eval cuts a generation at each stop sequence in turn (`s = s.split(term)[0]`)."""
    for term in until:
        if len(term) > 0:
            text = text.split(term)[0]
    return text


def lm_eval_aime_process_results(response: str, target: str) -> int:
    """`process_results(doc, [response])["exact_match"]` with `target = str(doc["Answer"])`."""
    retval = 0
    # Try to extract answer from $...$ format first
    indices = [pos for pos, char in enumerate(response) if char == "$"]
    if len(indices) <= 1:
        answer = response
    else:
        answer = response[indices[0] + 1 : indices[-1]]
    # Extract from \\boxed{} if present
    boxed_answer = lm_eval_last_boxed_only_string(response)
    if boxed_answer is not None:
        try:
            boxed_content = lm_eval_remove_boxed(boxed_answer)
            if boxed_content is not None:
                answer = boxed_content
        except (AssertionError, IndexError):
            pass
    if lm_eval_is_equiv(answer, target):
        retval = 1
    return retval


def lm_eval_aime_grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """lm-eval `aime` per-item `exact_match`: stop-sequence cut, then `process_results` against `str(Answer)`."""
    response = lm_eval_apply_until(output_text(output))
    hit = float(lm_eval_aime_process_results(response, str(answer["answer"])))
    return {"score": hit, "exact": hit}


LM_EVAL_AIME_MISSION = (
    "Answer the question. The reply is scored as lm-evaluation-harness `aime` scores it: it is cut at the first "
    "`Question:`, `</s>`, `<|im_end|>` or `<|eot_id|>`; then the content of the last `\\boxed{}` (else the text "
    "between the first and last `$`, else the whole reply) must equal the integer answer after MATH string normalisation."
)
LM_EVAL_AIME_NOTE = (
    "Graded by a transcription of lm-evaluation-harness lm_eval/tasks/aime/utils.py::process_results (exact_match, "
    "zero-shot, prompt 'Question: <problem>\\nAnswer:'). Departures: upstream generates greedily with max_gen_toks "
    "32768 and also stops at the model's EOS token; BenchRunner cannot fix the solver's decoding, so only the four "
    "listed stop strings are applied to the reply. The mission describes the extraction rule, which upstream does not."
)


def lm_eval_is_equiv(str1: str | None, str2: str | None) -> bool:
    if str1 is None and str2 is None:
        return True
    if str1 is None or str2 is None:
        return False
    try:
        ss1 = lm_eval_strip_string(str1)
        ss2 = lm_eval_strip_string(str2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def lm_eval_remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]
    left = "\\boxed{"
    assert s[: len(left)] == left
    assert s[-1] == "}"
    return s[len(left) : -1]


def lm_eval_last_boxed_only_string(string: str) -> str | None:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]
    return retval


def _lm_fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def _lm_fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a_int = int(a)  # quirk: a ValueError here is not caught (only AssertionError is)
        b_int = int(b)
        assert string == "{}/{}".format(a_int, b_int)
        new_string = "\\frac{" + str(a_int) + "}{" + str(b_int) + "}"
        return new_string
    except AssertionError:
        return string


def _lm_remove_right_units(string: str) -> str:
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def _lm_fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def lm_eval_strip_string(string: str) -> str:
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _lm_remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace(r"\%", "")  # quirk: same literal as the line above in upstream
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
    string = _lm_fix_sqrt(string)
    string = string.replace(" ", "")
    string = _lm_fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _lm_fix_a_slash_b(string)
    return string


# -- OpenBMB/OlympiadBench automatic judging -------------------------------------------------
# Transcribed from inference/judge.py and inference/code/math_judger.py at OLYMPIADBENCH_COMMIT
# (MIT License, Copyright (c) OpenBMB). judge.py passes the MODEL answer as `expression1` (the position
# MathJudger's comments call ground truth); that ordering is kept, including the x100 / /100 percentage
# variants `numerical_equal` builds from `expression1`.

OLYMPIAD_UNAVAILABLE_OUTPUTS = ("<Inappropriate content in response>", "<No response>")


def olympiad_extract_answer(model_output: str) -> str:
    """`judge.extract_answer(is_chinese=False, model_output, is_deepseek=False)`."""
    matches = re.findall("So the final answer is (.*)", model_output)
    if matches:
        return matches[-1].strip()
    return model_output


def olympiad_output_available(raw_output: str) -> bool:
    """`calculate_accuracy.py` counts only outputs passing this filter; the rest are reported as missing."""
    return (
        len(raw_output) > 0
        and raw_output not in OLYMPIAD_UNAVAILABLE_OUTPUTS
        and ("code:" not in raw_output or "message:" not in raw_output)
    )


def olympiad_precision(error: str | None) -> float | list[float] | None:
    """The `precision` judge.py passes for a non-Tuple item (None = MathJudger's default 1e-8)."""
    if not error:
        return None
    if "," in error:
        return [float(p) if p else 1e-8 for p in error.split(",")]
    return float(error)


class _MathJudger:
    """`math_judger.MathJudger`, verbatim apart from lazy sympy imports."""

    def __init__(self) -> None:
        self.special_signal_map = {
            "\\left": "",
            "\\right": "",
            "∶": ":",
            "，": ",",
            "$": "",
            "\\approx": "=",
            "\\simeq": "=",
            "\\sim": "=",
            "^\\prime": "'",
            "^{\\prime}": "'",
            "^\\circ": "",
            "%": "",
        }
        self.sp = scorer_module("sympy", benchmark="olympiadbench")
        self.parse_latex = scorer_module("sympy.parsing.latex", benchmark="olympiadbench", package="sympy").parse_latex
        scorer_module("antlr4", benchmark="olympiadbench", package="antlr4-python3-runtime")
        self.pi = self.parse_latex("\\pi")
        self.precision: float = 1e-8

    def split_by_comma(self, expr: str) -> list[str]:
        in_bracket_num = 0
        splitted_expr = []
        start_idx = 0
        for i, char in enumerate(expr):
            if char == "(" or char == "[":
                in_bracket_num += 1
            elif char == ")" or char == "]":
                in_bracket_num -= 1
            elif char == "," and in_bracket_num == 0:
                splitted_expr.append(expr[start_idx:i].strip())
                start_idx = i + 1
        if start_idx < len(expr):
            splitted_expr.append(expr[start_idx:].strip())
        return splitted_expr

    def trans_plus_minus_sign(self, expr_list: list[str]) -> list[str]:
        new_expr_list = []
        for expr in expr_list:
            if "\\pm" in expr:
                new_expr_list.append(expr.replace("\\pm", "+"))
                new_expr_list.append(expr.replace("\\pm", "-"))
            else:
                new_expr_list.append(expr)
        return new_expr_list

    def judge(self, expression1: str, expression2: str, precision: Any = 1e-8) -> bool:
        precision = precision if type(precision) == list else [precision]  # noqa: E721
        try:
            expression1, expression2 = self.preprocess(expression1, expression2)
        except:  # noqa: E722
            return False
        if expression1 == expression2:
            return True
        expression1 = re.sub(r"[\u4e00-\u9fff]+", "", expression1)
        expression2 = re.sub(r"[\u4e00-\u9fff]+", "", expression2)
        expression1 = self.split_by_comma(expression1)
        expression2 = self.split_by_comma(expression2)
        temp_list1 = self.trans_plus_minus_sign(expression1)
        temp_list2 = self.trans_plus_minus_sign(expression2)
        if len(precision) <= 1:
            precision = precision * len(temp_list1)
        if len(temp_list1) != len(temp_list2):
            return False
        idx = -1
        while len(temp_list1) != 0:
            idx = (idx + 1) % len(temp_list1)
            item1 = temp_list1[idx]
            self.precision = precision[idx]  # quirk: IndexError escapes when `error` lists fewer entries than answers
            for item2 in temp_list2:
                if self.is_equal(item1, item2):
                    temp_list1.remove(item1)
                    temp_list2.remove(item2)
                    precision.remove(self.precision)
                    break
            else:
                return False
        return True

    def is_interval(self, epr: str) -> bool:
        return epr.startswith(("(", "[")) and epr.endswith((")", "]"))

    def sympy_sub_pi(self, expression_sympy: Any) -> Any:
        return expression_sympy.subs(self.pi, math.pi)

    def is_equal(self, expression1: str, expression2: str) -> bool:
        if expression1 == expression2 and expression1 != "" and expression2 != "":
            return True
        if self.is_interval(expression1) and self.is_interval(expression2):
            try:
                if self.interval_equal(expression1, expression2):
                    return True
            except:  # noqa: E722
                return False
        try:
            if self.numerical_equal(expression1, expression2):
                return True
        except:  # noqa: E722
            pass
        try:
            if self.expression_equal(expression1, expression2) and not ("=" in expression1 and "=" in expression2):
                return True
        except:  # noqa: E722
            pass
        try:
            if self.equation_equal(expression1, expression2):
                return True
        except:  # noqa: E722
            pass
        return False

    def numerical_equal(self, expression1: str, expression2: str, include_percentage: bool = True) -> bool:
        reference = float(expression1)
        prediction = float(expression2)
        if include_percentage:
            gt_result = [reference / 100, reference, reference * 100]
        else:
            gt_result = [reference]
        for item in gt_result:
            if abs(item - prediction) <= self.precision * 1.01:
                return True
        return False

    def expression_equal(self, exp1: str, exp2: str) -> bool:
        sp = self.sp

        def extract_expression(expression: str) -> str:
            if "=" in expression:
                expression = expression.split("=")[1]
            return expression.strip()

        exp1 = extract_expression(exp1)
        exp2 = extract_expression(exp2)
        expr1_sym = sp.sympify(self.parse_latex(exp1))
        expr2_sym = sp.sympify(self.parse_latex(exp2))
        if expr1_sym == expr2_sym:
            return True
        else:
            expr1_sym = self.sympy_sub_pi(expr1_sym)
            expr2_sym = self.sympy_sub_pi(expr2_sym)
            if (expr1_sym.has(sp.Symbol) and not expr2_sym.has(sp.Symbol)) or (not expr1_sym.has(sp.Symbol) and expr2_sym.has(sp.Symbol)):
                return False
            elif not expr1_sym.has(sp.Symbol) and not expr2_sym.has(sp.Symbol):
                try:
                    if not (self.can_compute_power(expr1_sym) and self.can_compute_power(expr2_sym)):
                        return False
                    if abs(expr1_sym.evalf() - expr2_sym.evalf()) <= self.precision * 1.01:
                        return True
                    else:
                        return False
                except:  # noqa: E722
                    return False
            else:
                try:
                    simplified_expr = sp.simplify(expr1_sym - expr2_sym)
                    num_value = simplified_expr.evalf()
                    return abs(num_value) < 1e-3
                except:  # noqa: E722
                    return False

    def equation_equal(self, expression1: str, expression2: str) -> bool:
        sp = self.sp

        def simplify_equation(latex_eq: str) -> Any:
            lhs, rhs = latex_eq.split("=")
            lhs_expr = self.parse_latex(lhs)
            rhs_expr = self.parse_latex(rhs)
            equation = sp.Eq(lhs_expr, rhs_expr)
            simplified_eq = sp.simplify(equation.lhs - equation.rhs)
            return simplified_eq

        expr1_sym = simplify_equation(expression1)
        expr2_sym = simplify_equation(expression2)
        division_result_1 = sp.simplify(expr1_sym / expr2_sym)
        division_result_2 = sp.simplify(expr2_sym / expr1_sym)
        if (division_result_1.is_Integer and division_result_1 != 0) or (division_result_2.is_Integer and division_result_2 != 0):
            return True
        else:
            return False

    def interval_equal(self, expression1: str, expression2: str) -> bool:
        def compare_two_interval(inter1: str, inter2: str) -> bool:
            if inter1[0] != inter2[0] or inter1[-1] != inter2[-1]:
                return False
            inter1 = inter1.strip("[]()")
            inter2 = inter2.strip("[]()")
            items_1 = inter1.split(",")
            items_2 = inter2.split(",")
            for item_1, item_2 in zip(items_1, items_2, strict=False):  # quirk: zip truncates
                if not self.expression_equal(item_1, item_2):
                    return False
            return True

        interval1 = expression1
        interval2 = expression2
        if interval1 == interval2:
            return True
        else:
            inter_list1 = interval1.split("\\cup")
            inter_list2 = interval2.split("\\cup")
            if len(inter_list1) != len(inter_list2):
                return False
            else:
                for inter1, inter2 in zip(inter_list1, inter_list2, strict=False):
                    if not compare_two_interval(inter1, inter2):
                        return False
                return True

    def preprocess(self, expression1: str, expression2: str) -> tuple[str, str]:
        def extract_boxed_content(latex_str: str) -> str:
            boxed_matches = re.finditer(r"\\boxed{", latex_str)
            results = ""
            for match in boxed_matches:
                start_index = match.end()
                end_index = start_index
                stack = 1
                while stack > 0 and end_index < len(latex_str):
                    if latex_str[end_index] == "{":
                        stack += 1
                    elif latex_str[end_index] == "}":
                        stack -= 1
                    end_index += 1
                if stack == 0:
                    content = latex_str[start_index : end_index - 1]
                    results += content + ","
                else:
                    raise ValueError("Mismatched braces in LaTeX string.")
            if results == "":
                last_line_ans = latex_str.strip().split("\n")[-1]
                dollar_pattern = r"\$(.*?)\$"
                answers = re.findall(dollar_pattern, last_line_ans)
                if answers:
                    for ans in answers:
                        results += ans + ","
                else:
                    results = latex_str
            return results

        def sepcial_symbol_replace(expression: str) -> str:
            if "\\in " in expression:
                expression = expression.split("\\in ")[1]
            for signal in self.special_signal_map:
                expression = expression.replace(signal, self.special_signal_map[signal])
            expression = expression.strip("\n$,.:;^_=+`!@#$%^&*~，。")
            pattern = r"\\(?:mathrm|mathbf)\{~?([^}]*)\}"
            expression = re.sub(pattern, r"\1", expression)
            return expression

        exp1, exp2 = extract_boxed_content(expression1), extract_boxed_content(expression2)
        exp1, exp2 = sepcial_symbol_replace(exp1), sepcial_symbol_replace(exp2)
        return exp1, exp2

    def can_compute_power(self, expr: Any) -> bool:
        if isinstance(expr, self.sp.Pow):
            base, exp = expr.as_base_exp()
            if base.is_number and exp.is_number:
                MAX_EXP = 1000
                if abs(exp.evalf()) > MAX_EXP:
                    return False
                else:
                    return True
            else:
                return False
        else:
            return True


_JUDGER: _MathJudger | None = None


def olympiad_judge(model_answer: str, final_answer: str, precision: float | list[float] | None) -> bool:
    """`MathJudger().judge(model_answer, final_answer[0], precision)` as judge.py calls it. Runs sympy: call via the worker."""
    global _JUDGER
    if _JUDGER is None:
        _JUDGER = _MathJudger()
    # math_judger.py runs `sys.set_int_max_str_digits(1000000)` at import; scope it to the call here.
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(1000000)
    try:
        if precision is None:
            return _JUDGER.judge(model_answer, final_answer)
        return _JUDGER.judge(model_answer, final_answer, list(precision) if isinstance(precision, list) else precision)
    finally:
        sys.set_int_max_str_digits(previous)


# -- Time- and memory-bounded worker for the sympy scorers ------------------------------------

UPSTREAM_CALL_TIMEOUT_S = 30.0
"""Wall-clock budget per upstream sympy call; real answers finish in well under a second."""
_WORKER_START_TIMEOUT_S = 120.0
_WORKER_EXTRA_MEMORY = 2 * 1024**3
_WORKER_BOOT = """
import sys, types
# Stand-in parent packages: import only this module and the core modules it needs, not all 100 benchmarks.
for name, path in (("benchrunner", sys.argv[1]), ("benchrunner.sets", sys.argv[2])):
    module = types.ModuleType(name)
    module.__path__ = [path]
    sys.modules[name] = module
from benchrunner.sets._math_utils import _serve_worker
_serve_worker()
"""
_WORKER_FUNCS: dict[str, Any] = {
    "prm800k_grade_answer": prm800k_grade_answer,
    "olympiad_judge": olympiad_judge,
}


@functools.lru_cache(maxsize=1)
def _sandbox_prefix() -> tuple[str, ...] | None:
    """Return a verified networkless, read-only sandbox prefix (`bwrap` / Seatbelt) if usable on this host."""
    from .. import sandbox

    if sandbox.isolation_problem() is not None:
        return None
    ro_paths = [*sandbox.python_runtime_roots(), Path(__file__).resolve().parent.parent]
    prefix = sandbox.isolate_command(
        [],
        root=None,
        ro_paths=ro_paths,
        env={"HOME": "/nonexistent"},
        chdir="/",
        allow_tmp=False,
    )
    try:
        probe = subprocess.run([*prefix, sys.executable, "-I", "-c", "pass"], capture_output=True, timeout=15.0, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return tuple(prefix) if probe.returncode == 0 else None


_SPAWNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="math-scorer-spawn")


class _Worker:
    """One scorer process: newline-delimited JSON requests on stdin, one reply line per request on stdout."""

    def __init__(self) -> None:
        from ..sandbox import worker_env

        base_cmd = [
            sys.executable,
            "-I",
            "-c",
            _WORKER_BOOT,
            str(Path(__file__).resolve().parent.parent),
            str(Path(__file__).resolve().parent),
        ]
        prefix = _sandbox_prefix()
        argv = [*prefix, *base_cmd] if prefix else base_cmd
        self.proc = _SPAWNER.submit(
            subprocess.Popen,
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=worker_env(),
            cwd="/" if prefix else tempfile.gettempdir(),
            start_new_session=True,
        ).result()
        self._buf = b""
        line = self._read_line(_WORKER_START_TIMEOUT_S)
        hello = json.loads(line) if line else {}
        if not hello.get("ready"):
            self.kill()
            raise ScoringError(f"math scorer worker failed to start: {hello.get('error', 'no handshake')}")

    def _read_line(self, timeout: float) -> str | None:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                return None
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                return None
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line.decode("utf-8")

    def call(self, fn: str, args: list[Any], timeout: float) -> dict[str, Any] | None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps({"fn": fn, "args": args}) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError:
            return None
        line = self._read_line(timeout)
        return None if line is None else json.loads(line)

    def kill(self) -> None:
        try:
            os.killpg(self.proc.pid, 9)
        except OSError:
            self.proc.kill()
        self.proc.wait()
        with _POOL_LOCK:
            _ALL_WORKERS.discard(self)


_POOL_LOCK = threading.Lock()
_IDLE_WORKERS: list[_Worker] = []
_ALL_WORKERS: set[_Worker] = set()


@atexit.register
def _stop_workers() -> None:
    for worker in list(_ALL_WORKERS):
        worker.kill()
    _SPAWNER.shutdown(wait=False)


def call_upstream(fn: str, *args: Any, timeout: float | None = None) -> Any:
    """Run upstream scorer `fn` in a bounded worker; returns its value. Running out of time or memory is no verdict."""
    timeout = UPSTREAM_CALL_TIMEOUT_S if timeout is None else timeout
    with _POOL_LOCK:
        worker = _IDLE_WORKERS.pop() if _IDLE_WORKERS else None
    if worker is None:
        worker = _Worker()
        with _POOL_LOCK:
            _ALL_WORKERS.add(worker)
    reply = worker.call(fn, list(args), timeout)
    if reply is None or reply.get("exhausted"):
        worker.kill()
        raise ScoringError(f"math scorer ran out of time or memory while running {fn}")
    with _POOL_LOCK:
        _IDLE_WORKERS.append(worker)
    if "misconfigured" in reply:
        raise Misconfigured(reply["misconfigured"])
    if "error" in reply:
        raise ScoringError(f"upstream scorer {fn} raised {reply['error']}")
    return reply["value"]


def _serve_worker() -> None:
    """Worker main loop (runs in the subprocess `call_upstream` starts)."""
    import resource

    proto = os.fdopen(os.dup(1), "w", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)  # upstream code prints (e.g. MathJudger.expression_equal); keep it off the protocol
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

    def send(obj: Mapping[str, Any]) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    if sys.platform != "darwin":
        try:
            vm_bytes = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
            cap = vm_bytes + _WORKER_EXTRA_MEMORY
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        except (OSError, ValueError, IndexError):
            pass
    send({"ready": True})
    for line in sys.stdin:
        request = json.loads(line)
        try:
            send({"value": _WORKER_FUNCS[request["fn"]](*request["args"])})
        except MemoryError:
            send({"exhausted": True})
        except Misconfigured as exc:
            send({"misconfigured": str(exc)})
        except Exception as exc:
            send({"error": f"{type(exc).__name__}: {exc}"[:500]})


def answer_gold_solver(render: Any, *, name: str = "math-gold") -> Any:
    """Reference solver whose reply is `render(key_entry)` for every case."""

    def factory(answers: Mapping[str, Any]) -> Solver:
        def _solve(case: Case, _root: Path) -> SolveResult:
            return SolveResult(output={"text": render(answers[case.id])})

        return FunctionSolver(name=name, generate_fn=_solve)

    return factory
