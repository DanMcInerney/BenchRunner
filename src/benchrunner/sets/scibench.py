"""SciBench: 580 collegiate physics, chemistry, and mathematics textbook problems with numerical answers.

Upstream of record: the authors' evaluation code, `mandyyyyii/scibench` @ e14e0ca3d3db0f02928a18d435b9c3d15656a7c5
(MIT, Copyright (c) 2023 Xiaoxuan Wang), the code behind Wang et al., ICML 2024. This adapter reproduces its
zero-shot setting with the system prompt (`eval/eval_zero.py --sys`):

- prompt: system prompt `sys_cal_box2` (eval/prompt/prompt_scai.py), then the user turn
  `"Q: " + problem_text + " The unit of the answer is " + unit + ".\\nA: The answer is"`, where a unit carrying a
  power of ten (`$10^{-19} \\mathrm{~J}$`) is shown without it (`remove_not`);
- extraction: the last `\\boxed{...}` (`parse_math_answer`, keeping the text after the last `=`);
- comparison: `equiv`, `math.isclose(..., rel_tol=0.05)` on the whole answer or on its first whitespace token;
  where the shown unit dropped a power of ten, both the answer and the gold are first scaled to absolute values
  (`cal_not(parse_not(...))`, `cal_not((answer_number, unit))`);
- aggregate: the paper's average "is weighted by the number of problems in each textbook", i.e. the plain mean.

Transcribed with attribution from that commit: `remove_not`, `parse_not`, `cal_not`, `remove_boxed`,
`last_boxed_only_string`, `parse_math_answer` (eval/post_process.py), `equiv` and the per-problem flow of `run`
(eval/eval_zero.py), and `sys_cal_box2` (eval/prompt/prompt_scai.py). The data is the HF mirror
`xw27/scibench` @ 93931252, row-for-row identical to upstream `dataset/original/<textbook>.json` (the mirror only
adds an empty `solution` field).
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin

COMMIT = "93931252bc1b71d495e67390235940643d926958"
UPSTREAM_REPO = "mandyyyyii/scibench"
UPSTREAM_COMMIT = "e14e0ca3d3db0f02928a18d435b9c3d15656a7c5"
_BASE_URL = f"https://huggingface.co/datasets/xw27/scibench/resolve/{COMMIT}"

TEXTBOOKS: tuple[tuple[str, str, str], ...] = (
    ("atkins", "chemistry", "458308ae6d925dddbab5fbf5fe25ba6b891a8394d879b0a45b8ee78e44e29ae2"),
    ("calculus", "mathematics", "d49cd6accc96a72626ffe55268fccf45b1494b16cc0d51b3a58d7783cc196771"),
    ("chemmc", "chemistry", "0f09239b4a9e7befc78f8ff9b512d0eab381c360e7021ae7a87228ffdcedf964"),
    ("class", "physics", "1fc4a41a03237c71073f6bec0b2f4ef1b687b3458a1183a7b98542f7ce9d33a3"),
    ("diff", "mathematics", "f6d4962acb52d54f37965ad588d42f77b4e5509b8d4bbd6989a0448c83c7e242"),
    ("fund", "physics", "7a7a8b8e408552aea5663b14b02ad6e6c19534156b58dea6319869c0c361e022"),
    ("matter", "chemistry", "1820a5d853231e4a9075142df0cef62d27272af6c1b032fde56664baf9b71c3c"),
    ("quan", "chemistry", "82ff2e6863f63b72a5ff860d3b75b505919430e79511fb149cd9df83f2d95c2c"),
    ("stat", "mathematics", "233a0a01e2ec1e81cc416ac964217f9c329e18f922d5d278cfc1c2d28e3c54eb"),
    ("thermo", "physics", "4f2f4eeb5c673c0c5ae52141f1deff5a4c4247309aa76331189ce2e462315cb5"),
)

SOURCES = tuple(
    Source(file=f"{book}.json", url=f"{_BASE_URL}/{book}.json", sha256=digest)
    for book, _, digest in TEXTBOOKS
)

REL_TOL = 0.05

# eval/prompt/prompt_scai.py `sys_cal_box2`, the system prompt `eval_zero.py --sys` sends (surrounding newlines dropped).
SYSTEM_PROMPT = (
    "Please provide a clear and step-by-step solution for a scientific problem in the categories of Chemistry, "
    "Physics, or Mathematics. The problem will specify the unit of measurement, which should not be included in "
    "the answer. Express the final answer as a decimal number with three digits after the decimal point. Conclude "
    'the answer by stating "The answer is therefore \\boxed{[ANSWER]}."'
)

# Cases on the dev split before the upstream prompt was adopted. Splits hash the public prompt, so they are pinned
# here to keep every case on its side: a case that was public dev data must not become heldout.
_DEV_INDICES: dict[str, frozenset[int]] = {
    "atkins": frozenset((0, 3, 6, 8, 9, 10, 11, 12, 14, 19, 20, 23, 24, 28, 33, 43, 44, 48, 49, 54, 56, 58, 62, 64, 70, 74, 75, 77, 78, 82, 87, 95)),
    "calculus": frozenset((2, 4, 9, 14, 21, 23, 29, 41)),
    "chemmc": frozenset((0, 7, 8, 9, 10, 18, 21, 22, 26, 27, 28, 36)),
    "class": frozenset((1, 2, 3, 12, 13, 22, 33, 43, 45, 46, 47, 48, 50, 51)),
    "diff": frozenset((3, 6, 8, 11, 12, 13, 29, 32, 34, 40, 45, 47)),
    "fund": frozenset((0, 2, 4, 7, 10, 14, 16, 22, 24, 29, 31, 32, 33, 35, 36, 38, 44, 48, 51, 60)),
    "matter": frozenset((3, 7, 10, 15, 18, 19, 20, 22, 27, 30, 35, 36, 45)),
    "quan": frozenset((15, 19, 27, 30)),
    "stat": frozenset((2, 3, 7, 11, 13, 15, 17, 22, 23, 24, 27, 28, 45, 57, 66, 71)),
    "thermo": frozenset((7, 10, 16, 23, 31, 38, 43, 44, 45, 48, 49, 50, 51, 53, 57, 64, 65)),
}

# -- eval/post_process.py, transcribed ----------------------------------------------------------------------------

_NOT_RE = re.compile(r"[\$]?\ *10\^[{]?\ *-?[0-9]+\ *[}]?\ *[\$]?")
_POWER_RE = re.compile(r"10\^[{]?\ *-?[0-9]+\ *[}]?")
# Upstream writes `'\times'` in a plain string literal, where `\t` is a tab: that branch looks for TAB + "imes".
_TAB_TIMES = "\t" + "imes"
_BRACE_RE = re.compile(r"[{}]")


def remove_not(x: str) -> str | None:
    """The unit with its power of ten removed (the text after the last `10^k`), or None when it has none."""
    if len(_NOT_RE.findall(x)) != 0:
        return _NOT_RE.split(x)[-1]
    return None


def parse_not(inputs: str | None) -> Any:
    """Split `mantissa \\times 10^k` into `(mantissa, power)`; returns a non-product unchanged."""
    try:
        if not inputs:
            return "", ""
        if _TAB_TIMES in inputs:
            x, ab = inputs.split(_TAB_TIMES)
        elif "\\times" in inputs:
            x, ab = inputs.split("\\times")
        elif "*" in inputs:
            x, ab = inputs.split("*")
        else:
            return inputs
        return x, ab
    except Exception:  # upstream: bare `except`, e.g. two `\times` in one answer
        return "", ""


def cal_not(inputs: Any) -> Any:
    """`str(float(mantissa) * 10**k)` for a `(mantissa, power)` pair; any failure returns `inputs` unchanged."""
    try:
        if isinstance(inputs, str) and len(inputs) != 2:
            raise ValueError("not a pair")  # what `list(inputs)` unpacking raises, without copying a long reply
        x, ab = list(inputs)
        ab = _POWER_RE.findall(ab)[0]
        ab = ab[ab.find("^") + 1 :]
        if "{" in ab:
            ab = ab[ab.find("{") + 1 :]
        if "}" in ab:
            ab = ab[: ab.find("}")]
        x = x.strip()
        out = float(x) * 10 ** float(ab)
        return str(out)
    except Exception:  # upstream: bare `except` (prints 'error'), including OverflowError on a huge power
        pass
    return inputs


def remove_boxed(s: str | None) -> str | None:
    left = "oxed{"
    try:
        assert s[: len(left)] == left  # type: ignore[index]
        assert s[-1] == "}"  # type: ignore[index]
        answer = s[len(left) : -1]  # type: ignore[index]
        if "=" in answer:
            answer = answer.split("=")[-1].lstrip(" ")
        return answer
    except Exception:
        return None


def last_boxed_only_string(string: str) -> str | None:
    # Upstream quirk: searches "oxed" anywhere (prose "unboxed" counts), and its `\fbox` fallback can never pass
    # `remove_boxed`, which requires the "oxed{" prefix.
    idx = string.rfind("oxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    # Upstream steps through every character; only braces change its state, so visit just those.
    num_left_braces_open = 0
    for brace in _BRACE_RE.finditer(string, idx):
        if brace.group() == "{":
            num_left_braces_open += 1
        else:
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                return string[idx : brace.start() + 1]
    return None


def parse_math_answer(raw_string: str) -> str | None:
    return remove_boxed(last_boxed_only_string(raw_string))


# -- eval/eval_zero.py, transcribed --------------------------------------------------------------------------------


def equiv(model_output: Any, answer: Any) -> bool:
    """Upstream `equiv`: 5% relative tolerance on the whole answer, or on its first whitespace-separated token."""
    model_output = model_output.replace(",", "")
    try:
        ans = float(answer.strip())
        first = math.isclose(float(model_output.strip()), ans, rel_tol=REL_TOL)
    except Exception:
        first = False
    try:
        # Upstream quirk: when the gold itself is not a float literal (`89,034.79`, `−2`), `ans` is unbound here
        # and the item can never be scored correct.
        model = model_output.strip().split()[0]
        second = math.isclose(float(model.strip()), ans, rel_tol=REL_TOL)
    except Exception:
        second = False
    return bool(first or second)


def shown_unit(unit: str) -> str:
    """The unit the prompt shows: `remove_not(unit)` when that is non-empty, else the unit as stored."""
    return remove_not(unit) or unit


def scaled_gold(answer_number: str, unit: str) -> str:
    """The gold string `equiv` receives: absolute (`cal_not`) when the shown unit dropped a power of ten."""
    if shown_unit(unit) != unit:
        return cal_not((answer_number, unit))
    return answer_number


def is_correct(response: str, answer_number: str, unit: str) -> bool:
    """One problem's verdict as `eval_zero.run` computes it from the model's (stripped) reply."""
    model_output: Any = parse_math_answer(response.strip())
    answer: Any = answer_number
    if shown_unit(unit) != unit:
        model_output = cal_not(parse_not(model_output))
        answer = cal_not((answer, unit))
    try:
        return equiv(model_output, answer)
    except Exception:  # upstream wraps `equiv` in a bare `except` (e.g. no box: `None.replace`)
        return False


def render_prompt(problem_text: str, unit: str) -> str:
    """`zero(sys_cal_box2, problem)`: the system prompt, then the user turn upstream sends."""
    problem = problem_text + " The unit of the answer is " + shown_unit(unit) + "."
    return f"{SYSTEM_PROMPT}\n\n" + "Q: " + problem + "\n" + "A: The answer is"


# -- BenchRunner adapter ----------------------------------------------------------------------------------------


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def read(raw: Path) -> Iterator[declarative.QAItem]:
    for book, subject, _ in TEXTBOOKS:
        rows = declarative.read_records(raw, f"{book}.json", fmt="json")
        for idx, row in enumerate(rows):
            answer_number, unit = str(row["answer_number"]), str(row["unit"])
            if not isinstance(scaled_gold(answer_number, unit), str):
                # `eval_zero.run` would crash on `answer + "@@" + unit`; no pinned row does this.
                raise ValueError(f"scibench {book}[{idx}]: cal_not cannot scale gold {answer_number!r} by unit {unit!r}")
            cid = f"scibench-{book}-{idx:03d}"
            yield declarative.QAItem(
                id=cid,
                prompt=render_prompt(str(row["problem_text"]), unit),
                answer={"answer_number": answer_number, "unit": unit},
                group=cid,
                split="dev" if idx in _DEV_INDICES[book] else "heldout",
                band=book,
                data={"textbook": book, "subject": subject},
            )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Upstream SciBench verdict (`eval_zero.run` + `equiv`): 1.0 when correct, else 0.0."""
    return {"numeric_tol": float(is_correct(_response_text(output), str(answer["answer_number"]), str(answer["unit"])))}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    def _solve(case: Case, _root: Path) -> SolveResult:
        ans = answers[case.id]
        gold = scaled_gold(str(ans["answer_number"]), str(ans["unit"])).strip()
        return SolveResult(output={"text": f"The answer is therefore \\boxed{{{gold}}}."})

    return FunctionSolver(name="scibench-gold", generate_fn=_solve)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Per-textbook accuracy, as upstream prints it for each textbook file (the headline is the plain mean)."""
    by_book: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        rec = records.get(case.id)
        metrics = getattr(rec, "metrics", None)
        if metrics is None or "numeric_tol" not in metrics:
            continue
        by_book[str(case.payload.get("data", {}).get("textbook", "other"))].append(float(metrics["numeric_tol"]))
    return {f"accuracy_{book}": sum(vals) / len(vals) for book, vals in sorted(by_book.items())}


SCORER_NOTE = (
    "Reproduces mandyyyyii/scibench eval_zero.py --sys (zero-shot, system prompt sys_cal_box2) per problem; the "
    "headline is the plain mean (upstream weights textbooks by problem count). Departures: the system prompt is the "
    "first paragraph of the single prompt, since GENERATE has no system turn; upstream samples at temperature 0 and "
    "re-queries an empty reply until it is non-empty, which the solver interface cannot impose, so an empty reply "
    "scores 0; only the zero-shot setting is offered (the paper also reports CoT, few-shot and tool settings). "
    "Reproduced upstream quirks: four diff golds that are not float literals (89,034.79, U+2212 -2, U+2212 "
    "-1.642876, 102,965.21) can never be scored correct, so the gold solver reaches 576/580; 14 units that are only a "
    "power of ten are shown unchanged and graded on the mantissa."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "scibench",
        read,
        grader=grade,
        metric="numeric_tol",
        area="Physical and earth sciences",
        mission="Solve the collegiate science or math problem and conclude with: The answer is therefore \\boxed{[ANSWER]}.",
        sources=SOURCES,
        licence="MIT",
        heldout=0.75,
        summary=summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, pass_value=1.0),
        gold_solver=gold_solver,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="eval/eval_zero.py::equiv",
        ),
    ),
    scorer_note=SCORER_NOTE,
    uncredited_references=4,  # answer_number is not a float literal, so upstream's `equiv` is never true
)
