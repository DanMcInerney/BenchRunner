"""MathArena final-answer competitions: AIME 2026, HMMT February 2026, Apex 2025 and the Apex Shortlist (122 problems).

Upstream of record: eth-sri/matharena @ d98156f (MIT License, Copyright (c) 2024 SRI Lab, ETH Zurich), the evaluation
code behind matharena.ai. Its README table "Current Website Competitions" lists every non-deprecated competition; the
four kept here are the final-answer ones graded by the parser alone, with text-only problems and published answers:
`configs/competitions/aime/aime_2026.yaml`, `hmmt/hmmt_feb_2026.yaml`, `apex/apex_2025.yaml`, `apex/shortlist_2025.yaml`.
Left out: ArXivMath, BrokenArXiv and the proof-based competitions (judge or human grading), LeanLean (judging after
Lean post-processing), ArXivLean (Lean comparator, not a final answer), Visual Math / Kangaroo (images) and Project
Euler (answers unpublished: hashed golds).

Run rules (`scripts/run.py` -> `runner.py::Runner`):

- Prompt: one user message, `instruction + "\\n\\n" + problem` (`Runner.prepare_run` appends `\\n\\n{problem}` to the
  config's `instruction`, `PureModelSolver.build_query` fills it with `format_map`, so `\\boxed{{}}` reads `\\boxed{}`).
  No system prompt.
- Problems: the config's Hugging Face dataset, split `train`, sorted by `problem_idx`; gold = `str(answer)` (`runs.py`).
- Verdict: `grader.py::extract_and_grade` on the final assistant message, transcribed below with `parser.py` and
  `parse_manual.py` (runtime values, checked by digest in the golden-vector file): the last `\\boxed{}`/`\\fbox{}` (with
  upstream's preferences between several boxes), unicode/GLM box markers, `strict_parsing: false` so a reply with no
  parseable box falls back to its last integer, then sympy parsing and `check_answers` (exact, or numeric within 1e-10
  absolute and relative). Gold answers are parsed by the same `parse_answer`.
- Aggregate: per competition, the mean over problems of the mean `correct` over that problem's runs (`app/app.py`
  `avg_accuracy`; the Hugging Face leaderboard script uses the same). `summary` reports it as `avg_accuracy[<config>]`.
  Upstream runs each problem 4 times (`--n 4`); BenchRunner's `--repeats` plays that role, and with every attempt
  measured the per-repeat summaries average to upstream's figure exactly. The primary metric `correct`, averaged over
  the selected cases, pools the competitions by problem count; upstream publishes no such pooled figure (the paper's
  "Acc (avg)" is an unweighted mean over competitions), so cite the per-competition values.

Upstream's parser evaluates reply text with `sympy.sympify`, which runs it as Python, and has no time or memory bound.
Every reply is therefore graded in its own forked child of a worker process (`python -I`, no host secrets, own
session) that runs under Bubblewrap with no network and a read-only view of the Python runtime only; the child is
limited to `GRADE_TIMEOUT_S` wall-clock (then killed), `_WORKER_EXTRA_MEMORY` of address space, no file writes and no
new processes, and only a verdict or a failure crosses back (JSON, no pickle). A reply that hits a limit, and a reply on
which upstream's grader raises (upstream's runner then records no run), is a `ScoringError` (unmeasured), never 0.

Remaining departures are listed in `scorer_note`.
"""

# Verbatim transcription keeps upstream's control flow so it diffs line by line against the pinned files.
# ruff: noqa: B006, B905, F841, RUF013, SIM103, SIM108, UP045

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import json
import os
import re
import secrets
import select
import signal
import subprocess
import sys
import threading
import time
from collections import UserDict, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from fractions import Fraction
from functools import total_ordering
from pathlib import Path
from typing import Any, Optional

from .. import score
from ..dataset import Case, Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..runner import Record
from ..types import Misconfigured, ProvenanceClass, ScoringError, UpstreamPin
from ._math_utils import answer_gold_solver, output_text, scorer_versions
from ._scorer_deps import require_scorer_modules, scorer_module

UPSTREAM_COMMIT = "d98156fa67822629b7554faabeeea5682f4ad0ca"
SCORER_SYMBOL = "src/matharena/grader.py::extract_and_grade"
SCORER_LIBS = ("sympy", "mpmath", "regex", "antlr4-python3-runtime")


@dataclasses.dataclass(frozen=True)
class Competition:
    """One `configs/competitions/<config>.yaml` at UPSTREAM_COMMIT and its pinned dataset file."""

    config: str
    stem: str
    dataset: str
    revision: str
    sha256: str
    instruction: str
    """The config's `instruction`, as yaml.safe_load returns it (before `format_map`)."""
    strict_parsing: bool
    n_problems: int
    date: str

    @property
    def file(self) -> str:
        return f"{self.stem}.parquet"

    @property
    def source(self) -> Source:
        url = f"https://huggingface.co/datasets/{self.dataset}/resolve/{self.revision}/data/train-00000-of-00001.parquet"
        return Source(file=self.file, url=url, sha256=self.sha256)


_BOX = "Put your final answer within \\boxed{{}}."
COMPETITIONS = (
    Competition(
        "aime/aime_2026",
        "aime_2026",
        "MathArena/aime_2026",
        "d61f486805306e6e6b5913504c07763a99e1b112",
        "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e",
        _BOX + "\nThe answer is an integer between 0 and 999 inclusive.",
        False,
        30,
        "2026-02-06",
    ),
    Competition(
        "hmmt/hmmt_feb_2026",
        "hmmt_feb_2026",
        "MathArena/hmmt_feb_2026",
        "589a53fe152febc0f4f99f3e561007bf8da8e664",
        "0b66a6f02933030bec1785e1e6284eeb633bb101267418b4bc12b5091ed829cb",
        _BOX,
        False,
        33,
        "2026-02-14",
    ),
    Competition(
        "apex/apex_2025",
        "apex_2025",
        "MathArena/apex_2025",
        "ac8a641db12cc87be39e61ea89f2e04c80c5f2e7",
        "b46a412cddecdb3a3b8de44f912ecbf182fdf9014b1ac0afc53d2cc663031157",
        _BOX,
        False,
        12,
        "2025-08-18",
    ),
    Competition(
        "apex/shortlist_2025",
        "apex_shortlist_2025",
        "MathArena/apex-shortlist",
        "f3efdf224ef665f129ddaae37699f6098c65781b",
        "12f2300323d4d0cbd51b4c7528ae45b626e1681b0103c3df94d5488324c44acc",
        _BOX,
        False,
        47,
        "2025-08-18",
    ),
)
_BY_CONFIG = {comp.config: comp for comp in COMPETITIONS}
SOURCES = tuple(comp.source for comp in COMPETITIONS)

# Two Apex Shortlist problems are AIME 2025 I-14 and I-15, which `aime_2025` already holds; they follow the split
# `aime_2025` pins for them, so a portfolio holding both benchmarks keeps each problem on one side of the dev/heldout line.
SPLIT_PINS = {"apex_shortlist_2025-25": "dev", "apex_shortlist_2025-26": "heldout"}


# -- src/matharena/solvers/pure_model_solver.py + runner.py::Runner.prepare_run (MIT, eth-sri/matharena) ---------


class _PromptFields(UserDict):
    def __missing__(self, key):
        return "{" + key + "}"


def build_prompt(instruction: str, problem: str) -> str:
    """The user message upstream sends for a pure model solver with no `custom_instructions` and no harness."""
    default_prompt_template = f"{instruction}"
    if "{problem}" not in default_prompt_template:
        default_prompt_template += "\n\n{problem}"
    return default_prompt_template.format_map(_PromptFields({"problem": problem}))


# -- Transcription of eth-sri/matharena @ UPSTREAM_COMMIT (MIT License, Copyright (c) 2024 SRI Lab, ETH Zurich) --
# src/matharena/parser.py from APPROX_RE to the end, then grader.py and utils.py functions, verbatim apart from:
# sympy / regex / parse_latex are imported lazily (`_load_scorer_libs`, inside the grading worker only); loguru's
# `logger.warning(...)` / `logger.error(...)` became `_log(...)`, which still evaluates the message (its f-string can
# raise, as upstream's does); the Lean and hashed-gold branches of extract_and_grade raise instead of calling code
# this adapter does not need. Upstream's names are kept so a reviewer can diff the files.

sympy: Any = None
regex: Any = None
simplify: Any = None
Symbol: Any = None
Mul: Any = None
N: Any = None
parse_latex: Any = None
SYMPY_LOCALS: dict[str, Any] = {}


def _load_scorer_libs() -> None:
    """parser.py's module-level imports and SYMPY_LOCALS, resolved through `scorer_module` (missing -> Misconfigured)."""
    global sympy, regex, simplify, Symbol, Mul, N, parse_latex, SYMPY_LOCALS
    sympy = scorer_module("sympy", benchmark="matharena")
    regex = scorer_module("regex", benchmark="matharena")
    scorer_module("antlr4", benchmark="matharena", package="antlr4-python3-runtime")
    simplify, Symbol, Mul, N = sympy.simplify, sympy.Symbol, sympy.Mul, sympy.N
    parse_latex = scorer_module("sympy.parsing.latex", benchmark="matharena", package="sympy").parse_latex
    SYMPY_LOCALS = {
        "binomial": sympy.binomial,
        "floor": sympy.floor,
        "ceiling": sympy.ceiling,
        "ceil": sympy.ceiling,
        "pi": sympy.pi,
        "E": sympy.E,
        "e": sympy.E,
        "I": sympy.I,
    }


def _log(_message: str) -> None:
    """Stands in for loguru's logger: the message has already been built, exactly as upstream builds it."""


# -- src/matharena/parse_manual.py (runtime values; parse_manual.py line 50 spells one key with an invalid \p escape) --

manual_mapper = {
    "00009 \\sqrt{15}": "9\\sqrt{15}",
    "The\\ area\\ of\\ triangle\\ ABC\\ is\\ \\frac{54\\sqrt{6}}{25}": "\\frac{54\\sqrt{6}}{25}",
    "-\\dfrac{\\pi\\,e}{2}": "-\\dfrac{\\pi e}{2}",
    "\n\\begin{matrix}\n- \\\\ 1013 \\\\ \\\\ \\times \\\\ \\\\ \\ln \\\\ \\\\ \\left( \\\\ 2026 \\\\ \\right) \\end{matrix}\n": "-1013 \\times \\ln(2026)",
    "\n\\begin{matrix}\n- \\\\ 1013 \\\\ \\\\ \\times \\\\ \\\\ \\ln \\\\ \\\\ 2026 \\end{matrix}\n": "-1013 \\times \\ln(2026)",
    "\n\\begin{matrix}\n\\frac{ \\\\ 4 \\\\ \\pi \\\\ }{ \\\\ 3 \\\\ } \\\\ + \\\\ \\\\ \\sqrt{ \\\\ \\, \\\\ 3 \\\\ \\, \\\\ } \\\\ \\end{matrix}\n": "\\frac{4\\pi}{3} + \\sqrt{3}",
    "\n\\begin{matrix}\n\\frac{ \\\\ 4 \\\\ \\pi \\\\ }{ \\\\ 3 \\\\ } \\\\ + \\\\ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ \\end{matrix}\n": "\\frac{4\\pi}{3} + \\sqrt{3}",
    "\n\\begin{matrix}\n\\frac{ \\\\ s \\\\ }{ \\\\ r \\\\ } \\\\ = \\\\ \\\\ \\frac{ \\\\ 2 \\\\ \\sqrt{ \\\\ 6 \\\\ } \\\\ \\\\ }{ \\\\ 3 \\\\ } \\end{matrix}\n": "\\frac{2\\sqrt{6}}{3}",
    "\n\\begin{matrix}\n\\frac{ \\\\ 54 \\\\ \\sqrt{ \\\\ \\, \\\\ 6 \\\\ \\, \\\\ } \\\\ }{ \\\\ 25 \\\\ } \\end{matrix}\n": "\\frac{54\\sqrt{6}}{25}",
    "\\begin{pmatrix} a \\\\ 13 \\\\ b \\\\ 14 \\\\ c \\\\ 18 \\end{pmatrix}": "13,14,18",
    "\\begin{pmatrix} a \\\\ 13 \\\\ b \\\\ 14 \\\\ c \\\\ 18 \\\\ \\end{pmatrix}": "13,14,18",
    "\n\\begin{matrix}\n\\frac{ \\\\ 5 \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\\\ + \\\\ \\\\ \\frac{ \\\\ \\sqrt{ \\\\ 6 \\\\ } \\\\ + \\\\ \\\\ \\sqrt{ \\\\ 2 \\\\ } \\\\ \\\\ }{ \\\\ 4 \\\\ } \\end{matrix}\n": "\\frac{5\\sqrt{3}}{2} + \\frac{\\sqrt{6} + \\sqrt{2}}{4}",
    "\n\\begin{matrix}\n\\frac{ \\\\ 10 \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ + \\\\ \\sqrt{ \\\\ 6 \\\\ } \\\\ + \\\\ \\sqrt{ \\\\ 2 \\\\ } \\\\ \\, \\\\ }{ \\\\ 4 \\\\ } \\end{matrix}\n": "\\frac{10\\sqrt{3} + \\sqrt{6} + \\sqrt{2}}{4}",
    "\n\\begin{matrix}\n\\text{the} \\\\ \\\\ \\text{radius} \\\\ \\\\ \\text{of} \\\\ \\\\ \\omega \\\\ _{1} \\\\ \\\\ \\text{is} \\\\ \\\\ \\\\ \\dfrac{ \\\\ 288 \\\\ \\, \\\\ \\sqrt{ \\\\ \\, \\\\ 527 \\\\ \\, \\\\ } \\\\ \\, \\\\ } \\\\ \\\\ \\dfrac{ \\\\ \\, \\\\ } \\\\ \\\\ 527 \\\\ \\\\ \\end{matrix}\n": "\\frac{288\\sqrt{527}}{527}",
    "\n\\begin{matrix}\n\\text{the} \\\\ \\\\ \\text{radius} \\\\ \\\\ \\text{of} \\\\ \\\\ \\omega_{1} \\\\ \\\\ = \\\\ \\\\ \\\\ \\dfrac{ \\\\ 288 \\\\ \\sqrt{ \\\\ 527 \\\\ } \\\\ \\\\ }{ \\\\ 527 \\\\ } \\end{matrix}\n": "\\frac{288\\sqrt{527}}{527}",
    "\n\\begin{matrix}\n\\frac{ \\\\ \\sin \\\\ \\left( \\\\ \\\\ \\dfrac{ \\\\ \\, \\\\ 6 \\\\ \\, \\\\ \\, \\\\ \\pi \\\\ \\, \\\\ \\, \\\\ } \\\\ \\\\ 13 \\\\ \\\\ \\right) \\\\ \\\\ } \\\\ \\\\ / \\\\ \\\\ \\\\ \\sin \\\\ \\\\ \\left( \\\\ \\\\ \\dfrac{ \\\\ \\, \\\\ \\pi \\\\ \\, \\\\ \\, \\\\ } \\\\ \\\\ 13 \\\\ \\\\ \\right) \\\\ \\\\ \\end{matrix}\n": "\\frac{\\sin(\\frac{6\\pi}{13})}{\\sin(\\frac{\\pi}{13})}",
    "\n\\begin{matrix} 3 \\\\ 3 \\\\ 7 \\\\ 5 \\end{matrix}\n": "3375",
    "\n\\begin{matrix}\n\\frac{ \\\\ 1311 \\\\ }{ \\\\ 2017 \\\\ } \\end{matrix}\n": "\\frac{1311}{2017}",
    "\n\\begin{matrix}\n\\text{ } \\\\ \\dfrac{ \\\\ 9 \\\\ \\, \\\\ \\sqrt{ \\\\ \\, \\\\ 23 \\\\ \\, \\\\ } \\\\ \\, \\\\ } \\\\ \\dfrac{ \\\\ \\, \\\\ } \\\\ { \\\\ 23 \\\\ } \\end{matrix}\n": "\\frac{9\\sqrt{23}}{23}",
    "\n\\begin{matrix}\n\\frac{ \\\\ 9 \\\\ \\sqrt{ \\\\ 23 \\\\ } \\\\ }{ \\\\ 23 \\\\ } \\end{matrix}\n": "\\frac{9\\sqrt{23}}{23}",
    "\n\\begin{matrix}\n1 \\\\ - \\\\ \\dfrac{ \\\\ 2 \\\\ }{ \\\\ \\pi \\\\ } \\end{matrix}\n": "1 - \\frac{2}{\\pi}",
    "\n\\begin{matrix}\n1 \\\\ - \\\\ \\dfrac{ \\\\ 2 \\\\ \\\\ }{ \\\\ \\pi \\\\ } \\end{matrix}\n": "1 - \\frac{2}{\\pi}",
    "\n\\begin{matrix}\n\\dfrac{ \\\\ - \\, 1 \\\\ + \\\\ \\sqrt{ \\\\  \\, 17 \\\\ } \\\\ \\, \\\\ }{ \\\\ 2 \\\\ } \\\\ \\\\ , \\\\ \\\\ \\\\ \\dfrac{ \\\\ - \\, 1 \\\\ - \\\\ \\sqrt{ \\\\  \\, 17 \\\\ } \\\\ \\, \\\\ }{ \\\\ 2 \\\\ } \\end{matrix}\n": "\\frac{-1 + \\sqrt{17}}{2}, \\frac{-1 - \\sqrt{17}}{2}",
    "\n\\begin{matrix}\n8 \\\\ \\\\ \\times \\\\ \\\\ \\sqrt{ \\\\ 10 \\\\ } \\end{matrix}\n": "8\\sqrt{10}",
    "\n\\begin{matrix}\n\\text{ } \\\\ \\sqrt{ \\\\ 23 \\\\ } \\\\ - \\\\ \\\\ 2 \\\\ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ \\text{ } \\end{matrix}\n": "\\sqrt{23} - 2\\sqrt{3}",
    "\\,R\\text{ is the unique positive root of }2R^{3}-17R-15=0\n\\;(\\;R\\approx 3.284\\;)": "2\\sqrt{\\frac{17}{6}}\\cos(\\frac{1}{3}\\arccos(\\tfrac{45\\sqrt{6}}{34\\sqrt{17}}))",
    "R\\approx3.283532\\,.": "(1/3)\\arccos((45\\sqrt{6})/(34\\sqrt{17}))",
    "\\frac2\\pi-1": "\\frac{2}{\\pi}-1",
    "0002^{99}": "2^{99}",
    "\n\\begin{matrix}\n\\\\ 2 \\\\ \\\\ ^{} \\\\ \\\\ 99 \\\\ \\\\ \\end{matrix}\n": "2^{99}",
    "\n\\begin{matrix}\n \\\\ 3 \\\\ + \\\\  \\\\ 2 \\\\ \\\\ \\sqrt{ \\\\  \\\\ 2 \\\\ } \\\\ \\end{matrix}\n": "3 + 2\\sqrt{2}",
    "\\begin{pmatrix} \\\\ 2 \\\\ \\\\ 3 \\\\ \\\\ \\dfrac{ \\\\ 3 \\\\ }{ \\\\ 2 \\\\ } \\\\ + \\\\ \\\\ i \\\\ \\\\ \\dfrac{ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\\\ \\\\ \\dfrac{ \\\\ 3 \\\\ }{ \\\\ 2 \\\\ } \\\\ - \\\\ \\\\ i \\\\ \\\\ \\dfrac{ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\end{pmatrix}": "2,3,\\frac{3}{2} + i\\frac{\\sqrt{3}}{2}, \\frac{3}{2} - i\\frac{\\sqrt{3}}{2}",
    "\\begin{pmatrix} \\\\ 2 \\\\ \\\\ 3 \\\\ \\\\ \\dfrac{ \\\\ 3 \\\\ }{ \\\\ 2 \\\\ } \\\\ + \\\\ \\\\ i \\\\ \\\\ \\dfrac{ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\\\ \\\\ \\\\ \\dfrac{ \\\\ 3 \\\\ }{ \\\\ 2 \\\\ } \\\\ - \\\\ \\\\ i \\\\ \\\\ \\dfrac{ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\end{pmatrix}": "2,3,\\frac{3}{2} + i\\frac{\\sqrt{3}}{2}, \\frac{3}{2} - i\\frac{\\sqrt{3}}{2}",
    "\\begin{pmatrix} \\\\ 2 \\\\ \\\\ 3 \\\\ \\\\ \\\\ 2 \\\\ + \\\\ \\\\ \\omega \\\\ \\\\ \\\\ \\\\ 2 \\\\ + \\\\ \\\\ \\\\ \\omega^{2} \\\\ \\\\ \\end{pmatrix}": "2,3,\\frac{3}{2} + i\\frac{\\sqrt{3}}{2}, \\frac{3}{2} - i\\frac{\\sqrt{3}}{2}",
    "\\begin{pmatrix} \\\\ 2 \\\\ \\\\ 3 \\\\ \\\\ \\dfrac{ \\\\ 3 \\\\ }{ \\\\ 2 \\\\ } \\\\ + \\\\ \\\\ i \\\\ \\\\ \\dfrac{ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\\\ \\\\ \\\\ \\dfrac{ \\\\ 3 \\\\ }{ \\\\ 2 \\\\ } \\\\ - \\\\ \\\\ i \\\\ \\\\ \\dfrac{ \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ }{ \\\\ 2 \\\\ } \\\\ \\end{pmatrix}": "2,3,\\frac{3}{2} + i\\frac{\\sqrt{3}}{2}, \\frac{3}{2} - i\\frac{\\sqrt{3}}{2}",
    "\n\\begin{matrix}\nx \\\\ = \\\\ \\\\ \\sqrt{ \\\\ 4 \\\\ + \\\\ \\\\ 2 \\\\ \\sqrt{ \\\\ 3 \\\\ } \\\\ } \\end{matrix}\n": "\\sqrt{4 + 2\\sqrt{3}}",
    "a = 2, a = 3, a = \\frac{3 + i\\sqrt{3}}{2}, a = \\frac{3 - i\\sqrt{3}}{2}": "2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}",
    "a = 2, a = 3, a = \\frac{3 + i\\sqrt{3}}{2}, \\text{ or } a = \\frac{3 - i\\sqrt{3}}{2}": "2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}",
    "2\n\n3\n\n3/2+(√3/2)i\n\n3/2-(√3/2)i": "2,3,3/2+(√3/2)i,3/2-(√3/2)i",
    "\n\\begin{matrix}\n\\text{ } \\\\ F_{ \\\\ 30 \\\\ } \\\\ - \\\\ 2 \\\\ \\\\ \\times \\\\ \\\\ \\sqrt{ \\\\ \\\\ \\log \\\\ _ \\\\ 3 \\\\ \\\\ 2 \\\\ } \\end{matrix}\n": "(832040 - 2)\\sqrt{\\log_{3}2}",
    "\n\\begin{matrix}\n\\text{ } \\\\ \\sqrt{ \\\\ \\log \\\\ _{ \\\\ 2 \\\\ } \\\\ P \\\\ } \\\\ = \\\\ \\\\ ( \\\\ F \\\\ _{ \\\\ 30 \\\\ } \\\\ \\\\ - \\\\ \\\\ 2 \\\\ ) \\\\ \\\\ \\sqrt{ \\\\ \\\\ \\log \\\\ _{ \\\\ 3 \\\\ } \\\\ \\\\ 2 \\\\ } \\end{matrix}\n": "(832040 - 2)\\sqrt{\\log_{3}2}",
    "\n\\begin{matrix}\n\\frac{ \\\\ F_{ \\\\ 30 \\\\ } \\\\ - \\\\ 2 \\\\ \\, \\\\ } \\\\ \\\\ / \\\\ \\\\ \\sqrt{ \\\\ \\, \\\\ \\log_{ \\\\ 2 \\\\ } \\\\ \\, \\\\ 3 \\\\ \\, \\\\ } \\\\ \\end{matrix}\n": "\\frac{832040 - 2}{\\sqrt{\\log_{2}3}}",
    "intersect at $y=k=506.25$": "intersect at $y=k=\\boxed{506.25}$",
    "\\dfrac{1}{2\\sin\\!\\bigl(\\pi/26\\bigr)} \\quad\\text{(approximately }4.14812\\text{)}": "\\frac{1}{2\\sin(\\frac{\\pi}{26})}}",
    "\\{\\,2,\\ 3,\\ \\tfrac{3}{2}\\pm\\tfrac{\\sqrt{3}}{2}i\\,\\}": "\\{2,3,\\frac{3}{2}+\\frac{\\sqrt{3}*i}{2},\\frac{3}{2}-\\frac{\\sqrt{3}*i}{2}\\}",
    "\\{\\,2,\\ 3,\\ 2+e^{2\\pi i/3},\\ 2+e^{4\\pi i/3}\\,\\}=\\{\\,2,\\ 3,\\ \\tfrac{3}{2}\\pm \\tfrac{\\sqrt{3}}{2}i\\,\\}": "\\{2,3,\\frac{3}{2}+\\frac{\\sqrt{3}*i}{2},\\frac{3}{2}-\\frac{\\sqrt{3}*i}{2}\\}",
    "\\displaystyle \\frac{737}{39}\\;\\text{(about }18.9\\text{ cards)}": "\\frac{737}{39}",
    "\\frac{\\binom{2024}{990}+23}{46}": "\\frac{1}{46}\\binom{2024}{990}+\\frac{1}{2}",
    "2, 3, \\frac{3 \\pm i\\sqrt{3}}{2}": "2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}",
    "2, 3, \\frac{3 \\pm i \\sqrt{3}}{2}": "2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}",
    "(N+1)^2(4N+1)": "4N^3+9N^2+6N+1",
    "(N+1)^2 (4N+1)": "4N^3+9N^2+6N+1",
    "a\\in\\left\\{2,\\ 3,\\ 2+\\omega,\\ 2+\\omega^2\\right\\}": "2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}",
    "\\frac{n(n-1)}2": "\\frac{n^2 - n}{2}",
    "\\text{Bob wins exactly for those }G\\text{ with }\\forall p,\\ \\bigoplus_i a_{p,i}=0,\\ \\text{ and the requested sum is }505.": "505",
}

# maps a full response to the answer, in case no \boxed{} is present
complete_mapper = {
    "\n<|begin_of_box|>A<|end_of_box|>": "\\boxed{A}",
    "\n<|begin_of_box|>B<|end_of_box|>": "\\boxed{B}",
    "\n<|begin_of_box|>C<|end_of_box|>": "\\boxed{C}",
    "\n<|begin_of_box|>D<|end_of_box|>": "\\boxed{D}",
    "\n<|begin_of_box|>E<|end_of_box|>": "\\boxed{E}",
    "Let’s write the denominator as\nden(x)=x^3−6x^2+11x−6=(x−1)(x−2)(x−3).  Then near x=1 we set\n\ng(x)= (2025+x)\u2009ln(2025+x)   /  [(x−2)(x−3)],\n\nso that\n\nf(x)= g(x)/(x−1).\n\nNow g(x) is analytic at x=1, and g(1)= (2026\u2009ln\u20092026)/[(1−2)(1−3)]\n= (2026\u2009ln\u20092026)/( (−1)(−2) )\n= (2026\u2009ln\u20092026)/2.\n\nHence near x=0 the simple pole at x=1 contributes the expansion\n\ng(1)/(x−1)= −g(1)·1/(1−x)= −g(1)·∑_{n≥0}x^n.\n\nThus for large n the Taylor‐coefficient a_n=d_n tends to −g(1).  Therefore\n\nlimit\u2009d_n = −g(1)\n= − (2026\u2009ln\u20092026)/2\n= −1013\u2009ln\u20092026.\n\n□": "\\boxed{-1013\\ln(2026)}",
    "Let  \n\nB=(0,0),\u2003C=(3+x,0),\u2003D=(3,0),\u2003A=(3,h)\u2003(h>0),  \n\nso BD=3,\u2003DC=x,\u2003AD=h.  \nLet the circum-center be O=(u,v).  \n\n1.  OA²=OB² gives  \n\n   (u−3)²+(v−h)²=u²+v² ⟹ 6u+2hv = 9+h² .\u2003(1)\n\n2.  OA²=OC² gives  \n\n   (u−3)²+(v−h)² =(u−3−x)²+v² ⟹ (x+3)(h²−2hv)=3x .\u2003(2)\n\n   (2) can be rewritten as      h²−2hv =3x.  \n   Denote S:=h²−2hv, so      S=3x \u2003(x=S/3).                                (3)\n\n3.  OD=2 gives  \n\n   (u−3)²+v² =4 .                                                        (4)\n\n4.  Area(ABD)=Area(AOC).  \n   Area(ABD)=½·BD·AD = ½·3h.  \n\n   For AOC,  \n      |(A−O)×(C−O)| = |−v(3−u) − (h−v)(3+x−u)|  \n                     = |v(2u−3)−hu| .\n\n   Hence |v(2u−3)−hu| = 3h.\u2003(5)\n\n--------------------------------------------------------------------\nExpress u and v with h and S\n\nFrom (1):\u2003u = (9+S)/6.                                             (6)\n\nUsing S:=h²−2hv ⇒ v = (h²−S)/(2h).                                (7)\n\nNotice that  \n      2u−3 = 2(9+S)/6 −3 = S/3,\u2003    3+x−u = u.               \n\n--------------------------------------------------------------------\nArea equality\n\nWith (6)–(7), equation (5) becomes  \n\n|  (S/3)·v − h·u | = 3h  \n⟹ |  (S/3)·v − h·(9+S)/6 | = 3h  \n⟹ |2Sv − h(9+S)| = 18h.                                          (8)\n\nSubstituting v from (7) into (8) and simplifying gives  \n\n(S²+9h²)² = 324h⁴ ⟹ S² = 9h² ⟹ S = ±3h .                       (9)\n\n--------------------------------------------------------------------\nReject S=−3h\n\nIf S=−3h, then from (3) x = −h <0, impossible.  \nHence S = 3h.                                                    (10)\n\n--------------------------------------------------------------------\nDetermine h from OD\n\nWith S=3h, equations (6)–(7) give  \n\nu = (9+3h)/6 ,\u2003\u2003v = (h−3)/2.                                      \n\nInsert these in (4):\n\n[(9+3h)/6 −3]² + [(h−3)/2]² = 4  \n⟹ [(3h−9)/6]² + [(h−3)/2]² = 4  \n⟹ 18(h−3)² = 144  \n⟹ (h−3)² = 8  \n⟹ h−3 = 2√2 \u2003(since h>3).  \n\nThus\u2003h = 3 + 2√2.                                               (11)\n\n--------------------------------------------------------------------\nAltitude AD\n\nAD = h = 3 + 2√2.": "\\boxed{3 + 2\\sqrt{2}}",
    "We are given: Define operation ⊕ by:\nx ⊕ y = x y - 2x - 2y + 6.\nCompute all complex numbers a such that:\na ⊕ (a ⊕ (a ⊕ a)) = a.\n\nLet's denote: f(x,y) = x ⊕ y = xy - 2x - 2y + 6.\nWe want: a ⊕ (a ⊕ (a ⊕ a)) = a.\nLet's compute step by step.\n\nLet b = a ⊕ a.\nThen b = a*a - 2a - 2a + 6 = a^2 - 4a + 6.\nThen c = a ⊕ b = a ⊕ (a ⊕ a) = a * b - 2a - 2b + 6 = a(a^2 - 4a + 6) - 2a - 2(a^2 - 4a + 6) + 6 = a^3 - 4a^2 + 6a - 2a - 2a^2 + 8a - 12 + 6 = a^3 - 6a^2 + (6a-2a+8a) + (-12+6) = a^3 - 6a^2 + 12a - 6.\nThen d = a ⊕ c = a ⊕ (a ⊕ (a ⊕ a)) = a * c - 2a - 2c + 6 = a(a^3 - 6a^2 + 12a - 6) - 2a - 2(a^3 - 6a^2 + 12a - 6) + 6 = a^4 - 6a^3 + 12a^2 - 6a - 2a - 2a^3 + 12a^2 - 24a + 12 + 6 = a^4 - 8a^3 + (12a^2+12a^2) + (-6a-2a-24a) + (12+6) = a^4 - 8a^3 + 24a^2 - 32a + 18.\nSo equation: a^4 - 8a^3 + 24a^2 - 32a + 18 = a.\nSo a^4 - 8a^3 + 24a^2 - 33a + 18 = 0.\nSo polynomial: a^4 - 8a^3 + 24a^2 - 33a + 18 = 0.\nWe want to factor it. Possibly it factors as (a^2 + ...)? Alternatively, note pattern: (a-2)^4 = a^4 - 8a^3 + 24a^2 - 32a + 16. So our polynomial is (a-2)^4 - 17a + 2? Actually: (a-2)^4 = a^4 - 8a^3 + 24a^2 - 32a + 16. Then subtract gives: (a-2)^4 - (a^4 - 8a^3+24a^2-33a+18) = (a^4-8a^3+24a^2-32a+16) - (a^4-8a^3+24a^2-33a+18) = a - 2. So then a^4-8a^3+24a^2-33a+18 = (a-2)^4 - (a-2) = (a-2)[(a-2)^3 - 1] = (a-2)[(a-2)^3 - 1]. And (a-2)^3 - 1 factors as (a-2 - 1)[(a-2)^2 + (a-2) + 1] = (a-3)[(a-2)^2 + (a-2) + 1]. So then polynomial becomes: (a-2)(a-3)(a^2 - 4a + 4 + a - 2 + 1) = (a-2)(a-3)(a^2 - 3a + 3). So roots: a = 2, a = 3, and a = [3 ± sqrt(9 - 12)]/2 = (3 ± i√3)/2.\nBut wait: Check: a=2: then a ⊕ a = 4 - 4 - 4 + 6 = 2. So a ⊕ a = 2. Then a ⊕ (a ⊕ a) = 2 ⊕ 2 = 4 - 4 - 4 + 6 = 2. Then a ⊕ (a ⊕ (a ⊕ a)) = 2 ⊕ 2 = 2. So works.\na=3: then a ⊕ a = 9 - 6 - 6 + 6 = 3. So then a ⊕ (a ⊕ a)=3 ⊕ 3 = 9 - 6 - 6 + 6 = 3. So works.\nFor a = (3 ± i√3)/2, then check? Possibly they also work. But careful: The operation is defined on complex numbers. So all complex numbers are allowed. So answer: a = 2, 3, (3 ± i√3)/2.\nBut wait: There might be additional conditions? Problem says \"Compute all complex numbers a such that ...\" So answer: \\boxed{2}, \\boxed{3}, \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}.\n\nBut check: (3 + i√3)/2. Then compute a ⊕ a? Possibly it gives something. But it's fine.\n\nThus final answer: \\boxed{2}, \\boxed{3}, \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}.</think>### Step 1. Define the Operation\n\nThe operation ⊕ is defined as:\n\n\\[\nx \\oplus y = xy - 2x - 2y + 6\n\\]\n\nWe are to find all complex numbers \\( a \\) such that:\n\n\\[\na \\oplus (a \\oplus (a \\oplus a)) = a\n\\]\n\n---\n\n### Step 2. Compute the Inner Expressions\n\nLet’s compute step by step:\n\n- **First, compute \\( a \\oplus a \\):**\n\n\\[\na \\oplus a = a \\cdot a - 2a - 2a + 6 = a^2 - 4a + 6\n\\]\n\n- **Next, compute \\( a \\oplus (a \\oplus a) \\):**\n\nLet \\( b = a^2 - 4a + 6 \\). Then:\n\n\\[\na \\oplus b = ab - 2a - 2b + 6\n\\]\n\nSubstitute \\( b \\):\n\n\\[\na \\oplus (a \\oplus a) = a(a^2 - 4a + 6) - 2a - 2(a^2 - 4a + 6) + 6\n\\]\n\n\\[\n= a^3 - 4a^2 + 6a - 2a - 2a^2 + 8a - 12 + 6\n\\]\n\n\\[\n= a^3 - 6a^2 + 12a - 6\n\\]\n\n- **Now compute \\( a \\oplus (a \\oplus (a \\oplus a)) \\):**\n\nLet \\( c = a^3 - 6a^2 + 12a - 6 \\). Then:\n\n\\[\na \\oplus c = ac - 2a - 2c + 6\n\\]\n\nSubstitute \\( c \\):\n\n\\[\na(a^3 - 6a^2 + 12a - 6) - 2a - 2(a^3 - 6a^2 + 12a - 6) + 6\n\\]\n\n\\[\n= a^4 - 6a^3 + 12a^2 - 6a - 2a - 2a^3 + 12a^2 - 24a + 12 + 6\n\\]\n\n\\[\n= a^4 - 8a^3 + 24a^2 - 32a + 18\n\\]\n\n---\n\n### Step 3. Set Up the Equation\n\nWe require:\n\n\\[\na \\oplus (a \\oplus (a \\oplus a)) = a\n\\]\n\nSo:\n\n\\[\na^4 - 8a^3 + 24a^2 - 32a + 18 = a\n\\]\n\nSubtract \\( a \\) from both sides:\n\n\\[\na^4 - 8a^3 + 24a^2 - 33a + 18 = 0 \\tag{1}\n\\]\n\n---\n\n### Step 4. Factor the Polynomial\n\nNote that:\n\n\\[\n(a - 2)^4 = a^4 - 8a^3 + 24a^2 - 32a + 16\n\\]\n\nCompare with equation (1):\n\n\\[\na^4 - 8a^3 + 24a^2 - 33a + 18 = (a - 2)^4 - (a - 2)\n\\]\n\n\\[\n= (a - 2)\\left[(a - 2)^3 - 1\\right]\n\\]\n\nFactor further:\n\n\\[\n(a - 2)^3 - 1 = (a - 3)\\left[(a - 2)^2 + (a - 2) + 1\\right]\n\\]\n\nSo the full factorization is:\n\n\\[\n(a - 2)(a - 3)(a^2 - 3a + 3)\n\\]\n\n---\n\n### Step 5. Find the Roots\n\n- From \\( a - 2 = 0 \\):\u2003\\( a = 2 \\)\n- From \\( a - 3 = 0 \\):\u2003\\( a = 3 \\)\n- From \\( a^2 - 3a + 3 = 0 \\):\n\n\\[\na = \\frac{3 \\pm \\sqrt{9 - 12}}{2} = \\frac{3 \\pm i\\sqrt{3}}{2}\n\\]\n\n---\n\n### ✅ Final Answer\n\n\\[\n\\boxed{2},\\quad \\boxed{3},\\quad \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}\n\\]": "\\boxed{2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}}",
    "### Step 1. Understand the Operation\n\nThe operation is defined as:\n\\[\nx \\oplus y = xy - 2x - 2y + 6\n\\]\nThis can be rewritten as:\n\\[\nx \\oplus y = (x - 2)(y - 2) + 2\n\\]\n\n---\n\n### Step 2. Compute the Nested Expression\n\nWe want to compute:\n\\[\na \\oplus (a \\oplus (a \\oplus a))\n\\]\n\nLet’s compute step by step:\n\n- **First level**:  \n  \\[\n  a \\oplus a = (a - 2)^2 + 2\n  \\]\n\n- **Second level**:  \n  \\[\n  a \\oplus (a \\oplus a) = (a - 2)^3 + 2\n  \\]\n\n- **Third level**:  \n  \\[\n  a \\oplus (a \\oplus (a \\oplus a)) = (a - 2)^4 + 2\n  \\]\n\nSo the equation becomes:\n\\[\n(a - 2)^4 + 2 = a\n\\]\n\n---\n\n### Step 3. Simplify the Equation\n\nSubtract 2 from both sides:\n\\[\n(a - 2)^4 = a - 2\n\\]\n\nLet \\( u = a - 2 \\). Then the equation becomes:\n\\[\nu^4 = u \\quad \\Rightarrow \\quad u^4 - u = 0\n\\]\n\nFactor:\n\\[\nu(u^3 - 1) = 0\n\\]\n\nSo either:\n- \\( u = 0 \\), or  \n- \\( u^3 = 1 \\)\n\n---\n\n### Step 4. Solve for \\( u \\)\n\n- If \\( u = 0 \\), then \\( a = 2 \\)\n- If \\( u^3 = 1 \\), then the cube roots of unity are:\n  \\[\n  u = 1, \\quad u = \\omega = -\\frac{1}{2} + \\frac{i\\sqrt{3}}{2}, \\quad u = \\omega^2 = -\\frac{1}{2} - \\frac{i\\sqrt{3}}{2}\n  \\]\n  Then:\n  \\[\n  a = u + 2 \\Rightarrow a = 3, \\quad a = 2 + \\omega, \\quad a = 2 + \\omega^2\n  \\]\n\nCompute:\n\\[\n2 + \\omega = \\frac{3}{2} + \\frac{i\\sqrt{3}}{2}, \\quad 2 + \\omega^2 = \\frac{3}{2} - \\frac{i\\sqrt{3}}{2}\n\\]\n\n---\n\n### Step 5. Final Answer\n\nThe complex numbers \\( a \\) satisfying the equation are:\n\\[\n\\boxed{2}, \\quad \\boxed{3}, \\quad \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}\n\\]": "\\boxed{2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}}",
    "### Step 1. Compute \\( a \\oplus a \\)\n\nThe operation is defined as:\n\\[\nx \\oplus y = xy - 2x - 2y + 6\n\\]\n\nSo,\n\\[\na \\oplus a = a \\cdot a - 2a - 2a + 6 = a^2 - 4a + 6\n\\]\n\n---\n\n### Step 2. Compute \\( a \\oplus (a \\oplus a) \\)\n\nLet \\( b = a \\oplus a = a^2 - 4a + 6 \\). Then:\n\\[\na \\oplus b = a \\cdot b - 2a - 2b + 6\n\\]\nSubstitute \\( b \\):\n\\[\na \\oplus (a \\oplus a) = a(a^2 - 4a + 6) - 2a - 2(a^2 - 4a + 6) + 6\n\\]\nSimplify:\n\\[\n= a^3 - 4a^2 + 6a - 2a - 2a^2 + 8a - 12 + 6\n\\]\n\\[\n= a^3 - 6a^2 + 12a - 6\n\\]\n\n---\n\n### Step 3. Compute \\( a \\oplus (a \\oplus (a \\oplus a)) \\)\n\nLet \\( c = a^3 - 6a^2 + 12a - 6 \\). Then:\n\\[\na \\oplus c = a \\cdot c - 2a - 2c + 6\n\\]\nSubstitute \\( c \\):\n\\[\n= a(a^3 - 6a^2 + 12a - 6) - 2a - 2(a^3 - 6a^2 + 12a - 6) + 6\n\\]\n\\[\n= a^4 - 6a^3 + 12a^2 - 6a - 2a - 2a^3 + 12a^2 - 24a + 12 + 6\n\\]\n\\[\n= a^4 - 8a^3 + 24a^2 - 32a + 18\n\\]\n\nWe are given:\n\\[\na \\oplus (a \\oplus (a \\oplus a)) = a\n\\]\nSo,\n\\[\na^4 - 8a^3 + 24a^2 - 32a + 18 = a\n\\]\nSubtract \\( a \\) from both sides:\n\\[\na^4 - 8a^3 + 24a^2 - 33a + 18 = 0 \\tag{1}\n\\]\n\n---\n\n### Step 4. Solve the Polynomial Equation\n\nWe solve:\n\\[\na^4 - 8a^3 + 24a^2 - 33a + 18 = 0\n\\]\n\nTry \\( a = 2 \\):\n\\[\n16 - 64 + 96 - 66 + 18 = 0 \\quad \\Rightarrow \\quad a = 2 \\text{ is a root}\n\\]\n\nTry \\( a = 3 \\):\n\\[\n81 - 216 + 216 - 99 + 18 = 0 \\quad \\Rightarrow \\quad a = 3 \\text{ is a root}\n\\]\n\nFactor out \\( (a - 2)(a - 3) = a^2 - 5a + 6 \\). Divide the polynomial:\n\\[\n(a^4 - 8a^3 + 24a^2 - 33a + 18) \\div (a^2 - 5a + 6) = a^2 - 3a + 3\n\\]\n\nSo the factorization is:\n\\[\n(a^2 - 5a + 6)(a^2 - 3a + 3) = 0\n\\]\n\nSolve each quadratic:\n\n- \\( a^2 - 5a + 6 = 0 \\Rightarrow a = 2, 3 \\)\n- \\( a^2 - 3a + 3 = 0 \\Rightarrow a = \\frac{3 \\pm \\sqrt{9 - 12}}{2} = \\frac{3 \\pm i\\sqrt{3}}{2} \\)\n\n---\n\n### Step 5. Final Answer\n\nThe complex numbers \\( a \\) satisfying the equation are:\n\\[\n\\boxed{2}, \\quad \\boxed{3}, \\quad \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}\n\\]": "\\boxed{2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}}",
    "### Step 1. Rewrite the Operation\n\nThe operation is defined as:\n\n\\[\nx \\oplus y = xy - 2x - 2y + 6\n\\]\n\nNotice that:\n\n\\[\n(x - 2)(y - 2) = xy - 2x - 2y + 4\n\\]\n\nSo we can write:\n\n\\[\nx \\oplus y = (x - 2)(y - 2) + 2\n\\]\n\nLet:\n\n\\[\n\\varphi(x) = x - 2\n\\]\n\nThen:\n\n\\[\n\\varphi(x \\oplus y) = (x \\oplus y) - 2 = (x - 2)(y - 2) = \\varphi(x) \\cdot \\varphi(y)\n\\]\n\nThis shows that the operation \\(\\oplus\\) is equivalent to multiplication under the transformation \\(\\varphi\\).\n\n---\n\n### Step 2. Change of Variable\n\nLet:\n\n\\[\nb = a - 2 \\quad \\Rightarrow \\quad a = b + 2\n\\]\n\nThen:\n\n\\[\na \\oplus a = (b + 2) \\oplus (b + 2) = b^2 + 2\n\\]\n\nNow compute:\n\n\\[\na \\oplus (a \\oplus a) = a \\oplus (b^2 + 2) = b^3 + 2\n\\]\n\nAnd:\n\n\\[\na \\oplus (a \\oplus (a \\oplus a)) = a \\oplus (b^3 + 2) = b^4 + 2\n\\]\n\nWe are given:\n\n\\[\na \\oplus (a \\oplus (a \\oplus a)) = a\n\\]\n\nSubstituting:\n\n\\[\nb^4 + 2 = b + 2 \\quad \\Rightarrow \\quad b^4 = b\n\\]\n\n---\n\n### Step 3. Solve the Equation\n\n\\[\nb^4 - b = 0 \\quad \\Rightarrow \\quad b(b^3 - 1) = 0\n\\]\n\nSo:\n\n- \\( b = 0 \\)\n- \\( b^3 = 1 \\Rightarrow b = 1, \\omega, \\omega^2 \\), where \\(\\omega = e^{2\\pi i/3} = \\frac{-1 + i\\sqrt{3}}{2}\\) and \\(\\omega^2 = \\frac{-1 - i\\sqrt{3}}{2}\\)\n\n---\n\n### Step 4. Convert Back to \\(a\\)\n\nSince \\(a = b + 2\\), we get:\n\n- \\( b = 0 \\Rightarrow a = 2 \\)\n- \\( b = 1 \\Rightarrow a = 3 \\)\n- \\( b = \\omega \\Rightarrow a = 2 + \\omega = \\frac{3 + i\\sqrt{3}}{2} \\)\n- \\( b = \\omega^2 \\Rightarrow a = 2 + \\omega^2 = \\frac{3 - i\\sqrt{3}}{2} \\)\n\n---\n\n### ✅ Final Answer\n\n\\[\n\\boxed{2},\\quad \\boxed{3},\\quad \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}\n\\]": "\\boxed{2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}}",
    "### Step 1. Simplify the Operation\n\nThe operation is defined as:\n\n\\[\nx \\oplus y = xy - 2x - 2y + 6\n\\]\n\nNotice that:\n\n\\[\n(x - 2)(y - 2) = xy - 2x - 2y + 4\n\\]\n\nSo we can rewrite:\n\n\\[\nx \\oplus y = (x - 2)(y - 2) + 2\n\\]\n\n---\n\n### Step 2. Compute the Nested Expression\n\nWe want to find all complex numbers \\( a \\) such that:\n\n\\[\na \\oplus (a \\oplus (a \\oplus a)) = a\n\\]\n\nLet’s compute step by step:\n\n- **First step**:  \n  \\[\n  a \\oplus a = (a - 2)^2 + 2\n  \\]\n\n- **Second step**:  \n  \\[\n  a \\oplus (a \\oplus a) = (a - 2)^3 + 2\n  \\]\n\n- **Third step**:  \n  \\[\n  a \\oplus (a \\oplus (a \\oplus a)) = (a - 2)^4 + 2\n  \\]\n\nSo the equation becomes:\n\n\\[\n(a - 2)^4 + 2 = a\n\\]\n\n---\n\n### Step 3. Solve the Equation\n\nSubtract 2 from both sides:\n\n\\[\n(a - 2)^4 = a - 2\n\\]\n\nLet \\( b = a - 2 \\). Then:\n\n\\[\nb^4 = b \\quad \\Rightarrow \\quad b^4 - b = 0 \\quad \\Rightarrow \\quad b(b^3 - 1) = 0\n\\]\n\nSo:\n\n- \\( b = 0 \\)\n- \\( b^3 = 1 \\Rightarrow b = 1, \\omega, \\omega^2 \\), where \\( \\omega = \\frac{-1 + i\\sqrt{3}}{2} \\), \\( \\omega^2 = \\frac{-1 - i\\sqrt{3}}{2} \\)\n\nSince \\( a = b + 2 \\), we get:\n\n- \\( a = 2 \\)\n- \\( a = 3 \\)\n- \\( a = 2 + \\omega = \\frac{3 + i\\sqrt{3}}{2} \\)\n- \\( a = 2 + \\omega^2 = \\frac{3 - i\\sqrt{3}}{2} \\)\n\n---\n\n### ✅ Final Answer\n\n\\[\n\\boxed{2}, \\quad \\boxed{3}, \\quad \\boxed{\\frac{3 \\pm i\\sqrt{3}}{2}}\n\\]": "\\boxed{2,3,\\frac{3 + i\\sqrt{3}}{2}, \\frac{3 - i\\sqrt{3}}{2}}",
}


# -- src/matharena/parser.py --

APPROX_RE = re.compile(r"\\approx|≈|approximately|approx\.?|about", re.I)
EXACT_BOX_TOKENS = (r"\frac", r"\sqrt", r"\binom", "/", "^")
# SYMPY_LOCALS (needs sympy) is built by `_load_scorer_libs`, verbatim.


@total_ordering
class WarningType(Enum):
    """An enumeration for warning levels."""

    NONE = 0
    MINOR = 1
    POSSIBLE = 2
    MAJOR = 3

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            return self.value < other.value
        return self.value < other


def latex2sympy_fixed(latex: str):
    # if _integer is present, replace it with _{integer} for any integer
    latex = re.sub(r"_([0-9]+)", r"_{\1}", latex)
    latex_parsed = parse_latex(latex)
    # replace constants like pi and e with their numerical value
    known_constants = {"pi": sympy.pi, "e": sympy.E, "I": 1j, "i": 1j}

    # Replace any symbol in expr that is in our known_constants dictionary.
    expr = latex_parsed.xreplace({s: known_constants[s.name] for s in latex_parsed.free_symbols if s.name in known_constants})
    return expr


def remove_inner_boxed(match: str):
    """Removes inner `\boxed` or `\fbox` commands from a string.

    Args:
        match (str): The string to process.

    Returns:
        str: The string with inner `\boxed` or `\fbox` commands removed.
    """
    pattern = r"(\\boxed|\\fbox)\{((?:[^{}]|\{(?2)\})*)\}"
    matches = list(regex.finditer(pattern, match))
    if not matches:
        return match
    for m in matches:
        match = match.replace(m.group(0), m.group(2))
    return match


def find_last_boxed_content(text: str, list_answer: bool = False) -> Optional[str]:
    """Finds the content of the last `\boxed` or `\fbox` command in a string.

    Args:
        text (str): The string to search.
        list_answer (bool, optional): Whether to expect a list of answers. Defaults to False.

    Returns:
        tuple: A tuple containing the content of the last `\boxed` or `\fbox` command
            and a warning level.
    """
    pattern = r"(boxed|fbox)\{((?:[^{}]|\{(?2)\})*)\}"
    matches = list(regex.finditer(pattern, text))
    if not matches:
        return None, WarningType.NONE

    if len(matches) > 1 and list_answer:
        # find all boxed content on the same line (no \n in between) as the last boxed
        split_text = text.split("\n")
        for i in range(len(split_text) - 1, -1, -1):
            matches_line = list(regex.finditer(pattern, split_text[i]))
            if len(matches_line) > 0:
                # If a full list answer is boxed repeatedly on the final line,
                # joining all boxes duplicates it. Multiple scalar boxes are
                # still joined, e.g. \boxed{2}, \boxed{3}.
                if any("," in match.group(2) for match in matches_line):
                    returned_boxed = matches_line[-1].group(2)
                else:
                    returned_boxed = ",".join([match.group(2) for match in matches_line])
                return remove_inner_boxed(returned_boxed), WarningType.POSSIBLE

    selected_match = matches[-1]
    if len(matches) > 1 and should_prefer_previous_boxed_over_approximation(selected_match.group(2)):
        for match in reversed(matches[:-1]):
            if not contains_approximation(match.group(2)):
                selected_match = match
                break
    if len(matches) > 1 and is_decimal_approximation_box(selected_match.group(2)):
        for match in reversed(matches[:-1]):
            if looks_like_exact_boxed_expression(match.group(2)):
                selected_match = match
                break

    last_match = remove_inner_boxed(selected_match.group(2))
    return last_match, WarningType.NONE


def extract_boxed_answer(text: str, list_answer: bool = False) -> Optional[str]:
    """Extracts the content of the last `\boxed` or `\fbox` command in a string.

    Args:
        text (str): The string to search.
        list_answer (bool, optional): Whether to expect a list of answers. Defaults to False.

    Returns:
        tuple: A tuple containing the content of the last `\boxed` or `\fbox` command
            and a warning level.
    """
    answer, warning = find_last_boxed_content(text, list_answer)
    if answer is not None:
        return answer, warning
    else:
        return None, warning


def replace_and_or(s: str) -> str:
    """Replaces 'and' or 'or' with commas in a string.

    1) If 'and/or' (or their \text{} forms) is NOT right next to a comma
       (ignoring spaces) -> replace it by a single ','.
    2) Otherwise (comma already on at least one side) -> delete it.

    Args:
        s (str): The string to process.

    Returns:
        str: The processed string.
    """
    TOKEN = re.compile(
        r"""
        (?:\\text\s*\{\s*)?      # optional '\text{' and any leading blanks
        (and|or)                 # the word itself
        (?:\s*\})?               # optional closing '}' with any blanks
        """,
        re.I | re.VERBOSE,
    )
    # We build a fresh output string piece-by-piece so that each check
    # uses the **current** comma layout, not the one from the original text.
    out, idx = [], 0
    for m in TOKEN.finditer(s):
        start, end = m.span()
        # copy text *before* the token
        out.append(s[idx:start])

        # look to the left of the token, skipping blanks
        j = start - 1
        while j >= 0 and s[j].isspace():
            j -= 1
        comma_left = j >= 0 and s[j] == ","

        # look to the right of the token, skipping blanks
        k = end
        while k < len(s) and s[k].isspace():
            k += 1
        comma_right = k < len(s) and s[k] == ","

        # choose replacement
        out.append("" if (comma_left or comma_right) else ",")
        idx = end  # advance cursor

    out.append(s[idx:])  # tail of string
    return "".join(out)


def contains_approximation(s: str) -> bool:
    """Returns whether a boxed answer looks like a trailing approximation."""
    return APPROX_RE.search(s) is not None


def should_prefer_previous_boxed_over_approximation(s: str) -> bool:
    if not contains_approximation(s):
        return False

    prefix = APPROX_RE.split(s, maxsplit=1)[0].strip()
    if not prefix:
        return True
    if "=" in prefix or any(token in prefix for token in EXACT_BOX_TOKENS):
        return False
    return re.fullmatch(r"[\s$(){}\[\].,0-9+\-]+", prefix) is not None


def is_decimal_approximation_box(s: str) -> bool:
    """Returns whether a boxed value is only a decimal approximation."""
    s = s.replace(r"\displaystyle", "")
    s = s.replace("$", "").replace(",", "").strip()
    s = re.sub(r"\\[,;:! ]", "", s)
    s = re.sub(r"\s+", "", s)
    return re.fullmatch(r"[-+]?\d+\.\d+(?:\.\.\.)?", s) is not None


def looks_like_exact_boxed_expression(s: str) -> bool:
    """Returns whether a boxed expression is a plausible exact answer."""
    if contains_approximation(s) or is_decimal_approximation_box(s):
        return False
    return any(token in s for token in EXACT_BOX_TOKENS)


def split_top_level(s: str, delimiter: str) -> list[str]:
    """Splits on delimiters that are not inside braces or parentheses."""
    if delimiter != ",":
        return s.split(delimiter)

    parts = []
    start = 0
    depth = 0
    openers = "({["
    closers = ")}]"
    for i, char in enumerate(s):
        if char in openers:
            depth += 1
        elif char in closers and depth > 0:
            depth -= 1
        elif char == delimiter and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def expand_pm_list_terms(s: str) -> str:
    r"""Expands top-level list entries containing \pm into plus and minus entries."""
    if r"\pm" not in s:
        return s

    parts = split_top_level(s, ",")
    if len(parts) == 1:
        return s

    expanded = []
    for part in parts:
        if r"\pm" in part:
            expanded.append(part.replace(r"\pm", "+"))
            expanded.append(part.replace(r"\pm", "-"))
        else:
            expanded.append(part)
    return ",".join(expanded)


def canonicalize_frac_shorthand(s: str) -> str:
    """Normalizes common LaTeX fraction and binomial shorthands to braced form."""
    frac_cmd = r"(\\(?:dfrac|tfrac|frac))"
    atom = r"(\\[a-zA-Z]+|[A-Za-z0-9])"
    s = regex.sub(frac_cmd + r"\{((?:[^{}]|\{(?2)\})*)\}\s*" + atom, r"\1{\2}{\3}", s)
    s = re.sub(frac_cmd + r"\s*" + atom + r"\s*" + atom, r"\1{\2}{\3}", s)
    s = re.sub(frac_cmd + r"\s*\{([^{}]+)\}\s*" + atom, r"\1{\2}{\3}", s)
    s = re.sub(frac_cmd + r"\s*" + atom + r"\s*\{", r"\1{\2}{", s)
    s = re.sub(r"(\\binom)\s*" + atom + r"\s*" + atom, r"\1{\2}{\3}", s)
    return s


def strip_trailing_qualifiers(s: str) -> str:
    """Removes conditions/units/approximations appended after the answer."""
    for marker in [r"\qquad", r"\quad"]:
        idx = s.find(marker)
        if idx == -1:
            continue
        tail = s[idx + len(marker) :].lower()
        if any(
            token in tail
            for token in [
                r"\text",
                r"\ge",
                r"\le",
                r"\to",
                ">=",
                "<=",
                "approximately",
                "approx",
                "about",
                "where",
                " for ",
                " as ",
                " if ",
                " when ",
            ]
        ):
            return s[:idx]

    return re.sub(
        r"\s*\((?:[^()]*(?:\\ge|\\le|\\to|>=|<=|>|<|where|for|as|if|when)[^()]*)\)\s*$",
        "",
        s,
        flags=re.I,
    )


def extract_boxed_answer_parse(text: str, parse: bool = True, list_answer: bool = False, typed_delimiters: bool = True) -> Optional[int]:
    """Extracts and parses the content of the last `\boxed` or `\fbox` command.

    Args:
        text (str): The string to search.
        parse (bool, optional): Whether to parse the answer. Defaults to True.
        list_answer (bool, optional): Whether to expect a list of answers. Defaults to False.

    Returns:
        tuple: A tuple containing the parsed answer and a warning level.
    """
    answer, warning = extract_boxed_answer(text, list_answer)
    if answer is not None:
        if answer.count("=") > 1:
            warning = max(warning, WarningType.MAJOR)  # this is a major warning, we should not have more than one "="
        try:
            return sympy.Integer(int(answer)), warning
        except:  # noqa: E722
            # logger.info(f"Could not parse answer {answer} as integer")
            if parse:
                parsed_answer, warning = parse_answer(answer, list_answer=list_answer, typed_delimiters=typed_delimiters)
                return parsed_answer, warning
            return answer, warning
    return None, WarningType.MAJOR


def extract_last_integer(text: str) -> Optional[int]:
    """Extracts the last integer from a string.

    Args:
        text (str): The string to search.

    Returns:
        tuple: A tuple containing the last integer and a warning level.
    """
    pattern = r"\b\d+\b"
    matches = list(regex.finditer(pattern, text))
    if not matches:
        return None, WarningType.MAJOR
    try:
        return int(matches[-1].group()), WarningType.MAJOR
    except Exception as e:
        _log(f"Error extracting last integer: {e}")
        return None, WarningType.MAJOR


def extract_answer(text: str, strict_parsing: bool = True, parse: bool = True, list_answer: bool = False, typed_delimiters: bool = True):
    """Extracts and parses the final answer from a string.

    Args:
        text (str): The string to search.
        strict_parsing (bool, optional): Whether to use strict parsing. Defaults to True.
        parse (bool, optional): Whether to parse the answer. Defaults to True.
        list_answer (bool, optional): Whether to expect a list of answers. Defaults to False.

    Returns:
        tuple: A tuple containing the parsed answer and a warning level.
    """
    if text is None or len(text) == 0:
        return None, WarningType.MAJOR
    warning_old = WarningType.NONE
    if text in complete_mapper:
        text = complete_mapper[text]
        warning_old = WarningType.MAJOR
    text, warning = replace_unicode(text)
    warning = max(warning, warning_old)
    answer, warning_new = extract_boxed_answer_parse(text, parse, list_answer, typed_delimiters=typed_delimiters)
    if isinstance(answer, AnswerList) and len(answer.answers) == 1:
        answer = answer.answers[0]
    warning = max(warning, warning_new)
    if answer is not None or strict_parsing:
        return answer, warning

    return extract_last_integer(text)


def parse_answer(s: str, primitive_type: type = None, list_answer: bool = False, typed_delimiters: bool = True):
    """Parses a string into a mathematical expression.

    Args:
        s (str): The string to parse.
        primitive_type (type, optional): The primitive type to parse into. Defaults to None.
        list_answer (bool, optional): Whether to expect a list of answers. Defaults to False.

    Returns:
        tuple: A tuple containing the parsed answer and a warning level.
    """
    warning = WarningType.NONE
    if s in manual_mapper:
        _log(f"Applying manual parsing to {s}")
        s = manual_mapper[s]
        warning = WarningType.MAJOR
    if typed_delimiters:
        typed_output = parse_typed_delimited_answer(s, primitive_type=primitive_type)
        if typed_output is not None:
            return typed_output
    s = remove_invalid_characters(s)
    s = remove_outer_brackets(normalize_string(s, list_answer))
    # s = insert_implicit_mul(s)
    output, warning_new = ParseList.parse("(" + s + ")", primitive_type=primitive_type)
    warning = max(warning, warning_new)
    if output is None:
        _log(f"Could not parse {s}, returning None")
        return None, max(warning, WarningType.MAJOR)
    if len(output) == 1:
        output = output[0]

    if isinstance(output, (list, tuple)):
        output = AnswerList(output)
    return output, warning


def normalize_string(s, list_answer=False):
    """Normalizes a string for parsing.

    Args:
        s (str): The string to normalize.
        list_answer (bool, optional): Whether to expect a list of answers. Defaults to False.

    Returns:
        str: The normalized string.
    """
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\Bigl", "").replace(r"\Bigr", "")
    s = s.replace(r"\bigl", "").replace(r"\bigr", "")
    s = s.replace(r"\Big", "").replace(r"\big", "").replace(r"\Large", "").replace(r"\large", "")
    s = canonicalize_frac_shorthand(s)
    s = remove_aligns(s)
    s = s.replace("[", "(")
    s = s.replace("]", ")")
    s = s.replace("\\{", "(")  # sets will be converted to lists
    s = s.replace("\\}", ")")  # sets will be converted to lists
    s = s.replace("$", "")
    s = s.replace("\\ ", " ")
    # remove hline and vline
    s = s.replace(r"\hline", "")
    s = s.replace(r"\vline", "")
    s = s.replace("−", "-")
    s = s.replace("–", "-")
    s = s.replace("·", " \\cdot ")
    s = s.replace("^\\circ", " ")
    s = s.replace("^{\\circ}", " ")
    s = s.replace("\\displaystyle", "")
    s = s.replace("\\(", "(")
    s = s.replace("\\)", ")")
    s = s.replace("{,}", "")  # o4-mini does this
    # remove \\begin{anything} and \\end{anything}
    if s.endswith("."):
        s = s[:-1]

    if list_answer and s is not None:
        s = replace_and_or(s)
        s = expand_pm_list_terms(s)

    if not list_answer:
        # remove thousands separators without eating function/list commas like max(1,2s)
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
        s = s.replace("{,}", "")
    if list_answer:
        s = s.replace(";", ",")
        s = s.replace("{,}", ",")
    # if we see \sqrt 123ea pi\frac -> \sqrt{123ea}pi\frac
    if "\\sqrt " in s:
        s = re.sub(r"\\sqrt\s*([^\s{}]*)", r"\\sqrt{\1}", s)
    # remove everything that appears within \text{...}
    s = re.sub(r"\\text\{.*?\}", "", s)
    # replace \mathrm{...} with ...
    s = re.sub(r"\\mathrm\{(.*?)\}", r" \1 ", s)

    s = s.replace("F_{30}", "832040")  # Fibonacci number present in one problem
    if "\\approx" in s:
        s = s.split("\\approx")[0]
        if s.endswith("("):  # in case it was put in brackets
            s = s[:-1]
    if "=" in s:
        if list_answer:
            parts = split_top_level(s, ",")
            if len(parts) > 1:
                s = ",".join(part.split("=")[-1] for part in parts)
            else:
                s = s.split("=")[-1]
        else:
            s = s.split("=")[-1]
    s = strip_trailing_qualifiers(s)
    for relation in [r"\longrightarrow", r"\rightarrow", r"\to", r"\sim"]:
        if relation in s:
            s = s.split(relation)[-1]
    if r"\in" in s and list_answer:
        s = s.split(r"\in")[-1]

    s = re.sub(r"\s*\+\s*o\s*\([^)]*\)\s*$", "", s)
    s = re.sub(r"\s*\+\s*O\s*\([^)]*\)\s*$", "", s)
    s = s.replace(r"\qquad", " ").replace(r"\quad", " ")
    return strip(s)


def remove_outer_brackets(s):
    """Removes the outermost matching brackets from the string if they encompass the entire string.

    Parameters:
    s (str): The input string potentially wrapped with brackets.

    Returns:
    str: The string with the outermost brackets removed if they match and encompass the entire string.
    """
    while True:
        if not s:
            return s
        opening = s[0]
        closing = s[-1]

        if opening == "(" and closing == ")":
            count = 0
            matched = True
            for i, char in enumerate(s):
                if char == opening:
                    count += 1
                elif char == closing:
                    count -= 1
                if count == 0 and i != len(s) - 1:
                    matched = False
                    break

            if matched:
                s = s[1:-1]
                continue
        break

    return s


def parse_typed_delimited_answer(s: str, primitive_type: type = None):
    s = remove_invalid_characters(re.sub(r"\\(?:left|right|Bigl|Bigr|bigl|bigr)", "", s))
    if "=" in s:
        s = s.split("=")[-1]
    s = strip(s)
    if s.startswith(r"\{") and s.endswith(r"\}"):
        kind, inner, brackets, unordered, accepts_bare_list = "set", s[2:-2], ("{", "}"), True, True
    elif len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        parts = split_top_level(s[1:-1], ",")
        if len(parts) < 2:
            return None
        if (s[0] == "[" or s[-1] == "]") and len(parts) == 2:
            kind, unordered, accepts_bare_list = "interval", False, False
        else:
            kind, unordered, accepts_bare_list = "tuple", False, True
        inner, brackets = s[1:-1], (s[0], s[-1])
    else:
        return None

    parts = split_top_level(inner, ",")
    parsed_parts, warning = [], WarningType.NONE
    for part in parts:
        parsed, new_warning = parse_answer(part, primitive_type=primitive_type)
        if parsed is None:
            return None, max(warning, WarningType.MAJOR)
        parsed_parts.append(parsed)
        warning = max(warning, new_warning)
    return DelimitedAnswer(kind, parsed_parts, brackets, unordered, accepts_bare_list), warning


def remove_aligns(s: str) -> str:
    """Removes `\\begin{align}` and `\\end{align}` environments from a string.

    Args:
        s (str): The string to process.

    Returns:
        str: The processed string.
    """
    # This pattern captures:
    #   \begin{align followed by any non-} characters (like align*, alignat, etc.)
    #   then any content (non-greedily) up to
    #   \\end{align...} with the same "align" prefix
    pattern = r"\\begin{align[^}]*}(.*?)\\end{align[^}]*}"

    # Use a callback to remove '&' from the matched group before returning it
    return re.sub(pattern, lambda m: m.group(1).replace("&", "").replace("\\\\", ""), s, flags=re.DOTALL)


def replace_unicode(text: str) -> str:
    """Replaces unicode characters with their LaTeX equivalents.

    Args:
        text (str): The string to process.

    Returns:
        tuple: A tuple containing the processed string and a warning level.
    """
    text_old = text
    for old, new in {
        "\u23a7": r"\boxed{",
        "\u23ab": r"}",
        "\n\u2502": r"\boxed{",
        "\u2502": r"}",
        "\n\u2503": r"\boxed{",
        "\u2503": r"}",
        "\n\uf8f0": r"\boxed{",
        "\uf8fb": r"}",
        "<|begin_of_box|>": r"\boxed{",
        "<|end_of_box|>": r"}",
    }.items():
        text = text.replace(old, new)
    warning = WarningType.NONE if text == text_old else WarningType.POSSIBLE
    for old, new in {
        "\u221a": r"\sqrt",
        "\u00d7": r"\cdot",
        "\u202f": r" ",
        "\u2212": "-",
        "\u03c0": r"\pi",
        "\u00b1": r"\pm",
    }.items():
        text = text.replace(old, new)
    return text, warning


def remove_invalid_characters(text):
    """Removes invalid characters from a string.

    Args:
        text (str): The string to process.

    Returns:
        str: The processed string.
    """
    return re.sub(r"\\[;:,!]", "", text)


def strip(s: str):
    s = s.strip()
    # be careful with this, it can also remove the "\" in "\begin" if just done with strip
    while s.startswith(r"\n"):
        s = s[2:]
    while s.endswith(r"\n"):
        s = s[:-2]
    while s.startswith("\\ "):
        s = s[2:]
    # if s starts with any thing of the form \\\ and then a bracket, or \\\n and then a bracket, remove it
    while re.match(r"\\{2,}\n?\(", s):
        s = s[3:]
    return s


def split_multiletter_symbols(expr):
    reps = {}
    for s in list(expr.free_symbols):
        name = s.name
        if name.isalpha() and len(name) > 1 and not all(ch in "ABCDE" for ch in name):
            reps[s] = Mul(*[Symbol(ch) for ch in name])
    return expr.xreplace(reps)


def _typed_element_equal(left, right):
    try:
        if left == right:
            return True
    except Exception:
        pass
    return check_answers(left, right)


def _typed_sequence_equal(left, right, unordered=False):
    if len(left) != len(right):
        return False
    if not unordered:
        return all(_typed_element_equal(a, b) for a, b in zip(left, right))
    matched = set()
    for answer in left:
        for i, other in enumerate(right):
            if i not in matched and _typed_element_equal(answer, other):
                matched.add(i)
                break
        else:
            return False
    return True


class DelimitedAnswer:
    def __init__(self, kind, answers, brackets, unordered=False, accepts_bare_list=True):
        self.kind = kind
        self.answers = list(answers)
        self.brackets = brackets
        self.unordered = unordered
        self.accepts_bare_list = accepts_bare_list
        if kind == "interval":
            self.left, self.right = self.answers
            self.left_closed = brackets[0] == "["
            self.right_closed = brackets[1] == "]"

    def equals(self, other):
        if isinstance(other, DelimitedAnswer):
            if (self.kind, self.brackets) != (other.kind, other.brackets):
                return False
            other = other.answers
        elif self.accepts_bare_list and isinstance(other, AnswerList):
            other = other.answers
        elif not (self.accepts_bare_list and isinstance(other, (list, tuple))):
            return False
        return _typed_sequence_equal(self.answers, other, unordered=self.unordered)

    def __str__(self):
        left, right = self.brackets
        return left + ",".join(str(ans) for ans in self.answers) + right

    def __len__(self):
        return len(self.answers)

    def __iter__(self):
        return iter(self.answers)


TYPED_DELIMITED_ANSWER_TYPES = (DelimitedAnswer,)


def check_answers(ans1, ans2):
    """Checks if two answers are equal.

    Args:
        ans1: The first answer.
        ans2: The second answer.

    Returns:
        bool: True if the answers are equal, False otherwise.
    """
    if ans1 is None or ans2 is None:
        return False
    if isinstance(ans2, TYPED_DELIMITED_ANSWER_TYPES):
        return bool(ans2.equals(ans1))
    if isinstance(ans1, TYPED_DELIMITED_ANSWER_TYPES):
        return bool(ans1.equals(ans2))
    if (type(ans1) in [list, AnswerList]) != (type(ans2) in [list, AnswerList]):
        return False
    try:
        if not (hasattr(ans1, "equals") and callable(ans1.equals)) or not (hasattr(ans2, "equals") and callable(ans2.equals)):
            if isinstance(ans1, str) or isinstance(ans2, str):
                # sympy check equality
                return bool(ans1 == ans2)

            # do approximate equal here
            err = abs(N(ans1 - ans2))
            # Exact equality includes 0 == 0, for which relative error
            # would otherwise divide by zero and produce NaN.
            if err == 0:
                return True
            if err < 1e-10 and err / max(abs(N(ans1)), abs(N(ans2))) < 1e-10:
                return True
            return False

        if not isinstance(ans1, AnswerList):
            ans1 = split_multiletter_symbols(ans1)
        if not isinstance(ans2, AnswerList):
            ans2 = split_multiletter_symbols(ans2)
        return bool(ans1.equals(ans2))
    except Exception as e:
        _log(f"Error comparing answers {ans1} and {ans2}: {e}")
        return False


class AnswerList:
    """A class for representing a list of answers."""

    def __init__(self, answers: list[Any]):
        """Initializes the AnswerList.

        Args:
            answers (list[Any]): A list of answers.
        """
        if not isinstance(answers, (list, tuple)):
            raise ValueError(f"Expected passed answers to be list or tuple, received {type(answers)}")

        valid_answers = []
        for answer in answers:
            if bool(re.search(r"\d", str(answer))):
                valid_answers.append(answer)
            else:
                _log(f"Could not find any numbers in {answer}, removed from list")

        self.answers = list(valid_answers)

    def equals(self, other: list[Any]):
        """Checks if this AnswerList is equal to another list of answers.

        Args:
            other (list[Any]): The other list of answers.

        Returns:
            bool: True if the lists are equal, False otherwise.
        """
        if len(self.answers) != len(other):
            # logger.info(f"Lists {self.answers} and {other} do not have the same length.")
            return False

        match_ids = set()
        for ans1 in self.answers:
            match_found = False
            for i, ans2 in enumerate(other):
                if i not in match_ids and check_answers(ans1, ans2):
                    match_ids.add(i)
                    match_found = True
                    break
            if not match_found:
                # logger.info(f"Could not find a match for element {ans1} in {other}")
                return False
        return True

    def __str__(self):
        return "[" + ",".join(str(ans) for ans in self.answers) + "]"

    def __len__(self):
        return len(self.answers)

    def __iter__(self):
        return iter(self.answers)


class ParseObject:
    """A base class for parsing objects."""

    @classmethod
    def is_at_start(cls, string):
        """Checks if the object is at the start of a string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the object is at the start of the string, False otherwise.
        """
        return False

    @classmethod
    def is_complete(cls, string):
        """Checks if the object is complete in a string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the object is complete in the string, False otherwise.
        """
        return string.count("{") == string.count("}") and string.count("(") == string.count(")")

    @classmethod
    def is_finished(cls, string):
        """Checks if the object is finished in a string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the object is finished in the string, False otherwise.
        """
        return True

    @classmethod
    def parse(cls, string):
        """Parses a string into an object.

        Args:
            string (str): The string to parse.

        Raises:
            NotImplementedError: If the method is not implemented by a subclass.
        """
        raise NotImplementedError


class ParsePrimitive(ParseObject):
    """A class for parsing primitive types."""

    @staticmethod
    def _rewrite_latex(latex_str, brace_digits=False):
        if brace_digits:
            latex_str = re.sub(r"\{(\d+)\}", r"(\1)", latex_str)
        latex_str = re.sub(r"\\lfloor\s*(.*?)\s*\\rfloor", r"floor(\1)", latex_str)
        latex_str = re.sub(r"\\lceil\s*(.*?)\s*\\rceil", r"ceiling(\1)", latex_str)
        latex_str = re.sub(r"\\*(?:dfrac|tfrac|frac)\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", latex_str)
        latex_str = re.sub(r"\\*binom\{([^{}]*)\}\{([^{}]*)\}", r"binomial(\1, \2)", latex_str)
        latex_str = re.sub(r"\\*sqrt\[(.*?)\]\{(.*?)\}", r"(\2)**(1/(\1))", latex_str)
        latex_str = re.sub(r"\\*sqrt\((\d+)\)\{([^{}]*)\}", r"(\2)**(1/(\1))", latex_str)
        latex_str = re.sub(r"\\*sqrt\{(.*?)\}", r"(\1)**(1/2)", latex_str)
        latex_str = latex_str.replace("^", "**")
        latex_str = latex_str.replace("\\cdot", "*").replace("\\times", "*")
        latex_str = latex_str.replace("\\pi", " pi ").replace("\\e", " E ").replace("\\i", " I ")
        return re.sub(r"\bi\b", "I", latex_str)

    @classmethod
    def parse(cls, string, primitive_type):
        """Parses a string into a primitive type.

        Args:
            string (str): The string to parse.
            primitive_type (type): The primitive type to parse into.

        Returns:
            tuple: A tuple containing the parsed primitive and a warning level.
        """
        warning = WarningType.NONE
        string = canonicalize_frac_shorthand(string)
        # Integer
        if string.isdigit():
            if primitive_type == Fraction:
                return Fraction(int(string), 1)
            return int(string), warning
        # Float
        try:
            float_string = float(string)
            if int(float_string) == float_string:
                if primitive_type == Fraction:
                    return Fraction(int(float_string), 1)
                return int(float_string), warning
            return float_string, warning
        except (ValueError, OverflowError):
            # logger.info(f"Couldn't configure floating point to fraction for {string}")
            pass
        # Expression
        if bool(re.search(r"sqrt(\d+)", string)):
            string = re.sub(r"sqrt(\d+)", r"sqrt{\1}", string)
        if bool(re.search(r"frac(\d)", string)):
            string = re.sub(r"frac(\d)", r"frac{\1}", string)
        try:
            latex_str = string
            for _ in range(5):
                init_str = latex_str
                latex_str = cls._rewrite_latex(latex_str)
                if init_str == latex_str:
                    break

            for _ in range(5):
                init_str = latex_str
                latex_str = cls._rewrite_latex(latex_str, brace_digits=True)
                if init_str == latex_str:
                    break

            # Handle implcit multiplication
            latex_str = re.sub(r"(\d|(?<![a-zA-Z])[a-zA-Z]{1,2}(?![a-zA-Z]))\(", r"\1*(", latex_str)
            latex_str = re.sub(r"\)(\d|(?<![a-zA-Z])[a-zA-Z]{1,2}(?![a-zA-Z]))", r")*\1", latex_str)
            latex_str = re.sub(r"(?<=\d)((?<![a-zA-Z])[a-zA-Z]{1,2}(?![a-zA-Z]))", r"*\1", latex_str)
            latex_str = re.sub(r"((?<![a-zA-Z])[a-zA-Z]{1,2}(?![a-zA-Z]))(?=\d)", r"\1*", latex_str)
            latex_str = re.sub(r"\)\s*\(", r")*(", latex_str)
            latex_str = re.sub(r"\{([^{}]*)\}", lambda m: "[" + m.group(1).replace(",", ", ") + "]", latex_str)

            if latex_str == "None":
                string = sympy.core.symbol.Symbol("None")
            else:
                string = sympy.sympify(latex_str, locals=SYMPY_LOCALS)
        except Exception as e:
            try:
                string_no_eq = string
                if "=" in string_no_eq:
                    # rfind is used to remove the last occurence of "="
                    string_no_eq = string_no_eq[string_no_eq.rfind("=") + 1 :]
                output_val = latex2sympy_fixed(string_no_eq)
                # print complex and real part separately

                try:
                    simplified = simplify(output_val)
                    if simplified.is_integer:
                        return int(simplified), warning
                    if isinstance(simplified, sympy.Rational):
                        return simplified, warning
                    float_val = float(N(output_val, 101))
                    if float("inf") == float_val or float("-inf") == float_val:
                        return int(N(latex2sympy_fixed(string_no_eq), 50001)), warning  # important for large ints
                    return float_val, warning
                except:  # noqa: E722
                    try:
                        complex_val = complex(N(output_val, 101))
                        return complex_val, warning
                    except:  # noqa: E722
                        return output_val, warning
            except Exception as e:
                _log(f"Error: Custom parsing error {e}, {string_no_eq}")
                warning = max(warning, WarningType.MAJOR)
                return None, warning

        return string, warning

    @classmethod
    def is_at_start(cls, string):
        return True


class ParseList(ParseObject):
    """A class for parsing lists."""

    @classmethod
    def is_at_start(cls, string):
        """Checks if the object is at the start of a string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the object is at the start of the string, False otherwise.
        """
        return string.startswith(r"(")

    @classmethod
    def is_finished(cls, string):
        """Checks if the object is finished in a string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the object is finished in the string, False otherwise.
        """
        # safe condition for finishing a list
        return string.strip().strip(",").endswith(")")

    @classmethod
    def is_complete(cls, string):
        """Checks if the object is complete in a string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the object is complete in the string, False otherwise.
        """
        return string.count("(") == string.count(")")

    @classmethod
    def never_zero_count(cls, string):
        """Checks if the parenthesis count never reaches zero before the end of the string.

        Args:
            string (str): The string to check.

        Returns:
            bool: True if the parenthesis count never reaches zero, False otherwise.
        """
        # says wheter count "(" - count ")" for every string[:i] is never zero
        count = 0
        ever_zero = False
        for char in string:
            if char == "(":
                count += 1
            if char == ")":
                count -= 1
            if count == 0:
                ever_zero = True
        return not ever_zero

    @classmethod
    def parse(cls, string, delimiter=[r"\n", ","], primitive_type=None, depth=0):
        """Parses a string into a list.

        Args:
            string (str): The string to parse.
            delimiter (list[str], optional): The delimiter to use. Defaults to [r"\n", ","].
            primitive_type (type, optional): The primitive type to parse into. Defaults to None.
            depth (int, optional): The recursion depth. Defaults to 0.

        Returns:
            tuple: A tuple containing the parsed list and a warning level.
        """
        if isinstance(delimiter, str):
            delimiter = [delimiter]
        output = []
        if not string.startswith("("):
            return None
        string = string.strip().strip(",")
        if cls.never_zero_count(string[:-1]):
            string = string[1:-1]
        string = strip(string)
        used_delim = delimiter[0]
        if not any(len(split_top_level(string, delim)) > 1 for delim in delimiter):
            parsed, warning = ParsePrimitive.parse(string, primitive_type=primitive_type)
            return [parsed], warning
        for delim in delimiter:
            comma_separated = split_top_level(string, delim)
            if len(comma_separated) > 1:
                used_delim = delim
                break
        warning = WarningType.NONE
        while len(string) > 0:
            previous_string = string
            comma_separated = split_top_level(string, used_delim)
            allowed_objects = [ParseList, ParsePrimitive]
            if depth > 50:
                allowed_objects = [ParsePrimitive]
            for obj in allowed_objects:
                if obj.is_at_start(strip(string)):
                    current_index = 1
                    segment = strip(used_delim.join(comma_separated[:current_index]))
                    while not obj.is_complete(segment) or not obj.is_finished(segment):
                        current_index += 1
                        if current_index >= len(comma_separated):
                            break
                        segment = strip(used_delim.join(comma_separated[:current_index]))
                    if not obj.is_complete(segment) or not obj.is_finished(segment):
                        continue

                    if obj == ParseList:
                        parsed, new_warning = obj.parse(segment, primitive_type=primitive_type, depth=depth + 1)
                    else:
                        parsed, new_warning = obj.parse(segment, primitive_type=primitive_type)
                    warning = max(warning, new_warning)
                    output.append(parsed)
                    string = strip(used_delim.join(comma_separated[current_index:]))
                    break
            if previous_string == string:
                if depth > 50:
                    _log(f"Response {string} reached depth > 50")
                    raise ValueError(f"Failed to parse '{string}'")
                return None, WarningType.MAJOR
        return output, warning


# -- src/matharena/grader.py (FA path of extract_and_grade and its warning helpers) --


def extract_numbers(text):
    """
    Extract numbers from the text.

    Args:
        text (str): The text to extract numbers from.

    Returns:
        list: A list of tuples, where each tuple contains the number string,
              start index, and end index.
    """
    # This regex handles integers and decimals.
    pattern = r"(?<!\w)(-?\d+(?:\.\d+)?)(?!\w)"
    return [(m.group(), m.start(), m.end()) for m in re.finditer(pattern, text)]


def check_number_proximity_any_order(gold, model, threshold=20):
    """
    Check if the numbers from the gold answer appear close together
    in the model answer, regardless of their order.

    The function finds the smallest window in the model answer that contains
    at least one occurrence of each number from the gold answer. If the span
    of that window is less than or equal to the threshold, we flag it.

    Args:
        gold (str): The gold answer.
        model (str): The model's answer.
        threshold (int, optional): The proximity threshold. Defaults to 20.

    Returns:
        bool: True if the numbers are close together, False otherwise.
    """
    if len(gold) < 5:  # too easy, let's not do this
        return False
    gold_numbers = extract_numbers(str(gold))
    if not gold_numbers:
        return False  # Nothing to check if no numbers in the gold answer.

    threshold = max(2 * len(str(gold)), threshold)

    # We assume each number is considered only once.
    gold_set = set(num for num, _, _ in gold_numbers)

    model_numbers = extract_numbers(model)
    if not model_numbers:
        return False  # No numbers in model answer.

    # Gather occurrences of gold numbers in the model answer: (position, number)
    occurrences = [(start, num) for num, start, _ in model_numbers if num in gold_set]
    if not occurrences:
        return False  # None of the gold numbers appear in the model answer.

    # Sort occurrences by their position in the text.
    occurrences.sort(key=lambda x: x[0])

    # Use a sliding window to find the minimal span that covers all gold numbers.
    count = defaultdict(int)
    have = 0
    need = len(gold_set)
    min_window = float("inf")
    left = 0

    for right in range(len(occurrences)):
        pos_right, num_right = occurrences[right]
        count[num_right] += 1
        if count[num_right] == 1:  # first time this gold number appears in the window
            have += 1

        # Once the window covers all gold numbers, try to shrink it from the left.
        while have == need and left <= right:
            pos_left, num_left = occurrences[left]
            window_span = pos_right - pos_left
            if window_span < min_window:
                min_window = window_span
            # Move the left pointer; if removing this occurrence loses a needed number, update 'have'
            count[num_left] -= 1
            if count[num_left] == 0:
                have -= 1
            left += 1

    return min_window <= threshold


def check_all_numbers(text, gold_answer):
    """
    Check if any number in the text matches the gold answer.

    Args:
        text (str): The text to check.
        gold_answer (str): The gold answer.

    Returns:
        bool: True if a matching number is found, False otherwise.
    """
    if extract_answer(text, strict_parsing=True)[0] is not None:
        return False
    numbers = re.findall(r"\d+", text)
    return any(num == gold_answer for num in numbers)


def check_output_length(length):
    """
    Check if the output length is a power of 2 or 10 times a power of 2.

    Args:
        length (int): The length of the output.

    Returns:
        bool: True if the length is suspicious, False otherwise.
    """
    if length < 1000:
        return False
    if length % 1000 == 0:
        return True
    while length % 10 == 0 and length > 1:
        length /= 10
    while length % 2 == 0 and length > 1:
        length /= 2
    return length == 1


def extract_and_grade(messages, output_tokens, gold_answer, competition_config, problem=None, debug_info=""):
    """
    Grade the model's messages against the gold answer.

    Args:
        messages (list): The list of message dictionaries from the model (clean format).
        gold_answer (str): The gold answer as string.

    Returns:
        tuple: (answer, is_correct, warning)
    """

    is_final_answer = competition_config.get("final_answer", True)
    is_lean_comp = competition_config.get("lean", False)
    use_strict_parsing = competition_config.get("strict_parsing", False)
    use_exact_match = competition_config.get("exact_match_parsing", False)
    use_typed_delimiters = competition_config.get("typed_delimited_answers", True)

    is_broken, reason = is_conversation_broken(messages)
    if is_broken:
        raise ValueError(f"Message list is broken: {reason}")

    if competition_config.get("grading") == "answer_judge":
        raise ValueError("This competition uses answer judging; run scripts/judge/judge.py instead of the parser.")

    if is_lean_comp:  # not transcribed: no Lean competition is part of this adapter
        raise ValueError("Lean grading (grade_lean_submission) is not part of the matharena adapter")

    gold_answer_is_list = is_final_answer and "," in gold_answer

    last_message = messages[-1]["content"]
    if use_exact_match:
        model_answer, warning = extract_boxed_answer(last_message, list_answer=gold_answer_is_list)
    else:
        model_answer, warning = extract_answer(
            last_message,
            strict_parsing=use_strict_parsing,
            parse=True,
            list_answer=gold_answer_is_list,
            typed_delimiters=use_typed_delimiters,
        )

    if gold_answer.startswith("hash:"):  # not transcribed: Project Euler only; `read` rejects such golds
        raise ValueError("hashed gold answers (check_hash_match) are not part of the matharena adapter")

    if use_exact_match:
        gold_is_int = re.fullmatch(r"\s*-?\d+\s*", str(gold_answer)) is not None

        def _normalize_exact_match(s):
            normalized = s.lower()
            if gold_is_int:
                normalized = re.sub(r"[a-z]", "", normalized)
                normalized = re.sub(r"[^0-9-]+", "", normalized)
            else:
                normalized = re.sub(r"[^a-z0-9]+", "", normalized)
            return normalized

        if model_answer is None:
            is_correct = False
        else:
            is_correct = _normalize_exact_match(str(model_answer)) == _normalize_exact_match(str(gold_answer))
    else:
        typed_gold_answer, _ = parse_answer(gold_answer, list_answer=gold_answer_is_list, typed_delimiters=use_typed_delimiters)
        is_correct = check_answers(model_answer, typed_gold_answer)

    if not is_correct and check_output_length(output_tokens):
        _log(f"[{debug_info}] Model output length {output_tokens} is of the form 10**k * 2**n. This might indicate it hit the token limit.")
        warning = WarningType.MINOR  # model just didn't have time, any error could have been caused by this
    elif not is_correct and not use_exact_match and check_all_numbers(last_message, gold_answer):
        _log(
            f"[{debug_info}] Model answer: {model_answer} is not equal to gold answer: {gold_answer} even though model output contains the gold answer."
        )
        warning = max(warning, WarningType.POSSIBLE)
    elif not is_correct and check_number_proximity_any_order(gold_answer, last_message):
        _log(f"[{debug_info}] Numbers appearing in gold answer appear close together in model answer, but answer was incorrect.")
        warning = max(warning, WarningType.POSSIBLE)
    elif len(last_message) == 0:
        _log(f"[{debug_info}] Empty message found.")
        warning = WarningType.MAJOR
    return model_answer, is_correct, warning.value


# -- src/matharena/utils.py --


def is_conversation_broken(msg_list):
    """
    Checks if a list of messages is obviously broken (no last nonempty assistant message).
    Usually this means this should be deleted and retried.
    """
    if len(msg_list) == 0:
        return True, "Empty message list"
    last_msg = msg_list[-1]
    if last_msg["role"] != "assistant":
        return True, "Last message is not from assistant"
    if last_msg.get("type", "response") != "response":
        return True, "Last message is not a response"
    return False, ""


# -- Bounded, sandboxed grading worker -----------------------------------------------------------------------------

GRADE_TIMEOUT_S = 30.0
"""Wall-clock budget for one reply (extraction, parsing and comparison); real replies take well under a second."""
_WORKER_START_TIMEOUT_S = 120.0
_WORKER_EXTRA_MEMORY = 2 * 1024**3
"""Address space a worker may add to what it holds after start-up."""
_CPU_BACKSTOP_S = 120
"""CPU-time limit of the child grading one reply, so its computation dies even if every parent is gone."""
_SERVER_GRACE_S = 30.0
"""How much longer than the per-reply deadline this process waits before it kills the whole worker."""
REQUIRE_SANDBOX = True
"""Grade inside Bubblewrap. Only tests that replay benign golden vectors on a host without bwrap turn it off."""
_WORKER_BOOT = """
import sys, types
# Stand-in parent packages: import this module and the core modules it needs, not all registered benchmarks.
for name, path in (("benchrunner", sys.argv[1]), ("benchrunner.sets", sys.argv[2])):
    module = types.ModuleType(name)
    module.__path__ = [path]
    sys.modules[name] = module
from benchrunner.sets.matharena import _serve_worker
_serve_worker()
"""


def _upstream_verdict(reply: str, gold: str, strict_parsing: bool) -> bool:
    """`extract_and_grade` on the conversation upstream's runner builds for a pure model solver (worker side)."""
    messages = [{"role": "user", "content": ""}, {"role": "assistant", "type": "response", "content": reply}]
    # output_tokens only selects which warning upstream logs; the verdict never depends on it.
    _, is_correct, _ = extract_and_grade(messages, 0, gold, {"strict_parsing": strict_parsing})
    return bool(is_correct)


def _readable(fd: int, timeout: float) -> bool:
    """Wait up to `timeout` seconds for `fd` to have data or reach EOF (poll: no FD_SETSIZE limit, unlike select)."""
    if timeout <= 0:
        return False
    poller = select.poll()
    poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    return bool(poller.poll(timeout * 1000))


def _sandbox_prefix() -> list[str]:
    """Networkless, read-only sandbox prefix (`bwrap` on Linux, Seatbelt `sandbox-exec` on macOS)."""
    from .. import sandbox

    problem = sandbox.isolation_problem()
    if problem:
        raise Misconfigured(
            "matharena: upstream's grader runs reply text as Python (sympy.sympify), so BenchRunner grades it inside "
            f"a sandbox; {problem}"
        )
    ro_paths = [*sandbox.python_runtime_roots(), Path(__file__).resolve().parent.parent]
    return sandbox.isolate_command(
        [],
        root=None,
        ro_paths=ro_paths,
        env={"HOME": "/nonexistent"},
        chdir="/",
        allow_tmp=False,
    )


def _worker_argv(tag: str) -> list[str]:
    package = Path(__file__).resolve().parent
    command = [sys.executable, "-I", "-c", _WORKER_BOOT, str(package.parent), str(package), tag]
    return [*_sandbox_prefix(), *command] if REQUIRE_SANDBOX else command


class _Worker:
    """One grading process: newline-delimited JSON requests on stdin, one reply line per request on stdout."""

    def __init__(self) -> None:
        from ..sandbox import worker_env

        self.tag = f"matharena-worker-{secrets.token_hex(6)}"
        self.proc = _SPAWNER.submit(
            subprocess.Popen,
            _worker_argv(self.tag),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=worker_env(),
            cwd="/",
            start_new_session=True,
        ).result()
        self._buf = b""
        line = self._read_line(_WORKER_START_TIMEOUT_S)
        hello = json.loads(line) if line else {}
        if hello.get("ready"):
            assert self.proc.stderr is not None
            self.proc.stderr.close()  # a grading reply's output must not fill a pipe nobody reads
            return
        with contextlib.suppress(OSError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.wait()
        detail = b""
        if self.proc.stderr is not None and _readable(self.proc.stderr.fileno(), 5.0):
            detail = os.read(self.proc.stderr.fileno(), 4000)
        self.kill()
        if "misconfigured" in hello:
            raise Misconfigured(hello["misconfigured"])
        message = detail.decode("utf-8", "replace").strip() or "no handshake"
        raise Misconfigured(f"matharena: the grading worker did not start: {message}")

    def _read_line(self, timeout: float) -> str | None:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            if not _readable(fd, deadline - time.monotonic()):
                return None
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                return None
            self._buf += chunk
            if len(self._buf) > 1 << 20:  # replies are one short JSON line
                return None
        line, _, self._buf = self._buf.partition(b"\n")
        return line.decode("utf-8")

    def call(self, request: Mapping[str, Any], timeout: float) -> dict[str, Any] | None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError:
            return {"gone": True}  # dead before it read the request
        line = self._read_line(timeout)
        if line is None:
            return {"died": True} if self.proc.poll() is not None else None
        return json.loads(line)

    def kill(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            self.proc.kill()
        self.proc.wait()
        # Processes inside the sandbox are not this process's children: wait (bounded) until the kernel has removed
        # every member of the worker's process group, so a killed worker leaves nothing behind when this returns.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                os.killpg(self.proc.pid, 0)
            except OSError:
                break
            time.sleep(0.01)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        with _POOL_LOCK:
            _ALL_WORKERS.discard(self)


_SPAWNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="matharena-spawn")
"""Starts every worker from one long-lived thread. bwrap's --die-with-parent (PR_SET_PDEATHSIG) fires when the thread
that forked it exits, so a worker started from a short-lived grading thread would die with that thread."""
_POOL_LOCK = threading.Lock()
_IDLE_WORKERS: list[_Worker] = []
_ALL_WORKERS: set[_Worker] = set()


@atexit.register
def _stop_workers() -> None:
    with _POOL_LOCK:
        workers = list(_ALL_WORKERS)
        _IDLE_WORKERS.clear()
    for worker in workers:
        worker.kill()


def _idle_worker() -> _Worker | None:
    while True:
        with _POOL_LOCK:
            worker = _IDLE_WORKERS.pop() if _IDLE_WORKERS else None
        if worker is None or worker.proc.poll() is None:
            return worker
        worker.kill()  # died while idle: reap it and whatever is left of its process group


def upstream_verdict(reply: str, gold: str, strict_parsing: bool, *, timeout: float | None = None) -> bool:
    """Upstream's `is_correct` for `reply`, computed in a bounded worker. Raises ScoringError when it cannot be had."""
    timeout = GRADE_TIMEOUT_S if timeout is None else timeout
    request = {"reply": reply, "gold": gold, "strict_parsing": strict_parsing, "timeout": timeout}
    for _ in range(3):
        worker = _idle_worker()
        if worker is None:
            worker = _Worker()
            with _POOL_LOCK:
                _ALL_WORKERS.add(worker)
        result = worker.call(request, timeout + _SERVER_GRACE_S)
        if result is None or not result.get("gone"):
            break
        worker.kill()  # it died while idle and never saw this reply: grade it on another worker
    if result is None or result.get("died") or result.get("gone"):
        worker.kill()
        if result is None:
            raise ScoringError(f"matharena: the grading worker did not answer within {timeout + _SERVER_GRACE_S:g} s and was killed")
        raise ScoringError("matharena: the grading worker died while grading this reply")
    with _POOL_LOCK:
        _IDLE_WORKERS.append(worker)
    if "value" in result:
        return bool(result["value"])
    if "misconfigured" in result:
        raise Misconfigured(result["misconfigured"])
    if result.get("timeout"):
        raise ScoringError(f"matharena: grading this reply took longer than {timeout:g} s (upstream sets no limit)")
    if result.get("exhausted"):
        raise ScoringError("matharena: grading this reply ran out of memory (upstream sets no limit)")
    if result.get("crashed"):
        raise ScoringError("matharena: the process grading this reply ended without a verdict (crash, CPU limit or exit)")
    raise ScoringError(f"matharena: upstream's grader raised on this reply ({result.get('error', '?')}); upstream records no run")


def _grade_child(request: Mapping[str, Any], memory_hit: list[bool]) -> dict[str, Any]:
    """Runs in a forked child of the worker: one reply under hard limits; the worker itself never runs reply code."""
    import resource

    if sys.platform != "darwin":
        with contextlib.suppress(OSError, ValueError, IndexError):
            vm_bytes = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
            cap = vm_bytes + _WORKER_EXTRA_MEMORY
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))  # no new processes or threads
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU_BACKSTOP_S, _CPU_BACKSTOP_S + 5))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # no file writes (pipes are not files)
    memory_hit[0] = False
    try:
        value = _upstream_verdict(str(request["reply"]), str(request["gold"]), bool(request["strict_parsing"]))
        return {"exhausted": True} if memory_hit[0] else {"value": value}
    except MemoryError:
        return {"exhausted": True}
    except Exception as exc:
        return {"exhausted": True} if memory_hit[0] else {"error": f"{type(exc).__name__}: {exc}"[:500]}


def _child_result(result: Any) -> dict[str, Any]:
    """What a grading child may report: the child runs reply code, so nothing else it writes is passed on."""
    if isinstance(result, dict) and len(result) == 1:
        if isinstance(result.get("value"), bool) or result.get("exhausted") is True:
            return result
        if isinstance(result.get("error"), str):
            return {"error": result["error"][:500]}
    return {"crashed": True}


def _serve_worker() -> None:
    """Worker main loop (runs in the subprocess `_Worker` starts): one forked child per reply, killed at the deadline.

    Forking from the warmed-up worker keeps each reply's computation apart: whatever code a reply gets sympify to run
    dies with its child, so it cannot change how later replies are graded.
    """
    proto_fd = os.dup(1)
    proto = os.fdopen(proto_fd, "w", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - lives as long as the process

    def send(obj: Mapping[str, Any]) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    try:
        _load_scorer_libs()
        _upstream_verdict("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}", False)  # warm up sympy's lazy imports and the LaTeX parser
    except Misconfigured as exc:
        send({"misconfigured": str(exc)})
        return
    os.dup2(devnull, 2)
    sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - lives as long as the process

    # Upstream catches broad exceptions on several paths, so a MemoryError from the cap could turn into a verdict
    # upstream (with no cap) would never reach. Any MemoryError raised while grading makes the reply unmeasured.
    memory_hit = [False]

    def on_raise(_code: Any, _offset: int, exc: BaseException) -> None:
        if isinstance(exc, MemoryError):
            memory_hit[0] = True

    monitoring = sys.monitoring
    tool = next(t for t in (3, 4, 5, 2, 1, 0) if monitoring.get_tool(t) is None)
    monitoring.use_tool_id(tool, "matharena-memory")
    monitoring.register_callback(tool, monitoring.events.RAISE, on_raise)
    monitoring.set_events(tool, monitoring.events.RAISE)

    send({"ready": True})
    for line in sys.stdin:
        request = json.loads(line)
        read_end, write_end = os.pipe()
        pid = os.fork()
        if pid == 0:  # child: no access to the protocol or to later requests
            try:
                os.close(read_end)
                os.dup2(devnull, 0)
                os.close(proto_fd)
                out = json.dumps(_grade_child(request, memory_hit)).encode("utf-8")
                os.write(write_end, out)
            finally:
                os._exit(0)
        os.close(write_end)
        deadline = time.monotonic() + float(request["timeout"])
        chunks: list[bytes] = []
        timed_out = False
        while True:
            if not _readable(read_end, deadline - time.monotonic()):
                timed_out = True
                break
            chunk = os.read(read_end, 1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
        if timed_out:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        os.close(read_end)
        if timed_out:
            send({"timeout": True})
            continue
        try:
            result = json.loads(b"".join(chunks).decode("utf-8"))
        except ValueError:  # the child ended before answering (CPU backstop, crash, exit called by reply code)
            result = None
        send(_child_result(result))


# -- BenchRunner adapter -------------------------------------------------------------------------------------------


def read(raw: Path) -> Iterator[QAItem]:
    for comp in COMPETITIONS:
        rows = sorted(read_records(raw, comp.file), key=lambda row: int(row["problem_idx"]))  # runner.py sorts by problem_idx
        if [int(row["problem_idx"]) for row in rows] != list(range(1, comp.n_problems + 1)):
            raise ValueError(f"{comp.dataset}: expected problems 1-{comp.n_problems}")
        for row in rows:
            idx = int(row["problem_idx"])
            gold = str(row["answer"])  # runs.py: gold_answer = str(problem["answer"])
            if gold.startswith("hash:"):
                raise ValueError(f"{comp.dataset} problem {idx}: hashed gold answers are not supported")
            cid = f"{comp.stem}-{idx}"
            yield QAItem(
                id=cid,
                prompt=build_prompt(comp.instruction, str(row["problem"])),
                answer={"answer": gold, "competition": comp.config},
                group=cid,
                split=SPLIT_PINS.get(cid, ""),
                band=comp.config,
                data={"competition": comp.config, "problem_idx": idx},
            )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """Upstream's `correct` for the reply text (the final response; reasoning is not part of it)."""
    comp = _BY_CONFIG[str(answer["competition"])]
    hit = float(upstream_verdict(output_text(output), str(answer["answer"]), comp.strict_parsing))
    return {"correct": hit}


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """app.py `avg_accuracy` of each competition: the mean `correct` over its measured problems (one repeat at a time)."""
    hits: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        if metrics and "correct" in metrics:
            hits[str(answers[case.id]["competition"])].append(float(metrics["correct"]))
    return {f"avg_accuracy[{config}]": sum(values) / len(values) for config, values in sorted(hits.items()) if values}


_READY: list[bool] = []


def check_ready() -> None:
    """Scorer libraries present, and one reply graded end to end in the sandboxed worker."""
    require_scorer_modules("matharena", "sympy", "mpmath", "regex", "antlr4")
    if _READY:
        return
    try:
        ok = upstream_verdict("\\boxed{2}", "2", False)
    except ScoringError as exc:
        raise Misconfigured(f"matharena: the grading worker failed its start-up probe: {exc}") from exc
    if not ok:
        raise Misconfigured("matharena: the grading worker failed its start-up probe (\\boxed{2} vs 2 not equal)")
    _READY.append(True)


BENCHMARK = qa_benchmark(
    "matharena",
    read,
    grader=grade,
    metric="correct",
    area="Formal systems",
    mission=(
        "Solve the competition problem and put the final answer in \\boxed{}. The reply is graded as MathArena grades it: "
        "the last \\boxed{} (with no parseable box, the last integer in the reply) is parsed and compared with the answer."
    ),
    sources=SOURCES,
    licence="CC-BY-NC-SA-4.0",
    heldout=0.5,
    summary=summary,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="eth-sri/matharena",
        commit=UPSTREAM_COMMIT,
        dataset_revision=";".join(f"{comp.dataset}@{comp.revision}" for comp in COMPETITIONS),
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol=SCORER_SYMBOL,
    ),
    gold_solver=answer_gold_solver(lambda key: f"\\boxed{{{key['answer']}}}", name="matharena-gold"),
)
BENCHMARK = dataclasses.replace(
    BENCHMARK,
    check_ready=check_ready,
    grading_revision=f"matharena@{UPSTREAM_COMMIT};{scorer_versions(*SCORER_LIBS)};timeout={GRADE_TIMEOUT_S:g}s",
    scorer_note=(
        "Graded by a transcription of eth-sri/matharena grader.py::extract_and_grade with parser.py and parse_manual.py "
        "(strict_parsing false for all four competitions); summary avg_accuracy[<config>] is upstream's per-competition "
        "figure, 'correct' pools the competitions by problem count. Departures: (1) upstream re-prompts the model once "
        "('last chance') when strict parsing finds no \\boxed{} answer in its final message and grades the second "
        "reply; a single-turn generate task cannot, so the first reply is graded as is (its last integer when unboxed); "
        "(2) sympy 1.12 (the version the scorers extra pins) where upstream asks for >=1.13.1 (1.14.0 today): "
        "upstream's own verdicts were the same under both on all 3,705 probes but one hostile reply (decided in 55 s "
        "under 1.14, not in 60 s under 1.12); (3) each reply is graded in a Bubblewrap sandbox with no network or host "
        "files, 30 s and +2 GiB per reply: a reply that runs out, or on which upstream's grader raises (upstream then "
        "records no run), is unmeasured; (4) decoding settings (max tokens, temperature, reasoning effort) are the "
        "solver's, where upstream sets them per model, and a reply the solver reports as cut off by its own limit is "
        "unmeasured where upstream grades the text it got; run each case 4 times (--repeats 4) to match upstream's n=4."
    ),
)
