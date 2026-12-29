"""Upstream fidelity of the code-execution graders: livecodebench, humaneval, cruxeval, humaneval_plus, mbpp_plus.

Each `tests/fixtures/upstream_fidelity/<benchmark>.jsonl` holds verdicts that the benchmark's official
evaluator produced on the probe responses (see each header's `produced_by`). These tests replay every
probe through our grader, inside the real sandbox, and require the same verdict. The key each probe
is graded against rides on the first probe of its case (`answer`), so no ingested data is needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner.dataset import Case
from benchrunner.sets import _evalplus, cruxeval, humaneval, humaneval_plus, livecodebench, mbpp_plus
from benchrunner.types import ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"

needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="graders execute candidates under Bubblewrap")


def _fixture(name: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Header, probes, and each case's first probe row (which carries its `answer`, and `case_prompt` if needed)."""
    header, *probes = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    firsts = {p["case_id"]: p for p in probes if "answer" in p}
    return header, probes, firsts


def _replay(name: str, case_for, *, workers: int = 8, metrics: tuple[tuple[str, str], ...] = ()) -> list[tuple[str, Any, Any]]:
    """Grade every probe with the registered grader; return the (id, ours, upstream) mismatches.

    `case_for(probe, first_row)` builds the `Case` the probe is graded as. `metrics` pairs each grade
    metric with the fixture field holding upstream's value (default: the headline metric, `upstream_passed`).
    """
    header, probes, firsts = _fixture(name)
    bench = br.BENCHMARKS[name]
    pin = bench.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    pairs = metrics or ((bench.metric, "upstream_passed"),)

    def one(probe: dict[str, Any]) -> tuple[str, Any, Any]:
        first = firsts[probe["case_id"]]
        grade = bench.grade(case_for(probe, first), {"text": probe["response"]}, first["answer"])
        ours = tuple(float(grade[metric]) for metric, _ in pairs)
        upstream = tuple(float(probe[field]) for _, field in pairs)
        label = probe["id"] + (" [timed out here]" if grade.get("timed_out") else "")
        return label, ours if len(pairs) > 1 else ours[0], upstream if len(pairs) > 1 else upstream[0]

    # Upstream's time limits are wall-clock, so the replay must not outnumber the cores: eight sandboxes per test
    # process on a four-core CI runner pushed a passing probe past upstream's 3 s limit.
    sessions = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT") or 1)
    with ThreadPoolExecutor(max(1, min(workers, (os.cpu_count() or 1) // sessions))) as pool:
        results = list(pool.map(one, probes))
    assert len(results) == len(probes) and probes
    return [row for row in results if row[1] != row[2]]


# -- livecodebench ---------------------------------------------------------------------------

LCB_TESTING_UTIL_SHA256 = "b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2"
"""sha256 of lcb_runner/evaluation/testing_util.py at LiveCodeBench/LiveCodeBench@28fef95."""


def test_livecodebench_embeds_upstream_testing_util_verbatim():
    guard = (
        "try:  # BenchRunner: a missing numpy is reported as an infra error, not a candidate failure\n"
        "    import numpy as np\nexcept ImportError:\n    np = None\n"
    )
    text = livecodebench._UPSTREAM_TESTING_UTIL
    assert text.count(guard) == 1
    original = text.replace(guard, "import numpy as np\n").removeprefix("\n")
    assert hashlib.sha256(original.encode("utf-8")).hexdigest() == LCB_TESTING_UTIL_SHA256


def test_livecodebench_extract_code_and_prompt_follow_upstream():
    assert livecodebench.extract_code("no fences at all") == ""
    assert livecodebench.extract_code("```python\nprint(1)\n") == ""
    two_blocks = "```python\nprint(1)\n```\ntext\n```\nprint(2)\n```"
    assert livecodebench.extract_code(two_blocks) == "print(2)"
    prompt = livecodebench.format_prompt("Q?", "")
    assert prompt.startswith(livecodebench.SYSTEM_MESSAGE_GENERIC + "\n\n### Question:\nQ?\n\n### Format: Read the inputs from stdin")
    assert prompt.endswith("```python\n# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n")
    starter = livecodebench.format_prompt("Q?", "class Solution:\n    def f(self):\n        ")
    assert "### Format: You will use the following starter code" in starter
    assert "```python\nclass Solution:\n    def f(self):\n        \n```\n\n" in starter


@pytest.mark.slow
@needs_bwrap
def test_livecodebench_reproduces_upstream_verdicts():
    mismatches = _replay("livecodebench", lambda probe, _answer: Case(id=probe["case_id"], payload={"prompt": ""}))
    assert mismatches == []


# -- humaneval -------------------------------------------------------------------------------


def test_humaneval_find_code_is_simple_evals_rule_and_linear():
    assert humaneval.find_code("def f(x):\n    return x\n") == "    return x\n"
    # No ":\n    " anywhere: simple-evals' slice starts at index 1 and drops the first character.
    assert humaneval.find_code("    return x") == "   return x"
    assert humaneval.find_code("```python\ndef f():\n    return 1\n```\n```python\ndef f():\n    return 2\n```") == "    return 1\n"
    assert humaneval.find_code("```py\ndef f():\n    return 1\n```") == "    return 1\n```"
    hostile = "```python\n" * 200_000 + ":\n" * 200_000
    started = time.monotonic()
    humaneval.find_code(hostile)
    assert time.monotonic() - started < 2.0


def test_humaneval_prompt_and_gold_follow_simple_evals():
    case = Case(id="HumanEval/x", payload={"prompt": humaneval.INSTRUCTION + "def f(a):\n    \"\"\"Doc.\"\"\"\n"})
    assert humaneval.problem_prompt(case) == "def f(a):\n    \"\"\"Doc.\"\"\"\n"
    gold = humaneval.gold_solver({"HumanEval/x": {"canonical_solution": "    return a\n"}})
    text = gold.generate_fn(case, None).output["text"]
    assert humaneval.find_code(text) == "    \"\"\"Doc.\"\"\"\n    return a\n"


def test_humaneval_malformed_output_scores_zero_without_running(monkeypatch):
    # simple-evals' find_code("") == "": a docstring-only function, which every problem's check rejects
    # (upstream on all 164 problems: 0 passes); no sandbox run is needed to know that.
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("sandbox must not run")

    monkeypatch.setattr(humaneval, "run_upstream_check", boom)
    case = Case(id="HumanEval/x", payload={"prompt": humaneval.INSTRUCTION + "def f():\n"})
    for bad in (None, {}, {"text": None}, {"text": ""}):
        assert humaneval.grade(case, bad, {"test": "", "entry_point": "f"}) == {"score": 0.0, "passed": 0.0, "timed_out": 0.0}


@pytest.mark.slow
@needs_bwrap
def test_humaneval_reproduces_upstream_verdicts():
    mismatches = _replay("humaneval", lambda probe, first: Case(id=probe["case_id"], payload={"prompt": first["case_prompt"]}))
    assert mismatches == []


# -- cruxeval --------------------------------------------------------------------------------


def test_cruxeval_extracts_the_generation_upstream_scores():
    _header, probes, _firsts = _fixture("cruxeval")
    wrong = [p["id"] for p in probes if cruxeval.answer_of(p["response"], p["case_id"].rsplit("-", 1)[1]) != p["upstream_generation"]]
    assert wrong == []


def test_cruxeval_summary_reports_each_subtask_from_measured_grades():
    from benchrunner.grades import GradedRecord
    from benchrunner.types import Status

    cases = [Case(id=f"s{i}-{sub}", payload={}) for i in range(2) for sub in ("output", "input")]
    answers = {c.id: {"subtask": c.id.rsplit("-", 1)[1]} for c in cases}
    passed = {"s0-output": 1.0, "s1-output": 0.0, "s0-input": 1.0, "s1-input": 1.0}
    records = {
        c.id: GradedRecord(case=c.id, status=Status.ANSWERED, output={"text": ""}, metrics={"score": passed[c.id], "passed": passed[c.id]})
        for c in cases
    }
    assert cruxeval.summary(cases, answers, records) == {"output_acc": 0.5, "input_acc": 1.0}


@pytest.mark.slow
@needs_bwrap
def test_cruxeval_reproduces_upstream_verdicts():
    mismatches = _replay("cruxeval", lambda probe, _first: Case(id=probe["case_id"], payload={}))
    assert mismatches == []


# -- humaneval_plus / mbpp_plus (EvalPlus) ---------------------------------------------------

EVALPLUS_SEGMENT_SHA256 = {
    "_CONFIG_SOURCE": "b4d78ef4581f97fd9960c33892c534dff64f170038ffca3e79eb442ef2ce57d9",
    "_EVAL_UTILS_SOURCE": "e902a544a631996ca91a45ee726f1147f6ae4611b2845d81d6a89c110fa03d79",
    "_SPECIAL_ORACLE_SOURCE": "92b126b907ee493121b55de06f6a34058b6e18adc8cf1c48737eedcd83f24cdd",
    "_EVAL_CORE_SOURCE": "8d3d06f24659967c33f0fd7afd4f0baa9b6f5c1a6c25fc154b3049b2d7ff8f49",
    "_SYNTAX_CHECK_SOURCE": "5a8adeffe4eeef6f652bb016c680f56cf1342a8960d3f8cd328c7fc29fdfcf6b",
    "_SANITIZE_SOURCE": "142d378db482202761c76547895999c3d05baf91a997ad1401060b0a90163f15",
    "_TRUSTED_EXEC_SOURCE": "a85663e7153508ef866401c8389316e1dd80bb3374aad5066098c2a429afb1c6",
    "_MBPP_DESERIALIZE_SOURCE": "6898f30f4eadcd16983e472e63a525567e11dc51bbd65a2a6c6eb7a73f4efa9d",
}
"""sha256 of each segment taken verbatim from evalplus/evalplus@26d6d00 (see the comment above each in `_evalplus.py`).

`_EVAL_UTILS_SOURCE` is `evalplus/eval/utils.py` read with universal newlines (the file has CRLF endings);
`_SANITIZE_SOURCE` is `sanitize.py` from `CLASS_TYPE` through `sanitize` with `code_extract` cut out.
"""

# evalplus/sanitize.py::code_extract @ 26d6d00, verbatim: the reference for `_CODE_EXTRACT_SOURCE`'s pruned search.
UPSTREAM_CODE_EXTRACT = r'''
def code_extract(text: str) -> str:
    # Remove ANSI escape sequences, which was caused by ollama (small qwen3 models, but may be others as well)
    ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
    text = ansi_escape.sub("", text)

    lines = text.split("\n")
    longest_line_pair = (0, 0)
    longest_so_far = 0

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            current_lines = "\n".join(lines[i : j + 1])
            if syntax_check(current_lines):
                current_length = sum(1 for line in lines[i : j + 1] if line.strip())
                if current_length > longest_so_far:
                    longest_so_far = current_length
                    longest_line_pair = (i, j)

    return "\n".join(lines[longest_line_pair[0] : longest_line_pair[1] + 1])
'''


def _sanitizer() -> dict[str, Any]:
    """The harness's `sanitize` and its helpers, loaded in-process (they parse text and never run it)."""
    namespace: dict[str, Any] = {}
    source = _evalplus._PRELUDE_SOURCE + _evalplus._SYNTAX_CHECK_SOURCE + _evalplus._CODE_EXTRACT_SOURCE + _evalplus._SANITIZE_SOURCE
    exec(compile(source, "<evalplus-sanitize>", "exec"), namespace)
    return namespace


def test_evalplus_embeds_upstream_sources_verbatim():
    for attr, digest in EVALPLUS_SEGMENT_SHA256.items():
        text = getattr(_evalplus, attr).removeprefix("\n")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == digest, attr
    assert "def code_extract" not in _evalplus._SANITIZE_SOURCE
    assert _evalplus.HARNESS_SOURCE.count("def code_extract") == 1


@pytest.mark.slow
def test_evalplus_code_extract_search_equals_upstream_exhaustive_search():
    ours = _sanitizer()
    upstream: dict[str, Any] = {"re": re, "syntax_check": ours["syntax_check"]}
    exec(compile(UPSTREAM_CODE_EXTRACT, "<upstream-code_extract>", "exec"), upstream)
    pool = [
        "def f(x):", "    return x", "    if x:", "        return 1", "", "   ", "```python", "```", "Here is the code:",
        "x = 1", "print(x)", "class A:", "    pass", "import os", "(", ")", "else:", "\tpass", "# note", "\"\"\"",
        "1 +", "]", "\x1b[32mx = 2\x1b[0m", "    y = (", "    )", "lambda: 0",
    ]
    rng = random.Random(20261215)
    for _ in range(600):
        text = "\n".join(rng.choice(pool) for _ in range(rng.randint(0, 13)))
        assert ours["code_extract"](text) == upstream["code_extract"](text), text
    # Upstream parses every line pair (cubic in the line count); the pruned search parses only pairs that
    # could still win, so a long fenced answer stays fast. (Pathologically long all-prose responses remain
    # slow and hit SANITIZE_BUDGET_S, which grades them as unmeasured.)
    long_code = "\n".join(f"x{i} = {i}" for i in range(2_000))
    started = time.monotonic()
    assert ours["code_extract"]("Here it is:\n```python\n" + long_code + "\n```\nDone.") == long_code
    assert time.monotonic() - started < 5.0


def test_evalplus_sanitize_reproduces_upstream_solutions():
    """Every fixture probe's sanitized program is byte-identical to the one upstream's `sanitize` stored."""
    sanitize = _sanitizer()["sanitize"]
    for name in ("humaneval_plus", "mbpp_plus"):
        _header, probes, firsts = _fixture(name)
        wrong = [p["id"] for p in probes if sanitize(p["response"], entrypoint=firsts[p["case_id"]]["answer"]["entry_point"]) != p["upstream_solution"]]
        assert wrong == [], name


def test_evalplus_prompt_and_answer_follow_upstream():
    task = {
        "task_id": "Mbpp/1",
        "prompt": '"""\nWrite f.\nassert f(1) == 1\n"""\n',
        "canonical_solution": "def f(x):\n    return x\n",
        "entry_point": "f",
        "atol": 0,
        "base_input": [[{"b": 1, "a": 2}]],
        "plus_input": [],
    }
    # codegen.py strips the prompt; provider/openai.py wraps it after the instruction prefix.
    assert _evalplus.chat_prompt(task["prompt"]) == (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
        '\n```python\n"""\nWrite f.\nassert f(1) == 1\n"""\n```'
    )
    stored = json.loads(json.dumps(_evalplus.problem_of(task), sort_keys=True))  # how the key file stores it
    assert list(json.loads(stored["inputs_json"])["base_input"][0][0]) == ["b", "a"]
    for name in ("humaneval_plus", "mbpp_plus"):
        _header, _probes, firsts = _fixture(name)
        for first in firsts.values():
            assert set(first["answer"]) == set(_evalplus._ANSWER_FIELDS)


def test_evalplus_gold_is_the_reference_and_declares_what_upstream_does_not_credit():
    """Upstream fails two references: HumanEval/32's plus tests (no float meets the find_zero oracle on some
    inputs) and Mbpp/630 (`sanitize` drops the generator `adjac`, which has no `return`; one with a bare
    `return` passes). The gold solvers emit the references, and each benchmark declares the one it loses."""
    for name, module, cid, passable_kind in (
        ("humaneval_plus", humaneval_plus, "HumanEval/32", None),
        ("mbpp_plus", mbpp_plus, "Mbpp/630", "generator_with_bare_return"),
    ):
        _header, probes, firsts = _fixture(name)
        by_id = {p["id"]: p for p in probes}
        canonical = by_id[f"{cid}:gold_fenced"]
        assert canonical["upstream_passed"] == 0.0
        if passable_kind:
            assert by_id[f"{cid}:{passable_kind}"]["upstream_passed"] == 1.0
        text = module.gold_solver({cid: firsts[cid]["answer"]}).generate_fn(Case(id=cid, payload={}), None).output["text"]
        assert text == canonical["response"]
        assert module.BENCHMARK.uncredited_references == 1
        # Every other fixture case's reference passes upstream.
        others = [p for p in probes if p["kind"] == "gold_fenced" and p["case_id"] != cid]
        assert others and all(p["upstream_passed"] == 1.0 for p in others)


def test_evalplus_whitespace_output_scores_zero_without_running(monkeypatch):
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("sandbox must not run")

    monkeypatch.setattr(_evalplus, "run_upstream_check", boom)
    _header, _probes, firsts = _fixture("mbpp_plus")
    answer = next(iter(firsts.values()))["answer"]
    for bad in (None, {}, {"text": None}, {"text": ""}, {"text": " \n\t "}):
        assert mbpp_plus.grade(Case(id="x", payload={}), bad, answer) == {"score": 0.0, "passed": 0.0, "base_passed": 0.0, "timed_out": 0.0}
    with pytest.raises(ScoringError, match="re-ingest"):
        mbpp_plus.grade(Case(id="x", payload={}), {"text": "def f(): pass"}, {"entry_point": "f"})


@needs_bwrap
def test_evalplus_sanitize_crash_is_unmeasured():
    # ast.parse raises RecursionError, which upstream's syntax_check does not catch: its codegen run dies.
    _header, _probes, firsts = _fixture("mbpp_plus")
    answer = next(iter(firsts.values()))["answer"]
    with pytest.raises(ScoringError, match="sanitize raised RecursionError"):
        mbpp_plus.grade(Case(id="x", payload={}), {"text": "x = 1\ny = 1" + "+1" * 100_000}, answer)


@pytest.mark.slow
@needs_bwrap
def test_humaneval_plus_reproduces_upstream_verdicts():
    mismatches = _replay(
        "humaneval_plus",
        lambda probe, _first: Case(id=probe["case_id"], payload={}),
        metrics=(("passed", "upstream_passed"), ("base_passed", "upstream_base_passed")),
    )
    assert mismatches == []


@pytest.mark.slow
@needs_bwrap
def test_mbpp_plus_reproduces_upstream_verdicts():
    mismatches = _replay(
        "mbpp_plus",
        lambda probe, _first: Case(id=probe["case_id"], payload={}),
        metrics=(("passed", "upstream_passed"), ("base_passed", "upstream_base_passed")),
    )
    assert mismatches == []
