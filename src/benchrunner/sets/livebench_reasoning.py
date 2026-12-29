"""LiveBench Reasoning (release 2024-11-25): zebra puzzles, spatial reasoning and web of lies, scored by LiveBench's own rules.

Data: White et al. 2024 (`livebench/reasoning` on Hugging Face, Apache-2.0). The pinned revision holds 200
questions; upstream's `load_questions` for release 2024-11-25 keeps the 150 not yet removed by then
(50 `spatial`, 50 `web_of_lies_v2`, the 50 `zebra_puzzle` released 2024-11-25) and drops the 50 older
zebra puzzles (removed 2024-11-25). Later releases replaced tasks this revision does not contain, so
2024-11-25 is the newest release it holds whole.

Upstream of record: LiveBench/LiveBench @ 8f14b5f504170703b78a468f95c0e27feaa39c1c (Apache-2.0),
`v1/livebench/gen_ground_truth_judgment.py::play_a_match_gt` (v1's scorers still grade LiveBench 2.0's
Reasoning suite). Transcribed from it:

- The prompt is `turns[0]` as is; the answer is the response with every `<think>...</think>` removed.
- `zebra_puzzle`: `process_results/reasoning/zebra_puzzle/utils.py::zebra_puzzle_process_results`
  (partial credit: half for all answers right, half for the fraction right).
- `spatial`: `process_results/reasoning/spatial/utils.py::spatial_process_results`.
- `web_of_lies_v2`: `process_results/reasoning/web_of_lies_v2/utils.py::web_of_lies_process_results`.
- Helpers `process_results/util.py::last_boxed_only_string` and `remove_boxed`.
- Headline: `show_livebench_result.py` averages each task, then the category over its tasks: the
  `reasoning` summary. The per-case `score` mean weights tasks by their size instead.

Regexes that backtrack over hostile output (`<think>.*?</think>` with DOTALL, `<solution>(.*?)</solution>`
and `\\*\\*(.*?)\\*\\*` without it) are replaced by single-pass equivalents with the same matches.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source
from ..grades import GradedRecord
from ..types import FunctionSolver, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "6fc6498a5dfba553f69f4413feabade1f1a2d384"
LIVEBENCH_COMMIT = "8f14b5f504170703b78a468f95c0e27feaa39c1c"
SCORER_SYMBOL = "v1/livebench/gen_ground_truth_judgment.py::play_a_match_gt"
SOURCES = (
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/livebench/reasoning/resolve/{COMMIT}/data/test-00000-of-00001.parquet",
        sha256="4204bb94c812690ef8ba5f4c1f10b5b1082ca0b7bc532166834f798aa56e2a3c",
    ),
)
RELEASE = "2024-11-25"
# `common.py::LIVE_BENCH_RELEASES` up to RELEASE: questions released on another date are not loaded.
RELEASES = frozenset({"2024-06-24", "2024-07-26", "2024-08-31", "2024-11-25"})
TASKS = ("spatial", "web_of_lies_v2", "zebra_puzzle")


class UpstreamScorerError(Exception):
    """Upstream's scorer raised on this response; LiveBench records it as `eval_error`, not as a genuine 0."""


# -- single-pass equivalents of upstream's regexes ----------------------------------------------------


def strip_think(text: str) -> str:
    """`re.sub(f"<think>.*?<\\/think>", "", text, flags=re.DOTALL)` in one pass."""
    parts: list[str] = []
    pos = 0
    while True:
        start = text.find("<think>", pos)
        if start < 0:
            break
        end = text.find("</think>", start + len("<think>"))
        if end < 0:  # no closing tag after this opening one, so none after any later one either
            break
        parts.append(text[pos:start])
        pos = end + len("</think>")
    parts.append(text[pos:])
    return "".join(parts)


def findall_on_line(text: str, opener: str, closer: str) -> list[str]:
    """`re.findall(re.escape(opener) + "(.*?)" + re.escape(closer), text)` (`.` stops at newlines) in one pass."""
    found: list[str] = []
    pos = 0
    close = -1  # the first `closer` at or after the current body start, cached while it stays ahead
    newline = -1
    while True:
        start = text.find(opener, pos)
        if start < 0:
            return found
        body = start + len(opener)
        if close < body:
            close = text.find(closer, body)
            if close < 0:
                return found
        if newline < body:
            newline = text.find("\n", body)
            if newline < 0:
                newline = len(text)
        if close <= newline:
            found.append(text[body:close])
            pos = close + len(closer)
        else:
            pos = start + 1


# -- process_results/util.py -------------------------------------------------------------------------


def last_boxed_only_string(string: str) -> str | None:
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
        return None
    return string[idx : right_brace_idx + 1].replace("$", "").replace("fbox", "boxed")


def remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        if s[: len(left)] != left:  # upstream: assert
            raise UpstreamScorerError("remove_boxed: string does not start with '\\boxed '")
        return s[len(left) :]

    left = "\\boxed{"
    # upstream: `assert` on both; a `\boxed` not followed by `{` (e.g. `\boxedx{...}`) fails here.
    if s[: len(left)] != left or s[-1] != "}":
        raise UpstreamScorerError("remove_boxed: string is not a \\boxed{...} group")
    return s[len(left) : -1]


# -- the three task scorers --------------------------------------------------------------------------


def zebra_puzzle_process_results(ground_truth: str, llm_answer: str) -> float:
    ground_truth_parts = ground_truth.split(",")

    solution_matches = findall_on_line(llm_answer, "<solution>", "</solution>")
    if len(solution_matches) == 0:
        solution_matches = findall_on_line(llm_answer, "</solution>", "</solution>")

    if len(solution_matches) == 0:
        # Quirk: the source literal "\\\\fbox{" is a doubled backslash, so a plain `\fbox{` is left alone.
        llm_answer = llm_answer.replace("\\\\fbox{", "\\\\boxed{")
        last_boxed = last_boxed_only_string(llm_answer)
        if last_boxed:
            boxed_removed = remove_boxed(last_boxed)
            boxed_removed = boxed_removed.replace("\\text{", "").replace("}", "").replace("\\", "")
            solution_matches.append(boxed_removed)

    if len(solution_matches) == 0:
        last_line = llm_answer.strip().split("\n")[-1]
        if last_line.count(",") == len(ground_truth_parts) - 1:
            solution_matches.append(last_line)

    if len(solution_matches) == 0:
        return 0

    if len(solution_matches) > 1:
        all_solution_text: list[str] = []
        for match in solution_matches:
            all_solution_text += match.split(",")
        solution_text = all_solution_text[-len(ground_truth_parts) :]
    else:
        solution_text = solution_matches[-1].split(",")

    num_correct = 0
    total = len(ground_truth_parts)
    for i in range(total):
        gt_word = ground_truth_parts[i].strip().lower().replace("-", " ")
        if i >= len(solution_text):
            continue
        llm_word = solution_text[i].strip().lower().replace("-", " ").replace("position", "")
        # Quirk: a substring counts (`gt_word in llm_word`), and an empty ground-truth word always does.
        if gt_word == llm_word or gt_word in llm_word:
            num_correct += 1
    return ((num_correct == total) + num_correct / total) / 2


_SPATIAL_WORD_TO_NUMBER = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}  # fmt: skip
_SPATIAL_BOLD_RE = re.compile(r"\*\*([^\*]+)\*\*")  # linear: a bold run cannot hold `*`, so starts never rescan


def spatial_process_results(ground_truth: str, llm_answer: str) -> int:
    if llm_answer == ground_truth:
        return 1

    bold_words = _SPATIAL_BOLD_RE.findall(llm_answer)
    score_ = 0

    words_to_check = []
    for i in range(3):
        if bold_words and len(bold_words) > i:
            words_to_check.append(bold_words[-i - 1].strip().lower())

    for word in words_to_check:
        if word == ground_truth.strip().lower():
            score_ = 1
        if word in _SPATIAL_WORD_TO_NUMBER and _SPATIAL_WORD_TO_NUMBER[word] == ground_truth.strip().lower():
            score_ = 1
        for answer in ["tetrahedra", "tetrahedron", "triangle", "square"]:
            if ground_truth.strip().lower() == answer and answer in word and len(word) < (2 * len(answer) + 5):
                score_ = 1

    if score_ == 0:
        llm_answer = llm_answer.replace("\\\\fbox{", "\\\\boxed{")  # same doubled-backslash quirk as zebra
        last_boxed = last_boxed_only_string(llm_answer)
        if last_boxed:
            parsed_answer = remove_boxed(last_boxed)
            parsed_answer = parsed_answer.replace("\\textbf{", "")
            parsed_answer = parsed_answer.replace("\\mathbf{", "")
            parsed_answer = parsed_answer.replace("\\text{", "")
            parsed_answer = parsed_answer.replace("}", "")
            if parsed_answer == ground_truth:  # quirk: not lowercased or stripped, unlike the bold path
                score_ = 1
    return score_


_WEB_OF_LIES_COMBS = tuple(", ".join(comb) for comb in itertools.product(["yes", "no", "unknown"], repeat=3))


def web_of_lies_process_results(ground_truth: str, llm_answer: str) -> int:
    score_ = 0
    parsed_answer: Any = None

    solution_matches = findall_on_line(llm_answer, "<solution>", "</solution>")
    if len(solution_matches) == 0:
        solution_matches = findall_on_line(llm_answer, "</solution>", "</solution>")
    if len(solution_matches) > 0:
        parsed_answer = solution_matches[-1]

    bold_words: Any = findall_on_line(llm_answer, "**", "**")

    if parsed_answer is None and bold_words:
        bold_words = [word.lower().strip().replace(",", "").replace(".", "")[0 : max(len(word), 3)] for match in bold_words for word in match.split()]
        picked: list[str] = []
        i = len(bold_words) - 1
        while i >= 0 and len(picked) < 3:
            if bold_words[i] in ["yes", "no", "unknown"]:
                picked = [bold_words[i], *picked]
            i -= 1
        parsed_answer = ", ".join(picked) if len(picked) > 0 else None

    # Quirk: an empty `<solution></solution>` falls through to the boxed answer but never to the plain scan.
    if parsed_answer is None or parsed_answer.strip() == "":
        llm_answer = llm_answer.replace("\\\\boxed{\\\\textbf{", "\\\\boxed{")
        llm_answer = llm_answer.replace("\\\\fbox{", "\\\\boxed{")
        llm_answer = llm_answer.replace("\\textbf{", "\\boxed{")
        last_boxed = last_boxed_only_string(llm_answer)
        if last_boxed:
            parsed_answer = remove_boxed(last_boxed)

    if parsed_answer is None:
        final_comb = None
        final_comb_index = -1
        lowered = llm_answer.lower()
        for comb in _WEB_OF_LIES_COMBS:
            index = lowered.find(comb)
            if index != -1 and index > final_comb_index:
                final_comb = comb
                final_comb_index = index
        if final_comb is not None:
            parsed_answer = final_comb

    if parsed_answer and parsed_answer == ground_truth.lower():
        score_ = 1
    if (
        parsed_answer
        and parsed_answer.count("yes") + parsed_answer.count("no") + parsed_answer.count("unknown") == 3
        and ground_truth.lower() in parsed_answer
    ):
        score_ = 1
    return score_


def process_results(task: str, ground_truth: str, response: str) -> float:
    """`play_a_match_gt` for one reasoning question: think blocks removed, then the task's scorer."""
    llm_answer = strip_think(response)
    if task == "web_of_lies_v2":
        return float(web_of_lies_process_results(ground_truth, llm_answer))
    if task == "zebra_puzzle":  # questions released 2024-11-25 or later: `get_zebra_puzzle_evaluator`'s new scorer
        return float(zebra_puzzle_process_results(ground_truth, llm_answer))
    if task == "spatial":
        return float(spatial_process_results(ground_truth, llm_answer))
    raise ValueError(f"LiveBench Reasoning task {task!r} is not scored here")


def _output_text(output: Any) -> str:
    if isinstance(output, Mapping):
        raw = output.get("text", "")
        return raw if isinstance(raw, str) else ""
    return output if isinstance(output, str) else ""


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    try:
        value = process_results(str(answer["task"]), str(answer["final"]), _output_text(output))
    except UpstreamScorerError as exc:
        raise ScoringError(f"LiveBench scorer raised (upstream records eval_error): {exc}") from exc
    return {"score": value, "exact": float(value == 1.0)}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    return FunctionSolver(
        name="livebench-reasoning-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": str(answers[case.id]["final"])}),
    )


def _date(value: Any) -> str:
    """`load_questions` turns datetime release/removal dates into `%Y-%m-%d` strings."""
    return datetime.strftime(value, "%Y-%m-%d") if isinstance(value, datetime) else str(value or "")


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, "test.parquet")
    if len(rows) != len({str(row["question_id"]) for row in rows}):
        raise ValueError("LiveBench Reasoning: duplicate question IDs")
    for row in rows:
        qid = str(row["question_id"]).strip()
        task = str(row["task"]).strip()
        turns = row["turns"]
        if not qid or task not in TASKS or not isinstance(turns, list) or len(turns) != 1:
            raise ValueError(f"invalid LiveBench Reasoning row {qid!r}")
        released, removed = _date(row["livebench_release_date"]), _date(row["livebench_removal_date"])
        if released not in RELEASES or (removed and removed <= RELEASE):
            continue
        prompt = str(turns[0])
        target = str(row["ground_truth"])
        if not prompt.strip() or not target.strip():
            raise ValueError(f"LiveBench Reasoning row {qid!r} missing prompt or ground_truth")
        yield declarative.QAItem(
            id=f"lbr-{task}-{qid}",
            prompt=prompt,
            answer={"final": target, "task": task},
            band=task,
            data={"task": task},
        )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, GradedRecord]) -> dict[str, float]:
    """`show_livebench_result`: each task's mean score, and `reasoning`, the mean of the task means."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for c in cases:
        by_task[str(answers[c.id]["task"])].append(float(records[c.id].metrics["score"]))
    if not by_task:
        return {}
    task_means = {task: sum(vals) / len(vals) for task, vals in sorted(by_task.items())}
    return {"reasoning": sum(task_means.values()) / len(task_means), **task_means}


SCORER_NOTE = (
    "LiveBench v1 ground-truth scorers (LiveBench/LiveBench, play_a_match_gt), release 2024-11-25: `<think>` blocks "
    "removed, then zebra_puzzle (partial credit), spatial or web_of_lies_v2 as upstream, quirks included. Headline: "
    "the `reasoning` summary, the mean of the per-task means; the per-case `score` mean weights tasks by size. "
    "Departure: a response on which upstream's scorer raises (e.g. `\\boxedx{...}` failing remove_boxed's assert) is "
    "unmeasured here; upstream stores score 0 with eval_status 'eval_error'."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "livebench_reasoning",
        read,
        grader=grade,
        area="Formal systems",
        mission="Solve the LiveBench reasoning puzzle and give the answer in the format the prompt asks for.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.5,
        metric="score",
        summary=summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="LiveBench/LiveBench",
            commit=LIVEBENCH_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=LIVEBENCH_COMMIT,
            scorer_symbol=SCORER_SYMBOL,
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=SCORER_NOTE,
)
