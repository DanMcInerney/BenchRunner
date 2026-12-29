"""BIG-Bench Extra Hard (BBEH): Google DeepMind 2025 adversarial reasoning benchmark, scored by its own evaluator.

Data: Kazemi et al. 2025 (`BBEH/bbeh` on Hugging Face, Apache-2.0), 4,520 items across 23 tasks.
Split 50/50 into `dev` and `heldout` by the content hash `dataset.write` gave each bare question
(frozen by `published_split`, so adding the suffix moved no case).

Upstream of record: google-deepmind/bbeh @ 80d12ca916b7158f22293fcf3144f4d3d854d4be (Apache-2.0),
`bbeh/evaluate.py::evaluate_correctness`, transcribed below (`strip_latex`, `extract_answer`,
`fuzzy_match`, `preprocess_sample`, `preprocess_reference`). From the paper (arXiv 2502.19187v2):

- Prompt: every question gets the paper's answer-format suffix (`SUFFIX`, Appendix C). The paper
  does not say what joins it to the question; a blank line is used here.
- Headline: the adjusted harmonic mean of the per-task accuracies, in percent with 1 added to each
  ("To deal with zero values, we add a value of 1 to all accuracy numbers"), not subtracted again:
  it reproduces the paper's Table 2 BBEH row. The micro average is the leaderboard's second column.
- Floor: the paper's random baseline, 8.4% micro average.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source, public_content
from ..grades import GradedRecord
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin

COMMIT = "08e07a803851822c04399782ece3c4a07ce419f9"
BBEH_COMMIT = "80d12ca916b7158f22293fcf3144f4d3d854d4be"
SCORER_SYMBOL = "bbeh/evaluate.py::evaluate_correctness"
SOURCES = (
    Source(
        file="bbeh_data.json",
        url=f"https://huggingface.co/datasets/BBEH/bbeh/resolve/{COMMIT}/bbeh_data.json",
        sha256="0ba5d1607221fcbd3a5fc2d6de69c21c43e61bc6867b47f2de2022623566d73d",
    ),
)
HELDOUT = 0.5
# arXiv 2502.19187v2, Appendix C, verbatim.
SUFFIX = (
    'Think step by step, and when you provide the final answer, please use the prefix "The answer is:" without any '
    "modification, and provide the answer directly, with no formatting, no bolding, and no markup. For instance: "
    '"The answer is: 42" or "The answer is: yes". If the question is multiple choice with a single correct answer, '
    'the final answer must only be the letter corresponding to the correct answer. For example, "The answer is: (a)".'
)
SEPARATOR = "\n\n"


# -- bbeh/evaluate.py, transcribed -------------------------------------------------------------------


def strip_latex(response: str) -> str:
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1]
    if "boxed{" in response and response.endswith("}"):
        response = response[0:-1].split("boxed{")[1]
    if "text{" in response and response.endswith("}"):
        response = response[0:-1].split("text{")[1]
    if "texttt{" in response and response.endswith("}"):
        response = response[0:-1].split("texttt{")[1]
    return response


def extract_answer(sample: str) -> str:
    """Extracts the final answer from the sample."""
    answer_prefixes = ["The answer is:", "The final answer is ", "The final answer is: ", "The answer is "]
    answer = sample
    # Quirk: every prefix present is applied in turn, each splitting what the previous one left.
    for answer_prefix in answer_prefixes:
        if answer_prefix in answer:
            answer = answer.split(answer_prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return strip_latex(answer)


def fuzzy_match(prediction: str, reference: str) -> bool:
    """Fuzzy match function for BigBench Extra Hard."""
    if prediction == reference:
        return True

    # (a) vs a
    if len(prediction) == 3 and prediction[0] == "(" and prediction[-1] == ")":
        return prediction[1] == reference
    if len(reference) == 3 and reference[0] == "(" and reference[-1] == ")":
        return reference[1] == prediction

    # Numbers
    try:
        if float(prediction) == float(reference):
            return True
    except ValueError:
        pass

    # quote issues
    if prediction.replace("'", "") == reference.replace("'", ""):
        return True

    # Bracket issues
    if f"[{reference}]" == prediction or f"[{prediction}]" == reference:
        return True

    # Question mark issues
    return prediction.endswith("?") and prediction[:-1] == reference


def preprocess_sample(sample: str) -> str:
    prediction = extract_answer(sample.strip()).lower()
    prediction = prediction.replace(", ", ",").replace("**", "")
    prediction = prediction.split("\n")[0]
    return prediction[0:-1] if prediction.endswith(".") else prediction


def preprocess_reference(reference: str) -> str:
    reference = reference.strip().lower()
    return reference.replace(", ", ",")


def evaluate_correctness(sample: str, reference: str) -> bool:
    prediction = preprocess_sample(sample)
    reference = preprocess_reference(reference)
    return fuzzy_match(prediction, reference)


# -- adapter -----------------------------------------------------------------------------------------


def _output_text(output: Any) -> str:
    if isinstance(output, Mapping):
        raw = output.get("text", "")
        return raw if isinstance(raw, str) else ""
    return output if isinstance(output, str) else ""


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    hit = float(evaluate_correctness(_output_text(output), str(answer["final"])))
    return {"score": hit, "exact": hit}


def gold_answer_text(target: str) -> str:
    # Quirk: extract_answer and preprocess_sample each drop one trailing '.', so the 11 linguini targets that
    # end in '.' are matched only by an answer ending in '...'.
    return f"The answer is: {target}" + (".." if target.endswith(".") else "")


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    return FunctionSolver(
        name="bbeh-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": gold_answer_text(answers[case.id]["final"])}),
    )


def _slug(task: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", task.strip().lower()).strip("_")


def render_prompt(question: str) -> str:
    return f"{question}{SEPARATOR}{SUFFIX}"


def published_split(task_slug: str, question: str) -> str:
    """The split `dataset.write` gave this case when its prompt was the stripped bare question."""
    content = public_content({"data": {"task": task_slug}, "prompt": question.strip()})
    fraction = int.from_bytes(hashlib.blake2b(content.encode(), digest_size=8).digest(), "big") / 2**64
    return "heldout" if fraction < HELDOUT else "dev"


def read(raw: Path) -> Iterator[declarative.QAItem]:
    per_task_idx: dict[str, int] = defaultdict(int)
    for row in declarative.read_records(raw, "bbeh_data.json"):
        task_slug = _slug(str(row["task"]))
        question = str(row["input"])
        target = str(row["target"])
        if not task_slug or not question.strip() or not target.strip():
            raise ValueError(f"invalid BBEH row for task {row.get('task')!r}")
        idx = per_task_idx[task_slug]
        per_task_idx[task_slug] += 1
        yield declarative.QAItem(
            id=f"bbeh-{task_slug}-{idx:04d}",
            prompt=render_prompt(question),
            answer={"final": target, "task": task_slug},
            split=published_split(task_slug, question),
            band=task_slug,
            data={"task": task_slug},
        )


def adjusted_harmonic_mean_pct(task_accuracies: Sequence[float]) -> float:
    """The paper's headline: harmonic mean of per-task accuracies in percent, each plus 1."""
    return len(task_accuracies) / sum(1.0 / (100.0 * acc + 1.0) for acc in task_accuracies)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, GradedRecord]) -> dict[str, float]:
    by_task: dict[str, list[float]] = defaultdict(list)
    for c in cases:
        by_task[str(answers[c.id]["task"])].append(float(records[c.id].metrics["exact"]))
    if not by_task:
        return {}
    accuracies = [sum(vals) / len(vals) for vals in by_task.values()]
    hits = [v for vals in by_task.values() for v in vals]
    return {"adjusted_harmonic_mean_pct": adjusted_harmonic_mean_pct(accuracies), "micro_average": sum(hits) / len(hits)}


SCORER_NOTE = (
    "google-deepmind/bbeh evaluate.py (evaluate_correctness), transcribed: the text after the last answer prefix, "
    "lowercased, first line, fuzzy-matched to the target. Prompt: question + blank line + the paper's answer-format "
    "suffix (the paper does not give the separator). Headline: `adjusted_harmonic_mean_pct`, the paper's harmonic "
    "mean of per-task accuracies in percent plus 1; `micro_average` is the per-case `exact` mean. Upstream quirk "
    "kept: two trailing periods are dropped from the answer, none from the target, so the 11 linguini targets "
    "ending in '.' need an answer ending in '...'."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "bbeh",
        read,
        grader=grade,
        area="Formal systems",
        mission="Solve the BIG-Bench Extra Hard reasoning problem and give the final answer in the format the prompt asks for.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=HELDOUT,
        metric="exact",
        summary=summary,
        scale=score.Scale(floor=0.084, ceiling=1.0, exact_ceiling=True, pass_value=1.0),  # paper's random micro average
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="google-deepmind/bbeh",
            commit=BBEH_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=BBEH_COMMIT,
            scorer_symbol=SCORER_SYMBOL,
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=SCORER_NOTE,
)
