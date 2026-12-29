"""ProcessBench: find the earliest wrong step of a worked maths solution, or say none is wrong.

Upstream: Zheng et al. 2024, data `Qwen/ProcessBench` (Apache-2.0, 3,400 solutions in four subsets); evaluator of record
`QwenLM/ProcessBench` @ `e8024636bcabdf8bd514440551b531d3f90dd18b`, `code/run_eval.py::main`: the critic sees the
solution as `<paragraph_i>` blocks indexed from 0 (`prepare_input_boxed` + `templates/critique_template.txt`), its
last `\\boxed{...}` is read with `extract_answer` and `int()` (anything else is no prediction), and a prediction
matches when it equals the label (-1 = no error). Per subset, `acc1` is accuracy on erroneous solutions, `acc2` on
correct ones and `f1 = 2*acc1*acc2/(acc1+acc2)`; the paper averages the four subset F1s.

How the upstream rule maps onto a closed case: options are the steps in order then "no step contains an error"
(label -1), `upstream_choice` turns a critique into upstream's prediction, and tie-split `correct` is the match.
Every solution is a case; BenchRunner holds out 90% by problem, so upstream's own numbers come from both splits.
Headline: `summary["average_f1"]` (the four subsets' F1 averaged), with each subset's `error_acc` / `correct_acc` / `f1`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

DATASET_REVISION = "3bdcd5371ed567559a78f559c01c13a6deee7604"
SOURCES = (
    Source(
        file="gsm8k.json",
        url=f"https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{DATASET_REVISION}/gsm8k.json",
        sha256="fb1c59dfd1e83e1c5a48dbe598db27e4bc0b8bc524a09445f2d4b69178f61349",
    ),
    Source(
        file="math.json",
        url=f"https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{DATASET_REVISION}/math.json",
        sha256="60cb0d7a69cbec98d43cf50855b9b7e7294599c3c9a24bdd031abd18c3b6b136",
    ),
    Source(
        file="olympiadbench.json",
        url=f"https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{DATASET_REVISION}/olympiadbench.json",
        sha256="e9d801c9f3c03f949adbfa08e90cb21ad85c0b9224bc5e98326f8215c218aa55",
    ),
    Source(
        file="omnimath.json",
        url=f"https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{DATASET_REVISION}/omnimath.json",
        sha256="e8d7cf4512c82168dae2fe48b1718069a3002e7910af1d180a27ee0d9948ba47",
    ),
)

SUBSETS = ("gsm8k", "math", "olympiadbench", "omnimath")
NONE = "No step contains an error"
CRITIQUE_TEMPLATE = (
    "The following is a math problem and a solution (split into paragraphs, enclosed with tags and indexed from 0):\n\n"
    "[Math Problem]\n\n{problem}\n\n[Solution]\n\n{tagged_response}\n\n"
    "Your task is to review and critique the solution paragraph by paragraph. Once you identify an error in a paragraph, "
    "return the index of the paragraph where the earliest error occurs. Otherwise, return the index of -1 (which "
    'typically denotes "not found").\n\nPlease put your final answer (i.e., the index) in \\boxed{{}}.'
)
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_SUM = re.compile(
    rf"(?<![\w.^/])({_NUMBER}(?:\s*[-+*]\s*{_NUMBER})+)\s*=\s*({_NUMBER})(?![\d.,]*\d)(?![a-zA-Z^(])(?!\s*(?:[-+*/^=×÷]|\\(?![)\]]|\s|$)))"
)


def upstream_prompt(problem: str, steps: Sequence[str]) -> str:
    """`prepare_input_boxed`: the user message upstream sends (raw problem and steps, 0-indexed paragraph tags)."""
    tagged_response = ""
    for sdx, step in enumerate(steps):
        tagged_response += f"<paragraph_{sdx}>\n{step}\n</paragraph_{sdx}>\n\n"
    return CRITIQUE_TEMPLATE.format(problem=problem, tagged_response=tagged_response.strip())


def extract_answer(solution_text: str) -> str | None:
    """`run_eval.py::extract_answer`: the last `\\boxed{...}` without nested braces, stripped."""
    matches = _BOXED.findall(solution_text)
    return matches[-1].strip() if matches else None


def upstream_prediction(text: str) -> int | None:
    """`int(extract_answer(text))`, or None where upstream's `int()` fails."""
    found = extract_answer(text)
    try:
        return int(found)  # type: ignore[arg-type]  # upstream: bare `except` on int(None) / int("x")
    except (TypeError, ValueError):
        return None


def upstream_choice(text: str, n_steps: int) -> list[float] | None:
    """The one-hot answer for upstream's prediction (-1 = no error); None where it matches no label (scored wrong)."""
    pred = upstream_prediction(text)
    if pred is None or not -1 <= pred < n_steps:
        return None
    index = n_steps if pred == -1 else pred
    return [float(i == index) for i in range(n_steps + 1)]


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    for subset in SUBSETS:
        for row in json.loads((raw / f"{subset}.json").read_text()):
            steps = [" ".join(step.split()) for step in row["steps"]]
            options = [f"Step {number}" for number in range(1, len(steps) + 1)] + [NONE]
            evidence = f"Problem:\n{row['problem'].strip()}\n\nSolution:\n" + "\n".join(
                f"Step {number}: {step}" for number, step in enumerate(steps, 1)
            )
            if not -1 <= row["label"] < len(steps):
                raise ValueError(f"ProcessBench {row['id']}: label {row['label']} outside the {len(steps)} steps")
            yield closed.pair(
                row["id"],
                evidence,
                [
                    (
                        "Which is the earliest step of the solution that contains an error?",
                        options,
                        len(steps) if row["label"] == -1 else row["label"],
                    )
                ],
                group=" ".join(row["problem"].lower().split()),
                data={
                    "problem": row["problem"],
                    "steps": steps,
                    "subset": subset,
                    "upstream_prompt": upstream_prompt(row["problem"], row["steps"]),
                },
                band=_cell(dict(row, subset=subset)),
                fixed=True,
            )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`run_eval.py` per subset (acc1 on erroneous, acc2 on correct solutions, their harmonic mean) and the mean F1."""
    hits: dict[str, tuple[list[float], list[float]]] = {subset: ([], []) for subset in SUBSETS}
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        width = len(case.payload["questions"][0]["options"])
        clean = closed.answers_of(answers[case.id])[0] == width - 1
        hits[case.payload["data"]["subset"]][int(clean)].append(float(record.metrics["correct"]))
    out: dict[str, float] = {}
    for subset, (error, correct) in hits.items():
        if not error or not correct:
            continue  # upstream's np.mean([]) is nan
        acc1, acc2 = sum(error) / len(error), sum(correct) / len(correct)
        out |= {f"{subset}.error_acc": acc1, f"{subset}.correct_acc": acc2}
        if acc1 + acc2 > 0:  # upstream divides 0 by 0 here (nan)
            out[f"{subset}.f1"] = 2 * acc1 * acc2 / (acc1 + acc2)
    f1s = [out.get(f"{subset}.f1") for subset in SUBSETS]
    if all(f1 is not None for f1 in f1s):
        out["average_f1"] = sum(f1s) / len(f1s)  # type: ignore[arg-type]
    return out


def _cell(row: dict[str, Any]) -> str:
    kind = (
        "clean" if row["label"] == -1 else ("wrong step, wrong answer" if not row["final_answer_correct"] else "wrong step, right answer")
    )
    return f"{row['subset']}: {kind}"


def arithmetic(case: Case) -> dict[str, Any]:
    """Code-alone baseline: flag the earliest step with a wrong plain-number +, -, * equality, else none."""
    steps = case.payload["data"]["steps"]
    for number, step in enumerate(steps):
        text = (
            step.replace("\\times", "*")
            .replace("\\cdot", "*")
            .replace("×", "*")
            .replace("−", "-")
            .replace("\\,", "")
            .replace("$", " ")
            .replace("\\(", " ")
            .replace("\\)", " ")
        )
        for found in _SUM.finditer(text):
            before = text[: found.start()].rstrip()
            if before and before[-1] in "+-*/^(=×÷\\{":
                continue
            value = _value(found.group(1))
            if abs(value - float(found.group(2).replace(",", ""))) > 1e-6 * max(1.0, abs(value)):
                return closed.sure(case, [number])
    return closed.sure(case, [len(steps)])


def _value(expression: str) -> float:
    total, sign, product, unary, after_number = 0.0, 1.0, 1.0, 1.0, False
    for token in re.findall(r"\d[\d,]*(?:\.\d+)?|[-+*]", expression):
        if token == "*":
            after_number = False
        elif token in "+-" and after_number:
            total, sign, product, after_number = total + sign * product, (1.0 if token == "+" else -1.0), 1.0, False
        elif token in "+-":
            unary = -unary if token == "-" else unary
        else:
            product, unary, after_number = product * unary * float(token.replace(",", "")), 1.0, True
    return total + sign * product


BENCHMARK = closed.benchmark(
    "processbench",
    read,
    area="Formal systems",
    sources=SOURCES,
    heldout=0.9,
    licence="Apache-2.0",
    baselines={"arithmetic": closed.code_work(arithmetic)},
    summary=summary,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="QwenLM/ProcessBench",
        commit="e8024636bcabdf8bd514440551b531d3f90dd18b",
        dataset_revision=DATASET_REVISION,
        reviewed_at="e8024636bcabdf8bd514440551b531d3f90dd18b",
        scorer_symbol="code/run_eval.py::main",
    ),
    scorer_note=(
        "Headline is summary `average_f1` (the mean of upstream run_eval.py's four subset F1s, each the harmonic mean of "
        "accuracy on erroneous and on correct solutions), with each subset's error_acc / correct_acc / f1 beside it. "
        "Upstream evaluates all 3,400 solutions: run both splits for its numbers. Upstream's critic prompt "
        "(critique_template.txt, 0-indexed paragraphs, answer in \\boxed{}) is `data.upstream_prompt`; "
        "`processbench.upstream_choice` maps a critique to upstream's prediction. Probability answers tie-split."
    ),
)
