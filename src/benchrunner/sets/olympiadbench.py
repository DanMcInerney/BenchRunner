"""OlympiadBench (text-only, English, competition, open-ended): 674 maths and 236 physics olympiad problems.

Data: `Hothan/OlympiadBench` (Apache-2.0), subsets `OE_TO_maths_en_COMP` and `OE_TO_physics_en_COMP`.

Upstream of record: OpenBMB/OlympiadBench @ ba5b26a (MIT), `inference/judge.py` with
`inference/code/math_judger.py::MathJudger.judge` (transcribed in `_math_utils`), the prompt of
`inference/code/evaluators/evaluator.py::Evaluator.make_prompt` / `eval_dataset` (transcribed below), and the
aggregate of `inference/calculate_accuracy.py`. Its rules, quirks included:

- Prompt: `make_prompt(question) + "\\n" + question`, for physics `context + "\\n" + question` when a context exists.
- Answer: the text after the last `So the final answer is ` (else the whole reply). MathJudger then joins the
  contents of every `\\boxed{}` in it with commas (no box: the `$...$` spans of its last line, else the text), so a
  draft box and a final box together read as a two-part answer.
- Verdict: `MathJudger().judge(model_answer, final_answer[0], precision)`: the MODEL answer goes first, so the
  x100 and /100 percentage variants are built from it; only `final_answer[0]` is compared; `precision` is
  parsed from `error` (absent: 1e-8; `Tuple` items always use 1e-8). Units are not stripped from the model
  answer except by MathJudger's own preprocessing.
- Aggregate (`summary` `accuracy`): replies that are empty, `<No response>`, `<Inappropriate content in response>`
  or contain both `code:` and `message:` are left out of numerator and denominator.

Executed evidence and the remaining departures are listed in `scorer_note`.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import score
from ..dataset import Case, Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin
from ._math_utils import (
    OLYMPIADBENCH_COMMIT,
    answer_gold_solver,
    call_upstream,
    olympiad_extract_answer,
    olympiad_output_available,
    olympiad_precision,
    output_text,
    scorer_versions,
)
from ._scorer_deps import require_scorer_modules

COMMIT = "91184b52131e7fc9455fef848035173aea8cc01a"
FILES: tuple[tuple[str, str, str], ...] = (
    (
        "OE_TO_maths_en_COMP.parquet",
        "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet",
        "7c17ca2662b3ea77cddcb66a64b04ad9b53d3d32fa372d444a4884739eb1638d",
    ),
    (
        "OE_TO_physics_en_COMP.parquet",
        "OlympiadBench/OE_TO_physics_en_COMP/OE_TO_physics_en_COMP.parquet",
        "69c45e28ff9d8cf2e385d1b298e9ef2264dfa83755cac956d3e3e7b37e4ce4f6",
    ),
)
SOURCES = tuple(
    Source(
        file=local_name,
        url=f"https://huggingface.co/datasets/Hothan/OlympiadBench/resolve/{COMMIT}/{remote_path}",
        sha256=digest,
    )
    for local_name, remote_path, digest in FILES
)
SCORER_SYMBOL = "inference/code/math_judger.py::MathJudger.judge"
SCORER_LIBS = ("sympy", "antlr4-python3-runtime")

# Splits are pinned to the ones first ingested: they were derived from the prompt text, which changed to
# upstream's make_prompt, and re-deriving them would move cases between dev and heldout. Every other id is heldout.
# fmt: off
DEV_IDS = frozenset((
    806, 819, 823, 826, 837, 840, 842, 853, 860, 868, 869, 871, 872, 885, 907, 912, 918, 923, 929, 939, 940,
    944, 955, 974, 986, 988, 1018, 1050, 1053, 1054, 1061, 1065, 1066, 1117, 1178, 1223, 1340, 1344, 1348, 1355,
    1358, 1360, 1363, 1364, 1366, 1367, 1401, 1402, 1460, 1475, 1476, 1565, 1592, 1596, 1606, 1620, 1631, 1644,
    1675, 1678, 1736, 1738, 1747, 1750, 1800, 1872, 1873, 1879, 1882, 1929, 1930, 1964, 1970, 2024, 2063, 2064,
    2203, 2234, 2239, 2249, 2258, 2276, 2280, 2301, 2313, 2319, 2323, 2328, 2333, 2341, 2343, 2349, 2350, 2356,
    2359, 2377, 2382, 2384, 2397, 2421, 2425, 2440, 2442, 2458, 2461, 2464, 2481, 2482, 2501, 2506, 2510, 2531,
    2532, 2534, 2548, 2568, 2570, 2571, 2578, 2588, 2626, 2640, 2643, 2646, 2648, 2658, 2660, 2668, 2674, 2705,
    2710, 2712, 2714, 2721, 2731, 2754, 2760, 2761, 2770, 2776, 2780, 2786, 2787, 2790, 2796, 2822, 2824, 2825,
    2828, 2832, 2840, 2846, 2850, 2851, 2853, 2855, 2858, 2860, 2891, 2893, 2896, 2897, 2900, 2904, 2909, 2911,
    2913, 2924, 2926, 2927, 2947, 2950, 2954, 2955, 2962, 2967, 2968, 2970, 2973, 2975, 2976, 2977, 2982, 2985,
    2991, 3009, 3011, 3021, 3025, 3027, 3028, 3032, 3035, 3079, 3081, 3082, 3084, 3086, 3087, 3092, 3095, 3100,
    3101,
))
# fmt: on

# -- inference/code/evaluators/evaluator.py (English branch; MIT License, Copyright (c) OpenBMB) ------------

ENGLISH_ANSWER_TYPE_DICT = {
    "Numerical": "a numerical value",
    "Expression": "an expression",
    "Equation": "an equation",
    "Interval": "an interval",
}


def get_single_answer_type_text(answer_type: str) -> str:
    if "-" in answer_type:  # No need now
        answer_type = answer_type[: answer_type.find("-")]
    for t in ["Numerical", "Expression", "Equation", "Interval"]:
        if t in answer_type:
            return ENGLISH_ANSWER_TYPE_DICT[t]
    raise ValueError(f"Error parsing answer type {answer_type}!")  # upstream: exit(...)


def get_answer_type_text(answer_type: str, multiple_answer: bool) -> str:
    if ("Need_human_evaluate" in answer_type) or ("Tuple" in answer_type):
        full_answer_text = ""
    else:
        if not multiple_answer:
            answer_text = get_single_answer_type_text(answer_type)
            full_answer_text = f"The answer of The problem should be {answer_text}. "
        else:
            if "," not in answer_type:  # Same answer type for all answers
                answer_text = get_single_answer_type_text(answer_type)
                full_answer_text = f"The problem has multiple answers, each of them should be {answer_text}. "
            else:
                answer_types = answer_type.split(",")
                answer_types = [get_single_answer_type_text(t) for t in answer_types]
                if len(set(answer_types)) == 1:
                    answer_text = answer_types[0]
                    full_answer_text = f"The problem has multiple answers, each of them should be {answer_text}. "
                else:
                    answer_text = ", ".join(answer_types)
                    full_answer_text = f"The problem has multiple answers, with the answers in order being {answer_text}. "
    return full_answer_text


def make_prompt(question: Mapping[str, Any], is_math: bool) -> str:
    """`Evaluator.make_prompt` for an English, non-theorem-proving subset."""
    subject_content = "Math" if is_math else "Physics"
    if question["is_multiple_answer"]:  # noqa: SIM108 - upstream's control flow
        multiple_answer_text = "\\boxed{multiple answers connected with commas}"
    else:
        multiple_answer_text = "\\boxed{answer}"
    unit_text = ""
    if question["unit"]:
        multiple_answer_text += "(unit)"
        unit_text = ", note that the unit of the answer should not be included in \\boxed{}"
    answer_type_text = get_answer_type_text(question["answer_type"], multiple_answer=question["is_multiple_answer"])
    return (
        f"The following is an open-ended problem from an International {subject_content} competition. {answer_type_text}"
        "Please calculate the answer according to the given requirements and the information provided. Please use LaTeX "
        "format to represent the variables and formulas used in the solution process and results. Please end your "
        f'solution with "So the final answer is {multiple_answer_text}." and give the result explicitly{unit_text}.'
    )


def make_input(question: Mapping[str, Any], is_math: bool) -> str:
    """`Evaluator.eval_dataset`: `make_input(prompt, content)` is `prompt + "\n" + content`."""
    prompt = make_prompt(question, is_math)
    if is_math:
        return prompt + "\n" + question["question"]
    if "context" in question and question["context"]:  # noqa: RUF019 - upstream's check
        return prompt + "\n" + (question["context"] + "\n" + question["question"])
    return prompt + "\n" + question["question"]


# -- BenchRunner adapter ----------------------------------------------------------------------------------


def read(raw: Path) -> Iterator[QAItem]:
    for local_name, _, _ in FILES:
        is_math = "maths" in local_name  # eval_dataset: self.is_math = 'maths' in json_dataset_path
        for row in read_records(raw, local_name):
            cid = f"olympiadbench-{int(row['id'])}"
            subject = "Math" if is_math else "Physics"
            subfield = str(row.get("subfield") or "General").strip()
            yield QAItem(
                id=cid,
                prompt=make_input(row, is_math),
                answer={
                    "final_answer": [str(a) for a in row["final_answer"]],
                    "answer_type": str(row["answer_type"]),
                    "error": row["error"],
                    "subject": subject,
                },
                group=cid,
                split="dev" if int(row["id"]) in DEV_IDS else "heldout",
                band=f"{subject}: {subfield}",
                data={
                    "subject": subject,
                    "subfield": subfield,
                    "difficulty": str(row.get("difficulty") or "Competition").strip(),
                    "is_multiple_answer": bool(row["is_multiple_answer"]),
                },
            )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """judge.py for one item; `available` is calculate_accuracy.py's filter."""
    raw_output = output_text(output)
    model_answer = olympiad_extract_answer(raw_output)
    # judge.py: Tuple items use MathJudger's default precision whatever `error` says.
    precision = None if "Tuple" in answer["answer_type"] else olympiad_precision(answer["error"])
    verdict = call_upstream("olympiad_judge", model_answer, answer["final_answer"][0], precision)
    hit = float(verdict is True)
    return {"score": hit, "exact": hit, "available": float(olympiad_output_available(raw_output))}


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """calculate_accuracy.py: correct / available, per subset and pooled over both (`Average accuracy`)."""
    hits: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        if metrics and metrics.get("available"):
            hits[str(answers[case.id]["subject"])].append(float(metrics["exact"]))
    pooled = [hit for subset in hits.values() for hit in subset]
    if not pooled:
        return {}
    out = {"accuracy": sum(pooled) / len(pooled), "available": len(pooled) / len(cases)}
    for subject, subset in sorted(hits.items()):
        out[f"accuracy_{subject.lower()}"] = sum(subset) / len(subset)
    return out


BENCHMARK = qa_benchmark(
    "olympiadbench",
    read,
    grader=grade,
    metric="exact",
    area="Formal systems",
    mission=(
        "Solve the olympiad problem as its instructions ask. The text after the last 'So the final answer is ' (else "
        "the whole reply) is graded by OlympiadBench's MathJudger against the reference answer."
    ),
    sources=SOURCES,
    licence="Apache-2.0",
    heldout=0.8,
    summary=summary,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="OpenBMB/OlympiadBench",
        commit=OLYMPIADBENCH_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=OLYMPIADBENCH_COMMIT,
        scorer_symbol=SCORER_SYMBOL,
    ),
    # The raw reference after the marker: MathJudger preprocesses both sides alike, so all 910 match (a boxed copy
    # misses two items whose references are malformed, e.g. `$221,$8$`).
    gold_solver=answer_gold_solver(lambda key: f"So the final answer is {key['final_answer'][0]}", name="olympiadbench-gold"),
)
BENCHMARK = dataclasses.replace(
    BENCHMARK,
    check_ready=lambda: require_scorer_modules("olympiadbench", "sympy", "antlr4"),
    grading_revision=f"olympiadbench@{OLYMPIADBENCH_COMMIT};{scorer_versions(*SCORER_LIBS)}",
    scorer_note=(
        "Graded by a transcription of OpenBMB/OlympiadBench inference/judge.py + code/math_judger.py (MathJudger.judge "
        "with the model answer first, final_answer[0] only, precision from error), run in a worker limited to 30 s and "
        "2 GiB per call; a call that runs out is unmeasured (upstream has no limit), and an exception upstream "
        "would crash on is a ScoringError. 'exact' counts every reply; summary 'accuracy' is upstream's figure, which "
        "leaves out empty and error replies. Departures: upstream's model-specific system prompts are not sent."
    ),
)
