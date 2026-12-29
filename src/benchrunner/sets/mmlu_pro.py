"""MMLU-Pro: 10-option multi-discipline academic reasoning across 14 categories.

Upstream: Wang et al., NeurIPS 2024. Data `TIGER-Lab/MMLU-Pro` (MIT). Evaluator of record:
`TIGER-AI-Lab/MMLU-Pro` @ `f418b116db00b065c2aea046518d8fcf74d39872` (Apache-2.0),
`evaluate_from_api.py`: `preprocess`, `format_example` and `single_request` (5-shot CoT prompt),
`extract_answer` / `extract_again` / `extract_final` (three-stage letter extraction after
`response.replace('**', '')`), `update_result` (an unextracted answer becomes a uniform random option)
and `save_summary` (per-category accuracy and the headline `total` accuracy, a micro mean over every
test question). The prompt builder and extractor below are transcribed from that file with attribution.

How the upstream decision rule maps onto a closed case:

- Options keep upstream's order (`N/A` padding dropped exactly as `preprocess` does), so option `i`
  is upstream letter `"ABCDEFGHIJ"[i]` and the key is upstream's `answer_index`.
- `data.upstream_prompt` is upstream's exact user message for the case (category instruction, the five
  validation exemplars of the category with their CoT, then the question ending in
  "Answer: Let's think step by step."); upstream sends it with temperature 0 and max_tokens 4000.
- `upstream_choice(text, n)` applies upstream's extraction to a generation: one-hot on the extracted
  letter; uniform probabilities when nothing extracts (upstream's random guess, whose expected credit
  1/n is exactly the tie-split credit of a uniform row); `None` when the letter lies beyond the options,
  which the solver reports by declining (upstream scores that letter wrong, and so does a decline).
- Upstream evaluates the 12,032 test questions; the validation questions are the few-shot exemplars and
  are never scored. Every test question is a case, so over both splits the plain mean of `correct` is
  upstream's `total` accuracy and the per-category means are upstream's.
- Split membership is pinned (`split_of`): the earlier 1,540-question sample keeps its splits (1,400 heldout,
  140 dev), the first 100 ranked questions of each category stay heldout, and the rest are held out with
  probability 0.9 by name hash.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source, rank
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
UPSTREAM_COMMIT = "f418b116db00b065c2aea046518d8fcf74d39872"
SOURCES = (
    Source(
        file="validation.parquet",
        url=f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{COMMIT}/data/validation-00000-of-00001.parquet",
        sha256="139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078",
    ),
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{COMMIT}/data/test-00000-of-00001.parquet",
        sha256="0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    ),
)
HELDOUT_TRIALS = 1400
DEV_TRIALS = 140
"""The earlier revision's proportional sample sizes; that sample keeps its splits."""
EARLIER_HELDOUT_PER_CATEGORY = 100
"""The first 100 ranked questions of each category were the heldout split before that; they never move to dev."""
HELDOUT_SHARE = 0.9
LETTERS = "ABCDEFGHIJ"


# -- upstream evaluate_from_api.py, transcribed (TIGER-AI-Lab/MMLU-Pro @ f418b116, Apache-2.0) -------------
def upstream_options(row: Mapping[str, Any]) -> list[str]:
    """`preprocess`: drop options that are exactly `"N/A"`, keep the rest verbatim and in order."""
    return [opt for opt in row["options"] if opt != "N/A"]


def format_example(question: str, options: Sequence[str], cot_content: str = "") -> str:
    """`format_example`, verbatim."""
    if cot_content == "":
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    example = f"Question: {question}\nOptions: "
    choice_map = "ABCDEFGHIJ"
    for i, opt in enumerate(options):
        example += f"{choice_map[i]}. {opt}\n"
    if cot_content == "":
        example += "Answer: "
    else:
        example += "Answer: " + cot_content + "\n\n"
    return example


def upstream_prompt(category: str, exemplars: Sequence[Mapping[str, Any]], question: str, options: Sequence[str]) -> str:
    """`single_request`: the 5-shot CoT instruction plus exemplars (`prompt`) followed by the question (`input_text`)."""
    prompt = (
        f"The following are multiple choice questions (with answers) about {category}. Think step by"
        ' step and then output the answer in the format of "The answer is (X)" at the end.\n\n'
    )
    for each in exemplars:
        prompt += format_example(each["question"], upstream_options(each), each["cot_content"])
    return prompt + format_example(question, options)


def extract_answer(text: str) -> str | None:
    """`extract_answer` -> `extract_again` -> `extract_final`, verbatim (logging dropped)."""
    match = re.search(r"answer is \(?([A-J])\)?", text)
    if match:
        return match.group(1)
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if match:
        return match.group(1)
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    if match:
        return match.group(0)
    return None


def upstream_choice(text: str, n_options: int) -> list[float] | None:
    """Upstream's decision rule on one generation, as a closed probability row (see module docstring)."""
    letter = extract_answer(text.replace("**", ""))
    if letter is None:
        return [1.0 / n_options] * n_options
    index = LETTERS.index(letter)
    if index >= n_options:
        return None
    return [float(i == index) for i in range(n_options)]


# -- data ------------------------------------------------------------------------------------------------
def _name(row: Mapping[str, Any]) -> str:
    return f"mpro-t-{int(row['question_id']):05d}"


def _allocate(sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """Largest-remainder allocation of `total` across categories in proportion to their test-set sizes."""
    whole = sum(sizes.values())
    exact = {name: total * size / whole for name, size in sizes.items()}
    shares = {name: int(value) for name, value in exact.items()}
    for name in sorted(exact, key=lambda n: (-(exact[n] - shares[n]), n))[: total - sum(shares.values())]:
        shares[name] += 1
    return shares


def chosen(test_rows: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], str]]:
    """The earlier proportional per-category sample: `(row, split)` pairs, heldout first in each category."""
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in test_rows:
        by_category[str(row["category"])].append(row)
    sizes = {name: len(rows) for name, rows in by_category.items()}
    held, dev = _allocate(sizes, HELDOUT_TRIALS), _allocate(sizes, DEV_TRIALS)
    picked: list[tuple[Mapping[str, Any], str]] = []
    for name in sorted(by_category):
        ranked = sorted(by_category[name], key=lambda row: rank(_name(row), "draw"))
        start = max(EARLIER_HELDOUT_PER_CATEGORY, held[name])
        picked += [(row, "heldout") for row in ranked[: held[name]]]
        picked += [(row, "dev") for row in ranked[start : start + dev[name]]]
    return picked


def split_of(test_rows: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], str]]:
    """Every test question with a pinned split: earlier assignments kept, the rest placed by category rank and hash."""
    earlier = {_name(row): split for row, split in chosen(test_rows)}
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in test_rows:
        by_category[str(row["category"])].append(row)
    first = {
        _name(row)
        for rows in by_category.values()
        for row in sorted(rows, key=lambda row: rank(_name(row), "draw"))[:EARLIER_HELDOUT_PER_CATEGORY]
    }
    placed = []
    for row in test_rows:
        name = _name(row)
        if name in earlier:
            split = earlier[name]
        elif name in first or rank(name, "split") < HELDOUT_SHARE * 2**64:
            split = "heldout"
        else:
            split = "dev"
        placed.append((row, split))
    return placed


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    exemplars: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in pq.read_table(raw / "validation.parquet").to_pylist():
        exemplars[str(row["category"])].append(row)
    test_rows = pq.read_table(raw / "test.parquet").to_pylist()
    for row, split in split_of(test_rows):
        options = upstream_options(row)
        answer = int(row["answer_index"])
        if LETTERS[answer] != row["answer"] or sum(opt == "N/A" for opt in row["options"][:answer]):
            raise ValueError(f"MMLU-Pro {row['question_id']}: answer letter and index disagree once N/A options are dropped")
        category = str(row["category"])
        cid = _name(row)
        yield closed.pair(
            cid,
            str(row["question"]).strip(),
            [("Which option is the correct answer?", [str(opt).strip() for opt in options], answer)],
            group=cid,
            split=split,
            data={"category": category, "upstream_prompt": upstream_prompt(category, exemplars[category], row["question"], options)},
            band=category,
            fixed=True,
        )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`save_summary`: per-category accuracy and `acc`, the micro accuracy over every measured question."""
    by_category: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        by_category[case.payload["data"]["category"]].append(float(record.metrics["correct"]))
    if not by_category:
        return {}
    out = {f"acc_{name.replace(' ', '_')}": sum(hits) / len(hits) for name, hits in sorted(by_category.items())}
    out["acc"] = sum(sum(hits) for hits in by_category.values()) / sum(len(hits) for hits in by_category.values())
    return out


BENCHMARK = closed.benchmark(
    "mmlu_pro",
    read,
    area="General academic",
    mission="Select the single correct option among up to 10 choices for the academic reasoning question.",
    sources=SOURCES,
    licence="MIT",
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="TIGER-AI-Lab/MMLU-Pro",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="evaluate_from_api.py::save_summary",
    ),
    scorer_note=(
        "Headline is summary `acc` (upstream save_summary's `total`: the micro accuracy over all 12,032 test questions, "
        "run both splits for upstream's number), with upstream's per-category accuracies beside it; `correct` is "
        "upstream's per-question verdict (evaluate_from_api.py). "
        "Upstream extracts a letter from free text; a closed solver reproduces that with `upstream_choice` on a "
        "generation from `data.upstream_prompt` (uniform row for an unextracted answer = upstream's random guess in "
        "expectation; decline for a letter beyond the options). Departure: the random fallback is credited at its "
        "expectation 1/n instead of a seeded draw."
    ),
)
