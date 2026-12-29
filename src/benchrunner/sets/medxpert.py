"""MedXpertQA Text: 2,450 expert-level 10-option clinical diagnosis, treatment, and biomedical questions.

Upstream: Zuo et al., ICML 2025, `TsinghuaC3I/MedXpertQA` @ `5f1db162d0d2b03d62da2d4fe086076a36105e18` (MIT).
Evaluator of record: `eval/main.py` with `scripts/run.sh`'s defaults (`--method zero_shot --prompting-type cot`):
`zero_shot_cot` asks "Q: {question}\\nA: Let's think step by step." then "Therefore, among A through J, the answer
is"; `utils.py::answer_cleansing` takes the text after that trigger (else after " answer is ", else all of it),
drops "I understand" / "A through J|E|D", and keeps the FIRST standalone letter A-J; `main.py::set_correctness`
compares it with the label; `eval.ipynb` reports accuracy per split and per question type. Code transcribed with
attribution (MIT). The Hugging Face `Text/test.jsonl` read here holds the same 2,450 questions, in the same order,
as upstream's `eval/data/medxpertqa/input/medxpertqa_text_input.jsonl` (labels as strings instead of 1-lists).

How the upstream decision rule maps onto a closed case:

- Every Text question (upstream evaluates the whole split); options keep upstream's A-J order.
- `data.upstream_messages` is upstream's first turn (system + "Q: ...\\nA: Let's think step by step.", the question
  with its inline answer choices) and `data.upstream_followup` the second user turn.
- `upstream_choice(text, n)` applies `answer_cleansing` to the second reply: one-hot on the first letter, `None`
  (decline) when no letter is found, which upstream scores wrong.
- Headline: upstream's Text-split accuracy, `summary["accuracy"]`, the plain mean of `correct`.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "7e7c465a68eb2b866926bfa59c8c9d17a8daba65"
UPSTREAM_COMMIT = "5f1db162d0d2b03d62da2d4fe086076a36105e18"
SOURCES = (
    Source(
        file="test.jsonl",
        url=f"https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA/resolve/{COMMIT}/Text/test.jsonl",
        sha256="07ea977f7e326909b51c883b65f6ad7f399fc6db07408ef3630f4e3048ec71b2",
    ),
)

# -- upstream eval/config/prompt_templates.py, main.py and utils.py, transcribed (TsinghuaC3I/MedXpertQA @ 5f1db16, MIT) --
SYSTEM_ROLE = "You are a helpful medical assistant."
ZERO_SHOT_COT_PROMPT = "Q: {question}\nA: Let's think step by step."
ZERO_SHOT_COT_TRIGGER = "Therefore, among {start} through {end}, the answer is"


def upstream_messages(question: str) -> list[dict[str, str]]:
    """`zero_shot_cot` stage 1 (text-only content; upstream sends it as one `{"type": "text"}` part)."""
    return [{"role": "system", "content": SYSTEM_ROLE}, {"role": "user", "content": ZERO_SHOT_COT_PROMPT.format(question=question.strip())}]


def trigger(n_options: int) -> str:
    return ZERO_SHOT_COT_TRIGGER.format(start="A", end=chr(65 + n_options - 1))


def answer_cleansing(prediction: str, n_options: int) -> list[str]:
    """`answer_cleansing("zero_shot", zero_shot_cot_trigger, ...)` for a MedXpertQA single-label question."""
    answer_trigger = trigger(n_options)
    for separator in (answer_trigger, " answer is "):  # upstream: try split(...)[1], except IndexError: next
        parts = prediction.split(separator)
        if len(parts) > 1:
            prediction = parts[1].strip()
            break
    for unwanted_phrase in ["I understand", "A through J", "A through E", "A through D"]:
        prediction = prediction.replace(unwanted_phrase, "")
    options_str = r"\b(" + "|".join(chr(65 + i) for i in range(n_options)) + r")\b"
    found = re.findall(options_str, prediction)
    return [found[0]] if found else []


def upstream_choice(text: str, n_options: int) -> list[float] | None:
    """One-hot on upstream's first letter in the stage-2 reply (`.strip()`-ed upstream), or None when there is none."""
    found = answer_cleansing(text.strip(), n_options)
    if not found:
        return None
    return [float(chr(65 + i) == found[0]) for i in range(n_options)]


# -- data ------------------------------------------------------------------------------------------------
def _stem(raw_question: str) -> str:
    """The question without its inline `Answer Choices:` block (the options are listed separately)."""
    head, _, _ = raw_question.partition("Answer Choices:")
    return head.strip()


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = [json.loads(line) for line in (raw / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        letters = list(row["options"])
        if letters != [chr(65 + i) for i in range(len(letters))]:
            raise ValueError(f"MedXpertQA {row['id']}: options are not lettered A.. in order: {letters}")
        answer = letters.index(row["label"])
        yield closed.pair(
            str(row["id"]),
            _stem(row["question"]),
            [("Which option best answers this clinical question?", [row["options"][k] for k in letters], answer)],
            group=str(row["id"]),
            data={
                "medical_task": row["medical_task"],
                "body_system": row["body_system"],
                "question_type": row["question_type"],
                "upstream_messages": upstream_messages(row["question"]),
                "upstream_followup": trigger(len(letters)),
            },
            band=f"{row['medical_task']}: {row['body_system']}",
            fixed=True,
        )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`eval.ipynb` for the Text split: accuracy overall and per question type."""
    hits: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        acc = float(record.metrics["correct"])
        hits["accuracy"].append(acc)
        hits[f"{case.payload['data']['question_type'].lower()}_accuracy"].append(acc)
    return {name: sum(values) / len(values) for name, values in sorted(hits.items())}


BENCHMARK = closed.benchmark(
    "medxpert",
    read,
    area="Living systems and medicine",
    sources=SOURCES,
    licence="MIT",
    heldout=0.75,
    summary=summary,
    scale=score.Scale(floor=0.1, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="TsinghuaC3I/MedXpertQA",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="eval/main.py::set_correctness",
    ),
    scorer_note=(
        "Headline is summary `accuracy` (upstream eval.ipynb's Text-split accuracy, the plain mean of `correct`), with "
        "per-question-type accuracies beside it. `correct` is upstream's verdict (answer_cleansing keeps the first "
        "standalone letter A-J of the second reply; none scores 0). A closed solver reproduces it with `upstream_choice` "
        "on the reply to `data.upstream_followup` after answering `data.upstream_messages` (zero-shot CoT, temperature "
        "0). Not reproduced: the MM split (images), and eval.ipynb's model-specific re-extraction for QVQ and "
        "deepseek-reasoner."
    ),
)
