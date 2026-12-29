"""LongBench v2: 503 deep-understanding 4-choice long-context tasks (8k to 2M words).

Upstream: Bai et al. / THUDM ACL 2025. Data `THUDM/LongBench-v2` on Hugging Face (Apache-2.0); evaluator
`THUDM/LongBench` @ `2e00731f8d0bff23dc4325161044d0ed8af94c1e` (MIT): `pred.py::get_pred` (0-shot template
`prompts/0shot.txt`, `extract_answer`, `judge = pred == answer`) and `result.py` (Overall micro accuracy plus
Easy/Hard and Short/Medium/Long accuracies). Code transcribed with attribution (MIT).

How the upstream decision rule maps onto a closed case:

- Options keep upstream's A-D order, so option `i` is letter `"ABCD"[i]`.
- `data.upstream_prompt` is upstream's filled 0-shot prompt with the literal `$DOC$` left in place; replacing it
  with the case evidence (the stripped context, stored once) gives upstream's prompt exactly.
- `upstream_choice(text)` applies upstream's `extract_answer` to a reply: one-hot on the extracted letter, `None`
  (decline) when nothing matches, which upstream scores wrong (`compensated = False`). An empty reply is not
  scored upstream (`get_pred` skips it and the next run re-queries it), so it raises instead.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
UPSTREAM_COMMIT = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
SOURCES = (
    Source(
        file="data.json",
        url=f"https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/{COMMIT}/data.json",
        sha256="15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
    ),
)

LETTERS = "ABCD"
_CHOICE_KEYS: tuple[str, ...] = ("choice_A", "choice_B", "choice_C", "choice_D")

# -- upstream prompts/0shot.txt and pred.py, transcribed (THUDM/LongBench @ 2e00731, MIT) ---------------------
TEMPLATE_0SHOT = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""


def upstream_prompt(context: str, question: str, choices: Sequence[str]) -> str:
    """`get_pred`'s 0-shot prompt: `$DOC$` first, then the question and choices, each `.strip()`-ed."""
    prompt = TEMPLATE_0SHOT.replace("$DOC$", context.strip()).replace("$Q$", question.strip())
    for letter, choice in zip(LETTERS, choices, strict=True):
        prompt = prompt.replace(f"$C_{letter}$", choice.strip())
    return prompt


def extract_answer(response: str) -> str | None:
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    match = re.search(r"The correct answer is ([A-D])", response)
    if match:
        return match.group(1)
    return None


def upstream_choice(text: str) -> list[float] | None:
    """One-hot on upstream's extracted letter, or None (decline) when nothing matches; raises on an empty reply."""
    if text == "":
        raise ValueError("LongBench v2 does not score an empty reply: get_pred skips it and the next run re-queries it")
    letter = extract_answer(text.strip())
    if letter is None:
        return None
    return [float(letter == option) for option in LETTERS]


# -- data ------------------------------------------------------------------------------------------------
def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = json.loads((raw / "data.json").read_text(encoding="utf-8"))
    for row in rows:
        context = str(row["context"]).strip()
        question = str(row["question"]).strip()
        options = [str(row[key]).strip() for key in _CHOICE_KEYS]
        answer = LETTERS.find(str(row["answer"]))
        if answer < 0 or len(str(row["answer"])) != 1:
            raise ValueError(f"LongBench v2 {row['_id']}: answer {row['answer']!r} is not one of A-D")
        domain = str(row["domain"])
        difficulty = str(row["difficulty"])
        # Questions sharing one long document stay on one side of the dev/heldout split.
        group = "ctx-" + hashlib.blake2b(context.encode("utf-8"), digest_size=8).hexdigest()
        yield closed.pair(
            str(row["_id"]),
            context,
            [(question, options, answer)],
            group=group,
            band=f"{domain}: {difficulty}",
            data={
                "domain": domain,
                "sub_domain": str(row["sub_domain"]),
                "difficulty": difficulty,
                "length": str(row["length"]),
                "upstream_prompt": upstream_prompt("$DOC$", question, options),
            },
            fixed=True,
        )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`result.py`: overall micro accuracy; difficulty is easy or else hard, length short, medium or else long."""
    hits: dict[str, list[float]] = {"overall": [], "easy": [], "hard": [], "short": [], "medium": [], "long": []}
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        acc = float(record.metrics["correct"])
        data = case.payload["data"]
        hits["overall"].append(acc)
        hits["easy" if data["difficulty"] == "easy" else "hard"].append(acc)
        hits[data["length"] if data["length"] in ("short", "medium") else "long"].append(acc)
    return {name: sum(values) / len(values) for name, values in hits.items() if values}


BENCHMARK = closed.benchmark(
    "longbench_v2",
    read,
    area="Long context and retrieval",
    mission="Read the long-context evidence carefully and select the single correct option.",
    sources=SOURCES,
    licence="Apache-2.0",
    heldout=0.5,
    summary=summary,
    scale=score.Scale(floor=0.25, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="THUDM/LongBench",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="pred.py::get_pred",
    ),
    scorer_note=(
        "Headline is summary `overall` (upstream result.py's Overall: micro accuracy, the plain mean of `correct`), "
        "with easy/hard/short/medium/long beside it; upstream prints each as round(100 * x, 1). `correct` is upstream's "
        "per-question verdict (extract_answer, pred == answer; no match scores 0). A closed solver reproduces it with "
        "`upstream_choice` on a reply to `data.upstream_prompt` (0-shot, `$DOC$` = evidence). Solver's job, not "
        "reproduced here: upstream's middle truncation of the prompt to the model's window (120k tokens for most "
        "models), temperature 0.1 / 128 new tokens, and re-querying empty replies, which upstream never scores."
    ),
)
