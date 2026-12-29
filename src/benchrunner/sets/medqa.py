"""MedQA (USMLE 4-Option): 1,273 clinical medical board licensing exam multiple-choice questions.

Upstream: Jin et al. 2020, `jind11/MedQA` @ `27b02f66aac217933c9648a06f82e9f720377925` (MIT), the US
`4_options/phrases_no_exclude_test.jsonl` split the paper reports, read from the Hugging Face mirror
`GBaker/MedQA-USMLE-4-options` (same file). The repository's only evaluator is the IR baseline's
`IR/aristomini/solvers/textsearch.py::extract_answers`: each option gets a confidence, `answer_to_selection`
picks the first option whose confidence is strictly greater than every earlier one (starting from 0), and
accuracy is `num_corrects / len(answers)`.

How the upstream decision rule maps onto a closed case:

- Options keep upstream's A-D order (`from_jsonl_ours`), so option `i` is letter `"ABCD"[i]`.
- The solver's probabilities are upstream's confidences: `correct` is 1 iff `answer_to_selection` would pick the
  gold option, so a tie goes to the earliest tied option, not split (upstream quirk; a uniform row picks A).
- Headline: upstream's single accuracy, `summary["accuracy"]`, the plain mean of `correct`.
- MetaMap phrases stay in `aux` (outside solver inputs); upstream's scorer never reads them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18"
UPSTREAM_COMMIT = "27b02f66aac217933c9648a06f82e9f720377925"
SOURCE_FILE = "phrases_no_exclude_test.jsonl"
SOURCES: tuple[Source, ...] = (
    Source(
        file=SOURCE_FILE,
        url=f"https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/{COMMIT}/{SOURCE_FILE}",
        sha256="c3b905ccfa66152dc25afbcb2c10e86c0bdb208824f0658fcdb2c040f60a2beb",
    ),
)

LETTERS = "ABCD"


def answer_to_selection(confidences: Sequence[float]) -> int | None:
    """Upstream `answer_to_selection`: the first strictly greatest confidence above 0, or None."""
    max_confidence = 0.0
    best = None
    for index, confidence in enumerate(confidences):
        if confidence > max_confidence:
            max_confidence = confidence
            best = index
    return best


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics, with `correct` from upstream's first-strict-maximum selection instead of tie-splitting."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    probs = predictions[0]
    gold = closed.answers_of(answer)[0]
    metrics["correct"] = float(probs is not None and answer_to_selection(probs) == gold)
    return metrics


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    lines = (raw / SOURCE_FILE).read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(line for line in lines if line.strip()):
        row = json.loads(line)
        question = str(row["question"]).strip()
        options = [str(row["options"][LETTERS[i]]).strip() for i in range(len(row["options"]))]
        answer = LETTERS.find(str(row["answer_idx"]))
        if not 0 <= answer < len(options) or row["options"][row["answer_idx"]] != row["answer"]:
            raise ValueError(f"MedQA line {idx}: answer_idx {row['answer_idx']!r} does not name the answer text")

        norm_q = " ".join(question.lower().split())
        q_digest = hashlib.blake2b(norm_q.encode("utf-8"), digest_size=8).hexdigest()
        cid = "medqa-" + hashlib.blake2b(f"{idx}:{norm_q}".encode(), digest_size=6).hexdigest()
        step = str(row["meta_info"])
        phrases = [str(p).strip() for p in row.get("metamap_phrases") or [] if str(p).strip()]
        yield closed.pair(
            cid,
            question,
            [("Which option is the single best clinical answer?", options, answer)],
            group=f"q-{q_digest}",
            band=step,
            data={"exam_step": step},
            aux={"metamap_phrases": phrases} if phrases else None,
            fixed=True,
        )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream `extract_answers`: accuracy = num_corrects / len(answers)."""
    hits = [float(records[case.id].metrics["correct"]) for case in cases if case.id in records]
    return {"accuracy": sum(hits) / len(hits)} if hits else {}


BENCHMARK = closed.benchmark(
    "medqa",
    read,
    area="Living systems and medicine",
    mission="Select the single most clinically accurate answer to the USMLE medical board question.",
    sources=SOURCES,
    licence="CC-BY-4.0",
    heldout=0.75,
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=0.25, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="jind11/MedQA",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="IR/aristomini/solvers/textsearch.py::extract_answers",
    ),
    scorer_note=(
        "Headline is summary `accuracy` (upstream extract_answers: num_corrects / len, the plain mean of `correct`). "
        "`correct` applies upstream's answer_to_selection to the solver's probabilities: the first option strictly "
        "above every earlier one wins, so ties go to the earliest option (a uniform row picks A; 353 of 1,273 golds "
        "are A) instead of being split. Upstream has no prompt (its IR baseline scores `stem + ' ' + option` per "
        "option); upstream crashes when no confidence is above 0, which a declined case scores 0 here."
    ),
)

__all__ = ["BENCHMARK", "COMMIT", "SOURCES", "SOURCE_FILE", "answer_to_selection", "grade", "read", "summary"]
