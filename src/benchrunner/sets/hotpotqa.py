"""HotpotQA (Distractor): 7,405 two-hop multi-document bridge and comparison QA items.

Data: Yang et al. 2018, distractor dev set as published by the authors' `hotpotqa/hotpot_qa` Hugging Face
repository (CC-BY-SA-4.0). Each item presents 10 Wikipedia passages (2 gold + 8 distractors) and a
multi-hop question. Ground-truth `supporting_facts` stay outside `items.jsonl` (in `aux.jsonl`).

Scoring: transcribed from hotpotqa/hotpot @ 3635853403a8735609ee997664e1528f4480762a,
`hotpot_evaluate_v1.py` (Apache-2.0): `normalize_answer`, `f1_score` (with its yes/no/noanswer guard)
and `exact_match_score`, as `update_answer` applies them. Upstream averages each over every question,
so the per-item `exact`, `f1`, `precision` and `recall` are its `em`, `f1`, `prec` and `recall` as plain means.

Upstream scores a predicted answer string. Every prompt states the format a free-form response must
end with, and `extract_prediction` applies only that rule (shared with MuSiQue and DROP).
"""

from __future__ import annotations

import hashlib
import re
import string
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source
from ..types import ProvenanceClass, UpstreamPin

EVAL_REPO = "hotpotqa/hotpot"
EVAL_COMMIT = "3635853403a8735609ee997664e1528f4480762a"
DATA_COMMIT = "1908d6afbbead072334abe2965f91bd2709910ab"
SOURCES = (
    Source(
        file="validation.parquet",
        url=f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{DATA_COMMIT}/distractor/validation-00000-of-00001.parquet",
        sha256="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
)

# The answer format every extractive-QA prompt states (HotpotQA, MuSiQue, DROP).
ANSWER_FORMAT = 'End your response with a final line of the form "Answer: <answer>".'
# A line that begins with the stated marker; bold or italic markdown around the word is allowed. It is matched
# at a line start only, and no two adjacent parts can consume the same character, so a padded line costs one
# linear pass (an earlier `\s*(.+?)\s*$` took cubic time on a long run of spaces).
_ANSWER_LINE_RE = re.compile(r"[ \t]*[*_]*answer[*_]*[ \t]*:", re.IGNORECASE)


def response_text(output: Mapping[str, Any] | None) -> str:
    """The solver's free-form response text."""
    if output is None:
        return ""
    if isinstance(output, Mapping):
        raw = output.get("text") if "text" in output else output.get("output")
        return "" if raw is None else str(raw)
    return str(output)


def extract_prediction(output: Mapping[str, Any] | None) -> str:
    """The predicted answer under the stated format: the rest of the last line that begins with `Answer:`.

    A response with no such line is taken whole, as upstream would score a bare answer string.
    """
    text = response_text(output)
    for line in reversed(text.splitlines()):
        marker = _ANSWER_LINE_RE.match(line)
        if marker:
            return line[marker.end() :].strip()
    return text.strip()


# -- Transcription of hotpot_evaluate_v1.py (hotpotqa/hotpot @ 3635853, Apache-2.0) ---------------------


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Upstream `f1_score`: `(f1, precision, recall)`; a yes/no/noanswer mismatch on either side scores zero."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    zero_metric = (0.0, 0.0, 0.0)

    if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return zero_metric
    if normalized_ground_truth in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return zero_metric

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return zero_metric
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    # Quirk kept: two answers that both normalize to "" ("The The", "!!!") match each other.
    return normalize_answer(prediction) == normalize_answer(ground_truth)


# -- BenchRunner adapter -----------------------------------------------------------------------------------


def _format_context(context: Mapping[str, Any]) -> str:
    titles = context.get("title") or ()
    sent_lists = context.get("sentences") or ()
    blocks: list[str] = []
    for idx, (title, sents) in enumerate(zip(titles, sent_lists, strict=False), start=1):
        body = " ".join(str(s).strip() for s in sents if str(s).strip())
        blocks.append(f"[{idx}] {str(title).strip()}\n{body}")
    return "\n\n".join(blocks)


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, "validation.parquet", fmt="parquet")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        question = str(row.get("question") or "").strip()
        target = str(row.get("answer") or "").strip()
        ctx = row.get("context")
        if not question or not target or not isinstance(ctx, Mapping):
            continue
        raw_id = str(row.get("id") or "").strip() or f"hotpot-{idx:05d}"
        cid = raw_id if raw_id not in seen_ids else f"{raw_id}-{idx}"
        seen_ids.add(cid)
        qtype = str(row.get("type") or "").strip() or "bridge"
        level = str(row.get("level") or "").strip() or "hard"
        passages = _format_context(ctx)
        prompt = f"Passages:\n\n{passages}\n\nQuestion: {question}\n\nGive a concise answer. {ANSWER_FORMAT}"
        group = "q-" + hashlib.blake2b(" ".join(question.lower().split()).encode("utf-8"), digest_size=8).hexdigest()
        sf = row.get("supporting_facts")
        aux = {"supporting_facts": dict(sf)} if isinstance(sf, Mapping) else None
        yield declarative.QAItem(
            id=cid,
            prompt=prompt,
            answer={"answer": target, "type": qtype, "band": qtype},
            group=group,
            band=qtype,
            data={"question_type": qtype, "level": level},
            aux=aux,
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Upstream `update_answer` for one question: EM, F1, precision and recall of the predicted answer."""
    if output is None:
        # Upstream's "missing answer" branch adds nothing to any sum, i.e. scores 0.
        return {"f1": 0.0, "exact": 0.0, "precision": 0.0, "recall": 0.0}
    prediction = extract_prediction(output)
    gold = answer["answer"]
    f1, precision, recall = f1_score(prediction, gold)
    return {"f1": f1, "exact": float(exact_match_score(prediction, gold)), "precision": precision, "recall": recall}


BENCHMARK = replace(
    declarative.qa_benchmark(
        "hotpotqa",
        read,
        grader=grade,
        metric="f1",
        area="Long context and retrieval",
        mission=f"Synthesize the relevant Wikipedia passages to answer the two-hop question concisely. {ANSWER_FORMAT}",
        sources=SOURCES,
        licence="CC-BY-SA-4.0",
        heldout=0.8,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=EVAL_REPO,
            commit=EVAL_COMMIT,
            dataset_revision=DATA_COMMIT,
            reviewed_at=EVAL_COMMIT,
            scorer_symbol="hotpot_evaluate_v1.py::update_answer",
        ),
    ),
    scorer_note=(
        "Answer metrics only: upstream's distractor evaluation also scores predicted supporting facts (sp_em, sp_f1) and "
        "the joint EM/F1, which need a supporting-fact prediction this task does not collect. Upstream scores a prediction "
        'string; here it is the rest of the last response line beginning with "Answer:" (the whole response when no line '
        'does), as every prompt states. Two dev answers ("The The", "!!!") normalize to empty, so upstream\'s F1 is 0 '
        "for any prediction on them: the reachable F1 is 7403/7405."
    ),
    uncredited_references=2,
)
