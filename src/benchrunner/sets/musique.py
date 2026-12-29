"""MuSiQue-Ans: 2,417 compositional 2-to-4-hop multi-document QA problems.

Data: Trivedi et al. TACL 2022 (CC-BY-4.0), `musique_ans_v1.0_dev.jsonl`, the answerable-only setting
(MuSiQue-Ans). The pinned `dgslibisey/MuSiQue` file is byte-identical (sha256 15fa6379...) to
`data/musique_ans_v1.0_dev.jsonl` in the authors' `musique_data_v1.0.zip`. Each item has 20 candidate
paragraphs; `is_supporting` flags and `question_decomposition` stay out of `items.jsonl` (supporting
indices go to `aux.jsonl`).

Scoring: transcribed from StonyBrookNLP/musique @ 922ac98f19a201998dbdae6d7f2887a5258dbdeb (CC-BY-4.0),
`metrics/answer.py`: `AnswerMetric` takes the max of `compute_exact` and the max of `compute_f1` over
`[answer] + answer_aliases`, as `evaluate_v1.0.py` calls it for every answerable question. Its headline
`answer_em` / `answer_f1` are the means of those values (rounded to 3 places for display), so the per-item
`exact` and `f1` are the headline as plain means.

Upstream scores a predicted answer string. Every prompt states the format a free-form response must end
with, and `hotpotqa.extract_prediction` applies only that rule.
"""

from __future__ import annotations

import collections
import hashlib
import re
import string
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source
from ..types import ProvenanceClass, UpstreamPin
from . import hotpotqa

EVAL_REPO = "StonyBrookNLP/musique"
EVAL_COMMIT = "922ac98f19a201998dbdae6d7f2887a5258dbdeb"
DATA_COMMIT = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
SOURCES = (
    Source(
        file="musique_ans_v1.0_dev.jsonl",
        url=f"https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/{DATA_COMMIT}/musique_ans_v1.0_dev.jsonl",
        sha256="15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
    ),
)


# -- Transcription of metrics/answer.py (StonyBrookNLP/musique @ 922ac98, CC-BY-4.0) --------------------


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text: str) -> str:
        regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
        return re.sub(regex, " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def get_tokens(s: str) -> list[str]:
    if not s:
        return []
    return normalize_answer(s).split()


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        # If either is no-answer, then F1 is 1 if they agree, 0 otherwise
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def metric_max_over_ground_truths(metric_fn: Any, prediction: str, ground_truths: Sequence[str]) -> float:
    # Quirk kept: upstream passes the prediction as `a_gold`; both metrics are symmetric, so it changes nothing.
    return max(metric_fn(prediction, ground_truth) for ground_truth in ground_truths)


# -- BenchRunner adapter -----------------------------------------------------------------------------------


def _extract_hop_metadata(cid: str) -> tuple[int, str]:
    prefix = cid.split("_", 1)[0].strip().lower()
    if len(prefix) >= 4 and prefix[0].isdigit() and prefix[1:4] == "hop":
        return int(prefix[0]), prefix
    return 2, prefix or "2hop"


def _dedup_answers(primary: str, aliases: Sequence[Any] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in [primary, *(aliases or ())]:
        text = str(raw or "").strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _format_paragraphs(paragraphs: Sequence[Mapping[str, Any]]) -> str:
    blocks: list[str] = []
    for pos, para in enumerate(paragraphs, start=1):
        title = str(para.get("title") or "").strip()
        body = str(para.get("paragraph_text") or "").strip()
        header = f"[{pos}] {title}" if title else f"[{pos}]"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, "musique_ans_v1.0_dev.jsonl", fmt="jsonl")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        # Upstream scores answers on answerable questions only (none in the -Ans file is unanswerable).
        if row.get("answerable") is False:
            continue
        question = str(row.get("question") or "").strip()
        primary = str(row.get("answer") or "").strip()
        paragraphs = row.get("paragraphs")
        if not question or not primary or not isinstance(paragraphs, list) or not paragraphs:
            continue
        raw_id = str(row.get("id") or "").strip() or f"musique-{idx:05d}"
        cid = raw_id if raw_id not in seen_ids else f"{raw_id}-{idx}"
        seen_ids.add(cid)

        hops, hop_type = _extract_hop_metadata(cid)
        all_answers = _dedup_answers(primary, row.get("answer_aliases"))
        passages = _format_paragraphs(paragraphs)
        prompt = f"Passages:\n\n{passages}\n\nQuestion: {question}\n\nGive a concise answer. {hotpotqa.ANSWER_FORMAT}"
        # Tie duplicate normalized questions together so identical questions never straddle splits.
        group = "q-" + hashlib.blake2b(" ".join(question.lower().split()).encode("utf-8"), digest_size=8).hexdigest()

        supporting_indices = [int(p["idx"]) for p in paragraphs if isinstance(p, Mapping) and p.get("is_supporting") and "idx" in p]
        aux: dict[str, Any] = {"supporting_indices": supporting_indices}
        if isinstance(row.get("question_decomposition"), list):
            aux["num_subquestions"] = len(row["question_decomposition"])

        band = f"{hops}hop"
        yield declarative.QAItem(
            id=cid,
            prompt=prompt,
            answer={
                "answer": primary,
                "answers": all_answers,
                "hops": hops,
                "band": band,
            },
            group=group,
            band=band,
            data={"hops": hops, "hop_type": hop_type},
            aux=aux,
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Upstream `AnswerMetric` for one question: max EM and max F1 over `answer` + `answer_aliases`."""
    # No response is an empty predicted answer (upstream requires a prediction line for every question).
    prediction = hotpotqa.extract_prediction(output)
    ground_truths = answer["answers"]
    return {
        "exact": float(metric_max_over_ground_truths(compute_exact, prediction, ground_truths)),
        "f1": float(metric_max_over_ground_truths(compute_f1, prediction, ground_truths)),
    }


BENCHMARK = replace(
    declarative.qa_benchmark(
        "musique",
        read,
        grader=grade,
        metric="f1",
        area="Long context and retrieval",
        mission=f"Reason across the supporting passages step-by-step and state the concise final answer. {hotpotqa.ANSWER_FORMAT}",
        sources=SOURCES,
        licence="CC-BY-4.0",
        heldout=0.75,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=EVAL_REPO,
            commit=EVAL_COMMIT,
            dataset_revision=DATA_COMMIT,
            reviewed_at=EVAL_COMMIT,
            scorer_symbol="metrics/answer.py::AnswerMetric",
        ),
    ),
    scorer_note=(
        "MuSiQue-Ans, answer metrics only: upstream's evaluate_v1.0.py also reports support_f1 over predicted supporting "
        "paragraphs, which this task does not collect, and the MuSiQue-Full sufficiency metrics belong to the full file, "
        "which is not ingested. Upstream scores a prediction string; here it is the rest of the last response line beginning "
        'with "Answer:" (the whole response when no line does), as every prompt states.'
    ),
)
