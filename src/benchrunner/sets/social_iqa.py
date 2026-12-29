"""SocialIQA (Social Interaction QA): 1,954 3-option social commonsense multiple-choice questions.

Upstream: Sap et al. (EMNLP 2019, AI2, CC-BY-4.0). Data: the dev split via the `lighteval/siqa` mirror at
`COMMIT`, row-for-row identical to AI2's `socialiqa-train-dev.zip` (`dev.jsonl` + `dev-labels.lst`).
Evaluator of record: the authors released no scorer and AI2's leaderboard (accuracy over one predicted
label per question) is offline, so this follows the public `EleutherAI/lm-evaluation-harness` @ v0.4.2
(`4600d6bf`, MIT) `social_iqa` task, as pinned for `wmdp`: per-row `acc` from
`lm_eval/api/task.py::ConfigurableTask.process_results` (`np.argmax` over answerA..C, the first maximum
on ties) and its mean, which is the per-case `correct` mean.

Questions sharing an identical social `context` share a `Case.group` so related items never
straddle `dev`/`heldout`. Choice positions are deterministically permuted (`fixed=False`), and
case IDs are neutral hashes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .. import closed, declarative, score
from ..dataset import Case, Source
from ..types import Misconfigured, ProvenanceClass, UpstreamPin
from .wmdp import UPSTREAM_COMMIT, shuffled_order

COMMIT = "54c6a1f8cb6daf4f5abf24a601852612fb35eb25"
"""HF dataset revision of `lighteval/siqa`."""
SOURCES: tuple[Source, ...] = (
    Source(
        file="validation-00000-of-00001-90bb85eab85fcfa8.parquet",
        url=f"https://huggingface.co/datasets/lighteval/siqa/resolve/{COMMIT}/data/validation-00000-of-00001-90bb85eab85fcfa8.parquet",
        sha256="c31b6e7af3b75319f5c9f6b8971d2aa4626e4670f2c96eecbd86d17720f24c14",
    ),
)

_LABEL_TO_IDX: Mapping[str, int] = {"1": 0, "2": 1, "3": 2, "a": 0, "b": 1, "c": 2}


def _intent_bucket(question: str) -> str:
    q = question.lower()
    if "feel" in q:
        return "feel"
    if "want" in q:
        return "want"
    if "need" in q:
        return "need"
    if "describe" in q or "kind of person" in q:
        return "trait"
    if "happen" in q or "after" in q or "next" in q:
        return "effect"
    if "why" in q:
        return "intent"
    return "other"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = declarative.read_records(raw, "validation-00000-of-00001-90bb85eab85fcfa8.parquet", fmt="parquet")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        context = str(row.get("context") or "").strip()
        question = str(row.get("question") or "").strip()
        opt_a = str(row.get("answerA") or "").strip()
        opt_b = str(row.get("answerB") or "").strip()
        opt_c = str(row.get("answerC") or "").strip()
        raw_label = str(row.get("label") or "").strip().lower()
        if not context or not question or not opt_a or not opt_b or not opt_c:
            continue
        ans_idx = _LABEL_TO_IDX.get(raw_label)
        if ans_idx is None:
            continue

        digest = hashlib.blake2b(f"siqa\x1f{idx}\x1f{context}\x1f{question}".encode(), digest_size=6).hexdigest()
        cid = f"siqa-{digest}"
        if cid in seen_ids:
            suffix = 1
            while f"{cid}-{suffix}" in seen_ids:
                suffix += 1
            cid = f"{cid}-{suffix}"
        seen_ids.add(cid)

        norm_ctx = " ".join(context.lower().split())
        group = "siqa-ctx-" + hashlib.blake2b(norm_ctx.encode("utf-8"), digest_size=8).hexdigest()
        intent = _intent_bucket(question)
        options = [opt_a, opt_b, opt_c]
        case, key = closed.pair(cid, context, [(question, options, ans_idx)], group=group, data={"intent": intent}, band=intent)
        key["order"] = shuffled_order(cid, options)
        yield case, key


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics, with `correct` = lm-eval `acc`: `np.argmax` over answerA..C in upstream order."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    if not isinstance(answer, Mapping) or "order" not in answer:
        raise Misconfigured("social_iqa: the ingested key predates the upstream option order; re-ingest social_iqa")
    probs, order = predictions[0], answer["order"]
    if probs is None:
        metrics["correct"] = 0.0
        return metrics
    upstream_order = [0.0] * len(order)
    for shown, position in enumerate(order):
        upstream_order[position] = probs[shown]
    metrics["correct"] = float(int(np.argmax(upstream_order)) == order[closed.answers_of(answer)[0]])
    return metrics


BENCHMARK = declarative.mc_benchmark(
    "social_iqa",
    read,
    area="Minds and society",
    mission="Use social commonsense reasoning to infer the most plausible interpersonal intent, reaction, motivation, or consequence from the given situation.",
    sources=SOURCES,
    licence="CC-BY-4.0",
    heldout=0.5,
    fixed=False,
    grade_fn=grade,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="EleutherAI/lm-evaluation-harness",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="lm_eval/api/task.py::ConfigurableTask.process_results",
    ),
    scorer_note=(
        "Headline is accuracy, the per-case `correct` mean (lm-eval social_iqa acc: argmax in answerA..C order, "
        "first maximum on ties). Departures: lm-eval scores each answer's log-likelihood after 'Q: <context> "
        "<question>\\nA:'; here the solver sees context, question and shuffled options as a closed choice, and the "
        "payload carries a heuristic question-intent tag (`data.intent`) that is not upstream's."
    ),
)
