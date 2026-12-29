"""BEA 2025 tutor replies: rate AI/human tutor responses on four pedagogical dimensions.

Upstream: Kochmar et al. 2025, BEA 2025 Shared Task on Pedagogical Ability Assessment of AI-powered Tutors, data
`kaushal0494/UnifyingAITutorEvaluation` (MRBench v3, CC BY-SA 4.0). Tracks 1-4 (Mistake Identification, Mistake
Location, Providing Guidance, Actionability) are 3-way classifications (Yes / To some extent / No) ranked separately
by exact macro-F1, with exact accuracy and lenient macro-F1 / accuracy ("Yes" and "To some extent" merged) beside it.
The shared task's test labels are not released, so every annotated reply of the released devset
(`mrbench_v3_devset.json`, 300 dialogues, 2,476 replies x 4 dimensions) is a case, split by dialogue.

No scorer code is published: the rule is read from the shared-task definition and the four leaderboards per track in
`Final_Leaderboards/` (`*_main` = exact macro-F1, `*_exact-acc`, `*_lenient-F1`, `*_lenient-acc`); macro-F1 is
scikit-learn's over the labels present in gold or prediction, zero when undefined. A closed answer's tied top options split the prediction.
Headline: the per-track `summary["<Dimension>.exact_macro_f1"]`; there is no cross-track headline upstream.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import closed, score
from ..dataset import Case, Source, rank
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "bbef521ddb875f2cc8a5ee798f4066965a7cfd8a"
SOURCES = (
    Source(
        file="BEA_Shared_Task_2025_Datasets/mrbench_v3_devset.json",
        url=f"https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/{COMMIT}/BEA_Shared_Task_2025_Datasets/mrbench_v3_devset.json",
        sha256="a395feab801de50d44b73e1e9b88f84824a1f1d92e15ae86842d90c2b6dbf33c",
    ),
)

POINTS = {
    "Mistake_Identification": "Does the tutor's reply recognise that the student has made a mistake?",
    "Mistake_Location": "Does the tutor's reply point to where the student's mistake is?",
    "Providing_Guidance": "Does the tutor's reply give correct and relevant guidance (an explanation, a hint, an example)?",
    "Actionability": "Is it clear from the tutor's reply what the student should do next?",
}
MARKS = ("Yes", "To some extent", "No")
SHARES = ("pred_yes", "pred_to_some_extent", "pred_no")  # per-case predicted share of each mark
LENIENT = (0, 0, 1)  # lenient evaluation merges "Yes" and "To some extent"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    dialogues = json.loads((raw / "BEA_Shared_Task_2025_Datasets" / "mrbench_v3_devset.json").read_text())
    for dialogue in dialogues:
        conversation = dialogue["conversation_id"]
        history = dialogue["conversation_history"].replace("\xa0", " ").strip()
        for writer, reply in dialogue["tutor_responses"].items():
            text = reply["response"].replace("\xa0", " ").strip()
            writer_tag = f"t{rank(writer + '/' + conversation, 'tutor') % 10000:04d}"
            for point, question in POINTS.items():
                mark = reply["annotation"][point]
                # The dimension stays out of the id: its label skew would read as an id-level hint.
                digest = hashlib.blake2b(f"{conversation}/{writer}/{point}".encode(), digest_size=4).hexdigest()
                yield closed.pair(
                    f"{conversation}/{writer_tag}/{digest}",
                    f"Dialogue so far:\n{history}\n\nThe tutor's next reply:\n{text}",
                    [(question, list(MARKS), MARKS.index(mark))],
                    group=conversation.split("_")[0],
                    data={"point": point, "history": history, "reply": text},
                    band=f"{point}: {mark}",
                    fixed=True,
                )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics plus the predicted share of each mark (tied top options split; none when declined)."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    shares = closed.tie_weights(predictions[0]) if predictions[0] is not None else np.zeros(len(MARKS))
    metrics.update({name: float(share) for name, share in zip(SHARES, shares, strict=True)})
    return metrics


def _macro_f1(gold: Sequence[int], shares: np.ndarray) -> float:
    """sklearn `f1_score(average="macro")` over labels in gold or prediction (zero_division -> 0), shares as counts."""
    width = shares.shape[1]
    truth = np.eye(width)[np.asarray(gold)]
    tp = (truth * shares).sum(axis=0)
    support, predicted = truth.sum(axis=0), shares.sum(axis=0)
    present = (support > 0) | (predicted > 0)
    denominator = support + predicted
    f1 = np.divide(2 * tp, denominator, out=np.zeros(width), where=denominator > 0)
    return float(f1[present].mean())


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Per track: exact and lenient macro-F1 and accuracy."""
    gold: dict[str, list[int]] = defaultdict(list)
    shares: dict[str, list[list[float]]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        point = case.payload["data"]["point"]
        gold[point].append(int(closed.answers_of(answers[case.id])[0]))
        shares[point].append([float(record.metrics[name]) for name in SHARES])
    out: dict[str, float] = {}
    merge = np.eye(2)[list(LENIENT)]
    for point in POINTS:
        if not gold[point]:
            continue
        g, s = np.array(gold[point]), np.array(shares[point])
        lenient_g, lenient_s = np.array(LENIENT)[g], s @ merge
        out[f"{point}.exact_macro_f1"] = _macro_f1(g, s)
        out[f"{point}.exact_accuracy"] = float(s[np.arange(len(g)), g].mean())
        out[f"{point}.lenient_macro_f1"] = _macro_f1(lenient_g, lenient_s)
        out[f"{point}.lenient_accuracy"] = float(lenient_s[np.arange(len(g)), lenient_g].mean())
    return out


BENCHMARK = closed.benchmark(
    "bea",
    read,
    area="Minds and society",
    sources=SOURCES,
    heldout=0.67,
    licence="CC BY-SA 4.0",
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="kaushal0494/UnifyingAITutorEvaluation",
        commit=COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=COMMIT,
        scorer_symbol="BEA_Shared_Task_2025_Datasets/Final_Leaderboards/MI_main.pdf::main",
    ),
    scorer_note=(
        "Headline is the per-track summary `<Dimension>.exact_macro_f1` (BEA 2025 tracks 1-4 are ranked separately), "
        "with exact accuracy and lenient ('Yes' + 'To some extent' merged) macro-F1 and accuracy beside it. Upstream "
        "publishes no scorer: the rule is read from the shared-task definition, not executed. Its test labels are "
        "unreleased, so cases are the released devset split by dialogue; numbers are not comparable to the leaderboard. "
        "A closed answer's tied top marks split the prediction; a declined answer predicts no mark."
    ),
)
