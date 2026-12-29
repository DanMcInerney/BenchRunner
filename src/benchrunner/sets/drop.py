"""DROP: 9,536 discrete reasoning over paragraphs questions (counting, arithmetic, sorting, dates).

Data: the official release (Dua et al. NAACL 2019, CC-BY-SA-4.0), `drop_dataset/drop_dataset_dev.json`
inside allennlp's `drop_dataset.zip`, the file upstream's evaluator reads. Every question of the dev set
is a case: the key holds upstream's candidate set, the original `answer` followed by every
`validated_answers` entry, each kept whole (a number, a date or a set of spans) as
`answer_json_to_strings` renders it. Questions sharing a passage share a split group. Query
`28553293-d719-441b-8f00-ce3dc6df5398` appears twice in the release; the second copy is
`28553293-d719-441b-8f00-ce3dc6df5398-320` (its position in file order).

Scoring: transcribed from allenai/allennlp-reading-comprehension @ 14fc0a424441de1b1c9cba8745f678df447b407f,
`allennlp_rc/eval/drop_eval.py` (Apache-2.0): `get_metrics` with its helpers, `answer_json_to_strings`, and
the per-question loop of `evaluate_json` (max EM and max F1 over the candidates, skipping a candidate whose
first string is blank). Upstream's headline is the mean of those per-question values (`global_em`,
`global_f1`), so the per-item `f1` and `exact` are its headline as plain means.

Upstream scores a predicted answer string, or a list of strings for several spans. Every prompt states how
a free-form response becomes that prediction, and `grade` applies exactly that rule: the answer is the
rest of the last line beginning with `Answer:` (`hotpotqa.extract_prediction`), and `|` separates the
spans of a multi-span answer (the prompt asks for ` | `; blank pieces are dropped). A structured output
`{"spans": [...]}` is taken as the list itself.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import declarative, score
from ..dataset import Case, Source
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin
from . import hotpotqa

EVAL_REPO = "allenai/allennlp-reading-comprehension"
EVAL_COMMIT = "14fc0a424441de1b1c9cba8745f678df447b407f"
SOURCES = (
    Source(
        file="drop_dataset.zip",
        url="https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip",
        sha256="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6",
    ),
)
_DEV_MEMBER = "drop_dataset/drop_dataset_dev.json"

SPAN_SEPARATOR = "|"
INSTRUCTION = (
    "Answer with a number, a date, or one or more spans from the passage. End your response with a final line "
    f'of the form "Answer: <answer>"; if the answer is several spans, separate them with " {SPAN_SEPARATOR} ".'
)


# -- Transcription of drop_eval.py (allennlp-reading-comprehension @ 14fc0a42, Apache-2.0) ----------------
# Kept line-for-line so every quirk survives: `_tokenize` splits on spaces and hyphens only (a newline stays
# inside a token), punctuation is kept on anything `float()` accepts, and F1 is rounded to 2 places.

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EXCLUDE = set(string.punctuation)


def _remove_articles(text: str) -> str:
    return re.sub(_ARTICLES_RE, " ", text)


def _white_space_fix(text: str) -> str:
    return " ".join(text.split())


def _remove_punc(text: str) -> str:
    if not _is_number(text):
        return "".join(ch for ch in text if ch not in _EXCLUDE)
    return text


def _lower(text: str) -> str:
    return text.lower()


def _tokenize(text: str) -> list[str]:
    return re.split(" |-", text)


def _normalize_answer(text: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    parts = [_white_space_fix(_remove_articles(_normalize_number(_remove_punc(_lower(token))))) for token in _tokenize(text)]
    parts = [part for part in parts if part.strip()]
    return " ".join(parts).strip()


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _normalize_number(text: str) -> str:
    if _is_number(text):
        return str(float(text))
    return text


def _answer_to_bags(answer: str | Sequence[str]) -> tuple[list[str], list[set[str]]]:
    raw_spans = answer if isinstance(answer, list | tuple) else [answer]
    normalized_spans: list[str] = []
    token_bags: list[set[str]] = []
    for raw_span in raw_spans:
        normalized_span = _normalize_answer(raw_span)
        normalized_spans.append(normalized_span)
        token_bags.append(set(normalized_span.split()))
    return normalized_spans, token_bags


def _align_bags(predicted: list[set[str]], gold: list[set[str]]) -> np.ndarray:
    """Optimal 1-1 alignment between gold and predicted bags, then the aligned F1 per gold bag."""
    scores = np.zeros([len(gold), len(predicted)])
    for gold_index, gold_item in enumerate(gold):
        for pred_index, pred_item in enumerate(predicted):
            if _match_numbers_if_present(gold_item, pred_item):
                scores[gold_index, pred_index] = _compute_f1(pred_item, gold_item)
    row_ind, col_ind = linear_sum_assignment(-scores)

    max_scores = np.zeros([max(len(gold), len(predicted))])
    for row, column in zip(row_ind, col_ind, strict=True):
        max_scores[row] = max(max_scores[row], scores[row, column])
    return max_scores


def _compute_f1(predicted_bag: set[str], gold_bag: set[str]) -> float:
    intersection = len(gold_bag.intersection(predicted_bag))
    precision = 1.0 if not predicted_bag else intersection / float(len(predicted_bag))
    recall = 1.0 if not gold_bag else intersection / float(len(gold_bag))
    return (2 * precision * recall) / (precision + recall) if not (precision == 0.0 and recall == 0.0) else 0.0


def _match_numbers_if_present(gold_bag: set[str], predicted_bag: set[str]) -> bool:
    gold_numbers = {word for word in gold_bag if _is_number(word)}
    predicted_numbers = {word for word in predicted_bag if _is_number(word)}
    return (not gold_numbers) or bool(gold_numbers.intersection(predicted_numbers))


def get_metrics(predicted: str | Sequence[str], gold: str | Sequence[str]) -> tuple[float, float]:
    """Upstream `get_metrics`: `(exact_match, f1)` of one prediction against one whole gold answer."""
    predicted_bags = _answer_to_bags(predicted)
    gold_bags = _answer_to_bags(gold)
    same_spans = set(predicted_bags[0]) == set(gold_bags[0]) and len(predicted_bags[0]) == len(gold_bags[0])
    exact_match = 1.0 if same_spans else 0.0
    f1_per_bag = _align_bags(predicted_bags[1], gold_bags[1])
    f1 = round(np.mean(f1_per_bag), 2)
    return exact_match, float(f1)


def answer_json_to_strings(answer: Mapping[str, Any]) -> tuple[tuple[str, ...], str]:
    """Upstream `answer_json_to_strings`: one release answer as `(strings, type)`; a number wins over spans and dates."""
    if answer.get("number"):
        return (str(answer["number"]),), "number"
    if answer.get("spans"):
        return tuple(answer["spans"]), "span" if len(answer["spans"]) == 1 else "spans"
    if "date" in answer:
        date = answer["date"]
        return (f"{date['day']} {date['month']} {date['year']}",), "date"
    raise ValueError(f"Answer type not found, should be one of number, spans or date at: {json.dumps(answer)}")


def best_over_candidates(predicted: str | Sequence[str], candidates: Sequence[Sequence[str]]) -> tuple[float, float]:
    """The per-question loop of upstream `evaluate_json`: max EM and max F1 over the whole candidate answers."""
    max_em_score = 0.0
    max_f1_score = 0.0
    for gold_answer in candidates:
        em_score, f1_score = get_metrics(predicted, tuple(gold_answer))
        if gold_answer[0].strip() != "":
            max_em_score = max(max_em_score, em_score)
            max_f1_score = max(max_f1_score, f1_score)
    return max_em_score, max_f1_score


# -- BenchRunner adapter -----------------------------------------------------------------------------------


def _questions(raw: Path) -> Iterator[tuple[str, str, dict[str, Any]]]:
    with zipfile.ZipFile(raw / SOURCES[0].file) as zf:
        data = json.loads(zf.read(_DEV_MEMBER).decode("utf-8"))
    for section_id, section in data.items():
        for qa in section["qa_pairs"]:
            yield section_id, section["passage"], qa


def read(raw: Path) -> Iterator[declarative.QAItem]:
    seen_ids: set[str] = set()
    for idx, (section_id, passage_raw, qa) in enumerate(_questions(raw)):
        passage = str(passage_raw or "").strip()
        question = str(qa.get("question") or "").strip()
        rendered = [answer_json_to_strings(a) for a in [qa["answer"], *(qa.get("validated_answers") or ())]]
        candidates = [list(strings) for strings, _ in rendered]
        types = [kind for _, kind in rendered]

        raw_qid = str(qa.get("query_id") or "").strip() or f"drop-{idx:05d}"
        cid = raw_qid if raw_qid not in seen_ids else f"{raw_qid}-{idx}"
        seen_ids.add(cid)
        # Group by normalized passage text so all questions on the same passage stay on one side of any split.
        group = "p-" + hashlib.blake2b(" ".join(passage.lower().split()).encode("utf-8"), digest_size=8).hexdigest()
        yield declarative.QAItem(
            id=cid,
            prompt=f"Passage:\n{passage}\n\nQuestion: {question}\n\n{INSTRUCTION}",
            answer={"candidates": candidates, "types": types, "band": types[0]},
            group=group,
            band=types[0],
            data={"section_id": section_id},
        )


def predicted_answer(output: Mapping[str, Any]) -> str | list[str]:
    """The prediction upstream would read from its predictions file, under the format every prompt states."""
    if isinstance(output, Mapping) and isinstance(output.get("spans"), list):
        return [str(span) for span in output["spans"]]
    text = hotpotqa.extract_prediction(output)
    if SPAN_SEPARATOR not in text:
        return text
    spans = [piece.strip() for piece in text.split(SPAN_SEPARATOR) if piece.strip()]
    return spans or ""


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Upstream per-question DROP `(exact, f1)`: the max over the original and validated answers."""
    if output is None:
        # Upstream's "Missing prediction" branch.
        return {"exact": 0.0, "f1": 0.0}
    em, f1 = best_over_candidates(predicted_answer(output), answer["candidates"])
    return {"exact": em, "f1": f1}


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Answer each case with its first scorable candidate (the original annotation), spans joined as the prompt states."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        gold = next(c for c in answers[case.id]["candidates"] if c[0].strip())
        return SolveResult(output={"text": f"Answer: {f' {SPAN_SEPARATOR} '.join(gold)}"})

    return FunctionSolver(name="gold", generate_fn=_solve)


BENCHMARK = replace(
    declarative.qa_benchmark(
        "drop",
        read,
        grader=grade,
        metric="f1",
        area="Long context and retrieval",
        mission=(
            "Perform discrete reasoning (counting, arithmetic, sorting, dates) over the passage. End with a final line "
            f'"Answer: <answer>", separating the spans of a multi-span answer with " {SPAN_SEPARATOR} ".'
        ),
        sources=SOURCES,
        licence="CC-BY-SA-4.0",
        heldout=0.8,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        gold_solver=_gold_solver,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=EVAL_REPO,
            commit=EVAL_COMMIT,
            dataset_revision="drop_dataset.zip@sha256:39d2278a29fd",
            reviewed_at=EVAL_COMMIT,
            scorer_symbol="allennlp_rc/eval/drop_eval.py::evaluate_json",
        ),
    ),
    scorer_note=(
        "Upstream (drop_eval.py) scores a prediction string or list of strings; here that prediction is the rest of the "
        'last response line beginning with "Answer:" (the whole response when no line does), split into spans at "|", '
        "both stated in every prompt. Query 28553293-d719-441b-8f00-ce3dc6df5398 occurs twice in the release: upstream "
        "scores both copies with one prediction, here each copy is its own case. Upstream's per-answer-type breakdown is not reported."
    ),
)
