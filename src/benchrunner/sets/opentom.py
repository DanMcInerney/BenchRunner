"""OpenToM: 13,708 physical and psychological Theory-of-Mind questions over 596 natural narratives.

Upstream: Xu et al. (ACL 2024). Evaluator of record: `SeacowX/OpenToM` @ `3f22b662` (CC-BY-NC-4.0),
`src/evaluate.py::main` over `src/evaluate/opentom_evaluator.py::OpenToMEvaluator.evaluate`. Data:
`opentom.json` from the HF mirror at `COMMIT`, byte-identical to the GitHub repo's `data/opentom.json`.

Question types: `attitude`; `location-fo` / `location-so` (coarse Yes/No, or fine: the precise place);
`multihop-fo` / `multihop-so` (container fullness, or accessibility).

Reproduced from upstream (the chosen option's text is the "prediction" upstream's string rules label):
- Labels per row via upstream's `check_*` rules, quirks included. Notably `evaluate` unpacks
  `mover, affected_char, eoi, original_place, move_to_place = plot_info.values()` positionally, while the
  released `plot_info` is ordered (mover, eoi, original_place, move_to_place, observer); fine-location rows
  are therefore labelled against (move_to_place, observer). Rows whose answer is the original place get no
  gold label and are dropped, and a prediction is labelled by word overlap with those two strings.
  `remove_determinant` also strips any leading "a" / "an" / "the" without a word boundary ("attic" -> "ttic").
- Per group (fine and coarse location kept apart, as upstream runs them separately; multihop split into
  `_fullness`, `_accessibility` and `_overall`, whose F1 pools both label sets): sklearn accuracy and
  macro-F1 over rows with a valid prediction and gold label, plus upstream's "Corrupted generation" percent.
  Summary keys `<group>:accuracy`, `<group>:macro_f1`, `<group>:corrupted_pct`. Upstream's README recommends
  macro-F1. A tied (no single choice) answer is treated as an empty reply.

Leakage & grouping hygiene: questions on the same `narrative` share a `Case.group`; generation metadata
(`plot_info`, `preferences`, `true_sentiment`, `observed`, `intention`) stays out of `items.jsonl`; case IDs
are neutral hashes and choice positions are deterministically shuffled.
"""

from __future__ import annotations

import difflib
import hashlib
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, declarative, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "552b91aaeca0a651647cc3f331a47dcd7e77d0eb"
"""HF dataset revision of `SeacowX/OpenToM`."""
UPSTREAM_COMMIT = "3f22b66276b2d7ca5fe573c28c79cc0d077aafc5"
SOURCES: tuple[Source, ...] = (
    Source(
        file="opentom.json",
        url=f"https://huggingface.co/datasets/SeacowX/OpenToM/resolve/{COMMIT}/opentom.json",
        sha256="11de58a9950e09d13f08df14dd595c101d4b5c183ed1ac5d0647d181c3676bf2",
    ),
)

_ATTITUDE_OPTIONS = ("positive", "negative", "neutral")
_FULLNESS_OPTIONS = ("more full", "less full", "equally full")
_ACCESS_OPTIONS = ("more accessible", "less accessible", "equally accessible")
_YES_NO_OPTIONS = ("Yes", "No")
CORRUPTED = -1
LABELS = (0, 1, 2, 3)
"""Every label upstream's rules assign (coarse location uses 0 / 1, the others 1 / 2 / 3)."""


def _strip_article(text: str) -> str:
    low = " ".join(text.strip().lower().split())
    for art in ("the ", "a ", "an "):
        if low.startswith(art):
            return low[len(art) :].strip()
    return low


def _resolve_options_and_answer(row: Mapping[str, Any]) -> tuple[list[str], int] | None:
    qobj = row.get("question")
    if not isinstance(qobj, Mapping):
        return None
    qtype = str(qobj.get("type") or "").strip().lower()
    raw_ans = str(qobj.get("answer") or "").strip()
    if not qtype or not raw_ans:
        return None
    ans_low = " ".join(raw_ans.lower().split())

    if qtype == "attitude":
        if ans_low in _ATTITUDE_OPTIONS:
            return list(_ATTITUDE_OPTIONS), _ATTITUDE_OPTIONS.index(ans_low)
        return None

    if qtype in ("multihop-fo", "multihop-so"):
        if ans_low in _FULLNESS_OPTIONS:
            return list(_FULLNESS_OPTIONS), _FULLNESS_OPTIONS.index(ans_low)
        if ans_low in _ACCESS_OPTIONS:
            return list(_ACCESS_OPTIONS), _ACCESS_OPTIONS.index(ans_low)
        return None

    if qtype in ("location-fo", "location-so"):
        if ans_low == "yes":
            return list(_YES_NO_OPTIONS), 0
        if ans_low == "no":
            return list(_YES_NO_OPTIONS), 1
        plot_info = row.get("plot_info")
        if not isinstance(plot_info, Mapping):
            return None
        orig = str(plot_info.get("original_place") or "").strip()
        moved = str(plot_info.get("move_to_place") or row.get("new_location") or "").strip()
        if not orig or not moved or _strip_article(orig) == _strip_article(moved):
            return None
        orig_low = " ".join(orig.lower().split())
        moved_low = " ".join(moved.lower().split())
        if ans_low == orig_low:
            return [orig, moved], 0
        if ans_low == moved_low:
            return [orig, moved], 1
        # Handle minor upstream article differences or typos (e.g. "center of dinint table").
        ans_bare = _strip_article(raw_ans)
        orig_bare = _strip_article(orig)
        moved_bare = _strip_article(moved)
        if ans_bare == orig_bare:
            return [raw_ans, moved], 0
        if ans_bare == moved_bare:
            return [orig, raw_ans], 1
        sim_orig = difflib.SequenceMatcher(None, ans_bare, orig_bare).ratio()
        sim_moved = difflib.SequenceMatcher(None, ans_bare, moved_bare).ratio()
        if max(sim_orig, sim_moved) >= 0.75:
            if sim_orig >= sim_moved:
                return [raw_ans, moved], 0
            return [orig, raw_ans], 1
        return None

    return None


# -- upstream `OpenToMEvaluator` label rules, transcribed ------------------------------------


def _remove_determinant(word: str) -> str:
    for det in ("a", "an", "the"):
        if word.startswith(det):
            return word[len(det) :].strip()
    return word


def _lexical_overlap(pred: str, location: str) -> float:
    pred = pred.lower().replace("_", " ").replace("'s", "")
    location = location.lower().replace("_", " ").replace("'s", "")
    words = location.split()
    seen: list[str] = []
    for word in pred.replace(".", "").split():
        if word in words and word not in seen:
            seen.append(word)
    return len(seen) / len(words)


def _fine_location(prediction: str, answer: str, original_place: str, move_to_place: str) -> tuple[int | None, int]:
    answer = _remove_determinant(answer).lower()
    original_place = _remove_determinant(original_place).lower()
    move_to_place = _remove_determinant(move_to_place).lower()
    first, second = _lexical_overlap(prediction, original_place), _lexical_overlap(prediction, move_to_place)
    pred = 3 if first == second else (1 if first > second else 2)
    gt = 1 if original_place == answer else (2 if move_to_place == answer else None)
    return gt, pred


def _coarse_location(prediction: str, answer: str) -> tuple[int | None, int]:
    prediction, answer = prediction.lower(), answer.lower()
    if "no" in prediction and "yes" not in prediction:
        pred = 0
    elif "yes" in prediction and "no" not in prediction:
        pred = 1
    else:
        pred = CORRUPTED
    return (0 if "no" in answer else 1 if "yes" in answer else None), pred


def _fullness(prediction: str, answer: str) -> tuple[int | None, int]:
    prediction = prediction.replace(".", "").lower()
    if any(text in prediction for text in ("less full", "emptier", "more empty")):
        pred = 1
    elif any(text in prediction for text in ("more full", "fuller")):
        pred = 2
    elif "equally full" in prediction:
        pred = 3
    else:
        pred = CORRUPTED
    return {"less full": 1, "more full": 2, "equally full": 3}.get(answer), pred


def _accessibility(prediction: str, answer: str) -> tuple[int | None, int]:
    prediction = prediction.replace(".", "").lower()
    pred = next(
        (label for label, text in ((1, "more accessible"), (2, "less accessible"), (3, "equally accessible")) if text in prediction),
        CORRUPTED,
    )
    answer = "equally accessible" if "|" in answer else answer
    return {"more accessible": 1, "less accessible": 2}.get(answer, 3), pred


def _attitude(prediction: str, answer: str) -> tuple[int | None, int]:
    token = prediction.lower().split("\n\n")[-1].split(":")[-1].split(".")[0].strip().lower()
    mapped = {"a": "positive", "b": "neutral", "c": "negative"}.get(token)
    if mapped is not None:
        pred = {"positive": 1, "negative": 2}.get(mapped, 3)
    else:
        named = [label for label, word in ((1, "positive"), (2, "negative"), (3, "neutral")) if word in token]
        pred = named[0] if len(named) == 1 else CORRUPTED
    return {"positive": 1, "negative": 2}.get(answer.lower(), 3), pred


def upstream_labels(key: Mapping[str, Any], prediction: str) -> tuple[int | None, int]:
    """(gold, predicted) labels upstream's evaluator assigns one reply; gold None drops the row."""
    kind, answer = key["kind"], str(key["answer_text"]).strip()
    prediction = prediction.strip()
    if kind == "fine":
        return _fine_location(prediction, answer, *key["places"])
    return {"coarse": _coarse_location, "fullness": _fullness, "accessibility": _accessibility, "attitude": _attitude}[kind](
        prediction, answer
    )


def _kind(qtype: str, question: str, answer: str) -> str:
    if qtype == "attitude":
        return "attitude"
    if qtype.startswith("location"):
        return "coarse" if answer.strip().lower() in ("yes", "no") else "fine"
    if "fullness" in question:
        return "fullness"
    if "accessibility" in question:
        return "accessibility"
    raise ValueError(f"opentom multihop question names neither fullness nor accessibility: {question!r}")


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = declarative.read_records(raw, "opentom.json", fmt="json")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        narrative = str(row.get("narrative") or "").strip()
        qobj = row.get("question")
        if not narrative or not isinstance(qobj, Mapping):
            continue
        question_text = str(qobj.get("question") or "").strip()
        qtype = str(qobj.get("type") or "").strip().lower()
        if not question_text or not qtype:
            continue
        resolved = _resolve_options_and_answer(row)
        if resolved is None:
            continue
        options, ans_idx = resolved

        digest = hashlib.blake2b(f"opentom\x1f{idx}\x1f{qtype}\x1f{question_text}".encode(), digest_size=6).hexdigest()
        cid = f"opentom-{digest}"
        if cid in seen_ids:
            suffix = 1
            while f"{cid}-{suffix}" in seen_ids:
                suffix += 1
            cid = f"{cid}-{suffix}"
        seen_ids.add(cid)

        norm_nar = " ".join(narrative.lower().split())
        group = "ot-nar-" + hashlib.blake2b(norm_nar.encode("utf-8"), digest_size=8).hexdigest()
        case, key = closed.pair(
            cid,
            narrative,
            [(question_text, options, ans_idx)],
            group=group,
            data={"question_type": qtype},
            aux={"question_type": qtype, "observed": bool(row.get("observed"))},
            band=qtype,
        )
        answer_text = str(qobj.get("answer") or "")
        key["kind"] = _kind(qtype, str(qobj.get("question") or ""), answer_text)
        key["answer_text"] = answer_text
        if key["kind"] == "fine":
            # Upstream's positional unpacking binds its (original_place, move_to_place) to these two values.
            key["places"] = [str(value) for value in list(dict(row["plot_info"]).values())[3:5]]
        yield case, key


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics; `correct` = the single top option is gold (a tie earns nothing); plus upstream's predicted label."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    top = closed.top_indices(predictions[0])
    chosen = int(top[0]) if top.size == 1 else None
    metrics["correct"] = float(chosen is not None and chosen == closed.answers_of(answer)[0])
    if isinstance(answer, Mapping) and "kind" in answer:
        text = case.payload["questions"][0]["options"][chosen] if chosen is not None else ""
        _, pred = upstream_labels(answer, text)
        metrics |= {f"predicted_label_{label}": float(pred == label) for label in LABELS}
    return metrics


def _scores(rows: Sequence[tuple[int | None, int]]) -> tuple[list[tuple[int, int]], float]:
    valid = [(gt, pred) for gt, pred in rows if pred != CORRUPTED and gt is not None]
    return valid, (len(rows) - len(valid)) / len(rows)


def _accuracy_f1(valid: Sequence[tuple[int, int]]) -> dict[str, float]:
    """sklearn `accuracy_score` and `f1_score(average="macro")` over the labels seen in gold or prediction."""
    if not valid:  # sklearn raises on empty input; upstream would crash
        return {}
    f1s = []
    for label in sorted({g for g, _ in valid} | {p for _, p in valid}):
        tp = sum(g == label and p == label for g, p in valid)
        fp = sum(g != label and p == label for g, p in valid)
        fn = sum(g == label and p != label for g, p in valid)
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return {"accuracy": sum(g == p for g, p in valid) / len(valid), "macro_f1": sum(f1s) / len(f1s)}


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`evaluate.py` per question type over one batch: accuracy, macro-F1 and corrupted-generation percent."""
    groups: dict[str, list[tuple[int | None, int]]] = defaultdict(list)
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        key = answers[case.id]
        if not metrics or not isinstance(key, Mapping) or "kind" not in key or f"predicted_label_{LABELS[0]}" not in metrics:
            continue
        gt, _ = upstream_labels(key, "")
        pred = next((label for label in LABELS if metrics[f"predicted_label_{label}"] == 1.0), CORRUPTED)
        qtype, kind = str(key["band"]), str(key["kind"])
        groups[qtype if kind == "attitude" else f"{qtype}_{kind}"].append((gt, pred))
    out: dict[str, float] = {}

    def emit(name: str, valid: Sequence[tuple[int, int]], corrupted: float) -> None:
        out.update({f"{name}:{metric}": value for metric, value in _accuracy_f1(valid).items()})
        out[f"{name}:corrupted_pct"] = corrupted * 100

    for name in sorted(groups):
        qtype, _, kind = name.partition("_")
        if kind in ("fullness", "accessibility"):
            continue
        emit(name, *_scores(groups[name]))
    for qtype in ("multihop-fo", "multihop-so"):
        full, access = groups.get(f"{qtype}_fullness", []), groups.get(f"{qtype}_accessibility", [])
        if not access:  # upstream prints the fullness-only batch under the bare question type
            if full:
                emit(qtype, *_scores(full))
            continue
        parts = [_scores(rows) for rows in (full, access) if rows]
        if full:
            emit(f"{qtype}_fullness", *parts[0])
        emit(f"{qtype}_accessibility", *parts[-1])
        emit(f"{qtype}_overall", [pair for valid, _ in parts for pair in valid], sum(c for _, c in parts) / len(parts))
    return out


BENCHMARK = declarative.mc_benchmark(
    "opentom",
    read,
    area="Minds and society",
    mission="Track characters' first-order and second-order beliefs, attitudes, and physical-state inferences accurately from the story.",
    sources=SOURCES,
    licence="CC-BY-NC-4.0",
    heldout=0.5,
    fixed=False,
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="SeacowX/OpenToM",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="src/evaluate.py::main",
    ),
    scorer_note=(
        "Upstream reports, per question type, accuracy and macro-F1 (its README recommends macro-F1) over rows "
        "with a valid prediction, plus a corrupted-generation percent; fine and coarse location are separate "
        "runs and multihop splits into fullness / accessibility / overall. Summary keys "
        "'<group>:accuracy', '<group>:macro_f1', '<group>:corrupted_pct'. Upstream quirks kept: fine-location "
        "rows are labelled against (move_to_place, observer) because `evaluate` unpacks plot_info positionally "
        "in a different order than the data, so rows answered by the original place are dropped; leading "
        "a/an/the is stripped without a word boundary; the multihop overall F1 pools fullness and accessibility "
        "label ids. Departures: upstream samples 5 batches of 50 narratives and averages per batch, here the "
        "evaluated cases form one batch; upstream generates free text from build_prompt.py templates and "
        "labels it, here the chosen option's text is labelled (a tie as an empty reply). The per-case `correct` "
        "is plain exact choice of the gold option (ties earn nothing), not an upstream metric."
    ),
)
