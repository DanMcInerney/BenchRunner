"""WMT MQM pairs: which of two translations of a sentence has fewer and less serious errors.

A task derived from upstream data, not an upstream benchmark (`UpstreamPin(upstream=False)`).
The data is google/wmt-mqm-human-evaluation (Apache-2.0; Freitag et al. 2021, "Experts, Errors,
and Context"): expert MQM error annotations of the WMT20 newstest2020 en-de and zh-en submissions
and of the WMT22 General MT en-de submissions. Upstream uses these ratings to rank MT systems and,
through google-research/mt-metrics-eval, as the gold of the WMT Metrics shared task, whose solver
is an automatic metric that scores every system's translation of every segment and whose figures
are correlations over all of them (Kendall / Pearson / tie-calibrated pairwise accuracy, item- or
system-grouped, then averaged as ranks across tasks). Nothing upstream scores the task built here:
one "clear" pair per segment, kept only when all three raters give the same winner and the mean
MQM gap is at least 5 points, answered by picking the better translation. Its accuracy has no
published counterpart, so the adapter is labelled `HARNESS_DERIVED`.

What is upstream here is the gold behind each pair: the MQM error weights of the repository's
README (Major 5, Minor 1, Minor Fluency/Punctuation 0.1, Non-translation 25, Neutral 0). They
reproduce upstream's own published per-segment averages (`*.avg_seg_scores.tsv`) exactly on all
14,180 en-de and 20,000 zh-en newstest2020 system-segments, and on all 16,162 WMT22 en-de ones
whose text identifies them uniquely (those averages are of the single-rating WMT file; upstream
publishes none for the three-rating file read here). Probes: `tests/test_upstream_fidelity_specialists.py`.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path
from typing import Any

from .. import closed
from ..dataset import Case, Source, evenly, rank
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "29acd6999aaea3586378c9dcb58d8cc4820cede3"
SOURCES = (
    Source(
        file="wmt-mqm-human-evaluation.zip",
        url=f"https://github.com/google/wmt-mqm-human-evaluation/archive/{COMMIT}.zip",
        sha256="aeaee3aa44a4971fdd1066f40f65ad6d3a842db9b41092a1fd7618700a66da63",
    ),
)
ROOT = f"wmt-mqm-human-evaluation-{COMMIT}/"
COLLECTIONS = {
    "2020 English to German": ("newstest2020/ende/mqm_newstest2020_ende.no-postedits.tsv", "English", "German"),
    "2020 Chinese to English": ("newstest2020/zhen/mqm_newstest2020_zhen.no-postedits.tsv", "Chinese", "English"),
    "2022 English to German": ("generalMT2022/ende/mqm_generalMT2022_ende.3ratingsPerSegment.tsv", "English", "German"),
}
TRIALS, APART, ANNOTATORS = 1100, 5.0, 3
CONTEXT_BEFORE, CONTEXT_AFTER = 2, 1
_MARK = re.compile(r"</?v>")
NAMES = {"document_id": "doc", "doc_segment_id": "seg_id", "system_id": "system", "rater_id": "rater", "candidate": "target"}


def _seg_order(seg_id: str) -> tuple[int, str]:
    return (int(seg_id), seg_id) if seg_id.isdigit() else (10**9, seg_id)


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    csv.field_size_limit(1 << 30)
    pairs = []
    with zipfile.ZipFile(raw / "wmt-mqm-human-evaluation.zip") as archive:
        for collection, (path, source_language, target_language) in COLLECTIONS.items():
            marks: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
            by_rater: dict[tuple[str, str, str], dict[str, Counter[tuple[str, str]]]] = defaultdict(lambda: defaultdict(Counter))
            no_err: dict[tuple[str, str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
            doc_sources: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
            with archive.open(ROOT + path) as file:
                for row in csv.DictReader(io.TextIOWrapper(file, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
                    row = {NAMES.get(name, name): value for name, value in row.items()}
                    segment = (row["doc"], row["seg_id"])
                    item = (*segment, row["system"])
                    src = _MARK.sub("", row["source"]).strip()
                    tgt = _MARK.sub("", row["target"]).strip()
                    marks[segment][row["system"]][row["rater"]] += _cost(row["category"], row["severity"])
                    by_rater[item][row["rater"]][(src, tgt)] += 1
                    if row["severity"].lower() in ("no-error", ""):
                        no_err[item][(src, tgt)] += 1
                    doc_sources[row["doc"]][row["seg_id"]][src] += 1
            # Vote one canonical string per rater (preferring unedited `no-error` rows when present).
            texts: dict[tuple[str, str, str], tuple[str, str]] = {}
            for item, raters_map in by_rater.items():
                if no_err[item]:
                    texts[item] = max(no_err[item], key=lambda r: (no_err[item][r], -len(r[1])))
                else:
                    votes: Counter[tuple[str, str]] = Counter()
                    for counts in raters_map.values():
                        votes[max(counts, key=lambda r: (counts[r], -len(r[1])))] += 1
                    texts[item] = max(votes, key=lambda r: (votes[r], -len(r[1])))
            ordered_docs: dict[str, list[tuple[str, str]]] = {
                doc: [(sid, counts.most_common(1)[0][0]) for sid, counts in sorted(segs.items(), key=lambda kv: _seg_order(kv[0]))]
                for doc, segs in doc_sources.items()
            }
            doc_pos: dict[str, dict[str, int]] = {doc: {sid: idx for idx, (sid, _) in enumerate(seq)} for doc, seq in ordered_docs.items()}
            for segment, systems in marks.items():
                clear = []
                for one, other in combinations(sorted(systems), 2):
                    raters = set(systems[one])
                    if len(raters) != ANNOTATORS or raters != set(systems[other]) or texts[(*segment, one)][1] == texts[(*segment, other)][1]:
                        continue
                    gaps = [systems[other][rater] - systems[one][rater] for rater in raters]
                    if abs(sum(gaps)) >= APART * len(gaps) and (all(gap > 0 for gap in gaps) or all(gap < 0 for gap in gaps)):
                        clear.append((one, other) if gaps[0] > 0 else (other, one))
                if clear:
                    better, worse = min(clear, key=lambda pair: rank(f"{collection}/{segment}/{pair}", "pair"))
                    source = texts[(*segment, better)][0]
                    doc, sid = segment
                    seq = ordered_docs[doc]
                    pos = doc_pos[doc][sid]
                    before = [text for _, text in seq[max(0, pos - CONTEXT_BEFORE) : pos]]
                    after = [text for _, text in seq[pos + 1 : pos + 1 + CONTEXT_AFTER]]
                    pairs.append(
                        {
                            "collection": collection,
                            "segment": segment,
                            "source": source,
                            "context_before": before,
                            "context_after": after,
                            "better": texts[(*segment, better)][1],
                            "worse": texts[(*segment, worse)][1],
                            "languages": (source_language, target_language),
                        }
                    )
    for pair in evenly(pairs, lambda pair: pair["collection"], TRIALS, lambda pair: f"{pair['collection']}/{pair['segment']}"):
        source_language, target_language = pair["languages"]
        document, number = pair["segment"]
        ev_parts: list[str] = []
        if pair["context_before"]:
            ev_parts.append(f"Preceding {source_language} document context:\n" + "\n".join(pair["context_before"]))
        ev_parts.append(f"Sentence to translate ({source_language}):\n{pair['source']}")
        if pair["context_after"]:
            ev_parts.append(f"Following {source_language} document context:\n" + "\n".join(pair["context_after"]))
        yield closed.pair(
            f"{pair['collection']}/{document}/{number}",
            "\n\n".join(ev_parts),
            [(f"Which translation into {target_language} has fewer and less serious errors?", [pair["better"], pair["worse"]], 0)],
            group=f"{pair['collection']}/{document}",
            data={
                "source": pair["source"],
                "context_before": pair["context_before"],
                "context_after": pair["context_after"],
                "source_language": source_language,
                "target_language": target_language,
            },
            band=pair["collection"],
        )


_NON_TRANSLATION = re.compile(r"non.translation")


def _cost(category: str, severity: str) -> float:
    """MQM weight of one annotation, per the upstream README's weighting.

    2020 spells the category `Non-translation!`, the 2022 three-rating file `non_translation`;
    both weigh 25. Source errors keep their severity weight: upstream's published 2022 segment
    averages count them (Marot's default table would weigh them 0).
    """
    severity, category = severity.lower(), category.lower()
    if severity in ("major", "minor") and _NON_TRANSLATION.search(category):
        return 25.0
    if severity == "major":
        return 5.0
    if severity == "minor":
        return 0.1 if category == "fluency/punctuation" else 1.0
    return 0.0


SCORER_NOTE = (
    "Derived task (upstream=False): no upstream evaluator or published figure scores it. The data are "
    "google/wmt-mqm-human-evaluation's expert MQM ratings of WMT20 newstest2020 en-de / zh-en and WMT22 "
    "General MT en-de submissions; upstream uses them to rank MT systems and, via google-research/"
    "mt-metrics-eval, as gold for the WMT Metrics shared task, which scores a metric's per-translation "
    "scores over all systems of every segment with Kendall / Pearson / tie-calibrated pairwise accuracy "
    "(averaged as ranks across tasks). Here a case is one segment's single 'clear' pair (all three "
    "raters agree on the winner, mean gap >= 5 MQM points) shown with the source and up to two "
    "preceding / one following source sentences, and `correct` is plain choice accuracy (ties split). "
    "Only the gold is upstream: the README's MQM weights, which reproduce upstream's published "
    "per-segment averages exactly. 2022 uses the three-ratings-per-segment file (rounds 1-3), not the "
    "single 'merged' rating that was WMT22's official gold. Reproducing a WMT Metrics figure would need "
    "a different solver interface (a score for every system's translation of a segment) and "
    "mt-metrics-eval's system/reference/outlier selection."
)

BENCHMARK = closed.benchmark(
    "wmt",
    read,
    area="Expression and craft",
    sources=SOURCES,
    heldout=0.9,
    licence="Apache-2.0",
    upstream=UpstreamPin(
        provenance=ProvenanceClass.HARNESS_DERIVED,
        repo="google/wmt-mqm-human-evaluation",
        commit=COMMIT,
        dataset_revision=COMMIT,
        scorer_symbol="README.md::MQM error weighting",
        upstream=False,
    ),
    scorer_note=SCORER_NOTE,
)
