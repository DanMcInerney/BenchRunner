"""FinQA: numerical reasoning over S&P 500 earnings reports and financial tables (FLARE release).

Upstream of record: PIXIU / FinBen FLARE, `The-FinAI/PIXIU` @ 860d6a085378ee0bd2c21287d978f00393f17aaa (MIT),
`src/tasks/flare.py`. The pinned dataset (`ChanceFocus/flare-finqa` @ 4343aee, since renamed `TheFinAI/flare-finqa`
and then `TheFinAI/en-finqa`, whose parquet files have the same LFS pointers) is the one PIXIU's `FinQA(QA)` task
loads, so PIXIU's evaluator, not the original FinQA program/execution-accuracy script (which needs a generated
program and the original release), defines what a score on it means. `QA.process_results` (unchanged from the
2023 FLARE release to the pinned head) scores

    acc = 1.0 if results[0].strip() == doc["answer"] else 0.0

and aggregates `acc` by mean (the paper's "EmAcc"). The prompt is `doc["query"]` verbatim (0-shot, `no_prompt`):
the context, the Markdown-style table rows, the question and a trailing `Answer:`. Gold answers are the original
`exe_ans` rounded to at most 5 decimals (`0.63064`, `24.69136`, `yes`), so only a reply that is exactly that string
(surrounding whitespace aside) scores.

Splits keep the release's own: `valid` (883) is `dev`, `test` (1,147, the split PIXIU reports) is `heldout`.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "4343aee8c5d8d4469b411407f0e3fb3eaeba6bff"
UPSTREAM_REPO = "The-FinAI/PIXIU"
UPSTREAM_COMMIT = "860d6a085378ee0bd2c21287d978f00393f17aaa"
_BASE_URL = f"https://huggingface.co/datasets/ChanceFocus/flare-finqa/resolve/{COMMIT}/data"

TEST_FILE = "test-00000-of-00001-5ed0ee6b1f761c33.parquet"
VALID_FILE = "valid-00000-of-00001-ebe922b746bd1328.parquet"

SOURCES: tuple[Source, ...] = (
    Source(
        file=TEST_FILE,
        url=f"{_BASE_URL}/{TEST_FILE}",
        sha256="12cae3db85de1c153b4e8c5d6c84f209d0df003a4d89bcebc4b914cff63cb768",
    ),
    Source(
        file=VALID_FILE,
        url=f"{_BASE_URL}/{VALID_FILE}",
        sha256="42e408a2e586db891e00dc39b30a29b94c4f53e8435f5a2ddbdefbfd9d34469d",
    ),
)

_QUESTION_MARKER = "\nQuestion:"


def is_correct(reply: str, gold: str) -> bool:
    """PIXIU `QA.process_results`: the stripped reply equals the gold answer string exactly."""
    return reply.strip() == gold


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def _context_group(query: str) -> str:
    """Group label for the filing context: the hash previous ingests used (pre-table text, table rows, post text)."""
    body = query.strip()
    if body.endswith("Answer:"):
        body = body[: -len("Answer:")].strip()
    q_idx = body.rfind(_QUESTION_MARKER)
    context = body[:q_idx].strip() if q_idx >= 0 else body
    c_idx = context.find("Context:")
    if c_idx >= 0:
        context = context[c_idx + len("Context:") :].strip()
    pre: list[str] = []
    table: list[str] = []
    post: list[str] = []
    for line in context.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            table.append(stripped)
        else:
            (post if table else pre).append(stripped)
    norm = " ".join(f"{chr(10).join(pre)} {table} {chr(10).join(post)}".lower().split())
    return "ctx-" + hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()


def _band(question: str, gold: str) -> str:
    # Ordering strata only (never scored): answer kind x percentage question, as ingested before.
    kind = "yes_no" if gold.lower() in ("yes", "no") else "numeric"
    pct = "pct" if ("percent" in question.lower() or "%" in question) else "qty"
    return f"{kind}:{pct}"


def read(raw: Path) -> Iterator[declarative.QAItem]:
    seen_ids: set[str] = set()
    for split_name, tag, filename in (("dev", "valid", VALID_FILE), ("heldout", "test", TEST_FILE)):
        for idx, row in enumerate(declarative.read_records(raw, filename, fmt="parquet")):
            query, gold = str(row["query"]), str(row["answer"])
            raw_id = str(row.get("id") or f"finqa{idx}").strip()
            base_id = f"finqa-{tag}-{raw_id}"
            cid = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
            seen_ids.add(cid)
            yield declarative.QAItem(
                id=cid,
                prompt=query,
                answer={"answer": gold},
                group=_context_group(query),
                split=split_name,
                band=_band(str(row.get("text") or ""), gold),
                aux={"raw_id": raw_id},
            )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """PIXIU FLARE exact match: 1.0 when the stripped reply is the gold answer string, else 0.0."""
    gold = str(answer["answer"]) if isinstance(answer, Mapping) else str(answer)
    return {"exact_match": float(is_correct(_response_text(output), gold))}


SCORER_NOTE = (
    "Reproduces PIXIU FLARE QA.process_results (exact match of the stripped reply against the gold string, mean "
    "over items = PIXIU acc/EmAcc) on the FLARE FinQA release PIXIU loads, prompted with its query verbatim, "
    "0-shot. Departures: PIXIU decodes greedily (`greedy_until`) with the harness's generation cap, which the "
    "solver interface cannot impose; a reply is scored as the solver returns it."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "finqa",
        read,
        grader=grade,
        metric="exact_match",
        area="Markets and operations",
        mission="Answer the financial question from the report and table with exactly the final answer value.",
        sources=SOURCES,
        licence="MIT",
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="src/tasks/flare.py::QA.process_results",
        ),
    ),
    scorer_note=SCORER_NOTE,
)

__all__ = ["BENCHMARK", "COMMIT", "SOURCES", "TEST_FILE", "UPSTREAM_COMMIT", "UPSTREAM_REPO", "VALID_FILE", "grade", "is_correct", "read"]
