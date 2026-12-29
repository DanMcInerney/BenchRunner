"""Omni-MATH: 4,428 olympiad-level mathematics problems over 33+ domains and 10 difficulty tiers.

Data: `KbsdJames/Omni-MATH` on Hugging Face (Apache-2.0), `test.jsonl`, the same file as the GitHub repo's
`Omni-Math.jsonl`. All 4,428 rows are cases, including the 9 whose reference answer is empty: upstream grades
every problem, so those 9 are judged against an empty reference as upstream judges them.

Upstream of record: KbsdJames/Omni-MATH @ 23be225 (the paper's GitHub repository; no licence file), its
leaderboard path "GPT-4o Evaluation":

- Judge prompt: `GPT_eval/gpt_evaluation_template.txt`, a few-shot "teaching report" prompt. The repository has
  no licence, so the template is not copied here: it is fetched, pinned by sha256, at ingest and read from the
  data directory at grade time. Its `{{Problem}}`, `{{Reference Answer}}` and `{{Solution}}` slots take the
  problem, the dataset answer and the solver's whole reply; upstream ships no filling code, so they are filled
  in one pass (a slot name inside a filled text is left alone). The prompt is sent as the only user message.
- Verdict (`GPT_eval/get_result.py`, `parse_report` and `main`): the report is split on `"## "`; each section's
  title is its first line and its value the next line, stripped. The item is correct only when the value of
  the last `Equivalence Judgement` section is exactly `TRUE` (so `TRUE.`, `**TRUE**` or a blank line before
  `TRUE` read as incorrect). A report with no `## ` section or no such section is skipped by upstream, left out
  of the accuracy: here the case is unmeasured (`ScoringError`), never 0.
- Aggregate: `Total Accuracy` is correct / judged over every item; that is the `exact` mean over measured cases.

The parse rule is reimplemented (not copied) and checked against upstream's executed `get_result.py`.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import dataset, roles, score
from ..dataset import Case, Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..types import Misconfigured, ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin
from ._math_utils import answer_gold_solver, output_text

COMMIT = "40ba231d8f16e29ecd40e6407e2c8640145a8f62"
"""`KbsdJames/Omni-MATH` Hugging Face dataset revision."""
UPSTREAM_REPO = "KbsdJames/Omni-MATH"
UPSTREAM_COMMIT = "23be225c8e268df51990f6c5c1448f34d3b56911"
OFFICIAL_JUDGE = "gpt-4o"
"""README: "All the results in our leaderboard is obtained using GPT-4o-Evaluation"."""
TEMPLATE_FILE = "gpt_evaluation_template.txt"
SOURCES = (
    Source(
        file="test.jsonl",
        url=f"https://huggingface.co/datasets/KbsdJames/Omni-MATH/resolve/{COMMIT}/test.jsonl",
        sha256="7c87be8ee41ac7c7a597ef5a5500e84bd2b639a85a06db3da7f69bf9a32ef168",
    ),
    Source(
        file=TEMPLATE_FILE,
        url=f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/GPT_eval/{TEMPLATE_FILE}",
        sha256="5ed0f8cac1070c737589c30a4af062ec4ebd8c6e8da155247c619d1b471c5b80",
    ),
)
TEMPLATE_SLOTS = ("Problem", "Reference Answer", "Solution")
_SLOT_RE = re.compile(r"\{\{(" + "|".join(re.escape(s) for s in TEMPLATE_SLOTS) + r")\}\}")


def _primary_domain(raw_domain: Any) -> str:
    if isinstance(raw_domain, list | tuple) and raw_domain:
        first = str(raw_domain[0]).strip()
    elif isinstance(raw_domain, str):
        first = raw_domain.strip()
    else:
        first = ""
    if not first:
        return "Other"
    parts = [p.strip() for p in first.split("->") if p.strip()]
    if len(parts) >= 2 and parts[0].lower() == "mathematics":
        return parts[1]
    return parts[0] if parts else "Other"


def read(raw: Path) -> Iterator[QAItem]:
    rows = read_records(raw, "test.jsonl")
    for idx, row in enumerate(rows):
        domain = _primary_domain(row.get("domain"))
        difficulty = float(row.get("difficulty") or 0.0)
        cid = f"omni-math-{idx:04d}"
        yield QAItem(
            id=cid,
            prompt=str(row["problem"]),
            answer={"answer": str(row["answer"]), "domain": domain, "difficulty": difficulty},
            group=cid,
            band=f"{domain}: D{int(difficulty)}",
            data={"domain": domain, "difficulty": difficulty, "source": str(row.get("source") or "").strip()},
        )


_TEMPLATE_CACHE: dict[Path, str] = {}


def judge_template() -> str:
    """Upstream's judge template from the active data directory (fetched and sha256-checked at ingest)."""
    path = (dataset.default_data_dir() / "omni_math" / "raw" / TEMPLATE_FILE).resolve()
    if path not in _TEMPLATE_CACHE:
        if not path.is_file():
            raise Misconfigured(f"omni_math judge template missing at {path}; run `benchrunner ingest omni_math --fetch`")
        text = path.read_text(encoding="utf-8")
        found = _SLOT_RE.findall(text)
        if sorted(found) != sorted(TEMPLATE_SLOTS):
            raise Misconfigured(f"omni_math judge template at {path} must hold each of {TEMPLATE_SLOTS} once, found {found}")
        _TEMPLATE_CACHE[path] = text
    return _TEMPLATE_CACHE[path]


def render_judge_prompt(template: str, problem: str, reference: str, solution: str) -> str:
    """Fill the template's `{{Problem}}`, `{{Reference Answer}}` and `{{Solution}}` slots in one pass."""
    values = {"Problem": problem, "Reference Answer": reference, "Solution": solution}
    return _SLOT_RE.sub(lambda m: values[m.group(1)], template)


def report_verdict(report: str) -> bool | None:
    """Omni-MATH get_result.py: True / False from the `Equivalence Judgement` section, None when upstream skips."""
    sections: dict[str, str] = {}
    for part in report.split("## ")[1:]:
        lines = part.strip().split("\n")
        sections[lines[0].strip()] = lines[1].strip() if len(lines) > 1 else ""
    if "Equivalence Judgement" not in sections:
        return None
    return sections["Equivalence Judgement"] == "TRUE"


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    prompt = render_judge_prompt(judge_template(), str(case.payload["prompt"]), str(answer["answer"]), output_text(output))
    reply = roles.judge_for_role("judge").ask([{"role": "user", "content": prompt}], temperature=0.0)
    verdict = report_verdict(reply.text)
    if verdict is None:
        raise ScoringError("judge report has no '## Equivalence Judgement' section; Omni-MATH's get_result.py skips such items")
    hit = float(verdict)
    return {"score": hit, "exact": hit}


def conformance_judge(request: ModelRequest) -> str:
    """Offline judge for `benchrunner verify`, replying in upstream's report format.

    TRUE when the student solution contains `\\boxed{<reference answer>}` (as the gold solver's reply does),
    FALSE otherwise, an empty reply included.
    """
    block = str(request.messages[-1]["content"]).rsplit("<math solution>", 1)[-1]
    try:
        reference = block.split("**Reference Answer**\n", 1)[1].split("\n\n**Student Solution**:\n", 1)[0]
        solution = block.split("\n\n**Student Solution**:\n", 1)[1]
    except IndexError:
        reference, solution = "", ""
    same = bool(solution) and "\\boxed{" + reference.strip() + "}" in solution
    final = reference.strip() if same else "None"
    verdict = "TRUE" if same else "FALSE"
    return f"## Student Final Answer\n{final}\n\n## Equivalence Judgement\n{verdict}\n\n## Justification\nOffline conformance check.\n\n=== report over ==="


SCORER_NOTE = (
    "omni_math: graded by upstream's GPT-4o Evaluation path, Omni-MATH GPT_eval/gpt_evaluation_template.txt "
    "(fetched pinned at ingest) and the get_result.py verdict rule; 'exact' over measured cases is upstream's "
    "Total Accuracy, and a report upstream would skip leaves the case unmeasured. Departures: the judge is the "
    "bound judge (upstream: gpt-4o, sampling settings not published; here temperature 0); upstream publishes no "
    "code filling the template, so its three slots are filled in one pass; upstream's inference prompt is not "
    "published, so the solver gets the problem and the mission asks for a \\boxed{} final answer, which the "
    "template's report extracts."
)

BENCHMARK = dataclasses.replace(
    qa_benchmark(
        "omni_math",
        read,
        grader=grade,
        metric="exact",
        area="Formal systems",
        mission="Solve the olympiad mathematics problem and put your final answer inside `\\boxed{...}`.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.8,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="GPT_eval/get_result.py::parse_report",
        ),
        gold_solver=answer_gold_solver(lambda key: f"\\boxed{{{key['answer']}}}", name="omni-math-gold"),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_judge},
)
