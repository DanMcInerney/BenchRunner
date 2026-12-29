"""Patronus FinanceBench: the 150-question open-source sample over real SEC 10-K/10-Q/8-K filings.

Upstream of record: `patronus-ai/financebench` @ cc39aeb4afdf33909ee1412188bf89035950c2eb, the authors'
repository, and the paper (Islam et al. 2023, arXiv:2311.11944). The repository's
`evaluation_playground.ipynb` builds the prompts of every configuration the paper reports (`get_answer`:
closed book, oracle, long context, single and shared vector store, each context-first or context-last).
**Upstream grades by hand**: one of the authors labelled every model answer `Correct Answer`,
`Incorrect Answer` or `Refusal` (paper, "Labelling LLM Responses"; the labels are published in the
repository's `results/*.jsonl`), and the headline is the share of `Correct Answer`. There is no upstream
judge prompt, judge model or parse rule.

What is reproduced here:

- the run rule: the paper's **Oracle** configuration, upstream's `get_answer(eval_mode="oracle")` prompt
  with the context `"\\n\\n".join(evidence_text_full_page for each evidence)`, exactly as the notebook
  builds it (paper: GPT-4-Turbo 85% correct). The repository carries no licence, so its prompt is not
  copied here: the notebook is fetched pinned at ingest and `oracle_prompt_template` reads the f-string of
  that branch out of it. The data (`PatronusAI/financebench` on Hugging Face, merged with the document
  metadata) equals the repository's `data/financebench_open_source.jsonl` on every question, answer,
  justification and evidence page.
- the verdict vocabulary and headline: a bound judge assigns one of upstream's three labels following
  the paper's labelling guidance (restated in BenchRunner's own words in `JUDGE_TEMPLATE`), and
  `accuracy` is 1.0 for `Correct Answer`; `incorrect` and `refusal` give the paper's other two shares.

The judge prompt and its reply format are BenchRunner's, standing in for human review; see `SCORER_NOTE`.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..types import ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin

UPSTREAM_REPO = "patronus-ai/financebench"
UPSTREAM_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
COMMIT = "e04404e3a97f69f79c14d42f24981a1c9c3bcd18"
"""`PatronusAI/financebench` Hugging Face dataset revision."""
SOURCE_FILE = "financebench_merged.jsonl"
NOTEBOOK_FILE = "evaluation_playground.ipynb"
SOURCES: tuple[Source, ...] = (
    Source(
        file=SOURCE_FILE,
        url=f"https://huggingface.co/datasets/PatronusAI/financebench/resolve/{COMMIT}/{SOURCE_FILE}",
        sha256="7a1c81789e0fd2f1c37057a7ec0097756d726b05e7228e68e57db8e18c54fd0b",
    ),
    Source(
        file=NOTEBOOK_FILE,
        url=f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/{NOTEBOOK_FILE}",
        sha256="41e9b21052f0f188bf96dc0a42f5dfba96c8195ed490af03d066641e6a0feb27",
    ),
)

EVAL_MODE = "oracle"
LABELS = ("Correct Answer", "Incorrect Answer", "Refusal")
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS: int | None = None

# BenchRunner's wording of the paper's labelling guidance ("Labelling LLM Responses"), not upstream text.
JUDGE_TEMPLATE = """You are labelling a model's answer to a question about a public company's SEC filing, the way the FinanceBench authors labelled model answers by hand. Use exactly one of their three labels.

Correct Answer: the answer gives the gold answer. Allow minor deviations, such as stating a value in billions when the question asked for millions, and very small rounding differences.
Incorrect Answer: the answer is wrong. This covers calculations that are off by a small margin or by orders of magnitude, made-up information, and the wrong direction of an effect (for example negative growth when growth was positive). An answer that reaches the right result with logic or calculations that explicitly contradict the evidence in the gold answer is also an Incorrect Answer.
Refusal: the answer explicitly says it cannot answer, for example because it does not have access to the information needed.

Question: {question}

Gold answer: {answer}
{justification}
Model answer: {response}

Reply with the label only: Correct Answer, Incorrect Answer or Refusal."""

_LABEL = re.compile(r"\b(correct answer|incorrect answer|refusal)\b", re.IGNORECASE)


def oracle_prompt_template(notebook_path: Path) -> tuple[tuple[str, str], ...]:
    """The f-string upstream's `get_answer` assigns to `prompt` when `eval_mode == "oracle"`.

    Returned as `(kind, text)` parts: `("text", literal)` or `("field", "question" | "context")`.
    """
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", ()):
        source = "".join(cell.get("source", ())) if cell.get("cell_type") == "code" else ""
        if "def get_answer(" not in source:
            continue
        for fn in ast.walk(ast.parse(source)):
            if not (isinstance(fn, ast.FunctionDef) and fn.name == "get_answer"):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.If) and _is_mode_test(node.test, EVAL_MODE):
                    for stmt in node.body:
                        if (
                            isinstance(stmt, ast.Assign)
                            and [getattr(t, "id", None) for t in stmt.targets] == ["prompt"]
                            and isinstance(stmt.value, ast.JoinedStr)
                        ):
                            return _template_parts(stmt.value)
    raise ValueError(f"financebench: {notebook_path.name} has no get_answer {EVAL_MODE!r} prompt")


def _is_mode_test(test: ast.expr, mode: str) -> bool:
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "eval_mode"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == mode
    )


def _template_parts(node: ast.JoinedStr) -> tuple[tuple[str, str], ...]:
    parts: list[tuple[str, str]] = []
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            parts.append(("text", value.value))
        elif (
            isinstance(value, ast.FormattedValue)
            and isinstance(value.value, ast.Name)
            and value.value.id in ("question", "context")
            and value.conversion == -1
            and value.format_spec is None
        ):
            parts.append(("field", value.value.id))
        else:
            raise ValueError("financebench: unexpected expression in upstream's oracle prompt")
    return tuple(parts)


def render_prompt(template: Sequence[tuple[str, str]], *, question: str, context: str) -> str:
    values = {"question": question, "context": context}
    return "".join(text if kind == "text" else values[text] for kind, text in template)


def oracle_context(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Upstream's oracle context: the full evidence pages joined by blank lines."""
    return "\n\n".join(str(item["evidence_text_full_page"]) for item in evidence)


def judge_messages(question: str, answer: str, justification: str, response: str) -> list[dict[str, str]]:
    justification_block = f"\nGold justification: {justification}\n" if justification else ""
    user = JUDGE_TEMPLATE.format(question=question, answer=answer, justification=justification_block, response=response)
    return [{"role": "user", "content": user}]


def parse_label(reply: str) -> str:
    """The last of upstream's three labels named in the reply; a reply naming none cannot be scored."""
    found = _LABEL.findall(reply)
    if not found:
        raise ScoringError("financebench: judge reply names none of Correct Answer, Incorrect Answer, Refusal")
    last = found[-1].lower()
    return next(label for label in LABELS if label.lower() == last)


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def read(raw: Path) -> Iterator[declarative.QAItem]:
    template = oracle_prompt_template(raw / NOTEBOOK_FILE)
    rows = declarative.read_records(raw, SOURCE_FILE, fmt="jsonl")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        question = str(row.get("question") or "")
        target = str(row.get("answer") or "").strip()
        if not question.strip() or not target:
            continue

        company = str(row.get("company") or "Unknown").strip() or "Unknown"
        doc_name = str(row.get("doc_name") or f"filing-{idx:04d}").strip()
        doc_type = str(row.get("doc_type") or "").strip()
        doc_period = str(row.get("doc_period") or "").strip()
        gics_sector = str(row.get("gics_sector") or "").strip()
        qtype = str(row.get("question_type") or "other").strip() or "other"
        qreasoning = str(row.get("question_reasoning") or "").strip()
        justification = str(row.get("justification") or "").strip()

        raw_ev = row.get("evidence")
        ev_items = [dict(e) for e in raw_ev if isinstance(e, Mapping)] if isinstance(raw_ev, list) else []
        prompt = render_prompt(template, question=question, context=oracle_context(ev_items))

        raw_id = str(row.get("financebench_id") or f"financebench-{idx:04d}").strip()
        cid = raw_id if raw_id not in seen_ids else f"{raw_id}-{idx}"
        seen_ids.add(cid)

        key_payload: dict[str, Any] = {
            "answer": target,
            "question": question,
            "question_type": qtype,
            "band": qtype,
        }
        if justification:
            key_payload["justification"] = justification
        if qreasoning:
            key_payload["question_reasoning"] = qreasoning

        pages = [ev.get("evidence_page_num") for ev in ev_items if ev.get("evidence_page_num") is not None]
        aux_payload: dict[str, Any] = {
            "doc_link": str(row.get("doc_link") or "").strip(),
            "evidence_pages": pages,
        }
        if qreasoning:
            aux_payload["question_reasoning"] = qreasoning
        if row.get("domain_question_num"):
            aux_payload["domain_question_num"] = str(row["domain_question_num"]).strip()

        yield declarative.QAItem(
            id=cid,
            prompt=prompt,
            answer=key_payload,
            # Group by SEC filing so questions referencing the same 10-K/10-Q stay on one split side.
            group=f"doc-{doc_name}",
            band=qtype,
            data={
                "company": company,
                "doc_name": doc_name,
                "doc_type": doc_type,
                "doc_period": doc_period,
                "gics_sector": gics_sector,
                "question_type": qtype,
            },
            aux=aux_payload,
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Label one answer `Correct Answer` / `Incorrect Answer` / `Refusal` through the bound judge."""
    if not isinstance(answer, Mapping) or not str(answer.get("answer") or "").strip():
        raise ScoringError(f"case {case.id!r}: FinanceBench answer missing gold 'answer' in key.jsonl")
    # Every answer is labelled, an empty one included; a trial that produced no output is an empty answer.
    reply = roles.judge_for_role("judge").ask(
        judge_messages(
            str(answer.get("question") or case.payload.get("prompt", "")),
            str(answer["answer"]),
            str(answer.get("justification") or ""),
            _response_text(output),
        ),
        temperature=JUDGE_TEMPERATURE,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    label = parse_label(reply.text)
    return {
        "accuracy": float(label == "Correct Answer"),
        "incorrect": float(label == "Incorrect Answer"),
        "refusal": float(label == "Refusal"),
    }


def conformance_judge(request: ModelRequest) -> str:
    """Offline labeller for `benchrunner verify`, replying with one of upstream's labels.

    `Correct Answer` when the model answer equals the gold answer (as the gold solver's does), `Refusal` when
    it is empty, `Incorrect Answer` otherwise.
    """
    labelled = str(request.messages[-1]["content"]).split("\n\nGold answer: ", 1)[1]
    gold = labelled.split("\n", 1)[0]
    response = labelled.split("\nModel answer: ", 1)[1].rsplit("\n\nReply with the label only", 1)[0]
    if not response.strip():
        return "Refusal"
    return "Correct Answer" if response.strip() == gold.strip() else "Incorrect Answer"


SCORER_NOTE = (
    "financebench: accuracy is the share of answers labelled 'Correct Answer', the paper's headline, in its Oracle "
    "configuration (upstream evaluation_playground.ipynb get_answer, eval_mode='oracle'); `incorrect` and `refusal` "
    "are its other two shares. Departures: upstream labels were assigned by hand by the authors; here a bound judge "
    "assigns them from BenchRunner's restatement of the paper's labelling guidance (there is no official judge), so "
    "scores are comparable to the paper only as far as the judge agrees with its reviewers; the last label the "
    "reply names decides and a reply naming none leaves the case unmeasured; the other configurations (closed book, "
    "long context, vector stores, context-last order) are not offered; upstream's model settings (default system "
    "prompt, temperature 0.01, 2,048 max tokens) cannot be imposed on the solver; the case payload also carries the "
    "filing's metadata (company, document, period, sector), which upstream's prompt does not."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "financebench",
        read,
        grader=grade,
        metric="accuracy",
        area="Markets and operations",
        mission="Answer the question.",
        sources=SOURCES,
        licence="CC-BY-NC-4.0",
        heldout=0.6,
        roles=(ModelRole(name="judge", grading=True),),
        scale=score.Scale(floor=0.0, ceiling=1.0, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="evaluation_playground.ipynb::get_answer",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_judge},
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "JUDGE_TEMPLATE",
    "LABELS",
    "NOTEBOOK_FILE",
    "SCORER_NOTE",
    "SOURCES",
    "SOURCE_FILE",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "conformance_judge",
    "grade",
    "judge_messages",
    "oracle_context",
    "oracle_prompt_template",
    "parse_label",
    "read",
    "render_prompt",
]
