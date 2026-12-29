"""FRAMES: 824 multi-hop factuality, retrieval and reasoning questions over 2-15 Wikipedia articles.

Upstream: Krishna et al., "Fact, Fetch, and Reason" (Google, arXiv:2409.12941; dataset
`google/frames-benchmark`, Apache-2.0). Neither the dataset repository nor the paper ships evaluation
code, so the evaluator of record is the paper's protocol, arXiv:2409.12941v3 (CC BY 4.0):

- the auto-rater is an LLM judge given the question, the model's response and the gold answer with the
  paper's Figure 6 "Auto-rating Prompt", transcribed with attribution from `auto_rate_prompt.tex` in the
  v3 LaTeX source: the system message "You are a helpful assistant." and the user message, with the
  figure's line breaks (`\\\\` -> newline, an empty line -> blank line), the triple quotes that delimit
  the message dropped and the `<<question>>`, `<<LLM_response>>`, `<<ground_truth_answer>>` slots filled.
  It asks whether "the ground truth answer is present in the LLM's response" (containment), and the
  reply ends with `"Decision:" ("TRUE" or "FALSE")`; the paper's auto-rater was Gemini-Pro-1.5-0514.
- the score is accuracy: the share of questions the auto-rater marks TRUE (Table 3).
- the solver sees the question only: the paper's "Naive Prompt" setting ("we simply ask the question to
  the model", Table 3: Gemini-Pro-1.5-0514 0.408); the gold Wikipedia links stay in `aux.jsonl`.

The paper prints no rule for reading the decision, nor the auto-rater's temperature or token limit; see
`SCORER_NOTE` for the choices made here.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..types import ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin

COMMIT = "58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef"
SOURCES = (
    Source(
        file="test.tsv",
        url=f"https://huggingface.co/datasets/google/frames-benchmark/resolve/{COMMIT}/test.tsv",
        sha256="4255093c93b595b5b04c7c8dde290b48ec87d72ca0fb0b760d9dd02740d669ff",
    ),
)

# The paper's auto-rater is "Gemini-Pro-1.5-0514" (Section 3.1, Experimental and Autorater setup).
OFFICIAL_JUDGE = "gemini-1.5-pro"
AUTO_RATER_SYSTEM = "You are a helpful assistant."
# Not stated in the paper: a deterministic judge, no token cap.
AUTO_RATER_TEMPERATURE = 0.0
AUTO_RATER_MAX_TOKENS: int | None = None

# arXiv:2409.12941v3 Figure 6 (auto_rate_prompt.tex), CC BY 4.0, Krishna et al. 2024. The typographic
# apostrophe in "LLM’s" and the en dash in "answers – look" are the paper's own characters.
AUTO_RATER_TEMPLATE = """===Task===

I need your help in evaluating an answer provided by an LLM against a ground truth answer. Your task is to determine if the ground truth answer is present in the LLM’s response. Please analyze the provided data and make a decision.
===Instructions===
1. Carefully compare the "Predicted Answer" with the "Ground Truth Answer".
2. Consider the substance of the answers – look for equivalent information or correct answers. Do not focus on exact wording unless the exact wording is crucial to the meaning.
3. Your final decision should be based on whether the meaning and the vital facts of the "Ground Truth Answer" are present in the "Predicted Answer:"

===Input Data===
- Question: <<question>>
- Predicted Answer: <<LLM_response>>
- Ground Truth Answer: <<ground_truth_answer>>

===Output Format===
Provide your final evaluation in the following format:
"Explanation:" (How you made the decision?)
"Decision:" ("TRUE" or "FALSE" )

Please proceed with the evaluation."""

_SLOT = re.compile(r"<<(question|LLM_response|ground_truth_answer)>>")
# The last `Decision` label followed, after any quotes, asterisks, colons or spaces, by TRUE or FALSE.
_DECISION = re.compile(r"decision[\s\"'*:]*(true|false)\b", re.IGNORECASE)


def auto_rater_messages(question: str, response: str, ground_truth: str) -> list[dict[str, str]]:
    """The Figure 6 auto-rating request; the three slots are filled in one pass (no slot text is re-expanded)."""
    values = {"question": question, "LLM_response": response, "ground_truth_answer": ground_truth}
    user = _SLOT.sub(lambda m: values[m.group(1)], AUTO_RATER_TEMPLATE)
    return [{"role": "system", "content": AUTO_RATER_SYSTEM}, {"role": "user", "content": user}]


def parse_decision(reply: str) -> bool:
    """Read the auto-rater's final `Decision:` as TRUE or FALSE; a reply without one cannot be scored."""
    matches = _DECISION.findall(reply)
    if not matches:
        raise ScoringError("frames: auto-rater reply has no 'Decision: TRUE/FALSE'")
    return matches[-1].upper() == "TRUE"


def _parse_wiki_links(row: Mapping[str, Any]) -> list[str]:
    links: list[str] = []
    raw_list = str(row.get("wiki_links") or "").strip()
    if raw_list:
        try:
            parsed = ast.literal_eval(raw_list)
            if isinstance(parsed, list):
                links = [str(u).strip() for u in parsed if str(u).strip()]
        except (SyntaxError, ValueError):
            pass
    if not links:
        for i in range(1, 11):
            val = str(row.get(f"wikipedia_link_{i}") or "").strip()
            if val:
                links.append(val)
        extra = str(row.get("wikipedia_link_11+") or "").strip()
        if extra:
            links.extend(u.strip() for u in extra.split(",") if u.strip())
    return list(dict.fromkeys(links))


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
    rows = declarative.read_records(raw, "test.tsv", fmt="tsv")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        prompt = str(row.get("Prompt") or "").strip()
        target = str(row.get("Answer") or "").strip()
        if not prompt or not target:
            continue
        raw_idx = str(row.get("") or "").strip()
        base_id = f"frames-{int(raw_idx):04d}" if raw_idx.isdigit() else f"frames-{idx:04d}"
        cid = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
        seen_ids.add(cid)
        reasoning_types = str(row.get("reasoning_types") or "").strip() or "Other"
        primary_type = reasoning_types.split("|")[0].strip() or "Other"
        wiki_links = _parse_wiki_links(row)
        group = "q-" + hashlib.blake2b(" ".join(prompt.lower().split()).encode("utf-8"), digest_size=8).hexdigest()
        yield declarative.QAItem(
            id=cid,
            prompt=prompt,
            answer={
                "answer": target,
                "reasoning_types": reasoning_types,
                "band": primary_type,
            },
            group=group,
            band=primary_type,
            data={"reasoning_types": reasoning_types, "primary_reasoning_type": primary_type},
            aux={"wiki_links": wiki_links} if wiki_links else None,
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Auto-rate one response with the paper's Figure 6 prompt: 1.0 when the auto-rater decides TRUE."""
    # The auto-rater rates whatever the model returned, an empty response included; a trial that produced
    # no output (declined, invalid) is rated as an empty response.
    gold = str(answer.get("answer", "")) if isinstance(answer, Mapping) else str(answer)
    reply = roles.judge_for_role("judge").ask(
        auto_rater_messages(str(case.payload.get("prompt", "")), _response_text(output), gold),
        temperature=AUTO_RATER_TEMPERATURE,
        max_tokens=AUTO_RATER_MAX_TOKENS,
    )
    return {"accuracy": 1.0 if parse_decision(reply.text) else 0.0}


def conformance_judge(request: ModelRequest) -> str:
    """Offline auto-rater for `benchrunner verify`, replying in the Figure 6 output format.

    TRUE when the ground truth answer appears in the predicted answer (case-insensitively), as it does in the
    gold solver's answer; FALSE otherwise, an empty answer included.
    """
    data = str(request.messages[-1]["content"]).split("\n- Predicted Answer: ", 1)[1]
    predicted, rest = data.split("\n- Ground Truth Answer: ", 1)
    truth = rest.rsplit("\n\n===Output Format===", 1)[0].strip().casefold()
    present = bool(truth) and truth in predicted.casefold()
    verdict = "TRUE" if present else "FALSE"
    return f"Explanation: offline conformance check of whether the ground truth appears in the response.\nDecision: {verdict}"


SCORER_NOTE = (
    "frames: accuracy is the share of responses the Figure 6 auto-rater (arXiv:2409.12941v3) decides TRUE, in the "
    "paper's Naive Prompt setting (question only; Table 3). Departures: the auto-rater is the bound judge "
    "(paper: Gemini-Pro-1.5-0514); the paper states neither its temperature nor its token limit (here 0 and "
    "uncapped) nor how the decision is read: here the last 'Decision' label followed by TRUE or FALSE (any "
    "case, after quotes, asterisks or colons) decides, and a reply without one leaves the case unmeasured; the "
    "prompt's whitespace is transcribed from the typeset figure, so line breaks may differ from the authors' "
    "string; a solver that retrieves on its own is not the Naive Prompt setting and is not comparable to it."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "frames",
        read,
        grader=grade,
        metric="accuracy",
        area="Long context and retrieval",
        mission="Answer the question.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.75,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        scale=score.Scale(floor=0.0, ceiling=1.0, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo="google/frames-benchmark",
            commit=COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="auto_rate_prompt.tex::tbox:auto_rate_prompt",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_judge},
)
