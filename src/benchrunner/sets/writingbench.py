"""WritingBench: 1,000 real-world writing queries, each response scored 1-10 on five query-specific criteria.

Upstream of record: `X-PLUG/WritingBench` @ ae2d517 (Apache-2.0; Wu et al. 2025), whose README names Claude-Sonnet-4-5
as the evaluator:

- `evaluate_benchmark.py` (`EvalAgent.generate_score`, `evaluator/llm.py::ClaudeAgent.run`): each criterion is judged
  on its own, with `prompt.py`'s `evaluate_system` and `evaluate_prompt` filled by `str.format` (the criterion dict is
  rendered with Python's repr), on the response after any "</think>\\n\\n", at temperature 1.0, top_p 0.95,
  max_tokens 2048. A reply passes `success_check_fn_score` when `json.loads(reply.strip('json|```'))` has a
  "reason" string and a "score" equal to an integer from 1 to 10; the agent asks up to 5 times, and generate_score
  makes up to 3 such rounds (re-parsing the last reply with json.loads, else eval) before giving up.
- `calculate_scores.py` (`read_scores_file`, `calculate_domain_scores`, `calculate_requirement_scores`): a query's
  score is the mean of its criterion scores; Overall pools every criterion score; Domain1_<domain> averages query
  scores; <style|format|length>_R averages the query scores of that requirement subset and _C the scores of its
  requirement criteria (`benchmark_query/requirement/`).

The solver prompt is the query; criteria, domains and requirement criteria stay in `key.jsonl`.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..judge import RubricJudge
from ..runner import Record
from ..types import FunctionSolver, ModelRequest, ModelRole, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "ae2d5176449b7b769815482641d35926f26793eb"
_RAW = f"https://raw.githubusercontent.com/X-PLUG/WritingBench/{COMMIT}/benchmark_query"
REQUIREMENT_DIMENSION: tuple[str, ...] = ("style", "format", "length")
SOURCES: tuple[Source, ...] = (
    Source(
        file="benchmark_all.jsonl",
        url=f"{_RAW}/benchmark_all.jsonl",
        sha256="18fee37c645166eb2e206b36366b2e354265b1e4201db2c86e759e825eaddcbe",
    ),
    Source(
        file="style_subset.jsonl",
        url=f"{_RAW}/requirement/style/style_subset.jsonl",
        sha256="b71d1ea8f9e8d8e622bd644083f47c2569f236855b5fd6f5f75bcb0891b655e3",
    ),
    Source(
        file="style_subset_C.jsonl",
        url=f"{_RAW}/requirement/style/style_subset_C.jsonl",
        sha256="2b251f1d687b3c87c87b209debdc3a3e0c9c35b455ab47cf33b10b21214e651b",
    ),
    Source(
        file="format_subset.jsonl",
        url=f"{_RAW}/requirement/format/format_subset.jsonl",
        sha256="0c7ef01d92d071dcd8f176fa865ce8502f15201a4334d21b367d5089c2a0d253",
    ),
    Source(
        file="format_subset_C.jsonl",
        url=f"{_RAW}/requirement/format/format_subset_C.jsonl",
        sha256="0a13bd96d33813c87fb55c17ea301b6c52db53e8315788c0f9cc1fd924063a3c",
    ),
    Source(
        file="length_subset.jsonl",
        url=f"{_RAW}/requirement/length/length_subset.jsonl",
        sha256="5f12e5c85f8298f53045bfe2a37a3a37d5c04e3d6ef33b68b023478444ac85ab",
    ),
    Source(
        file="length_subset_C.jsonl",
        url=f"{_RAW}/requirement/length/length_subset_C.jsonl",
        sha256="c993517a96ec013e1551319fa95ed250fa9fa8fa4870662c75dd16a8fee66521",
    ),
)

OFFICIAL_JUDGE = "claude-sonnet-4-5"
JUDGE_TEMPERATURE = 1.0
JUDGE_TOP_P = 0.95  # upstream's value; judge clients do not send top_p
JUDGE_MAX_TOKENS = 2048
MAX_TRY = 5  # ClaudeAgent.run's max_try
MAX_RETRY = 3  # generate_score's rounds
STRIP_CHARS = "json|```"  # str.strip's character set, as upstream passes it
VALID_SCORES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
THINK_MARKER = "</think>\n\n"
DOMAIN1_ORDER: tuple[str, ...] = (
    "Academic & Engineering",
    "Finance & Business",
    "Politics & Law",
    "Literature & Arts",
    "Education",
    "Advertising & Marketing",
)

# `prompt.py`, verbatim.
EVALUATE_SYSTEM = "You are an expert evaluator with extensive experience in evaluating response of given query."

EVALUATE_PROMPT = (
    "Evaluate the Response based on the Query and Criteria provided following the Scoring Rules.\n"
    "\n"
    "** Scoring Rules **\n"
    "\n"
    '"1-2": "Low score description: Critical deficiencies and major issues that prevent adequate functionality.",\n'
    '"3-4": "Below average score description: Lacking with noticeable shortcomings that impact overall effectiveness and require improvement.",\n'
    '"5-6": "Average score description: Adequate but not exemplary, Baseline performance that meets essential requirements. Most models may achieve this score.",\n'
    '"7-8": "Above average score description: Strong performance characterized by competent execution, though minor refinements are needed to achieve excellence.",\n'
    '"9-10": "High score description: Exceptional performance with all aspects optimally addressed, demonstrating superior effectiveness and quality without any flaws."\n'
    "\n"
    "-Provide reasons for each score by indicating specific strengths or deficiencies within the Response. Reference exact text passages to justify the score, ensuring that each reason is concrete and aligns with the criteria requirements while highlighting key gaps from the ideal answer.\n"
    "\n"
    "-Be very STRICT and do not be misled by format or length; ensure that the Response is thoroughly evaluated beyond superficial appearances.\n"
    "\n"
    "-Carefully discern whether the content of the Response is an illusion, appearing substantial but actually entirely fabricated.\n"
    "\n"
    "-Sometimes the model may only provide an introduction or an overview without truly completing the query, which should be considered a failed response. Carefully discern this.\n"
    "\n"
    "-Scoring Range: Assign an integer score between 1 to 10\n"
    "\n"
    "** Output format ** \n"
    "(Remove symbols that interfere with JSON parsing, don't use \" inside reason)\n"
    "Return the results in the following JSON format, Only output the following JSON format and nothing else:\n"
    "```json\n"
    "{{\n"
    '    "score": an integer score between 1 to 10,\n'
    '    "reason": "Specific and detailed justification for the score using text elements."\n'
    "}}\n"
    "\n"
    "** Criteria **\n"
    "```{criteria}```\n"
    "\n"
    "** Query **\n"
    "```{query}```\n"
    "\n"
    "** Response **\n"
    "```{response}```\n"
    "\n"
    "Provide your evaluation based on the criteria restated below:\n"
    "\n"
    "```{criteria}```\n"
    "\n"
    "** Output format ** \n"
    "(Remove symbols that interfere with JSON parsing, don't use \" inside reason)\n"
    "Return the results in the following JSON format, Only output the following JSON format and nothing else:\n"
    "```json\n"
    "{{\n"
    '    "score": an integer score between 1 to 10,\n'
    '    "reason": "Specific and detailed justification for the score using text elements."\n'
    "}}\n"
    "```"
)


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def criterion_text(criterion: Mapping[str, Any]) -> str:
    """How `evaluate_prompt.format(criteria=c)` renders a criterion: the dict's Python repr, in the file's key order."""
    return str(dict(criterion))


def _requirement_names(raw: Path) -> dict[str, dict[int, list[str]]]:
    """`read_requirement_file`: per requirement, the subset's indices (R file) with its requirement criteria (C file)."""
    out: dict[str, dict[int, list[str]]] = {}
    for requirement in REQUIREMENT_DIMENSION:
        subset = [row["index"] for row in declarative.read_records(raw, f"{requirement}_subset.jsonl", fmt="jsonl")]
        names = {
            row["index"]: [c["name"] for c in row["checklist"]]
            for row in declarative.read_records(raw, f"{requirement}_subset_C.jsonl", fmt="jsonl")
        }
        out[requirement] = {index: names[index] for index in subset}  # an R index missing from C crashes upstream too
    return out


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, "benchmark_all.jsonl", fmt="jsonl")
    requirements = _requirement_names(raw)
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        query = str(row.get("query") or "")
        checklist = row.get("checklist")
        if not query.strip() or not isinstance(checklist, list) or not checklist:
            raise ValueError(f"writingbench row {idx} lacks a query or criteria (upstream's mean over criteria would divide by zero)")
        raw_index = row.get("index")
        num_idx = int(raw_index) if isinstance(raw_index, int) or (isinstance(raw_index, str) and raw_index.isdigit()) else idx + 1
        base_id = f"writingbench-{num_idx:04d}"
        cid = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
        seen_ids.add(cid)

        domain1 = str(row.get("domain1") or "Other").strip() or "Other"
        domain2 = str(row.get("domain2") or "General").strip() or "General"
        lang = str(row.get("lang") or "en").strip().lower() or "en"
        band = f"{domain1}:{lang}"
        group = "q-" + hashlib.blake2b(" ".join(query.strip().lower().split()).encode("utf-8"), digest_size=8).hexdigest()
        criteria = [{"name": c["name"], "text": criterion_text(c)} for c in checklist]
        names = {c["name"] for c in criteria}
        reqs = {req: by_index[raw_index] for req, by_index in requirements.items() if raw_index in by_index}
        if any(name not in names for req_names in reqs.values() for name in req_names):
            raise ValueError(f"writingbench row {idx}: a requirement criterion is not among its criteria (upstream would crash)")

        yield declarative.QAItem(
            id=cid,
            prompt=query.strip(),
            answer={
                "query": query,
                "criteria": criteria,
                "domain1": row.get("domain1"),
                "domain2": row.get("domain2"),
                "lang": lang,
                "band": band,
                "requirements": reqs,
            },
            group=group,
            band=band,
            data={"domain1": domain1, "domain2": domain2, "lang": lang},
            aux={"criteria_count": len(criteria)},
        )


def process_gen_field(response: str) -> str:
    """`process_gen_field`: drop everything up to the first "</think>\\n\\n"."""
    pos = response.find(THINK_MARKER)
    return response[pos + len(THINK_MARKER) :] if pos != -1 else response


def judge_messages(query: str, response: str, criterion: str) -> list[dict[str, str]]:
    """`ClaudeAgent.run`'s messages for one criterion (`criterion` as `criterion_text` renders it)."""
    prompt = EVALUATE_PROMPT.format(query=query, response=response, criteria=criterion)
    return [{"role": "system", "content": EVALUATE_SYSTEM}, {"role": "user", "content": prompt}]


def check_score(reply: str) -> float | None:
    """`success_check_fn_score`: the score of a reply it accepts, None for one it rejects (upstream asks again)."""
    try:
        result = json.loads(reply.strip(STRIP_CHARS))
    except json.JSONDecodeError:
        return None
    except RecursionError as exc:
        raise ScoringError("writingbench: judge reply nests too deeply for upstream's json.loads") from exc
    try:
        if "score" not in result or "reason" not in result:
            return None
        if result["score"] not in VALID_SCORES:  # list membership: 7.0 and true (== 1) pass, "7" does not
            return None
        if not isinstance(result["reason"], str):
            return None
    except TypeError as exc:  # a JSON number or null, or a list/string holding both keys, crashes upstream's check
        raise ScoringError(f"writingbench: judge reply {reply[:120]!r} crashes upstream's success check: {exc}") from exc
    return float(result["score"])


def _reparses(reply: str) -> bool:
    """Whether generate_score's re-parse of a failed reply survives: json.loads, else eval (approximated by literal_eval)."""
    text = reply.strip(STRIP_CHARS)
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, RecursionError):
        pass
    try:  # never eval judge text: a Python literal is what eval would surely accept
        ast.literal_eval(text)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def criterion_score(judge: RubricJudge, messages: Sequence[Mapping[str, str]], label: str) -> float:
    """`generate_score` around `ClaudeAgent.run`: up to 3 rounds of up to 5 asks; giving up aborts upstream's run."""
    draw = 0
    for _ in range(MAX_RETRY):
        for _ in range(MAX_TRY):
            reply = judge.ask(messages, temperature=JUDGE_TEMPERATURE, max_tokens=JUDGE_MAX_TOKENS, sample=draw).text
            draw += 1
            accepted = check_score(reply)
            if accepted is not None:
                return accepted
        if not _reparses(reply):
            raise ScoringError(
                f"writingbench: {label}: the last reply is neither JSON nor a Python literal; upstream's eval() aborts the run"
            )
    raise ScoringError(f"writingbench: {label}: no valid score in {MAX_RETRY * MAX_TRY} replies (upstream: 'Fail to generate score!')")


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Judge every criterion as `evaluate_benchmark.py` does; the case score is their mean (`read_scores_file`)."""
    response = process_gen_field(_response_text(output))
    judge = roles.judge_for_role("judge")
    scores: dict[str, float] = {}
    for criterion in answer["criteria"]:
        if criterion["name"] in scores:  # upstream keys scores by name and judges a repeated name once
            continue
        messages = judge_messages(answer["query"], response, criterion["text"])
        scores[criterion["name"]] = criterion_score(judge, messages, f"{case.id} criterion {criterion['name']!r}")
    total = sum(scores.values())
    metrics = {"score": total / len(scores), "score_sum": total, "score_count": float(len(scores))}
    metrics.update({f"criterion_{i}": value for i, value in enumerate(scores.values(), start=1)})
    return metrics


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`calculate_scores.py`: Overall (pooled criterion mean), Domain1_<domain>, and <requirement>_R / _C."""
    graded = {c.id: m for c in cases if isinstance(m := getattr(records.get(c.id), "metrics", None), Mapping) and m.get("score_count")}
    if not graded:
        return {}
    out = {"Overall": sum(m["score_sum"] for m in graded.values()) / sum(m["score_count"] for m in graded.values())}
    by_domain: dict[str, list[float]] = {}
    for cid, metrics in graded.items():
        if answers[cid].get("domain1") is not None:
            by_domain.setdefault(answers[cid]["domain1"], []).append(metrics["score"])
    out.update({f"Domain1_{d}": sum(by_domain[d]) / len(by_domain[d]) for d in DOMAIN1_ORDER if d in by_domain})
    for requirement in REQUIREMENT_DIMENSION:
        r_scores: list[float] = []
        c_scores: list[float] = []
        for cid, metrics in graded.items():
            names = answers[cid]["requirements"].get(requirement)
            if names is None:
                continue
            r_scores.append(metrics["score"])
            judged = list(dict.fromkeys(c["name"] for c in answers[cid]["criteria"]))
            c_scores.extend(metrics[f"criterion_{judged.index(name) + 1}"] for name in names)
        out[f"{requirement}_R"] = sum(r_scores) / len(r_scores) if r_scores else 0
        out[f"{requirement}_C"] = sum(c_scores) / len(c_scores) if c_scores else 0
    return out


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling-check solver synthesizing a concise structured draft addressing each criterion name."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        ans = answers.get(case.id, {})
        names = [c["name"] for c in ans.get("criteria", ())] if isinstance(ans, Mapping) else []
        domain2 = str(ans.get("domain2") or "Writing") if isinstance(ans, Mapping) else "Writing"
        if names:
            body = f"Complete {domain2} deliverable addressing: " + "; ".join(str(n) for n in names) + "."
        else:
            body = f"Complete {domain2} deliverable fulfilling all prompt requirements."
        return SolveResult(output={"text": body})

    return FunctionSolver(name="gold", generate_fn=_solve)


def conformance_reply(request: ModelRequest) -> str:
    """Offline `verify` judge answering in upstream's JSON format: 10 for a non-empty response, 1 for an empty one."""
    content = str(request.messages[-1]["content"])
    before = content.rsplit("```\n\nProvide your evaluation based on the criteria restated below:", 1)[0]
    response = before.rsplit("** Response **\n```", 1)[1]
    return json.dumps({"score": 10 if response else 1, "reason": "offline conformance judge"})


SCORER_NOTE = (
    "writingbench: the per-case `score` is the query's mean criterion score (1-10); the summary carries "
    "calculate_scores.py's Overall (every criterion score pooled, the headline), Domain1_<domain>, and "
    "<style|format|length>_R / _C, on upstream's 1-10 scale (the leaderboard multiplies by 10). Departures: top_p 0.95 "
    "is not sent (judge clients take temperature and max_tokens only); when a round of 5 replies fails, upstream "
    "re-parses the last one with json.loads and then eval(), and here a reply that is not a Python literal counts as "
    "eval failing (never evaluated), so only a non-literal expression that eval would accept differs; a criterion "
    "that crashes upstream's check or eval, or finds no valid score in 15 replies, aborts upstream's whole run and "
    "here leaves only that case unmeasured; the 100 Domain2 subdomain means are not reported."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "writingbench",
        read,
        grader=grade,
        metric="score",
        area="Expression and craft",
        mission="Write a complete, polished deliverable that satisfies every domain, format, style, and content requirement in the prompt.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.5,
        summary=summary,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        gold_solver=_gold_solver,
        scale=score.Scale(floor=1.0, ceiling=10.0, worst=1.0, domain=(1.0, 10.0)),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo="X-PLUG/WritingBench",
            commit=COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="evaluate_benchmark.py::EvalAgent.generate_score",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_reply},
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "DOMAIN1_ORDER",
    "EVALUATE_PROMPT",
    "EVALUATE_SYSTEM",
    "JUDGE_MAX_TOKENS",
    "JUDGE_TEMPERATURE",
    "MAX_RETRY",
    "MAX_TRY",
    "OFFICIAL_JUDGE",
    "REQUIREMENT_DIMENSION",
    "SOURCES",
    "check_score",
    "conformance_reply",
    "criterion_score",
    "criterion_text",
    "grade",
    "judge_messages",
    "process_gen_field",
    "read",
    "summary",
]
