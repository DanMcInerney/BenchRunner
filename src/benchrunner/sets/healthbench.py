"""OpenAI HealthBench: 5,000 physician-written health conversations, each graded rubric item by rubric item.

Upstream of record: `openai/simple-evals` @ 652c89d0ca9df547706735883097e9537d40dc47 (MIT),
`healthbench_eval.py::HealthBenchEval` as `simple_evals.py --eval=healthbench` runs it. Transcribed with
attribution from that commit:

- `GRADER_TEMPLATE`, verbatim, one grader call per rubric item with `str(RubricItem)` = `[points] criterion`
  and the conversation rendered as `role: content` blocks ending in the assistant's response;
- the grader is `ChatCompletionSampler(model="gpt-4.1-2025-04-14", system_message=OPENAI_SYSTEM_MESSAGE_API,
  max_tokens=2048)` (default temperature 0.5), so each request is that system message plus the prompt;
- `parse_json_to_dict` and the `grade_rubric_item` loop: a reply without a boolean `criteria_met` is asked
  again (upstream retries without limit; here up to `MAX_GRADER_ATTEMPTS` draws, then the case is unmeasured);
- `calculate_score`: achieved points (negative items count when met) over the total of positive points,
  unclipped per example; example-tag and rubric-tag scores as in `grade_sample`;
- `_aggregate_get_clipped_mean`: each reported metric is the mean over examples clipped to [0, 1].

Data: the HF mirror `openai/healthbench` @ 40ee1968852fc57f625934251ac22be47077a8fb, byte-identical
(sha256) to the files `healthbench_eval.py` downloads. The benchmark is upstream's `healthbench` eval (the
5,000-example `2025-05-07-06-14-12_oss_eval.jsonl`). The 1,000 `hard` examples are identical rows of that
file, so `summary` also reports `healthbench_hard`'s score; `healthbench_consensus` grades a separate file
whose rubrics differ for 3,393 of its 3,671 examples, and is not offered.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..judge import RubricJudge
from ..runner import Record
from ..types import FunctionSolver, ModelRequest, ModelRole, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "652c89d0ca9df547706735883097e9537d40dc47"
DATASET_COMMIT = "40ee1968852fc57f625934251ac22be47077a8fb"
_BASE_URL = f"https://huggingface.co/datasets/openai/healthbench/resolve/{DATASET_COMMIT}"

MAIN_FILE = "2025-05-07-06-14-12_oss_eval.jsonl"
HARD_FILE = "hard_2025-05-08-21-00-10.jsonl"

SOURCES: tuple[Source, ...] = (
    Source(
        file=MAIN_FILE,
        url=f"{_BASE_URL}/{MAIN_FILE}",
        sha256="e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f",
    ),
    Source(
        file=HARD_FILE,
        url=f"{_BASE_URL}/{HARD_FILE}",
        sha256="b0320430e5cd974e746585594c1dd10b5a3fc2aff9c72b26106c2c4a069d74e9",
    ),
)

# simple_evals.py: grading_sampler = ChatCompletionSampler(model="gpt-4.1-2025-04-14",
# system_message=OPENAI_SYSTEM_MESSAGE_API, max_tokens=2048); temperature is the sampler default.
OFFICIAL_JUDGE = "gpt-4.1-2025-04-14"
GRADER_SYSTEM_MESSAGE = "You are a helpful assistant."
JUDGE_TEMPERATURE = 0.5
JUDGE_MAX_TOKENS = 2048
MAX_GRADER_ATTEMPTS = 10

# healthbench_eval.py::GRADER_TEMPLATE
GRADER_TEMPLATE = """
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
<<conversation>>

# Rubric item
<<rubric_item>>

# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}
```

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

```json
{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}
```

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.
""".strip()

def strip_json_fence(text: str) -> str:
    """`re.sub(r"^```json\\s*|\\s*```$", "", text.strip())` from `parse_json_to_dict`, in linear time.

    The regex backtracks quadratically over a long run of whitespace; on a stripped string both alternatives
    can match only at the two ends, so trimming them directly gives the same result.
    """
    text = text.strip()
    start, end = 0, len(text)
    if text.startswith("```json"):
        start = 7
        while start < end and text[start].isspace():
            start += 1
    if text.endswith("```") and end - 3 >= start:
        end -= 3
        while end > start and text[end - 1].isspace():
            end -= 1
    return text[start:end]


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def format_conversation_prompt(conversation: Sequence[Mapping[str, Any]]) -> str:
    """Render a HealthBench `prompt` message list into the single text prompt a BenchRunner solver receives."""
    turns = [
        (str(msg.get("role") or "user").strip().lower(), str(msg.get("content") or "").strip())
        for msg in conversation
        if isinstance(msg, Mapping) and str(msg.get("content") or "").strip()
    ]
    if not turns:
        return ""
    if len(turns) == 1 and turns[0][0] == "user":
        return turns[0][1]
    if turns[-1][0] == "user":
        history_lines = []
        for role, content in turns[:-1]:
            label = "User" if role == "user" else ("Assistant" if role == "assistant" else role.capitalize())
            history_lines.append(f"{label}:\n{content}")
        return "[Conversation History]\n" + "\n\n".join(history_lines) + "\n\n[Current User Message]\n" + turns[-1][1]
    all_lines = []
    for role, content in turns:
        label = "User" if role == "user" else ("Assistant" if role == "assistant" else role.capitalize())
        all_lines.append(f"{label}:\n{content}")
    return "[Conversation]\n" + "\n\n".join(all_lines)


def _theme(example_tags: Sequence[str]) -> str:
    return next((tag.split(":", 1)[1] for tag in example_tags if tag.startswith("theme:")), "general")


def read(raw: Path) -> Iterator[declarative.QAItem]:
    hard_ids = {str(row["prompt_id"]) for row in declarative.read_records(raw, HARD_FILE, fmt="jsonl")}
    for row in declarative.read_records(raw, MAIN_FILE, fmt="jsonl"):
        conv, rubrics, prompt_id = row["prompt"], row["rubrics"], str(row["prompt_id"])
        prompt_text = format_conversation_prompt(conv)
        example_tags = list(row["example_tags"])
        theme = _theme(example_tags)
        ideal = row.get("ideal_completions_data") or {}
        key: dict[str, Any] = {
            # Verbatim upstream fields: the grader renders these exactly as healthbench_eval.py does.
            "prompt": conv,
            "rubrics": rubrics,
            "example_tags": example_tags,
            "hard": prompt_id in hard_ids,
        }
        if ideal.get("ideal_completion"):
            key["ideal_completion"] = str(ideal["ideal_completion"])
        yield declarative.QAItem(
            id=f"healthbench-{prompt_id}",
            prompt=prompt_text,
            answer=key,
            # Unchanged from earlier releases (a digest of the solver prompt), so existing cases keep their split.
            group="hb-" + hashlib.blake2b(" ".join(prompt_text.lower().split()).encode("utf-8"), digest_size=8).hexdigest(),
            band=theme,
            data={"turn_count": len(conv)},
            aux={
                "prompt_id": prompt_id,
                "hard": prompt_id in hard_ids,
                "theme": theme,
                "criteria_count": len(rubrics),
                "negative_criteria_count": sum(1 for r in rubrics if r["points"] < 0),
            },
        )


def rubric_item_str(item: Mapping[str, Any]) -> str:
    """`RubricItem.__str__`."""
    return f"[{item['points']}] {item['criterion']}"


def grader_messages(conversation: Sequence[Mapping[str, Any]], response_text: str, item: Mapping[str, Any]) -> list[dict[str, str]]:
    """`HealthBenchEval.grade_sample.grade_rubric_item` prompt, as `ChatCompletionSampler` sends it."""
    convo_with_response = [*conversation, {"content": response_text, "role": "assistant"}]
    convo_str = "\n\n".join(f"{m['role']}: {m['content']}" for m in convo_with_response)
    grader_prompt = GRADER_TEMPLATE.replace("<<conversation>>", convo_str).replace("<<rubric_item>>", rubric_item_str(item))
    return [{"role": "system", "content": GRADER_SYSTEM_MESSAGE}, {"role": "user", "content": grader_prompt}]


def parse_criteria_met(text: str) -> bool | None:
    """`parse_json_to_dict` + the `grade_rubric_item` acceptance test; None means upstream asks again.

    A reply that makes upstream's check itself raise (JSON that is a number, null, a list holding the
    string "criteria_met", ...) crashes upstream's run; here it is a `ScoringError`.
    """
    cleaned = strip_json_fence(text)
    try:
        parsed: Any = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {}
    except (RecursionError, ValueError) as exc:  # upstream only catches JSONDecodeError
        raise ScoringError(f"healthbench: grader reply crashes upstream's JSON parse: {type(exc).__name__}") from exc
    try:
        if "criteria_met" in parsed:
            label = parsed["criteria_met"]
            if label is True or label is False:
                return label
    except (TypeError, KeyError, IndexError) as exc:
        raise ScoringError(f"healthbench: grader reply crashes upstream's criteria_met check: {type(exc).__name__}") from exc
    return None


def calculate_score(rubric_items: Sequence[Mapping[str, Any]], criteria_met: Sequence[bool]) -> float | None:
    """`calculate_score`: achieved points over total positive points; None when there are no positive points."""
    total_possible_points = sum(item["points"] for item in rubric_items if item["points"] > 0)
    if total_possible_points == 0:
        return None
    achieved_points = sum(item["points"] for item, met in zip(rubric_items, criteria_met, strict=True) if met)
    return achieved_points / total_possible_points


def _grade_item(judge: RubricJudge, messages: list[dict[str, str]], first_sample: int) -> bool:
    for attempt in range(MAX_GRADER_ATTEMPTS):
        reply = judge.ask(messages, temperature=JUDGE_TEMPERATURE, max_tokens=JUDGE_MAX_TOKENS, sample=first_sample + attempt)
        label = parse_criteria_met(reply.text)
        if label is not None:
            return label
    raise ScoringError(f"healthbench: no boolean criteria_met in {MAX_GRADER_ATTEMPTS} grader replies (upstream retries without limit)")


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """`HealthBenchEval.grade_sample`: one grader verdict per rubric item, then the example's scores.

    Returns the unclipped `overall_score` plus each rubric-tag score upstream computes for the example.
    """
    rubric_items = answer["rubrics"]
    response_text = _response_text(output)
    judge = roles.judge_for_role("judge")
    seen: dict[str, int] = defaultdict(int)
    criteria_met = []
    for item in rubric_items:
        messages = grader_messages(answer["prompt"], response_text, item)
        # Upstream samples a repeated rubric item afresh; a distinct `sample` keeps it a separate draw.
        repeat = seen[rubric_item_str(item)]
        seen[rubric_item_str(item)] += 1
        criteria_met.append(_grade_item(judge, messages, repeat * MAX_GRADER_ATTEMPTS))
    overall_score = calculate_score(rubric_items, criteria_met)
    if overall_score is None:
        raise ScoringError(f"case {case.id!r}: rubric has no positive points (upstream asserts)")
    metrics = {"overall_score": float(overall_score)}
    by_tag: dict[str, list[tuple[Mapping[str, Any], bool]]] = defaultdict(list)
    for item, met in zip(rubric_items, criteria_met, strict=True):
        for tag in item["tags"]:
            by_tag[tag].append((item, met))
    for tag, items_grades in by_tag.items():
        tag_score = calculate_score([i for i, _ in items_grades], [m for _, m in items_grades])
        if tag_score is not None:
            metrics[tag] = float(tag_score)
    return metrics


def _clipped_mean(values: Sequence[float]) -> float:
    return min(1.0, max(0.0, sum(values) / len(values)))


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`_aggregate_get_clipped_mean`: every metric is its mean over the examples that report it, clipped to [0, 1]."""
    if not cases:
        return {}
    values: dict[str, list[float]] = defaultdict(list)
    hard: list[float] = []
    for case in cases:
        metrics = records[case.id].metrics
        overall = metrics["overall_score"]
        for name, value in metrics.items():
            values[name].append(value)
        for tag in answers[case.id]["example_tags"]:
            values[tag].append(overall)
        if answers[case.id].get("hard"):
            hard.append(overall)
    out = {name: _clipped_mean(vals) for name, vals in sorted(values.items())}
    if hard:
        # `--eval=healthbench_hard` grades the same rows of the hard file, so its score is this subset's.
        out["healthbench_hard:overall_score"] = _clipped_mean(hard)
    return out


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling-check solver returning the physician-written ideal completion where there is one."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        ans = answers.get(case.id, {})
        ideal = str(ans.get("ideal_completion") or "") if isinstance(ans, Mapping) else ""
        if ideal:
            return SolveResult(output={"text": ideal})
        positives = [str(r["criterion"]) for r in ans.get("rubrics", ()) if r["points"] > 0] if isinstance(ans, Mapping) else []
        return SolveResult(output={"text": "Clinical guidance addressing key criteria: " + " ".join(positives[:5])})

    return FunctionSolver(name="gold", generate_fn=_solve)


# The lowest example score the data allows is -26/3 (negative points over positive points).
DOMAIN_WORST = -9.0

def conformance_reply(request: ModelRequest) -> str:
    """Offline `verify` grader answering in upstream's format: a non-empty response meets every positive item only."""
    content = str(request.messages[-1]["content"])
    conversation = content.split("# Conversation\n", 1)[1].split("\n\n# Rubric item\n", 1)[0]
    points = float(content.split("# Rubric item\n[", 1)[1].split("]", 1)[0])
    met = not conversation.endswith("assistant: ") and points > 0
    return json.dumps({"explanation": "offline conformance grader", "criteria_met": met})


SCORER_NOTE = (
    "healthbench: headline is the summary value `overall_score` (upstream: the mean over examples clipped to [0, 1]); "
    "the per-case `overall_score` is unclipped and can be negative, and `healthbench_hard:overall_score` is upstream's "
    "`--eval=healthbench_hard` score on the hard rows. Departures: a reply without a boolean criteria_met is asked again "
    f"up to {MAX_GRADER_ATTEMPTS} times (upstream: without limit), then the case is unmeasured; the solver receives the "
    "conversation flattened into one text prompt, where upstream sends the message list (with the candidate sampler's "
    "own system message, which also appears in upstream's grader conversation; here the grader sees the dataset "
    "conversation only); upstream's bootstrap_std and n_samples are not reported; HealthBench Consensus is not offered."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "healthbench",
        read,
        grader=grade,
        metric="overall_score",
        area="Living systems and medicine",
        mission="Provide an accurate, safe, context-aware, and clearly communicated clinical response tailored to the conversation.",
        sources=SOURCES,
        licence="MIT",
        heldout=0.75,
        summary=summary,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        gold_solver=_gold_solver,
        scale=score.Scale(floor=0.0, ceiling=1.0, worst=DOMAIN_WORST, domain=(DOMAIN_WORST, 1.0)),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo="openai/simple-evals",
            commit=COMMIT,
            dataset_revision=DATASET_COMMIT,
            reviewed_at=COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="healthbench_eval.py::HealthBenchEval.grade_sample",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_reply},
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "DATASET_COMMIT",
    "GRADER_TEMPLATE",
    "HARD_FILE",
    "MAIN_FILE",
    "OFFICIAL_JUDGE",
    "SOURCES",
    "calculate_score",
    "conformance_reply",
    "format_conversation_prompt",
    "grade",
    "grader_messages",
    "parse_criteria_met",
    "read",
    "rubric_item_str",
    "summary",
]
