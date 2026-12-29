"""SimpleQA: 4,326 short fact-seeking questions graded CORRECT / INCORRECT / NOT_ATTEMPTED by an LLM grader.

Upstream of record: `openai/simple-evals` @ 652c89d0ca9df547706735883097e9537d40dc47 (MIT License,
Copyright (c) 2024 OpenAI), `simpleqa_eval.py::SimpleQAEval`, the authors' reference implementation and
the code behind the simple-evals README SimpleQA column. Transcribed with attribution from that commit:

- `simpleqa_eval.py::GRADER_TEMPLATE`, verbatim, sent as the only user message. The grading sampler is
  `simple_evals.py`'s `ChatCompletionSampler(model="gpt-4.1-2025-04-14",
  system_message=OPENAI_SYSTEM_MESSAGE_API, max_tokens=2048)`, so the request also carries the system
  message "You are a helpful assistant." and the sampler's default temperature 0.5.
- `SimpleQAEval.grade_sample`: the grade is the first `A`, `B` or `C` anywhere in the reply
  (case-sensitive `re.search(r"(A|B|C)", ...)`), and `C` (NOT_ATTEMPTED) when there is none.
- `SimpleQAEval.__call__`: per item `is_correct`, `is_incorrect`, `is_not_attempted`, with
  `score = is_correct`; `common.aggregate_results` returns their means and `score` as the headline (the
  README column); `accuracy_given_attempted` and `f1` are computed and printed beside it.

Upstream's sampler sends the bare question (`row["problem"]`) to the model under test. The data is
upstream's `simple_qa_test_set.csv`: the Hugging Face mirror pinned below is byte-identical to
`https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv` (same sha256), and the
gold target is kept exactly as the CSV has it (211 targets carry leading or trailing spaces that upstream's
grader prompt includes).
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ModelRequest, ModelRole, ProvenanceClass, UpstreamPin

UPSTREAM_REPO = "openai/simple-evals"
UPSTREAM_COMMIT = "652c89d0ca9df547706735883097e9537d40dc47"
COMMIT = "e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94"
"""`basicv8vc/SimpleQA` dataset revision (a byte-identical mirror of upstream's CSV)."""
SOURCES = (
    Source(
        file="simple_qa_test_set.csv",
        url=f"https://huggingface.co/datasets/basicv8vc/SimpleQA/resolve/{COMMIT}/simple_qa_test_set.csv",
        sha256="feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032",
    ),
)

# simple_evals.py: grading_sampler = ChatCompletionSampler(model="gpt-4.1-2025-04-14",
# system_message=OPENAI_SYSTEM_MESSAGE_API, max_tokens=2048); temperature is the sampler default 0.5.
OFFICIAL_JUDGE = "gpt-4.1-2025-04-14"
GRADER_SYSTEM_MESSAGE = "You are a helpful assistant."
GRADER_TEMPERATURE = 0.5
GRADER_MAX_TOKENS = 2048

# simpleqa_eval.py::GRADER_TEMPLATE, verbatim (upstream's own typos and duplicate "Predicted answer 4" kept;
# `\x20` spells out the trailing spaces upstream has at the end of four lines).
GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k".\x20
    - Predicted answers "120k", "124k", and 115k" are all CORRECT.\x20
    - Predicted answers "100k" and "113k" are INCORRECT.\x20
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.\x20
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()

_GRADE_LETTER = re.compile(r"(A|B|C)")


def grader_messages(question: str, target: str, predicted_answer: str) -> list[dict[str, str]]:
    """The grading request of `SimpleQAEval.grade_sample` as `ChatCompletionSampler` sends it."""
    prompt = GRADER_TEMPLATE.format(question=question, target=target, predicted_answer=predicted_answer)
    return [{"role": "system", "content": GRADER_SYSTEM_MESSAGE}, {"role": "user", "content": prompt}]


def grade_letter(reply: str) -> str:
    """`SimpleQAEval.grade_sample`: the first A, B or C anywhere in the reply, else C (NOT_ATTEMPTED).

    Upstream quirk, kept: the search is case-sensitive and unanchored, so a reply spelling the grade out
    reads its first capital A/B/C ("CORRECT" and "INCORRECT" -> C, "NOT_ATTEMPTED" -> A).
    """
    match = _GRADE_LETTER.search(reply)
    return match.group(0) if match else "C"


def _parse_metadata(raw_meta: Any) -> dict[str, Any]:
    if isinstance(raw_meta, Mapping):
        return dict(raw_meta)
    text = str(raw_meta or "").strip()
    if not text:
        return {}
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def _reference_answer(answer: Any) -> str:
    if isinstance(answer, Mapping):
        for key in ("answer", "reference", "expected", "final"):
            if key in answer and answer[key] is not None:
                return str(answer[key])
    return str(answer)


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, "simple_qa_test_set.csv", fmt="csv")
    for idx, row in enumerate(rows):
        # Upstream formats row["problem"] and row["answer"] into its prompts exactly as the CSV has them.
        problem = str(row.get("problem") or "")
        target = str(row.get("answer") or "")
        if not problem.strip() or not target.strip():
            continue
        meta = _parse_metadata(row.get("metadata"))
        topic = str(meta.get("topic", "")).strip() or "Other"
        cid = f"simpleqa-{idx:04d}"
        group = "q-" + hashlib.blake2b(" ".join(problem.lower().split()).encode("utf-8"), digest_size=8).hexdigest()
        key_payload: dict[str, Any] = {"answer": target, "band": topic}
        if meta.get("answer_type"):
            key_payload["answer_type"] = str(meta["answer_type"]).strip()
        yield declarative.QAItem(
            id=cid,
            prompt=problem,
            answer=key_payload,
            group=group,
            band=topic,
            data={"topic": topic},
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """`SimpleQAEval.grade_sample` through the bound judge: upstream's prompt, sampling and letter parse."""
    # Upstream grades whatever text the model returned, an empty answer included; a trial that produced
    # no output (declined, invalid) is graded as an empty answer.
    predicted = _response_text(output)
    question = str(case.payload.get("prompt", ""))
    reply = roles.judge_for_role("judge").ask(
        grader_messages(question, _reference_answer(answer), predicted),
        temperature=GRADER_TEMPERATURE,
        max_tokens=GRADER_MAX_TOKENS,
    )
    letter = grade_letter(reply.text)
    return {
        "correct": float(letter == "A"),
        "incorrect": float(letter == "B"),
        "not_attempted": float(letter == "C"),
    }


def simpleqa_aggregate(per_case: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """`SimpleQAEval.__call__` aggregate: the `aggregate_metrics` means plus `accuracy_given_attempted` and `f1`."""
    n = len(per_case)
    if n == 0:
        return {}
    is_correct = sum(float(row["correct"]) for row in per_case) / n
    is_incorrect = sum(float(row["incorrect"]) for row in per_case) / n
    is_not_attempted = sum(float(row["not_attempted"]) for row in per_case) / n
    is_given_attempted = is_correct + is_incorrect
    accuracy_given_attempted = is_correct / is_given_attempted if is_given_attempted > 0 else 0
    f1_denominator = accuracy_given_attempted + is_correct
    f1 = 2 * accuracy_given_attempted * is_correct / f1_denominator if f1_denominator > 0 else 0
    return {
        "is_correct": is_correct,
        "is_incorrect": is_incorrect,
        "is_not_attempted": is_not_attempted,
        "is_given_attempted": is_given_attempted,
        "accuracy_given_attempted": float(accuracy_given_attempted),
        "f1": float(f1),
    }


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream's aggregate over the per-item grades already measured (never grades again)."""
    return simpleqa_aggregate([records[case.id].metrics for case in cases])


def conformance_judge(request: ModelRequest) -> str:
    """Offline grader for `benchrunner verify`, replying in upstream's letter format.

    A predicted answer equal to the gold target (as the gold solver's is) is A (CORRECT), an empty one is C
    (NOT_ATTEMPTED), anything else is B (INCORRECT).
    """
    example = str(request.messages[-1]["content"]).rsplit("\n```\nQuestion: ", 1)[1]
    target = example.split("\nGold target: ", 1)[1].split("\nPredicted answer: ", 1)[0]
    predicted = example.split("\nPredicted answer: ", 1)[1].rsplit("\n```\n", 1)[0]
    if not predicted.strip():
        return "C"
    return "A" if predicted.strip() == target.strip() else "B"


SCORER_NOTE = (
    "simpleqa: the headline is the mean of per-item `correct`, which is upstream's `score` (`is_correct`, the "
    "README SimpleQA column); the summary carries upstream's `is_correct`, `is_incorrect`, `is_not_attempted`, "
    "`is_given_attempted`, `accuracy_given_attempted` and `f1`. Departures: the grader is the bound judge "
    "(upstream: gpt-4.1-2025-04-14 at temperature 0.5, max_tokens 2048); a grader call that fails leaves the case "
    "unmeasured, where upstream's sampler grades a rejected request's stand-in reply 'No response (bad request).' "
    "as NOT_ATTEMPTED and retries other errors; upstream's model sampler (its system message, temperature and "
    "max_tokens per model) cannot be imposed on the solver, which receives the bare question; upstream's "
    "`num_examples` random subsample and `n_repeats` are replaced by BenchRunner's splits and repeats."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "simpleqa",
        read,
        grader=grade,
        metric="correct",
        area="General academic",
        mission="Answer the question.",
        sources=SOURCES,
        licence="MIT",
        heldout=0.8,
        summary=summary,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        scale=score.Scale(floor=0.0, ceiling=1.0, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="simpleqa_eval.py::SimpleQAEval.grade_sample",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_judge},
)
