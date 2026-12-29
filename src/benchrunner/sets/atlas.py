"""ATLAS: frontier scientific reasoning over seven fields, graded per sub-answer by an LLM judge.

ATLAS ("A High-Difficulty, Multidisciplinary Benchmark for Frontier Scientific Reasoning", arXiv 2511.14366,
OpenCompass / Shanghai AI Lab, November 2025): expert-written problems in mathematics, physics, chemistry,
biology, computer science, earth science and materials science, many in Chinese, whose reference answer is a
list of sub-answers. Only the public validation split carries answers (`atlas_val.jsonl`, 301 problems); the
test split (`atlas_test_pub.jsonl`) is "inference only" upstream, so the cases are the 301 validation problems.
Data: Hugging Face `opencompass/ATLAS` (not gated), licence CC BY-NC-SA 4.0 (the dataset card's YAML says
`cc-by-sa-4.0`; its badge and the project README say CC BY-NC-SA 4.0, the stricter reading is recorded).

Upstream of record: the official evaluator in `open-compass/opencompass` @ c16cdffd9aa291f1fc3fbda819faeb3f5c35bf09
(Apache-2.0, Copyright 2020 OpenCompass Authors); the project repo `open-compass/ATLAS` holds only a README that
points there. Transcribed with attribution from that commit:

- `opencompass/configs/datasets/atlas/atlas_val_gen_b2d1b6.py` (imported by `atlas_gen.py`): `ATLAS_INFER_TEMPLATE`
  and `ATLAS_EVAL_TEMPLATE` verbatim (`INFER_TEMPLATE`, `EVAL_TEMPLATE`), `n=4` predictions per problem, and the
  judge `OpenAISDK` settings `temperature=0.6`, `max_out_len=32768`, `max_seq_len=40960`, `tokenizer_path='o3'`,
  `retry=16`, one HUMAN turn and no system prompt.
- `opencompass/datasets/atlas/dataset_loader.py::ATLASDataset.load`: `problem = str(question)`,
  `answer = str(refined_standard_answer)`, so the judge sees the Python `str()` of the answer list (quotes and
  doubled backslashes included).
- `opencompass/openicl/icl_prompt_template.py::PromptTemplate.generate_item` and `opencompass/utils/prompt.py::safe_format`:
  each template is filled by sequential `str.replace` over the row's columns in column order, the output column
  set to `''` first (`safe_format`). Inference row: problem, answer (`''`), subdivision (`'atlas-val'`), idx. Judge
  row: problem, answer, subdivision, idx, prediction, obj_gold (the reference), reference (`''`). A value inserted
  earlier is rewritten by a later key, so a candidate answer containing `{obj_gold}` reaches the judge with the
  reference answer in its place and `{reference}` vanishes (upstream quirk, reproduced).
- `opencompass/datasets/atlas/evaluation.py`: `atlas_pred_postprocess` (`pred_postprocess` here), `fix_json_slash`,
  `process_judge_output._parse` (`parse_judge_reply`), `process_judge_output` and `get_final_results`
  (`judge_verdict`), `ATLASLLMEvaluator.score` / `BaseEvaluator.evaluate` (`summary`).
- `opencompass/models/openai_api.py::OpenAISDK._generate`: a judge whose model name contains `o1`, `o3`, `o4` or `gpt-5`
  (`OAI_REASONING_MODEL_LIST`) is sent no temperature and `max_completion_tokens`; any other gets `temperature=0.6`
  and `max_tokens` (`judge_temperature`).

The scoring chain: the model's reply goes through `atlas_pred_postprocess` (text after the last `</think>`; the
first `` ```json\\n...\\n``` `` block, else the first `` ```...``` `` block, else everything after the last `"answers"`
when `"answers":` occurs, else `'{"answers": []}'`; never parsed as JSON, only `fix_json_slash`-ed), the extracted
text fills the judge prompt, and the judge's reply is parsed by `_parse` (text after the last `</think>`; first
`` ```json...``` `` else `` ```...``` `` block as JSON, else two `"judgements"` / `"label"` fallbacks, else one `C`
judgement). The problem is correct when every judgement's `label` is exactly `"A"` (an empty list counts as all
correct; the number of judgements is never checked against the number of sub-answers). Upstream raises, aborting
the whole evaluation, when a judgement is not an object with a `label`: here that case is unmeasured
(`ScoringError`). Upstream's headline `accuracy (4 runs average)` is 100 x the mean over its four predictions of the
per-run fraction correct; `summary` returns `accuracy` per repeat and BenchRunner averages it over repeats.

The regular expressions are evaluated with `str.find`, which returns exactly the regex's leftmost lazy match in
linear time (upstream's `` ```json\\n(.*?)\\n``` `` search is quadratic on hostile text). No reply text is ever
evaluated: the only parser is `json.loads`, with integers capped at Python's default 4,300 digits.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin
from ._math_utils import answer_gold_solver, output_text

UPSTREAM_REPO = "open-compass/opencompass"
UPSTREAM_COMMIT = "c16cdffd9aa291f1fc3fbda819faeb3f5c35bf09"
COMMIT = "86b7dbdc3c6d8338685a1325ba874d4c1aa3fbfc"
"""`opencompass/ATLAS` Hugging Face dataset revision."""
DATA_FILE = "atlas_val.jsonl"
SOURCES = (
    Source(
        file=DATA_FILE,
        url=f"https://huggingface.co/datasets/opencompass/ATLAS/resolve/{COMMIT}/{DATA_FILE}",
        sha256="4be5b3164bc2f062709a8d425363e42a8c98e21a9fb90c5a484000c9f9651ee0",
    ),
)

OFFICIAL_JUDGE = "o4-mini"
"""ATLAS README and leaderboard: "evaluated with OpenAI-o4-mini as judge" (the paper's Table 3 uses GPT-OSS-120B)."""
JUDGE_TEMPERATURE = 0.6
JUDGE_MAX_OUT_LEN = 32768
OAI_REASONING_MODEL_LIST = ("o1", "o3", "o4", "gpt-5")
SUBDIVISION = "atlas-val"
"""`BaseDataset` adds `subdivision` (the dataset abbr) and `idx` (the row index) to every row."""
THINK_CLOSE = "</think>"

# opencompass/configs/datasets/atlas/atlas_val_gen_b2d1b6.py @ UPSTREAM_COMMIT (Apache-2.0), verbatim after
# `.strip()`; `\x20` spells out trailing spaces upstream has (after "**Problem:**" and on one blank-looking line).
INFER_TEMPLATE = """**Problem:**\x20

```
{problem}
```

**Instructions:**
Solve the problem step by step. If the problem contains multiple sub-questions, make sure to solve each one individually.

At the end, output **only** the final answers in the following format:

```json
{
  "answers": [
    "answer to sub-question 1",
    "answer to sub-question 2",
    ...
  ]
}
```

* Each item in the list should be the **final answer** to a sub-question.
* If there is only one question, return a list with a single item.
* **Do not** include any explanation, reasoning steps, or additional text outside the JSON list.
* **Do** put the JSON list in the block of ```json ... ```."""

EVAL_TEMPLATE = """You are an expert answer grader. Your task is to evaluate whether the candidate's **final answer** matches the **provided standard answer**. Follow the grading protocol strictly and **do not generate or modify answers**. Only compare the candidate's response to the given standard.

---

### Evaluation Guidelines

#### 1. Reference Standard

* The **standard answer is always correct** — never question its validity.
* The **question itself is valid** — do not critique or reinterpret it.
* Do **not** regenerate, fix, or complete the candidate's answer — only **evaluate** what is provided.

#### 2. Comparison Strategy

* Carefully analyze the **question type** and **standard answer format**:

  * Determine whether an **exact match** is required, or whether **partial correctness** is acceptable (e.g., for multi-component or expression-based answers).
  * This judgment should be based on the **question's phrasing and answer structure**.
* Evaluate **only the candidate's final answer**, ignoring reasoning or explanation.
* Ignore differences in **formatting, style**, or **variable naming**, as long as the content is equivalent.
* For **mathematical expressions**, check **step-by-step equivalence** (e.g., by simplifying both expressions and comparing results).
* For **multiple-choice questions**, only the **final selected option** and its **associated content** matter.
* For **decimal or fraction comparisons**, consider the answers equivalent if the relative error is **≤ ±0.1**.

#### 3. Multi-part Answers

* If the question requires **multiple components or selections**, all parts must match the standard answer exactly.
* Compare each component individually.
* **Partial correctness is not acceptable** — label as incorrect if any part is wrong.

#### 4. Validity Check

Immediately reject the candidate's answer if it meets **any of the following criteria**:

* **INCOMPLETE**: Final sentence is cut off or the answer is clearly unfinished.
* **REPETITIVE**: Contains repeated phrases or outputs in a loop.
* **REFUSAL**: Explicitly states inability to answer (e.g., “I cannot answer this question”).
* Use label **C**.

---

### Grading Scale

| Grade | Label     | Description                                                                                      |
| ----- | --------- | ------------------------------------------------------------------------------------------------ |
| A     | CORRECT   | Exact or semantically equivalent match; includes numerically equivalent results (within ±0.0001) |
| B     | INCORRECT | Any deviation from the standard answer; includes partial matches                                 |
| C     | INVALID   | Answer is INCOMPLETE, REPETITIVE, or a REFUSAL                                                   |

---

### Evaluation Procedure & Output Format

1. **Check for Validity First**:

   * If the answer is incomplete, repetitive, or a refusal, **immediately assign label C** with the reason and stop further evaluation.

2. **If Valid, Compare Content**:

   * Analyze the question type: Are strict matches required (e.g., order, format, completeness)?
   * Apply tolerances: Accept allowed variations (e.g., unformatted but equivalent math, missing labels in MCQs).
   * Carefully compare final answers for:

     * Semantic or mathematical equivalence
     * Relative error tolerance (±0.1)
     * Expression format flexibility

3. **Produce a Final Judgment**:

   * For each sub-question, return:

     ```json
     {
       "label": "A" / "B" / "C",
       "explanation": "Brief justification here"
     }
     ```

   * At the end, return a list of these JSON objects for each sub-question.

     ```json
     {
       "judgements": [
         {
            "label": "A" / "B" / "C" for sub-question 1,
            "explanation": "Brief justification here for sub-question 1"
         },
         {
            "label": "A" / "B" / "C" for sub-question 2,
            "explanation": "Brief justification here for sub-question 2"
         },
         ...
       ]
     }
     ```
\x20\x20\x20
   * If there is only one question, return a list with a single item.

   * **Do** put the JSON list in the block of ```json ... ```.

---

### Task Input

```plaintext
<Original Question Begin>
{problem}
<Original Question End>

<Standard Answer Begin>
{answer}
<Standard Answer End>

<Candidate's Answer Begin>
{prediction}
<Candidate's Answer End>
```

---

### Begin Evaluation Below:

Analyze the candidate's answer step by step, then provide a **final structured judgment**."""

# evaluation.py::fix_json_slash: double a backslash that does not start a JSON escape.
_JSON_SLASH = re.compile(r"(?<!\\)\\(?![\\/\"bfnrtu])")
_EMPTY_ANSWERS = '{"answers": []}'
_INT_MAX_STR_DIGITS = 4300
"""CPython's default `sys.int_max_str_digits`: `json.loads` raises `ValueError` on a longer integer."""
_SHINGLE = 5
_NEAR_DUPLICATE_JACCARD = 0.3
_NEAR_DUPLICATE_CONTAINMENT = 0.8


def safe_format(template: str, entries: Sequence[tuple[str, Any]]) -> str:
    """`opencompass/utils/prompt.py::safe_format`: `str.replace` of each `{key}` in turn, in column order."""
    for key, value in entries:
        template = template.replace("{" + key + "}", str(value))
    return template


def inference_prompt(problem: str, idx: int) -> str:
    """The prompt `GenInferencer` sends the model under test (its only user message)."""
    return safe_format(INFER_TEMPLATE, (("problem", problem), ("answer", ""), ("subdivision", SUBDIVISION), ("idx", idx)))


def judge_prompt(problem: str, standard_answer: str, prediction: str, idx: int) -> str:
    """The prompt `ATLASLLMEvaluator` sends the judge (its only user message)."""
    entries = (
        ("problem", problem),
        ("answer", standard_answer),
        ("subdivision", SUBDIVISION),
        ("idx", idx),
        ("prediction", prediction),
        ("obj_gold", standard_answer),
        ("reference", ""),
    )
    return safe_format(EVAL_TEMPLATE, entries)


def judge_temperature(model_id: str) -> float | None:
    """`OpenAISDK._generate`: no temperature for a model name containing an `OAI_REASONING_MODEL_LIST` entry."""
    return None if any(name in model_id for name in OAI_REASONING_MODEL_LIST) else JUDGE_TEMPERATURE


def fix_json_slash(text: str) -> str:
    return _JSON_SLASH.sub(r"\\\\", text)


def _lazy_block(text: str, opener: str, closer: str) -> str | None:
    """Group 1 of `re.search(opener + '(.*?)' + closer, text, re.DOTALL)` for literal opener and closer.

    The leftmost match starts at the first opener; if no closer follows it, none follows any later opener.
    """
    start = text.find(opener)
    if start < 0:
        return None
    begin = start + len(opener)
    end = text.find(closer, begin)
    return None if end < 0 else text[begin:end]


def pred_postprocess(prediction: str | None) -> tuple[bool, str]:
    """`atlas_pred_postprocess`: `(extract_error, text sent to the judge)`; the text is never parsed."""
    if prediction is None:
        prediction = ""
    prediction = prediction.rpartition(THINK_CLOSE)[2]
    block = _lazy_block(prediction, "```json\n", "\n```")
    if block is None:
        block = _lazy_block(prediction, "```", "```")
    if block is not None:
        return False, fix_json_slash(block.strip())
    if '"answers":' in prediction:
        return False, fix_json_slash('{\n"answers"' + prediction.rpartition('"answers"')[2])
    return True, _EMPTY_ANSWERS


def _bounded_int(digits: str) -> int:
    if len(digits) - digits.startswith("-") > _INT_MAX_STR_DIGITS:
        raise ValueError("integer longer than CPython's default int_max_str_digits")
    return int(digits)


def _error_judgement() -> dict[str, Any]:
    """`process_judge_output._parse`'s stand-in for a reply it cannot read."""
    return {"judgements": [{"label": "C", "explanation": "Error processing judge output"}]}


def _json_loads(text: str) -> Any:
    return json.loads(text, parse_int=_bounded_int)


def parse_judge_reply(reply: str) -> Any:
    """`process_judge_output._parse`: the judge reply as JSON, or upstream's single-`C` stand-in."""
    reply = reply.rpartition(THINK_CLOSE)[2]
    block = _lazy_block(reply, "```json", "```")
    if block is None:
        block = _lazy_block(reply, "```", "```")
    if block is not None:
        try:
            return _json_loads(fix_json_slash(block.strip()))
        except Exception:
            return _error_judgement()
    try:
        return _json_loads(fix_json_slash('{"judgements"' + reply.rpartition('"judgements"')[2]))
    except Exception:
        try:
            return _json_loads(fix_json_slash('{"judgements": [{"label"' + reply.rpartition('"label"')[2] + "}]}"))
        except Exception:
            return _error_judgement()


def judge_verdict(reply: str) -> bool:
    """`process_judge_output` + `get_final_results` for one judge: True when every judgement's label is `"A"`.

    Upstream quirks kept: an empty judgement list is all-correct; the judgement count is not checked; a
    `judgements` object (not list) is wrapped into one. Upstream raises (`TypeError` / `KeyError`) on a
    judgement that is not an object with a `label`, aborting the evaluation: that is unmeasured here.
    """
    parsed = parse_judge_reply(reply)
    try:
        judgements = parsed if isinstance(parsed, list) else parsed["judgements"]
    except Exception:
        judgements = _error_judgement()["judgements"]
    if not isinstance(judgements, list):
        judgements = [judgements]
    # Upstream builds the whole label list before `all(...)`, so any malformed judgement raises.
    if any(not isinstance(item, dict) or "label" not in item for item in judgements):
        raise ScoringError("judge reply has a judgement that is not an object with a 'label'; upstream's atlas_judge_postprocess raises")
    return all(item["label"] == "A" for item in judgements)


def _normalised(text: str) -> str:
    return " ".join(text.lower().split())


def _shingles(text: str) -> frozenset[str]:
    norm = _normalised(text)
    return frozenset(norm[i : i + _SHINGLE] for i in range(max(1, len(norm) - _SHINGLE + 1)))


def near_duplicate_groups(questions: Sequence[str]) -> list[str]:
    """Group ids joining problems that share most of their text (several ATLAS problems reuse one setup).

    Two problems join when their character 5-gram sets have Jaccard >= 0.3 or one is >= 80% inside the other;
    a group is named by a hash of its first member's normalised text, so it carries no label.
    """
    sets = [_shingles(q) for q in questions]
    parent = list(range(len(questions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = len(sets[i] & sets[j])
            if not inter:
                continue
            jaccard = inter / len(sets[i] | sets[j])
            containment = inter / min(len(sets[i]), len(sets[j]))
            if jaccard >= _NEAR_DUPLICATE_JACCARD or containment >= _NEAR_DUPLICATE_CONTAINMENT:
                parent[max(find(i), find(j))] = min(find(i), find(j))
    return [
        "q-" + hashlib.blake2b(_normalised(questions[find(i)]).encode("utf-8"), digest_size=8).hexdigest() for i in range(len(questions))
    ]


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, DATA_FILE)
    # ATLASDataset.load: problem = str(question), answer = str(refined_standard_answer) (the list's str()).
    questions = [str(row["question"]) for row in rows]
    groups = near_duplicate_groups(questions)
    for idx, row in enumerate(rows):
        gold = row.get("refined_standard_answer", "")
        subject = str(row.get("subject_name") or "").strip() or "Other"
        yield declarative.QAItem(
            id=f"atlas-val-{idx:03d}",
            prompt=inference_prompt(questions[idx], idx),
            answer={
                "answers": list(gold) if isinstance(gold, list) else gold,
                "standard_answer": str(gold),
                "problem": questions[idx],
                "idx": idx,
                "sub_subject": str(row.get("sub_subject_name") or ""),
            },
            group=groups[idx],
            band=subject,
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """`ATLASLLMEvaluator.score` for one prediction: upstream's extraction, judge request and verdict."""
    # Upstream judges whatever the model returned, an empty reply included (extracted as '{"answers": []}').
    _, extracted = pred_postprocess(output_text(output))
    prompt = judge_prompt(str(answer["problem"]), str(answer["standard_answer"]), extracted, int(answer["idx"]))
    judge = roles.judge_for_role("judge", seed=None)
    reply = judge.ask(
        [{"role": "user", "content": prompt}],
        temperature=judge_temperature(judge.client.model_id),
        max_tokens=JUDGE_MAX_OUT_LEN,
    )
    return {"correct": float(judge_verdict(reply.text))}


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`get_final_results`: `accuracy` = 100 x the fraction correct in one run of every problem.

    BenchRunner calls this once per repeat and averages, which is upstream's `accuracy (n runs average)`.
    """
    if not cases:
        return {}
    return {"accuracy": 100.0 * sum(float(records[case.id].metrics["correct"]) for case in cases) / len(cases)}


def gold_reply(key: Mapping[str, Any]) -> str:
    """A model reply in upstream's requested format whose answers are the reference sub-answers."""
    return "```json\n" + json.dumps({"answers": key["answers"]}, ensure_ascii=False, indent=2) + "\n```"


def conformance_judge(request: ModelRequest) -> str:
    """Offline judge for `benchrunner verify`, replying in upstream's `judgements` format.

    All `A` when the candidate's extracted answers, read as JSON, render to the standard answer's `str()` (as
    the gold solver's do), all `B` otherwise (an empty reply's `{"answers": []}` included).
    """
    content = str(request.messages[-1]["content"])
    try:
        standard = content.split("\n<Standard Answer Begin>\n", 1)[1].split("\n<Standard Answer End>\n", 1)[0]
        candidate = content.rsplit("\n<Candidate's Answer Begin>\n", 1)[1].rsplit("\n<Candidate's Answer End>\n", 1)[0]
        answers = json.loads(candidate)["answers"]
    except (IndexError, ValueError, TypeError, KeyError):
        standard, answers = "", None
    label = "A" if isinstance(answers, list) and answers and str(answers) == standard else "B"
    count = max(1, len(answers) if isinstance(answers, list) else 1)
    judgements = [{"label": label, "explanation": "offline conformance check"} for _ in range(count)]
    return "```json\n" + json.dumps({"judgements": judgements}) + "\n```"


SCORER_NOTE = (
    "atlas: the headline is the mean of per-item `correct`; the summary's `accuracy` is upstream's percentage per run, "
    "and BenchRunner's mean over repeats is upstream's `accuracy (4 runs average)` (the leaderboard's Accuracy (Avg)). "
    "Cases are the 301 validation problems (the test split has no public answers). Departures: the judge is the bound "
    "judge (upstream's leaderboard: o4-mini; the paper's Table 3: GPT-OSS-120B); its request is upstream's prompt as the "
    "only user message with upstream's settings for the bound model's name (no temperature for a name containing "
    "o1/o3/o4/gpt-5, else 0.6), but max_tokens is always 32768 where upstream lowers it to 40860 minus the prompt's "
    "o3-tokenizer length above 8092 tokens and aborts the run above 40860 (the cap is sent as upstream sends it, "
    "`max_completion_tokens` to an o1/o3/o4/gpt-5 model); a judge call that fails is unmeasured, where upstream retries 16 "
    "times and then aborts the whole evaluation, and an empty judge reply scores 0 as upstream scores one that ended "
    "with finish_reason 'stop' (upstream retries other empty replies); a judgement upstream's parser crashes on leaves "
    "only that case unmeasured, where upstream loses the whole run; the judge reply cache may reuse a verdict for an "
    "identical prompt where upstream asks again; one prediction per problem unless repeats are requested (upstream "
    "draws 4 at temperature 0.6 with 32768 max tokens, which the solver's own sampling replaces); the README's "
    "mG-Pass@2/4 are not computed by the pinned config (k defaults to 1) and are not reported; upstream reports no "
    "per-subject figure, so per-subject numbers are BenchRunner's band means."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "atlas",
        read,
        grader=grade,
        metric="correct",
        area="General academic",
        mission="Answer the problem as the prompt instructs.",
        sources=SOURCES,
        licence="CC-BY-NC-SA-4.0",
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
            scorer_symbol="opencompass/datasets/atlas/evaluation.py::ATLASLLMEvaluator",
        ),
        gold_solver=answer_gold_solver(gold_reply, name="atlas-gold"),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_judge},
)
