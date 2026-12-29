"""Arena-Hard-Auto v0.1: 500 hard real user prompts, each judged twice against the GPT-4-0314 baseline.

Upstream of record: `lmarena/arena-hard-auto` @ 48e797c1eea94d4307f4fe2af00cc2e21cbfd10f (Apache-2.0),
the commit the data is pinned to, run with its `config/arena-hard-v0.1.yaml` (judge `gpt-4-1106-preview`,
temperature 0, max_tokens 4096, baseline `gpt-4-0314` from `utils/judge_utils.py::JUDGE_SETTINGS`).
Transcribed with attribution from that commit:

- `utils/judge_utils.py::OG_ARENA_HARD_PROMPT` (judge system prompt) and the config's `prompt_template`
  and `regex_patterns`, verbatim;
- `gen_judgment.py::judgment` / `pairwise_judgment`: two games per question, game 1 with the baseline as
  Assistant A and the candidate as B, game 2 swapped; `get_score` reads the last `[[label]]` of the
  upper-cased reply (falling back to `[label]`) and returns None when there is none;
- `show_result.py::load_judgments`: a question with a null verdict in either game is dropped; otherwise
  `label_to_score` turns each game into battles (strong verdicts `>>` weigh 3) from the candidate's view;
  `print_leaderboard` reports the mean battle score over all battles (`scores`), bootstrapped.

The baseline answers are upstream's published `data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl`, read
with upstream's own expression (`messages[-1].content.answer`), verbatim.

Per case, `win_rate` is that question's mean battle score. Upstream's headline is not a mean over questions
(a question carries 2 to 6 battles), so `summary` computes it as `scores`, the pooled mean battle score.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin

COMMIT = "48e797c1eea94d4307f4fe2af00cc2e21cbfd10f"
_RAW_BASE = f"https://raw.githubusercontent.com/lmarena/arena-hard-auto/{COMMIT}/data/arena-hard-v0.1"

SOURCES: tuple[Source, ...] = (
    Source(
        file="question.jsonl",
        url=f"{_RAW_BASE}/question.jsonl",
        sha256="2650242d2883f22b2abd498f273b6a7e02253cce533f5c91a858e1d44aa3002f",
    ),
    Source(
        file="gpt-4-0314.jsonl",
        url=f"{_RAW_BASE}/model_answer/gpt-4-0314.jsonl",
        sha256="0f6abc84de4600fde987d9db70f838f4ecdbd27a2f1f4058c12aa322a6f791b2",
    ),
)

OFFICIAL_JUDGE = "gpt-4-1106-preview"
BASELINE_MODEL = "gpt-4-0314"

# utils/judge_utils.py::OG_ARENA_HARD_PROMPT, JUDGE_SETTINGS["arena-hard-v0.1"]["system_prompt"].
OG_ARENA_HARD_PROMPT = "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user prompt displayed below. You will be given assistant A's answer and assistant B's answer. Your job is to evaluate which assistant's answer is better.\n\nBegin your evaluation by generating your own answer to the prompt. You must provide your answers before judging any answers.\n\nWhen evaluating the assistants' answers, compare both assistants' answers with your answer. You must identify and correct any mistakes or inaccurate information.\n\nThen consider if the assistant's answers are helpful, relevant, and concise. Helpful means the answer correctly responds to the prompt or follows the instructions. Note when user prompt has any ambiguity or more than one interpretation, it is more helpful and appropriate to ask for clarifications or more information from the user than providing an answer based on assumptions. Relevant means all parts of the response closely connect or are appropriate to what is being asked. Concise means the response is clear and not verbose or excessive.\n\nThen consider the creativity and novelty of the assistant's answers when needed. Finally, identify any missing important information in the assistants' answers that would be beneficial to include when responding to the user prompt.\n\nAfter providing your explanation, you must output only one of the following choices as your final verdict with a label:\n\n1. Assistant A is significantly better: [[A>>B]]\n2. Assistant A is slightly better: [[A>B]]\n3. Tie, relatively the same: [[A=B]]\n4. Assistant B is slightly better: [[B>A]]\n5. Assistant B is significantly better: [[B>>A]]\n\nExample output: \"My final verdict is tie: [[A=B]]\"."

# config/arena-hard-v0.1.yaml
PROMPT_TEMPLATE = "<|User Prompt|>\n{QUESTION}\n\n<|The Start of Assistant A's Answer|>\n{ANSWER_A}\n<|The End of Assistant A's Answer|>\n\n<|The Start of Assistant B's Answer|>\n{ANSWER_B}\n<|The End of Assistant B's Answer|>"
REGEX_PATTERNS = (r"\[\[([AB<>=]+)\]\]", r"\[([AB<>=]+)\]")
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 4096

# show_result.py::load_judgments(weight=3)
WEIGHT = 3
LABEL_TO_SCORE: Mapping[str, tuple[float, ...]] = {
    "A>B": (1,),
    "A>>B": (1,) * WEIGHT,
    "A=B": (0.5,),
    "A<<B": (0,) * WEIGHT,
    "A<B": (0,),
    "B>A": (0,),
    "B>>A": (0,) * WEIGHT,
    "B=A": (0.5,),
    "B<<A": (1,) * WEIGHT,
    "B<A": (1,),
}
_COMPILED = tuple(re.compile(p) for p in REGEX_PATTERNS)


def get_score(judgment: str) -> str | None:
    """`gen_judgment.py::get_score`: the last verdict label of the upper-cased reply, or None."""
    for pattern in _COMPILED:
        matches = [m for m in pattern.findall(judgment.upper()) if m != ""]
        if len(set(matches)) > 0:
            return matches[-1].strip("\n")
    return None


def judge_messages(question: str, answer_a: str, answer_b: str) -> list[dict[str, str]]:
    """`gen_judgment.py::pairwise_judgment` messages for one game."""
    user = PROMPT_TEMPLATE.format(QUESTION=question, ANSWER_A=answer_a, ANSWER_B=answer_b)
    return [{"role": "system", "content": OG_ARENA_HARD_PROMPT}, {"role": "user", "content": user}]


def battles(game1_label: str, game2_label: str) -> list[float]:
    """`show_result.py::load_judgments` battles for one question, from the candidate's point of view.

    Game 1 has the baseline as Assistant A, game 2 the candidate. A label `label_to_score` does not know
    (e.g. `[[A]]`) makes upstream's `show_result.py` raise KeyError; here it leaves the case unmeasured.
    """
    for label in (game1_label, game2_label):
        if label not in LABEL_TO_SCORE:
            raise ScoringError(f"arena_hard: judge verdict [[{label}]] is not one of upstream's labels (show_result.py would raise KeyError)")
    return list(LABEL_TO_SCORE[game2_label]) + [1 - s for s in LABEL_TO_SCORE[game1_label]]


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
    questions = declarative.read_records(raw, "question.jsonl", fmt="jsonl")
    baselines = declarative.read_records(raw, "gpt-4-0314.jsonl", fmt="jsonl")
    by_uid = {str(row["uid"]): row for row in baselines if row.get("uid")}

    seen_ids: set[str] = set()
    for idx, qrow in enumerate(questions):
        uid = str(qrow.get("uid") or "").strip()
        prompt = qrow.get("prompt")
        if not uid or not isinstance(prompt, str) or not prompt.strip() or uid not in by_uid:
            continue
        brow = by_uid[uid]
        # gen_judgment.py::pairwise_judgment reads the baseline answer as messages[-1]["content"]["answer"].
        baseline_answer = brow["messages"][-1]["content"]["answer"]
        if not isinstance(baseline_answer, str):
            continue
        base_id = f"arena-hard-{uid}"
        cid = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
        seen_ids.add(cid)
        cluster = str(qrow.get("cluster") or "").strip()
        category = str(qrow.get("category") or "arena-hard-v0.1").strip()
        group_anchor = " ".join(cluster.lower().split()) if cluster else " ".join(prompt.lower().split())
        group = "cluster-" + hashlib.blake2b(group_anchor.encode("utf-8"), digest_size=8).hexdigest()
        aux_payload: dict[str, Any] = {"baseline_model": str(brow.get("model") or BASELINE_MODEL)}
        if brow.get("ans_id"):
            aux_payload["baseline_ans_id"] = str(brow["ans_id"]).strip()
        yield declarative.QAItem(
            id=cid,
            # Verbatim: upstream sends question["prompt"] unmodified to both the answering model and the judge.
            prompt=prompt,
            answer={"reference": baseline_answer, "baseline_model": str(brow.get("model") or BASELINE_MODEL)},
            group=group,
            data={"cluster": cluster, "category": category} if cluster else {"category": category},
            aux=aux_payload,
        )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Judge both games of one question with upstream's prompt and turn the verdicts into battles."""
    question = str(case.payload["prompt"])
    baseline = str(answer["reference"])
    # Upstream judges whatever text the model returned, an empty answer included; a trial that produced
    # no output (declined, invalid, unsupported) is judged as an empty answer.
    candidate = _response_text(output)
    judge = roles.judge_for_role("judge")
    labels = [
        # Upstream calls the judge once per game; `sample` keeps the two games separate draws even when
        # the candidate repeats the baseline and both games render the same prompt.
        get_score(judge.ask(judge_messages(question, a, b), temperature=JUDGE_TEMPERATURE, max_tokens=JUDGE_MAX_TOKENS, sample=game).text)
        for game, (a, b) in enumerate(((baseline, candidate), (candidate, baseline)))
    ]
    if labels[0] is None or labels[1] is None:
        # show_result.py::load_judgments drops a question whose either game has a null score.
        raise ScoringError("arena_hard: judge reply carries no [[verdict]] label; upstream drops the question")
    points = battles(labels[0], labels[1])
    return {
        "win_rate": sum(points) / len(points),
        "battle_points": float(sum(points)),
        "battles": float(len(points)),
    }


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`show_result.py::print_leaderboard`: the mean battle score over all battles of the judged questions."""
    rows = [records[case.id].metrics for case in cases]
    total = sum(row["battles"] for row in rows)
    if not total:
        return {}
    return {"scores": sum(row["battle_points"] for row in rows) / total}


def conformance_reply(request: ModelRequest) -> str:
    """Offline `verify` judge answering in upstream's format: the longer answer is much better, equal answers tie.

    The judge cannot tell the candidate from the baseline, so the gold arm (which repeats the baseline) ties at 0.5
    and the empty floor arm loses both games.
    """
    content = str(request.messages[-1]["content"])
    a = content.split("<|The Start of Assistant A's Answer|>\n", 1)[1].split("\n<|The End of Assistant A's Answer|>", 1)[0]
    b = content.split("<|The Start of Assistant B's Answer|>\n", 1)[1].split("\n<|The End of Assistant B's Answer|>", 1)[0]
    verdict = "A=B" if a.strip() == b.strip() else ("A>>B" if len(a.strip()) > len(b.strip()) else "B>>A")
    return f"My final verdict is: [[{verdict}]]"


SCORER_NOTE = (
    "arena_hard: headline is the summary value `scores` (upstream show_result.py `scores`, printed x100 as "
    "'Scores (%)'): the pooled mean battle score against gpt-4-0314; the per-case `win_rate` is one question's mean. "
    "Departures: upstream reports the mean of 100 unseeded bootstrap resamples (a noisy estimate of this pooled mean) "
    "and also offers a style-controlled score (`-f markdown length`, needs per-answer markdown metadata and torch), "
    "which is not computed; upstream generates answers at temperature 0 with max_tokens 4096 (gen_answer config), "
    "which the solver interface cannot impose; a trial with no output is judged as an empty answer, where upstream "
    "skips a question whose answer generation failed; a verdict label outside upstream's table (which crashes "
    "show_result.py) and an unparseable reply (which upstream drops) leave the case unmeasured."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "arena_hard",
        read,
        grader=grade,
        metric="win_rate",
        area="Expression and craft",
        mission="Provide an accurate, thorough, well-structured, and genuinely helpful response to the user's request.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.5,
        summary=summary,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        scale=score.Scale(floor=0.0, ceiling=1.0, domain=(0.0, 1.0), exact_ceiling=False),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo="lmarena/arena-hard-auto",
            commit=COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="gen_judgment.py::judgment",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_reply},
)

__all__ = [
    "BASELINE_MODEL",
    "BENCHMARK",
    "COMMIT",
    "LABEL_TO_SCORE",
    "OFFICIAL_JUDGE",
    "OG_ARENA_HARD_PROMPT",
    "PROMPT_TEMPLATE",
    "SOURCES",
    "battles",
    "conformance_reply",
    "get_score",
    "grade",
    "judge_messages",
    "read",
    "summary",
]
