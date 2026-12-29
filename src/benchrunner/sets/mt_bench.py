"""MT-Bench: 80 two-turn questions in 8 categories, each turn rated 1-10 by a GPT-4 judge (FastChat `llm_judge`).

Upstream of record: `lm-sys/FastChat` @ 587d5cf, `fastchat/llm_judge` single-answer grading
(`gen_judgment.py --mode single`, `common.py::run_judge_single`, `show_result.py --mode single`), with the question
file and GPT-4 reference answers from the same commit (`data/mt_bench/question.jsonl`,
`data/mt_bench/reference_answer/gpt-4.jsonl`). The HuggingFaceH4 copy used before corrupts question 121's prompt.

- The episode shows turn 1, then reveals turn 2 (kept in `aux.jsonl`) after the first reply, as `gen_api_answer.py`
  builds the conversation.
- Two judgments per question, each one `gpt-4` call at temperature 0 with max_tokens 2048: turn 1 with `single-v1`
  (`single-math-v1` with the reference answer for math, reasoning and coding), turn 2 with `single-v1-multi-turn`
  (`single-math-v1-multi-turn` with both reference turns) over the whole conversation. The judge prompt goes in the
  system message for turn 2 and "You are a helpful assistant." for turn 1, as FastChat's `chatgpt` template sends it.
- A rating is the first `[[n]]` in the reply, else the first `[n]`, read with `ast.literal_eval`; a reply with neither
  is upstream's score -1 and is left out of every mean. `show_result.py` reports the mean of turn 1, of turn 2 and of
  all judgments pooled ("Average"), which is the summary `score`.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import dataset, declarative, roles, score
from ..benchmark import Benchmark
from ..dataset import Case, Source
from ..runner import Record
from ..types import (
    FunctionSolver,
    ModelRequest,
    ModelRole,
    Observation,
    Outcome,
    ProvenanceClass,
    ScoringError,
    Solver,
    SolveResult,
    TaskKind,
    UpstreamPin,
)

COMMIT = "587d5cfa1609a43d192cedb8441cac3c17db105d"
_DATA = f"https://raw.githubusercontent.com/lm-sys/FastChat/{COMMIT}/fastchat/llm_judge/data/mt_bench"
QUESTION_FILE = "mt_bench_question.jsonl"
REFERENCE_FILE = "mt_bench_reference_answer_gpt-4.jsonl"
SOURCES: tuple[Source, ...] = (
    Source(
        file=QUESTION_FILE,
        url=f"{_DATA}/question.jsonl",
        sha256="119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    ),
    Source(
        file=REFERENCE_FILE,
        url=f"{_DATA}/reference_answer/gpt-4.jsonl",
        sha256="f957a5bc977badb66885ec970e6cd08527845780313f0995764260e5777b9b3f",
    ),
)

OFFICIAL_JUDGE = "gpt-4"
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 2048
# common.py: categories judged against the judge model's reference answers.
NEED_REF_CATS = ("math", "reasoning", "coding", "arena-hard-200")

# data/judge_prompts.jsonl: name -> (system_prompt, prompt_template), verbatim.
JUDGE_PROMPTS: dict[str, tuple[str, str]] = {
    'single-v1': (
        (
            'You are a helpful assistant.'
        ),
        (
            '[Instruction]\n'
            'Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".\n'
            '\n'
            '[Question]\n'
            '{question}\n'
            '\n'
            "[The Start of Assistant's Answer]\n"
            '{answer}\n'
            "[The End of Assistant's Answer]"
        ),
    ),
    'single-math-v1': (
        (
            'You are a helpful assistant.'
        ),
        (
            '[Instruction]\n'
            'Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider correctness and helpfulness. You will be given a reference answer and the assistant\'s answer. Begin your evaluation by comparing the assistant\'s answer with the reference answer. Identify and correct any mistakes. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".\n'
            '\n'
            '[Question]\n'
            '{question}\n'
            '\n'
            '[The Start of Reference Answer]\n'
            '{ref_answer_1}\n'
            '[The End of Reference Answer]\n'
            '\n'
            "[The Start of Assistant's Answer]\n"
            '{answer}\n'
            "[The End of Assistant's Answer]"
        ),
    ),
    'single-v1-multi-turn': (
        (
            'Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. You evaluation should focus on the assistant\'s answer to the second user question. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".\n'
            '\n'
        ),
        (
            "<|The Start of Assistant A's Conversation with User|>\n"
            '\n'
            '### User:\n'
            '{question_1}\n'
            '\n'
            '### Assistant A:\n'
            '{answer_1}\n'
            '\n'
            '### User:\n'
            '{question_2}\n'
            '\n'
            '### Assistant A:\n'
            '{answer_2}\n'
            '\n'
            "<|The End of Assistant A's Conversation with User|>"
        ),
    ),
    'single-math-v1-multi-turn': (
        (
            'Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question. Your evaluation should consider correctness and helpfulness. You will be given a reference answer and the assistant\'s answer. You evaluation should focus on the assistant\'s answer to the second question. Begin your evaluation by comparing the assistant\'s answer with the reference answer. Identify and correct any mistakes. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".\n'
            '\n'
        ),
        (
            '<|The Start of Reference Answer|>\n'
            '\n'
            '### User:\n'
            '{question_1}\n'
            '\n'
            '### Reference answer:\n'
            '{ref_answer_1}\n'
            '\n'
            '### User:\n'
            '{question_2}\n'
            '\n'
            '### Reference answer:\n'
            '{ref_answer_2}\n'
            '\n'
            '<|The End of Reference Answer|>\n'
            '\n'
            '\n'
            "<|The Start of Assistant A's Conversation with User|>\n"
            '\n'
            '### User:\n'
            '{question_1}\n'
            '\n'
            '### Assistant A:\n'
            '{answer_1}\n'
            '\n'
            '### User:\n'
            '{question_2}\n'
            '\n'
            '### Assistant A:\n'
            '{answer_2}\n'
            '\n'
            "<|The End of Assistant A's Conversation with User|>"
        ),
    ),
}


# common.py: `one_score_pattern` and `one_score_pattern_backup`.
ONE_SCORE_PATTERN = re.compile(r"\[\[(\d+\.?\d*)\]\]")
ONE_SCORE_PATTERN_BACKUP = re.compile(r"\[(\d+\.?\d*)\]")


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    references = {
        int(row["question_id"]): list(row["choices"][0]["turns"])
        for row in declarative.read_records(raw, REFERENCE_FILE, fmt="jsonl")
    }
    for row in declarative.read_records(raw, QUESTION_FILE, fmt="jsonl"):
        qid = int(row["question_id"])
        category = str(row["category"])
        turns = [str(t) for t in row["turns"]]
        if len(turns) != 2:
            raise ValueError(f"mt_bench question {qid} has {len(turns)} turns; the pinned file has two per question")
        # gen_judgment.py `check_data`: a question in a reference category must have a reference answer.
        reference = references[qid] if category in NEED_REF_CATS else None
        cid = f"mt-bench-{qid:03d}"
        case = Case(
            id=cid,
            payload={"seed": qid, "question_id": qid, "category": category},
            group=cid,
            aux={"turns": turns, "category": category},
        )
        yield case, {"seed": qid, "question_id": qid, "category": category, "band": category, "turns": turns, "reference": reference}


class MTBenchEnv:
    """Picklable 2-turn scripted-follow-up `Env` for MT-Bench running in-process or across `SimPool` workers."""

    def __init__(
        self,
        *,
        benchmark_name: str = "mt_bench",
        prompts: Mapping[int, tuple[str, str, str]] | None = None,
    ) -> None:
        self.benchmark_name = benchmark_name
        self._explicit_prompts: dict[int, tuple[str, str, str]] | None = dict(prompts) if prompts is not None else None
        self._cached_root: Path | None = None
        self._cached_prompts: dict[int, tuple[str, str, str]] | None = None

        self._seed: int = 0
        self._turns: tuple[str, str] = ("", "")
        self._category: str = ""
        self._tick: int = 0
        self._done: bool = False
        self._transcript: list[dict[str, Any]] = []

    def _load_prompts(self) -> dict[int, tuple[str, str, str]]:
        if self._explicit_prompts is not None:
            return self._explicit_prompts
        bench_dir = (dataset.default_data_dir() / self.benchmark_name).resolve()
        if self._cached_root == bench_dir and self._cached_prompts is not None:
            return self._cached_prompts
        items = dataset.cases(bench_dir, split=None)
        aux_map = dataset.aux(bench_dir)
        loaded: dict[int, tuple[str, str, str]] = {}
        for case in items:
            seed = int(case.payload["seed"])
            priv = aux_map.get(case.id, {})
            turns = priv.get("turns")
            if isinstance(turns, list | tuple) and len(turns) >= 2:
                category = str(priv.get("category") or case.payload.get("category") or "general")
                loaded[seed] = (str(turns[0]), str(turns[1]), category)
        self._cached_root = bench_dir
        self._cached_prompts = loaded
        return loaded

    def reset(self, seed: int) -> Observation:
        prompts = self._load_prompts()
        seed_int = int(seed)
        if seed_int not in prompts:
            raise KeyError(f"unknown MT-Bench question_id/seed {seed_int} for benchmark {self.benchmark_name!r}")
        turn1, turn2, category = prompts[seed_int]
        self._seed = seed_int
        self._turns = (turn1, turn2)
        self._category = category
        self._tick = 0
        self._done = False
        self._transcript = [{"speaker": "user", "text": turn1, "turn": 1, "tick": 0}]
        return Observation(
            text=turn1,
            open_action=True,
            question="Provide your Turn 1 response to the user prompt.",
            data={
                "seed": seed_int,
                "question_id": seed_int,
                "category": category,
                "turn": 1,
                "total_turns": 2,
                "transcript": [dict(t) for t in self._transcript],
            },
            progress=0.0,
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if not self._transcript:
            raise RuntimeError("MTBenchEnv.step() called before reset()")
        if self._done:
            raise ValueError("MT-Bench 2-turn dialogue episode is already finished")

        reply = str(choice)
        turn_num = self._tick + 1
        self._transcript.append({"speaker": "assistant", "text": reply, "turn": turn_num, "tick": self._tick})
        self._tick += 1

        if self._tick == 1:
            turn2 = self._turns[1]
            self._transcript.append({"speaker": "user", "text": turn2, "turn": 2, "tick": 1})
            obs = Observation(
                text=turn2,
                open_action=True,
                question="Provide your Turn 2 follow-up response, building on the prior conversation.",
                data={
                    "seed": self._seed,
                    "question_id": self._seed,
                    "category": self._category,
                    "turn": 2,
                    "total_turns": 2,
                    "transcript": [dict(t) for t in self._transcript],
                },
                progress=0.5,
            )
            return obs, Outcome(done=False, success=None, reward=None, progress=0.5, note="turn 1 recorded; follow-up turn 2 issued")

        self._done = True
        obs = Observation(
            text="Dialogue complete (2/2 turns recorded).",
            open_action=False,
            question="",
            data={
                "seed": self._seed,
                "question_id": self._seed,
                "category": self._category,
                "turn": 2,
                "total_turns": 2,
                "transcript": [dict(t) for t in self._transcript],
            },
            progress=1.0,
        )
        return obs, Outcome(done=True, success=None, reward=None, progress=1.0, note="completed 2-turn dialogue")

    def metrics(self) -> dict[str, Any]:
        return {
            "transcript": [dict(t) for t in self._transcript],
            "turns_completed": self._tick,
            "question_id": self._seed,
            "category": self._category,
        }


def _extract_assistant_replies(output: Mapping[str, Any] | None) -> tuple[list[str], list[dict[str, Any]]]:
    if not isinstance(output, Mapping):
        return [], []
    transcript = declarative.dialogue_transcript(output)
    replies = [str(turn.get("text", "")) for turn in transcript if turn.get("speaker") in ("assistant", "agent")]
    if not replies:
        trace = output.get("trace")
        if isinstance(trace, list):
            replies = [str(step.get("choice", "")) for step in trace if isinstance(step, Mapping)]
    return replies, transcript



def assistant_answers(output: Mapping[str, Any] | None) -> tuple[str, str]:
    """The two assistant replies as recorded; a missing reply is judged as an empty answer."""
    replies, _ = _extract_assistant_replies(output)
    return (replies[0] if replies else "", replies[1] if len(replies) > 1 else "")


def judge_messages(turn: int, turns: Sequence[str], answers: Sequence[str], reference: Sequence[str] | None) -> list[dict[str, str]]:
    """`run_judge_single` prompt for one turn, as FastChat's `chatgpt` conversation sends it to the judge."""
    name = ("single-math-v1" if reference is not None else "single-v1") + ("-multi-turn" if turn == 2 else "")
    system_prompt, template = JUDGE_PROMPTS[name]
    kwargs: dict[str, str] = {}
    if reference is not None:
        kwargs["ref_answer_1"] = reference[0]
        if turn == 2:
            kwargs["ref_answer_2"] = reference[1]
    if turn == 2:
        user_prompt = template.format(question_1=turns[0], question_2=turns[1], answer_1=answers[0], answer_2=answers[1], **kwargs)
    else:
        user_prompt = template.format(question=turns[0], answer=answers[0], **kwargs)
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def parse_rating(judgment: str) -> float | None:
    """`run_judge_single`'s rating; None where upstream records -1 (no rating found), which every mean skips."""
    match = ONE_SCORE_PATTERN.search(judgment) or ONE_SCORE_PATTERN_BACKUP.search(judgment)
    if match is None:
        return None
    try:
        rating = float(ast.literal_eval(match.groups()[0]))
    except (SyntaxError, ValueError, OverflowError) as exc:  # e.g. "[[07]]": upstream's gen_judgment.py run crashes
        raise ScoringError(f"mt_bench: judge rating {match.group(0)!r} crashes upstream's parse: {type(exc).__name__}") from exc
    if not math.isfinite(rating):
        raise ScoringError(f"mt_bench: judge rating {match.group(0)!r} is not a finite number")
    return rating


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Judge both turns as `gen_judgment.py --mode single` does; a case with no rating at all is unmeasured."""
    answers = assistant_answers(output)
    judge = roles.judge_for_role("judge")
    ratings: list[float | None] = []
    for turn in (1, 2):
        messages = judge_messages(turn, answer["turns"], answers, answer.get("reference"))
        reply = judge.ask(messages, temperature=JUDGE_TEMPERATURE, max_tokens=JUDGE_MAX_TOKENS)
        ratings.append(parse_rating(reply.text))
    valid = [r for r in ratings if r is not None]
    if not valid:
        raise ScoringError(f"mt_bench: no rating in either judgment for {case.id} (upstream drops both as score -1)")
    metrics = {"score": sum(valid) / len(valid), "rating_sum": sum(valid), "ratings": float(len(valid))}
    metrics.update({f"turn_{turn}": r for turn, r in enumerate(ratings, start=1) if r is not None})
    return metrics


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`show_result.py --mode single`: mean rating of turn 1, of turn 2, and of all judgments pooled (`score`)."""
    graded = [m for c in cases if isinstance(m := getattr(records.get(c.id), "metrics", None), Mapping) and m.get("ratings")]
    if not graded:
        return {}
    out = {"score": sum(m["rating_sum"] for m in graded) / sum(m["ratings"] for m in graded)}
    for key in ("turn_1", "turn_2"):
        values = [m[key] for m in graded if key in m]
        if values:
            out[key] = sum(values) / len(values)
    return out


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling-check solver answering both turns (with the reference answers where the category has them)."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        seed = int(case.payload["seed"])
        refs = answers.get(case.id, {}).get("reference") or ("", "")
        obs0 = env.reset(seed)
        obs1, out1 = env.step(refs[0] or f"Comprehensive Turn 1 response addressing: {obs0.text[:160]}")
        if not out1.done and obs1.has_actions:
            env.step(refs[1] or f"Comprehensive Turn 2 follow-up addressing: {obs1.text[:160]}")
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


def conformance_reply(request: ModelRequest) -> str:
    """Offline `verify` judge answering in upstream's format: [[10]] for a non-empty answer, [[1]] for an empty one."""
    content = str(request.messages[-1]["content"])
    if "[The Start of Assistant's Answer]\n" in content:  # turn 1
        answer = content.split("[The Start of Assistant's Answer]\n", 1)[1].split("\n[The End of Assistant's Answer]", 1)[0]
    else:  # turn 2: the last assistant reply of the conversation
        answer = content.rsplit("### Assistant A:\n", 1)[1].split("\n\n<|The End of Assistant A's Conversation with User|>", 1)[0]
    return "Rating: [[10]]" if answer.strip() else "Rating: [[1]]"


SCORER_NOTE = (
    "mt_bench: headline is the summary value `score`, show_result.py's single-mode 'Average': the mean of every turn-1 "
    "and turn-2 rating with score != -1, pooled; `turn_1` and `turn_2` are its per-turn means, and the per-case `score` "
    "is one question's mean. Departures: upstream answers at a per-category temperature (`temperature_config`: "
    "writing/roleplay 0.7, stem/humanities 0.1, others 0.0) with max_tokens 1024, which the solver interface cannot "
    "impose; a trial with fewer than two replies is judged with an empty answer for the missing turn, where upstream "
    "always has both; a judge call that fails is unmeasured for the whole case, where upstream retries 16 times and "
    "then drops only that judgment ($ERROR$, score -1); a rating that crashes upstream's `ast.literal_eval` (such as "
    "[[07]]) or overflows a float, which aborts upstream's whole run, leaves the case unmeasured."
)

BENCHMARK = Benchmark(
    name="mt_bench",
    kind=TaskKind.EPISODE,
    area="Expression and craft",
    read=read,
    grade=grade,
    metric="score",
    make_env=MTBenchEnv,
    mission=(
        "Engage in a 2-turn multi-turn chat conversation across writing, roleplay, reasoning, math, "
        "coding, extraction, STEM, or humanities. Answer Turn 1 thoroughly, then follow Turn 2's "
        "scripted follow-up instruction accurately and coherently."
    ),
    question="Respond thoroughly and accurately to the user's message.",
    max_ticks=2,
    execution_mode="process",
    sources=SOURCES,
    licence="Apache-2.0",
    heldout=0.5,
    summary=summary,
    # Ratings are nominally 1-10, but upstream's regex accepts any non-negative number (0 and 11 included).
    scale=score.Scale(floor=1.0, ceiling=10.0, worst=0.0, domain=(0.0, math.inf)),
    roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
    gold_solver=_gold_solver,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.USER_JUDGE,
        repo="lm-sys/FastChat",
        commit=COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=COMMIT,
        official_judge=OFFICIAL_JUDGE,
        scorer_symbol="fastchat/llm_judge/common.py::run_judge_single",
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_reply},
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "JUDGE_MAX_TOKENS",
    "JUDGE_PROMPTS",
    "JUDGE_TEMPERATURE",
    "NEED_REF_CATS",
    "OFFICIAL_JUDGE",
    "SOURCES",
    "MTBenchEnv",
    "assistant_answers",
    "conformance_reply",
    "grade",
    "judge_messages",
    "parse_rating",
    "read",
    "summary",
]
