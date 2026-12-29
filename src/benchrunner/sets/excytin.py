"""ExCyTIn-Bench (`microsoft/SecRL`): 1,007 multi-hop cyber threat investigation tasks over 57 Sentinel log tables.

Upstream of record:
- Code: `microsoft/SecRL` @ `a1b234f7a846133f08b7b5e1614c5c63b96f3b5c` (MIT licence).
- Data: HuggingFace `anandmudgerikar/excytin-bench` @ `8bc9ce1f97f8a6880c815dfba76d88651ddb761a` (CDLA-Permissive-2.0).
- Scorer: `secgym/evaluator.py::LLMEvaluator.checking` (`ans_check_reflection=True`, `sol_check_reflection=True`,
  `step_checking=True`, `strict_check=False`, `discount_factor=0.4`, official judge `gpt-4o`).
- Headline metrics (`experiments/run_exp.py` / `latest_experiments/*/results.txt`): `avg_reward` (mean discounted
  reward in [0, 1]) and `success_rate` (fraction with `reward == 1.0`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import episode, roles, score
from ..dataset import Case, Source
from ..envs.excytin import (
    BASE_PROMPT,
    HF_REPO,
    HF_REVISION,
    MAX_STEPS,
    OFFICIAL_JUDGE_MODEL,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    check_ready,
    evaluate_submission,
    load_questions,
    make_env,
)
from ..runner import Record
from ..types import (
    FunctionSolver,
    ModelRequest,
    ModelRole,
    ProvenanceClass,
    ScoringError,
    Solver,
    SolveResult,
    UpstreamPin,
)

_HF = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"

SOURCES: tuple[Source, ...] = (
    Source(
        file="train_incident_5.json",
        url=f"{_HF}/questions/train/incident_5_qa_incident_o1-ga_c42.json",
        sha256="9418a0322a6d6c6440ae262cdf1a786f173c31837b061377137e69aa9ff7268d",
    ),
    Source(
        file="train_incident_34.json",
        url=f"{_HF}/questions/train/incident_34_qa_incident_o1-ga_c42.json",
        sha256="658133de6e295b829793ba58a5244db9515e2ef17d44398605bf71236d88c37f",
    ),
    Source(
        file="train_incident_38.json",
        url=f"{_HF}/questions/train/incident_38_qa_incident_o1-ga_c42.json",
        sha256="32a38ed62884552afc21824ce5b605fed97a821f591188826c1f832a343fa31b",
    ),
    Source(
        file="train_incident_39.json",
        url=f"{_HF}/questions/train/incident_39_qa_incident_o1-ga_c42.json",
        sha256="51898e3bff27d9ff8efd0c5a129f65cf6eafc3ba35e09b27c5013e938f76b79b",
    ),
    Source(
        file="train_incident_55.json",
        url=f"{_HF}/questions/train/incident_55_qa_incident_o1-ga_c42.json",
        sha256="d3d22be38c226f61a5ac240a940e0c8901208766ea002b6e4f273361ce61ae80",
    ),
    Source(
        file="train_incident_134.json",
        url=f"{_HF}/questions/train/incident_134_qa_incident_o1-ga_c42.json",
        sha256="fb25bc9fca4ac7162ab9ff66e35d58a38d1dcbc5e202cfdf258cde432ac8cfaf",
    ),
    Source(
        file="train_incident_166.json",
        url=f"{_HF}/questions/train/incident_166_qa_incident_o1-ga_c42.json",
        sha256="57a4491e11e42986ad61360378ea3d1c5b0f1058426bcfb455e8959bb64b3cda",
    ),
    Source(
        file="train_incident_322.json",
        url=f"{_HF}/questions/train/incident_322_qa_incident_o1-ga_c42.json",
        sha256="af9d019b60fcad75fa00492344563c1969e39aaf80b506c77ed06a9749ad2fb2",
    ),
    Source(
        file="test_incident_5.json",
        url=f"{_HF}/questions/test/incident_5_qa_incident_o1-ga_c42.json",
        sha256="73c41962375f0bee01b8e4f4e61111e4d31e3ca41f5cd8232af3a6fd446e94ca",
    ),
    Source(
        file="test_incident_34.json",
        url=f"{_HF}/questions/test/incident_34_qa_incident_o1-ga_c42.json",
        sha256="772e1874b73a4e34ad4da4e2aa7705e11ad246059bb44003e014692f491b500e",
    ),
    Source(
        file="test_incident_38.json",
        url=f"{_HF}/questions/test/incident_38_qa_incident_o1-ga_c42.json",
        sha256="1eabc02cbf80527cd59e7cf958f899ad1165a8df4654ce14ad7c26c1adb37d9a",
    ),
    Source(
        file="test_incident_39.json",
        url=f"{_HF}/questions/test/incident_39_qa_incident_o1-ga_c42.json",
        sha256="9ca01e99f43b29f6180a79e100e863055d55de3743d03afbc567b8284c421fe9",
    ),
    Source(
        file="test_incident_55.json",
        url=f"{_HF}/questions/test/incident_55_qa_incident_o1-ga_c42.json",
        sha256="e37cb26f80acc8784c6f63086545ba3c4eada0dccf8b4dfdccf24456b59894ec",
    ),
    Source(
        file="test_incident_134.json",
        url=f"{_HF}/questions/test/incident_134_qa_incident_o1-ga_c42.json",
        sha256="a8288d5009d13057cba4cb5a36f5403a0504239a38633c8b2b469478e35d8851",
    ),
    Source(
        file="test_incident_166.json",
        url=f"{_HF}/questions/test/incident_166_qa_incident_o1-ga_c42.json",
        sha256="58a021a108e4cb5cacd84f7770d4a8fcc4cc2bdd953f61c1677068c2b43dca2b",
    ),
    Source(
        file="test_incident_322.json",
        url=f"{_HF}/questions/test/incident_322_qa_incident_o1-ga_c42.json",
        sha256="be25e1b6d535f137f74e2d0e5a3ae3a545f791ea2bda29d440df443c4f0320da",
    ),
)

SCORER_NOTE = (
    "Reproduces microsoft/SecRL secgym/evaluator.py::LLMEvaluator.checking verbatim under official published settings "
    "(layer='alert', max_steps=25, ans_check_reflection=True, sol_check_reflection=True, step_checking=True, "
    "strict_check=False, discount_factor=0.4, official judge gpt-4o). Upstream quirks preserved: sql_parser strips "
    "backticks and truncates at the first semicolon; step reward checks string 'True' and drops the final step. "
    "Departures: (1) judge scoring runs in grade() after episode completion rather than inside env._submit() so "
    "saved traces can be re-graded offline; (2) an unparseable answer-check judge reply after 10 retries raises "
    "ScoringError instead of AttributeError; (3) incident MySQL 9.0 containers run under a read-only SQL user "
    "(bench_ro) so concurrent trials cannot corrupt shared tables; (4) the 1.64 GB log archive data_anonymized.tar.gz "
    "is verified on container startup rather than during metadata-only ingest."
)


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    questions = load_questions(raw)
    for seed in sorted(questions):
        q = questions[seed]
        br_split = "dev" if q.split == "train" else "heldout"
        case_id = f"{q.incident}-{q.split}-q{q.qidx:03d}"
        group = f"{q.incident}:{q.split}:{q.start_alert}-{q.end_alert}" if q.start_alert is not None else case_id
        payload = {
            "seed": q.seed,
            "incident": q.incident,
            "question": q.full_question,
            "prompt": BASE_PROMPT,
            "layer": "alert",
            "max_steps": MAX_STEPS,
        }
        answer = {
            "incident": q.incident,
            "context": q.context,
            "question": q.question,
            "answer": q.answer,
            "solution": list(q.solution),
            "band": f"hops_{q.hops}",
        }
        yield Case(id=case_id, payload=payload, group=group, split=br_split), answer


def grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
    """Score an ExCyTIn-Bench episode via upstream's `LLMEvaluator.checking` using the bound `judge` role."""
    if output is None:
        return {"reward": 0.0, "success": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"excytin expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output
    if not upstream.get("submitted"):
        return {"reward": 0.0, "success": 0.0}
    submitted_answer = upstream.get("submitted_answer", "")
    if not isinstance(submitted_answer, str):
        submitted_answer = str(submitted_answer)

    judge = roles.judge_for_role("judge", seed=None)

    def _ask(messages: list[dict[str, str]], json_mode: bool, sample: int) -> str | None:
        kwargs: dict[str, Any] = {"temperature": 0.0, "max_tokens": 1024, "sample": sample}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return judge.ask(messages, **kwargs).text

    res = evaluate_submission(answer, submitted_answer, _ask)
    reward = float(res["reward"])
    success = float(reward == 1.0)
    return {"reward": reward, "success": success}


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream headline aggregates (`results.txt`): `avg_reward` and `success_rate`."""
    rewards: list[float] = []
    successes: list[float] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not rec.metrics or "reward" not in rec.metrics:
            continue
        r = float(rec.metrics["reward"])
        rewards.append(r)
        successes.append(float(rec.metrics.get("success", float(r == 1.0))))
    if not rewards:
        return {}
    return {
        "avg_reward": fmean(rewards),
        "success_rate": fmean(successes),
    }


def _conformance_judge_reply(req: ModelRequest) -> str:
    sys_msg = next((str(m.get("content", "")) for m in req.messages if m.get("role") == "system"), "")
    usr_msg = next((str(m.get("content", "")) for m in req.messages if m.get("role") == "user"), "")
    if "Golden Solution:" in usr_msg or "is_step_correct" in sys_msg:
        return json.dumps({"0": {"analysis": "Offline conformance check.", "is_step_correct": "False"}})
    gold_m = re.search(r"Golden Answer:\s*(.*?)\n\s*\nSubmitted Answer:\s*(.*)", usr_msg, re.S)
    matched = False
    if gold_m is not None:
        gold = gold_m.group(1).strip().casefold()
        sub = gold_m.group(2).splitlines()[0].strip().casefold()
        matched = bool(gold) and gold in sub
    verdict = "True" if matched else "False"
    return f"Analysis: Offline conformance judge.\nIs_Answer_Correct: {verdict}"


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    def _solve(case: Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        env.reset(int(case.payload["seed"]))
        ans = str(answers[case.id]["answer"])
        env.step(json.dumps({"tool": "submit", "arguments": {"answer": ans}}))
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


_EPISODE = episode.episode_benchmark(
    "excytin",
    area="Software and digital systems",
    make_env=make_env,
    mission=(
        "Investigate multi-stage enterprise security incidents across 57 Microsoft Sentinel log tables in MySQL "
        "by executing read-only SQL queries and submitting the target indicator of compromise or answer."
    ),
    dev=(0,),
    heldout=(1,),
    max_ticks=MAX_STEPS,
    question="Which SQL query (`execute[...]`) or final answer (`submit[...]`) advances this security investigation?",
    metric="reward",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
    licence="MIT (code); CDLA-Permissive-2.0 (data)",
    summary=summary,
    sources=SOURCES,
    roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE_MODEL),),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.USER_JUDGE,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=HF_REVISION,
        official_judge=OFFICIAL_JUDGE_MODEL,
        scorer_symbol="secgym/evaluator.py::LLMEvaluator.checking",
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

BENCHMARK = replace(
    _EPISODE,
    read=read,
    grade=grade,
    execution_mode="inproc",
    env_passthrough=("EXCYTIN_CONTAINER_PREFIX", "DOCKER_HOST", "DOCKER_CONFIG", "HOME"),
    gold_solver=_gold_solver,
    conformance_replies={"judge": _conformance_judge_reply},
    grading_revision=f"{UPSTREAM_COMMIT}:alert:s{MAX_STEPS}",
)

__all__ = ["BENCHMARK", "SOURCES", "check_ready", "grade", "read", "summary"]
