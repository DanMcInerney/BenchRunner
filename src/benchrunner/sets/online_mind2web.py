"""Online-Mind2Web (`OSU-NLP-Group/Online-Mind2Web`): 300 real-world live web tasks graded by WebJudge.

Upstream of record:
- Code & WebJudge evaluator: `OSU-NLP-Group/Online-Mind2Web` @ `1a8db93168d5d7870402b7f453160e1c557153c8` (MIT license).
- Dataset: 300 live web navigation tasks (81 easy, 143 medium, 76 hard) across 136+ popular websites, CC-BY-4.0
  (originally `osunlp/Online-Mind2Web`, sourced here from the ungated CC-BY-4.0 Hugging Face mirror
  `hud-evals/Online-Mind2Web` @ `223f978192e8e56b56f22c0b9f7771c3b73ae17d`, which includes the 2025-11-03 36-task
  CAPTCHA/outdated-site refresh).
- Evaluator: `src/methods/webjudge_online_mind2web.py::WebJudge_Online_Mind2Web_eval` + `src/utils.py::extract_predication`
  (3-stage multimodal LLM judge: key-point extraction, per-screenshot scoring with `score_threshold=3`, and final
  `Status: "success" | "failure"` judgment over up to 50 key screenshots + factual action history).
- Official WebJudge backbone cited upstream: `gpt-6-luna` (successor to `o4-mini` after OpenAI deprecation).
- Headline metrics: `overall_success` (mean binary task success) plus per-difficulty rates (`level_easy`,
  `level_medium`, `level_hard`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import episode, roles, score
from ..context import current_trial_context
from ..dataset import Case, Source
from ..envs.online_mind2web import (
    DATA_FILE,
    DATASET_REPO,
    DATASET_REVISION,
    JUDGE_MAX_TOKENS,
    LEVELS,
    MAX_STEPS,
    OFFICIAL_JUDGE_MODEL,
    SCORE_THRESHOLD,
    SCORER_SYMBOL,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    check_ready,
    evaluate_webjudge_online_mind2web,
    load_tasks,
    make_env,
    website_group,
)
from ..runner import Record
from ..types import ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin

SOURCES: tuple[Source, ...] = (
    Source(
        file=DATA_FILE,
        url=f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/data/train-00000-of-00001.parquet",
        sha256="a9f37dde1c9ce07a927e911dafbdf16497926a7be5581cd9a2a88312cd9a3808",
    ),
)

SCORER_NOTE = (
    "Faithful transcription of OSU-NLP-Group/Online-Mind2Web@1a8db931 "
    "src/methods/webjudge_online_mind2web.py::WebJudge_Online_Mind2Web_eval + src/utils.py::extract_predication "
    "(MIT): verbatim 3-stage WebJudge prompts (key points -> per-screenshot scoring at score_threshold=3, "
    "MAX_IMAGE=50 -> outcome judgment over factual action history without solver final-answer text), preserving "
    "upstream quirks (extract_predication splits on first 'status:' and returns 0.0 when missing; unparseable "
    "image scores default to 0). Official WebJudge model updated upstream to gpt-6-luna (previously o4-mini). "
    "Departures: (1) Stage-3 image data URIs declare image/jpeg matching the actual JPEG bytes from encode_image "
    "rather than upstream's image/png typo on line 169 so Anthropic/Gemini judges accept them; (2) dataset uses "
    "the ungated CC-BY-4.0 mirror hud-evals/Online-Mind2Web@223f9781 (all 300 tasks incl. 2025-11-03 36-task "
    "refresh; 16 subsequent 2025-11-23..2026-05-15 task refreshes sit behind osunlp/Online-Mind2Web's HF gate); "
    "(3) tasks are group-split 25/75 by website domain since upstream ships one evaluation set; (4) live public "
    "websites can drift or show bot/CAPTCHA walls over time."
)


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    tasks = load_tasks(raw)
    for seed in sorted(tasks):
        t = tasks[seed]
        payload = {
            "seed": t.seed,
            "task_id": t.task_id,
            "confirmed_task": t.confirmed_task,
            "website": t.website,
            "reference_length": t.reference_length,
            "level": t.level,
            "max_steps": MAX_STEPS,
        }
        answer = {
            "seed": t.seed,
            "task_id": t.task_id,
            "confirmed_task": t.confirmed_task,
            "website": t.website,
            "reference_length": t.reference_length,
            "level": t.level,
            "band": t.level,
        }
        yield Case(id=t.task_id, payload=payload, group=website_group(t.website)), answer


def grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
    """Grade one Online-Mind2Web episode using upstream 3-stage `WebJudge_Online_Mind2Web_eval`."""
    if output is None:
        return {"success": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"online_mind2web expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output
    if not any(k in upstream for k in ("action_history", "screenshots_b64")):
        return {"success": 0.0}

    raw_actions = upstream.get("action_history") or ()
    raw_shots = upstream.get("screenshots_b64") or ()
    if not isinstance(raw_actions, Sequence) or isinstance(raw_actions, (str, bytes)):
        raise ScoringError("online_mind2web action_history must be a sequence of strings")
    if not isinstance(raw_shots, Sequence) or isinstance(raw_shots, (str, bytes)):
        raise ScoringError("online_mind2web screenshots_b64 must be a sequence of base64 image strings")

    task_desc = str((answer.get("confirmed_task") if isinstance(answer, Mapping) else "") or case.payload.get("confirmed_task", ""))
    threshold = int(upstream.get("score_threshold", SCORE_THRESHOLD))

    judge = roles.judge_for_role("judge", seed=None)

    def _ask(messages: list[dict[str, Any]], sample: int) -> str:
        return judge.ask(messages, temperature=0.0, max_tokens=JUDGE_MAX_TOKENS, sample=sample).text

    res = evaluate_webjudge_online_mind2web(
        task=task_desc,
        action_history=[str(a) for a in raw_actions],
        screenshots_b64=[str(s) for s in raw_shots],
        judge_ask=_ask,
        score_threshold=threshold,
    )
    return {"success": float(res["success"])}


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream headline metric (`overall_success`) plus per-difficulty (`level_easy`/`medium`/`hard`) rates."""
    scored: list[tuple[Case, float]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "success" not in rec.metrics:
            continue
        scored.append((case, float(rec.metrics["success"])))
    if not scored:
        return {}
    out: dict[str, float] = {"overall_success": fmean(v for _, v in scored)}
    for level in LEVELS:
        vals = [v for c, v in scored if (c.payload.get("level") or (answers.get(c.id) or {}).get("level")) == level]
        if vals:
            out[f"level_{level}"] = fmean(vals)
    return out


def _conformance_judge_reply(req: ModelRequest) -> str:
    sys_msg = str(req.messages[0].get("content", "")) if req.messages else ""
    if "identify the key points" in sys_msg:
        return "**Key Points**:\n1. Complete the requested web navigation task"
    if "whether an image contains information" in sys_msg:
        return "1. **Reasoning**: Offline conformance snapshot.\n2. **Score**: 1"
    return 'Thoughts: Offline conformance check.\nStatus: "failure"'


def _make_env():
    ctx = current_trial_context()
    raw_dir = (ctx.data_dir / "online_mind2web" / "raw") if (ctx is not None and ctx.data_dir is not None) else None
    return make_env(lease=ctx.lease if ctx is not None else None, raw_dir=raw_dir)


_EPISODE = episode.episode_benchmark(
    "online_mind2web",
    area="Software and digital systems",
    make_env=_make_env,
    mission=(
        "Complete real-world web navigation tasks on live public websites starting from the specified "
        "website URL (never Google Search), graded by upstream 3-stage WebJudge over screenshots and "
        "factual action history."
    ),
    dev=(0,),
    heldout=(1,),
    max_ticks=MAX_STEPS,
    question="Which browser action (goto/click/click_xy/fill/press/select_option/scroll/go_back/stop) completes the live web task?",
    metric="success",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
    licence="MIT (code); CC-BY-4.0 (data)",
    summary=summary,
    sources=SOURCES,
    roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE_MODEL),),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.USER_JUDGE,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=f"{DATASET_REPO}@{DATASET_REVISION}",
        official_judge=OFFICIAL_JUDGE_MODEL,
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

def _keyed_quota(case: Case) -> str:
    return website_group(str(case.payload.get("website") or ""))


BENCHMARK = replace(
    _EPISODE,
    read=read,
    grade=grade,
    heldout=0.75,
    max_parallel=4,
    execution_mode="inproc",
    keyed_quota_fn=_keyed_quota,
    env_passthrough=("PLAYWRIGHT_BROWSERS_PATH", "HOME"),
    conformance_replies={"judge": _conformance_judge_reply},
    grading_revision=f"{UPSTREAM_COMMIT}:t{SCORE_THRESHOLD}",
)

__all__ = ["BENCHMARK", "SOURCES", "check_ready", "grade", "read", "summary"]
