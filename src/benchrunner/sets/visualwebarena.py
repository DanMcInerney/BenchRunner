"""VisualWebArena (`web-arena-x/visualwebarena`): 910 visually grounded web tasks across Classifieds, Reddit, Shopping.

Upstream of record:
- Code & dataset: `web-arena-x/visualwebarena` @ `89f5af29305c3d1e9f97ce4421462060a70c9a03` (MIT license).
- Evaluator: `evaluation_harness/evaluators.py::evaluator_router` (`URLExactEvaluator`, `StringEvaluator`,
  `NumericEvaluator`, `HTMLContentExactEvaluator`, `PageImageEvaluator`, combined via `EvaluatorComb`).
- Judge models cited upstream: `gpt-4-1106-preview` (`llm_fuzzy_match` on 3 `program_html` tasks, `llm_ua_match`
  on 46 unachievable tasks) and `Salesforce/blip2-flan-t5-xl` (`eval_vqa` on 22 `page_image_query` tasks).
- Headline metrics: `overall_success` (mean binary task success across the 910 tasks) plus per-suite rates
  (`suite_classifieds`, `suite_reddit`, `suite_shopping`) and per-difficulty rates (`difficulty_easy`,
  `difficulty_medium`, `difficulty_hard`).
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import episode, roles, score
from ..context import current_trial_context
from ..dataset import Case, Source
from ..envs.visualwebarena import (
    MAX_STEPS,
    OFFICIAL_JUDGE_MODEL,
    OFFICIAL_VQA_MODEL,
    SCORER_SYMBOL,
    SUITES,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    check_ready,
    evaluate_visualwebarena,
    load_tasks,
    make_env,
    required_sites,
)
from ..runner import Record
from ..sandbox import worker_env
from ..types import ModelRequest, ModelRole, ProvenanceClass, ScoringError, UpstreamPin
from ._if_checkers import NLTK_DATA_COMMIT, PUNKT_TAB

_RAW = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}"

SOURCES: tuple[Source, ...] = (
    Source(
        file="test_classifieds.raw.json",
        url=f"{_RAW}/config_files/vwa/test_classifieds.raw.json",
        sha256="5d7322cc3bef21c755abc966624530d15121ad73403f64177d2f06014dbfb14f",
    ),
    Source(
        file="test_reddit.raw.json",
        url=f"{_RAW}/config_files/vwa/test_reddit.raw.json",
        sha256="68ea7eaa11b5ec16d71cd4012243a6e956fb7abfefe091c5da6584b9189a8e34",
    ),
    Source(
        file="test_shopping.raw.json",
        url=f"{_RAW}/config_files/vwa/test_shopping.raw.json",
        sha256="beb9fc27d90406131f11442cc9518facdefc2c4845b5648f4934921aee4afa90",
    ),
    Source(
        file="000000515982.jpg",
        url=f"{_RAW}/coco_images/000000515982.jpg",
        sha256="fc2c2dd08b842a266f42c430ef39628e5e9f6638ff90fe860242a5569ec2922a",
    ),
    PUNKT_TAB,
)

SCORER_NOTE = (
    "Faithful transcription of web-arena-x/visualwebarena@89f5af29 evaluation_harness/evaluators.py::evaluator_router "
    "(MIT): URLExactEvaluator, StringEvaluator (pinned nltk punkt_tab word_tokenize), NumericEvaluator, "
    "HTMLContentExactEvaluator, and PageImageEvaluator (skimage structural_similarity SSIM + VQA), preserving "
    "upstream quirks (clean_answer skips strip(); NumericEvaluator < and > use +-1e-8 tolerance; PageImageEvaluator "
    "resets score inside its query loop; program_html fuzzy_match passes intent='NOT USED'). "
    "Departures: (1) program_html `func:` expressions run via an AST allowlist over the 14 helper functions instead "
    "of Python eval(); (2) unparseable judge replies raise ScoringError instead of AssertionError; (3) the 22 "
    "eval_vqa tasks invoke local Salesforce/blip2-flan-t5-xl when VWA_VQA_PYTHON is configured and otherwise route "
    "the verbatim `Q: <question> A:` image prompt through the bound multimodal `judge` role; (4) the 346 task input "
    "images (180 MB) are referenced by pinned GitHub commit URLs and cached on demand at episode time rather than "
    "during metadata ingest; (5) tasks are group-split 25/75 by (suite, intent_template_id) since upstream ships one "
    "test set without a train/test split."
)

_BLIP2_WORKER_SCRIPT = """
import base64, io, json, sys, torch
from PIL import Image
from transformers import Blip2ForConditionalGeneration, Blip2Processor

req = json.loads(sys.stdin.read())
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
proc = Blip2Processor.from_pretrained(req["model"])
mdl = Blip2ForConditionalGeneration.from_pretrained(req["model"], torch_dtype=dtype).to(device)
imgs = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in req["images_b64"]]
inputs = proc(images=imgs, text=req["prompts"], return_tensors="pt").to(device, dtype)
gen = mdl.generate(**inputs, max_new_tokens=32)
print(json.dumps(proc.batch_decode(gen, skip_special_tokens=True)))
"""


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    tasks = load_tasks(raw)
    for seed in sorted(tasks):
        t = tasks[seed]
        case_id = f"{t.suite}-{t.task_id:03d}"
        payload = {
            "seed": t.seed,
            "suite": t.suite,
            "task_id": t.task_id,
            "intent_template_id": t.intent_template_id,
            "sites": list(t.sites),
            "start_url": t.start_url,
            "intent": t.intent,
            "input_images": list(t.input_images),
            "require_login": t.require_login,
            "require_reset": t.require_reset,
            "overall_difficulty": t.overall_difficulty,
            "visual_difficulty": t.visual_difficulty,
            "reasoning_difficulty": t.reasoning_difficulty,
            "max_steps": MAX_STEPS,
        }
        answer = {
            "seed": t.seed,
            "suite": t.suite,
            "task_id": t.task_id,
            "sites": list(t.sites),
            "intent": t.intent,
            "overall_difficulty": t.overall_difficulty,
            "visual_difficulty": t.visual_difficulty,
            "reasoning_difficulty": t.reasoning_difficulty,
            "eval": t.eval_spec,
            "band": t.suite,
        }
        yield Case(id=case_id, payload=payload, group=f"{t.suite}-tpl-{t.intent_template_id}"), answer


def _run_vqa_via_blip2(images_b64: list[str], prompts: list[str], py_path: Path) -> list[str]:
    payload = {"model": OFFICIAL_VQA_MODEL, "images_b64": images_b64, "prompts": prompts}
    try:
        res = subprocess.run(
            [str(py_path), "-c", _BLIP2_WORKER_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=180.0,
            env=worker_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ScoringError("visualwebarena BLIP-2 VQA subprocess timed out") from exc
    if res.returncode != 0:
        raise ScoringError(f"visualwebarena BLIP-2 VQA exited {res.returncode}: {res.stderr.strip()[-300:]}")
    try:
        parsed = json.loads(res.stdout)
    except ValueError as exc:
        raise ScoringError(f"visualwebarena BLIP-2 VQA returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, list):
        raise ScoringError("visualwebarena BLIP-2 VQA must return a JSON list of answers")
    return [str(x) for x in parsed]


def grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
    """Grade one VisualWebArena episode via upstream `evaluator_router` logic."""
    if output is None:
        return {"success": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"visualwebarena expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output
    if not isinstance(answer, Mapping) or "eval" not in answer:
        raise ScoringError("visualwebarena missing answer.eval specification")
    eval_spec = answer["eval"]
    if not isinstance(eval_spec, Mapping):
        raise ScoringError("visualwebarena answer.eval must be a mapping")

    # If the episode ended without producing any browser state (e.g. blank placeholder output), score 0.0.
    if not any(
        k in upstream for k in ("stopped", "answer", "page_url", "program_html_values", "captured_images_b64")
    ):
        return {"success": 0.0}

    intent = str(answer.get("intent") or case.payload.get("intent", ""))
    ans_text = str(upstream.get("answer", ""))
    page_url = str(upstream.get("page_url", ""))
    prog_vals = upstream.get("program_html_values")
    cap_imgs = upstream.get("captured_images_b64")
    ref_imgs = upstream.get("ref_images_b64")
    env_urls = upstream.get("environment_urls") if isinstance(upstream.get("environment_urls"), Mapping) else None

    def _judge_ask(messages: list[dict[str, Any]], sample: int) -> str:
        judge = roles.judge_for_role("judge", seed=None)
        return judge.ask(messages, temperature=0.0, max_tokens=768, sample=sample).text

    vqa_sample = [1000]

    def _vqa_fn(images_b64: list[str], prompts: list[str]) -> list[str]:
        blip_override = os.environ.get("VWA_VQA_PYTHON", "").strip()
        if blip_override:
            py = Path(blip_override).expanduser()
            if not py.is_file():
                raise ScoringError(f"VWA_VQA_PYTHON does not exist: {py}")
            return _run_vqa_via_blip2(images_b64, prompts, py)
        judge = roles.judge_for_role("judge", seed=None)
        out: list[str] = []
        for b64, prompt in zip(images_b64, prompts, strict=True):
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ]
            vqa_sample[0] += 1
            out.append(judge.ask(msgs, temperature=0.0, max_tokens=32, sample=vqa_sample[0]).text)
        return out

    sc = evaluate_visualwebarena(
        eval_spec,
        intent=intent,
        answer=ans_text,
        page_url=page_url,
        program_html_values=prog_vals,
        captured_images_b64=cap_imgs,
        ref_images_b64=ref_imgs,
        judge_ask=_judge_ask,
        vqa_fn=_vqa_fn,
        site_urls=env_urls,
    )
    return {"success": float(sc)}


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream headline metric (`overall_success`) plus per-suite and per-difficulty breakdowns."""
    scored: list[tuple[Case, float]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "success" not in rec.metrics:
            continue
        scored.append((case, float(rec.metrics["success"])))
    if not scored:
        return {}
    out: dict[str, float] = {"overall_success": fmean(v for _, v in scored)}
    for suite in SUITES:
        vals = [v for c, v in scored if (c.payload.get("suite") or (answers.get(c.id) or {}).get("suite")) == suite]
        if vals:
            out[f"suite_{suite}"] = fmean(vals)
    for diff in ("easy", "medium", "hard"):
        vals = [
            v
            for c, v in scored
            if (c.payload.get("overall_difficulty") or (answers.get(c.id) or {}).get("overall_difficulty")) == diff
        ]
        if vals:
            out[f"difficulty_{diff}"] = fmean(vals)
    return out


def _conformance_judge_reply(req: ModelRequest) -> str:
    content = req.messages[-1].get("content", "") if req.messages else ""
    text = content if isinstance(content, str) else " ".join(
        str(p.get("text", "")) for p in content if isinstance(p, Mapping)
    )
    if "actual unachievable reason:" in text:
        return "different"
    if "student answer:" in text:
        return "incorrect"
    return "no"


def _make_env():
    ctx = current_trial_context()
    raw_dir = (ctx.data_dir / "visualwebarena" / "raw") if (ctx is not None and ctx.data_dir is not None) else None
    return make_env(lease=ctx.lease if ctx is not None else None, raw_dir=raw_dir)


_EPISODE = episode.episode_benchmark(
    "visualwebarena",
    area="Software and digital systems",
    make_env=_make_env,
    mission=(
        "Complete visually grounded multi-step web tasks across live VisualWebArena environments "
        "(Classifieds, Reddit/Postmill, OneStopShop, Wikipedia) using screenshots, task input images, "
        "and browser actions."
    ),
    dev=(0,),
    heldout=(1000,),
    max_ticks=MAX_STEPS,
    question=(
        "Which browser action (goto/click/click_xy/fill/press/select_option/upload_file/scroll/go_back/stop) "
        "advances the visual web task?"
    ),
    metric="success",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
    licence="MIT",
    summary=summary,
    sources=SOURCES,
    roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE_MODEL),),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.USER_JUDGE,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=UPSTREAM_COMMIT,
        official_judge=OFFICIAL_JUDGE_MODEL,
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

def _resource_keys(case: Case) -> tuple[str, ...]:
    return required_sites(case.payload.get("sites") or (), str(case.payload.get("start_url") or ""))


BENCHMARK = replace(
    _EPISODE,
    read=read,
    grade=grade,
    make_env=_make_env,
    heldout=0.75,
    max_parallel=1,
    execution_mode="inproc",
    resource_keys=_resource_keys,
    env_passthrough=("VWA_SITE_URLS", "VWA_VQA_PYTHON", "PLAYWRIGHT_BROWSERS_PATH", "HOME"),
    conformance_replies={"judge": _conformance_judge_reply},
    grading_revision=f"{UPSTREAM_COMMIT}:punkt_tab@{NLTK_DATA_COMMIT}",
)

__all__ = ["BENCHMARK", "SOURCES", "check_ready", "grade", "read", "summary"]
