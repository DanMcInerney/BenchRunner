"""WebArena-Verified (`ServiceNow/webarena-verified`): 812 verified browser-agent tasks across 6 live web apps.

Upstream of record:
- Code & dataset: `ServiceNow/webarena-verified` @ `6473f72db5dcefc97b5725b59e734504edc28a21` (v1.2.3, Apache-2.0).
- Evaluator: `webarena_verified/api/internal/evaluator.py::WebArenaVerifiedEvaluator.evaluate_task`
  (`AgentResponseEvaluator` + `NetworkEventEvaluator`, 100% deterministic, zero LLM judge).
- Headline metrics (`EvalResultsSummary`): `overall_success` (fraction of tasks with `status == "success"`),
  `hard_success` (258-task official hard subset), and per-site success rates (`site_*`).

Setup (on an x86_64 host with Docker + Playwright):
    benchrunner ingest webarena_verified --fetch
    python -m benchrunner.sets.webarena_verified setup
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import episode, score
from ..context import current_trial_context
from ..dataset import Case, Source
from ..envs.webarena_verified import (
    MAX_STEPS,
    SCORER_SYMBOL,
    SITES,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    UPSTREAM_VERSION,
    check_ready,
    ensure_harness,
    interpret_result,
    load_tasks,
    make_env,
    required_sites,
    run_evaluator,
)
from ..runner import Record
from ..types import ProvenanceClass, ScoringError, UpstreamPin

_RAW = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}"

SOURCES: tuple[Source, ...] = (
    Source(
        file="webarena-verified.json",
        url=f"{_RAW}/assets/dataset/webarena-verified.json",
        sha256="d65275660814663375028e9017e1f929e3c38321041b125795e2713b52243d30",
    ),
    Source(
        file="webarena-verified-hard.json",
        url=f"{_RAW}/assets/dataset/subsets/webarena-verified-hard.json",
        sha256="3b0a4df231bb5a0c642215e521c3fa97701a384f52a734dc2db8f617ad0591a7",
    ),
)

SCORER_NOTE = (
    "Graded verbatim by upstream ServiceNow/webarena-verified==1.2.3 (WebArenaVerifiedEvaluator.evaluate_task: "
    "AgentResponseEvaluator + NetworkEventEvaluator, zero LLM judge) invoked in an isolated pinned venv. "
    "5 of 6 am1n3e/webarena-verified-* site containers are linux/amd64 only; hosts unable to execute linux/amd64 "
    "containers are refused at check_ready unless WEBARENA_SITE_URLS points to remote/pre-running sites. "
    "Departures: (1) upstream EvalStatus.ERROR caused by infrastructure/missing trace or config raises ScoringError "
    "instead of 0.0 (hostile malformed agent JSON recursion errors remain 0.0); (2) tasks are group-split 25/75 "
    "by intent_template_id because upstream publishes one evaluation set without a train/test split; "
    "(3) browser episodes record runner-owned Playwright HAR traces under a 30-step cap."
)


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    tasks = load_tasks(raw)
    for tid in sorted(tasks):
        t = tasks[tid]
        case_id = f"task-{tid:03d}"
        band = "hard" if t.is_hard else "standard"
        payload = {
            "seed": tid,
            "task_id": tid,
            "intent_template_id": t.intent_template_id,
            "sites": list(t.sites),
            "start_urls": list(t.start_urls),
            "intent": t.intent,
            "is_hard": t.is_hard,
            "max_steps": MAX_STEPS,
        }
        answer = {
            "task_id": tid,
            "sites": list(t.sites),
            "is_hard": t.is_hard,
            "evaluators": list(t.evaluators),
            "band": band,
        }
        yield Case(id=case_id, payload=payload, group=f"tpl-{t.intent_template_id}"), answer


def grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
    """Grade one WebArena-Verified episode via unmodified upstream `webarena-verified==1.2.3`."""
    if output is None:
        return {"success": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"webarena_verified expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output

    # Allow replaying a pre-computed upstream TaskEvalResult dict directly (used by golden-vector tests).
    if isinstance(upstream.get("upstream_result"), Mapping):
        return interpret_result(upstream["upstream_result"])

    if not upstream.get("submitted"):
        return {"success": 0.0}

    trace = upstream.get("network_trace")
    if not isinstance(trace, list) or not trace:
        raise ScoringError("webarena_verified episode produced no HAR network trace; cannot evaluate faithfully")

    tid = int(answer["task_id"]) if isinstance(answer, Mapping) and "task_id" in answer else int(case.payload["task_id"])
    env_urls = upstream.get("environment_urls") if isinstance(upstream.get("environment_urls"), Mapping) else None
    result = run_evaluator(
        tid,
        upstream.get("agent_response"),
        trace,
        environment_urls=env_urls,
    )
    return interpret_result(result)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream `EvalResultsSummary`: overall success rate, hard-subset rate, and per-site rates."""
    scored: list[tuple[Case, float]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "success" not in rec.metrics:
            continue
        scored.append((case, float(rec.metrics["success"])))
    if not scored:
        return {}
    out: dict[str, float] = {"overall_success": fmean(v for _, v in scored)}
    hard_vals = [v for c, v in scored if bool(c.payload.get("is_hard") or (answers.get(c.id) or {}).get("is_hard"))]
    if hard_vals:
        out["hard_success"] = fmean(hard_vals)
    for site in SITES:
        vals = [v for c, v in scored if site in (c.payload.get("sites") or ())]
        if vals:
            out[f"site_{site}"] = fmean(vals)
    return out


def _make_env():
    ctx = current_trial_context()
    raw_dir = (ctx.data_dir / "webarena_verified" / "raw") if (ctx is not None and ctx.data_dir is not None) else None
    return make_env(lease=ctx.lease if ctx is not None else None, raw_dir=raw_dir)


_EPISODE = episode.episode_benchmark(
    "webarena_verified",
    area="Software and digital systems",
    make_env=_make_env,
    mission=(
        "Complete real multi-step browser tasks across 6 live web applications "
        "(OneStopShop, Magento Admin, GitLab, Postmill/Reddit, OpenStreetMap, Wikipedia) "
        "and submit a structured FinalAgentResponse JSON verified against both output and HAR network trace."
    ),
    dev=(0,),
    heldout=(1,),
    max_ticks=MAX_STEPS,
    question="Which browser tool action (goto/click/fill/press/select_option/scroll/go_back/submit) completes the web task?",
    metric="success",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0, pass_value=1.0),
    licence="Apache-2.0",
    summary=summary,
    sources=SOURCES,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_CALLED,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=UPSTREAM_COMMIT,
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

def _resource_keys(case: Case) -> tuple[str, ...]:
    return required_sites(case.payload.get("sites") or (), case.payload.get("start_urls") or ())


BENCHMARK = replace(
    _EPISODE,
    read=read,
    grade=grade,
    make_env=_make_env,
    heldout=0.75,
    max_parallel=1,
    execution_mode="inproc",
    resource_keys=_resource_keys,
    env_passthrough=("WEBARENA_SITE_URLS", "WEBARENA_AUTO_RESET", "PLAYWRIGHT_BROWSERS_PATH", "HOME"),
    grading_revision=f"{UPSTREAM_COMMIT}:v{UPSTREAM_VERSION}",
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Provision the pinned webarena-verified evaluator venv.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help=f"Install webarena-verified=={UPSTREAM_VERSION} into its isolated venv")
    args = parser.parse_args(argv)
    if args.cmd == "setup":
        py = ensure_harness()
        print(f"webarena-verified=={UPSTREAM_VERSION} ready at {py}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["BENCHMARK", "SOURCES", "check_ready", "grade", "read", "summary"]
