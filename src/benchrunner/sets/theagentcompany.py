"""TheAgentCompany (`TheAgentCompany/TheAgentCompany`): 175 real-world enterprise tasks across SDE, PM, DS, Admin, HR, and Finance.

Upstream of record:
- Code & tasks: `TheAgentCompany/TheAgentCompany` @ `98b68ef82a47690c316f42fddb05baafaab56851` (MIT).
- Scorer: `workspaces/base_image/eval.py` -> per-task `evaluator.py::grade_checkpoints` (`workspaces/base_image/scoring.py::Result`)
  aggregated by `evaluation/summarise_results.py::calculate_score` and `is_perfect_completion`.
- Official scoring formula (transcribed verbatim from `evaluation/summarise_results.py`):
    `score = (result / total) * 0.5 + (result // total) * 0.5`
    `is_perfect_completion = total > 0 and total == result`
- Task images: `ghcr.io/theagentcompany/<task_name>-image:1.0.0` (linux/amd64 only), interacting with the
  self-hosted service cluster (GitLab, ownCloud, Plane, RocketChat; also linux/amd64 only).
- Auxiliary model: 53 of 175 tasks call `llm_complete` / `evaluate_with_llm` / `evaluate_chat_history_with_llm`
  inside `evaluator.py` and 41 tasks run RocketChat NPC bots (`scenarios.json`) using `ENV_LLM_CONFIG`
  (official paper judge/env model: `claude-3-5-sonnet-20241022`).
"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import functools
import hashlib
import json
import os
import re
import secrets
import shlex
import stat
import sys
import urllib.error
import urllib.request
import weakref
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import yaml

from .. import resources, score, workspace
from ..dataset import Case, Source
from ..runner import Record
from ..sandbox import ExecutionRoot
from ..types import Misconfigured, ModelRole, ProvenanceClass, ScoringError, Unavailable, UpstreamPin

UPSTREAM_REPO = "TheAgentCompany/TheAgentCompany"
UPSTREAM_COMMIT = "98b68ef82a47690c316f42fddb05baafaab56851"
IMAGE_VERSION = "1.0.0"
OFFICIAL_JUDGE_MODEL = "claude-3-5-sonnet-20241022"
DECRYPTION_KEY = "theagentcompany is all you need"
SCORER_SYMBOL = "evaluation/summarise_results.py::calculate_score"
ARCHIVE_FILE = f"theagentcompany-{UPSTREAM_COMMIT[:12]}.zip"

SOURCES: tuple[Source, ...] = (
    Source(
        file=ARCHIVE_FILE,
        url=f"https://github.com/{UPSTREAM_REPO}/archive/{UPSTREAM_COMMIT}.zip",
        sha256="95e9a9b023aa6890157ca09803cf47aa12068f6babe69fd69a752c5553527894",
    ),
)

CATEGORIES: tuple[str, ...] = ("sde", "pm", "ds", "admin", "hr", "finance", "other")
_LLM_EVAL_RE = re.compile(r"\b(?:llm_complete|evaluate_with_llm|evaluate_chat_history_with_llm)\b")
_STATE_FILE = "theagentcompany_container.json"

SCORER_NOTE = (
    "Runs upstream's per-task /utils/eval.py (evaluator.py::grade_checkpoints -> scoring.py::Result) inside "
    "ghcr.io/theagentcompany/<task>-image:1.0.0 and scores with evaluation/summarise_results.py::calculate_score "
    "((result / total) * 0.5 + (result // total) * 0.5) and is_perfect_completion (total > 0 and total == result). "
    "53 of 175 tasks use LLM evaluation helpers and 41 run RocketChat NPCs, so the benchmark declares the `judge` "
    "role (USER_JUDGE, official model claude-3-5-sonnet-20241022). Both task and server containers are linux/amd64 "
    "only; hosts unable to run linux/amd64 Docker containers or lacking the service cluster are refused at check_ready. "
    "Departures: (1) malformed, missing, or zero-total eval JSON raises ScoringError instead of ZeroDivisionError or 0.0; "
    "(2) tasks are split 25/75 deterministically because upstream publishes one 175-task evaluation set."
)


# ---- Verbatim upstream scoring & categorization helpers ----


def get_task_nature_category(task_name: str) -> str:
    """`evaluation/summarise_results.py::get_task_nature_category` verbatim."""
    task_nature = task_name.split("-")[0]
    if task_nature.lower() in {"sde", "pm", "ds", "admin", "hr", "finance"}:
        return task_nature
    return "other"


def calculate_score(total: int, result: int) -> float:
    """`evaluation/summarise_results.py::calculate_score` verbatim."""
    return (result / total * 0.5) + (result // total * 0.5)


def is_perfect_completion(total: int, result: int) -> bool:
    """`evaluation/summarise_results.py::is_perfect_completion` verbatim."""
    return total > 0 and total == result


def parse_eval_json(raw: Mapping[str, Any] | str) -> dict[str, float]:
    """Parse upstream `eval_<task>.json` (`Result.to_dict()`) into BenchRunner metrics."""
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ScoringError(f"theagentcompany malformed eval JSON: {exc}") from exc
    elif isinstance(raw, Mapping):
        data = raw
    else:
        raise ScoringError(f"theagentcompany expected eval mapping or JSON string, got {type(raw).__name__}")

    if not isinstance(data, Mapping):
        raise ScoringError(f"theagentcompany eval JSON root must be object, got {type(data).__name__}")
    final = data.get("final_score")
    if not isinstance(final, Mapping):
        raise ScoringError("theagentcompany eval JSON missing 'final_score' object")

    raw_total = final.get("total")
    raw_result = final.get("result")
    if type(raw_total) is not int or type(raw_result) is not int:
        raise ScoringError(f"theagentcompany final_score requires int total/result, got total={raw_total!r}, result={raw_result!r}")
    if raw_total <= 0 or raw_result < 0 or raw_result > raw_total:
        raise ScoringError(f"theagentcompany invalid checkpoint totals: total={raw_total}, result={raw_result}")

    return {
        "score": float(calculate_score(raw_total, raw_result)),
        "full_completion": float(is_perfect_completion(raw_total, raw_result)),
        "checkpoint_ratio": float(raw_result / raw_total),
        "checkpoints_passed": float(raw_result),
        "checkpoints_total": float(raw_total),
    }


# ---- Dataset ingestion from pinned GitHub zip archive ----


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    zip_path = raw / ARCHIVE_FILE
    if not zip_path.is_file():
        raise FileNotFoundError(f"TheAgentCompany source archive not found: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if not names:
            raise ValueError(f"{zip_path.name} is empty")
        prefix = names[0].split("/", 1)[0]
        tasks_prefix = f"{prefix}/workspaces/tasks/"
        task_names = sorted(
            {
                name[len(tasks_prefix) :].split("/", 1)[0]
                for name in names
                if name.startswith(tasks_prefix) and "/" in name[len(tasks_prefix) :]
            }
        )
        name_set = set(names)
        for task in task_names:
            base = f"{tasks_prefix}{task}"
            task_md_path = f"{base}/task.md"
            eval_py_path = f"{base}/evaluator.py"
            if task_md_path not in name_set or eval_py_path not in name_set:
                continue
            instruction = zf.read(task_md_path).decode("utf-8")
            eval_bytes = zf.read(eval_py_path)
            eval_text = eval_bytes.decode("utf-8", errors="replace")
            uses_llm_eval = bool(_LLM_EVAL_RE.search(eval_text))
            has_npc = f"{base}/scenarios.json" in name_set

            deps: list[str] = []
            deps_path = f"{base}/dependencies.yml"
            if deps_path in name_set:
                loaded_deps = yaml.safe_load(zf.read(deps_path).decode("utf-8"))
                if isinstance(loaded_deps, list):
                    deps = [str(d) for d in loaded_deps]

            category = get_task_nature_category(task)
            payload = {
                "task": task,
                "category": category,
                "image": f"ghcr.io/theagentcompany/{task}-image:{IMAGE_VERSION}",
                "instruction": instruction,
                "dependencies": deps,
                "has_npc": has_npc,
                "uses_llm_eval": uses_llm_eval,
            }
            answer = {
                "task": task,
                "category": category,
                "band": category,
                "has_npc": has_npc,
                "uses_llm_eval": uses_llm_eval,
                "evaluator_sha256": hashlib.sha256(eval_bytes).hexdigest(),
            }
            yield Case(id=task, payload=payload, group=task), answer


# ---- Docker amd64 & service cluster readiness + container lifecycle ----


@functools.cache
def amd64_problem() -> str | None:
    """Return why this host cannot run upstream's `linux/amd64` task & server images, or None if it can."""
    from .. import sandbox

    if sys.platform != "linux":
        return (
            "theagentcompany requires Linux (uses --network host and the linux/amd64 service cluster); "
            f"current host is {sys.platform}"
        )
    sandbox.docker_supports_platform.cache_clear()
    problem = sandbox.docker_supports_platform("linux/amd64")
    if problem is None:
        return None
    return (
        f"{problem}; upstream's TheAgentCompany task and server images (ghcr.io/theagentcompany/*:1.0.0) are "
        "linux/amd64 only; run on an x86_64 host or enable Rosetta/QEMU emulation for Docker"
    )


def server_hostname() -> str:
    return os.environ.get("TAC_SERVER_HOSTNAME", "localhost").strip() or "localhost"


def check_ready() -> None:
    """Verify linux/amd64 Docker support and reachability of TheAgentCompany service host."""
    amd64 = amd64_problem()
    if amd64:
        raise Misconfigured(f"theagentcompany is not ready: {amd64}")
    host = server_hostname()
    probe_url = f"http://{host}:3000/api/info"
    try:
        with urllib.request.urlopen(probe_url, timeout=5):
            pass
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise Misconfigured(
            f"theagentcompany service stack unreachable at {probe_url} (start TheAgentCompany services "
            f"or set TAC_SERVER_HOSTNAME): {exc}"
        ) from exc


_CONTAINERS: dict[str, resources.DockerContainer] = {}
_ACTIVE_PROXIES: dict[str, tuple[Any, str, str]] = {}  # cname -> (LoopbackProxy, token, model_id)


def _litellm_env(proxy_url: str, token: str, model_id: str) -> dict[str, str]:
    """Upstream TheAgentCompany (`98b68ef`, `config.py`) reads LITELLM_BASE_URL / LITELLM_API_KEY / LITELLM_MODEL.

    Prefix `openai/` so LiteLLM always routes to our OpenAI-compatible `LoopbackProxy` even when the coordinator
    routes `judge` to an Anthropic or Gemini backend.
    """
    routed_model = model_id if model_id.startswith("openai/") else f"openai/{model_id}"
    return {
        "LITELLM_BASE_URL": proxy_url,
        "LITELLM_API_KEY": token,
        "LITELLM_MODEL": routed_model,
        "OPENAI_BASE_URL": proxy_url,
        "OPENAI_API_KEY": token,
    }


def _cleanup_trial(cname: str, container: resources.DockerContainer | None = None) -> None:
    proxy_entry = _ACTIVE_PROXIES.pop(cname, None)
    if proxy_entry is not None:
        with contextlib.suppress(Exception):
            proxy_entry[0].stop()
    tracked = _CONTAINERS.pop(cname, None) or container
    if tracked is not None:
        with contextlib.suppress(Exception):
            tracked.remove(force=True, timeout_s=30.0)


@atexit.register
def _cleanup_all_proxies() -> None:
    for cname in list(_ACTIVE_PROXIES):
        entry = _ACTIVE_PROXIES.pop(cname, None)
        if entry is not None:
            with contextlib.suppress(Exception):
                entry[0].stop()


def prepare_workspace(case: Case, root: ExecutionRoot) -> None:
    """Start `ghcr.io/theagentcompany/<task>-image:1.0.0`, start loopback LLM proxy for NPCs/eval, run `/utils/init.sh`."""
    from .. import roles
    from ..proxy import LoopbackProxy

    amd64 = amd64_problem()
    if amd64:
        raise Misconfigured(f"theagentcompany cannot run on this host: {amd64}")
    task = str(case.payload["task"])
    image = str(case.payload["image"])
    host = server_hostname()
    cname = f"br-tac-{task}-{root.nonce}"[:63].rstrip("-")

    container = resources.DockerContainer(cname, image, benchmark="theagentcompany")
    try:
        container.start(
            platform="linux/amd64",
            network="host",
            env={"SERVER_HOSTNAME": host},
            command=("sh", "-c", "sleep infinity"),
            timeout_s=300.0,
        )
    except (RuntimeError, TimeoutError, OSError) as exc:
        raise Unavailable(f"failed to start TheAgentCompany container {image}: {exc}") from exc
    _CONTAINERS[cname] = container
    weakref.finalize(root, _cleanup_trial, cname)

    try:
        llm_env: dict[str, str] = {}
        judge_client = roles.current_role_clients().get("judge")
        if judge_client is not None:
            token = secrets.token_urlsafe(24)
            lp = LoopbackProxy({"judge": judge_client}, default_role="judge", host="127.0.0.1", auth_token=token).start()
            _ACTIVE_PROXIES[cname] = (lp, token, judge_client.model_id)
            llm_env = _litellm_env(lp.url, token, judge_client.model_id)

        init_res = container.exec(["bash", "/utils/init.sh"], env=llm_env, timeout_s=900.0)
        if init_res.returncode != 0:
            raise Unavailable(f"TheAgentCompany /utils/init.sh failed for {task}: {init_res.stderr.strip()[-300:]}")

        (root.workspace / "instruction.md").write_text(str(case.payload["instruction"]), encoding="utf-8")
        shim = root.workspace / "tac"
        shim.write_text(
            f"#!/bin/sh\nexec docker exec -i {shlex.quote(cname)} bash -lc \"$*\"\n",
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        (root.scratch / _STATE_FILE).write_text(json.dumps({"container": cname, "task": task, "host": host}), encoding="utf-8")
    except BaseException:
        _cleanup_trial(cname)
        raise


def verify_workspace(
    case: Case,
    root: ExecutionRoot,
    _changes: Mapping[str, str],
    solver_output: Any,
) -> Mapping[str, Any]:
    """Run upstream `/utils/eval.py` inside the task container (with zero-secret LITELLM_* proxy), capture result, and remove container."""
    from .. import roles
    from ..proxy import LoopbackProxy

    state_path = root.scratch / _STATE_FILE
    if not state_path.is_file():
        raise ScoringError("theagentcompany container state missing from scratch directory")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    cname = str(state["container"])
    task = str(state["task"])
    host = str(state["host"])
    traj_text = json.dumps(solver_output, default=str) if solver_output is not None else ""
    traj_host = root.scratch / "trajectory.json"
    traj_host.write_text(traj_text, encoding="utf-8")

    container = _CONTAINERS.get(cname) or resources.DockerContainer(
        cname,
        str(case.payload.get("image") or ""),
        benchmark="theagentcompany",
        state=resources.ContainerState.RUNNING,
    )

    existing_proxy = _ACTIVE_PROXIES.get(cname)
    judge_client = roles.current_role_clients().get("judge")
    temp_proxy_ctx: contextlib.AbstractContextManager[tuple[str, str, str] | None]
    if existing_proxy is not None:
        temp_proxy_ctx = contextlib.nullcontext((existing_proxy[0].url, existing_proxy[1], existing_proxy[2]))
    elif judge_client is not None:
        token = secrets.token_urlsafe(24)

        @contextlib.contextmanager
        def _ephemeral() -> Iterator[tuple[str, str, str]]:
            with LoopbackProxy({"judge": judge_client}, default_role="judge", host="127.0.0.1", auth_token=token) as lp:
                yield lp.url, token, judge_client.model_id

        temp_proxy_ctx = _ephemeral()
    else:
        temp_proxy_ctx = contextlib.nullcontext(None)

    try:
        with temp_proxy_ctx as proxy_info:
            container.cp_to(traj_host, "/tmp/trajectory.json", timeout_s=30.0)
            eval_env = {
                "SERVER_HOSTNAME": host,
                "DECRYPTION_KEY": DECRYPTION_KEY,
                **(_litellm_env(*proxy_info) if proxy_info is not None else {}),
            }
            ev_res = container.exec(
                [
                    "python_default",
                    "/utils/eval.py",
                    "--trajectory_path",
                    "/tmp/trajectory.json",
                    "--result_path",
                    "/tmp/eval_result.json",
                ],
                env=eval_env,
                timeout_s=300.0,
            )
            if ev_res.returncode != 0:
                raise ScoringError(f"TheAgentCompany /utils/eval.py failed for {task}: {ev_res.stderr.strip()[-300:]}")
            cat_res = container.exec(["cat", "/tmp/eval_result.json"], timeout_s=30.0)
            if cat_res.returncode != 0:
                raise ScoringError(f"failed to read /tmp/eval_result.json for {task}: {cat_res.stderr.strip()[-200:]}")
            parsed = json.loads(cat_res.stdout)
            return {"theagentcompany": {"task": task, "eval_json": parsed}}
    except ValueError as exc:
        raise ScoringError(f"TheAgentCompany evaluator emitted invalid JSON for {task}: {exc}") from exc
    finally:
        _cleanup_trial(cname, container)


def grade(case: Case, output: Any, _answer: Any) -> dict[str, float]:
    """Score one TheAgentCompany trial from its upstream `eval_<task>.json` checkpoint result."""
    if output is None:
        return {"score": 0.0, "full_completion": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"theagentcompany expected mapping output, got {type(output).__name__}")
    block = output.get("theagentcompany") if isinstance(output.get("theagentcompany"), Mapping) else output
    if "eval_json" in block:
        return parse_eval_json(block["eval_json"])
    if "final_score" in block:
        return parse_eval_json(block)
    raise ScoringError("theagentcompany output missing 'eval_json' / 'final_score'")


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream `summarise_results.py` headline aggregates: mean `score`, `full_completion`, and per-category scores."""
    scored: list[tuple[Case, Mapping[str, float]]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "score" not in rec.metrics:
            continue
        scored.append((case, rec.metrics))
    if not scored:
        return {}
    out: dict[str, float] = {
        "score": fmean(float(m["score"]) for _, m in scored),
        "full_completion": fmean(float(m.get("full_completion", float(float(m["score"]) == 1.0))) for _, m in scored),
    }
    for cat in CATEGORIES:
        vals = [float(m["score"]) for c, m in scored if get_task_nature_category(str(c.payload.get("task", c.id))) == cat]
        if vals:
            out[f"cat_{cat}"] = fmean(vals)
    return out


_WORKSPACE = workspace.benchmark(
    "theagentcompany",
    read,
    prepare_workspace=prepare_workspace,
    verify_workspace=verify_workspace,
    grade_fn=grade,
    metric="score",
    area="Markets and operations",
    mission=(
        "Complete realistic enterprise workflows inside a simulated software company "
        "(GitLab, ownCloud, Plane, RocketChat, bash/workspace) spanning SDE, PM, DS, Admin, HR, and Finance."
    ),
    sources=SOURCES,
    licence="MIT",
    heldout=0.75,
    summary=summary,
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.USER_JUDGE,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=UPSTREAM_COMMIT,
        official_judge=OFFICIAL_JUDGE_MODEL,
        scorer_symbol=SCORER_SYMBOL,
    ),
    roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE_MODEL),),
    max_parallel=1,
)

BENCHMARK = dataclasses.replace(
    _WORKSPACE,
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
    grading_revision=f"{UPSTREAM_COMMIT}:img-{IMAGE_VERSION}",
)

__all__ = [
    "BENCHMARK",
    "CATEGORIES",
    "SOURCES",
    "calculate_score",
    "check_ready",
    "get_task_nature_category",
    "grade",
    "is_perfect_completion",
    "parse_eval_json",
    "prepare_workspace",
    "read",
    "summary",
    "verify_workspace",
]
