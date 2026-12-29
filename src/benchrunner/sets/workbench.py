"""WorkBench (`olly-styles/WorkBench`, WorkBench Revisited 2026 protocol): 690 workplace tool-use tasks.

The per-task verdict is upstream's `src/evals/evaluation.py::is_correct` (final sandbox state of the replayed
actions equals the ground truth's, and no `error`); `unwanted_side_effects` is upstream's `has_side_effects`.
Upstream's headline accuracy is the pooled mean of `correct` over all 690 tasks, i.e. the mean of `score`.
Live calls use the pinned src.tools registry. Offline evaluation replays the recorded function calls.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import episode, native, score
from ..dataset import Case, Source
from ..envs.workbench import (
    ACTION_FORMAT,
    MAX_TICKS,
    POLICIES,
    WORKBENCH_COMMIT,
    WorkBenchEnv,
    check_ready,
    load_bundle,
    parse_function_call,
)
from ..runner import Record
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin

COMMIT = WORKBENCH_COMMIT
_RAW_BASE = f"https://raw.githubusercontent.com/olly-styles/WorkBench/{COMMIT}/data"

SOURCES: tuple[Source, ...] = (
    Source(
        file="email_addresses.csv",
        url=f"{_RAW_BASE}/raw/email_addresses.csv",
        sha256="d9227ee1a072e528c3735afea166a56e5d2e88f4c98dc7a0beba035ff0efcc2a",
    ),
    Source(
        file="analytics_data.csv",
        url=f"{_RAW_BASE}/processed/analytics_data.csv",
        sha256="9f02ac1311812721fa4d521aaf91e2d3a4320d1409cfd5b43f130ee476cae709",
    ),
    Source(
        file="calendar_events.csv",
        url=f"{_RAW_BASE}/processed/calendar_events.csv",
        sha256="9f029b17eb05e6b837946b50f15b63e59c939a544ba293075d98ac301554d636",
    ),
    Source(
        file="customer_relationship_manager_data.csv",
        url=f"{_RAW_BASE}/processed/customer_relationship_manager_data.csv",
        sha256="18427f6443cfd04a9ae95ffb3720c9ee349131666e0ad6c813deaac242968f6f",
    ),
    Source(
        file="emails.csv",
        url=f"{_RAW_BASE}/processed/emails.csv",
        sha256="35c0a3af40acddc9aa48d0289e75cc44785e33abedfa3e48ca3f7b2fb679f4c3",
    ),
    Source(
        file="project_tasks.csv",
        url=f"{_RAW_BASE}/processed/project_tasks.csv",
        sha256="ef4941767aa7ec5c85f481d90d9fc9aef9f7424d972701d2149e0ef55e56b07d",
    ),
    Source(
        file="analytics_tasks_and_outcomes.csv",
        url=f"{_RAW_BASE}/processed/tasks_and_outcomes/analytics_tasks_and_outcomes.csv",
        sha256="d99dd61758a7ab6cd7c81cbc892701c8e54e0fe6711ea86395686a8ac5006290",
    ),
    Source(
        file="calendar_tasks_and_outcomes.csv",
        url=f"{_RAW_BASE}/processed/tasks_and_outcomes/calendar_tasks_and_outcomes.csv",
        sha256="0a2e31639292bc341ad17d1c4917a5becb2f1ae5b3a7109639baa2de38db2758",
    ),
    Source(
        file="customer_relationship_manager_tasks_and_outcomes.csv",
        url=f"{_RAW_BASE}/processed/tasks_and_outcomes/customer_relationship_manager_tasks_and_outcomes.csv",
        sha256="d10dedb1197c55202a551c337cd2a39cef619164fb1f9a8cdf66bbbb376173d8",
    ),
    Source(
        file="email_tasks_and_outcomes.csv",
        url=f"{_RAW_BASE}/processed/tasks_and_outcomes/email_tasks_and_outcomes.csv",
        sha256="be57642f3eb74bce2aba8586088e12781aa71eb6b628ba5091db20c0f86c084d",
    ),
    Source(
        file="multi_domain_tasks_and_outcomes.csv",
        url=f"{_RAW_BASE}/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv",
        sha256="631491d266a03b71232629ce525c3718d7696c9d3243e1e1a7e00b36f0ac7b91",
    ),
    Source(
        file="project_management_tasks_and_outcomes.csv",
        url=f"{_RAW_BASE}/processed/tasks_and_outcomes/project_management_tasks_and_outcomes.csv",
        sha256="c73d34bdf50cfe2310eb4c8300bca70832bcc909824af2a6a33b835f3b18fd4d",
    ),
)


def _summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Upstream's two headline rates (`metrics.py::_print_accuracy_summary`): accuracy and unwanted side effects."""
    ups = [
        records[c.id].output["upstream"]
        for c in cases
        if c.id in records and records[c.id].output and records[c.id].output.get("upstream")
    ]
    if not ups:
        return {}
    n = len(ups)
    return {
        "accuracy": round(sum(float(u["correct"]) for u in ups) / n, 4),
        "unwanted_side_effects": round(sum(float(u["unwanted_side_effects"]) for u in ups) / n, 4),
    }


SCORER_NOTE = (
    "Verdicts are upstream's evaluation.py (is_correct / has_side_effects / is_exact_match) replayed on the "
    "function_calls upstream would record; headline accuracy = mean score over the 690 v2 tasks. Departures: "
    "(1) one episode step is one model turn submitted as JSON tool calls (or `finish`) instead of a native "
    "tool-calling API response; the 27 tools are offered under upstream's sanitised names and schemas; "
    "(2) the 600 s run limit is measured by the env between observations, so it includes solver/transport time; "
    "(3) only the published protocol (structured outputs, act-without-confirmation, all tools) is offered, not "
    "the ReAct text mode or tool_selection=domains; (4) upstream scores a provider context-window overflow as an "
    "incorrect task (error='Context window exceeded'), BenchRunner leaves it to the solver's trial status; "
    "(5) upstream pins pandas 3.0.3 for the sandbox, BenchRunner uses the installed pandas (see the fidelity tests)."
)


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling check: one turn issuing the ground-truth calls, then the final answer."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        gt = load_bundle(getattr(env, "raw_dir", None)).outcomes[answers[case.id]["task_id"]]
        env.reset(int(case.payload["seed"]))
        if gt:
            env.step(json.dumps([{"tool": name, "arguments": args} for name, args in map(parse_function_call, gt)]))
        env.step("finish")
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


def _read(raw: Path):
    bundle = load_bundle(raw)
    for task in bundle.tasks:
        yield (
            Case(
                id=f"wb-{task.seed:03d}",
                payload={"seed": task.seed, "task_id": task.task_id, "domain": task.domain},
                group=task.template_group,
                split=task.split,
            ),
            {"seed": task.seed, "split": task.split, "task_id": task.task_id, "domain": task.domain},
        )


BENCHMARK = replace(
    episode.episode_benchmark(
        "workbench",
        area="Markets and operations",
        environment_revision=native.revision("workbench"),
        make_env=WorkBenchEnv,
        mission=(
            "Complete the workplace request with the email, calendar, analytics, project management, CRM and "
            "company directory tools. The sandbox's final state is compared with the ground truth."
        ),
        dev=(*range(200), *range(570, 610)),
        heldout=(*range(200, 570), *range(610, 690)),
        max_ticks=MAX_TICKS,
        question=ACTION_FORMAT,
        policies=POLICIES,
        metric="score",
        scale=score.Scale(floor=0.0, ceiling=1.0),
        sources=SOURCES,
        licence="MIT",
        summary=_summary,
        scorer_note=SCORER_NOTE,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="olly-styles/WorkBench",
            commit=COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=COMMIT,
            scorer_symbol="src/evals/evaluation.py::is_correct",
        ),
        check_ready=check_ready,
    ),
    read=_read,
    gold_solver=_gold_solver,
)

__all__ = ["BENCHMARK", "COMMIT", "SOURCES", "check_ready"]
