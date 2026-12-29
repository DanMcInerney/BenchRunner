"""Sealed filesystem / git / container workspace benchmarks (SWE-bench, Terminal-Bench, coding agents).

Per-trial lifecycle:
1. Create uniquely nonced `ExecutionRoot` (`workspace/`, `home/`, `scratch/`).
2. Stage task workspace via `prepare_workspace(case, root)` (e.g. copy files or clone+seal git repo).
3. Snapshot baseline file digests (subtracting pre-existing residue from diffs).
4. Invoke solver inside `root.workspace` (under optional `HostLease` when `max_parallel == 1`).
5. Capture changed files (+ `git diff` when `.git` exists) and run `verify_workspace(...)`.
6. Clean up `ExecutionRoot` and record `CleanupStatus`.
"""

from __future__ import annotations

import dataclasses
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import score
from .benchmark import Benchmark
from .checks import CheckSummary
from .dataset import Case, Source
from .runner import Record, Work
from .sandbox import ExecutionRoot, HostLease, worker_env
from .types import CleanupStatus, Misconfigured, ModelRole, ScoringError, Solver, SolveResult, TaskKind, Unavailable, UpstreamPin

PrepareFn = Callable[[Case, ExecutionRoot], None]
VerifyFn = Callable[[Case, ExecutionRoot, Mapping[str, str], Any], Mapping[str, Any]]


def _git(workspace: Path, *args: str, stdin: str | None = None) -> str:
    env = {**worker_env(), "GIT_CONFIG_NOSYSTEM": "1", "HOME": "/nonexistent"}
    res = subprocess.run(
        ["git", "-C", str(workspace), "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", *args],
        env=env,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",  # file names and contents need not be UTF-8
        timeout=60.0,
    )
    if res.returncode:
        raise ScoringError(f"workspace Git operation failed: {res.stderr.strip()[-500:]}")
    return res.stdout


def git_base(workspace: Path) -> str:
    return _git(workspace, "rev-parse", "HEAD").strip() if (workspace / ".git").exists() else ""


def git_diff(workspace: Path, *, base: str | None = None) -> str:
    if base == "" or not (workspace / ".git").exists():
        return ""
    # New files, except those the repository ignores and repositories inside it, which git lists with a final slash.
    listed = _git(workspace, "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    if new := [name for name in listed if name and not name.endswith("/")]:
        _git(workspace, "--literal-pathspecs", "add", "-N", "--pathspec-from-file=-", "--pathspec-file-nul", stdin="\0".join(new))
    diff = _git(workspace, "diff", "--no-ext-diff", "--no-textconv", base or "HEAD", "--")
    return diff.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def capture(case, root, baseline, base, verify, solver_output):
    """What the solver left behind, with the checker's verdict.

    A checker that breaks says nothing about the solver, so the trial counts as `Unavailable` and runs again. The work it
    could not check is kept in `meta["unchecked"]`.
    """
    work = {"solver_output": solver_output}
    try:
        work["changed_files"] = root.changed_files(baseline)
        work["patch"] = git_diff(root.workspace, base=base)
        verdict = verify(case, root, work["changed_files"], solver_output) if verify is not None else {}
    except Misconfigured:
        raise
    except Exception as exc:
        raise Unavailable(f"checker failed: {type(exc).__name__}: {exc}", result=SolveResult(None, meta={"unchecked": work})) from exc
    return {**verdict, **work}


def run_workspace_trial(
    case: Case,
    solver: Solver,
    *,
    prepare: PrepareFn,
    verify: VerifyFn | None = None,
    mission: str,
    benchmark_name: str,
    scratch_root: Path,
    lease_path: Path | None = None,
    keep_workspace: bool = False,
) -> SolveResult:
    """Execute one sealed workspace trial with baseline subtraction, unified patch capture, and verified cleanup.

    When `verify` is None, only the workspace artifact (`patch`, `changed_files`, `solver_output`)
    is captured during the run and hidden tests run later in `Benchmark.grade` against `key.jsonl`.
    """
    root = ExecutionRoot.create(scratch_root, prefix=benchmark_name)
    cleanup = CleanupStatus.OK
    lease = HostLease(lease_path) if lease_path is not None else None
    try:
        if lease is not None:
            lease.acquire()
        prepare(case, root)
        baseline = root.snapshot_files()
        base = git_base(root.workspace)
        solved = solver.solve_workspace(
            case,
            root.workspace,
            mission=mission,
            scratch=root.scratch,
            benchmark=benchmark_name,
        )
        cleanup = solved.cleanup_status
        if solved.named_exception or (solved.limit_stop is not None and solved.limit_stop.owner == "harness"):
            output = solved.output
        else:
            try:
                output = capture(case, root, baseline, base, verify, solved.output)
            except Unavailable as exc:
                exc.result = dataclasses.replace(solved, output=None, meta={**solved.meta, **exc.result.meta})
                raise
    finally:
        if not keep_workspace:
            root_cleanup = root.cleanup()
            if root_cleanup is CleanupStatus.FAILED:
                cleanup = CleanupStatus.FAILED
        if lease is not None:
            lease.release()
    return dataclasses.replace(solved, output=output, cleanup_status=cleanup)


def grade_workspace(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Default workspace grader: reads `score` / `passed` or verified `CheckSummary` counts."""
    if output is None:
        return {"score": 0.0, "passed": 0.0}
    if "checks" in output and isinstance(output["checks"], Mapping):
        cs = CheckSummary.model_validate(output["checks"])
        agg = cs.aggregate("all_or_nothing")
        if agg is not None:
            return {
                "score": float(output.get("score", agg)),
                "passed": agg,
                "checks_passed": float(cs.passed),
                "checks_total": float(cs.countable),
            }
        raise ScoringError("missing countable verifier evidence")
    if "passed" not in output and output.get("score") is None:
        raise ScoringError("missing workspace verdict")
    if "passed" in output and type(output["passed"]) is not bool:
        raise ScoringError("invalid workspace verdict")
    passed = float(bool(output.get("passed", False)))
    score_val = float(output["score"]) if output.get("score") is not None else passed
    return {"score": score_val, "passed": passed}


def benchmark(
    name: str,
    read: Callable[[Path], Iterable[tuple[Case, Any]]],
    *,
    prepare_workspace: PrepareFn,
    verify_workspace: VerifyFn | None = None,
    grade_fn: Callable[[Case, Any, Any], Mapping[str, float]] = grade_workspace,
    metric: str = "score",
    area: str = "",
    mission: str = "",
    sources: tuple[Source, ...] = (),
    licence: str = "",
    heldout: float = 0.5,
    placed: Callable[[Case], str | None] | None = None,
    baselines: Mapping[str, Work] | None = None,
    summary: Callable[[Sequence[Case], Mapping[str, Any], Mapping[str, Record]], Mapping[str, float]] | None = None,
    scale: score.Scale | None = None,
    upstream: UpstreamPin | None = None,
    roles: tuple[ModelRole, ...] = (),
    max_parallel: int = 0,
    gold_solver: Callable[[Mapping[str, Any]], Solver] | None = None,
) -> Benchmark:
    """Build a sealed workspace `Benchmark` (`TaskKind.WORKSPACE`)."""
    resolved_scale = score.resolve_scale(
        scale,
        metric=metric,
        default=score.Scale(floor=0.0, ceiling=1.0),
        scorer_symbol=upstream.scorer_symbol if upstream else "",
    )
    return Benchmark(
        name=name,
        kind=TaskKind.WORKSPACE,
        read=read,
        grade=grade_fn,
        metric=metric,
        baselines=dict(baselines or {}),
        prepare_workspace=prepare_workspace,
        verify_workspace=verify_workspace,
        sources=sources,
        licence=licence,
        heldout=heldout,
        area=area,
        mission=mission or f"Complete the workspace engineering task for {name}.",
        placed=placed,
        summary=summary,
        scale=resolved_scale,
        upstream=upstream,
        roles=roles,
        max_parallel=max_parallel,
        gold_solver=gold_solver,
    )
