"""Benchmark descriptor, Selection resolution, run planning, and unified `run_portfolio` entry point."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import os
import secrets
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from . import audit, dataset, engine, evaluate, plan, pool, roles, runner, score
from .audit import Audit
from .context import TrialContext, current_trial_context, instantiate_env, using_trial_context
from .dataset import Case, Manifest, Source
from .engine import HEARTBEAT_SECONDS, TrialJob, TrialStream, resolve_resource_pool
from .evaluate import (
    HEADER,
    RECORDS,
    Check,
    _callable_fingerprint,
    _effective_floor,
    _grade_run,
    _run_labels,
    _seed_from_baseline_cache,
    _store_to_baseline_cache,
    all_records,
    autopsy,
    baseline_cache_key,
    belongs,
    check,
    compare_portfolios,
    judged,
    portfolio_rows,
    portfolio_table,
    records,
    table,
    worst,
)
from .plan import Mismatch
from .resources import QuotaPool, ReplicaPool
from .runner import Record, Stopped, Tally, Work, _mend, finished_attempts, load_all
from .types import (
    Env,
    FunctionSolver,
    InvalidOutput,
    Misconfigured,
    ModelClient,
    ModelCompletion,
    ModelRequest,
    ModelRole,
    ScoringError,
    Solver,
    SolveResult,
    Status,
    TaskKind,
    UpstreamPin,
)

if TYPE_CHECKING:
    from .fleet import Lead, Line

__all__ = [
    "HEADER",
    "HEARTBEAT_SECONDS",
    "RECORDS",
    "Benchmark",
    "Check",
    "Mismatch",
    "Selection",
    "_callable_fingerprint",
    "_effective_floor",
    "_grade_run",
    "_run_labels",
    "all_records",
    "autopsy",
    "baseline_cache_key",
    "belongs",
    "bind_selections",
    "check",
    "compare_portfolios",
    "evaluate",
    "impostor_solver",
    "ingest",
    "judged",
    "portfolio_rows",
    "portfolio_table",
    "prepare_run",
    "records",
    "resolve_specs",
    "run_header",
    "run_portfolio",
    "shard_file",
    "table",
    "uninformed_solver",
    "worst",
    "write_or_verify_header",
]


@dataclass(frozen=True)
class Benchmark:
    """Everything a benchmark defines beyond the generic runner and solver across all 4 modalities."""

    name: str
    kind: TaskKind | Literal["closed", "episode", "generate", "workspace"]
    read: Callable[[Path], Iterable[tuple[Case, Any]]]
    grade: Callable[[Case, Any, Any], Mapping[str, float]]
    metric: str = "correct"
    baselines: Mapping[str, Work] = field(default_factory=dict)
    make_env: Callable[[], Env] | None = None
    prepare_workspace: Callable[..., None] | None = None
    verify_workspace: Callable[..., Mapping[str, Any]] | None = None
    mission: str = ""
    question: str = ""
    max_ticks: int = 0
    max_parallel: int = 0
    own_queue: bool = False
    """The environment knows best how many trials this machine holds: it gets them all at once, and claims each as it starts
    (`trial_scope.claim()`)."""
    execution_mode: Literal["inproc", "process", "external"] = "inproc"
    """Execution isolation: `'inproc'` (coordinator thread), `'process'` (in-venv `SimPool`), or `'external'` (external-venv `SimPool`)."""
    resource_keys: Callable[[Case], tuple[str, ...]] | None = None
    """Optional per-case replica keys acquired atomically from a `ReplicaPool` (e.g. WebArena/VWA sites)."""
    keyed_quota_fn: Callable[[Case], str] | None = None
    """Optional per-case rate/concurrency group key enforced via `KeyedQuotaPool` (e.g. live-web domain)."""
    env_passthrough: tuple[str, ...] = ()
    """Explicit host environment variables passed through to `SimPool` workers when isolated."""
    audit: Callable[[Sequence[Case], Mapping[str, Any]], Audit] | None = None
    knowing: Callable[[Mapping[str, Any]], Solver] | None = None
    gold_solver: Callable[[Mapping[str, Any]], Solver] | None = None
    unscored_when_idle: bool = False
    measurable_here: Callable[[Case, Any], bool] | None = None
    requires_playability: bool = False  # Only for pre-run host checks, never for answer-dependent grading.
    uncredited_references: int = 0
    parrots: Mapping[str, Solver] = field(default_factory=dict)
    sources: tuple[Source, ...] = ()
    licence: str = ""
    heldout: float = 0.5
    area: str = ""
    placed: Callable[[Case], str | None] | None = None
    summary: score.SummaryFn | None = None
    scale: score.Scale = field(default_factory=score.Scale)
    upstream: UpstreamPin | None = None
    scorer_note: str = ""
    roles: tuple[ModelRole, ...] = ()
    check_ready: Callable[[], None] | None = None
    conformance_replies: Mapping[str, Callable[[ModelRequest], str | ModelCompletion]] = field(default_factory=dict)
    preserve_groups: bool = False
    vault: float = 0.0
    grading_revision: str = ""
    environment_revision: str = ""
    """Version of the solver-facing protocol, independent of the dataset and grader."""

    @property
    def task_kind(self) -> TaskKind:
        return TaskKind(self.kind)

    def work_for(
        self,
        solver: Solver | None,
        *,
        data_root: Path,
        baseline: str = "",
        scratch_root: Path | None = None,
        lease_path: Path | None = None,
        sim_pool: pool.SimPool | None = None,
        use_host_lease: bool = True,
    ) -> Work:
        """Bind a `Solver` (or named code-only baseline) to this benchmark as a `Case -> SolveResult` callable."""
        effective_lease = (
            lease_path or ((data_root / ".locks" / f"{self.name}.lock") if self.max_parallel == 1 else None)
            if use_host_lease
            else None
        )
        kind = self.task_kind
        if baseline:
            work = self._baseline_work(baseline, data_root, sim_pool)
        elif solver is None:
            raise ValueError(f"benchmark {self.name!r}: provide solver or baseline")
        elif kind is TaskKind.CLOSED:
            from . import closed


            def work(case: Case) -> SolveResult:
                result = solver.solve_closed(case, data_root=data_root, benchmark=self.name, mission=self.mission)
                if result.named_exception or (result.limit_stop and result.limit_stop.owner == "harness"):
                    return result
                try:
                    recorded = closed.with_probabilities(case, result.output)
                except ScoringError as exc:
                    raise InvalidOutput(str(exc), result=result) from exc
                return dataclasses.replace(result, output=recorded)
        elif kind is TaskKind.GENERATE:

            def work(case: Case) -> SolveResult:
                return solver.solve_generate(case, data_root=data_root, benchmark=self.name, mission=self.mission)
        elif kind is TaskKind.EPISODE:
            if self.make_env is None:
                raise ValueError(f"episode benchmark {self.name!r} defines no make_env")
            make_env = self.make_env
            espec = pool.resolve_env_spec(self) if (sim_pool is not None and sim_pool.max_workers > 0) else None

            def work(case: Case) -> SolveResult:
                base = current_trial_context()
                ctx = base.with_updates(data_dir=data_root) if base is not None else TrialContext(data_dir=data_root)
                cm: contextlib.AbstractContextManager[TrialContext | None] = (
                    contextlib.nullcontext(ctx) if (base is not None and base.data_dir == ctx.data_dir) else using_trial_context(ctx)
                )
                with cm:
                    env: Env = (
                        pool.ProcessEnv(sim_pool, espec, data_root, name=self.name, repeat=ctx.repeat)
                        if (sim_pool is not None and espec is not None)
                        else instantiate_env(make_env, ctx)
                    )
                    try:
                        from .episode import Trial

                        trial = Trial(env, int(case.payload["seed"]), self.max_ticks, ctx=ctx)
                        return trial.result(
                            solver.solve_episode(
                                case,
                                trial,
                                mission=self.mission,
                                question=self.question,
                                max_ticks=self.max_ticks,
                                benchmark=self.name,
                            )
                        )
                    finally:
                        if callable(close := getattr(env, "close", None)):
                            close()
        elif kind is TaskKind.WORKSPACE:
            if self.prepare_workspace is None:
                raise ValueError(f"workspace benchmark {self.name!r} requires prepare_workspace")
            from . import workspace as ws_mod

            s_root = scratch_root or (Path(tempfile.gettempdir()) / "benchrunner-workspaces")
            prep, ver = self.prepare_workspace, self.verify_workspace

            def work(case: Case) -> SolveResult:
                with dataset.using_data_dir(data_root):
                    return ws_mod.run_workspace_trial(
                        case, solver, prepare=prep, verify=ver, mission=self.mission,
                        benchmark_name=self.name, scratch_root=s_root, lease_path=effective_lease,
                    )

            return work
        else:
            raise ValueError(f"unsupported benchmark kind {self.kind!r}")

        if effective_lease is not None:
            inner = work
            serial_pool = QuotaPool(1, lock_path=effective_lease)

            def _leased(case: Case) -> SolveResult:
                with serial_pool.acquire():
                    return inner(case)

            return _leased
        return work

    def _baseline_work(self, baseline: str, data_root: Path, sim_pool: pool.SimPool | None) -> Work:
        if baseline not in self.baselines:
            raise KeyError(f"benchmark {self.name!r} has no baseline {baseline!r}; known: {sorted(self.baselines)}")
        entry = self.baselines[baseline]
        if sim_pool is not None and sim_pool.max_workers > 0:
            bspec = pool.resolve_baseline_spec(self, baseline)
            if bspec is not None:
                def _pooled_baseline(case: Case) -> SolveResult:
                    ctx = current_trial_context()
                    return sim_pool.run_baseline(bspec, data_root, case, repeat=ctx.repeat if ctx is not None else 0)

                return _pooled_baseline
            espec = pool.resolve_env_spec(self) if self.task_kind is TaskKind.EPISODE else None
            if espec is not None and espec.external_cmd is not None and hasattr(entry, "policy_fn"):
                from . import episode as ep_mod

                policy_fn = entry.policy_fn
                eff_ticks = int(getattr(entry, "max_ticks", self.max_ticks or 60))

                def _pooled_ext_baseline(case: Case) -> SolveResult:
                    base = current_trial_context()
                    ctx = base.with_updates(data_dir=data_root) if base is not None else TrialContext(data_dir=data_root)
                    with using_trial_context(ctx):
                        env = pool.ProcessEnv(sim_pool, espec, data_root, name=self.name, repeat=ctx.repeat)
                        try:
                            return SolveResult(output=ep_mod.run_policy(env, int(case.payload["seed"]), policy_fn, max_ticks=eff_ticks, ctx=ctx))
                        finally:
                            env.close()

                return _pooled_ext_baseline
        bound = entry.bind(data_root / self.name) if hasattr(entry, "bind") else entry

        def _baseline_work(case: Case) -> SolveResult:
            with dataset.using_data_dir(data_root):
                return bound(case)

        return _baseline_work


def uninformed_solver() -> Solver:
    """Universal zero-information floor solver covering closed, generate, and episode benchmarks."""
    from . import closed, episode, generate

    c, e, g = closed.uninformed_solver(), episode.uninformed_episode_solver(), generate.empty_solver()
    return FunctionSolver(
        name="uninformed",
        closed_fn=lambda case, root: c.solve_closed(case, data_root=root),
        generate_fn=lambda case, root: g.solve_generate(case, data_root=root),
        episode_fn=lambda case, env, mission, q, max_ticks: e.solve_episode(case, env, mission=mission, question=q, max_ticks=max_ticks),
    )


def impostor_solver(name: str) -> Solver:
    from . import closed

    if name == "uninformed":
        return uninformed_solver()
    if name in audit.SHORTCUTS:
        return closed.parrot_solver(name)
    raise ValueError(f"unknown built-in impostor solver {name!r}")


def ingest(benchmark: Benchmark, root: Path, *, write_reliability: bool = True) -> Manifest:
    """Ingest pinned source files under `root / benchmark.name / raw` into `items.jsonl`, `key.jsonl`, `manifest.json`, and `RELIABILITY.md`."""
    directory = root / benchmark.name
    raw = directory / "raw"
    for source in benchmark.sources:
        path = raw / source.file
        if not path.is_file() or (source.sha256 and dataset.sha256(path) != source.sha256):
            raise FileNotFoundError(f"{path} is missing or does not match pinned sha256: fetch sources first")
    after_write = None
    if write_reliability:
        from .reliability import write_reliability_docs

        after_write = lambda snap: write_reliability_docs(benchmark, snap, check_host=False, data_root=root)  # noqa: E731
    return dataset.write(
        directory,
        benchmark.name,
        benchmark.read(raw),
        heldout=benchmark.heldout,
        vault=benchmark.vault,
        sources=benchmark.sources,
        licence=benchmark.licence,
        placed=benchmark.placed,
        preserve_groups=benchmark.preserve_groups,
        after_write=after_write,
    )


def run_header(
    benchmark: Benchmark,
    solver_name: str,
    directory: Path,
    split: str | None,
    limit: int,
    ids: Sequence[str] | None,
    *,
    repeats: int = 1,
    exclude_ids: Sequence[str] | None = None,
    sample: Literal["head", "random", "stratified"] = "head",
    seed: int = 0,
    stratify_by: Sequence[str] = (),
    unique_groups: bool = False,
    weight: float = 1.0,
    module: str | None = None,
) -> dict[str, Any]:
    m = dataset.manifest(directory)
    h: dict[str, Any] = {
        "benchmark": benchmark.name,
        "solver": solver_name,
        "split": split or "all",
        "limit": limit,
        "items_sha256": m.items_sha256,
        "key_sha256": m.key_sha256,
    }
    if benchmark.environment_revision:
        h["environment_revision"] = benchmark.environment_revision
    if solver_name.startswith("baseline:"):
        h["aux_sha256"] = dataset.aux_digest(directory)
    if ids is not None:
        h["ids"] = list(ids)
    if exclude_ids:
        h["exclude_ids"] = list(exclude_ids)
    if sample != "head":
        h["sample"] = sample
    if seed:
        h["seed"] = int(seed)
    if stratify_by:
        h["stratify_by"] = list(stratify_by)
    if unique_groups:
        h["unique_groups"] = True
    if repeats > 1:
        h["repeats"] = repeats
    if weight != 1.0:
        h["weight"] = float(weight)
    if module:
        h["module"] = module
    return h


def write_or_verify_header(
    out: Path,
    benchmark: Benchmark,
    solver_name: str,
    directory: Path,
    split: str | None,
    limit: int,
    ids: Sequence[str] | None,
    *,
    repeats: int = 1,
    exclude_ids: Sequence[str] | None = None,
    sample: Literal["head", "random", "stratified"] = "head",
    seed: int = 0,
    stratify_by: Sequence[str] = (),
    unique_groups: bool = False,
    weight: float = 1.0,
    module: str | None = None,
    frozen: plan.RunPlan | None = None,
) -> dict[str, Any]:
    header = run_header(
        benchmark, solver_name, directory, split, limit, ids,
        repeats=repeats, exclude_ids=exclude_ids, sample=sample, seed=seed,
        stratify_by=stratify_by, unique_groups=unique_groups, weight=weight, module=module,
    )
    if frozen is not None:
        header["execution_sha256"] = frozen.execution_digest(header)
    out.mkdir(parents=True, exist_ok=True)
    path = out / HEADER
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != header:
            raise Mismatch(f"{out} holds a different run ({' '.join(path.read_text().split())}): choose another directory or tag")
    else:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
        try:
            tmp.write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return header


@dataclass(frozen=True)
class Selection:
    """Single-owner benchmark slice specification used for resolution, planning, execution, and HTTP serving."""

    benchmark: Benchmark
    directory: Path = Path()
    out: Path = Path()
    split: str | None = "dev"
    limit: int | None = 0
    ids: Sequence[str] | None = None
    baseline: str = ""
    work_override: Work | None = None
    solver_name: str = ""
    repeats: int = 1
    shard: tuple[int, int] = (1, 1)
    config_digest: str = ""
    focal_model: str = ""
    role_bindings: Mapping[str, str] = field(default_factory=dict)
    role_clients: Mapping[str, ModelClient] | None = None
    role_specs: Mapping[str, Any] = field(default_factory=dict)
    allow_self_judging: bool = False
    wall_seconds: float | None = None
    per_step_seconds: float = 0.0
    max_parallel: int | None = None
    exclude_ids: tuple[str, ...] = ()
    sample: Literal["head", "random", "stratified"] = "head"
    seed: int = 0
    stratify_by: tuple[str, ...] = ()
    unique_groups: bool = False
    filter_fn: Callable[[Case], bool] | None = None
    weight: float = 1.0
    module: str | None = None

    @classmethod
    def from_header(cls, chosen: Benchmark, directory: Path, out: Path, header: Mapping[str, Any]) -> Selection:
        """Restore the selection used by scoring and comparison, including historic headers."""
        return cls(
            benchmark=chosen,
            directory=directory,
            out=out,
            split=None if header["split"] == "all" else header["split"],
            limit=int(header["limit"]),
            ids=header.get("ids"),
            repeats=int(header.get("repeats", 1)),
            exclude_ids=tuple(header.get("exclude_ids") or ()),
            sample=header.get("sample", "head"),
            seed=int(header.get("seed", 0)),
            stratify_by=tuple(header.get("stratify_by") or ()),
            unique_groups=bool(header.get("unique_groups", False)),
            weight=float(header.get("weight", 1.0)),
            module=header.get("module"),
        )

    def cases(self, directory: Path | None = None) -> list[Case]:
        """Resolve the complete selection before sharding, identically for every consumer."""
        return dataset.cases(
            directory or self.directory, None if self.split in ("", "all") else self.split,
            self.limit or 0, ids=self.ids, exclude_ids=self.exclude_ids or None,
            sample=self.sample, seed=self.seed, stratify_by=self.stratify_by,
            unique_groups=self.unique_groups, filter_fn=self.filter_fn,
        )


def shard_file(out: Path, shard: tuple[int, int] = (1, 1)) -> Path:
    return out / (RECORDS + (".jsonl" if shard == (1, 1) else f".{shard[0]}-of-{shard[1]}.jsonl"))


def prepare_run(
    sel: Selection,
    solver: Solver | None,
    *,
    http: bool = False,
    on_disclosure: Callable[[str], None] | None = None,
    plays: bool = True,
) -> tuple[dict[str, Any], list[Case], dict[tuple[str, int], str]]:
    """Admit and freeze before any trial. Callers hold the shard writer lease."""
    name = sel.benchmark.name
    if http and (sel.shard != (1, 1) or sel.baseline):
        raise ValueError("HTTP requires unsharded solver trials (no code-only baseline)")
    if http and not sel.solver_name:
        sel = dataclasses.replace(sel, solver_name="http-agent")
    frozen = plan.build_plan([sel], solver=solver, plays=plays)
    if frozen.refusals:
        raise Stopped("; ".join(r.reason for r in frozen.refusals))
    if on_disclosure is not None:
        for msg in frozen.disclosures:
            on_disclosure(msg)
    ids = [c.case_id for c in frozen.coordinates if not c.repeat]
    cases = dataset.cases(sel.directory, sel.split, ids=ids, shard=sel.shard)
    coordinates = {(c.case_id, c.repeat): c.coordinate_id for c in frozen.coordinates}
    expected = {c.case_id: c.case_digest for c in frozen.coordinates}
    if any(expected[c.id] != plan.case_digest(c) for c in cases):
        raise Mismatch(f"{name}: dataset changed during planning")
    if frozen.benchmarks[name] != dataset.manifest(sel.directory).items_sha256:
        raise Mismatch("dataset changed while planning")
    path = sel.out / "plan.json"
    with QuotaPool(1, lock_path=sel.out / ".plan.lock").acquire():
        if path.exists():
            plan.RunPlan.load(path).verify_matches(frozen)
        elif any(sel.out.glob("records*.jsonl")):
            raise Mismatch("existing records lack plan.json; choose a new output directory")
        header_ids = ids if sel.filter_fn is not None else sel.ids
        header_limit = 0 if sel.filter_fn is not None else (sel.limit or 0)
        header = write_or_verify_header(
            sel.out, sel.benchmark, frozen.solver, sel.directory, sel.split, header_limit, header_ids,
            repeats=sel.repeats, exclude_ids=sel.exclude_ids or None,
            sample="head" if sel.filter_fn is not None else sel.sample,
            seed=0 if sel.filter_fn is not None else sel.seed,
            stratify_by=() if sel.filter_fn is not None else sel.stratify_by,
            unique_groups=False if sel.filter_fn is not None else sel.unique_groups,
            weight=sel.weight, module=sel.module, frozen=frozen,
        )
        if not path.exists():
            frozen.save(path)
    rec_path = shard_file(sel.out, sel.shard)
    _mend(rec_path)
    for rec in load_all(rec_path):
        if coordinates.get(rec.attempt_key) != rec.coordinate_id or expected.get(rec.case) != rec.case_digest:
            raise Mismatch(f"{name}: record does not match frozen plan")
    if sel.benchmark.requires_playability and (blocked := frozen.unplayable.get(name)):
        done = finished_attempts(rec_path)
        for case in cases:
            if case.id in blocked:
                for rep in range(sel.repeats):
                    key = (case.id, rep)
                    if key not in done:
                        runner.append_record(rec_path, runner.build_record(
                            case, status=Status.UNPLAYABLE, repeat=rep, coordinate_id=coordinates[key],
                            error=f"{name}/{case.id} cannot run on this host", error_kind="HostUnavailable",
                        ))
    return header, cases, coordinates


def _unbound_selection(bench: Benchmark, *, ids: tuple[str, ...] | None = None, module: str | None = None) -> Selection:
    """Create an unbound `Selection` sentinel (`split=''`, `limit=None`, `repeats=0`) for spec merging."""
    return Selection(benchmark=bench, split="", limit=None, ids=ids, repeats=0, module=module)


def resolve_specs(
    specs: str | Path,
    registry: Mapping[str, Benchmark],
    suites: Mapping[str, Sequence[str]] | None = None,
) -> list[Selection]:
    """Parse `'all'`, `'@suite'`, a `.yaml`/`.yml`/`.json` suite file, `'pkg.mod:ATTR'`, or comma-separated specs into `Selection`s."""
    from .suite import SuiteConfig, load_benchmark_object, suite_file_path

    if isinstance(specs, Path):
        return SuiteConfig.load(specs).resolve(registry)
    cleaned = specs.strip()
    if cleaned.lower() == "all":
        return [_unbound_selection(b) for k, b in registry.items() if k != "planted"]
    known_suites: dict[str, list[str]] = {
        kind.value: [k for k, b in registry.items() if k != "planted" and b.task_kind is kind]
        for kind in TaskKind
    }
    if suites:
        known_suites.update({sname: list(members) for sname, members in suites.items()})

    order: list[str] = []
    by_name: dict[str, Selection] = {}

    def _merge(prev: Selection, entry: Selection, *, ids: tuple[str, ...] | None, limit: int | None) -> Selection:
        return Selection(
            benchmark=entry.benchmark,
            ids=ids,
            limit=limit,
            repeats=entry.repeats if entry.repeats else prev.repeats,
            split=entry.split if entry.split != "" else prev.split,
            exclude_ids=tuple(dict.fromkeys((*prev.exclude_ids, *entry.exclude_ids))),
            sample=entry.sample if entry.sample != "head" else prev.sample,
            seed=entry.seed if entry.seed else prev.seed,
            stratify_by=entry.stratify_by or prev.stratify_by,
            unique_groups=entry.unique_groups or prev.unique_groups,
            filter_fn=entry.filter_fn if entry.filter_fn is not None else prev.filter_fn,
            max_parallel=entry.max_parallel if entry.max_parallel is not None else prev.max_parallel,
            wall_seconds=entry.wall_seconds if entry.wall_seconds is not None else prev.wall_seconds,
            weight=entry.weight if entry.weight != 1.0 else prev.weight,
            role_bindings={**prev.role_bindings, **entry.role_bindings},
            role_specs={**prev.role_specs, **entry.role_specs},
            module=entry.module or prev.module,
        )

    def _add(entry: Selection) -> None:
        bname = entry.benchmark.name
        if bname not in by_name:
            order.append(bname)
            by_name[bname] = entry
            return
        prev = by_name[bname]
        if prev.ids is not None and entry.ids is not None:
            by_name[bname] = _merge(prev, entry, ids=tuple(dict.fromkeys((*prev.ids, *entry.ids))), limit=None)
        elif entry.ids is not None:
            by_name[bname] = _merge(prev, entry, ids=tuple(entry.ids), limit=None)
        elif prev.ids is None:
            by_name[bname] = _merge(prev, entry, ids=None, limit=entry.limit if entry.limit is not None else prev.limit)
        else:
            by_name[bname] = _merge(entry, prev, ids=tuple(prev.ids), limit=None)

    for raw in cleaned.split(","):
        part = raw.strip()
        if not part:
            continue
        if (file_path := suite_file_path(part)) is not None:
            for item in SuiteConfig.load(file_path).resolve(registry):
                _add(item)
            continue
        if part.startswith("@"):
            sname = part[1:].strip()
            if sname not in known_suites:
                raise KeyError(f"unknown suite '@{sname}'; known: {sorted('@' + k for k in known_suites)}")
            for bname in known_suites[sname]:
                if bname in registry:
                    _add(_unbound_selection(registry[bname]))
            continue
        if ":" in part:
            left, right = part.split(":", 1)
            if (
                left not in registry
                and all(seg.isidentifier() for seg in left.split("."))
                and all(seg.isidentifier() for seg in right.split("."))
                and ("." in left or left in sys.modules or importlib.util.find_spec(left) is not None)
            ):
                _add(_unbound_selection(load_benchmark_object(part), module=part))
                continue
            bname = left
            ids = tuple(cid.strip() for cid in right.split("+") if cid.strip())
            if not ids:
                raise ValueError(f"empty custom case id list in spec {part!r}")
        else:
            bname, ids = part, None
        if bname not in registry:
            raise KeyError(f"unknown benchmark {bname!r}; known: {sorted(registry)}")
        _add(_unbound_selection(registry[bname], ids=ids))
    if not order:
        raise ValueError("no benchmarks selected")
    return [by_name[name] for name in order]


def bind_selections(
    resolved: Sequence[Selection],
    data_root: Path,
    out_dir: Path,
    *,
    split: str | None = None,
    limit: int | None = None,
    repeats: int | None = None,
    default_split: str = "dev",
    default_limit: int = 10,
    default_repeats: int = 1,
    baseline: str = "",
    solver_name: str = "",
    config_digest: str = "",
    focal_model: str = "",
    role_bindings: Mapping[str, str] | None = None,
    allow_self_judging: bool = False,
) -> list[Selection]:
    """Bind `resolve_specs` / `SuiteConfig.resolve` outputs to disk paths and CLI override defaults."""
    root = Path(data_root).expanduser()
    out_base = Path(out_dir).expanduser()
    selections: list[Selection] = []
    for item in resolved:
        chosen = item.benchmark
        b_baseline = baseline if (baseline and baseline in chosen.baselines) else ""
        if baseline and not b_baseline:
            continue
        item_split = item.split if item.split not in ("", None) else ("all" if item.split is None else "")
        raw_split = (split if split is not None else (item_split or default_split)).strip().lower()
        if raw_split == "all":
            sel_split: str | None = None
        elif raw_split in dataset.SPLITS:
            sel_split = raw_split
        else:
            raise ValueError(f"split must be 'dev', 'heldout', 'vault', or 'all', got {raw_split!r}")
        sel_limit = 0 if item.ids is not None else (limit if limit is not None else (item.limit if item.limit is not None else default_limit))
        if sel_limit < 0:
            raise ValueError(f"limit must be >= 0, got {sel_limit}")
        sel_repeats = repeats if repeats is not None else (item.repeats if item.repeats else default_repeats)
        if sel_repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {sel_repeats}")
        selections.append(
            dataclasses.replace(
                item,
                directory=root / chosen.name,
                out=out_base / chosen.name,
                split=sel_split,
                limit=sel_limit,
                baseline=b_baseline,
                solver_name=solver_name,
                repeats=sel_repeats,
                config_digest=config_digest,
                focal_model=focal_model,
                role_bindings={**dict(item.role_bindings), **dict(role_bindings or {})},
                allow_self_judging=allow_self_judging,
            )
        )
    return selections


def _merge_role_client_bindings(sel: Selection, role_clients: Mapping[str, ModelClient] | None) -> Selection:
    if not role_clients:
        return sel
    merged = dict(sel.role_bindings)
    declared = {role.name for role in sel.benchmark.roles}
    for role_name, client in role_clients.items():
        client_model = str(getattr(client, "model_id", "") or "").strip()
        if not client_model:
            raise Misconfigured(f"role_clients[{role_name!r}] must define a non-empty model_id")
        if merged.get(role_name):
            if merged[role_name] != client_model:
                raise Misconfigured(
                    f"benchmark {sel.benchmark.name!r}: role {role_name!r} binding mismatch "
                    f"(role_bindings={merged[role_name]!r} != role_clients[{role_name!r}].model_id={client_model!r})"
                )
        elif role_name in declared:
            merged[role_name] = client_model
    return sel if merged == dict(sel.role_bindings) else dataclasses.replace(sel, role_bindings=merged)


def run_portfolio(
    selections: Sequence[Selection],
    solver: Solver | None,
    *,
    workers: int | None = None,
    on_workers: Callable[[int, str], None] | None = None,
    on_heartbeat: Callable[[Mapping[str, int], int, int], None] | None = None,
    patience: int = 30,
    retries: int = 0,
    retry_backoff: float = 1.0,
    on_record: Callable[[str, Record], None] | None = None,
    on_disclosure: Callable[[str], None] | None = None,
    sim_workers: int | None = None,
    baseline_cache: Path | None = None,
    sim_pool: pool.SimPool | None = None,
    role_clients: Mapping[str, ModelClient] | None = None,
    resource_pool: ReplicaPool | str | Path | Mapping[str, Any] | None = None,
    on: Lead | None = None,
    line: Line | None = None,
) -> dict[str, Tally]:
    """Execute a portfolio of `Selection`s through `engine.run_trials`, `pool.build_sim_pool`, and `resources`.

    `on` has machines run it instead, and `line` makes this process one of them (`fleet`)."""
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    if retry_backoff < 0.0:
        raise ValueError(f"retry_backoff must be >= 0, got {retry_backoff}")
    seen_names: set[str] = set()
    for sel in selections:
        if sel.benchmark.name in seen_names:
            raise ValueError(f"duplicate benchmark {sel.benchmark.name!r} in run_portfolio selections; merge case ids into one Selection")
        seen_names.add(sel.benchmark.name)

    base_roles = dict(role_clients) if role_clients is not None else dict(roles.current_role_clients())
    resolved_selections = [
        _merge_role_client_bindings(sel, {**base_roles, **dict(sel.role_clients or {})})
        for sel in selections
    ]
    lock_paths = [shard_file(s.out, s.shard).resolve().with_suffix(".lock") for s in resolved_selections]
    if len(set(lock_paths)) != len(lock_paths):
        raise ValueError("selections cannot share a record file")

    with contextlib.ExitStack() as stack:
        for lpath in sorted(lock_paths):
            stack.enter_context(QuotaPool(1, lock_path=lpath).acquire())
        stack.enter_context(roles.using_role_clients(role_clients))
        rpool, owns_rpool = resolve_resource_pool(resource_pool)
        if owns_rpool and rpool is not None:
            stack.callback(rpool.close)

        headers: dict[str, dict[str, Any]] = {}
        files: dict[str, Path] = {}
        cache_keys: dict[str, str] = {}
        prepared: list[tuple[Selection, Path, list[TrialJob], Counter[Status], int]] = []
        pool_entries: list[tuple[Benchmark, int, str, int]] = []

        for sel in resolved_selections:
            b = sel.benchmark
            if line is not None:
                line.expect(b.name, sel.out)
            header, cases, coords = prepare_run(sel, solver, on_disclosure=on_disclosure, plays=on is None)
            headers[b.name] = header
            rec_path = shard_file(sel.out, sel.shard)
            files[b.name] = rec_path
            if sel.baseline and baseline_cache is not None and sel.work_override is None and sel.shard == (1, 1) and sel.filter_fn is None:
                ckey = baseline_cache_key(
                    b, sel.baseline, sel.directory, sel.split, sel.limit or 0, sel.ids,
                    repeats=sel.repeats, exclude_ids=sel.exclude_ids or None, sample=sel.sample, seed=sel.seed,
                    stratify_by=sel.stratify_by, unique_groups=sel.unique_groups,
                )
                if ckey is not None:
                    cache_keys[b.name] = ckey
                    _seed_from_baseline_cache(baseline_cache, ckey, b, sel.baseline, header, cases, rec_path, coords)

            done = finished_attempts(rec_path)
            ended: Counter[Status] = Counter()
            jobs: list[TrialJob] = []
            selected = {c.id: c for c in cases}
            for key, coord_id in coords.items():
                cid, rep = key
                if cid not in selected:
                    continue
                if key in done:
                    ended[done[key]] += 1
                else:
                    case = selected[cid]
                    rkeys = tuple(b.resource_keys(case)) if b.resource_keys is not None else ()
                    qkey = str(b.keyed_quota_fn(case) or "") if b.keyed_quota_fn is not None else ""
                    jobs.append(
                        TrialJob(
                            bench=b.name, case=case, repeat=rep, coordinate_id=coord_id,
                            wall_timeout_s=sel.wall_seconds, resource_keys=rkeys, quota_key=qkey,
                        )
                    )
            prepared.append((sel, rec_path, jobs, ended, sum(ended.values())))
            if jobs and sel.work_override is None and on is None:
                mp = sel.max_parallel if sel.max_parallel is not None else b.max_parallel
                eff_c = min(len(jobs), mp) if mp > 0 else len(jobs)
                pool_entries.append((b, len(jobs), sel.baseline, eff_c))

        bench_roles: dict[tuple[str, str], ModelClient] = {
            (sel.benchmark.name, rname): client
            for sel in resolved_selections
            if sel.role_clients
            for rname, client in sel.role_clients.items()
        }
        sp_plan = pool.build_sim_pool(
            pool_entries,
            workers=workers,
            sim_workers=sim_workers,
            existing_pool=sim_pool,
            role_clients=base_roles,
            benchmark_role_clients=bench_roles or None,
            has_solver=solver is not None,
        )
        if sp_plan.owns_pool and sp_plan.sim_pool is not None:
            stack.callback(sp_plan.sim_pool.close)

        streams: list[TrialStream] = []
        for sel, rec_path, jobs, ended, res_n in prepared:
            b = sel.benchmark
            if sel.work_override is not None:
                work = sel.work_override
            elif sel.baseline or solver is not None:
                work = b.work_for(
                    solver,
                    data_root=sel.directory.parent,
                    baseline=sel.baseline,
                    scratch_root=sel.out / "workspaces",
                    sim_pool=sp_plan.sim_pool,
                    use_host_lease=False,
                )
            else:
                raise ValueError(f"selection {b.name!r} has no solver, baseline, or work_override")
            streams.append(
                TrialStream(
                    name=b.name,
                    records_path=rec_path,
                    work=work,
                    jobs=jobs,
                    ended=ended,
                    resumed=res_n,
                    weight=pool.estimated_trial_weight(b),
                    own_queue=b.own_queue,
                    max_parallel=b.max_parallel,
                    max_parallel_override=sel.max_parallel,
                    pool_group=sp_plan.group_by_bench.get(b.name),
                    has_keyed_quota=b.keyed_quota_fn is not None,
                    serial_lock_path=sel.directory.parent / ".locks" / f"{b.name}.lock",
                    role_clients=sel.role_clients,
                    data_dir=sel.directory.parent,
                )
            )

        if on is not None:
            return on.run(streams, retries=retries, retry_backoff=retry_backoff, on_record=on_record, on_workers=on_workers, on_heartbeat=on_heartbeat)
        result = engine.run_trials(
            streams,
            workers=workers,
            patience=patience,
            retries=retries,
            retry_backoff=retry_backoff,
            on_record=on_record,
            on_workers=on_workers,
            on_heartbeat=on_heartbeat,
            sim_pool=sp_plan.sim_pool,
            owns_sim_pool=sp_plan.owns_pool,
            sim_limit_max=sp_plan.resolved_sim,
            prior_sec_by_group=sp_plan.prior_sec_by_group,
            resource_pool=rpool,
            line=line,
        )

    if baseline_cache is not None:
        for sel in resolved_selections:
            ckey = cache_keys.get(sel.benchmark.name)
            if ckey is not None and result[sel.benchmark.name].complete:
                _store_to_baseline_cache(baseline_cache, ckey, sel.benchmark, sel.baseline, headers[sel.benchmark.name], files[sel.benchmark.name])
    return result
