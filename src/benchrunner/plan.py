"""Frozen content-addressed matrix planning, capability admission, and limit-headroom verification.

Expands `(benchmark × case × repeat)` into exact SHA-256 `Coordinate`s before any spend,
enforces solver capability admission and self-judging checks loudly as durable `Refusal`s,
and verifies harness wall timeouts never preempt benchmark step budgets.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import dataset, judge
from .dataset import Case
from .types import (
    Misconfigured,
    TaskKind,
    canonical_json,
    sequence_digest,
    supported_kinds_of,
)


def case_digest(case: Case) -> str:
    """Content-addressed SHA-256 of `case.payload` rejecting NaN/Infinity."""
    return hashlib.sha256(canonical_json(case.payload).encode("utf-8")).hexdigest()


def coordinate_id(
    benchmark_name: str,
    items_sha256: str,
    case_id: str,
    digest: str,
    solver_name: str,
    repeat: int,
    role_bindings: Mapping[str, str] = (),
) -> str:
    """Stable SHA-256 coordinate key; safe as a filename and immune to `--` or `/` in case IDs."""
    return sequence_digest(
        (
            benchmark_name,
            items_sha256,
            case_id,
            digest,
            solver_name,
            str(repeat),
            canonical_json(dict(sorted(dict(role_bindings).items()))),
        )
    )


class Mismatch(ValueError):
    """Run artifacts and their declared inputs disagree."""


class Coordinate(BaseModel):
    """One atomic unit of execution inside a frozen `RunPlan`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coordinate_id: str
    benchmark: str
    case_id: str
    case_digest: str
    repeat: int = 0
    seed: int = 0


class Refusal(BaseModel):
    """Durable plan-time refusal when a benchmark/solver/role pairing cannot run fairly."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    reason: str
    remedy: str = ""


class RunPlan(BaseModel):
    """Immutable frozen execution plan persisted before any billed spend."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    solver: str
    focal_model: str = ""
    repeats: int = 1
    role_bindings: dict[str, str] = {}
    benchmarks: dict[str, str] = {}
    """benchmark_name -> items_sha256."""
    coordinates: tuple[Coordinate, ...] = ()
    refusals: tuple[Refusal, ...] = ()
    disclosures: tuple[str, ...] = ()
    unplayable: dict[str, tuple[str, ...]] = {}
    # Keep the serialization (and execution digest) of existing plans unchanged.
    solver_profiles: dict[str, dict[str, str]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    environment_revisions: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
        try:
            tmp.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> RunPlan:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def execution_digest(self, header: Mapping[str, Any]) -> str:
        """Bind the human-readable selection and the exact matrix, including any unattempted work."""
        inputs = {key: val for key, val in header.items() if key != "execution_sha256"}
        return hashlib.sha256(canonical_json([inputs, self.model_dump(mode="json")]).encode()).hexdigest()

    @classmethod
    def for_run(cls, directory: Path, header: Mapping[str, Any]) -> RunPlan:
        path = directory / "plan.json"
        if not path.exists():
            raise Mismatch("missing frozen plan.json for run")
        frozen = cls.load(path)
        if "execution_sha256" not in header or frozen.execution_digest(header) != header["execution_sha256"]:
            raise Mismatch("run header and frozen plan no longer agree")
        if frozen.environment_revisions.get(header["benchmark"]) != header.get("environment_revision"):
            raise Mismatch("run header and frozen plan disagree on environment revision")
        return frozen

    def verify_matches(self, other: RunPlan) -> None:
        if self == other:
            return
        benches = sorted(set(self.benchmarks) | set(other.benchmarks))
        prefix = f"{', '.join(benches)}: " if benches else ""
        diffs: list[str] = []
        if self.benchmarks != other.benchmarks:
            if set(self.benchmarks) != set(other.benchmarks):
                diffs.append(f"benchmarks {sorted(self.benchmarks)} != {sorted(other.benchmarks)}")
            else:
                changed = [b for b in sorted(self.benchmarks) if self.benchmarks[b] != other.benchmarks[b]]
                diffs.append(f"dataset manifest changed for {', '.join(changed)}")
        if self.solver != other.solver:
            diffs.append(f"solver {self.solver!r} != {other.solver!r}")
        if self.focal_model != other.focal_model:
            diffs.append(f"focal_model {self.focal_model!r} != {other.focal_model!r}")
        if self.solver_profiles != other.solver_profiles:
            diffs.append("solver profiles differ")
        if self.environment_revisions != other.environment_revisions:
            diffs.append(f"environment revisions differ {self.environment_revisions} != {other.environment_revisions}")
        if self.repeats != other.repeats:
            diffs.append(f"repeats {self.repeats} != {other.repeats}")
        if self.role_bindings != other.role_bindings:
            diffs.append(f"role_bindings {self.role_bindings!r} != {other.role_bindings!r}")
        if self.coordinates != other.coordinates:
            old_cases = [(c.benchmark, c.case_id) for c in self.coordinates if not c.repeat]
            new_cases = [(c.benchmark, c.case_id) for c in other.coordinates if not c.repeat]
            old_digests = [(c.benchmark, c.case_id, c.case_digest) for c in self.coordinates if not c.repeat]
            new_digests = [(c.benchmark, c.case_id, c.case_digest) for c in other.coordinates if not c.repeat]
            if old_cases != new_cases:
                diffs.append(f"cases differ ({len(old_cases)} existing vs {len(new_cases)} requested)")
            elif old_digests != new_digests:
                diffs.append("case digests changed")
            elif len(self.coordinates) != len(other.coordinates):
                if self.repeats == other.repeats:
                    diffs.append(f"coordinates count {len(self.coordinates)} != {len(other.coordinates)}")
            elif not diffs:
                diffs.append("coordinate configuration changed")
        if self.refusals != other.refusals:
            diffs.append(f"refusals differ ({len(self.refusals)} vs {len(other.refusals)})")
        if self.disclosures != other.disclosures:
            diffs.append(f"disclosures differ ({len(self.disclosures)} vs {len(other.disclosures)})")
        if self.unplayable != other.unplayable:
            old_n = sum(len(v) for v in self.unplayable.values())
            new_n = sum(len(v) for v in other.unplayable.values())
            diffs.append(f"unplayable cases differ ({old_n} vs {new_n})")
        detail = f" ({'; '.join(diffs)})" if diffs else ""
        raise Mismatch(
            f"{prefix}plan drift on resume{detail}: "
            f"existing run_id={self.run_id[:12]} != requested run_id={other.run_id[:12]}"
        )


def verify_wall_headroom(
    wall_seconds: float,
    max_steps: int,
    per_step_seconds: float,
    *,
    factor: float = 1.5,
) -> str | None:
    """Ensure harness wall-clock timeout leaves >=`factor` headroom over a benchmark's step budget."""
    needed = max_steps * per_step_seconds * factor
    if wall_seconds < needed:
        return f"wall_seconds={wall_seconds:.1f}s < {factor:.1f}x step budget ({max_steps} * {per_step_seconds:.1f}s = {needed:.1f}s)"
    return None


def build_plan(
    selections: Sequence[Any],
    *,
    solver: Any | None = None,
    solver_name: str = "",
    focal_model: str = "",
    repeats: int | None = None,
    role_bindings: Mapping[str, str] | None = None,
    allow_self_judging: bool = False,
    wall_seconds: float | None = None,
    per_step_seconds: float = 0.0,
    plays: bool = True,
) -> RunPlan:
    """Freeze a content-addressed execution matrix, recording refusals instead of silently dropping arms.

    Without `plays`, other machines play it, and each checks that it is ready."""
    if repeats is not None and repeats < 1:
        raise ValueError("repeats must be >= 1")
    if len({s.benchmark.name for s in selections}) != len(selections):
        raise ValueError("duplicate benchmark in plan")
    default_name = solver_name or (solver.name if solver is not None else "custom")
    sname, model, bindings = default_name, focal_model, dict(role_bindings or {})
    supported = supported_kinds_of(solver) if solver is not None else None

    # Resolve trusted solver configuration before any simulator checks. Only the
    # selected binding enters its coordinates, so unrelated profiles can evolve.
    describe = getattr(solver, "configuration_for", None)
    profiles = {}
    if describe is not None:
        for selection in selections:
            benchmark = selection.benchmark
            if binding := describe(benchmark.name, TaskKind(benchmark.kind)):
                profiles[benchmark.name] = binding

    coords: list[Coordinate] = []
    refusals: list[Refusal] = []
    disclosures: list[str] = []
    unplayable_by_bench: dict[str, tuple[str, ...]] = {}
    bench_pins: dict[str, str] = {}
    environment_revisions: dict[str, str] = {}
    per_bench_roles: dict[str, dict[str, str]] = {}
    per_bench_repeats: dict[str, int] = {}

    for sel in selections:
        b = sel.benchmark
        sname = solver_name or sel.solver_name or (f"baseline:{sel.baseline}" if sel.baseline else default_name)
        model = focal_model or sel.focal_model or getattr(solver, "focal_model", "")
        bindings = dict(sel.role_bindings if role_bindings is None else role_bindings)
        wall = sel.wall_seconds if wall_seconds is None else wall_seconds
        step = per_step_seconds or sel.per_step_seconds
        kind = TaskKind(b.kind)
        count = repeats if repeats is not None else sel.repeats
        if count < 1:
            raise ValueError("repeats must be >= 1")
        if sel.baseline and sel.baseline not in b.baselines:
            raise KeyError(f"unknown baseline {sel.baseline!r} for {b.name}")
        if not sel.baseline and supported is not None and kind not in supported:
            refusals.append(
                Refusal(
                    benchmark=b.name,
                    reason=f"solver {sname!r} does not support modality {kind.value!r}",
                    remedy=f"implement solve_{kind.value}() on solver or exclude {b.name}",
                )
            )
            continue

        roles = getattr(b, "roles", ())
        if sel.baseline:
            roles = tuple(role for role in roles if role.grading)
        if roles:
            try:
                notes = judge.validate_role_bindings(
                    b.name,
                    model,
                    roles,
                    bindings,
                    allow_self_judging=allow_self_judging or sel.allow_self_judging,
                )
                disclosures.extend(d.message for d in notes)
            except (ValueError, judge.SelfJudgingError) as exc:
                refusals.append(
                    Refusal(
                        benchmark=b.name,
                        reason=str(exc),
                        remedy="bind distinct auxiliary role model(s) via role_bindings",
                    )
                )
                continue

        check_ready = getattr(b, "check_ready", None)
        if check_ready is not None and plays:
            try:
                with dataset.using_data_dir(sel.directory.parent):
                    check_ready()
            except Misconfigured as exc:
                refusals.append(
                    Refusal(
                        benchmark=b.name,
                        reason=str(exc),
                        remedy="install required optional simulator dependencies",
                    )
                )
                continue

        if kind is TaskKind.EPISODE and wall is not None and step > 0:
            shortfall = verify_wall_headroom(wall, b.max_ticks, step)
            if shortfall is not None:
                refusals.append(
                    Refusal(
                        benchmark=b.name,
                        reason=shortfall,
                        remedy="increase wall_seconds so harness timeout cannot preempt benchmark step budget",
                    )
                )
                continue

        snap = dataset.snapshot(sel.directory)
        m = dataset.manifest(snap)
        if m.name != b.name or dataset.sha256(snap / dataset.ITEMS) != m.items_sha256:
            raise ValueError(f"{b.name}: dataset does not match its manifest")
        sel_exclude = tuple(sel.exclude_ids or ())
        sel_sample = sel.sample
        sel_seed = int(sel.seed)
        sel_stratify = tuple(getattr(sel, "stratify_by", ()) or ())
        sel_unique = bool(getattr(sel, "unique_groups", False))
        identity = {
            "solver": sname,
            "baseline": sel.baseline,
            "configuration": sel.config_digest or getattr(solver, "config_digest", ""),
            "shards": sel.shard[1],
            "wall_seconds": wall,
            "per_step_seconds": step,
            "max_ticks": b.max_ticks,
            "focal_model": model,
            "split": sel.split,
            "sample": sel_sample,
            "seed": sel_seed,
            "exclude_ids": list(sel_exclude),
            "roles": dict(sorted(bindings.items())),
        }
        if b.environment_revision:
            environment_revisions[b.name] = b.environment_revision
            identity["environment_revision"] = b.environment_revision
        if profiles.get(b.name):
            identity["solver_profile"] = profiles[b.name]
        if sel_stratify:
            identity["stratify_by"] = list(sel_stratify)
        if sel_unique:
            identity["unique_groups"] = True
        if sel.baseline:
            identity["aux"] = dataset.aux_digest(snap)
        arm = canonical_json(identity)
        bench_pins[b.name] = m.items_sha256
        per_bench_roles[b.name] = dict(sorted(bindings.items()))
        per_bench_repeats[b.name] = count
        cases = sel.cases(snap)
        measurable_here = getattr(b, "measurable_here", None)
        if measurable_here is not None and cases:
            bench_unplayable: list[str] = []
            skip_playability = False
            with dataset.using_data_dir(sel.directory.parent):
                for case in cases:
                    try:
                        if not measurable_here(case, None):
                            bench_unplayable.append(case.id)
                    except (TypeError, KeyError, AttributeError):
                        skip_playability = True
                        break
            if not skip_playability and bench_unplayable:
                unplayable_by_bench[b.name] = tuple(bench_unplayable)
                preview = ", ".join(bench_unplayable[:4]) + (
                    f" +{len(bench_unplayable) - 4} more" if len(bench_unplayable) > 4 else ""
                )
                disclosures.append(
                    f"{b.name}: {len(bench_unplayable)}/{len(cases)} case(s) unplayable on this host ({preview})"
                )
        for case in cases:
            cdig = case_digest(case)
            base_seed = int(case.payload.get("seed", 0))
            for rep in range(count):
                cid = coordinate_id(b.name, m.items_sha256, case.id, cdig, arm, rep, bindings)
                coords.append(
                    Coordinate(
                        coordinate_id=cid,
                        benchmark=b.name,
                        case_id=case.id,
                        case_digest=cdig,
                        repeat=rep,
                        seed=base_seed,
                    )
                )

    if len(selections) != 1:
        sname = default_name
        model = focal_model or next((s.focal_model for s in selections if s.focal_model), getattr(solver, "focal_model", ""))
        if role_bindings is not None:
            bindings = dict(role_bindings)
        else:
            # Preserve shared or benchmark-qualified role bindings cleanly across multi-benchmark plans.
            flat: dict[str, str] = {}
            for bname, rb in sorted(per_bench_roles.items()):
                for rname, rmodel in rb.items():
                    if rname not in flat:
                        flat[rname] = rmodel
                    elif flat[rname] != rmodel:
                        flat[f"{bname}.{rname}"] = rmodel
            bindings = flat
    identity_doc = {
        "solver": sname,
        "focal_model": model,
        "repeats": per_bench_repeats,
        "role_bindings": per_bench_roles,
        "benchmarks": bench_pins,
        "coordinates": [c.coordinate_id for c in coords],
    }
    if environment_revisions:  # Bind even a selection with zero coordinates.
        identity_doc["environment_revisions"] = environment_revisions
    rid = hashlib.sha256(canonical_json(identity_doc).encode("utf-8")).hexdigest()
    return RunPlan(
        run_id=rid,
        solver=sname,
        focal_model=model,
        repeats=repeats or max((s.repeats for s in selections), default=1),
        role_bindings=bindings,
        benchmarks=bench_pins,
        coordinates=tuple(coords),
        refusals=tuple(refusals),
        disclosures=tuple(disclosures),
        unplayable=unplayable_by_bench,
        solver_profiles=profiles,
        environment_revisions=environment_revisions,
    )
