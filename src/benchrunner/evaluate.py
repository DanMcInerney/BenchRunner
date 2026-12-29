"""Evaluation, grading, baseline caching, portfolio comparisons, autopsy, and offline self-checks."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import math
import os
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from . import artifacts, audit, dataset, engine, grades, plan, roles, score
from .audit import Audit
from .dataset import Case
from .plan import Mismatch
from .resources import QuotaPool, ReplicaPool
from .runner import Record, _mend, finished_attempts, load_all
from .types import GRADABLE, Misconfigured, ModelClient, Solver, TaskKind

if TYPE_CHECKING:
    from .benchmark import Benchmark, Selection

RECORDS, HEADER = "records", "run.json"


def _callable_fingerprint(root_objs: Sequence[Any]) -> str | None:
    """Content hash of the source files and identity of pure-code callables (or `None` if unhashable)."""
    files: dict[str, bytes] = {}
    identities: list[str] = []
    primitives: list[tuple[str, Any]] = []
    seen_ids: set[int] = set()
    stack: list[tuple[Any, int]] = [(obj, 0) for obj in root_objs if obj is not None]

    def _record_val(label: str, val: Any, depth: int) -> None:
        if isinstance(val, (bool, int, float, str, type(None))):
            primitives.append((label, val))
        elif isinstance(val, (tuple, frozenset)) and all(isinstance(x, (bool, int, float, str, type(None))) for x in val):
            primitives.append((label, tuple(sorted(val, key=repr)) if isinstance(val, frozenset) else val))
        elif callable(val):
            stack.append((val, depth + 1))

    while stack:
        obj, depth = stack.pop()
        if obj is None or id(obj) in seen_ids:
            continue
        seen_ids.add(id(obj))
        if isinstance(obj, functools.partial):
            stack.append((obj.func, depth))
            for idx, arg in enumerate(obj.args):
                _record_val(f"partial_arg_{idx}", arg, depth)
            for k, v in sorted((obj.keywords or {}).items()):
                _record_val(f"partial_kw_{k}", v, depth)
            continue
        if (wrapped := getattr(obj, "__wrapped__", None)) is not None and wrapped is not obj:
            stack.append((wrapped, depth))
        target = getattr(obj, "__func__", obj)
        mod = getattr(target, "__module__", "")
        qual = getattr(target, "__qualname__", getattr(type(target), "__qualname__", ""))
        line = getattr(getattr(target, "__code__", None), "co_firstlineno", 0)
        identities.append(f"{mod}:{qual}:{line}")
        src_path: str | None = None
        for probe in (target, type(target)):
            try:
                src_path = inspect.getsourcefile(probe) or inspect.getfile(probe)
                if src_path:
                    break
            except (TypeError, OSError):
                continue
        if src_path is None or not (resolved := Path(src_path).resolve()).is_file():
            if depth == 0:
                return None
            continue
        pkg_root = Path(__file__).resolve().parent
        try:
            key_path = "benchrunner/" + resolved.relative_to(pkg_root).as_posix()
        except ValueError:
            key_path = f"{mod}:{resolved.name}"
        if key_path not in files:
            files[key_path] = resolved.read_bytes()
        if depth < 2:
            if dataclasses.is_dataclass(target) and not isinstance(target, type):
                for f in dataclasses.fields(target):
                    _record_val(f"{qual}.{f.name}", getattr(target, f.name), depth)
            defaults: dict[Any, Any] = dict(enumerate(getattr(target, "__defaults__", None) or ()))
            defaults.update(getattr(target, "__kwdefaults__", None) or {})
            for key, val in defaults.items():
                _record_val(f"{qual}.default.{key}", val, depth)
            closure, code = getattr(target, "__closure__", None), getattr(target, "__code__", None)
            if closure and code is not None:
                for cname, cell in zip(code.co_freevars, closure, strict=False):
                    try:
                        val = cell.cell_contents
                    except ValueError:
                        continue
                    _record_val(f"{qual}.{cname}", val, depth)
    if not files:
        return None
    hasher = hashlib.blake2b(digest_size=16)
    for ident in sorted(identities):
        hasher.update(ident.encode("utf-8") + b"\x00")
    for k, v in sorted(primitives, key=lambda kv: (kv[0], repr(kv[1]))):
        hasher.update(f"{k}={v!r}".encode() + b"\x00")
    for fpath in sorted(files):
        hasher.update(fpath.encode("utf-8") + b"\x00" + files[fpath] + b"\x00")
    return hasher.hexdigest()


def baseline_cache_key(
    benchmark: Benchmark,
    baseline: str,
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
) -> str | None:
    """Content-addressed cache key for a deterministic pure-code baseline run (or `None` when not cacheable)."""
    from .benchmark import run_header

    if not baseline or baseline not in benchmark.baselines:
        return None
    src_fp = _callable_fingerprint([benchmark.baselines[baseline], benchmark.make_env, benchmark.read, benchmark.grade])
    if src_fp is None:
        return None
    hdr = run_header(
        benchmark, f"baseline:{baseline}", directory, split, limit, ids,
        repeats=repeats, exclude_ids=exclude_ids, sample=sample, seed=seed,
        stratify_by=stratify_by, unique_groups=unique_groups,
    )
    payload = json.dumps({"header": hdr, "source": src_fp}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=12).hexdigest()


def _seed_from_baseline_cache(
    cache_root: Path,
    cache_key: str,
    benchmark: Benchmark,
    baseline: str,
    header: Mapping[str, Any],
    cases: Sequence[Case],
    rec_path: Path,
    coordinates: Mapping[tuple[str, int], str],
) -> None:
    cache_dir = cache_root.expanduser() / benchmark.name / baseline / cache_key
    cache_hdr_path, cache_rec_path = cache_dir / HEADER, cache_dir / f"{RECORDS}.jsonl"
    if not cache_hdr_path.is_file() or not cache_rec_path.is_file():
        return
    with QuotaPool(1, lock_path=cache_dir.parent / f".{cache_key}.lock").acquire():
        if not cache_hdr_path.is_file() or not cache_rec_path.is_file():
            return
        try:
            if json.loads(cache_hdr_path.read_text(encoding="utf-8")) != dict(header):
                return
        except Exception:
            return
        _mend(rec_path)
        existing = finished_attempts(rec_path)
        wanted = {c.id: plan.case_digest(c) for c in cases}
        latest = {rec.attempt_key: rec for rec in load_all(cache_rec_path)}
        to_copy = [
            rec for rec in latest.values()
            if wanted.get(rec.case) == rec.case_digest
            and coordinates.get(rec.attempt_key) == rec.coordinate_id
            and rec.status in GRADABLE
            and rec.attempt_key not in existing
        ]
        if not to_copy:
            return
        artifacts.copy_referenced_artifacts(to_copy, cache_dir, rec_path.parent)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        with rec_path.open("a", encoding="utf-8") as handle:
            for rec in to_copy:
                handle.write(rec.model_dump_json() + "\n")
            handle.flush()


def _store_to_baseline_cache(
    cache_root: Path, cache_key: str, benchmark: Benchmark, baseline: str, header: Mapping[str, Any], rec_path: Path
) -> None:
    if not rec_path.is_file():
        return
    cache_dir = cache_root.expanduser() / benchmark.name / baseline / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    with QuotaPool(1, lock_path=cache_dir.parent / f".{cache_key}.lock").acquire():
        artifacts.copy_referenced_artifacts(load_all(rec_path), rec_path.parent, cache_dir)
        raw_records = rec_path.read_bytes()
        tmp_rec = cache_dir / f".{RECORDS}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_hdr = cache_dir / f".{HEADER}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_rec.write_bytes(raw_records)
        os.replace(tmp_rec, cache_dir / f"{RECORDS}.jsonl")
        tmp_hdr.write_text(json.dumps(dict(header), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_hdr, cache_dir / HEADER)


def records(out: Path) -> dict[str, Record]:
    found: dict[str, Record] = {}
    for path in sorted(out.glob(RECORDS + "*.jsonl")):
        for rec in load_all(path):
            found[rec.case] = rec
    return found


def all_records(out: Path) -> list[Record]:
    found: list[Record] = []
    for path in sorted(out.glob(RECORDS + "*.jsonl")):
        found.extend(load_all(path))
    return found


def belongs(benchmark: Benchmark, directory: Path, out: Path, *, regrade: bool = False) -> bool:
    header = json.loads((out / HEADER).read_text(encoding="utf-8"))
    m = dataset.manifest(directory)
    return (
        header["benchmark"] == benchmark.name == m.name
        and header["items_sha256"] == m.items_sha256 == dataset.sha256(directory / dataset.ITEMS)
        and (regrade or header.get("key_sha256", m.key_sha256) == m.key_sha256)
        and m.key_sha256 == dataset.sha256(directory / dataset.KEY)
    )


def _verified_run(benchmark: Benchmark, directory: Path, out: Path, header: Mapping[str, Any]) -> tuple[list[Case], list[Record], plan.RunPlan]:
    """Verify the original execution matrix against its frozen plan before scoring (requires plan.json)."""
    from .benchmark import Selection

    frozen = plan.RunPlan.for_run(out, header)
    cases = Selection.from_header(benchmark, directory, out, header).cases()
    attempts = all_records(out)
    repeats = header.get("repeats", 1)
    digests = {c.id: plan.case_digest(c) for c in cases}
    expected = [(cid, rep) for cid in digests for rep in range(repeats)]
    coords = {(c.case_id, c.repeat): c for c in frozen.coordinates}
    if (
        frozen.refusals
        or frozen.solver != header["solver"]
        or frozen.repeats != repeats
        or frozen.benchmarks != {header["benchmark"]: header["items_sha256"]}
        or len(coords) != len(frozen.coordinates)
        or list(coords) != expected
        or any(c.benchmark != header["benchmark"] or c.case_digest != digests[c.case_id] for c in coords.values())
    ):
        raise Mismatch("case selection differs from frozen plan")
    for rec in attempts:
        coord = coords.get(rec.attempt_key)
        if coord is None or coord.coordinate_id != rec.coordinate_id or coord.case_digest != rec.case_digest:
            raise Mismatch("attempt outside frozen plan or changed payload")
    return cases, attempts, frozen


def _grade_run(
    benchmark: Benchmark,
    directory: Path,
    out: Path,
    *,
    grade_workers: int,
    regrade: bool = False,
    audit_cache: dict[tuple, Audit] | None = None,
    role_clients: Mapping[str, ModelClient] | None = None,
) -> score.Scored:
    header = json.loads((out / HEADER).read_text(encoding="utf-8"))
    data_root = directory.parent
    for name in (dataset.KEY, dataset.ITEMS, dataset.MANIFEST):
        (directory / name).stat()
    directory = dataset.snapshot(directory)
    if not belongs(benchmark, directory, out, regrade=regrade):
        raise Mismatch(f"{out} was run on different cases or keys than {directory} now holds")
    cases, attempts, frozen = _verified_run(benchmark, directory, out, header)
    active_clients = role_clients if role_clients is not None else roles.current_role_clients()
    if active_clients:
        for role in benchmark.roles:
            if role.grading and role.name in active_clients and role.name in frozen.role_bindings:
                client_model = str(getattr(active_clients[role.name], "model_id", "") or "").strip()
                if not client_model:
                    raise Misconfigured(f"{benchmark.name}: grading role {role.name!r} client must define a non-empty model_id")
                if client_model != frozen.role_bindings[role.name]:
                    raise Misconfigured(
                        f"{benchmark.name}: grading role {role.name!r} client model {client_model!r} "
                        f"does not match frozen plan binding {frozen.role_bindings[role.name]!r}"
                    )
    key_sha = dataset.manifest(directory).key_sha256
    grade_sources = [benchmark.grade]
    if benchmark.task_kind is TaskKind.CLOSED:
        from . import closed

        grade_sources.append(closed.probabilities)
    fp = _callable_fingerprint(grade_sources)
    judges = {role.name: frozen.role_bindings[role.name] for role in benchmark.roles if role.grading and role.name in frozen.role_bindings}
    revision = hashlib.sha256(
        json.dumps([key_sha, benchmark.metric, fp, repr(benchmark.scale), repr(benchmark.upstream), benchmark.grading_revision, judges], sort_keys=True).encode()
    ).hexdigest()
    answers = dataset.key(directory)
    judge_cache_path = (out / "judge_cache.sqlite") if out.is_dir() else None

    with roles.using_role_clients(role_clients, cache_path=judge_cache_path):
        def grade(case: Case, output: Any, answer: Any) -> Mapping[str, float]:
            hydrated = artifacts.resolve_value(output, out)
            with dataset.using_data_dir(data_root):
                return benchmark.grade(case, hydrated, answer)

        def summary(shown: Sequence[Case], golds: Mapping[str, Any], records: Mapping[str, Record]) -> Mapping[str, float]:
            return benchmark.summary(shown, golds, {cid: artifacts.resolve_record(rec, out) for cid, rec in records.items()})

        with QuotaPool(1, lock_path=out / ".grade.lock").acquire():
            book = grades.GradeBook(
                revision=revision,
                header=header,
                key_sha256=key_sha,
                metric=benchmark.metric,
                higher_is_better=benchmark.scale.higher_is_better,
                kind=benchmark.task_kind.value,
            )
            if fp and not regrade and (out / "grades" / f"{revision}.json").exists():
                book.results = grades.GradeBook.load(out, revision).results
            result = score.scored(
                cases, answers, {}, grade, benchmark.metric,
                summary=summary if benchmark.summary else None, all_attempts=attempts, repeats=header.get("repeats", 1),
                grade_workers=grade_workers, scale=benchmark.scale, book=book,
            )
            audit_result = None
            if benchmark.audit and cases and audit_cache is not None:
                key = (header["items_sha256"], key_sha, tuple(c.id for c in cases))
                if key not in audit_cache:
                    audit_cache[key] = benchmark.audit(cases, answers)
                audit_result = audit_cache[key]
            disclosures = frozen.disclosures + ((benchmark.scorer_note,) if benchmark.scorer_note else ())
            environment_revision = header.get("environment_revision", "")
            if benchmark.environment_revision and not environment_revision:
                disclosures += ("Legacy run with no recorded environment revision.",)
            book.publish(out)
            return dataclasses.replace(
                result, disclosures=disclosures, grading_revision=revision, environment_revision=environment_revision, audit=audit_result,
            )


def judged(
    benchmark: Benchmark,
    directory: Path,
    out: Path,
    *,
    grade_workers: int = 1,
    regrade: bool = False,
    role_clients: Mapping[str, ModelClient] | None = None,
) -> score.Scored:
    """Grade one run, reusing only verified results of this revision."""
    return _grade_run(benchmark, directory, out, grade_workers=grade_workers, regrade=regrade, role_clients=role_clients)


def _effective_floor(scale: score.Scale, scale_floor: float | None, audit_floor: float | None) -> float | None:
    return score.effective_floor(scale, scale_floor, audit_floor)


def _grade_parallel[T, R](items: Sequence[T], fn: Callable[[T, int], R], grade_workers: int) -> list[R]:
    n = len(items)
    if n == 0:
        return []
    total = max(1, int(grade_workers))
    if n == 1 or total <= 1:
        return [fn(item, total) for item in items]
    outer = min(n, total)
    inner = max(1, total // outer)
    parent_ctx = copy_context()
    with ThreadPoolExecutor(max_workers=outer, thread_name_prefix="benchrunner-grade") as ex:
        return [fut.result() for fut in [ex.submit(parent_ctx.copy().run, fn, item, inner) for item in items]]


def _portfolio_row(benchmark: Benchmark, sc: score.Scored, *, weight: float = 1.0) -> score.PortfolioRow:
    scale = benchmark.scale
    floor = _effective_floor(scale, scale.floor, sc.audit.floor if sc.audit else None)
    return score.PortfolioRow(benchmark.area, benchmark.name, benchmark.metric, sc, scale, floor, weight=weight)


def portfolio_rows(
    selections: Sequence[Selection], *, grade_workers: int = 1, role_clients: Mapping[str, ModelClient] | None = None
) -> list[score.PortfolioRow]:
    base_roles = dict(role_clients) if role_clients is not None else None

    def _one(sel: Selection, inner_workers: int) -> score.PortfolioRow:
        sel_clients = {**(base_roles or {}), **dict(sel.role_clients or {})} if (base_roles is not None or sel.role_clients) else None
        sc = _grade_run(sel.benchmark, sel.directory, sel.out, grade_workers=inner_workers, audit_cache={}, role_clients=sel_clients)
        return _portfolio_row(sel.benchmark, sc, weight=sel.weight)

    return _grade_parallel(selections, _one, grade_workers)


def portfolio_table(
    selections: Sequence[Selection], *, grade_workers: int = 1, role_clients: Mapping[str, ModelClient] | None = None
) -> str:
    return score.portfolio_report(portfolio_rows(selections, grade_workers=grade_workers, role_clients=role_clients))


def _shared_paired_ids(a: score.Scored, b: score.Scored, metric: str) -> list[str]:
    if a.repeats != b.repeats:
        return []
    paired: list[str] = []
    for cid in sorted(a.values.keys() & b.values.keys()):
        if a.case_digests.get(cid) != b.case_digests.get(cid):
            continue
        if a.repeats > 1 and (a.repeat_values or b.repeat_values):
            rows = zip(a.repeat_values.get(cid, ()), b.repeat_values.get(cid, ()), strict=False)
            if not any(ra and rb and metric in ra and metric in rb for ra, rb in rows):
                continue
        paired.append(cid)
    return paired


def compare_portfolios(
    sels_a: Sequence[Selection],
    sels_b: Sequence[Selection],
    *,
    grade_workers: int = 1,
    crv_delta: float = -0.05,
    alpha: float = 0.05,
    overlap_threshold: float = 0.75,
    draws: int = 2000,
    seed: int = 0,
    role_clients: Mapping[str, ModelClient] | None = None,
) -> score.PortfolioComparison:
    """Grade and compare two portfolios in parallel with shared `audit.floor` over paired cases."""
    by_a: dict[str, Selection] = {}
    for sel in sels_a:
        if sel.benchmark.name in by_a:
            raise ValueError(f"duplicate benchmark {sel.benchmark.name!r} in sels_a")
        by_a[sel.benchmark.name] = sel
    by_b: dict[str, Selection] = {}
    for sel in sels_b:
        if sel.benchmark.name in by_b:
            raise ValueError(f"duplicate benchmark {sel.benchmark.name!r} in sels_b")
        by_b[sel.benchmark.name] = sel

    shared_names = set(by_a) & set(by_b)
    jobs = [
        (side, sel, not (sel.benchmark.name in shared_names and sel.benchmark.audit is not None))
        for side, sels in (("a", sels_a), ("b", sels_b))
        for sel in sels
    ]
    base_roles = dict(role_clients) if role_clients is not None else None

    def _grade_one(job: tuple[str, Selection, bool], inner_workers: int) -> tuple[str, str, score.Scored]:
        side, sel, need_audit = job
        sel_clients = {**(base_roles or {}), **dict(sel.role_clients or {})} if (base_roles is not None or sel.role_clients) else None
        sc = _grade_run(
            sel.benchmark, sel.directory, sel.out, grade_workers=inner_workers,
            audit_cache={} if need_audit else None, role_clients=sel_clients,
        )
        return side, sel.benchmark.name, sc

    scored_a: dict[str, score.Scored] = {}
    scored_b: dict[str, score.Scored] = {}
    for side, bname, sc in _grade_parallel(jobs, _grade_one, grade_workers):
        (scored_a if side == "a" else scored_b)[bname] = sc

    shared_audit_names = [b for b in sorted(shared_names) if by_a[b].benchmark.audit is not None or by_b[b].benchmark.audit is not None]

    def _audit_one(bname: str, _inner: int) -> tuple[str, Audit | None, Audit | None]:
        sel_a, sel_b = by_a[bname], by_b[bname]
        if (sel_a.benchmark.metric, sel_a.benchmark.scale, sel_a.benchmark.area) != (sel_b.benchmark.metric, sel_b.benchmark.scale, sel_b.benchmark.area):
            return bname, None, None
        shared_ids = _shared_paired_ids(scored_a[bname], scored_b[bname], sel_a.benchmark.metric)
        if not shared_ids:
            return bname, None, None
        fa, fb = sel_a.benchmark.audit, sel_b.benchmark.audit
        snap_a = dataset.snapshot(sel_a.directory) if fa is not None else None
        snap_b = dataset.snapshot(sel_b.directory) if fb is not None else None
        if fa is not None and fa == fb and snap_a is not None and snap_b is not None and snap_a.resolve() == snap_b.resolve():
            shared_aud = fa(dataset.cases(snap_a, split=None, limit=0, ids=shared_ids), dataset.key(snap_a))
            return bname, shared_aud, shared_aud
        aud_a = fa(dataset.cases(snap_a, split=None, limit=0, ids=shared_ids), dataset.key(snap_a)) if (fa and snap_a) else None
        aud_b = fb(dataset.cases(snap_b, split=None, limit=0, ids=shared_ids), dataset.key(snap_b)) if (fb and snap_b) else None
        return bname, aud_a, aud_b

    for bname, aud_a, aud_b in _grade_parallel(shared_audit_names, _audit_one, grade_workers):
        if aud_a is not None:
            scored_a[bname] = dataclasses.replace(scored_a[bname], audit=aud_a)
        if aud_b is not None:
            scored_b[bname] = dataclasses.replace(scored_b[bname], audit=aud_b)

    rows_a = [_portfolio_row(sel.benchmark, scored_a[sel.benchmark.name], weight=sel.weight) for sel in sels_a]
    rows_b = [_portfolio_row(sel.benchmark, scored_b[sel.benchmark.name], weight=sel.weight) for sel in sels_b]
    return score.portfolio_compare(rows_a, rows_b, crv_delta=crv_delta, alpha=alpha, overlap_threshold=overlap_threshold, draws=draws, seed=seed)


def _run_labels(outs: Sequence[Path]) -> list[str]:
    parts = [out.parts for out in outs]
    depths = [1 if p else 0 for p in parts]
    while True:
        labels = [Path(*parts[i][-depths[i]:]).as_posix() if parts[i] else (str(outs[i]) or ".") for i in range(len(outs))]
        groups: dict[str, list[int]] = defaultdict(list)
        for i, label in enumerate(labels):
            groups[label].append(i)
        expanded = False
        for idxs in groups.values():
            if len(idxs) > 1 and any(depths[i] < len(parts[i]) for i in idxs):
                for i in idxs:
                    if depths[i] < len(parts[i]):
                        depths[i] += 1
                expanded = True
        if not expanded:
            break
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    used = {label for label, idxs in groups.items() if len(idxs) == 1}
    resolved = list(labels)
    for label, idxs in groups.items():
        if len(idxs) <= 1:
            continue
        for rank, i in enumerate(idxs, 1):
            while (cand := f"{label}#{rank}") in used:
                rank += 1
            used.add(cand)
            resolved[i] = cand
    return resolved


def table(
    benchmark: Benchmark, directory: Path, outs: Sequence[Path], *, grade_workers: int = 1, role_clients: Mapping[str, ModelClient] | None = None
) -> str:
    audits: dict[tuple, Audit] = {}
    runs = {
        label: _grade_run(benchmark, directory, out, grade_workers=grade_workers, audit_cache=audits, role_clients=role_clients)
        for label, out in zip(_run_labels(outs), outs, strict=True)
    }
    return score.report(runs, benchmark.metric, scale=benchmark.scale)


def _episode_trace_line(output: Any) -> str | None:
    if not isinstance(output, Mapping) or "trace" not in output:
        return None
    raw_trace = output.get("trace")
    trace = raw_trace if isinstance(raw_trace, list) else []
    ticks = int(output.get("ticks", len(trace)))
    raw_score = output.get("score")
    choices = [str(row.get("choice", "")) for row in trace if isinstance(row, Mapping)]
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else {}
    non_finite_up = [k for k, v in upstream.items() if isinstance(v, int | float) and not math.isfinite(float(v))]
    flags = [
        *(["ZERO_TICKS"] if ticks == 0 else []),
        *(["NON_FINITE_SCORE"] if not (isinstance(raw_score, int | float) and math.isfinite(float(raw_score))) else []),
        *([f"NON_FINITE_UPSTREAM={','.join(sorted(non_finite_up))}"] if non_finite_up else []),
    ]
    flag_txt = f"  flags=[{', '.join(flags)}]" if flags else ""
    return (
        f"raw episode_summary: ticks={ticks} trace_len={len(trace)} score={raw_score} "
        f"success={bool(output.get('success', False))} unique_choices={len(set(choices))} "
        f"first={choices[0] if choices else '-'!r} last={choices[-1] if choices else '-'!r}{flag_txt}"
    )


def _summarize_artifact_refs(value: Any) -> Any:
    if (ref := artifacts.parse_artifact_ref(value)) is not None:
        size = f", {ref.bytes} bytes" if ref.bytes is not None else ""
        return f"<artifact {ref.path}{size}>"
    if isinstance(value, Mapping):
        return {k: _summarize_artifact_refs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_summarize_artifact_refs(v) for v in value]
    return value


def _format_autopsy_output(output: Any) -> str:
    if isinstance(output, Mapping) and isinstance(output.get("trace"), list) and len(output["trace"]) > 10:
        trace = output["trace"]
        compact = {
            **{k: _summarize_artifact_refs(v) for k, v in output.items() if k != "trace"},
            "trace_preview": [*trace[:3], {"omitted_steps": len(trace) - 6}, *trace[-3:]],
        }
        return json.dumps(compact)
    return json.dumps(_summarize_artifact_refs(output))


def autopsy(benchmark: Benchmark, directory: Path, out: Path, case: str) -> str:
    """Inspect one trial (or all repeats) line by line: ground truth, 3-axis status, output, grade, and exchanges."""
    if not belongs(benchmark, directory, out):
        raise Mismatch("autopsy requires matching data and answer keys")
    header = json.loads((out / HEADER).read_text(encoding="utf-8"))
    if header.get("split") != "dev":
        raise ValueError("individual autopsy is available for development runs only")
    cases, recs, _ = _verified_run(benchmark, directory, out, header)
    found = {each.id: each for each in cases}
    if case not in found:
        raise KeyError(f"benchmark {benchmark.name!r} has no case {case!r}")
    lines = [f"case {case}  split {found[case].split}" + (f"  group {found[case].group}" if found[case].group else "")]
    by_rep = {rec.repeat: rec for rec in recs if rec.case == case}
    if not by_rep:
        return "\n".join([*lines, "no record: this run has not worked the case"])
    answer = dataset.key(directory)[case]
    book = grades.GradeBook.load(out) if (out / "grades.current").is_file() else None
    if book and book.key_sha256 and book.key_sha256 != dataset.manifest(directory).key_sha256:
        raise Mismatch("autopsy grading key differs from dataset")
    attempts = [by_rep[r] for r in sorted(by_rep)]
    if len(attempts) > 1:
        lines.append(f"repeats: {len(attempts)} attempt(s)")
    for record in attempts:
        if len(attempts) > 1:
            lines.append(f"=== repeat {record.repeat} ===")
        lines.append(
            f"ended {record.status.value} (cleanup={record.cleanup_status.value}, term={record.termination.value}) "
            f"in {record.seconds:.2f} s: {record.usage.requests} requests, {record.usage.cache_hits} cached"
        )
        if (tries := sum(rec.attempt_key == record.attempt_key for rec in recs)) > 1:
            lines.append(f"attempts: {tries}")
        if record.limit_stop is not None:
            lines.append(f"limit_stop: {record.limit_stop.model_dump()}")
        if record.model_downgraded:
            lines.append(f"WARNING model downgraded: requested={record.requested_model!r} observed={record.observed_model!r}")
        if record.error:
            lines.append(f"error ({record.error_kind or 'error'}): {record.error}")
        # A completed episode can still fail the task. Show the grade before raw simulator data.
        if record.status in GRADABLE:
            result = book.results.get(grades.digest(record)) if book else None
            if result is None:
                lines.append("ungraded: score this run first")
            elif result.error:
                lines.append(f"scoring_error: {result.error}")
            else:
                lines.append("grade: " + ", ".join(f"{name} {value:.4f}" for name, value in result.metrics.items()))
        display_output = record.output
        if isinstance(display_output, Mapping) and artifacts.is_artifact_ref(display_output.get("trace")):
            display_output = {**display_output, "trace": artifacts.read_blob(out, display_output["trace"])}
        if (ep_line := _episode_trace_line(display_output)) is not None:
            lines.append(ep_line)
        lines += [f"key: {json.dumps(answer)}", f"output: {_format_autopsy_output(display_output)}"]
        for number, exchange in enumerate(record.exchanges, 1):
            lines.append(f"-- exchange {number} of {len(record.exchanges)}")
            lines.append(json.dumps(_summarize_artifact_refs(exchange), ensure_ascii=False)[:1200])
    return "\n".join(lines)


def worst(
    benchmark: Benchmark, directory: Path, out: Path, count: int = 20, *, grade_workers: int = 1, role_clients: Mapping[str, ModelClient] | None = None
) -> str:
    run_scored = judged(benchmark, directory, out, grade_workers=grade_workers, role_clients=role_clients)
    found = records(out)
    rows = [(value[benchmark.metric], name) for name, value in run_scored.values.items()]
    lines = [f"{name}  {found[name].status.value}  {benchmark.metric} {value:.4f}" for value, name in sorted(rows, reverse=not benchmark.scale.higher_is_better)[:count]]
    missing = sorted(name for name, rec in found.items() if rec.status not in GRADABLE)
    err_lines = [f"{name}  scoring_error  grade failed" for name in sorted(found) if found[name].status in GRADABLE and name not in run_scored.values]
    return "\n".join([*(f"{name}  {found[name].status.value}  {found[name].error}" for name in missing[:count]), *err_lines[:count], *lines])


@dataclass(frozen=True)
class Check:
    """One offline integrity check result."""

    impostor: str
    expected: float
    got: float
    note: str = ""
    limit: bool = False
    detail: str = ""

    @property
    def passed(self) -> bool:
        return (self.limit or abs(self.got - self.expected) < 1e-9) and not self.note


def _gold_check(benchmark: Benchmark, got: score.Scored, label: str = "gold") -> Check:
    ceiling = benchmark.scale.ceiling
    if not benchmark.uncredited_references:
        return Check(label, ceiling, got.metrics[benchmark.metric].mean)
    short = sorted(cid for cid, value in got.values.items() if abs(value[benchmark.metric] - ceiling) > 1e-9)
    note = "" if len(short) == benchmark.uncredited_references else "below the ceiling: " + ", ".join(short[:8])
    return Check(f"{label}_uncredited", float(benchmark.uncredited_references), float(len(short)), note=note)


def check(
    benchmark: Benchmark,
    directory: Path,
    scratch: Path,
    workers: int = 16,
    *,
    resource_pool: ReplicaPool | None = None,
    split: str | None = None,
    limit: int = 0,
    ids: Sequence[str] | None = None,
    exclude_ids: Sequence[str] | None = None,
) -> list[Check]:
    """Run offline self-checks and operational contract checks across selected (or all) cases."""
    from . import conformance
    from .benchmark import uninformed_solver

    gold_fn = benchmark.gold_solver or benchmark.knowing
    will_replay = benchmark.task_kind in (TaskKind.CLOSED, TaskKind.GENERATE) or gold_fn is not None

    if will_replay:
        unbound = [role.name for role in benchmark.roles if role.name not in roles.current_role_clients()]
        if unbound and benchmark.task_kind is not TaskKind.CLOSED:
            raise Misconfigured(
                f"{benchmark.name}: its scorer asks model role(s) {', '.join(unbound)}, and `check` binds none; "
                "`verify` replays the scorer offline, and a scored run binds the role with `--role`"
            )
        if benchmark.check_ready is not None:
            with dataset.using_data_dir(directory.parent):
                benchmark.check_ready()
    cases = dataset.cases(directory, split=split, limit=limit, ids=ids, exclude_ids=exclude_ids)
    answers = dataset.key(directory)
    results: list[Check] = []

    contract_issues = conformance.check_operational_contracts(benchmark, cases, answers, resource_pool=resource_pool)
    closure_issues = [i for i in contract_issues if i.check == "contract.placeholder_resource_closure"]
    preflight_issues = [i for i in contract_issues if i.check == "contract.pool_preflight"]

    if benchmark.resource_keys is not None or closure_issues:
        closure_note = "; ".join(i.message for i in closure_issues[:5])
        if len(closure_issues) > 5:
            closure_note += f" (+{len(closure_issues) - 5} more)"
        results.append(
            Check(
                "placeholder_resource_closure",
                0.0,
                float(len(closure_issues)),
                note=closure_note,
                detail=f"{len(cases)} case(s) checked" if not closure_issues else "",
            )
        )

    if resource_pool is not None:
        if preflight_issues:
            results.append(
                Check(
                    "pool_preflight",
                    0.0,
                    float(len(preflight_issues)),
                    note="; ".join(i.message for i in preflight_issues),
                )
            )
            return results
        req_keys: set[str] = set()
        if benchmark.resource_keys is not None:
            for case in cases:
                try:
                    req_keys.update(str(k) for k in benchmark.resource_keys(case) if k)
                except Exception:
                    continue
        ordered_keys = sorted(req_keys)
        detail = f"{len(ordered_keys)} key(s): {', '.join(ordered_keys)}" if ordered_keys else "pool ready"
        results.append(Check("pool_preflight", 0.0, 0.0, detail=detail))

    def _grade(case: Case, output: Any, answer: Any) -> Mapping[str, float]:
        return benchmark.grade(case, artifacts.resolve_value(output, scratch), answer)

    if benchmark.task_kind is TaskKind.CLOSED:
        if benchmark.audit is None or benchmark.knowing is None:
            raise ValueError(f"benchmark {benchmark.name!r} defines no audit/knowing self-check")
        expected = benchmark.audit(cases, answers).scores
        impostors: dict[str, tuple[Solver, float | None]] = {
            "knowing": (benchmark.knowing(answers), benchmark.scale.ceiling if benchmark.scale.exact_ceiling else None),
            "uninformed": (uninformed_solver(), expected["chance"]),
            **{name: (parrot, expected[name]) for name, parrot in benchmark.parrots.items()},
        }

        def _run_impostor(item: tuple[str, tuple[Solver, float | None]], inner_workers: int) -> Check:
            name, (solver, target) = item
            path = scratch / f"{name}.jsonl"
            path.unlink(missing_ok=True)
            engine.run_stream(cases, benchmark.work_for(solver, data_root=directory.parent), path, workers=inner_workers)
            got = score.scored(cases, answers, {}, _grade, benchmark.metric, all_attempts=load_all(path), grade_workers=inner_workers)
            if got.scoring_errors or benchmark.metric not in got.metrics:
                return Check(name, target if target is not None else benchmark.scale.ceiling, float("nan"), note=f"{got.scoring_errors} scoring_error(s)")
            if target is None:
                metric_val = got.metrics[benchmark.metric].mean
                beats = metric_val > expected["chance"] if benchmark.scale.higher_is_better else metric_val < expected["chance"]
                if beats and "correct" in got.metrics:
                    return Check(name, 1.0, got.metrics["correct"].mean)
                return Check(name, benchmark.scale.ceiling, metric_val)
            return _gold_check(benchmark, got, "knowing") if name == "knowing" else Check(name, target, got.metrics[benchmark.metric].mean)

        results.extend(_grade_parallel(list(impostors.items()), _run_impostor, workers))
        leaks = audit.case_id_leaks(cases, answers)
        results.append(Check("case_id_leaks", 0.0, float(len(leaks)), note="; ".join(leaks)))
        return results

    if benchmark.measurable_here is not None:
        measurable_here = benchmark.measurable_here
        with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="benchrunner-measurable") as ex:
            gradable = list(ex.map(lambda case: measurable_here(case, answers[case.id]), cases))
        total = len(cases)
        unplayable = [case.id for case, ok in zip(cases, gradable, strict=True) if not ok]
        left_out = len(unplayable)
        cases = [case for case, ok in zip(cases, gradable, strict=True) if ok]
        if not cases:
            raise Misconfigured(f"{benchmark.name}: this host can grade none of its {left_out} cases (upstream's environment is missing)")
        if unplayable:
            preview = ", ".join(unplayable[:5]) + (f" +{left_out - 5} more" if left_out > 5 else "")
            detail = f"{len(cases)}/{total} playable; {left_out} unplayable: {preview}"
        else:
            detail = f"{len(cases)}/{total} playable"
        results.append(Check("unmeasurable_here", float(left_out), float(left_out), detail=detail))

    if gold_fn is not None:
        path = scratch / "gold.jsonl"
        path.unlink(missing_ok=True)
        engine.run_stream(cases, benchmark.work_for(gold_fn(answers), data_root=directory.parent, scratch_root=scratch / "ws_gold"), path, workers=workers)
        got = score.scored(cases, answers, {}, _grade, benchmark.metric, all_attempts=load_all(path), grade_workers=workers)
        results.append(
            Check("gold", benchmark.scale.ceiling, float("nan"), note=f"{got.scoring_errors} scoring_error(s)")
            if (got.scoring_errors or benchmark.metric not in got.metrics)
            else _gold_check(benchmark, got)
        )
    if benchmark.task_kind is TaskKind.GENERATE:
        path = scratch / "empty.jsonl"
        path.unlink(missing_ok=True)
        engine.run_stream(cases, benchmark.work_for(uninformed_solver(), data_root=directory.parent), path, workers=workers)
        got = score.scored(cases, answers, {}, _grade, benchmark.metric, all_attempts=load_all(path), grade_workers=workers)
        higher = benchmark.scale.higher_is_better
        floor = benchmark.scale.floor if benchmark.scale.floor is not None else (0.0 if higher else benchmark.scale.domain_worst)
        if got.scoring_errors or benchmark.metric not in got.metrics:
            results.append(Check("empty_floor", floor, float("nan"), note=f"{got.scoring_errors} scoring_error(s)"))
        else:
            val = got.metrics[benchmark.metric].mean
            beats = val > floor + 1e-6 if higher else val < floor - 1e-6
            note = f"empty response scored {val:.4f}, better than the floor {floor:.4f} (free points)" if beats else ""
            results.append(Check("empty_floor", floor, val, note=note, limit=True))
    if not results:
        raise Misconfigured(f"{benchmark.name}: it has no reference solver, so `check` has nothing to calibrate; `verify` replays its scorer offline")
    return results
