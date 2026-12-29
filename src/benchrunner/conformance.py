"""Automated Benchmark Conformance Engine.

Single owner for validating any benchmark adapter (built-in, external module, or newly
ingested) against BenchRunner's static metadata, role-guard, dataset hygiene, and
end-to-end execution/grading/comparison invariants.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import time
import urllib.parse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import audit, benchmark, dataset, grades, judge, plan, pool, roles, runner, score
from .benchmark import Benchmark, Selection
from .dataset import Case, format_source_snippet, pin_source_url
from .resources import ReplicaPool
from .types import (
    FunctionSolver,
    Misconfigured,
    ModelClient,
    ModelCompletion,
    ModelRequest,
    ProvenanceClass,
    ScoringError,
    ScoringStatus,
    Solver,
    SolveResult,
    TaskKind,
    UpstreamPin,
    Usage,
    normalize_model_id,
)

Severity = Literal["error", "warning", "info"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER_TOKEN_RE = re.compile(r"__[A-Z0-9_]+__")

SITE_PLACEHOLDER_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "__SHOPPING__": "shopping",
        "__SHOPPING_ADMIN__": "shopping_admin",
        "__REDDIT__": "reddit",
        "__GITLAB__": "gitlab",
        "__WIKIPEDIA__": "wikipedia",
        "__MAP__": "map",
        "__CLASSIFIEDS__": "classifieds",
        "__HOMEPAGE__": "homepage",
    }
)


class ConformanceIssue(BaseModel):
    """One structured finding emitted by the conformance engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check: str
    severity: Severity
    message: str


class ConformanceReport(BaseModel):
    """Full conformance verification result for one benchmark adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    passed: bool
    issues: tuple[ConformanceIssue, ...] = ()
    metrics: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)


def _issue(check: str, severity: Severity, message: str) -> ConformanceIssue:
    return ConformanceIssue(check=check, severity=severity, message=message)


def _is_safe_rel_filename(filename: str) -> bool:
    if not filename or filename != filename.strip():
        return False
    if "\x00" in filename or "\\" in filename or filename.startswith("/"):
        return False
    p = Path(filename)
    if p.is_absolute():
        return False
    parts = p.parts
    return bool(parts) and not any(part in ("..", ".", "") for part in parts)


def _is_valid_https_url(url: str) -> bool:
    if not url or url != url.strip() or any(ch.isspace() for ch in url):
        return False
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme == "https" and bool(parsed.netloc)


def check_metadata(bench: Benchmark) -> list[ConformanceIssue]:
    """Validate static benchmark metadata, modality hooks, provenance pin, scale, sources, and roles."""
    issues: list[ConformanceIssue] = []

    # 1. Core identifiers and required metadata strings.
    if not isinstance(bench.name, str) or not bench.name.strip():
        issues.append(_issue("metadata.name", "error", "benchmark.name must be a non-empty string"))
    elif bench.name != bench.name.strip() or "/" in bench.name or "\\" in bench.name or ".." in bench.name or "\x00" in bench.name:
        issues.append(_issue("metadata.name", "error", f"benchmark.name {bench.name!r} contains unsafe path characters or whitespace"))

    if not isinstance(bench.area, str) or not bench.area.strip():
        issues.append(_issue("metadata.area", "error", f"{bench.name!r}: benchmark.area must be non-empty"))
    if not isinstance(bench.licence, str) or not bench.licence.strip():
        issues.append(_issue("metadata.licence", "error", f"{bench.name!r}: benchmark.licence must be non-empty"))
    if not isinstance(bench.metric, str) or not bench.metric.strip():
        issues.append(_issue("metadata.metric", "error", f"{bench.name!r}: benchmark.metric must be non-empty"))

    # 2. TaskKind and modality callables.
    kind: TaskKind | None = None
    try:
        kind = TaskKind(bench.kind)
    except ValueError:
        issues.append(_issue("metadata.kind", "error", f"{bench.name!r}: invalid TaskKind {bench.kind!r}"))

    if not callable(bench.read):
        issues.append(_issue("metadata.hooks", "error", f"{bench.name!r}: benchmark.read must be callable"))
    if not callable(bench.grade):
        issues.append(_issue("metadata.hooks", "error", f"{bench.name!r}: benchmark.grade must be callable"))

    if kind is TaskKind.EPISODE and not callable(bench.make_env):
        issues.append(_issue("metadata.modality_hooks", "error", f"{bench.name!r}: EPISODE benchmark must define callable make_env"))
    if kind is TaskKind.WORKSPACE and not callable(bench.prepare_workspace):
        issues.append(_issue("metadata.modality_hooks", "error", f"{bench.name!r}: WORKSPACE benchmark must define callable prepare_workspace"))

    # 3. Split and concurrency bounds.
    if not (0.0 <= bench.heldout <= 1.0):
        issues.append(_issue("metadata.splits", "error", f"{bench.name!r}: heldout={bench.heldout} must be in [0, 1]"))
    if not (0.0 <= bench.vault <= 1.0):
        issues.append(_issue("metadata.splits", "error", f"{bench.name!r}: vault={bench.vault} must be in [0, 1]"))
    if bench.heldout + bench.vault > 1.0 + 1e-12:
        issues.append(
            _issue("metadata.splits", "error", f"{bench.name!r}: heldout ({bench.heldout}) + vault ({bench.vault}) exceeds 1.0")
        )
    if bench.max_parallel < 0:
        issues.append(_issue("metadata.concurrency", "error", f"{bench.name!r}: max_parallel={bench.max_parallel} must be >= 0"))
    if bench.max_ticks < 0:
        issues.append(_issue("metadata.concurrency", "error", f"{bench.name!r}: max_ticks={bench.max_ticks} must be >= 0"))

    # 4. UpstreamPin provenance validity.
    up = bench.upstream
    if up is None:
        issues.append(_issue("metadata.upstream", "error", f"{bench.name!r}: missing UpstreamPin provenance"))
    elif not isinstance(up, UpstreamPin):
        issues.append(_issue("metadata.upstream", "error", f"{bench.name!r}: upstream must be an UpstreamPin, got {type(up).__name__}"))
    else:
        try:
            UpstreamPin.model_validate(up.model_dump())
        except ValidationError as exc:
            issues.append(_issue("metadata.upstream", "error", f"{bench.name!r}: invalid UpstreamPin: {exc}"))
        else:
            if up.upstream and up.provenance is not ProvenanceClass.UNSCORED:
                if not up.repo.strip():
                    issues.append(_issue("metadata.upstream", "error", f"{bench.name!r}: upstream benchmark must declare UpstreamPin.repo"))
                if not (up.commit.strip() or up.dataset_revision.strip() or up.image_digest.strip()):
                    issues.append(
                        _issue(
                            "metadata.upstream",
                            "error",
                            f"{bench.name!r}: upstream benchmark must pin at least one of commit, dataset_revision, or image_digest",
                        )
                    )
                # A score a bound model decides is `user_judge`, and only such a score is: the class tells a reader
                # whether a number depends on the judge they bound, so it may not drift from the declared roles.
                grading_roles = sorted(role.name for role in bench.roles if role.grading)
                if bool(grading_roles) != (up.provenance is ProvenanceClass.USER_JUDGE):
                    issues.append(
                        _issue(
                            "metadata.upstream",
                            "error",
                            f"{bench.name!r}: provenance {up.provenance.value!r} disagrees with its grading model role(s) "
                            f"{grading_roles or 'none'}; a benchmark is user_judge exactly when a bound model takes part in grading",
                        )
                    )

    # 5. Scale sanity (`ceiling != domain_worst`, direction and finite bounds consistency).
    sc = bench.scale
    if not isinstance(sc, score.Scale):
        issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale must be a score.Scale, got {type(sc).__name__}"))
    else:
        ceiling = sc.ceiling
        worst = sc.domain_worst
        if not math.isfinite(ceiling):
            issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale.ceiling must be finite, got {ceiling!r}"))
        if math.isnan(worst):
            issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale.domain_worst cannot be NaN"))
        if math.isfinite(ceiling) and not math.isnan(worst):
            if math.isclose(ceiling, worst, abs_tol=1e-12):
                issues.append(
                    _issue("metadata.scale", "error", f"{bench.name!r}: scale.ceiling ({ceiling}) must differ from domain_worst ({worst})")
                )
            elif sc.higher_is_better and ceiling < worst:
                issues.append(
                    _issue(
                        "metadata.scale",
                        "error",
                        f"{bench.name!r}: higher_is_better=True requires ceiling ({ceiling}) > domain_worst ({worst})",
                    )
                )
            elif not sc.higher_is_better and ceiling > worst:
                issues.append(
                    _issue(
                        "metadata.scale",
                        "error",
                        f"{bench.name!r}: higher_is_better=False requires ceiling ({ceiling}) < domain_worst ({worst})",
                    )
                )

        if sc.floor is not None:
            if not math.isfinite(sc.floor):
                issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale.floor must be finite, got {sc.floor!r}"))
            elif math.isfinite(ceiling) and not math.isnan(worst):
                if sc.higher_is_better:
                    if not (worst <= sc.floor < ceiling):
                        issues.append(
                            _issue(
                                "metadata.scale",
                                "error",
                                f"{bench.name!r}: higher_is_better=True requires domain_worst ({worst}) <= floor ({sc.floor}) < ceiling ({ceiling})",
                            )
                        )
                else:
                    if not (ceiling < sc.floor <= worst):
                        issues.append(
                            _issue(
                                "metadata.scale",
                                "error",
                                f"{bench.name!r}: higher_is_better=False requires ceiling ({ceiling}) < floor ({sc.floor}) <= domain_worst ({worst})",
                            )
                        )

        if sc.domain is not None:
            if len(sc.domain) != 2:
                issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale.domain must be a (lo, hi) 2-tuple"))
            else:
                lo, hi = sc.domain
                if math.isnan(lo) or math.isnan(hi) or not (lo < hi):
                    issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale.domain ({lo}, {hi}) must satisfy lo < hi without NaN"))
                else:
                    if math.isfinite(ceiling) and not (lo <= ceiling <= hi):
                        issues.append(
                            _issue("metadata.scale", "error", f"{bench.name!r}: scale.ceiling ({ceiling}) lies outside domain ({lo}, {hi})")
                        )
                    if not math.isnan(worst) and not (lo <= worst <= hi):
                        issues.append(
                            _issue("metadata.scale", "error", f"{bench.name!r}: scale.domain_worst ({worst}) lies outside domain ({lo}, {hi})")
                        )
                    if sc.floor is not None and math.isfinite(sc.floor) and not (lo <= sc.floor <= hi):
                        issues.append(
                            _issue("metadata.scale", "error", f"{bench.name!r}: scale.floor ({sc.floor}) lies outside domain ({lo}, {hi})")
                        )

        if sc.pass_value is not None:
            if not math.isfinite(sc.pass_value):
                issues.append(_issue("metadata.scale", "error", f"{bench.name!r}: scale.pass_value must be finite"))
            elif math.isfinite(ceiling) and not math.isnan(worst):
                lo_b, hi_b = min(ceiling, worst), max(ceiling, worst)
                if not (lo_b <= sc.pass_value <= hi_b):
                    issues.append(
                        _issue(
                            "metadata.scale",
                            "error",
                            f"{bench.name!r}: scale.pass_value ({sc.pass_value}) lies outside [{lo_b}, {hi_b}]",
                        )
                    )

    # 6. Declared Source entries.
    seen_files: set[str] = set()
    for idx, src in enumerate(bench.sources):
        if not _is_safe_rel_filename(src.file):
            issues.append(
                _issue("metadata.sources", "error", f"{bench.name!r}: source[{idx}].file {src.file!r} must be a safe relative filename (no '..' or absolute path)")
            )
        elif src.file in seen_files:
            issues.append(_issue("metadata.sources", "error", f"{bench.name!r}: duplicate source filename {src.file!r}"))
        else:
            seen_files.add(src.file)

        if src.url and not _is_valid_https_url(src.url):
            issues.append(_issue("metadata.sources", "error", f"{bench.name!r}: source {src.file!r} URL must be a valid https:// URL, got {src.url!r}"))
        if src.sha256 and not _SHA256_RE.fullmatch(src.sha256):
            issues.append(
                _issue("metadata.sources", "error", f"{bench.name!r}: source {src.file!r} sha256 must be 64 lowercase hex characters, got {src.sha256!r}")
            )
        if src.url and not src.sha256:
            if src.gated:
                issues.append(
                    _issue(
                        "metadata.sources",
                        "info",
                        f"{bench.name!r}: gated source {src.file!r} has no pinned sha256 (upstream access required to hash)",
                    )
                )
            else:
                issues.append(_issue("metadata.sources", "warning", f"{bench.name!r}: source {src.file!r} has a remote URL without a pinned sha256"))

    # 7. Declared ModelRole names.
    seen_roles: set[str] = set()
    for idx, role in enumerate(bench.roles):
        rname = role.name.strip() if isinstance(role.name, str) else ""
        if not rname or rname != role.name:
            issues.append(_issue("metadata.roles", "error", f"{bench.name!r}: role[{idx}].name {role.name!r} must be a trimmed non-empty string"))
        elif rname in seen_roles:
            issues.append(_issue("metadata.roles", "error", f"{bench.name!r}: duplicate ModelRole name {rname!r}"))
        else:
            seen_roles.add(rname)

    return issues


def check_role_guards(bench: Benchmark) -> list[ConformanceIssue]:
    """Verify `plan.build_plan` refuses self-judging by default and discloses official-model divergence."""
    if not bench.roles:
        return []

    issues: list[ConformanceIssue] = []
    with tempfile.TemporaryDirectory(prefix="br-guard-") as tmp:
        root = Path(tmp)
        probe_dir = root / bench.name
        dataset.write(probe_dir, bench.name, [(Case(id="probe-0", payload={"probe": True}), {"ok": True})])

        def _probe(focal: str, bindings: Mapping[str, str], *, allow_self_judging: bool = False) -> plan.RunPlan:
            sel = Selection(
                benchmark=bench,
                directory=probe_dir,
                out=root / "out",
                split=None,
                limit=1,
                focal_model=focal,
                role_bindings=dict(bindings),
                allow_self_judging=allow_self_judging,
            )
            return plan.build_plan([sel], solver=None, solver_name="conformance-probe")

        # 1. Missing role bindings must be refused by plan.build_plan.
        rp_empty = _probe("openai/conformance-focal", {})
        if not rp_empty.refusals:
            issues.append(_issue("roles.explicit_binding", "error", f"{bench.name!r}: build_plan did not refuse empty role_bindings"))

        # 2. Every grading=True role must refuse self-judging (exact and cross-provider normalized).
        for role in bench.roles:
            if not role.grading:
                continue
            focal = "openai/conformance-focal"
            other_bindings = {r.name: "anthropic/conformance-aux" for r in bench.roles if r.name != role.name}

            for label, bound_model in (("exact", focal), ("normalized_route", "openrouter:conformance-focal")):
                rp = _probe(focal, {**other_bindings, role.name: bound_model}, allow_self_judging=False)
                self_refusals = [r for r in rp.refusals if "self-judging" in r.reason.lower()]
                if not self_refusals:
                    issues.append(
                        _issue(
                            "roles.self_judging_refusal",
                            "error",
                            f"{bench.name!r}: build_plan failed to emit a self-judging Refusal for role {role.name!r} ({label}: {bound_model!r})",
                        )
                    )

            # Opt-in override must clear self-judging refusal and emit a self-judging disclosure.
            rp_override = _probe(focal, {**other_bindings, role.name: focal}, allow_self_judging=True)
            if any("self-judging" in r.reason.lower() for r in rp_override.refusals):
                issues.append(
                    _issue(
                        "roles.self_judging_override",
                        "error",
                        f"{bench.name!r}: build_plan still refused self-judging for role {role.name!r} despite allow_self_judging=True",
                    )
                )
            if not any("self-judging" in d.lower() for d in rp_override.disclosures):
                issues.append(
                    _issue(
                        "roles.self_judging_disclosure",
                        "error",
                        f"{bench.name!r}: allow_self_judging=True did not emit a self-judging disclosure for role {role.name!r}",
                    )
                )

        # 3. Any role declaring official_model must emit a comparability disclosure when diverging.
        for role in bench.roles:
            if not role.official_model:
                continue
            focal = "openai/conformance-focal"
            divergent = "anthropic/conformance-divergent"
            if normalize_model_id(divergent) == normalize_model_id(role.official_model):
                divergent = "anthropic/conformance-divergent-alt"
            bindings = {r.name: "google/conformance-aux" for r in bench.roles if r.name != role.name}
            bindings[role.name] = divergent
            rp_div = _probe(focal, bindings, allow_self_judging=False)
            role_refusals = [r for r in rp_div.refusals if "role" in r.reason.lower() or "self-judging" in r.reason.lower()]
            if role_refusals:
                issues.append(
                    _issue(
                        "roles.official_divergence",
                        "error",
                        f"{bench.name!r}: unexpected role refusal when binding distinct divergent model for {role.name!r}: {role_refusals[0].reason}",
                    )
                )
            has_disclosure = any(
                role.name in d and (role.official_model in d or "official" in d.lower() or "comparable" in d.lower())
                for d in rp_div.disclosures
            )
            if not has_disclosure:
                issues.append(
                    _issue(
                        "roles.official_divergence_disclosure",
                        "error",
                        f"{bench.name!r}: build_plan did not emit a comparability disclosure when {role.name!r} diverged from official_model={role.official_model!r}",
                    )
                )

    return issues


def check_ingested_dataset(bench: Benchmark, directory: Path) -> list[ConformanceIssue]:
    """Verify manifest integrity, SHA-256 hashes, non-emptiness, payload hygiene, leaks, overlaps, and key coverage."""
    issues: list[ConformanceIssue] = []
    required = (dataset.MANIFEST, dataset.ITEMS, dataset.KEY)
    missing_files = [fname for fname in required if not (directory / fname).is_file()]
    if missing_files:
        issues.append(
            _issue("dataset.present", "error", f"{bench.name!r}: missing required dataset file(s) in {directory}: {', '.join(missing_files)}")
        )
        return issues

    try:
        snap = dataset.snapshot(directory)
    except Exception as exc:
        issues.append(_issue("dataset.snapshot", "error", f"{bench.name!r}: invalid dataset snapshot at {directory}: {exc}"))
        return issues

    try:
        m = dataset.manifest(snap)
    except Exception as exc:
        issues.append(_issue("dataset.manifest", "error", f"{bench.name!r}: failed to parse manifest.json: {exc}"))
        return issues

    if m.name != bench.name:
        issues.append(_issue("dataset.manifest_name", "error", f"{bench.name!r}: manifest.name={m.name!r} != benchmark.name={bench.name!r}"))
    if m.cases <= 0:
        issues.append(_issue("dataset.non_empty", "error", f"{bench.name!r}: manifest.cases must be > 0, got {m.cases}"))

    actual_items_sha = dataset.sha256(snap / dataset.ITEMS)
    if actual_items_sha != m.items_sha256:
        issues.append(
            _issue("dataset.items_sha256", "error", f"{bench.name!r}: items.jsonl sha256 {actual_items_sha[:12]} != manifest {m.items_sha256[:12]}")
        )
    actual_key_sha = dataset.sha256(snap / dataset.KEY)
    if actual_key_sha != m.key_sha256:
        issues.append(
            _issue("dataset.key_sha256", "error", f"{bench.name!r}: key.jsonl sha256 {actual_key_sha[:12]} != manifest {m.key_sha256[:12]}")
        )

    try:
        all_cases = dataset.cases(snap, split=None)
    except Exception as exc:
        issues.append(_issue("dataset.items_read", "error", f"{bench.name!r}: failed to load items.jsonl: {exc}"))
        return issues

    try:
        answers = dataset.key(snap)
    except Exception as exc:
        issues.append(_issue("dataset.key_read", "error", f"{bench.name!r}: failed to load key.jsonl: {exc}"))
        return issues

    if len(all_cases) == 0:
        issues.append(_issue("dataset.non_empty", "error", f"{bench.name!r}: items.jsonl contains 0 cases"))
        return issues
    if len(all_cases) != m.cases:
        issues.append(
            _issue("dataset.case_count", "error", f"{bench.name!r}: items.jsonl has {len(all_cases)} cases, manifest declares {m.cases}")
        )

    id_counts = Counter(c.id for c in all_cases)
    dups = sorted(cid for cid, cnt in id_counts.items() if cnt > 1)
    if dups:
        issues.append(_issue("dataset.duplicate_ids", "error", f"{bench.name!r}: duplicate case IDs in items.jsonl: {dups[:5]}"))

    actual_splits = Counter(c.split for c in all_cases)
    for sp, expected_n in m.splits.items():
        if actual_splits.get(sp, 0) != expected_n:
            issues.append(
                _issue(
                    "dataset.split_counts",
                    "error",
                    f"{bench.name!r}: split {sp!r} has {actual_splits.get(sp, 0)} cases in items.jsonl, manifest declares {expected_n}",
                )
            )

    case_ids = {c.id for c in all_cases}
    missing_keys = [c.id for c in all_cases if c.id not in answers]
    if missing_keys:
        issues.append(
            _issue(
                "dataset.key_coverage",
                "error",
                f"{bench.name!r}: {len(missing_keys)} case(s) in items.jsonl missing from key.jsonl (e.g. {missing_keys[:5]})",
            )
        )
    extra_keys = sorted(set(answers) - case_ids)
    if extra_keys:
        issues.append(
            _issue(
                "dataset.key_coverage",
                "warning",
                f"{bench.name!r}: {len(extra_keys)} orphan key(s) in key.jsonl not present in items.jsonl (e.g. {extra_keys[:5]})",
            )
        )

    for c in all_cases:
        try:
            plan.case_digest(c)
        except (TypeError, ValueError) as exc:
            issues.append(_issue("dataset.payload_canonical", "error", f"{bench.name!r}: case {c.id!r} payload is not canonical JSON: {exc}"))
            break

    for hygiene_msg in audit.lint_payloads(all_cases):
        issues.append(_issue("dataset.payload_hygiene", "error", f"{bench.name!r}: {hygiene_msg}"))

    group_ov, content_ov = audit.split_overlaps(all_cases)
    if group_ov > 0 or content_ov > 0:
        issues.append(
            _issue(
                "dataset.split_overlaps",
                "error",
                f"{bench.name!r}: split leakage detected (group_overlap={group_ov}, content_overlap={content_ov})",
            )
        )

    if not missing_keys:
        for leak in audit.case_id_leaks(all_cases, answers):
            issues.append(_issue("dataset.case_id_leaks", "error", f"{bench.name!r}: case_id leak detected: {leak}"))

    return issues


def extract_site_placeholders(value: Any) -> set[str]:
    """Recursively collect known `__SITE__` placeholder resource keys referenced in strings within `value`."""
    found: set[str] = set()
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if "__" in cur:
                for tok in _PLACEHOLDER_TOKEN_RE.findall(cur):
                    if (site := SITE_PLACEHOLDER_KEYS.get(tok)) is not None:
                        found.add(site)
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple, set, frozenset)):
            stack.extend(cur)
    return found


def check_placeholder_resource_closure(
    bench: Benchmark,
    cases: Sequence[Case],
    answers: Mapping[str, Any] | None = None,
) -> list[ConformanceIssue]:
    """Verify every known `__SITE__` placeholder in case payloads or answers is returned by `bench.resource_keys(case)`."""
    issues: list[ConformanceIssue] = []
    for case in cases:
        referenced = extract_site_placeholders(case.payload)
        if answers is not None and case.id in answers:
            referenced |= extract_site_placeholders(answers[case.id])
        if not referenced:
            continue
        if bench.resource_keys is None:
            issues.append(
                _issue(
                    "contract.placeholder_resource_closure",
                    "error",
                    f"{bench.name!r}: case {case.id!r} references site placeholder(s) {sorted(referenced)} "
                    "but benchmark defines no resource_keys hook",
                )
            )
            continue
        try:
            declared = {str(k) for k in bench.resource_keys(case) if k}
        except Exception as exc:
            issues.append(
                _issue(
                    "contract.placeholder_resource_closure",
                    "error",
                    f"{bench.name!r}: resource_keys({case.id!r}) raised {type(exc).__name__}: {exc}",
                )
            )
            continue
        missing = sorted(referenced - declared)
        if missing:
            issues.append(
                _issue(
                    "contract.placeholder_resource_closure",
                    "error",
                    f"{bench.name!r}: case {case.id!r} references site placeholder(s) {missing} "
                    f"omitted from resource_keys={sorted(declared)}",
                )
            )
    return issues


def check_record_size_budget(
    records_path: Path,
    *,
    max_line_bytes: int = 128_000,
    max_file_bytes: int = 1_048_576,
) -> list[ConformanceIssue]:
    """Verify serialized `records.jsonl` lines and total file size stay compact (bulky blobs offloaded to `artifacts/`)."""
    if max_line_bytes <= 0 or max_file_bytes <= 0:
        raise ValueError("max_line_bytes and max_file_bytes must be positive")
    issues: list[ConformanceIssue] = []
    if not records_path.is_file():
        issues.append(_issue("contract.record_size_budget", "error", f"records file not found: {records_path}"))
        return issues
    file_bytes = records_path.stat().st_size
    if file_bytes > max_file_bytes:
        issues.append(
            _issue(
                "contract.record_size_budget",
                "error",
                f"{records_path.name}: total size {file_bytes} bytes exceeds budget {max_file_bytes} bytes",
            )
        )
    with records_path.open("rb") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            stripped = raw_line.rstrip(b"\r\n")
            if not stripped:
                continue
            line_bytes = len(stripped)
            if line_bytes > max_line_bytes:
                case_hint = ""
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, Mapping) and "case" in parsed:
                        case_hint = f" (case={parsed['case']!r})"
                except Exception:
                    pass
                issues.append(
                    _issue(
                        "contract.record_size_budget",
                        "error",
                        f"{records_path.name}:{line_no}{case_hint}: line size {line_bytes} bytes exceeds budget {max_line_bytes} bytes",
                    )
                )
    return issues


def check_operational_contracts(
    bench: Benchmark,
    cases: Sequence[Case],
    answers: Mapping[str, Any] | None = None,
    *,
    resource_pool: ReplicaPool | None = None,
) -> list[ConformanceIssue]:
    """Validate operational contracts: placeholder↔resource-key closure and optional `ReplicaPool` preflight."""
    issues = check_placeholder_resource_closure(bench, cases, answers)
    if resource_pool is not None:
        required_keys: set[str] = set()
        if bench.resource_keys is not None:
            for case in cases:
                try:
                    required_keys.update(str(k) for k in bench.resource_keys(case) if k)
                except Exception:
                    continue
        report = resource_pool.preflight(sorted(required_keys), raise_on_error=False)
        if not report.ok:
            for err in report.errors:
                issues.append(_issue("contract.pool_preflight", "error", f"{bench.name!r}: {err}"))
    return issues


def _empty_workspace_solver() -> Solver:
    """Zero-action workspace floor solver that leaves the prepared workspace untouched."""
    return FunctionSolver(
        name="empty-workspace",
        workspace_fn=lambda _case, _ws, _mission, _scratch: SolveResult(output={"text": ""}),
    )


def _floor_solver_for(bench: Benchmark) -> Solver:
    if bench.task_kind is TaskKind.WORKSPACE:
        return _empty_workspace_solver()
    return benchmark.uninformed_solver()


class _ConformanceMockClient:
    """Deterministic offline `ModelClient` synthesized during E2E conformance for declared `ModelRole`s."""

    def __init__(
        self, role_name: str, *, model_id: str, grading: bool, reply: Callable[[ModelRequest], str | ModelCompletion] | None = None
    ) -> None:
        self.role_name = role_name
        self.model_id = model_id
        self.grading = grading
        self.reply = reply

    def complete(self, request: ModelRequest) -> ModelCompletion:
        completion = ModelCompletion()
        if self.reply is not None:
            # The adapter parses its upstream's own reply format; only it knows what a favourable reply looks like.
            supplied = self.reply(request)
            completion = supplied if isinstance(supplied, ModelCompletion) else completion
            text = completion.text if isinstance(supplied, ModelCompletion) else supplied
        elif self.grading:
            user_text = str(request.messages[-1].get("content", "")) if request.messages else ""
            winner = "A"
            if "# Response A\n" in user_text and "# Response B\n" in user_text:
                after_a = user_text.split("# Response A\n", 1)[1]
                resp_a, resp_b = after_a.split("# Response B\n", 1)
                a_clean, b_clean = resp_a.strip(), resp_b.strip()
                if a_clean == b_clean:
                    winner = "tie"
                elif len(a_clean) > len(b_clean):
                    winner = "A"
                elif len(b_clean) > len(a_clean):
                    winner = "B"
                else:
                    winner = "A" if a_clean > b_clean else "B"
            text = json.dumps(
                {
                    "score": 1.0,
                    "passed": True,
                    "verdict": "pass",
                    "winner": winner,
                    "reason": "mock",
                    "reasoning": "mock",
                }
            )
        else:
            text = f"[{self.role_name}] Acknowledged."
        return completion.model_copy(
            update={
                "text": text,
                "requested_model": request.model or self.model_id,
                "observed_model": self.model_id,
                "usage": Usage(requests=1, input_tokens=16, output_tokens=8),
            }
        )


def _synthesize_mock_role_clients(bench: Benchmark) -> tuple[str, dict[str, ModelClient]]:
    if not bench.roles:
        return "", {}
    focal = "conformance/focal-solver"
    clients: dict[str, ModelClient] = {
        role.name: _ConformanceMockClient(
            role.name, model_id=f"mock-{role.name}-model", grading=role.grading, reply=bench.conformance_replies.get(role.name)
        )
        for role in bench.roles
    }
    return focal, clients


def _check_role_runtime_fail_closed(
    bench: Benchmark,
    directory: Path,
    sample_ids: tuple[str, ...],
    sel_split: str | None,
    scratch: Path,
    mock_clients: Mapping[str, ModelClient],
) -> list[ConformanceIssue]:
    """Verify benchmarks with `bench.roles` fail closed without `role_clients` or under self-judging."""
    if not bench.roles:
        return []
    issues: list[ConformanceIssue] = []
    floor_solver = _floor_solver_for(bench)
    with roles.using_role_clients({}):
        sel_unbound = Selection(
            benchmark=bench,
            directory=directory,
            out=scratch / "probe_roles_unbound",
            split=sel_split,
            limit=0,
            ids=sample_ids[:1],
            focal_model="conformance/focal-solver",
            role_bindings={},
        )
        try:
            benchmark.run_portfolio([sel_unbound], floor_solver, workers=1, sim_workers=0, role_clients=None)
        except (runner.Stopped, Misconfigured):
            pass
        else:
            issues.append(
                _issue(
                    "e2e.roles_unbound_fail_closed",
                    "error",
                    f"{bench.name!r}: run_portfolio succeeded without role_clients or role_bindings despite declared roles",
                )
            )

        for role in bench.roles:
            if not role.grading:
                continue
            safe_role = re.sub(r"[^a-zA-Z0-9_-]+", "_", role.name)
            sel_self = Selection(
                benchmark=bench,
                directory=directory,
                out=scratch / f"probe_roles_self_{safe_role}",
                split=sel_split,
                limit=0,
                ids=sample_ids[:1],
                focal_model=mock_clients[role.name].model_id,
                role_bindings={},
                allow_self_judging=False,
            )
            try:
                benchmark.run_portfolio([sel_self], floor_solver, workers=1, sim_workers=0, role_clients=mock_clients)
            except (runner.Stopped, Misconfigured, judge.SelfJudgingError):
                pass
            else:
                issues.append(
                    _issue(
                        "e2e.roles_self_judging_fail_closed",
                        "error",
                        f"{bench.name!r}: run_portfolio allowed self-judging for grading role {role.name!r} via role_clients",
                    )
                )
    return issues


def _check_malformed_outputs(
    bench: Benchmark,
    case: Case,
    answer: Any,
    data_root: Path,
) -> list[ConformanceIssue]:
    """Verify `bench.grade` never crashes with unhandled exceptions on `None` or malformed outputs."""
    issues: list[ConformanceIssue] = []
    probes: list[tuple[str, Any]] = [
        ("None", None),
        ("empty_dict", {}),
        ("unexpected_keys", {"unexpected": "garbage"}),
        ("empty_text", {"text": ""}),
        ("empty_probs", {"probs": []}),
    ]
    for label, payload in probes:
        try:
            with dataset.using_data_dir(data_root):
                graded = bench.grade(case, payload, answer)
        except ScoringError:
            # Expected structured BenchRunner isolation contract for ungradeable outputs.
            continue
        except Exception as exc:
            issues.append(
                _issue(
                    "e2e.malformed_output",
                    "error",
                    f"{bench.name!r}: bench.grade raised unhandled {type(exc).__name__} on {label} output: {exc}",
                )
            )
            continue

        if not isinstance(graded, Mapping):
            issues.append(
                _issue(
                    "e2e.malformed_output",
                    "error",
                    f"{bench.name!r}: bench.grade returned {type(graded).__name__} (expected Mapping) on {label} output",
                )
            )
            continue

        for k, v in graded.items():
            try:
                fval = float(v)
            except (TypeError, ValueError):
                issues.append(
                    _issue(
                        "e2e.malformed_output",
                        "error",
                        f"{bench.name!r}: non-numeric grade {k}={v!r} on {label} output",
                    )
                )
                continue
            if not math.isfinite(fval):
                issues.append(
                    _issue(
                        "e2e.malformed_output",
                        "error",
                        f"{bench.name!r}: non-finite grade {k}={fval!r} on {label} output",
                    )
                )
        if payload is None and bench.metric not in graded:
            issues.append(
                _issue(
                    "e2e.malformed_output",
                    "error",
                    f"{bench.name!r}: bench.grade(case, None, answer) omitted headline metric {bench.metric!r}",
                )
            )
    return issues


def _run_scorer_and_e2e(
    bench: Benchmark,
    data_root: Path,
    scratch: Path,
    *,
    sample_limit: int = 3,
    workers: int = 4,
) -> tuple[list[ConformanceIssue], dict[str, Any]]:
    issues: list[ConformanceIssue] = []
    metrics: dict[str, Any] = {}

    if sample_limit < 1:
        raise ValueError(f"sample_limit must be >= 1, got {sample_limit}")

    directory = data_root / bench.name
    if not (directory / dataset.MANIFEST).is_file():
        issues.append(_issue("e2e.dataset", "error", f"{bench.name!r}: cannot run E2E checks; no manifest at {directory}"))
        return issues, metrics

    sample_cases = dataset.cases(directory, split="dev", limit=sample_limit)
    sel_split: str | None = "dev"
    if not sample_cases:
        sample_cases = dataset.cases(directory, split=None, limit=sample_limit)
        sel_split = None
    if not sample_cases:
        issues.append(_issue("e2e.no_cases", "error", f"{bench.name!r}: dataset contains 0 selectable cases"))
        return issues, metrics

    answers = dataset.key(directory)
    sample_ids = tuple(c.id for c in sample_cases)
    metrics["e2e_cases"] = len(sample_cases)
    metrics["e2e_split"] = sel_split or "all"

    focal_model, mock_role_clients = _synthesize_mock_role_clients(bench)
    active_role_clients: Mapping[str, ModelClient] | None = mock_role_clients or None

    # Malformed / None output resilience probe (does not require simulator runtime).
    with roles.using_role_clients(active_role_clients):
        issues.extend(_check_malformed_outputs(bench, sample_cases[0], answers[sample_cases[0].id], data_root))

    # Optional runtime readiness probe (e.g. optional simulator extras).
    if bench.check_ready is not None:
        try:
            with dataset.using_data_dir(data_root):
                bench.check_ready()
        except (Misconfigured, ImportError) as exc:
            issues.append(_issue("e2e.not_ready", "warning", f"{bench.name!r}: runtime dependency unavailable, skipped live E2E run: {exc}"))
            return issues, metrics

    if bench.measurable_here is not None:
        # Upstream's scorer needs an environment this host may only partly have; a case it cannot grade is unmeasured
        # in a run. The sample is drawn from the cases it can grade, and the ones passed over are reported.
        sample_cases, passed_over = [], 0
        with dataset.using_data_dir(data_root):
            for case in dataset.cases(directory, split=sel_split):
                if bench.measurable_here(case, answers[case.id]):
                    sample_cases.append(case)
                else:
                    passed_over += 1
                if len(sample_cases) == sample_limit:
                    break
        if passed_over:
            issues.append(
                _issue(
                    "e2e.host_gap",
                    "warning",
                    f"{bench.name!r}: passed over {passed_over} case(s) this host cannot grade (it lacks part of upstream's environment)",
                )
            )
        if not sample_cases:
            issues.append(_issue("e2e.not_ready", "warning", f"{bench.name!r}: this host can grade none of the cases, skipped live E2E run"))
            return issues, metrics
        sample_ids = tuple(c.id for c in sample_cases)
        metrics["e2e_cases"] = len(sample_cases)

    if bench.roles:
        issues.extend(_check_role_runtime_fail_closed(bench, directory, sample_ids, sel_split, scratch, mock_role_clients))

    manifest_key_sha = dataset.manifest(directory).key_sha256
    lo_lim, hi_lim = bench.scale.limits
    has_participant_role = any(not role.grading for role in bench.roles)
    eff_sim_workers = (
        min(2, max(1, workers))
        if (bench.task_kind is TaskKind.EPISODE and has_participant_role and pool.resolve_env_spec(bench) is not None)
        else 0
    )

    # One factory per arm, so a peer run for the paired comparison gets a solver of its own.
    arm_factories: dict[str, Callable[[], tuple[Solver | None, str]]] = {"floor": lambda: (_floor_solver_for(bench), "")}
    gold_fn = bench.gold_solver or bench.knowing
    if gold_fn is not None:
        arm_factories["gold"] = lambda: (gold_fn(answers), "")
    if bench.baselines:
        first_baseline = sorted(bench.baselines)[0]
        arm_factories[f"baseline:{first_baseline}"] = lambda: (None, first_baseline)
    arms: list[tuple[str, Solver | None, str]] = [(label, *make()) for label, make in arm_factories.items()]
    if bench.unscored_when_idle and len(arms) == 1:
        issues.append(
            _issue(
                "e2e.unscored_when_idle",
                "error",
                f"{bench.name!r}: declares unscored_when_idle but has no gold solver or baseline, so nothing exercises its scorer",
            )
        )

    ran_selections: dict[str, Selection] = {}
    arm_means: dict[str, float] = {}
    arm_short: dict[str, int] = {}

    def _run_and_verify_arm(label: str, arm_solver: Solver | None, baseline_name: str, out_subdir: str) -> Selection | None:
        sel = Selection(
            benchmark=bench,
            directory=directory,
            out=scratch / out_subdir,
            split=sel_split,
            limit=0,
            ids=sample_ids,
            baseline=baseline_name,
            focal_model=focal_model,
        )
        try:
            benchmark.run_portfolio(
                [sel],
                arm_solver,
                workers=max(1, workers),
                sim_workers=eff_sim_workers,
                role_clients=active_role_clients,
            )
        except Exception as exc:
            issues.append(_issue(f"e2e.{label}_run", "error", f"{bench.name!r}: {label} run_portfolio failed: {type(exc).__name__}: {exc}"))
            return None

        rec_file = benchmark.shard_file(sel.out)
        if rec_file.is_file():
            issues.extend(check_record_size_budget(rec_file))

        try:
            sc = benchmark.judged(
                bench,
                directory,
                sel.out,
                grade_workers=max(1, workers),
                role_clients=active_role_clients,
            )
        except Exception as exc:
            issues.append(_issue(f"e2e.{label}_grade", "error", f"{bench.name!r}: {label} judged() failed: {type(exc).__name__}: {exc}"))
            return None

        if bench.unscored_when_idle and label.startswith("floor"):
            # Upstream scores no action-less episode, so the empty arm can only show that nothing was measured.
            if sc.values:
                issues.append(
                    _issue(
                        "e2e.floor_measured",
                        "error",
                        f"{bench.name!r}: declares unscored_when_idle, yet the empty floor measured {len(sc.values)}/{len(sample_cases)} cases",
                    )
                )
            return None

        if sc.scoring_errors > 0:
            issues.append(_issue(f"e2e.{label}_scoring_errors", "error", f"{bench.name!r}: {label} produced {sc.scoring_errors} scoring error(s)"))
        if sc.unmeasured > 0 or len(sc.values) != len(sample_cases):
            issues.append(
                _issue(
                    f"e2e.{label}_coverage",
                    "error",
                    f"{bench.name!r}: {label} measured {len(sc.values)}/{len(sample_cases)} cases ({sc.unmeasured} unmeasured)",
                )
            )
        if bench.metric not in sc.metrics:
            issues.append(_issue(f"e2e.{label}_metric", "error", f"{bench.name!r}: {label} missing headline metric {bench.metric!r}"))
            return sel

        mean_val = float(sc.metrics[bench.metric].mean)
        if not math.isfinite(mean_val):
            issues.append(_issue(f"e2e.{label}_finite", "error", f"{bench.name!r}: {label} headline mean is non-finite ({mean_val!r})"))
        else:
            arm_means[label] = mean_val
        arm_short[label] = sum(1 for row in sc.values.values() if bench.metric in row and abs(float(row[bench.metric]) - bench.scale.ceiling) > 1e-9)

        for mname, est in sc.metrics.items():
            if not math.isfinite(float(est.mean)):
                issues.append(_issue(f"e2e.{label}_finite", "error", f"{bench.name!r}: {label} metric {mname!r} mean is non-finite"))

        for cid, row in sc.values.items():
            if bench.metric not in row:
                issues.append(_issue(f"e2e.{label}_metric", "error", f"{bench.name!r}: {label} case {cid!r} missing metric {bench.metric!r}"))
            for k, v in row.items():
                fv = float(v)
                if not math.isfinite(fv):
                    issues.append(_issue(f"e2e.{label}_finite", "error", f"{bench.name!r}: {label} case {cid!r} has non-finite {k}={fv!r}"))
            if bench.metric in row:
                mv = float(row[bench.metric])
                if math.isfinite(mv) and not (lo_lim - 1e-9 <= mv <= hi_lim + 1e-9):
                    issues.append(
                        _issue(
                            f"e2e.{label}_domain",
                            "error",
                            f"{bench.name!r}: {label} case {cid!r} {bench.metric}={mv:.6g} outside scale limits [{lo_lim}, {hi_lim}]",
                        )
                    )

        # GradeBook persistence + join round-trip verification.
        try:
            book = grades.GradeBook.load(sel.out)
            if book.metric != bench.metric:
                issues.append(
                    _issue("e2e.gradebook", "error", f"{bench.name!r}: {label} GradeBook.metric={book.metric!r} != {bench.metric!r}")
                )
            if book.key_sha256 != manifest_key_sha:
                issues.append(_issue("e2e.gradebook", "error", f"{bench.name!r}: {label} GradeBook.key_sha256 mismatches dataset manifest"))
            recs = benchmark.all_records(sel.out)
            if len(recs) < len(sample_cases):
                issues.append(
                    _issue("e2e.gradebook", "error", f"{bench.name!r}: {label} recorded {len(recs)} attempts < {len(sample_cases)} cases")
                )
            for rec in recs:
                joined = book.join(rec)
                if joined.scoring_status is not ScoringStatus.OK:
                    issues.append(
                        _issue(
                            "e2e.gradebook",
                            "error",
                            f"{bench.name!r}: {label} GradeBook.join({rec.case!r}) returned status {joined.scoring_status.value!r}",
                        )
                    )
                elif bench.metric not in joined.metrics or not all(math.isfinite(float(v)) for v in joined.metrics.values()):
                    issues.append(
                        _issue("e2e.gradebook", "error", f"{bench.name!r}: {label} GradeBook.join({rec.case!r}) has invalid metrics")
                    )
        except Exception as exc:
            issues.append(_issue("e2e.gradebook", "error", f"{bench.name!r}: {label} GradeBook round-trip failed: {type(exc).__name__}: {exc}"))

        return sel

    with roles.using_role_clients(active_role_clients):
        for idx, (label, arm_solver, baseline_name) in enumerate(arms):
            safe_dir = f"arm_{idx}_{re.sub(r'[^a-zA-Z0-9_-]+', '_', label)}"
            sel = _run_and_verify_arm(label, arm_solver, baseline_name, safe_dir)
            if sel is not None:
                ran_selections[label] = sel

        metrics["e2e_arms"] = sorted(arm_means)
        for label, val in arm_means.items():
            metrics[f"{label}_mean"] = round(val, 6)

        # Floor & ceiling assertions.
        if "floor" in arm_means:
            f_val = arm_means["floor"]
            exceeds = (f_val > bench.scale.ceiling + 1e-9) if bench.scale.higher_is_better else (f_val < bench.scale.ceiling - 1e-9)
            if exceeds:
                issues.append(
                    _issue(
                        "e2e.floor_exceeds_ceiling",
                        "error",
                        f"{bench.name!r}: uninformed/empty floor ({f_val:.6g}) exceeds scale.ceiling ({bench.scale.ceiling:.6g})",
                    )
                )

        if "gold" in arm_means:
            g_val = arm_means["gold"]
            # References upstream's own scorer cannot credit may fall in the sample; `check` holds their exact count.
            excused = arm_short.get("gold", 0) <= bench.uncredited_references
            if bench.scale.exact_ceiling and not math.isclose(g_val, bench.scale.ceiling, abs_tol=1e-6) and not excused:
                issues.append(
                    _issue(
                        "e2e.gold_ceiling",
                        "error",
                        f"{bench.name!r}: gold/knowing solver scored {g_val:.6g}, expected exact ceiling {bench.scale.ceiling:.6g}",
                    )
                )
            elif not bench.scale.exact_ceiling and "floor" in arm_means:
                worse = (g_val < arm_means["floor"] - 1e-6) if bench.scale.higher_is_better else (g_val > arm_means["floor"] + 1e-6)
                if worse:
                    issues.append(
                        _issue(
                            "e2e.gold_vs_floor",
                            "warning",
                            f"{bench.name!r}: gold/knowing solver ({g_val:.6g}) scored worse than floor ({arm_means['floor']:.6g})",
                        )
                    )

        # Paired portfolio comparison round-trip.
        # The first arm that ran (the floor, unless upstream leaves it unscored) against gold, another arm, or its own peer.
        first = next(iter(ran_selections), None)
        sel_a = ran_selections.get(first) if first is not None else None
        others = {label: sel for label, sel in ran_selections.items() if label != first}
        sel_b: Selection | None = others.get("gold") or next(iter(others.values()), None)
        if sel_a is not None and sel_b is None and first is not None:
            peer_solver, peer_baseline = arm_factories[first]()
            peer = f"{first}_peer"
            sel_b = _run_and_verify_arm(peer, peer_solver, peer_baseline, f"arm_{re.sub(r'[^a-zA-Z0-9_-]+', '_', peer)}")

        if sel_a is not None and sel_b is not None:
            try:
                comp = benchmark.compare_portfolios(
                    [sel_a],
                    [sel_b],
                    grade_workers=max(1, workers),
                    draws=200,
                    seed=0,
                    role_clients=active_role_clients,
                )
                row = comp.per_benchmark.get(bench.name)
                if row is None:
                    issues.append(_issue("e2e.compare", "error", f"{bench.name!r}: compare_portfolios missing row for {bench.name!r}"))
                elif int(row["n_paired"]) != len(sample_cases):
                    issues.append(
                        _issue(
                            "e2e.compare",
                            "error",
                            f"{bench.name!r}: compare_portfolios paired {row['n_paired']}/{len(sample_cases)} cases",
                        )
                    )
                rendered = score.format_portfolio_compare(comp)
                if not rendered.strip():
                    issues.append(_issue("e2e.compare", "error", f"{bench.name!r}: format_portfolio_compare returned empty output"))
            except Exception as exc:
                issues.append(_issue("e2e.compare", "error", f"{bench.name!r}: compare_portfolios failed: {type(exc).__name__}: {exc}"))

    return issues, metrics


def check_scorer_and_e2e(
    bench: Benchmark,
    data_root: Path,
    scratch: Path,
    *,
    sample_limit: int = 3,
    workers: int = 4,
) -> list[ConformanceIssue]:
    """Run mini E2E slice (`run_portfolio` + `judged` + `GradeBook` + `compare`) and malformed-output probes."""
    issues, _ = _run_scorer_and_e2e(bench, data_root, scratch, sample_limit=sample_limit, workers=workers)
    return issues


def verify_benchmark(
    bench: Benchmark,
    data_root: Path | None = None,
    *,
    run_e2e: bool = True,
    require_data: bool = False,
    sample_limit: int = 3,
    workers: int = 4,
    resource_pool: ReplicaPool | None = None,
) -> ConformanceReport:
    """Orchestrate static metadata + role-guard checks always, plus dataset + E2E checks when data exists."""
    t_total = time.perf_counter()
    issues: list[ConformanceIssue] = []
    timings: dict[str, float] = {}
    metrics: dict[str, Any] = {
        "kind": str(bench.kind),
        "metric": bench.metric,
        "sources": len(bench.sources),
        "roles": len(bench.roles),
        "ingested": False,
    }

    t0 = time.perf_counter()
    meta_issues = check_metadata(bench)
    timings["metadata_s"] = round(time.perf_counter() - t0, 4)
    issues.extend(meta_issues)

    t0 = time.perf_counter()
    role_issues = check_role_guards(bench)
    timings["role_guards_s"] = round(time.perf_counter() - t0, 4)
    issues.extend(role_issues)

    if data_root is None:
        if require_data:
            issues.append(_issue("dataset.present", "error", f"{bench.name!r}: data_root not provided (require_data=True)"))
        else:
            issues.append(_issue("dataset.present", "info", f"{bench.name!r}: no data_root provided; ran static checks only"))
    else:
        root = Path(data_root).expanduser()
        directory = root / bench.name
        has_any_dataset_file = any((directory / fname).is_file() for fname in (dataset.MANIFEST, dataset.ITEMS, dataset.KEY))
        if not has_any_dataset_file:
            if require_data:
                issues.append(_issue("dataset.present", "error", f"{bench.name!r}: dataset not ingested at {directory} (require_data=True)"))
            else:
                issues.append(
                    _issue("dataset.present", "info", f"{bench.name!r}: dataset not ingested at {directory}; skipped dataset and E2E checks")
                )
        else:
            metrics["ingested"] = True
            t0 = time.perf_counter()
            ds_issues = check_ingested_dataset(bench, directory)
            timings["dataset_s"] = round(time.perf_counter() - t0, 4)
            issues.extend(ds_issues)

            if (directory / dataset.MANIFEST).is_file():
                try:
                    m = dataset.manifest(directory)
                    metrics["cases"] = m.cases
                    metrics["splits"] = dict(m.splits)
                except Exception:
                    pass

            fatal_static = any(
                i.severity == "error" and i.check in ("metadata.kind", "metadata.hooks", "metadata.modality_hooks")
                for i in meta_issues
            )
            fatal_dataset = any(
                i.severity == "error"
                and i.check in ("dataset.present", "dataset.snapshot", "dataset.manifest", "dataset.items_read", "dataset.key_read", "dataset.non_empty", "dataset.key_coverage")
                for i in ds_issues
            )
            if not fatal_dataset:
                t0 = time.perf_counter()
                contract_issues = check_operational_contracts(
                    bench,
                    dataset.cases(directory, split=None),
                    dataset.key(directory),
                    resource_pool=resource_pool,
                )
                timings["contracts_s"] = round(time.perf_counter() - t0, 4)
                issues.extend(contract_issues)
            if run_e2e and not fatal_static and not fatal_dataset:
                t0 = time.perf_counter()
                with tempfile.TemporaryDirectory(prefix=f"br-verify-{bench.name}-") as scratch_dir:
                    e2e_issues, e2e_metrics = _run_scorer_and_e2e(
                        bench,
                        root,
                        Path(scratch_dir),
                        sample_limit=sample_limit,
                        workers=workers,
                    )
                timings["e2e_s"] = round(time.perf_counter() - t0, 4)
                issues.extend(e2e_issues)
                metrics.update(e2e_metrics)

    timings["total_s"] = round(time.perf_counter() - t_total, 4)
    passed = not any(i.severity == "error" for i in issues)
    return ConformanceReport(
        benchmark=bench.name,
        passed=passed,
        issues=tuple(issues),
        metrics=metrics,
        timings=timings,
    )


def format_conformance_markdown(reports: Sequence[ConformanceReport]) -> str:
    """Format one or more `ConformanceReport`s as a concise Markdown table plus issue details."""
    lines = [
        "| benchmark | status | ingested | errors | warnings | time_s | summary |",
        "| :-- | :-- | :-- | --: | --: | --: | :-- |",
    ]
    details: list[str] = []
    for rep in reports:
        errs = [i for i in rep.issues if i.severity == "error"]
        warns = [i for i in rep.issues if i.severity == "warning"]
        status = "PASS" if rep.passed else "FAIL"
        ing = "yes" if rep.metrics.get("ingested") else "no"
        total_s = rep.timings.get("total_s", 0.0)
        parts: list[str] = []
        if "cases" in rep.metrics:
            parts.append(f"cases={rep.metrics['cases']}")
        if "floor_mean" in rep.metrics:
            parts.append(f"floor={rep.metrics['floor_mean']:.4g}")
        if "gold_mean" in rep.metrics:
            parts.append(f"gold={rep.metrics['gold_mean']:.4g}")
        if errs:
            parts.append(errs[0].check)
        elif not parts:
            parts.append("static-ok")
        summary = ", ".join(parts).replace("|", "\\|")
        lines.append(f"| {rep.benchmark} | {status} | {ing} | {len(errs)} | {len(warns)} | {total_s:.2f} | {summary} |")
        for issue in rep.issues:
            if issue.severity in ("error", "warning"):
                details.append(f"- **{rep.benchmark}** [{issue.severity}] `{issue.check}`: {issue.message}")
    if details:
        lines.append("")
        lines.extend(details)
    return "\n".join(lines)


__all__ = [
    "SITE_PLACEHOLDER_KEYS",
    "ConformanceIssue",
    "ConformanceReport",
    "Severity",
    "check_ingested_dataset",
    "check_metadata",
    "check_operational_contracts",
    "check_placeholder_resource_closure",
    "check_record_size_budget",
    "check_role_guards",
    "check_scorer_and_e2e",
    "extract_site_placeholders",
    "format_conformance_markdown",
    "format_source_snippet",
    "pin_source_url",
    "verify_benchmark",
]
