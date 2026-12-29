"""Automatic per-benchmark reliability assessment and `RELIABILITY.md` / `reliability.json` generation.

Every `benchrunner ingest` automatically runs `write_reliability_docs()` to persist an honest,
implementation-independent reliability card alongside the ingested dataset (`<data>/<bench>/RELIABILITY.md`
and `reliability.json`). `assess_reliability()` also works pre-ingestion for `benchrunner info`.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import platform
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from . import audit, dataset
from .types import Misconfigured, ProvenanceClass, TaskKind

if TYPE_CHECKING:
    from .benchmark import Benchmark

RELIABILITY_MD = dataset.RELIABILITY_MD
RELIABILITY_JSON = dataset.RELIABILITY_JSON

_DOCKER_AMD64_BENCHMARKS = frozenset(
    {"swebench_lite", "swebench_verified", "swebench_multilingual", "terminal_bench", "theagentcompany", "webarena_verified", "visualwebarena", "llm_pysc2"}
)
_DOCKER_MULTIARCH_BENCHMARKS = frozenset({"openra_rl", "excytin"})
_BROWSER_BENCHMARKS = frozenset({"videogamebench_dos"})
_LIVE_WEB_BROWSER_BENCHMARKS = frozenset({"online_mind2web"})
_SANDBOX_CODE_BENCHMARKS = frozenset(
    {"humaneval", "humaneval_plus", "mbpp_plus", "bigcodebench", "livecodebench", "cruxeval", "ds1000", "spider", "aider_polyglot", "matharena"}
)
_SIMULATOR_EXTRA_BENCHMARKS = frozenset(
    {"alfworld", "crafter", "dm_control", "gym_robotics", "hanabi", "libero", "metaworld", "rtb", "scienceworld", "twc"}
)


class ReliabilityReport(BaseModel):
    """Structured reliability, provenance, integrity, and platform report for one benchmark."""

    model_config = ConfigDict(frozen=True)

    benchmark: str
    kind: str
    metric: str
    area: str = ""
    licence: str = ""
    generated_at: str = ""
    ingested: bool = False
    source_mode: str = "local"
    platform_tier: str = "linux+mac (pure Python)"
    host_platform: str = ""
    host_ready: bool = True
    host_readiness_note: str = "ready"
    max_parallel: int = 0
    provenance: str = "unpinned"
    upstream_repo: str = ""
    upstream_commit: str = ""
    dataset_revision: str = ""
    scorer_symbol: str = ""
    grading_revision: str = ""
    environment_revision: str = ""
    scorer_note: str = ""
    uncredited_references: int = 0
    unscored_when_idle: bool = False
    has_case_filter: bool = False
    roles: tuple[dict[str, Any], ...] = ()
    total_cases: int = 0
    splits: dict[str, int] = {}
    duplicate_prompts: int = 0
    split_overlaps: int = 0
    payload_lint_issues: int = 0
    case_id_leaks: int = 0
    shortcut_audit: dict[str, float] = {}
    shortcut_leaks: tuple[str, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    reliability_grade: str = "high"


def infer_platform_tier(bench: Benchmark, mode: str) -> str:
    """Classify practical Linux/macOS execution requirements for `bench`."""
    if bench.name in {"webarena_verified", "visualwebarena"}:
        return "docker (linux/amd64) + Playwright"
    if bench.name in _LIVE_WEB_BROWSER_BENCHMARKS:
        return "linux+mac (Playwright browser + live web)"
    if bench.name in _DOCKER_AMD64_BENCHMARKS:
        return "docker (linux/amd64)"
    if bench.name == "excytin":
        return "docker (MySQL + 1.6 GB archive)"
    if bench.name in _DOCKER_MULTIARCH_BENCHMARKS:
        return "docker (multi-arch)"
    if bench.name in _BROWSER_BENCHMARKS:
        return "linux+mac (Playwright browser + DOSBox)"
    if bench.upstream and bench.upstream.image_digest:
        return "docker (containerized)"
    if mode == "external":
        return "external runtime"
    if bench.name in _SANDBOX_CODE_BENCHMARKS:
        return "linux+mac (sandboxed code/math; macOS lacks Linux RLIMIT_AS caps)"
    if bench.name in _SIMULATOR_EXTRA_BENCHMARKS:
        return "linux+mac (optional simulator extra)"
    if bench.task_kind is TaskKind.WORKSPACE:
        return "linux+mac (workspace + toolchain)"
    return "linux+mac (pure Python)"


def _check_host_readiness(bench: Benchmark, data_root: Path | None = None) -> tuple[bool, str]:
    if bench.check_ready is None:
        return True, "ready"
    ctx = dataset.using_data_dir(data_root) if data_root is not None else contextlib.nullcontext()
    try:
        with ctx:
            bench.check_ready()
        return True, "ready"
    except Misconfigured as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def assess_reliability(
    bench: Benchmark,
    directory: Path | None = None,
    *,
    check_host: bool = True,
    data_root: Path | None = None,
) -> ReliabilityReport:
    """Compute a complete reliability, provenance, integrity, and platform report for `bench`."""
    from .sets import source_mode

    mode = source_mode(bench)
    tier = infer_platform_tier(bench, mode)
    host_plat = f"{sys.platform}/{platform.machine()}" if check_host else "portable"
    eff_root = data_root or (directory.parent if directory is not None else None)
    if check_host:
        host_ready, host_note = _check_host_readiness(bench, eff_root)
    else:
        host_ready, host_note = True, "not checked at ingest (run `benchrunner info` to check host readiness)"

    up = bench.upstream
    provenance = up.provenance.value if up is not None else "unpinned"
    warnings_list: list[str] = []

    if up is None:
        warnings_list.append("No UpstreamPin metadata declared; upstream parity cannot be verified automatically.")
    elif up.provenance is ProvenanceClass.HARNESS_DERIVED:
        warnings_list.append("Primary metric provenance is harness_derived (not an upstream leaderboard scorer).")
    if bench.uncredited_references:
        warnings_list.append("Reference solutions are not scored identically to candidate outputs (`uncredited_references=True`).")
    if bench.unscored_when_idle:
        warnings_list.append("Idle/empty baseline produces unmeasured records rather than a baseline floor.")
    if bench.measurable_here is not None:
        warnings_list.append("Some cases require optional host libraries (`measurable_here` predicate active).")
    if not host_ready:
        warnings_list.append(f"Not ready on this host ({host_plat}): {host_note}")
    if bench.roles:
        grading_roles = [r for r in bench.roles if r.grading]
        if grading_roles:
            officials = ", ".join(f"{r.name}={r.official_model or 'unspecified'}" for r in grading_roles)
            warnings_list.append(
                f"LLM-graded benchmark ({officials}): scores depend on the bound judge model; self-judging is blocked by default."
            )
    if mode == "gated":
        warnings_list.append("Upstream dataset is gated; requires explicit opt-in and HF_TOKEN.")
    elif mode == "manual":
        warnings_list.append("Requires manual source staging under `<data>/<bench>/raw/` before ingestion.")

    ingested = False
    total_cases = 0
    splits: dict[str, int] = {}
    dup_prompts = 0
    overlaps = 0
    lint_count = 0
    id_leaks = 0
    shortcut_scores: dict[str, float] = {}
    shortcut_leaks: list[str] = []

    audit_failed = False
    if directory is not None and (directory / dataset.ITEMS).is_file():
        ingested = True
        with contextlib.suppress(Exception):
            manifest = dataset.manifest(directory)
            splits = {k: int(v) for k, v in manifest.splits.items()}
            total_cases = sum(splits.values())
            dup_prompts = int(manifest.copies)
        try:
            all_cases = dataset.cases(directory, split=None)
            if not total_cases:
                total_cases = len(all_cases)
            grp_overlaps, content_overlaps = audit.split_overlaps(all_cases)
            overlaps = grp_overlaps + content_overlaps
            lint_count = len(audit.lint_payloads(all_cases))
            ans = dataset.key(directory) if (directory / dataset.KEY).is_file() else {}
            id_leaks = len(audit.case_id_leaks(all_cases, ans)) if ans else 0
            if overlaps:
                warnings_list.append(
                    f"Split overlaps detected ({grp_overlaps} group, {content_overlaps} content) across splits."
                )
            if lint_count:
                warnings_list.append(f"{lint_count} payload lint issue(s) found (possible private/split key leakage).")
            if id_leaks:
                warnings_list.append(f"{id_leaks} case ID(s) appear to leak answer labels.")
            if dup_prompts:
                warnings_list.append(f"{dup_prompts} duplicate prompt(s) detected across ingested cases.")
            if bench.audit is not None and all_cases and ans:
                aud = bench.audit(all_cases, ans)
                shortcut_scores = {k: round(float(v), 4) for k, v in aud.scores.items()}
                shortcut_scores["se"] = round(float(aud.error), 4)
                chance = float(aud.scores.get("chance", 0.0))
                if aud.leaks:
                    for name, val in aud.leaks.items():
                        shortcut_leaks.append(f"{name}={val:.3f} (chance={chance:.3f}, se={aud.error:.3f})")
                    warnings_list.append(
                        f"Closed-question shortcut leak(s) > 3 SE above chance without reading evidence: {', '.join(shortcut_leaks)}."
                    )
        except Exception as exc:
            audit_failed = True
            warnings_list.append(f"Dataset audit incomplete: {type(exc).__name__}: {exc}")

    # Objective reliability grade (informational — never filters cases or alters upstream scores).
    severe = overlaps > 0 or lint_count > 0 or id_leaks > 0 or up is None or len(shortcut_leaks) >= 2
    minor = bool(shortcut_leaks) or dup_prompts > 0 or bool(bench.roles) or (check_host and not host_ready) or bool(bench.uncredited_references)
    grade = "incomplete" if audit_failed else ("caveated" if severe else ("moderate" if minor else "high"))

    role_entries = tuple(
        {"name": r.name, "grading": r.grading, "official_model": r.official_model} for r in bench.roles
    )
    source_entries = tuple(
        {"file": s.file, "url": s.url, "sha256": s.sha256, "gated": s.gated} for s in bench.sources
    )

    return ReliabilityReport(
        benchmark=bench.name,
        kind=bench.kind,
        metric=bench.metric,
        area=bench.area,
        licence=bench.licence,
        generated_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        ingested=ingested,
        source_mode=mode,
        platform_tier=tier,
        host_platform=host_plat,
        host_ready=host_ready,
        host_readiness_note=host_note,
        max_parallel=bench.max_parallel,
        provenance=provenance,
        upstream_repo=up.repo if up else "",
        upstream_commit=up.commit if up else "",
        dataset_revision=up.dataset_revision if up else "",
        scorer_symbol=up.scorer_symbol if up else "",
        grading_revision=bench.grading_revision,
        environment_revision=bench.environment_revision,
        scorer_note=bench.scorer_note,
        uncredited_references=bench.uncredited_references,
        unscored_when_idle=bench.unscored_when_idle,
        has_case_filter=bench.measurable_here is not None,
        roles=role_entries,
        total_cases=total_cases,
        splits=splits,
        duplicate_prompts=dup_prompts,
        split_overlaps=overlaps,
        payload_lint_issues=lint_count,
        case_id_leaks=id_leaks,
        shortcut_audit=shortcut_scores,
        shortcut_leaks=tuple(shortcut_leaks),
        sources=source_entries,
        warnings=tuple(warnings_list),
        reliability_grade=grade,
    )


def format_reliability_markdown(report: ReliabilityReport) -> str:
    """Render `ReliabilityReport` as a clean, self-contained `RELIABILITY.md` document."""
    lines: list[str] = [
        f"# Reliability Report: `{report.benchmark}`",
        "",
        f"> **Reliability grade:** `{report.reliability_grade}` | **Modality:** `{report.kind}` | **Primary metric:** `{report.metric}` | **Platform:** `{report.platform_tier}`",
        "",
        f"Generated: `{report.generated_at}` on `{report.host_platform}`.",
        "",
    ]

    if report.warnings:
        lines.append("## Caveats & Warnings")
        lines.append("")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(
        [
            "## Upstream Provenance & Parity",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Provenance | `{report.provenance}` |",
            f"| Upstream repo | `{report.upstream_repo or '—'}` |",
            f"| Upstream commit | `{report.upstream_commit or '—'}` |",
            f"| Dataset revision | `{report.dataset_revision or '—'}` |",
            f"| Scorer symbol | `{report.scorer_symbol or '—'}` |",
            f"| Grading revision | `{report.grading_revision or '—'}` |",
            f"| Environment revision | `{report.environment_revision or '—'}` |",
            f"| Area / Licence | {report.area or '—'} / {report.licence or '—'} |",
            "",
        ]
    )

    if report.scorer_note:
        lines.extend(
            [
                "### Upstream Scorer Notes & Quirks",
                "",
                report.scorer_note,
                "",
            ]
        )

    lines.extend(
        [
            "## Platform & Runtime Readiness",
            "",
            f"- **Platform tier:** {report.platform_tier}",
            f"- **Host status (`{report.host_platform}`):** {'READY' if report.host_ready else 'NOT READY — ' + report.host_readiness_note}",
            f"- **Max concurrency:** {'unlimited (adaptive)' if report.max_parallel == 0 else str(report.max_parallel)}",
            f"- **Source mode:** `{report.source_mode}`",
            "",
        ]
    )

    if report.roles:
        lines.extend(
            [
                "## Auxiliary Model Roles",
                "",
                "| Role | Affects Score (`grading`) | Upstream Official Model |",
                "|---|---|---|",
            ]
        )
        for r in report.roles:
            lines.append(f"| `{r['name']}` | `{'yes' if r['grading'] else 'no'}` | `{r['official_model'] or 'unspecified'}` |")
        lines.append("")

    if report.ingested:
        split_str = ", ".join(f"{k}={v}" for k, v in sorted(report.splits.items())) or "—"
        lines.extend(
            [
                "## Ingested Dataset Audit",
                "",
                "| Check | Result |",
                "|---|---|",
                f"| Total cases | {report.total_cases} ({split_str}) |",
                f"| Duplicate prompts | {report.duplicate_prompts} |",
                f"| Split group overlaps | {report.split_overlaps} |",
                f"| Payload lint issues | {report.payload_lint_issues} |",
                f"| Case-ID answer leaks | {report.case_id_leaks} |",
                "",
            ]
        )
        if report.shortcut_audit:
            lines.extend(
                [
                    "### Closed-Question Shortcut Floor Audit",
                    "",
                    "Scores achieved by blind baselines without reading the evidence:",
                    "",
                    "| Baseline | Score |",
                    "|---|---|",
                ]
            )
            for name, val in report.shortcut_audit.items():
                lines.append(f"| `{name}` | `{val:.4f}` |")
            lines.append("")
            if report.shortcut_leaks:
                lines.append(f"**Detected leaks (> 3 SE above chance):** {', '.join(report.shortcut_leaks)}")
                lines.append("")

    if report.sources:
        lines.extend(
            [
                "## Pinned Sources",
                "",
                "| File | SHA-256 | Gated | URL |",
                "|---|---|---|---|",
            ]
        )
        for s in report.sources:
            sha = (s["sha256"][:16] + "…") if s["sha256"] else "unpinned"
            lines.append(f"| `{s['file']}` | `{sha}` | `{'yes' if s['gated'] else 'no'}` | {s['url'] or 'manual'} |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.part"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def write_reliability_docs(
    bench: Benchmark,
    directory: Path,
    *,
    check_host: bool = False,
    data_root: Path | None = None,
) -> ReliabilityReport:
    """Assess `bench` at `directory` and atomically write `RELIABILITY.md` and `reliability.json` into `directory`.

    When called during `dataset.write(..., after_write=...)`, `directory` is the staging snapshot so both
    reliability files publish atomically with `items.jsonl`, `key.jsonl`, and `manifest.json` via `_publish()`.
    """
    target_dir = dataset.snapshot(directory)
    report = assess_reliability(bench, target_dir, check_host=check_host, data_root=data_root)
    md_text = format_reliability_markdown(report)
    json_text = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    _atomic_write_text(target_dir / RELIABILITY_MD, md_text)
    _atomic_write_text(target_dir / RELIABILITY_JSON, json_text)
    return report


def load_reliability_report(directory: Path) -> ReliabilityReport | None:
    """Load an existing `reliability.json` from an ingested benchmark directory, or `None` if absent."""
    path = directory / RELIABILITY_JSON
    if not path.is_file():
        return None
    try:
        return ReliabilityReport.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


__all__ = [
    "RELIABILITY_JSON",
    "RELIABILITY_MD",
    "ReliabilityReport",
    "assess_reliability",
    "format_reliability_markdown",
    "infer_platform_tier",
    "load_reliability_report",
    "write_reliability_docs",
]
