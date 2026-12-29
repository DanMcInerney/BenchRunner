"""Format-based test-check ingestion and recount verification.

Stores only compact 4-int counts plus artifact SHA-256 (never unbounded test arrays),
distinguishes missing/unreadable artifacts from genuine 0.0 scores ("absence is never zero"),
and recounts solely to flag contradiction against upstream's reported scalar.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CheckFormat(StrEnum):
    CTRF = "ctrf"
    JUNIT = "junit"
    JSONL_ASSERTS = "jsonl-asserts"
    KEYED_BOOLEANS = "keyed-booleans"


class CheckState(StrEnum):
    READ = "read"
    NO_ARTIFACT = "no_artifact"
    UNREADABLE = "unreadable"
    NOT_READ = "not_read"


class CheckSummary(BaseModel):
    """Compact per-attempt verification summary; never clips large test suites."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: CheckState
    passed: int = 0
    failed: int = 0
    errored: int = 0
    skipped: int = 0
    artifact_sha256: str = ""
    error: str = ""

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errored + self.skipped

    @property
    def countable(self) -> int:
        return self.passed + self.failed + self.errored

    def aggregate(self, mode: Literal["fraction", "all_or_nothing"] = "all_or_nothing") -> float | None:
        """Compute scalar strictly when tests actually ran; returns None on absence or 0 tests."""
        if self.state is not CheckState.READ or self.countable == 0:
            return None
        if mode == "fraction":
            return self.passed / self.countable
        return 1.0 if (self.failed == 0 and self.errored == 0 and self.passed > 0) else 0.0


def ingest_checks(path: Path | None, fmt: CheckFormat) -> CheckSummary:
    """Parse one upstream verification artifact into a compact `CheckSummary`."""
    if path is None or not path.is_file():
        return CheckSummary(state=CheckState.NO_ARTIFACT)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        if fmt is CheckFormat.CTRF:
            return _parse_ctrf(raw, digest)
        if fmt is CheckFormat.JUNIT:
            return _parse_junit(raw, digest)
        if fmt is CheckFormat.JSONL_ASSERTS:
            return _parse_jsonl_asserts(raw, digest)
        if fmt is CheckFormat.KEYED_BOOLEANS:
            return _parse_keyed_booleans(raw, digest)
    except Exception as exc:
        return CheckSummary(state=CheckState.UNREADABLE, artifact_sha256=digest, error=f"{type(exc).__name__}: {exc}")
    return CheckSummary(state=CheckState.UNREADABLE, artifact_sha256=digest, error=f"unsupported format {fmt!r}")


def _parse_ctrf(raw: bytes, digest: str) -> CheckSummary:
    doc = json.loads(raw.decode("utf-8"))
    results = doc.get("results") or {}
    tests = results.get("tests")
    if not isinstance(tests, list):
        raise ValueError("CTRF missing results.tests list")
    passed = failed = errored = skipped = 0
    for item in tests:
        status = str(item.get("status", "")).lower()
        if status == "passed":
            passed += 1
        elif status == "failed":
            failed += 1
        elif status in ("skipped", "pending"):
            skipped += 1
        else:
            errored += 1
    return CheckSummary(state=CheckState.READ, passed=passed, failed=failed, errored=errored, skipped=skipped, artifact_sha256=digest)


def _parse_junit(raw: bytes, digest: str) -> CheckSummary:
    root = ET.fromstring(raw.decode("utf-8"))
    cases = list(root.iter("testcase"))
    passed = failed = errored = skipped = 0
    for tc in cases:
        if tc.find("failure") is not None:
            failed += 1
        elif tc.find("error") is not None:
            errored += 1
        elif tc.find("skipped") is not None:
            skipped += 1
        else:
            passed += 1
    return CheckSummary(state=CheckState.READ, passed=passed, failed=failed, errored=errored, skipped=skipped, artifact_sha256=digest)


def _parse_jsonl_asserts(raw: bytes, digest: str) -> CheckSummary:
    passed = failed = errored = skipped = 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("skipped"):
            skipped += 1
        elif row.get("error"):
            errored += 1
        elif bool(row.get("passed")):
            passed += 1
        else:
            failed += 1
    return CheckSummary(state=CheckState.READ, passed=passed, failed=failed, errored=errored, skipped=skipped, artifact_sha256=digest)


def _parse_keyed_booleans(raw: bytes, digest: str) -> CheckSummary:
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("keyed-booleans expects JSON object")
    passed = sum(1 for v in doc.values() if v is True)
    failed = sum(1 for v in doc.values() if v is False)
    errored = len(doc) - passed - failed
    return CheckSummary(state=CheckState.READ, passed=passed, failed=failed, errored=errored, artifact_sha256=digest)


def check_scalar_agreement(
    summary: CheckSummary,
    upstream_scalar: float | None,
    *,
    aggregate: Literal["fraction", "all_or_nothing"] = "all_or_nothing",
    tolerance: float = 1e-3,
) -> str | None:
    """Return an integrity error message if upstream's scalar contradicts the ingested checks, else None."""
    if upstream_scalar is None:
        return None
    if summary.state is CheckState.NO_ARTIFACT:
        return f"upstream reported scalar {upstream_scalar:.4f} but check artifact is missing"
    if summary.state is CheckState.UNREADABLE:
        return f"upstream reported scalar {upstream_scalar:.4f} but check artifact is unreadable ({summary.error})"
    if summary.state is CheckState.READ and summary.countable == 0:
        return f"upstream reported scalar {upstream_scalar:.4f} on 0 executed tests (possible test-collection crash)"
    recount = summary.aggregate(aggregate)
    if recount is not None and abs(recount - upstream_scalar) > tolerance:
        return f"score recount disagrees: upstream={upstream_scalar:.4f} vs checks({aggregate})={recount:.4f}"
    return None
