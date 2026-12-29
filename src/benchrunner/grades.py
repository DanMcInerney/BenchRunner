"""Grader-owned evidence, separate from append-only solver attempts.

The run directory belongs to the evaluator. Only expose the task API and the
per-attempt workspace to untrusted processes. Hashes detect stale evidence,
they cannot make a solver-writable directory trustworthy.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

from pydantic import BaseModel, ConfigDict, FiniteFloat

from .plan import RunPlan
from .runner import Record
from .types import ScoringStatus, canonical_json


class Grade(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    metrics: dict[str, FiniteFloat]
    error: str = ""


class GradedRecord(Record):
    """Read-only join for downstream consumers. Never parsed from solver input."""

    metrics: dict[str, FiniteFloat]


def digest(record: Record) -> str:
    return hashlib.sha256(canonical_json(record.model_dump(mode="json")).encode()).hexdigest()


class GradeBook(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str
    key_sha256: str = ""
    # Keep archived and custom runs interpretable without the current benchmark registry.
    metric: str = ""
    higher_is_better: bool = True
    kind: str = ""
    header: dict
    results: dict[str, Grade] = {}

    def join(self, record: Record) -> GradedRecord:
        grade = self.results.get(digest(record))
        status = ScoringStatus.NONE if grade is None else ScoringStatus.ERROR if grade.error else ScoringStatus.OK
        return GradedRecord(**record.model_dump(exclude={"scoring_status"}), scoring_status=status, metrics=grade.metrics if grade else {})

    def publish(self, directory: Path) -> None:
        versions = directory / "grades"
        versions.mkdir(exist_ok=True)
        path = versions / f"{self.revision}.json"
        nonce = f"{os.getpid()}.{secrets.token_hex(4)}"
        tmp = path.with_name(f".{path.name}.{nonce}.part")
        try:
            tmp.write_text(self.model_dump_json() + "\n", encoding="utf-8")
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        pointer = directory / "grades.current"
        tmp_ptr = pointer.with_name(f".{pointer.name}.{nonce}.part")
        try:
            tmp_ptr.write_text(self.revision, encoding="utf-8")
            tmp_ptr.replace(pointer)
        except BaseException:
            tmp_ptr.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, directory: Path, revision: str | None = None) -> GradeBook:
        revision = revision or (directory / "grades.current").read_text().strip()
        if len(revision) != 64 or not all(c in "0123456789abcdef" for c in revision):
            raise ValueError("invalid grade revision")
        book = cls.model_validate_json((directory / "grades" / f"{revision}.json").read_bytes())
        if book.revision != revision or book.header != json.loads((directory / "run.json").read_text()):
            raise ValueError("grade revision or run header changed")
        if "execution_sha256" in book.header:
            RunPlan.for_run(directory, book.header)
        return book
