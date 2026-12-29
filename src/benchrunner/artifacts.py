"""Content-addressed JSON artifact store for bulky trial payloads.

Offloads large payloads (HAR network traces, base64 screenshots, long episode
traces, and oversized fields) out of `records.jsonl` into immutable,
content-addressed blobs at `<run_dir>/artifacts/<sha256>.json`, leaving compact
self-describing `$br_artifact` references inline.

Invariants:
- Content-addressed deduplication: identical canonical JSON encodes to one SHA-256
  blob written atomically via temp file + `os.replace`.
- Integrity & path safety: references must match `artifacts/<64-lowercase-hex>.json`
  strictly, symlinks and directory escapes are rejected, and every read verifies
  byte length and SHA-256 digest before decoding.
- Transparent hydration: compact on-disk `Record`s keep `records.jsonl` tiny and
  fast to scan while `grades.digest(record)` cryptographically commits to every
  offloaded blob via its SHA-256; graders receive verbatim hydrated outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from .runner import Record

ARTIFACT_REF_KEY = "$br_artifact"
ARTIFACTS_DIR = "artifacts"
MEDIA_TYPE_JSON = "application/json"
OFFLOAD_THRESHOLD_BYTES = 16_384
BULKY_FIELD_THRESHOLD_BYTES = 4_096
BULKY_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "network_trace",
        "screenshots_b64",
        "captured_images_b64",
        "ref_images_b64",
        "screenshot_b64",
        "final_screenshot_b64",
        "har",
        "image_b64",
    }
)

_LOWER_HEX = frozenset("0123456789abcdef")
_REF_FIELDS = frozenset({"sha256", "path", "media_type", "bytes"})
_REF_KEY_BYTES = f'"{ARTIFACT_REF_KEY}"'.encode()


@dataclass(frozen=True)
class ArtifactRef:
    """Validated descriptor for one content-addressed JSON blob under `<run_dir>/artifacts/`."""

    sha256: str
    path: str
    bytes: int | None = None
    media_type: str = MEDIA_TYPE_JSON

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sha256": self.sha256,
            "path": self.path,
            "media_type": self.media_type,
        }
        if self.bytes is not None:
            payload["bytes"] = self.bytes
        return {ARTIFACT_REF_KEY: payload}


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _LOWER_HEX for ch in value)


def _is_trivial_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (bool, float)):
        return True
    return isinstance(value, int) and value.bit_length() < 1024


def _encode_canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _try_encode_canonical(value: Any) -> bytes | None:
    try:
        return _encode_canonical(value)
    except (TypeError, ValueError):
        return None


def _atomic_write_bytes(dest: Path, raw: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    tmp = dest.with_name(f".{dest.name}.{nonce}.tmp")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _verified_blob_path(run_dir: Path, sha: str) -> Path:
    if not _is_sha256(sha):
        raise ValueError(f"invalid artifact sha256: {sha!r}")
    rel_path = f"{ARTIFACTS_DIR}/{sha}.json"
    raw_path = run_dir / ARTIFACTS_DIR / f"{sha}.json"
    if raw_path.is_symlink():
        raise ValueError(f"artifact path may not be a symlink: {rel_path}")
    artifacts_root = (run_dir / ARTIFACTS_DIR).resolve()
    resolved = raw_path.resolve()
    if resolved.parent != artifacts_root:
        raise ValueError(f"artifact path escapes artifacts directory: {rel_path}")
    return resolved


def parse_artifact_ref(obj: Any) -> ArtifactRef | None:
    """Validate and parse a `$br_artifact` reference dict, or return `None` if invalid."""
    if not isinstance(obj, Mapping) or len(obj) != 1 or ARTIFACT_REF_KEY not in obj:
        return None
    meta = obj[ARTIFACT_REF_KEY]
    if not isinstance(meta, Mapping) or not set(meta).issubset(_REF_FIELDS):
        return None
    sha = meta.get("sha256")
    if not _is_sha256(sha):
        return None
    expected_path = f"{ARTIFACTS_DIR}/{sha}.json"
    if meta.get("path") != expected_path:
        return None
    media_type = meta.get("media_type", MEDIA_TYPE_JSON)
    if media_type != MEDIA_TYPE_JSON:
        return None
    raw_bytes = meta.get("bytes")
    if raw_bytes is not None and (isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes < 0):
        return None
    return ArtifactRef(sha256=sha, path=expected_path, bytes=raw_bytes, media_type=MEDIA_TYPE_JSON)


def is_artifact_ref(obj: Any) -> bool:
    """Return `True` iff `obj` is a valid `$br_artifact` reference with strict relative path."""
    return parse_artifact_ref(obj) is not None


def _write_encoded_blob(run_dir: Path, raw: bytes) -> dict[str, Any]:
    sha = hashlib.sha256(raw).hexdigest()
    rel_path = f"{ARTIFACTS_DIR}/{sha}.json"
    dest = run_dir / ARTIFACTS_DIR / f"{sha}.json"
    if dest.is_symlink():
        raise ValueError(f"artifact path may not be a symlink: {rel_path}")
    if not dest.is_file():
        _atomic_write_bytes(dest, raw)
    return ArtifactRef(sha256=sha, path=rel_path, bytes=len(raw), media_type=MEDIA_TYPE_JSON).to_dict()


def write_blob(run_dir: Path, value: Any) -> dict[str, Any]:
    """Canonically JSON-encode `value`, persist `<run_dir>/artifacts/<sha256>.json` atomically, and return its ref."""
    return _write_encoded_blob(run_dir, _encode_canonical(value))


def read_blob(run_dir: Path, ref: Mapping[str, Any]) -> Any:
    """Validate `ref`, read `<run_dir>/artifacts/<sha256>.json`, verify length and SHA-256, and decode JSON."""
    parsed = parse_artifact_ref(ref)
    if parsed is None:
        raise ValueError(f"invalid artifact reference: {ref!r}")
    resolved = _verified_blob_path(run_dir, parsed.sha256)
    if not resolved.is_file():
        raise FileNotFoundError(f"missing artifact blob: {resolved}")
    raw = resolved.read_bytes()
    if parsed.bytes is not None and len(raw) != parsed.bytes:
        raise ValueError(f"artifact size mismatch for {parsed.path}: expected {parsed.bytes} bytes, got {len(raw)}")
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != parsed.sha256:
        raise ValueError(f"artifact digest mismatch for {parsed.path}: expected {parsed.sha256}, got {actual_sha}")
    return json.loads(raw)


def _below_string_bound(value: Any, threshold: int) -> bool:
    # With ensure_ascii=False, each character encodes to at most 6 JSON bytes (\uXXXX), plus 2 quotes.
    return isinstance(value, str) and (len(value) * 6 + 2) < threshold


def _offload(
    value: Any,
    run_dir: Path,
    *,
    threshold_bytes: int,
    bulky_threshold_bytes: int,
) -> Any:
    if _is_trivial_scalar(value) or _below_string_bound(value, threshold_bytes):
        return value
    if is_artifact_ref(value):
        return value
    if isinstance(value, Mapping):
        changed = False
        compacted: dict[Any, Any] = {}
        for k, v in value.items():
            if _is_trivial_scalar(v) or is_artifact_ref(v):
                nv = v
            elif isinstance(k, str) and k in BULKY_FIELD_NAMES:
                if _below_string_bound(v, bulky_threshold_bytes):
                    nv = v
                else:
                    raw = _try_encode_canonical(v)
                    if raw is not None and len(raw) >= bulky_threshold_bytes:
                        nv = _write_encoded_blob(run_dir, raw)
                    elif isinstance(v, Mapping):
                        nv = _offload(
                            v,
                            run_dir,
                            threshold_bytes=threshold_bytes,
                            bulky_threshold_bytes=bulky_threshold_bytes,
                        )
                    else:
                        nv = v
            elif isinstance(v, Mapping):
                nv = _offload(
                    v,
                    run_dir,
                    threshold_bytes=threshold_bytes,
                    bulky_threshold_bytes=bulky_threshold_bytes,
                )
            elif _below_string_bound(v, threshold_bytes):
                nv = v
            else:
                raw = _try_encode_canonical(v)
                nv = _write_encoded_blob(run_dir, raw) if (raw is not None and len(raw) >= threshold_bytes) else v
            if nv is not v:
                changed = True
            compacted[k] = nv
        candidate = compacted if changed else value
        raw = _try_encode_canonical(candidate)
        if raw is not None and len(raw) >= threshold_bytes:
            return _write_encoded_blob(run_dir, raw)
        return candidate
    raw = _try_encode_canonical(value)
    if raw is not None and len(raw) >= threshold_bytes:
        return _write_encoded_blob(run_dir, raw)
    return value


def offload_value(
    value: Any,
    run_dir: Path,
    *,
    threshold_bytes: int = OFFLOAD_THRESHOLD_BYTES,
    bulky_threshold_bytes: int = BULKY_FIELD_THRESHOLD_BYTES,
) -> Any:
    """Recursively offload bulky fields in `value` into `<run_dir>/artifacts/<sha256>.json` refs."""
    if threshold_bytes < 0 or bulky_threshold_bytes < 0:
        raise ValueError("artifact offload thresholds must be non-negative")
    return _offload(
        value,
        run_dir,
        threshold_bytes=threshold_bytes,
        bulky_threshold_bytes=bulky_threshold_bytes,
    )


def offload_record(
    record: Record,
    run_dir: Path,
    *,
    threshold_bytes: int = OFFLOAD_THRESHOLD_BYTES,
    bulky_threshold_bytes: int = BULKY_FIELD_THRESHOLD_BYTES,
) -> Record:
    """Offload bulky payloads across `record.output`, `record.exchanges`, and `record.meta`."""
    if threshold_bytes < 0 or bulky_threshold_bytes < 0:
        raise ValueError("artifact offload thresholds must be non-negative")
    new_output = _offload(
        record.output,
        run_dir,
        threshold_bytes=threshold_bytes,
        bulky_threshold_bytes=bulky_threshold_bytes,
    )
    ex_changed = False
    new_ex_list: list[dict[str, Any]] = []
    for ex in record.exchanges:
        nex = _offload(
            ex,
            run_dir,
            threshold_bytes=threshold_bytes,
            bulky_threshold_bytes=bulky_threshold_bytes,
        )
        if nex is not ex:
            ex_changed = True
        new_ex_list.append(nex)
    new_exchanges = tuple(new_ex_list) if ex_changed else record.exchanges
    new_meta = _offload(
        record.meta,
        run_dir,
        threshold_bytes=threshold_bytes,
        bulky_threshold_bytes=bulky_threshold_bytes,
    )
    if new_output is record.output and new_exchanges is record.exchanges and new_meta is record.meta:
        return record
    return record.model_copy(update={"output": new_output, "exchanges": new_exchanges, "meta": new_meta})


def _resolve(value: Any, run_dir: Path, seen: frozenset[str]) -> Any:
    if _is_trivial_scalar(value) or isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if ARTIFACT_REF_KEY in value:
            ref = parse_artifact_ref(value)
            if ref is None:
                raise ValueError(f"invalid artifact reference: {value!r}")
            if ref.sha256 in seen:
                raise ValueError(f"cyclic artifact reference detected: {ref.sha256}")
            loaded = read_blob(run_dir, value)
            return _resolve(loaded, run_dir, seen | {ref.sha256})
        changed = False
        out: dict[Any, Any] = {}
        for k, v in value.items():
            nv = _resolve(v, run_dir, seen)
            if nv is not v:
                changed = True
            out[k] = nv
        return out if changed else value
    if isinstance(value, list):
        changed = False
        out_list: list[Any] = []
        for item in value:
            ni = _resolve(item, run_dir, seen)
            if ni is not item:
                changed = True
            out_list.append(ni)
        return out_list if changed else value
    if isinstance(value, tuple):
        changed = False
        out_items: list[Any] = []
        for item in value:
            ni = _resolve(item, run_dir, seen)
            if ni is not item:
                changed = True
            out_items.append(ni)
        return tuple(out_items) if changed else value
    return value


def resolve_value(value: Any, run_dir: Path) -> Any:
    """Recursively replace every `$br_artifact` reference in `value` with its verified blob payload."""
    return _resolve(value, run_dir, frozenset())


def resolve_record(record: Record, run_dir: Path) -> Record:
    """Return a `Record` with all `$br_artifact` refs in `output`, `exchanges`, and `meta` hydrated."""
    new_output = resolve_value(record.output, run_dir)
    new_exchanges = resolve_value(record.exchanges, run_dir)
    new_meta = resolve_value(record.meta, run_dir)
    if new_output is record.output and new_exchanges is record.exchanges and new_meta is record.meta:
        return record
    return record.model_copy(update={"output": new_output, "exchanges": new_exchanges, "meta": new_meta})


def referenced_blobs(value: Any) -> set[str]:
    """Return the set of `sha256` digests referenced by `$br_artifact` refs anywhere in `value` or `Record`."""
    found: set[str] = set()

    def _walk(obj: Any) -> None:
        if _is_trivial_scalar(obj) or isinstance(obj, str):
            return
        if isinstance(obj, Mapping):
            if (ref := parse_artifact_ref(obj)) is not None:
                found.add(ref.sha256)
                return
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, BaseModel):
            for name in type(obj).model_fields:
                _walk(getattr(obj, name))

    _walk(value)
    return found


def copy_referenced_artifacts(records: Sequence[Record], src_dir: Path, dst_dir: Path) -> int:
    """Atomically copy all blobs referenced by `records` (including nested refs) from `src_dir` to `dst_dir`."""
    initial = referenced_blobs(records)
    if not initial or src_dir.resolve() == dst_dir.resolve():
        return 0
    pending = deque(sorted(initial))
    seen: set[str] = set()
    copied = 0
    while pending:
        sha = pending.popleft()
        if sha in seen:
            continue
        seen.add(sha)
        src_path = _verified_blob_path(src_dir, sha)
        if not src_path.is_file():
            raise FileNotFoundError(f"missing artifact blob: {src_path}")
        raw = src_path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != sha:
            raise ValueError(f"artifact digest mismatch for {ARTIFACTS_DIR}/{sha}.json: expected {sha}, got {actual_sha}")
        if _REF_KEY_BYTES in raw:
            for nested_sha in referenced_blobs(json.loads(raw)):
                if nested_sha not in seen:
                    pending.append(nested_sha)
        dst_path = dst_dir / ARTIFACTS_DIR / f"{sha}.json"
        if dst_path.is_symlink():
            raise ValueError(f"destination artifact path may not be a symlink: {ARTIFACTS_DIR}/{sha}.json")
        if not dst_path.is_file():
            _atomic_write_bytes(dst_path, raw)
            copied += 1
    return copied


__all__ = [
    "ARTIFACTS_DIR",
    "ARTIFACT_REF_KEY",
    "BULKY_FIELD_NAMES",
    "BULKY_FIELD_THRESHOLD_BYTES",
    "MEDIA_TYPE_JSON",
    "OFFLOAD_THRESHOLD_BYTES",
    "ArtifactRef",
    "copy_referenced_artifacts",
    "is_artifact_ref",
    "offload_record",
    "offload_value",
    "parse_artifact_ref",
    "read_blob",
    "referenced_blobs",
    "resolve_record",
    "resolve_value",
    "write_blob",
]
