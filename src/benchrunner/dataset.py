"""A downloaded benchmark on disk: what a solver may see, and the answers, kept strictly apart.

`items.jsonl` holds cases with no field for an answer. `key.jsonl` holds ground-truth
answers and is read only by scoring and auditing, never by a solver or HTTP task server.
`manifest.json` pins both files by SHA-256 so scoring rejects mismatched keys.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import tempfile
import time
import urllib.parse
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

from .context import current_trial_context, using_trial_context
from .types import Misconfigured

ITEMS, KEY, MANIFEST, AUX = "items.jsonl", "key.jsonl", "manifest.json", "aux.jsonl"
RELIABILITY_MD, RELIABILITY_JSON = "RELIABILITY.md", "reliability.json"
SPLITS = ("dev", "heldout", "vault")
_CONTENT_DISP_FILENAME_RE = re.compile(r"""filename\*?=(?:UTF-8'')?["']?([^"';\r\n]+)["']?""", re.IGNORECASE)

@contextlib.contextmanager
def using_data_dir(root: Path | None) -> Iterator[None]:
    """Temporarily bind `default_data_dir()` to `root` within the current execution context."""
    if root is None:
        yield
        return
    with using_trial_context(data_dir=root.expanduser()):
        yield


def default_data_dir() -> Path:
    """Resolve default benchmark cache dir: active context, `BENCHRUNNER_DATA_DIR`, or `~/.cache/benchrunner/benchmarks`."""
    ctx = current_trial_context()
    if ctx is not None and ctx.data_dir is not None:
        return ctx.data_dir
    env = os.environ.get("BENCHRUNNER_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path("~/.cache/benchrunner/benchmarks").expanduser()


DATA_DIR = default_data_dir()


@dataclass(frozen=True)
class Case:
    """One unit of a benchmark, as the answering side sees it. Contains no answer field."""

    id: str
    payload: dict[str, Any]
    group: str = ""
    """Cases sharing a source (document, conversation, DB) stay on one side of a split and resample together."""
    split: str = ""
    """Optional explicit split pin (`"dev"`, `"heldout"`, or `"vault"`); empty lets `write()` split deterministically by hash."""
    aux: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """Private non-answer data for pure-code reference baselines only; written to `aux.jsonl`, never `items.jsonl`."""


class Source(BaseModel):
    """One upstream source file pinned by content SHA-256."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str
    sha256: str
    url: str = ""
    gated: bool = False


class Manifest(BaseModel):
    """What an ingested benchmark directory holds and where it came from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    cases: int
    splits: dict[str, int]
    copies: int
    items_sha256: str
    key_sha256: str
    sources: tuple[Source, ...] = ()
    licence: str = ""


def _row_band(answer: Any) -> str:
    return str(answer["band"]) if isinstance(answer, Mapping) and answer.get("band") else ""


def _group_band(items: Sequence[tuple[Case, Any, str, str]]) -> str:
    """Canonical stratum band for a grouped unit: sorted unique non-empty item bands joined by `|`."""
    bands = sorted({_row_band(row[1]) for row in items if _row_band(row[1])})
    return "|".join(bands)


def write(
    directory: Path,
    name: str,
    pairs: Iterable[tuple[Case, Any]],
    *,
    heldout: float = 0.5,
    vault: float = 0.0,
    sources: tuple[Source, ...] = (),
    licence: str = "",
    placed: Callable[[Case], str | None] | None = None,
    preserve_groups: bool = False,
    after_write: Callable[[Path], None] | None = None,
) -> Manifest:
    """Write `items.jsonl`, `key.jsonl`, and `manifest.json` with leak-free group/content splits."""
    if not (0.0 <= heldout <= 1.0):
        raise ValueError(f"benchmark {name!r}: heldout must lie in [0, 1], got {heldout}")
    if not (0.0 <= vault <= 1.0):
        raise ValueError(f"benchmark {name!r}: vault must lie in [0, 1], got {vault}")
    if heldout + vault > 1.0 + 1e-12:
        raise ValueError(f"benchmark {name!r}: heldout + vault must be <= 1.0, got {heldout + vault}")
    rows: list[tuple[Case, Any, str]] = []
    tied: dict[str, str] = {}
    seen: set[str] = set()
    for case, answer in pairs:
        if case.id in seen:
            raise ValueError(f"benchmark {name!r}: two cases are called {case.id!r}")
        seen.add(case.id)
        rows.append((case, answer, _tie_source(tied, case)))
    if not rows:
        raise ValueError(f"benchmark {name!r}: cannot write an empty dataset (0 cases)")
    rows.sort(key=lambda row: _rank(row[0].id))
    fixed: dict[str, str] = {}
    for case, _, content in rows:
        split = placed(case) if placed is not None else (case.split or None)
        if split is None:
            continue
        if split not in SPLITS:
            raise ValueError(f"benchmark {name!r}: case {case.id!r} was placed in {split!r}, not one of {SPLITS}")
        least = _least(tied, content)
        existing = fixed.setdefault(least, split)
        if existing != split:
            raise ValueError(f"benchmark {name!r}: case {case.id!r} is tied to cases placed in another split ({existing!r} vs {split!r})")
    assigned: list[tuple[Case, Any, str, str]] = []
    for case, answer, content in rows:
        least = _least(tied, content)
        if least in fixed:
            split = fixed[least]
        else:
            frac = _fraction(least)
            if vault > 0.0 and frac < vault:
                split = "vault"
            elif frac < vault + heldout:
                split = "heldout"
            else:
                split = "dev"
        assigned.append((case, answer, content, split))

    # Order each split with low-discrepancy stratified jitter across answer `band`s (exact `_rank` order when unbanded)
    # so any `--limit` prefix preserves band proportions without creating predictable label alternation.
    # When `preserve_groups=True`, cases sharing `Case.group` stay adjacent AND groups interleave across canonical bands.
    ordered: list[tuple[Case, Any, str, str]] = []
    if preserve_groups:
        by_split_group: dict[tuple[str, str], list[tuple[Case, Any, str, str]]] = defaultdict(list)
        for row in assigned:
            by_split_group[(row[3], row[0].group or row[0].id)].append(row)
        for split_name in SPLITS:
            groups_in_split = [
                (gname, sorted(items, key=lambda row: _rank(row[0].id)))
                for (sp, gname), items in by_split_group.items()
                if sp == split_name
            ]
            by_band: dict[str, list[tuple[str, list[tuple[Case, Any, str, str]]]]] = defaultdict(list)
            for gname, items in groups_in_split:
                by_band[_group_band(items)].append((gname, items))
            if len(by_band) <= 1:
                groups_in_split.sort(key=lambda pair: _rank(pair[0]))
                for _, items in groups_in_split:
                    ordered.extend(items)
            else:
                keyed_groups: list[tuple[float, int, list[tuple[Case, Any, str, str]]]] = []
                for bucket in by_band.values():
                    bucket.sort(key=lambda pair: _rank(pair[0]))
                    n_b = len(bucket)
                    for i, (gname, items) in enumerate(bucket):
                        jitter = rank(gname, "strat") / 2**64
                        keyed_groups.append(((i + jitter) / n_b, _rank(gname), items))
                keyed_groups.sort(key=lambda item: (item[0], item[1]))
                for _, _, items in keyed_groups:
                    ordered.extend(items)
    else:
        by_split_band: dict[tuple[str, str], list[tuple[Case, Any, str, str]]] = defaultdict(list)
        for row in assigned:
            by_split_band[(row[3], _row_band(row[1]))].append(row)
        for split_name in SPLITS:
            buckets = [items for (sp, _), items in by_split_band.items() if sp == split_name]
            if len(buckets) <= 1:
                for items in buckets:
                    ordered.extend(items)
            else:
                keyed: list[tuple[float, int, tuple[Case, Any, str, str]]] = []
                for items in buckets:
                    n_b = len(items)
                    for i, row in enumerate(items):
                        jitter = rank(row[0].id, "strat") / 2**64
                        keyed.append(((i + jitter) / n_b, _rank(row[0].id), row))
                keyed.sort(key=lambda item: (item[0], item[1]))
                ordered.extend(row for _, _, row in keyed)

    splits: Counter[str] = Counter()
    has_aux = any(row[0].aux for row in ordered)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory
    # Stage under `.staging-*` (never `.snapshot-*`) so concurrent `_publish()` pruning cannot delete an in-progress write.
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=target))
    try:
        with contextlib.ExitStack() as stack:
            items = stack.enter_context(open(staging / (ITEMS + ".part"), "w", encoding="utf-8"))
            key_file = stack.enter_context(open(staging / (KEY + ".part"), "w", encoding="utf-8"))
            aux_file = stack.enter_context(open(staging / (AUX + ".part"), "w", encoding="utf-8")) if has_aux else None
            for case, answer, _, split in ordered:
                splits[split] += 1
                items.write(json.dumps({"id": case.id, "group": case.group, "split": split, "payload": case.payload}, sort_keys=True) + "\n")
                key_file.write(json.dumps({"id": case.id, "answer": answer}, sort_keys=True) + "\n")
                if aux_file is not None and case.aux:
                    aux_file.write(json.dumps({"id": case.id, "aux": case.aux}, sort_keys=True) + "\n")
        os.replace(staging / (ITEMS + ".part"), staging / ITEMS)
        os.replace(staging / (KEY + ".part"), staging / KEY)
        if has_aux:
            os.replace(staging / (AUX + ".part"), staging / AUX)
        split_counts = {"dev": splits["dev"], "heldout": splits["heldout"]}
        if vault > 0.0 or splits["vault"] > 0:
            split_counts["vault"] = splits["vault"]
        manifest = Manifest(
            name=name,
            cases=len(rows),
            splits=split_counts,
            copies=len(rows) - len({content for _, _, content in rows}),
            items_sha256=sha256(staging / ITEMS),
            key_sha256=sha256(staging / KEY),
            sources=sources,
            licence=licence,
        )
        (staging / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if after_write is not None:
            after_write(staging)
        _publish(target, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _publish(target: Path, staging: Path) -> None:
    """Publish an entire generation with one rename, preserving flat reader paths and pruning old snapshots."""
    from .sandbox import HostLease

    active = target / ".active"
    files = (ITEMS, KEY, AUX, MANIFEST, RELIABILITY_MD, RELIABILITY_JSON)

    def switch(dest: Path, relative: str, tmp_dir: Path) -> None:
        tmp = tmp_dir / f".link-{dest.name}.{os.getpid()}.{secrets.token_hex(4)}"
        tmp.symlink_to(relative)
        tmp.replace(dest)

    with HostLease(target / ".publish.lock"):
        snapshot_dir = target / f".snapshot-{secrets.token_hex(8)}"
        staging.rename(snapshot_dir)
        previous_name = os.readlink(active) if active.is_symlink() else ""
        for name in files:
            path = target / name
            if not path.is_symlink() or os.readlink(path) != f".active/{name}":
                switch(path, f".active/{name}", snapshot_dir)
        switch(active, snapshot_dir.name, snapshot_dir)
        keep = {snapshot_dir.name}
        if previous_name:
            keep.add(previous_name)
        for entry in target.iterdir():
            if entry.is_dir() and entry.name.startswith(".snapshot-") and entry.name not in keep:
                shutil.rmtree(entry, ignore_errors=True)


def snapshot(directory: Path) -> Path:
    """Resolve the active immutable `.snapshot-*` directory (or return `directory` if already resolved)."""
    active = directory / ".active"
    if not active.is_symlink():
        return directory
    path = active.resolve(strict=True)
    if path.parent != directory.resolve() or not path.name.startswith(".snapshot-"):
        raise ValueError("invalid dataset snapshot")
    return path


def _least(tied: dict[str, str], name: str) -> str:
    tied.setdefault(name, name)
    least = name
    while tied[least] != least:
        least = tied[least]
    while tied[name] != least:
        tied[name], name = least, tied[name]
    return least


def _tie(tied: dict[str, str], one: str, other: str) -> None:
    a, b = _least(tied, one), _least(tied, other)
    tied[max(a, b)] = min(a, b)


def _tie_source(tied: dict[str, str], case: Case) -> str:
    content = public_content(case.payload)
    if case.group:
        _tie(tied, content, f"group {case.group}")
    return content


def _extract_stratum_field(case: Case, field_path: str) -> str:
    """Extract a canonical string stratum value from `case` (`group`/`split`/`id`) or dotted `case.payload` path."""
    if field_path in ("id", "group", "split"):
        return str(getattr(case, field_path, ""))
    cur: Any = case.payload
    for part in field_path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return ""
    if isinstance(cur, (list, tuple, set, frozenset)):
        return "+".join(sorted(str(x) for x in cur))
    return "" if cur is None else str(cur)


def _dedupe_groups(items: Sequence[Case]) -> list[Case]:
    seen: set[str] = set()
    kept: list[Case] = []
    for c in items:
        if c.group:
            if c.group in seen:
                continue
            seen.add(c.group)
        kept.append(c)
    return kept


def cases(
    directory: Path,
    split: str | None = "dev",
    limit: int = 0,
    shard: tuple[int, int] = (1, 1),
    ids: Sequence[str] | None = None,
    *,
    exclude_ids: Sequence[str] | None = None,
    sample: Literal["head", "random", "stratified"] = "head",
    seed: int = 0,
    stratify_by: Sequence[str] = (),
    unique_groups: bool = False,
    filter_fn: Callable[[Case], bool] | None = None,
) -> list[Case]:
    """Load cases from `items.jsonl` deterministically by split, limit, shard, ids, exclusions, stratification, and unique groups."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; use one of {SPLITS}")
    if sample not in ("head", "random", "stratified"):
        raise ValueError(f"unknown sample mode {sample!r}; use 'head', 'random', or 'stratified'")
    index, count = shard
    if not 1 <= index <= count:
        raise ValueError(f"shard {index}/{count}: the first number runs from 1 to the second")
    snap = snapshot(directory)
    excluded = frozenset(exclude_ids or ())
    if ids is not None:
        by_id: dict[str, Case] = {}
        wanted = set(ids)
        with open(snap / ITEMS, encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                if row["id"] in wanted:
                    by_id[row["id"]] = Case(id=row["id"], payload=row["payload"], group=row["group"], split=row["split"])
        missing = [name for name in ids if name not in by_id]
        if missing:
            raise KeyError(f"unknown case id(s) in {directory.name}: {missing[:5]}")
        if len(wanted) != len(ids):
            raise ValueError("duplicate case ids")
        if split is not None and any(c.split != split for c in by_id.values()):
            raise ValueError(f"explicit case outside requested {split} split")
        selected = [by_id[name] for name in ids if name not in excluded]
        if filter_fn is not None:
            selected = [c for c in selected if filter_fn(c)]
        if unique_groups:
            selected = _dedupe_groups(selected)
        return [c for c in selected[: limit or None] if _rank(c.id) % count == index - 1]
    found: list[Case] = []
    with open(snap / ITEMS, encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if (split is None or row["split"] == split) and row["id"] not in excluded:
                case = Case(id=row["id"], payload=row["payload"], group=row["group"], split=row["split"])
                if filter_fn is None or filter_fn(case):
                    found.append(case)
    strata = tuple(str(k).strip() for k in stratify_by if str(k).strip())
    if sample == "random" and (limit or unique_groups):
        found = sorted(found, key=lambda c: rank(c.id, f"sample:{seed}"))
        if unique_groups:
            found = _dedupe_groups(found)
        if limit:
            found = found[:limit]
    elif sample == "stratified" and (limit or unique_groups or strata):
        target = limit if limit else len(found)
        band_fn: Callable[[Case], Hashable] = (
            (lambda c: tuple(_extract_stratum_field(c, f) for f in strata))
            if strata
            else (lambda c: c.group or str(c.payload.get("data", {}).get("category", "")))
        )
        found = evenly(found, band_fn, target, lambda c: f"{seed}:{c.id}", unique_group=(lambda c: c.group) if unique_groups else None)
    else:
        if unique_groups:
            found = _dedupe_groups(found)
        if limit:
            found = found[:limit]
    return [case for case in found if _rank(case.id) % count == index - 1]


def sample_cases(
    directory: Path,
    exclude_ids: set[str],
    count: int = 2,
    split: str = "dev",
) -> list[Case]:
    """Keep the same source and duplicate-content boundaries as the dataset split."""
    if count <= 0:
        return []
    pool = cases(directory, split=split)
    excluded: set[str] = set()
    if exclude_ids.intersection(c.id for c in pool):
        tied: dict[str, str] = {}
        contents = {c.id: _tie_source(tied, c) for c in pool}
        blocked = {_least(tied, contents[k]) for k in exclude_ids if k in contents}
        excluded.update(k for k, content in contents.items() if _least(tied, content) in blocked)
    return [c for c in pool if c.id not in excluded][:count]


def key(directory: Path) -> dict[str, Any]:
    """Ground-truth answers from `key.jsonl`. Only scoring, auditing, and self-checks read this."""
    with open(snapshot(directory) / KEY, encoding="utf-8") as lines:
        return {row["id"]: row["answer"] for row in map(json.loads, lines)}


def aux_digest(directory: Path) -> str:
    path = snapshot(directory) / AUX
    return sha256(path) if path.is_file() else ""


def aux(directory: Path) -> dict[str, dict[str, Any]]:
    """Private non-answer auxiliary data for reference baselines from `aux.jsonl` (empty if absent)."""
    path = snapshot(directory) / AUX
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as lines:
        return {row["id"]: row["aux"] for row in map(json.loads, lines)}


def manifest(directory: Path) -> Manifest:
    path = snapshot(directory) / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"no benchmark at {directory}: ingest it first")
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))


def suite_fingerprint(
    directories: Mapping[str, Path],
    *,
    split: str | None = "heldout",
    limit: int | None = None,
    ids: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic content-addressed Merkle snapshot over a benchmark suite."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; use one of {SPLITS}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    if ids is not None:
        unknown = sorted(set(ids) - set(directories))
        if unknown:
            raise KeyError(f"ids specified for unknown benchmark(s): {unknown}")

    from .types import canonical_json

    benchmarks: dict[str, dict[str, Any]] = {}
    for name in sorted(directories):
        directory = Path(directories[name])
        m = manifest(directory)
        bench_ids = ids.get(name) if ids is not None else None
        selected = cases(
            directory,
            split=split,
            limit=limit or 0,
            ids=bench_ids,
        )
        sorted_ids = sorted(c.id for c in selected)
        case_ids_sha = hashlib.sha256(canonical_json(sorted_ids).encode("utf-8")).hexdigest()
        benchmarks[name] = {
            "items_sha256": m.items_sha256,
            "case_ids_sha256": case_ids_sha,
            "n_cases": len(selected),
        }

    resolved_split = split if split is not None else "all"
    snapshot_body = {
        "version": 1,
        "split": resolved_split,
        "benchmarks": benchmarks,
    }
    fp = hashlib.sha256(canonical_json(snapshot_body).encode("utf-8")).hexdigest()
    return {
        "version": 1,
        "fingerprint": fp,
        "split": resolved_split,
        "benchmarks": benchmarks,
    }


_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_HF_HOSTS = frozenset({"huggingface.co", "hf.co"})


def _is_hf_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme.lower() == "https" and host in _HF_HOSTS


def _hf_http_auth_error(url: str, status: int, *, gated: bool, has_token: bool) -> Misconfigured:
    """Build a crisp, token-free `Misconfigured` message for HTTP 401/403 during fetch or pin."""
    parsed = urllib.parse.urlsplit(url)
    is_hf_host = (parsed.hostname or "").lower() in _HF_HOSTS
    if _is_hf_url(url) or is_hf_host or gated:
        if has_token:
            return Misconfigured(
                f"Hugging Face denied access (HTTP {status}) to {url}: "
                "verify HF_TOKEN is valid and that you have accepted the upstream dataset licence on Hugging Face."
            )
        return Misconfigured(
            f"Hugging Face requires authentication (HTTP {status}) for {url}: "
            "accept the upstream dataset licence on Hugging Face and export HF_TOKEN (or HUGGING_FACE_HUB_TOKEN)."
        )
    return Misconfigured(
        f"authentication failed (HTTP {status}) fetching {url}: "
        "verify required upstream credentials or access permissions."
    )


def fetch(
    source: Source,
    directory: Path,
    transport: httpx.BaseTransport | None = None,
    *,
    retries: int = 3,
    backoff: float = 0.5,
) -> Path:
    """Download `source` unless a file matching its pinned SHA-256 is already present, retrying transient HTTP errors."""
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    path = directory / source.file
    if path.is_file() and (not source.sha256 or sha256(path) == source.sha256):
        return path
    if not source.url:
        raise FileNotFoundError(f"{path} is missing or is not the pinned file, and its source names no URL")
    parsed_url = urllib.parse.urlsplit(source.url)
    is_hf = _is_hf_url(source.url)
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if source.gated:
        if parsed_url.scheme.lower() != "https":
            raise Misconfigured(
                f"{source.file} is a gated source and requires an https:// URL (refusing plaintext {source.url!r})."
            )
        if not hf_token:
            raise Misconfigured(
                f"{source.file} is a gated Hugging Face source ({source.url}): "
                "accept the upstream dataset licence on Hugging Face and export HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) before fetching."
            )
    headers = {"Authorization": f"Bearer {hf_token}"} if (is_hf and hf_token) else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
    for attempt_idx in range(retries + 1):
        digest = hashlib.sha256()
        try:
            with (
                httpx.Client(transport=transport, follow_redirects=True, timeout=180.0) as client,
                client.stream("GET", source.url, headers=headers) as response,
            ):
                response.raise_for_status()
                with open(part, "wb") as out:
                    for chunk in response.iter_bytes():
                        digest.update(chunk)
                        out.write(chunk)
        except httpx.HTTPStatusError as exc:
            part.unlink(missing_ok=True)
            status = exc.response.status_code
            if status in (401, 403):
                raise _hf_http_auth_error(source.url, status, gated=source.gated, has_token=bool(hf_token)) from None
            if status in _RETRYABLE_HTTP_STATUS and attempt_idx < retries:
                if backoff > 0:
                    time.sleep(min(30.0, backoff * (2**attempt_idx)))
                continue
            raise
        except httpx.TransportError:
            part.unlink(missing_ok=True)
            if attempt_idx < retries:
                if backoff > 0:
                    time.sleep(min(30.0, backoff * (2**attempt_idx)))
                continue
            raise
        if source.sha256 and digest.hexdigest() != source.sha256:
            part.unlink(missing_ok=True)
            raise ValueError(f"{source.url} has SHA-256 {digest.hexdigest()}, not the pinned {source.sha256}: nothing was kept")
        os.replace(part, path)
        return path
    raise AssertionError("unreachable")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank(text: str, purpose: str = "") -> int:
    """Deterministic 64-bit hash rank for a name, independent across distinct `purpose` tags."""
    return int.from_bytes(hashlib.blake2b(f"{purpose}\x1f{text}".encode(), digest_size=8).digest(), "big")


def draw[T](items: Iterable[T], count: int, name: Callable[[T], str]) -> list[T]:
    """Deterministic `count` items whose names hash lowest."""
    return sorted(items, key=lambda item: rank(name(item), "draw"))[:count]


def evenly[T](
    items: Iterable[T],
    band: Callable[[T], Hashable],
    count: int,
    name: Callable[[T], str],
    *,
    unique_group: Callable[[T], str] | None = None,
) -> list[T]:
    """Up to `count` items drawn round-robin across `band`s in deterministic hash order (optionally 1 per non-empty group)."""
    bands: dict[Hashable, list[T]] = defaultdict(list)
    for item in items:
        bands[band(item)].append(item)
    queues = {k: sorted(members, key=lambda item: rank(name(item), "draw")) for k, members in bands.items()}
    taken: list[T] = []
    seen_groups: set[str] = set()
    ordered_keys = sorted(queues, key=repr)
    while len(taken) < count:
        progressed = False
        for k in ordered_keys:
            q = queues[k]
            while q and len(taken) < count:
                cand = q.pop(0)
                if unique_group is not None:
                    grp = unique_group(cand)
                    if grp:
                        if grp in seen_groups:
                            continue
                        seen_groups.add(grp)
                taken.append(cand)
                progressed = True
                break
        if not progressed:
            break
    return taken


def one_each[T](items: Iterable[T], unit: Callable[[T], Hashable], name: Callable[[T], str]) -> Iterator[T]:
    """One item per `unit`, the one whose name hashes lowest."""
    kept: dict[Hashable, T] = {}
    for item in items:
        k = unit(item)
        if k not in kept or rank(name(item), "one each") < rank(name(kept[k]), "one each"):
            kept[k] = item
    return iter(kept.values())


def public_content(payload: dict[str, Any]) -> str:
    """Normalized public content digest shared by split audits and suite selection."""
    return hashlib.blake2b(json.dumps(_said(payload), sort_keys=True).encode(), digest_size=12).hexdigest()


def _said(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.lower().split())
    if isinstance(value, dict):
        return {name: _said(inner) for name, inner in value.items()}
    if isinstance(value, list | tuple):
        return [_said(inner) for inner in value]
    return value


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


def _infer_filename(url: str, content_disposition: str = "") -> str:
    if content_disposition:
        m = _CONTENT_DISP_FILENAME_RE.search(content_disposition)
        if m:
            candidate = Path(urllib.parse.unquote(m.group(1).strip())).name
            if _is_safe_rel_filename(candidate):
                return candidate
    parsed = urllib.parse.urlparse(url)
    candidate = Path(urllib.parse.unquote(parsed.path)).name
    if _is_safe_rel_filename(candidate):
        return candidate
    return "source.bin"


def pin_source_url(
    url: str,
    *,
    filename: str = "",
    gated: bool = False,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 180.0,
) -> tuple[Source, int]:
    """Stream `url` without buffering it in memory, returning `(Source(file, sha256, url, gated=...), byte_size)`."""
    cleaned_url = url.strip()
    parsed = urllib.parse.urlparse(cleaned_url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"pin requires a valid http(s):// URL, got {url!r}")
    if filename and not _is_safe_rel_filename(filename):
        raise ValueError(f"filename must be a safe relative path, got {filename!r}")

    is_hf_https = _is_hf_url(cleaned_url)
    is_hf_host = (parsed.hostname or "").lower() in _HF_HOSTS
    if gated and is_hf_host and parsed.scheme.lower() != "https":
        raise Misconfigured(f"gated Hugging Face URL must use https:// (refusing plaintext {cleaned_url!r})")
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if gated and is_hf_https and not hf_token:
        raise Misconfigured(
            f"gated Hugging Face URL ({cleaned_url}) requires authentication: "
            "accept the upstream dataset licence on Hugging Face and export HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) before pinning."
        )
    headers = {"Authorization": f"Bearer {hf_token}"} if (is_hf_https and hf_token) else {}

    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with (
            httpx.Client(transport=transport, follow_redirects=True, timeout=timeout) as client,
            client.stream("GET", cleaned_url, headers=headers) as resp,
        ):
            resp.raise_for_status()
            resolved_name = filename or _infer_filename(str(resp.url), resp.headers.get("content-disposition", ""))
            for chunk in resp.iter_bytes():
                digest.update(chunk)
                total_bytes += len(chunk)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            raise _hf_http_auth_error(cleaned_url, status, gated=bool(gated), has_token=bool(hf_token)) from None
        raise

    return Source(file=resolved_name, url=cleaned_url, sha256=digest.hexdigest(), gated=bool(gated)), total_bytes


def format_source_snippet(source: Source, byte_size: int, *, gated: bool = False) -> str:
    """Format a ready-to-paste Python `Source(...)` snippet with byte size comment."""
    lines = [
        f"# {byte_size:,} bytes",
        "Source(",
        f"    file={source.file!r},",
        f"    url={source.url!r},",
        f"    sha256={source.sha256!r},",
    ]
    if gated or source.gated:
        lines.append("    gated=True,")
    lines.append(")")
    return "\n".join(lines)


def _rank(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _fraction(text: str) -> float:
    return _rank(text) / 2**64
