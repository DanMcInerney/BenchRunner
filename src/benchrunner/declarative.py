"""Low-boilerplate declarative benchmark builders across `CLOSED`, `GENERATE`, and multi-turn `EPISODE` modalities.

Provides:
- `read_records`: zero-boilerplate loader for `.parquet`, `.jsonl`, `.json`, `.csv`, `.tsv`, `.zip`, and `.gz`
- `mc_benchmark`: declarative `CLOSED` multiple-choice benchmark builder
- `qa_benchmark`: declarative `GENERATE` builder with deterministic (`exact`, `normalized`, `numeric`,
  `regex`, `choice_letter`) and cached LLM-judge (`rubric_judge`, `reference_judge`, `pairwise_judge`) graders
- `dialogue_benchmark` & picklable `DialogueEnv`: multi-turn LLM-participant `EPISODE` builder for social
  reasoning, negotiation, persuasion, theory-of-mind, and user-simulator benchmarks
"""

from __future__ import annotations

import csv
import functools
import gzip
import io
import json
import math
import re
import sys
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from . import closed, dataset, generate, score
from . import roles as role_runtime
from .benchmark import Benchmark
from .dataset import Case, Source
from .runner import Work
from .types import (
    Env,
    FunctionSolver,
    ModelRequest,
    ModelRole,
    Observation,
    Outcome,
    ScoringError,
    Solver,
    SolveResult,
    TaskKind,
    UpstreamPin,
    Usage,
)

# -- Record reading -----------------------------------------------------------------------

_SUFFIX_FORMATS: Mapping[str, str] = {
    ".parquet": "parquet",
    ".pq": "parquet",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".json": "json",
    ".csv": "csv",
    ".tsv": "tsv",
    ".zip": "zip",
}


def _infer_format(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".gz"):
        lower = lower[:-3]
    suffix = Path(lower).suffix
    if suffix in _SUFFIX_FORMATS:
        return _SUFFIX_FORMATS[suffix]
    raise ValueError(f"cannot infer record format from {name!r}; specify fmt= explicitly")


def _extract_json_key(obj: Any, json_key: str) -> Any:
    if not json_key:
        return obj
    if isinstance(obj, Mapping) and json_key in obj:
        return obj[json_key]
    cur = obj
    for part in json_key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"json_key {json_key!r} not found (missing segment {part!r})")
    return cur


def _ensure_dict_rows(rows: Iterable[Any], source_label: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{source_label}: expected dict row at index {idx}, got {type(row).__name__}")
        out.append(dict(row))
    return out


def _parse_bytes(data: bytes, fmt: str, *, json_key: str = "", source_label: str = "") -> list[dict[str, Any]]:
    norm_fmt = fmt.strip().lower()
    if norm_fmt == "parquet":
        import pyarrow.parquet as pq

        return _ensure_dict_rows(pq.read_table(io.BytesIO(data)).to_pylist(), source_label)
    text = data.decode("utf-8-sig")
    if norm_fmt == "jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return _ensure_dict_rows(rows, source_label)
    if norm_fmt == "json":
        loaded = _extract_json_key(json.loads(text), json_key)
        if not isinstance(loaded, list):
            keys_hint = f" with keys {sorted(loaded)[:10]}" if isinstance(loaded, Mapping) else ""
            raise ValueError(f"{source_label}: expected JSON list (or pass json_key=...); got {type(loaded).__name__}{keys_hint}")
        return _ensure_dict_rows(loaded, source_label)
    if norm_fmt in ("csv", "tsv"):
        csv.field_size_limit(min(sys.maxsize, 1 << 30))
        delimiter = "\t" if norm_fmt == "tsv" else ","
        return [dict(row) for row in csv.DictReader(io.StringIO(text), delimiter=delimiter)]
    raise ValueError(f"unsupported record format {fmt!r}; expected one of parquet, jsonl, json, csv, tsv, zip")


def read_records(
    raw: Path,
    filename: str,
    *,
    fmt: str = "auto",
    json_key: str = "",
    member: str = "",
) -> list[dict[str, Any]]:
    """Read structured dict rows from `.parquet`, `.jsonl`, `.json`, `.csv`, `.tsv`, `.zip`, or `.gz`."""
    if not filename:
        raise ValueError("filename must be non-empty")
    path = raw / filename
    if not path.is_file():
        raise FileNotFoundError(f"source file not found: {path}")

    resolved_fmt = _infer_format(path.name) if fmt == "auto" else fmt.strip().lower()
    is_zip = resolved_fmt == "zip" or path.suffix.lower() == ".zip"
    if is_zip:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/") and not n.startswith("__MACOSX/") and not Path(n).name.startswith(".")]
            if member:
                if member not in zf.namelist():
                    raise FileNotFoundError(f"zip member {member!r} not found in {path.name}; available: {names[:10]}")
                chosen = member
            else:
                if len(names) != 1:
                    raise ValueError(f"{path.name} contains {len(names)} files ({names[:10]}); specify member=...")
                chosen = names[0]
            inner_fmt = _infer_format(chosen) if (fmt == "auto" or resolved_fmt == "zip") else resolved_fmt
            payload = zf.read(chosen)
            if chosen.lower().endswith(".gz"):
                payload = gzip.decompress(payload)
            return _parse_bytes(payload, inner_fmt, json_key=json_key, source_label=f"{path.name}:{chosen}")

    if resolved_fmt == "parquet" and not path.name.lower().endswith(".gz"):
        import pyarrow.parquet as pq

        return _ensure_dict_rows(pq.read_table(path).to_pylist(), path.name)

    payload = gzip.decompress(path.read_bytes()) if path.name.lower().endswith(".gz") else path.read_bytes()
    return _parse_bytes(payload, resolved_fmt, json_key=json_key, source_label=path.name)


# -- Declarative CLOSED multiple-choice builder -------------------------------------------


@dataclass(frozen=True)
class MCItem:
    """One declarative multiple-choice item converted into a leak-free `CLOSED` `(Case, key)` pair."""

    id: str
    evidence: str
    prompt: str
    options: Sequence[str]
    answer: int | Sequence[float]
    group: str = ""
    split: str = ""
    band: str = ""
    data: Mapping[str, Any] | None = None
    aux: Mapping[str, Any] | None = None
    images: Sequence[str] = ()


def _coerce_mc_pair(item: Any, *, fixed: bool, seed: int) -> tuple[Case, Any]:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Case):
        return item
    if isinstance(item, MCItem):
        cid, evidence, prompt, options, answer = item.id, item.evidence, item.prompt, item.options, item.answer
        group, split, band, data, aux, images = item.group, item.split, item.band, item.data, item.aux, item.images
    elif isinstance(item, Mapping):
        cid = str(item["id"])
        evidence = str(item.get("evidence", ""))
        prompt = str(item.get("prompt", "Which option is correct?"))
        options = item["options"]
        answer = item["answer"] if "answer" in item else item["answer_idx"]
        group = str(item.get("group", ""))
        split = str(item.get("split", ""))
        band = str(item.get("band", ""))
        data = item.get("data")
        aux = item.get("aux")
        images = item.get("images", ())
    elif isinstance(item, tuple) and 5 <= len(item) <= 9:
        padded = (*item, "", "", "", None)[:9]
        cid, evidence, prompt, options, answer, group, split, band, data = padded
        aux, images = None, ()
    else:
        raise TypeError(
            "mc_benchmark items must be MCItem, (Case, key), mapping, or 5..9-tuple "
            "(id, evidence, prompt, options, answer_idx[, group[, split[, band[, data]]]])"
        )

    opt_list = [str(o) for o in options]
    if len(opt_list) < 2:
        raise ValueError(f"case {cid!r}: multiple-choice requires at least 2 options, got {len(opt_list)}")
    if isinstance(answer, bool) or (isinstance(answer, int) and not (0 <= answer < len(opt_list))):
        raise ValueError(f"case {cid!r}: answer index {answer!r} out of range for {len(opt_list)} options")
    return closed.pair(
        str(cid),
        str(evidence),
        [(str(prompt), opt_list, answer)],
        group=str(group or ""),
        split=str(split or ""),
        data=dict(data) if data else None,
        aux=dict(aux) if aux else None,
        images=tuple(str(p) for p in images),
        band=str(band or ""),
        seed=seed,
        fixed=fixed,
    )


def mc_benchmark(
    name: str,
    read: Callable[[Path], Iterable[Any]] | None = None,
    *,
    area: str = "",
    mission: str = "",
    sources: tuple[Source, ...] = (),
    licence: str = "",
    heldout: float = 0.5,
    fixed: bool = False,
    seed: int = 0,
    placed: Callable[[Case], str | None] | None = None,
    grade_fn: Callable[[Case, Any, Any], Mapping[str, float]] = closed.grade,
    metric: str = "correct",
    baselines: Mapping[str, Work] | None = None,
    summary: score.SummaryFn | None = None,
    scale: score.Scale | None = None,
    upstream: UpstreamPin | None = None,
    scorer_note: str = "",
    preserve_groups: bool = False,
    source_file: str = "",
    fmt: str = "auto",
    json_key: str = "",
    member: str = "",
    extract: Callable[[dict[str, Any], int], Any] | None = None,
) -> Benchmark:
    """Declaratively build a `CLOSED` multiple-choice `Benchmark` from a reader or `(source_file, extract)`."""
    if read is None and (not source_file or extract is None):
        raise ValueError("mc_benchmark requires either read=... or both source_file=... and extract=...")

    def _read(raw: Path) -> Iterator[tuple[Case, Any]]:
        if read is not None:
            for item in read(raw):
                if item is not None:
                    yield _coerce_mc_pair(item, fixed=fixed, seed=seed)
        else:
            assert extract is not None
            for idx, row in enumerate(read_records(raw, source_file, fmt=fmt, json_key=json_key, member=member)):
                item = extract(row, idx)
                if item is not None:
                    yield _coerce_mc_pair(item, fixed=fixed, seed=seed)

    return closed.benchmark(
        name,
        _read,
        area=area,
        mission=mission,
        sources=sources,
        licence=licence,
        heldout=heldout,
        placed=placed,
        grade_fn=grade_fn,
        metric=metric,
        baselines=baselines,
        summary=summary,
        scale=scale,
        upstream=upstream,
        scorer_note=scorer_note,
        preserve_groups=preserve_groups,
    )


# -- Declarative GENERATE / QA builder (deterministic + LLM-judge) ------------------------

_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_PUNCT_RE = re.compile(r"[^\w\s]")
_HASH_NUM_RE = re.compile(r"####\s*([^\n]+)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUM_TOKEN_RE = re.compile(
    r"(?:-\$|\$-|[-+$])?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)?(?:[eE][-+]?\d+)?%?"
)
_CHOICE_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-Za-z])\)?\s*\}")
_CHOICE_EXPLICIT_RE = re.compile(
    r"(?:final\s+)?answer(?:\s+is)?\s*(?:[:=\-]|is)?\s*\(?([A-Za-z])\)?(?=[\s.,;:!?)}\]]|$)",
    re.IGNORECASE,
)
_CHOICE_STANDALONE_RE = re.compile(r"^\s*\(?([A-Za-z])\)?\.?\s*$")
_CHOICE_PREFIX_RE = re.compile(r"^\s*\(?([A-Za-z])\)?[.)]\s+")
_CHOICE_TAIL_RE = re.compile(r"(?:^|[\s(\[])([A-Z])(?=[.)\]]?\s*$)")

_DETERMINISTIC_GRADERS = frozenset({"exact", "normalized", "numeric", "regex", "choice_letter"})
_JUDGE_GRADERS = frozenset({"rubric_judge", "reference_judge", "pairwise_judge"})


@dataclass(frozen=True)
class QAItem:
    """One declarative generative QA item converted into a leak-free `GENERATE` `(Case, key)` pair."""

    id: str
    prompt: str
    answer: Any
    group: str = ""
    split: str = ""
    band: str = ""
    rubric: str = ""
    data: Mapping[str, Any] | None = None
    aux: Mapping[str, Any] | None = None
    images: Sequence[str] = ()


def _output_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        if "text" in output:
            return "" if output["text"] is None else str(output["text"])
        if "output" in output:
            return "" if output["output"] is None else str(output["output"])
        return json.dumps(dict(output), sort_keys=True)
    return str(output)


def _gold_values(answer: Any) -> list[Any]:
    if isinstance(answer, Mapping):
        for key in ("answers", "answer", "final", "expected", "reference", "baseline"):
            if key in answer and answer[key] is not None:
                val = answer[key]
                return list(val) if isinstance(val, list | tuple) else [val]
    if isinstance(answer, list | tuple):
        return list(answer)
    return [answer]


def _normalize_qa_text(text: str) -> str:
    lowered = text.strip().lower()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    collapsed = " ".join(no_punct.split())
    no_articles = " ".join(_ARTICLES_RE.sub(" ", collapsed).split())
    return no_articles or collapsed


def _parse_numeric_fragment(raw: str) -> tuple[Decimal | None, bool]:
    s = raw.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None, False
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    if not s:
        return None, False
    if "/" in s and s.count("/") == 1:
        num_s, den_s = s.split("/", 1)
        try:
            den = Decimal(den_s)
            if den == 0:
                return None, False
            dec = Decimal(num_s) / den
        except (InvalidOperation, ZeroDivisionError, ValueError):
            return None, False
        return (dec, is_pct) if dec.is_finite() else (None, False)
    try:
        dec = Decimal(s)
    except InvalidOperation:
        return None, False
    if not dec.is_finite():
        return None, False
    return dec, is_pct


def extract_number(text: str) -> tuple[Decimal | None, bool]:
    """Extract final numeric answer (preferring `####`, then `\\boxed{}`, else last numeric token)."""
    raw_text = str(text)
    hash_matches = _HASH_NUM_RE.findall(raw_text)
    if hash_matches:
        tokens = _NUM_TOKEN_RE.findall(hash_matches[-1])
        if tokens:
            val, pct = _parse_numeric_fragment(tokens[-1])
            if val is not None:
                return val, pct
    boxed_matches = _BOXED_RE.findall(raw_text)
    if boxed_matches:
        tokens = _NUM_TOKEN_RE.findall(boxed_matches[-1])
        if tokens:
            val, pct = _parse_numeric_fragment(tokens[-1])
            if val is not None:
                return val, pct
    tokens = _NUM_TOKEN_RE.findall(raw_text)
    for tok in reversed(tokens):
        val, pct = _parse_numeric_fragment(tok)
        if val is not None:
            return val, pct
    return None, False


def _numbers_match(
    pred: Decimal,
    pred_pct: bool,
    gold: Decimal,
    gold_pct: bool,
    *,
    atol: float,
    rtol: float,
) -> bool:
    candidates: list[tuple[Decimal, Decimal]] = [(pred, gold)]
    if pred_pct != gold_pct:
        if pred_pct:
            candidates.append((pred / Decimal(100), gold))
        else:
            candidates.append((pred, gold / Decimal(100)))
    for a, b in candidates:
        if atol == 0.0 and rtol == 0.0:
            if a == b:
                return True
        else:
            fa, fb = float(a), float(b)
            if math.isfinite(fa) and math.isfinite(fb) and math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol):
                return True
    return False


def extract_choice_letter(text: str) -> str | None:
    """Extract a single multiple-choice letter (`A`–`Z`) from free-form model output."""
    s = str(text).strip()
    if not s:
        return None
    for pat in (_CHOICE_BOXED_RE, _CHOICE_EXPLICIT_RE):
        matches = pat.findall(s)
        if matches:
            return matches[-1].upper()
    m = _CHOICE_STANDALONE_RE.match(s)
    if m:
        return m.group(1).upper()
    m = _CHOICE_PREFIX_RE.match(s)
    if m:
        return m.group(1).upper()
    m = _CHOICE_TAIL_RE.search(s)
    if m:
        return m.group(1).upper()
    return None


def _gold_choice_letter(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        if 0 <= value < 26:
            return chr(ord("A") + value)
        raise ScoringError(f"choice_letter index {value} out of A-Z range")
    s = str(value).strip()
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < 26:
            return chr(ord("A") + idx)
    extracted = extract_choice_letter(s)
    if extracted is not None:
        return extracted
    raise ScoringError(f"cannot determine gold choice letter from {value!r}")


def grade_exact(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Strict whitespace-stripped string exact match."""
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    pred = _output_text(output).strip()
    hit = float(any(pred == str(g).strip() for g in _gold_values(answer)))
    return {"score": hit, "exact": hit}


def grade_normalized(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Case-, punctuation-, whitespace-, and article-normalized QA string match."""
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    pred = _normalize_qa_text(_output_text(output))
    hit = float(bool(pred) and any(pred == _normalize_qa_text(str(g)) for g in _gold_values(answer)))
    return {"score": hit, "exact": hit}


def grade_numeric(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> dict[str, float]:
    """Extract and compare numeric answers (`####`, `\\boxed{}`, fractions, decimals, tolerances)."""
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    pred, pred_pct = extract_number(_output_text(output))
    if pred is None:
        return {"score": 0.0, "exact": 0.0}
    if isinstance(answer, Mapping) and "lower" in answer and "upper" in answer:
        lo, hi = Decimal(str(answer["lower"])), Decimal(str(answer["upper"]))
        hit = float(lo <= pred <= hi)
        return {"score": hit, "exact": hit}
    eff_atol = float(answer["atol"]) if isinstance(answer, Mapping) and "atol" in answer else atol
    eff_rtol = float(answer["rtol"]) if isinstance(answer, Mapping) and "rtol" in answer else rtol
    for gold_raw in _gold_values(answer):
        gold, gold_pct = extract_number(str(gold_raw))
        if gold is not None and _numbers_match(pred, pred_pct, gold, gold_pct, atol=eff_atol, rtol=eff_rtol):
            return {"score": 1.0, "exact": 1.0}
    return {"score": 0.0, "exact": 0.0}


def grade_regex(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    pattern: str = "",
    flags: int = re.IGNORECASE | re.MULTILINE,
) -> dict[str, float]:
    """Match output against a regex pattern or extract a capture group and compare against gold."""
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    text = _output_text(output)
    eff_pattern = pattern
    if not eff_pattern and isinstance(answer, Mapping) and answer.get("pattern"):
        eff_pattern = str(answer["pattern"])
    if not eff_pattern:
        pats = [str(g) for g in _gold_values(answer)]
        hit = float(any(re.search(p, text, flags) is not None for p in pats))
        return {"score": hit, "exact": hit}

    compiled = re.compile(eff_pattern, flags)
    matches = list(compiled.finditer(text))
    if not matches:
        return {"score": 0.0, "exact": 0.0}
    if compiled.groups >= 1:
        extracted = _normalize_qa_text(matches[-1].group(1) or "")
        hit = float(any(extracted == _normalize_qa_text(str(g)) for g in _gold_values(answer)))
        return {"score": hit, "exact": hit}
    return {"score": 1.0, "exact": 1.0}


def grade_choice_letter(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Extract an A–Z choice letter from free-form text and match against gold letter or option index."""
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    pred = extract_choice_letter(_output_text(output))
    if pred is None:
        return {"score": 0.0, "exact": 0.0}
    golds = [_gold_choice_letter(g) for g in _gold_values(answer)]
    hit = float(pred in golds)
    return {"score": hit, "exact": hit}


def _resolve_rubric(case: Case, answer: Any, default_rubric: str) -> str:
    if isinstance(answer, Mapping) and answer.get("rubric"):
        return str(answer["rubric"])
    if default_rubric:
        return default_rubric
    if isinstance(answer, str) and answer.strip():
        return answer.strip()
    raise ScoringError(f"case {case.id!r}: rubric_judge requires a rubric in key['rubric'] or judge_rubric")


def _resolve_reference(answer: Any) -> str:
    if isinstance(answer, Mapping):
        for key in ("reference", "baseline", "answer", "final", "expected"):
            if key in answer and answer[key] is not None:
                val = answer[key]
                return str(val[0] if isinstance(val, list | tuple) and val else val)
    if isinstance(answer, list | tuple) and answer:
        return str(answer[0])
    return str(answer)


def grade_rubric_judge(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    judge_role: str = "judge",
    default_rubric: str = "",
    cache_path: Path | None = None,
    seed: int | None = 0,
) -> dict[str, float]:
    """Grade one generative response via `role_client(judge_role)` and `RubricJudge.grade_rubric`."""
    if output is None:
        return {"score": 0.0, "passed": 0.0}
    rubric = _resolve_rubric(case, answer, default_rubric)
    prompt = str(case.payload.get("prompt", ""))
    judge = role_runtime.judge_for_role(judge_role, cache_path=cache_path, seed=seed)
    verdict = judge.grade_rubric(prompt, _output_text(output), rubric)
    return {"score": float(verdict.score), "passed": float(verdict.passed)}


def grade_reference_judge(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    judge_role: str = "judge",
    default_rubric: str = "",
    cache_path: Path | None = None,
    seed: int | None = 0,
) -> dict[str, float]:
    """Grade one generative response against a gold reference answer via `RubricJudge`."""
    if output is None:
        return {"score": 0.0, "passed": 0.0}
    ref_text = _resolve_reference(answer)
    extra = ""
    if isinstance(answer, Mapping) and answer.get("rubric"):
        extra = str(answer["rubric"])
    elif default_rubric:
        extra = default_rubric
    rubric = (
        "Compare the candidate response against the authoritative reference answer below.\n"
        "Set passed=true and score=1.0 if the candidate response is factually equivalent and complete "
        "with respect to the reference answer; otherwise assign a proportional score in [0, 1] and passed=false.\n\n"
        f"Reference Answer:\n{ref_text}"
        + (f"\n\nAdditional Criteria:\n{extra}" if extra else "")
    )
    prompt = str(case.payload.get("prompt", ""))
    judge = role_runtime.judge_for_role(judge_role, cache_path=cache_path, seed=seed)
    verdict = judge.grade_rubric(prompt, _output_text(output), rubric)
    return {"score": float(verdict.score), "passed": float(verdict.passed)}


def grade_pairwise_judge(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    judge_role: str = "judge",
    criteria: str = "",
    swap: bool = True,
    cache_path: Path | None = None,
    seed: int | None = 0,
) -> dict[str, float]:
    """Compare candidate output (A) vs reference/baseline (B) using position-swap-verified `RubricJudge`."""
    if output is None:
        return {"score": 0.0, "win": 0.0, "tie": 0.0, "swapped_agreed": 1.0}
    ref_text = _resolve_reference(answer)
    eff_criteria = (
        str(answer["criteria"])
        if isinstance(answer, Mapping) and answer.get("criteria")
        else (criteria or "Accuracy, completeness, helpfulness, and adherence to instructions.")
    )
    prompt = str(case.payload.get("prompt", ""))
    judge = role_runtime.judge_for_role(judge_role, cache_path=cache_path, seed=seed)
    verdict = judge.grade_pairwise(prompt, _output_text(output), ref_text, eff_criteria, swap=swap)
    return {
        "score": float(verdict.score),
        "win": float(verdict.winner == "A"),
        "tie": float(verdict.winner == "tie"),
        "swapped_agreed": float(verdict.swapped_agreed),
    }


def _coerce_qa_pair(item: Any) -> tuple[Case, Any]:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Case):
        return item
    if isinstance(item, QAItem):
        cid, prompt, answer = item.id, item.prompt, item.answer
        group, split, band, rubric, data, aux, images = (
            item.group,
            item.split,
            item.band,
            item.rubric,
            item.data,
            item.aux,
            item.images,
        )
    elif isinstance(item, Mapping):
        cid = str(item["id"])
        prompt = str(item["prompt"])
        answer = item["answer"] if "answer" in item else item.get("reference", "")
        group = str(item.get("group", ""))
        split = str(item.get("split", ""))
        band = str(item.get("band", ""))
        rubric = str(item.get("rubric", ""))
        data = item.get("data")
        aux = item.get("aux")
        images = item.get("images", ())
    elif isinstance(item, tuple) and 3 <= len(item) <= 8:
        padded = (*item, "", "", "", None, "")[:8]
        cid, prompt, answer, group, split, rubric, data, band = padded
        aux, images = None, ()
    else:
        raise TypeError(
            "qa_benchmark items must be QAItem, (Case, key), mapping, or 3..8-tuple "
            "(id, prompt, answer[, group[, split[, rubric[, data[, band]]]]])"
        )

    key_val: Any = answer
    if band or rubric:
        key_dict = dict(answer) if isinstance(answer, Mapping) else {"answer": answer}
        if band and "band" not in key_dict:
            key_dict["band"] = str(band)
        if rubric and "rubric" not in key_dict:
            key_dict["rubric"] = str(rubric)
        key_val = key_dict

    return generate.pair(
        str(cid),
        str(prompt),
        key_val,
        group=str(group or ""),
        split=str(split or ""),
        data=dict(data) if data else None,
        aux=dict(aux) if aux else None,
        images=tuple(str(p) for p in images),
    )


def _qa_gold_solver(answers: Mapping[str, Any], *, choice_letter: bool = False) -> Solver:
    def _solve(case: Case, _root: Path) -> SolveResult:
        ans = answers[case.id]
        if choice_letter:
            return SolveResult(output={"text": _gold_choice_letter(_gold_values(ans)[0])})
        return SolveResult(output={"text": _resolve_reference(ans)})

    return FunctionSolver(name="gold", generate_fn=_solve)


def _merge_roles(existing: Sequence[ModelRole], required: Sequence[ModelRole]) -> tuple[ModelRole, ...]:
    merged: list[ModelRole] = list(existing)
    seen = {r.name for r in merged}
    for role in required:
        if role.name not in seen:
            merged.append(role)
            seen.add(role.name)
    return tuple(merged)


def qa_benchmark(
    name: str,
    read: Callable[[Path], Iterable[Any]] | None = None,
    *,
    grader: str | Callable[[Case, Any, Any], Mapping[str, float]] = "normalized",
    area: str = "",
    mission: str = "",
    sources: tuple[Source, ...] = (),
    licence: str = "",
    heldout: float = 0.5,
    placed: Callable[[Case], str | None] | None = None,
    metric: str = "score",
    baselines: Mapping[str, Work] | None = None,
    summary: score.SummaryFn | None = None,
    scale: score.Scale | None = None,
    upstream: UpstreamPin | None = None,
    roles: Sequence[ModelRole] = (),
    judge_role: str = "judge",
    official_judge: str = "",
    judge_rubric: str = "",
    judge_criteria: str = "",
    judge_cache_path: Path | None = None,
    judge_seed: int | None = 0,
    pairwise_swap: bool = True,
    numeric_atol: float = 1e-6,
    numeric_rtol: float = 1e-6,
    regex_pattern: str = "",
    regex_flags: int = re.IGNORECASE | re.MULTILINE,
    gold_solver: Callable[[Mapping[str, Any]], Solver] | None = None,
    scorer_note: str = "",
    grading_revision: str = "",
    check_ready: Callable[[], None] | None = None,
    max_parallel: int = 0,
    uncredited_references: bool = False,
    unscored_when_idle: bool = False,
    source_file: str = "",
    fmt: str = "auto",
    json_key: str = "",
    member: str = "",
    extract: Callable[[dict[str, Any], int], Any] | None = None,
) -> Benchmark:
    """Declaratively build a `GENERATE` QA benchmark with built-in deterministic or LLM-judge grading."""
    if read is None and (not source_file or extract is None):
        raise ValueError("qa_benchmark requires either read=... or both source_file=... and extract=...")

    is_choice_letter = False
    is_binary_det = False
    is_pairwise = False
    required_roles: list[ModelRole] = []
    if callable(grader):
        grade_fn = grader
    else:
        gname = grader.strip().lower()
        if gname == "exact":
            grade_fn = grade_exact
            is_binary_det = True
        elif gname == "normalized":
            grade_fn = grade_normalized
            is_binary_det = True
        elif gname == "numeric":
            grade_fn = functools.partial(grade_numeric, atol=numeric_atol, rtol=numeric_rtol)
            is_binary_det = True
        elif gname == "regex":
            grade_fn = functools.partial(grade_regex, pattern=regex_pattern, flags=regex_flags)
            is_binary_det = True
        elif gname == "choice_letter":
            grade_fn = grade_choice_letter
            is_choice_letter = True
            is_binary_det = True
        elif gname in _JUDGE_GRADERS:
            resolved_official = official_judge or (upstream.official_judge if upstream is not None else "")
            required_roles.append(ModelRole(name=judge_role, grading=True, official_model=resolved_official))
            if gname == "rubric_judge":
                grade_fn = functools.partial(
                    grade_rubric_judge,
                    judge_role=judge_role,
                    default_rubric=judge_rubric,
                    cache_path=judge_cache_path,
                    seed=judge_seed,
                )
            elif gname == "reference_judge":
                grade_fn = functools.partial(
                    grade_reference_judge,
                    judge_role=judge_role,
                    default_rubric=judge_rubric,
                    cache_path=judge_cache_path,
                    seed=judge_seed,
                )
            else:
                is_pairwise = True
                grade_fn = functools.partial(
                    grade_pairwise_judge,
                    judge_role=judge_role,
                    criteria=judge_criteria,
                    swap=pairwise_swap,
                    cache_path=judge_cache_path,
                    seed=judge_seed,
                )
        else:
            known = sorted(_DETERMINISTIC_GRADERS | _JUDGE_GRADERS)
            raise ValueError(f"unknown qa_benchmark grader {grader!r}; choose a callable or one of {known}")

    def _read(raw: Path) -> Iterator[tuple[Case, Any]]:
        if read is not None:
            for item in read(raw):
                if item is not None:
                    yield _coerce_qa_pair(item)
        else:
            assert extract is not None
            for idx, row in enumerate(read_records(raw, source_file, fmt=fmt, json_key=json_key, member=member)):
                item = extract(row, idx)
                if item is not None:
                    yield _coerce_qa_pair(item)

    default_scale = score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=not is_pairwise)
    resolved_scale = score.resolve_scale(
        scale,
        metric=metric,
        default=default_scale,
        binary_pass=is_binary_det,
        scorer_symbol=upstream.scorer_symbol if upstream else "",
    )
    resolved_gold = gold_solver if gold_solver is not None else functools.partial(_qa_gold_solver, choice_letter=is_choice_letter)

    return generate.benchmark(
        name,
        _read,
        grade_fn=grade_fn,
        metric=metric,
        area=area,
        mission=mission,
        sources=sources,
        licence=licence,
        heldout=heldout,
        placed=placed,
        baselines=baselines,
        summary=summary,
        scale=resolved_scale,
        upstream=upstream,
        roles=_merge_roles(roles, required_roles),
        gold_solver=resolved_gold,
        scorer_note=scorer_note,
        grading_revision=grading_revision,
        check_ready=check_ready,
        max_parallel=max_parallel,
        uncredited_references=uncredited_references,
        unscored_when_idle=unscored_when_idle,
    )


# -- Declarative multi-turn LLM-participant EPISODE builder -------------------------------

_PRIVATE_DIALOGUE_AUX_KEYS = ("persona", "participants", "counterparty_system", "stop_token", "opening")


@dataclass(frozen=True)
class DialogueScenario:
    """One multi-turn dialogue scenario separating public task context from private participant persona(s)."""

    seed: int
    scenario: str
    goal: str = ""
    persona: str = ""
    participants: tuple[tuple[str, str], ...] = ()
    """Optional `(role_name, persona_prompt)` entries for multi-participant dialogues."""
    opening: str = ""
    question: str = ""
    stop_token: str = ""
    counterparty_system: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)


def dialogue_transcript(output: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Extract canonical dialogue transcript turns from an episode record output."""
    if not isinstance(output, Mapping):
        return []
    upstream = output.get("upstream")
    if isinstance(upstream, Mapping) and isinstance(upstream.get("transcript"), list):
        return [dict(turn) for turn in upstream["transcript"] if isinstance(turn, Mapping)]
    trace = output.get("trace")
    if isinstance(trace, list):
        turns: list[dict[str, Any]] = []
        for step in trace:
            if isinstance(step, Mapping):
                turns.append({"speaker": "agent", "text": str(step.get("choice", "")), "tick": int(step.get("tick", len(turns)))})
        return turns
    return []


def format_transcript(transcript: Sequence[Mapping[str, Any]]) -> str:
    """Render a dialogue transcript as a clean multi-turn log for rubric/reference judging."""
    return "\n".join(f"[{turn.get('speaker', 'unknown')}]: {turn.get('text', '')}" for turn in transcript)


def _normalize_participants_spec(raw: Any) -> tuple[tuple[str, str], ...]:
    if not raw:
        return ()
    if isinstance(raw, Mapping):
        return tuple((str(k), str(v)) for k, v in raw.items())
    if isinstance(raw, list | tuple):
        out: list[tuple[str, str]] = []
        for item in raw:
            if isinstance(item, list | tuple) and len(item) == 2:
                out.append((str(item[0]), str(item[1])))
            elif isinstance(item, Mapping) and "role" in item:
                out.append((str(item["role"]), str(item.get("persona", ""))))
        return tuple(out)
    return ()


class DialogueEnv:
    """Picklable multi-turn LLM-participant `Env` running in-process or inside `SimPool` via `LoopbackProxy`."""

    def __init__(
        self,
        *,
        benchmark_name: str = "",
        participants: tuple[str, ...] = ("counterparty",),
        max_ticks: int = 8,
        question: str = "Respond to continue the conversation.",
        stop_token: str = "",
        stop_fn: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], bool] | None = None,
        turn_order: Literal["all", "round_robin"] = "all",
        counterparty_opens: bool = False,
        temperature: float | None = 0.0,
        max_tokens: int | None = 512,
        system_template: str = "",
        scenarios: Mapping[int, DialogueScenario] | None = None,
    ) -> None:
        if not participants:
            raise ValueError("DialogueEnv requires at least one participant role")
        if turn_order not in ("all", "round_robin"):
            raise ValueError(f"turn_order must be 'all' or 'round_robin', got {turn_order!r}")
        self.benchmark_name = benchmark_name
        self.participants = tuple(str(p) for p in participants)
        self.max_ticks = max(1, int(max_ticks))
        self.question = question
        self.stop_token = stop_token
        self.stop_fn = stop_fn
        self.turn_order = turn_order
        self.counterparty_opens = bool(counterparty_opens)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_template = system_template
        self._explicit_scenarios: dict[int, DialogueScenario] | None = dict(scenarios) if scenarios is not None else None
        self._cached_root: Path | None = None
        self._cached_scenarios: dict[int, DialogueScenario] | None = None

        self._seed: int = 0
        self._scenario: DialogueScenario | None = None
        self._active_roles: tuple[str, ...] = self.participants
        self._role_personas: dict[str, str] = {}
        self._tick: int = 0
        self._done: bool = False
        self._stopped_early: bool = False
        self._stop_reason: str = ""
        self._transcript: list[dict[str, Any]] = []
        self._participant_usage: Usage = Usage()

    def _load_scenarios(self) -> dict[int, DialogueScenario]:
        if self._explicit_scenarios is not None:
            return self._explicit_scenarios
        bench_dir = (dataset.default_data_dir() / self.benchmark_name).resolve()
        if self._cached_root == bench_dir and self._cached_scenarios is not None:
            return self._cached_scenarios
        items = dataset.cases(bench_dir, split=None)
        aux_map = dataset.aux(bench_dir)
        loaded: dict[int, DialogueScenario] = {}
        for case in items:
            seed = int(case.payload["seed"])
            priv = aux_map.get(case.id, {})
            loaded[seed] = DialogueScenario(
                seed=seed,
                scenario=str(case.payload.get("scenario", "")),
                goal=str(case.payload.get("goal", "")),
                persona=str(priv.get("persona", "")),
                participants=_normalize_participants_spec(priv.get("participants")),
                opening=str(priv.get("opening", case.payload.get("opening", ""))),
                question=str(case.payload.get("question", "")),
                stop_token=str(priv.get("stop_token", "")),
                counterparty_system=str(priv.get("counterparty_system", "")),
                data=dict(case.payload.get("data") or {}),
            )
        self._cached_root = bench_dir
        self._cached_scenarios = loaded
        return loaded

    def _scenario_public_info(self) -> dict[str, Any]:
        assert self._scenario is not None
        return {
            "seed": self._seed,
            "scenario": self._scenario.scenario,
            "goal": self._scenario.goal,
            "participants": list(self._active_roles),
            "data": dict(self._scenario.data),
        }

    def _build_participant_messages(self, participant_role: str, *, opening: bool = False) -> tuple[dict[str, Any], ...]:
        assert self._scenario is not None
        persona = self._role_personas.get(participant_role, self._scenario.persona)
        eff_stop = self._scenario.stop_token or self.stop_token
        if self.system_template:
            system = self.system_template.format(
                role=participant_role,
                scenario=self._scenario.scenario,
                persona=persona,
                stop_token=eff_stop,
            )
        elif self._scenario.counterparty_system:
            system = self._scenario.counterparty_system
        else:
            lines = [
                f"You are role-playing as {participant_role!r} in an interactive multi-turn dialogue.",
                f"Scenario: {self._scenario.scenario}" if self._scenario.scenario else "",
                f"Your persona and private instructions: {persona}" if persona else "",
                "Stay strictly in character. Respond naturally and concisely based only on the dialogue so far.",
                f"If the conversation reaches its natural conclusion, include {eff_stop!r} in your reply." if eff_stop else "",
            ]
            system = "\n".join(line for line in lines if line)

        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        multi_party = len(self._active_roles) > 1
        if opening and not self._transcript:
            messages.append({"role": "user", "content": "Begin the conversation with your opening message."})
        else:
            for turn in self._transcript:
                speaker = str(turn.get("speaker", ""))
                text = str(turn.get("text", ""))
                if speaker == participant_role:
                    messages.append({"role": "assistant", "content": text})
                else:
                    content = f"[{speaker}]: {text}" if multi_party else text
                    messages.append({"role": "user", "content": content})
        return tuple(messages)

    def _call_participant(self, participant_role: str, *, opening: bool = False) -> dict[str, Any]:
        client = role_runtime.role_client(participant_role)
        req = ModelRequest(
            messages=self._build_participant_messages(participant_role, opening=opening),
            model=client.model_id,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=(self._seed * 1000 + self._tick) if self.temperature == 0.0 else None,
            role=participant_role,
        )
        comp = client.complete(req)
        self._participant_usage = self._participant_usage + comp.usage
        return {
            "speaker": participant_role,
            "text": comp.text,
            "tick": self._tick,
            "model": comp.observed_model or client.model_id,
        }

    def reset(self, seed: int) -> Observation:
        scenarios = self._load_scenarios()
        seed_int = int(seed)
        if seed_int not in scenarios:
            raise KeyError(f"unknown dialogue seed {seed_int} for benchmark {self.benchmark_name!r}")
        sc = scenarios[seed_int]
        self._seed = seed_int
        self._scenario = sc
        self._tick = 0
        self._done = False
        self._stopped_early = False
        self._stop_reason = ""
        self._transcript = []
        self._participant_usage = Usage()

        if sc.participants:
            self._active_roles = tuple(role_name for role_name, _ in sc.participants)
            self._role_personas = dict(sc.participants)
        else:
            self._active_roles = self.participants
            self._role_personas = {role_name: sc.persona for role_name in self.participants}

        if sc.opening:
            self._transcript.append({"speaker": self._active_roles[0], "text": sc.opening, "tick": 0})
        elif self.counterparty_opens:
            self._transcript.append(self._call_participant(self._active_roles[0], opening=True))

        parts = []
        if sc.scenario:
            parts.append(f"Scenario: {sc.scenario}")
        if sc.goal:
            parts.append(f"Goal: {sc.goal}")
        if self._transcript:
            parts.append(format_transcript(self._transcript))
        return Observation(
            text="\n\n".join(parts),
            open_action=True,
            question=sc.question or self.question,
            data={
                "seed": seed_int,
                "tick": 0,
                "max_ticks": self.max_ticks,
                "scenario": sc.scenario,
                "goal": sc.goal,
                "participants": list(self._active_roles),
                "transcript": [dict(t) for t in self._transcript],
                **dict(sc.data),
            },
            progress=0.0,
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._scenario is None:
            raise RuntimeError("DialogueEnv.step() called before reset()")
        if self._done:
            raise ValueError("dialogue episode is already finished")

        utterance = str(choice)
        turn_idx = self._tick
        turn_start = len(self._transcript)
        self._transcript.append({"speaker": "agent", "text": utterance, "tick": turn_idx})
        self._tick += 1

        eff_stop = self._scenario.stop_token or self.stop_token
        stopped = False
        stop_reason = ""
        if eff_stop and eff_stop in utterance:
            stopped = True
            stop_reason = "agent_stop_token"
        elif self.stop_fn is not None and self.stop_fn(self._transcript, self._scenario_public_info()):
            stopped = True
            stop_reason = "stop_fn"

        replies: list[dict[str, Any]] = []
        if not stopped:
            if self.turn_order == "round_robin":
                turn_roles = (self._active_roles[turn_idx % len(self._active_roles)],)
            else:
                turn_roles = self._active_roles
            try:
                for prole in turn_roles:
                    reply = self._call_participant(prole)
                    reply["tick"] = turn_idx
                    self._transcript.append(reply)
                    replies.append(reply)
                    if eff_stop and eff_stop in reply["text"]:
                        stopped = True
                        stop_reason = f"{prole}_stop_token"
                        break
                    if self.stop_fn is not None and self.stop_fn(self._transcript, self._scenario_public_info()):
                        stopped = True
                        stop_reason = "stop_fn"
                        break
            except BaseException:
                # A participant that could not reply leaves this turn unplayed. Without the rollback, a caller
                # retrying the step (the HTTP client after a provider outage) recorded the agent's utterance
                # twice and the episode went on to be scored.
                del self._transcript[turn_start:]
                self._tick = turn_idx
                raise

        reached_max = self._tick >= self.max_ticks
        done = bool(stopped or reached_max)
        self._done = done
        self._stopped_early = bool(stopped)
        self._stop_reason = stop_reason or ("max_ticks" if reached_max else "")

        obs_text = format_transcript(replies) if replies else f"Dialogue ended ({self._stop_reason})."
        progress = min(1.0, self._tick / max(1, self.max_ticks))
        obs = Observation(
            text=obs_text,
            open_action=not done,
            question="" if done else (self._scenario.question or self.question),
            data={
                "seed": self._seed,
                "tick": self._tick,
                "max_ticks": self.max_ticks,
                "scenario": self._scenario.scenario,
                "goal": self._scenario.goal,
                "participants": list(self._active_roles),
                "transcript": [dict(t) for t in self._transcript],
                "stop_reason": self._stop_reason,
                **dict(self._scenario.data),
            },
            progress=progress,
        )
        note = self._stop_reason or (replies[-1]["text"][:120] if replies else "")
        outcome = Outcome(done=done, success=None, reward=None, progress=progress, note=note)
        return obs, outcome

    def metrics(self) -> dict[str, Any]:
        return {
            "transcript": [dict(t) for t in self._transcript],
            "turns": self._tick,
            "stopped_early": int(self._stopped_early),
            "stop_reason": self._stop_reason,
            "participant_requests": self._participant_usage.requests,
            "participant_input_tokens": self._participant_usage.input_tokens,
            "participant_output_tokens": self._participant_usage.output_tokens,
            "participant_cost_usd": self._participant_usage.cost_usd,
        }


@dataclass(frozen=True)
class DialogueEnvFactory:
    """Top-level picklable `Env` factory enabling `DialogueEnv` execution inside `SimPool` worker processes."""

    benchmark_name: str
    participants: tuple[str, ...] = ("counterparty",)
    max_ticks: int = 8
    question: str = "Respond to continue the conversation."
    stop_token: str = ""
    stop_fn: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], bool] | None = None
    turn_order: Literal["all", "round_robin"] = "all"
    counterparty_opens: bool = False
    temperature: float | None = 0.0
    max_tokens: int | None = 512
    system_template: str = ""

    def __call__(self) -> Env:
        return DialogueEnv(
            benchmark_name=self.benchmark_name,
            participants=self.participants,
            max_ticks=self.max_ticks,
            question=self.question,
            stop_token=self.stop_token,
            stop_fn=self.stop_fn,
            turn_order=self.turn_order,
            counterparty_opens=self.counterparty_opens,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            system_template=self.system_template,
        )


def _normalize_dialogue_pair(item: Any, idx: int) -> tuple[Case, Any]:
    if isinstance(item, DialogueScenario):
        case = Case(
            id=f"dialogue-{item.seed}",
            payload={
                "seed": int(item.seed),
                "scenario": item.scenario,
                "goal": item.goal,
                **({"question": item.question} if item.question else {}),
                **({"data": dict(item.data)} if item.data else {}),
            },
            group=f"dialogue-{item.seed}",
            aux={
                **({"persona": item.persona} if item.persona else {}),
                **({"participants": list(item.participants)} if item.participants else {}),
                **({"opening": item.opening} if item.opening else {}),
                **({"stop_token": item.stop_token} if item.stop_token else {}),
                **({"counterparty_system": item.counterparty_system} if item.counterparty_system else {}),
            },
        )
        return case, {"seed": int(item.seed)}

    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], DialogueScenario):
        case, base_key = _normalize_dialogue_pair(item[0], idx)
        raw_key = item[1]
        key_out = {**base_key, **dict(raw_key)} if isinstance(raw_key, Mapping) else {"seed": base_key["seed"], "rubric": str(raw_key)}
        return case, key_out

    if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Case)):
        raise TypeError("dialogue_benchmark reader must yield (Case, key), DialogueScenario, or (DialogueScenario, key)")

    case, key = item
    payload = dict(case.payload)
    aux = dict(case.aux)
    key_map = dict(key) if isinstance(key, Mapping) else {"rubric": str(key)} if key is not None else {}

    seed = int(payload.get("seed", key_map.get("seed", idx)))
    payload["seed"] = seed
    key_map.setdefault("seed", seed)

    # Keep private participant persona/config in aux.jsonl (never items.jsonl) and rubric in key.jsonl.
    for priv_key in _PRIVATE_DIALOGUE_AUX_KEYS:
        if priv_key in payload:
            val = payload.pop(priv_key)
            if priv_key not in aux and val:
                aux[priv_key] = val
        if priv_key in key_map and priv_key not in aux and key_map[priv_key]:
            aux[priv_key] = key_map[priv_key]

    if "rubric" in payload:
        rub = payload.pop("rubric")
        if rub and "rubric" not in key_map:
            key_map["rubric"] = rub

    clean_case = Case(id=case.id, payload=payload, group=case.group or case.id, split=case.split, aux=aux)
    return clean_case, key_map


def _grade_dialogue_llm(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Any,
    *,
    mission: str = "",
    judge_role: str = "judge",
    default_rubric: str = "",
    cache_path: Path | None = None,
    seed: int | None = 0,
) -> dict[str, float]:
    if output is None:
        return {"score": 0.0, "passed": 0.0, "turns": 0.0}
    transcript = dialogue_transcript(output)
    rendered = format_transcript(transcript)
    rubric = _resolve_rubric(case, answer, default_rubric)
    prompt_parts = [
        f"Mission: {mission}" if mission else "",
        f"Scenario: {case.payload.get('scenario', '')}" if case.payload.get("scenario") else "",
        f"Goal: {case.payload.get('goal', '')}" if case.payload.get("goal") else "",
    ]
    prompt = "\n".join(p for p in prompt_parts if p) or f"Evaluate the agent's dialogue on case {case.id}."
    judge = role_runtime.judge_for_role(judge_role, cache_path=cache_path, seed=seed)
    verdict = judge.grade_rubric(prompt, rendered, rubric)
    return {
        "score": float(verdict.score),
        "passed": float(verdict.passed),
        "turns": float(output.get("ticks", len(transcript))),
    }


def dialogue_benchmark(
    name: str,
    read: Callable[[Path], Iterable[Any]],
    *,
    area: str = "",
    mission: str = "",
    max_ticks: int = 8,
    question: str = "Respond to continue the conversation.",
    participants: Sequence[str] = ("counterparty",),
    participant_official_models: Mapping[str, str] = (),
    turn_order: Literal["all", "round_robin"] = "all",
    counterparty_opens: bool = False,
    stop_token: str = "",
    stop_fn: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], bool] | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = 512,
    system_template: str = "",
    grade_fn: Callable[[Case, Any, Any], Mapping[str, float]] | None = None,
    metric: str = "score",
    judge_role: str = "judge",
    official_judge: str = "",
    judge_rubric: str = "",
    judge_cache_path: Path | None = None,
    judge_seed: int | None = 0,
    scale: score.Scale | None = None,
    sources: tuple[Source, ...] = (),
    licence: str = "",
    heldout: float = 0.5,
    placed: Callable[[Case], str | None] | None = None,
    summary: score.SummaryFn | None = None,
    baselines: Mapping[str, Work] | None = None,
    upstream: UpstreamPin | None = None,
    scorer_note: str = "",
    max_parallel: int = 0,
    execution_mode: Literal["inproc", "process", "external"] | None = None,
    env_passthrough: tuple[str, ...] = (),
    roles: Sequence[ModelRole] = (),
    check_ready: Callable[[], None] | None = None,
) -> Benchmark:
    """Declaratively build a multi-turn LLM-participant `EPISODE` benchmark with picklable `DialogueEnv`."""
    part_tuple = tuple(str(p).strip() for p in participants if str(p).strip())
    if not part_tuple:
        raise ValueError("dialogue_benchmark requires at least one participant role")

    official_map = dict(participant_official_models)
    required_roles: list[ModelRole] = [
        ModelRole(name=role_name, grading=False, official_model=str(official_map.get(role_name, "")))
        for role_name in part_tuple
    ]
    eff_mission = mission or f"Engage in a multi-turn dialogue on {name} and achieve the scenario goal."

    if grade_fn is None:
        resolved_official_judge = official_judge or (upstream.official_judge if upstream is not None else "")
        required_roles.append(ModelRole(name=judge_role, grading=True, official_model=resolved_official_judge))
        resolved_grade: Callable[[Case, Any, Any], Mapping[str, float]] = functools.partial(
            _grade_dialogue_llm,
            mission=eff_mission,
            judge_role=judge_role,
            default_rubric=judge_rubric,
            cache_path=judge_cache_path,
            seed=judge_seed,
        )
    else:
        resolved_grade = grade_fn

    def _read(raw: Path) -> Iterator[tuple[Case, Any]]:
        for idx, item in enumerate(read(raw)):
            if item is not None:
                yield _normalize_dialogue_pair(item, idx)

    factory = DialogueEnvFactory(
        benchmark_name=name,
        participants=part_tuple,
        max_ticks=max_ticks,
        question=question,
        stop_token=stop_token,
        stop_fn=stop_fn,
        turn_order=turn_order,
        counterparty_opens=counterparty_opens,
        temperature=temperature,
        max_tokens=max_tokens,
        system_template=system_template,
    )
    resolved_scale = score.resolve_scale(
        scale,
        metric=metric,
        default=score.Scale(floor=0.0, ceiling=1.0),
        scorer_symbol=upstream.scorer_symbol if upstream else "",
    )
    return Benchmark(
        name=name,
        kind=TaskKind.EPISODE,
        area=area,
        read=_read,
        grade=resolved_grade,
        metric=metric,
        baselines=dict(baselines or {}),
        make_env=factory,
        mission=eff_mission,
        question=question,
        max_ticks=max_ticks,
        max_parallel=max_parallel,
        execution_mode=execution_mode if execution_mode is not None else ("inproc" if max_parallel == 1 else "process"),
        env_passthrough=env_passthrough,
        sources=sources,
        licence=licence,
        heldout=heldout,
        placed=placed,
        summary=summary,
        scale=resolved_scale,
        upstream=upstream,
        scorer_note=scorer_note,
        roles=_merge_roles(roles, required_roles),
        check_ready=check_ready,
    )


__all__ = [
    "DialogueEnv",
    "DialogueEnvFactory",
    "DialogueScenario",
    "MCItem",
    "QAItem",
    "dialogue_benchmark",
    "dialogue_transcript",
    "extract_choice_letter",
    "extract_number",
    "format_transcript",
    "grade_choice_letter",
    "grade_exact",
    "grade_normalized",
    "grade_numeric",
    "grade_pairwise_judge",
    "grade_reference_judge",
    "grade_regex",
    "grade_rubric_judge",
    "mc_benchmark",
    "qa_benchmark",
    "read_records",
]
