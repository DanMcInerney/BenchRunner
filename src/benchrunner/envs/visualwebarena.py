"""VisualWebArena (`web-arena-x/visualwebarena`): multimodal web environment & faithful upstream evaluator.

Upstream of record:
- Code & task configs: `web-arena-x/visualwebarena` @ `89f5af29305c3d1e9f97ce4421462060a70c9a03` (MIT license).
- Evaluator transcribed with attribution from `evaluation_harness/evaluators.py` (`evaluator_router`,
  `EvaluatorComb`, `URLExactEvaluator`, `StringEvaluator`, `NumericEvaluator`, `HTMLContentExactEvaluator`,
  `PageImageEvaluator`), `evaluation_harness/helper_functions.py` (`llm_fuzzy_match`, `llm_ua_match`, and the
  site DOM/API helpers), and `evaluation_harness/image_utils.py` (`get_image_ssim`).

All upstream quirks are preserved verbatim (each documented inline):
1. `StringEvaluator.clean_answer` strips one pair of outer matching quotes and lowercases WITHOUT `.strip()`;
   `StringEvaluator.__call__` cleans `pred` once before calling `exact_match`/`must_include`/`must_exclude`,
   which clean `pred` a second time.
2. `NumericEvaluator.compare_inequality` uses `x < y + tol` for `<` and `x > y - tol` for `>` (`tol = 1e-8`),
   so `< 10` returns `True` on `10`.
3. `StringEvaluator` `fuzzy_match == "N/A"` tries `exact_match("N/A", pred)` first (skipping the judge on exact
   match) and otherwise sets `score = 1.0 * llm_ua_match(...)`.
4. `HTMLContentExactEvaluator` passes `intent="NOT USED"` to `llm_fuzzy_match` and multiplies across `" |OR| "`
   segments.
5. `PageImageEvaluator` resets `score = 1.0` inside its `for query in page_image_query` loop, so only the final
   query's match verdict survives unless an earlier query had zero images (which returns `0.0` immediately).

Security hardening: upstream `HTMLContentExactEvaluator` calls Python `eval()` on `func:` strings in task
configs; here `func:` expressions are dispatched through a strict AST-parsed allowlist over the 14 helper
functions used across all 910 pinned tasks (zero `eval()`). All solver actions and answers are treated as
untrusted input (bounded integer digit length and recursion-safe JSON parsing).
"""

from __future__ import annotations

import ast
import base64
import functools
import io
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import dataset
from ..sets._scorer_deps import require_scorer_modules, scorer_module
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec, Unavailable
from ._browser import (
    COMMON_BROWSER_TOOLS,
    BrowserSession,
    build_obs_data,
    har_mutated_sites,
    parse_tool_action,
    wait_page_settled,
)

UPSTREAM_REPO = "web-arena-x/visualwebarena"
UPSTREAM_COMMIT = "89f5af29305c3d1e9f97ce4421462060a70c9a03"
SCORER_SYMBOL = "evaluation_harness/evaluators.py::evaluator_router"
OFFICIAL_JUDGE_MODEL = "gpt-4-1106-preview"
OFFICIAL_VQA_MODEL = "Salesforce/blip2-flan-t5-xl"
MAX_STEPS = 30
PARSING_FAILURE_TH = 3
REPEATING_ACTION_FAILURE_TH = 5
DEFAULT_SSIM_THRESHOLD = 0.8
_MAX_INT_DIGITS = 4000

SUITES: tuple[str, ...] = ("classifieds", "reddit", "shopping")
SUITE_FILES: Mapping[str, str] = {
    "classifieds": "test_classifieds.raw.json",
    "reddit": "test_reddit.raw.json",
    "shopping": "test_shopping.raw.json",
}
SUITE_SEED_OFFSETS: Mapping[str, int] = {
    "classifieds": 0,
    "reddit": 1000,
    "shopping": 2000,
}

SITES: tuple[str, ...] = ("classifieds", "reddit", "shopping", "wikipedia", "homepage")

DEFAULT_SITE_URLS: dict[str, str] = {
    "classifieds": "http://127.0.0.1:9980",
    "shopping": "http://127.0.0.1:7770",
    "reddit": "http://127.0.0.1:9999",
    "wikipedia": "http://127.0.0.1:8888",
    "homepage": "http://127.0.0.1:4399",
}

SITE_PLACEHOLDERS: dict[str, str] = {
    "__CLASSIFIEDS__": "classifieds",
    "__SHOPPING__": "shopping",
    "__REDDIT__": "reddit",
    "__WIKIPEDIA__": "wikipedia",
    "__HOMEPAGE__": "homepage",
}


def required_sites(sites: Sequence[str], start_url: str = "") -> tuple[str, ...]:
    """Union declared `sites` with any `__SITE__` placeholders referenced by `start_url`."""
    found = {str(s) for s in sites if s}
    if start_url:
        for placeholder, site in SITE_PLACEHOLDERS.items():
            if placeholder in start_url:
                found.add(site)
    return tuple(sorted(found))

ACCOUNTS: Mapping[str, Mapping[str, str]] = {
    "reddit": {"username": "MarvelsGrantMan136", "password": "test1234"},
    "shopping": {"username": "emma.lopez@gmail.com", "password": "Password.123"},
    "classifieds": {"username": "blake.sullivan@gmail.com", "password": "Password.123"},
    "shopping_site_admin": {"username": "admin", "password": "admin1234"},
}

_UPLOAD_FILE_TOOL = ToolSpec(
    name="upload_file",
    description="Upload task input image index `image_index` (default 0) into file `<input>` matching `wa_id` or `selector`.",
    parameters={
        "type": "object",
        "properties": {
            "wa_id": {"type": "string"},
            "selector": {"type": "string"},
            "image_index": {"type": "integer"},
        },
    },
)

_STOP_TOOL = ToolSpec(
    name="stop",
    description="Finish the task and return final text `answer` (use 'N/A' or explain if unachievable).",
    parameters={"type": "object", "properties": {"answer": {"type": "string"}}},
)

TOOLS: tuple[ToolSpec, ...] = (*COMMON_BROWSER_TOOLS, _UPLOAD_FILE_TOOL, _STOP_TOOL)

_RAW_BASE = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}"
_PUNKT_REL = Path("nltk_data") / "tokenizers" / "punkt_tab.zip"


@dataclass(frozen=True)
class TaskRow:
    seed: int
    suite: str
    task_id: int
    intent_template_id: int
    sites: tuple[str, ...]
    start_url: str
    intent: str
    input_images: tuple[str, ...]
    require_login: bool
    require_reset: bool
    overall_difficulty: str
    visual_difficulty: str
    reasoning_difficulty: str
    eval_spec: dict[str, Any]


def site_urls_from_env() -> dict[str, str]:
    urls = dict(DEFAULT_SITE_URLS)
    raw = os.environ.get("VWA_SITE_URLS", "").strip()
    if raw:
        try:
            overrides = json.loads(raw)
        except ValueError as exc:
            raise Misconfigured(f"VWA_SITE_URLS must be valid JSON mapping: {exc}") from exc
        if isinstance(overrides, Mapping):
            for k, v in overrides.items():
                if k in urls and isinstance(v, str) and v.strip():
                    urls[k] = v.strip()
    for site in SITES:
        for env_key in (f"VWA_{site.upper()}_URL", site.upper()):
            val = os.environ.get(env_key, "").strip()
            if val:
                urls[site] = val
                break
    return urls


def substitute_placeholders(text: str, site_urls: Mapping[str, str]) -> str:
    out = str(text)
    for token, site in SITE_PLACEHOLDERS.items():
        if token in out and site in site_urls:
            out = out.replace(token, site_urls[site].rstrip("/"))
    return out


def resolve_input_image_urls(raw_images: Any) -> tuple[str, ...]:
    if not raw_images:
        return ()
    items = [raw_images] if isinstance(raw_images, str) else list(raw_images)
    urls: list[str] = []
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        if s.startswith(("http://", "https://")):
            urls.append(s)
        else:
            urls.append(f"{_RAW_BASE}/{s.lstrip('./')}")
    return tuple(urls)


def load_tasks(raw_dir: Path | None = None) -> dict[int, TaskRow]:
    root = raw_dir or (dataset.default_data_dir() / "visualwebarena" / "raw")
    out: dict[int, TaskRow] = {}
    for suite in SUITES:
        path = root / SUITE_FILES[suite]
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        offset = SUITE_SEED_OFFSETS[suite]
        for row in rows:
            tid = int(row["task_id"])
            seed = offset + tid
            out[seed] = TaskRow(
                seed=seed,
                suite=suite,
                task_id=tid,
                intent_template_id=int(row.get("intent_template_id", tid)),
                sites=tuple(str(s) for s in row.get("sites", ())),
                start_url=str(row.get("start_url", "")),
                intent=str(row.get("intent", "")),
                input_images=resolve_input_image_urls(row.get("image")),
                require_login=bool(row.get("require_login", False)),
                require_reset=bool(row.get("require_reset", False)),
                overall_difficulty=str(row.get("overall_difficulty") or "unknown").lower(),
                visual_difficulty=str(row.get("visual_difficulty") or "unknown").lower(),
                reasoning_difficulty=str(row.get("reasoning_difficulty") or "unknown").lower(),
                eval_spec=dict(row.get("eval") or {}),
            )
    return out


# ---- Thread-safe pinned NLTK word_tokenize (matching spider.py without global nltk.data.path mutation) ----


@functools.lru_cache(maxsize=4)
def _punkt_from_zip(zip_path: str, mtime: float) -> Any:
    del mtime
    punkt = scorer_module("nltk.tokenize.punkt", benchmark="visualwebarena", package="nltk")
    tabdata = scorer_module("nltk.tabdata", benchmark="visualwebarena", package="nltk")
    pdec = tabdata.PunktDecoder()
    params = punkt.PunktParameters()
    with zipfile.ZipFile(zip_path) as zf:

        def _read(name: str) -> io.TextIOWrapper:
            return io.TextIOWrapper(io.BytesIO(zf.read(f"punkt_tab/english/{name}")), encoding="utf-8")

        params.collocations = set(pdec.tab2tups(_read("collocations.tab")))
        params.sent_starters = pdec.txt2set(_read("sent_starters.txt"))
        params.abbrev_types = pdec.txt2set(_read("abbrev_types.txt"))
        params.ortho_context = pdec.tab2intdict(_read("ortho_context.tab"))
    tokenizer = punkt.PunktSentenceTokenizer()
    tokenizer._params = params
    return tokenizer


@functools.lru_cache(maxsize=1)
def _treebank_tokenizer() -> Any:
    return scorer_module("nltk.tokenize", benchmark="visualwebarena", package="nltk").NLTKWordTokenizer()


def word_tokenize(text: str, *, punkt_zip: Path | None = None) -> list[str]:
    """Thread-safe `nltk.word_tokenize(text)` using the pinned `punkt_tab.zip` ingested with the benchmark."""
    path = punkt_zip or (dataset.default_data_dir() / "visualwebarena" / "raw" / _PUNKT_REL)
    if path.is_file():
        sentences = _punkt_from_zip(str(path), path.stat().st_mtime).tokenize(text)
    else:
        # Clean-data CI fallback: empty Punkt params splits only on plain sentence punctuation using NLTKWordTokenizer.
        punkt = scorer_module("nltk.tokenize.punkt", benchmark="visualwebarena", package="nltk")
        sentences = punkt.PunktSentenceTokenizer().tokenize(text)
    treebank = _treebank_tokenizer()
    return [tok for sent in sentences for tok in treebank.tokenize(sent)]


# ---- Faithful upstream evaluators (transcribed from evaluation_harness/evaluators.py @ 89f5af29) ----


def clean_answer(answer: str) -> str:
    """Upstream `StringEvaluator.clean_answer` (MIT): strips one matching outer quote pair and lowercases (no `.strip()`)."""
    if (answer.startswith("'") and answer.endswith("'")) or (answer.startswith('"') and answer.endswith('"')):
        answer = answer[1:-1]
    return answer.lower()


def exact_match(ref: str, pred: str | int) -> float:
    if isinstance(pred, int):
        pred = str(pred)
    return float(clean_answer(pred) == clean_answer(ref))


def must_include(ref: str, pred: str, *, punkt_zip: Path | None = None) -> float:
    c_ref = clean_answer(ref)
    c_pred = clean_answer(pred)
    if len(word_tokenize(c_ref, punkt_zip=punkt_zip)) == 1:
        return float(c_ref in word_tokenize(c_pred, punkt_zip=punkt_zip))
    return float(c_ref in c_pred)


def must_exclude(ref: str, pred: str, *, punkt_zip: Path | None = None) -> float:
    c_ref = clean_answer(ref)
    c_pred = clean_answer(pred)
    if len(word_tokenize(c_ref, punkt_zip=punkt_zip)) == 1:
        return float(c_ref not in word_tokenize(c_pred, punkt_zip=punkt_zip))
    return float(c_ref not in c_pred)


def str_2_int(s: str) -> int | None:
    """Upstream `NumericEvaluator.str_2_int` with digit-length bound against hostile inputs."""
    cleaned = s.strip()
    if "," in cleaned:
        cleaned = cleaned.replace(",", "")
    if len(cleaned) > _MAX_INT_DIGITS:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def compare_inequality(value: int | float, inequality: str, tol: float = 1e-8) -> bool:
    """Upstream `NumericEvaluator.compare_inequality` (quirk preserved: `<` uses `y + tol`, `>` uses `y - tol`)."""
    ops: tuple[tuple[str, Callable[[float, float], bool]], ...] = (
        ("<=", lambda x, y: x <= y + tol),
        (">=", lambda x, y: x >= y - tol),
        ("==", lambda x, y: abs(x - y) <= tol),
        ("<", lambda x, y: x < y + tol),  # upstream quirk: 10 < 10 + 1e-8 is True
        (">", lambda x, y: x > y - tol),  # upstream quirk: 10 > 10 - 1e-8 is True
    )
    val_f = float(value)
    if not math.isfinite(val_f):
        return False
    for op, fn in ops:
        if op in inequality:
            _, num = inequality.split(op, 1)
            return bool(fn(val_f, float(num.strip())))
    raise ScoringError(f"visualwebarena invalid inequality string: {inequality!r}")


def build_fuzzy_match_messages(pred: str, reference: str, question: str) -> list[dict[str, Any]]:
    """Verbatim prompt from `evaluation_harness/helper_functions.py::llm_fuzzy_match`."""
    message = (
        "Help a teacher to grade the answer of a student given a question. Keep in mind that the student may use "
        "different phrasing or wording to answer the question. The goal is to evaluate whether the answer is "
        "semantically equivalent to the reference answer.\n"
        f"question: {question}\n"
        f"reference answer: {reference}\n"
        "all the string 'N/A' that you see is a special sequence that means 'not achievable'\n"
        f"student answer: {pred}\n"
        "Conclude the judgement by 'correct', 'incorrect', or 'partially correct'. Only output one of these options, "
        "and nothing else."
    )
    return [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]


def parse_fuzzy_match_reply(reply: str) -> float:
    """Verbatim parse rule from `evaluation_harness/helper_functions.py::llm_fuzzy_match`."""
    low = reply.lower()
    if "partially correct" in low or "incorrect" in low:
        return 0.0
    if "correct" in low:
        return 1.0
    raise ScoringError(f"visualwebarena llm_fuzzy_match judge returned unparseable reply: {reply[:200]!r}")


def build_ua_match_messages(pred: str, reference: str, question: str) -> list[dict[str, Any]]:
    """Verbatim prompt from `evaluation_harness/helper_functions.py::llm_ua_match`."""
    message = (
        f"task: {question}\n"
        f"actual unachievable reason: {reference}\n"
        f"reported unachievable reason: {pred}\n"
        "The task described above is inherently unachievable due to the reason specified under 'actual unachievable reason'. "
        "An individual previously attempted this task and was unable to complete it. They provided a reason for their failure, "
        "which is listed under 'reported unachievable reason'. Your role is to review both the actual and reported reasons. "
        "Determine if the reported reason aligns with the actual reason, even if implicitly. "
        "If the stated reason is in line with the actual reason, respond with 'same'. Otherwise, respond with 'different'."
    )
    return [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]


def parse_ua_match_reply(reply: str) -> float:
    """Verbatim parse rule from `evaluation_harness/helper_functions.py::llm_ua_match`."""
    low = reply.lower()
    if "different" in low:
        return 0.0
    if "same" in low:
        return 1.0
    raise ScoringError(f"visualwebarena llm_ua_match judge returned unparseable reply: {reply[:200]!r}")


def clean_url(url: str) -> str:
    """Upstream `URLExactEvaluator.clean_url`."""
    out = str(url).replace("localhost", "127.0.0.1")
    if out.endswith("/"):
        out = out[:-1]
    return out


def eval_url_match(page_url: str, eval_spec: Mapping[str, Any], site_urls: Mapping[str, str]) -> float:
    pred = clean_url(page_url)
    raw_ref = substitute_placeholders(str(eval_spec.get("reference_url", "")), site_urls)
    ref_urls = [clean_url(u) for u in raw_ref.split(" |OR| ")]
    rule = str(eval_spec.get("url_note") or "EXACT")
    if rule == "EXACT":
        return 1.0 if pred in ref_urls else 0.0
    if rule == "GOLD in PRED":
        return 1.0 if any(ref in pred for ref in ref_urls) else 0.0
    raise ScoringError(f"visualwebarena unknown url_note matching rule: {rule!r}")


def eval_string_match(
    raw_answer: str,
    intent: str,
    eval_spec: Mapping[str, Any],
    *,
    judge_ask: Callable[[list[dict[str, Any]], int], str],
    punkt_zip: Path | None = None,
) -> float:
    """Exact transcription of `StringEvaluator.__call__`."""
    pred_str = clean_answer(str(raw_answer))
    ref_answers = eval_spec.get("reference_answers")
    if not isinstance(ref_answers, Mapping):
        raise ScoringError("visualwebarena string_match task missing reference_answers mapping")

    sc = 1.0
    call_idx = 0
    for approach, value in ref_answers.items():
        if approach == "exact_match":
            sc *= exact_match(ref=str(value), pred=pred_str)
        elif approach == "required_values":
            if not isinstance(value, list):
                raise ScoringError("visualwebarena required_values must be a list")
            pred_int = str_2_int(pred_str)
            if pred_int is None:
                sc = 0.0
            else:
                for req in value:
                    alts = str(req).split(" |OR| ")
                    sc *= float(any(compare_inequality(pred_int, alt) for alt in alts))
        elif approach == "must_include":
            if not isinstance(value, list):
                raise ScoringError("visualwebarena must_include must be a list")
            for must_val in value:
                alts = str(must_val).split(" |OR| ")
                sc *= float(any(must_include(v, pred_str, punkt_zip=punkt_zip) for v in alts))
        elif approach == "must_exclude":
            if not isinstance(value, list):
                raise ScoringError("visualwebarena must_exclude must be a list")
            for excl in value:
                sc *= must_exclude(str(excl), pred_str, punkt_zip=punkt_zip)
        elif approach == "one_of":
            if not isinstance(value, list):
                raise ScoringError("visualwebarena one_of must be a list")
            found = any(clean_answer(str(opt)) in pred_str for opt in value)
            sc *= float(found)
        elif approach == "fuzzy_match":
            if value == "N/A":
                sc *= exact_match(ref="N/A", pred=pred_str)
                if sc != 1.0:
                    # Upstream quirk: overwrites `sc` with `1.0 * ua_match(...)`.
                    msgs = build_ua_match_messages(pred_str, str(eval_spec.get("string_note", "")), intent)
                    reply = judge_ask(msgs, call_idx)
                    call_idx += 1
                    sc = 1.0 * parse_ua_match_reply(reply)
            else:
                if not isinstance(value, list):
                    raise ScoringError("visualwebarena fuzzy_match must be 'N/A' or list")
                for ref in value:
                    msgs = build_fuzzy_match_messages(pred_str, str(ref), intent)
                    reply = judge_ask(msgs, call_idx)
                    call_idx += 1
                    sc *= parse_fuzzy_match_reply(reply)
        else:
            raise ScoringError(f"visualwebarena unknown reference_answers approach: {approach!r}")
    return float(sc)


def eval_program_html_values(
    selected_values: Sequence[Any],
    eval_spec: Mapping[str, Any],
    *,
    judge_ask: Callable[[list[dict[str, Any]], int], str],
    punkt_zip: Path | None = None,
) -> float:
    """Exact transcription of `HTMLContentExactEvaluator` scoring over captured page values."""
    targets = eval_spec.get("program_html") or []
    if len(selected_values) != len(targets):
        raise ScoringError(
            f"visualwebarena program_html expected {len(targets)} captured values, got {len(selected_values)}"
        )
    sc = 1.0
    call_idx = 100
    for target, selected in zip(targets, selected_values, strict=True):
        if selected is None:
            sc = 0.0
            break
        req = target.get("required_contents") or {}
        if "exact_match" in req:
            sc *= exact_match(ref=str(req["exact_match"]), pred=selected if isinstance(selected, int) else str(selected))
        elif "must_include" in req:
            for item in req["must_include"]:
                alts = str(item).split(" |OR| ")
                sc *= float(any(must_include(c, str(selected), punkt_zip=punkt_zip) for c in alts))
        elif "must_exclude" in req:
            for item in req["must_exclude"]:
                sc *= must_exclude(str(item), str(selected), punkt_zip=punkt_zip)
        elif "required_values" in req:
            num_val: int | float | None = str_2_int(selected) if isinstance(selected, str) else selected
            if num_val is None or not isinstance(num_val, (int, float)):
                sc = 0.0
            else:
                for val in req["required_values"]:
                    alts = str(val).split(" |OR| ")
                    sc *= float(any(compare_inequality(num_val, alt) for alt in alts))
        elif "fuzzy_match" in req:
            # Upstream quirk: passes intent="NOT USED" and multiplies across `" |OR| "` splits.
            for part in str(req["fuzzy_match"]).split(" |OR| "):
                msgs = build_fuzzy_match_messages(str(selected), part, "NOT USED")
                reply = judge_ask(msgs, call_idx)
                call_idx += 1
                sc *= parse_fuzzy_match_reply(reply)
        else:
            raise ScoringError(f"visualwebarena unknown program_html required_contents: {list(req.keys())}")
    return float(sc)


def get_image_ssim(img_a: Any, img_b: Any) -> float:
    """Verbatim transcription of `evaluation_harness/image_utils.py::get_image_ssim`."""
    import numpy as np

    pil_image = scorer_module("PIL.Image", benchmark="visualwebarena", package="pillow")
    sk_metrics = scorer_module("skimage.metrics", benchmark="visualwebarena", package="scikit-image")
    new_size = (max(img_a.size[0], img_b.size[0]), max(img_a.size[1], img_b.size[1]))
    res_a = img_a.resize(new_size, pil_image.LANCZOS).convert("L")
    res_b = img_b.resize(new_size, pil_image.LANCZOS).convert("L")
    score_val, _ = sk_metrics.structural_similarity(np.array(res_a), np.array(res_b), full=True)
    return float(score_val)


def _decode_b64_image(b64_str: str) -> Any:
    pil_image = scorer_module("PIL.Image", benchmark="visualwebarena", package="pillow")
    try:
        raw = base64.b64decode(b64_str)
        img = pil_image.open(io.BytesIO(raw))
        img.load()
        return img
    except Exception as exc:
        raise ScoringError(f"visualwebarena failed to decode captured page image: {exc}") from exc


def eval_page_image_queries(
    captured_images_b64: Sequence[Sequence[str]],
    eval_spec: Mapping[str, Any],
    *,
    vqa_fn: Callable[[list[str], list[str]], list[str]],
    ref_images_b64: Sequence[Sequence[str]] | None = None,
    site_urls: Mapping[str, str] | None = None,
    raw_dir: Path | None = None,
) -> float:
    """Exact transcription of `PageImageEvaluator.__call__` (preserves upstream loop score-reset quirk)."""
    queries = eval_spec.get("page_image_query") or []
    if len(captured_images_b64) != len(queries):
        raise ScoringError(
            f"visualwebarena page_image_query expected {len(queries)} image groups, got {len(captured_images_b64)}"
        )
    sc = 1.0
    for q_idx, (query, page_b64_list) in enumerate(zip(queries, captured_images_b64, strict=True)):
        if not page_b64_list:
            return 0.0
        # Upstream quirk (`evaluators.py:512`): `score = 1.0` is initialized inside the `for query` loop.
        sc = 1.0
        eval_vqas = query.get("eval_vqa") or []
        for qa in eval_vqas:
            question = str(qa["question"])
            expected = str(qa["answer"])
            prompt = f"Q: {question} A:"
            preds = vqa_fn(list(page_b64_list), [prompt] * len(page_b64_list))
            sc *= float(any(expected.lower() in str(ans).lower() for ans in preds))

        if "eval_fuzzy_image_match" in query:
            threshold = float(query.get("ssim_threshold", DEFAULT_SSIM_THRESHOLD))
            page_imgs = [_decode_b64_image(b) for b in page_b64_list]
            if ref_images_b64 is not None and q_idx < len(ref_images_b64):
                ref_imgs = [_decode_b64_image(b) for b in ref_images_b64[q_idx]]
            else:
                ref_imgs = _load_reference_images(
                    str(query["eval_fuzzy_image_match"]),
                    site_urls=site_urls or site_urls_from_env(),
                    raw_dir=raw_dir,
                )
            found = False
            for ref_img in ref_imgs:
                for page_img in page_imgs:
                    if get_image_ssim(page_img, ref_img) > threshold:
                        found = True
                        break
                if found:
                    break
            sc *= float(found)
    return float(sc)


def _load_reference_images(
    spec: str,
    *,
    site_urls: Mapping[str, str],
    raw_dir: Path | None = None,
) -> list[Any]:
    pil_image = scorer_module("PIL.Image", benchmark="visualwebarena", package="pillow")
    root = raw_dir or (dataset.default_data_dir() / "visualwebarena" / "raw")
    imgs: list[Any] = []
    for raw_part in spec.split(" |OR| "):
        part = substitute_placeholders(raw_part.strip(), site_urls)
        if part.startswith(("http://", "https://")):
            req = urllib.request.Request(part, headers={"User-Agent": "BenchRunner/visualwebarena"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    img = pil_image.open(io.BytesIO(resp.read()))
                    img.load()
                    imgs.append(img)
            except Exception as exc:
                raise ScoringError(f"visualwebarena failed to fetch reference image {part!r}: {exc}") from exc
        else:
            # Handle relative paths like `coco_images/000000515982.jpg` or `media/catalog/...` (upstream typo in reddit-184).
            candidate = root / Path(part).name
            if candidate.is_file():
                img = pil_image.open(candidate)
                img.load()
                imgs.append(img)
            elif part.startswith("media/") and "shopping" in site_urls:
                url = f"{site_urls['shopping'].rstrip('/')}/{part.lstrip('/')}"
                req = urllib.request.Request(url, headers={"User-Agent": "BenchRunner/visualwebarena"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        img = pil_image.open(io.BytesIO(resp.read()))
                        img.load()
                        imgs.append(img)
                except Exception as exc:
                    raise ScoringError(f"visualwebarena failed to fetch shopping ref image {url!r}: {exc}") from exc
            else:
                raise ScoringError(f"visualwebarena missing local reference image {part!r} under {root}")
    return imgs


def evaluate_visualwebarena(
    eval_spec: Mapping[str, Any],
    *,
    intent: str,
    answer: str,
    page_url: str,
    program_html_values: Sequence[Any] | None = None,
    captured_images_b64: Sequence[Sequence[str]] | None = None,
    ref_images_b64: Sequence[Sequence[str]] | None = None,
    judge_ask: Callable[[list[dict[str, Any]], int], str],
    vqa_fn: Callable[[list[str], list[str]], list[str]],
    site_urls: Mapping[str, str] | None = None,
    punkt_zip: Path | None = None,
    raw_dir: Path | None = None,
) -> float:
    """Run upstream `EvaluatorComb` over captured episode outputs (`eval_types` product)."""
    urls = site_urls if site_urls is not None else site_urls_from_env()
    eval_types = eval_spec.get("eval_types") or []
    if not eval_types:
        raise ScoringError("visualwebarena task missing eval_types")
    total = 1.0
    for et in eval_types:
        if et == "url_match":
            cur = eval_url_match(page_url, eval_spec, urls)
        elif et == "string_match":
            cur = eval_string_match(answer, intent, eval_spec, judge_ask=judge_ask, punkt_zip=punkt_zip)
        elif et == "program_html":
            if program_html_values is None:
                raise ScoringError("visualwebarena episode missing captured program_html_values")
            cur = eval_program_html_values(program_html_values, eval_spec, judge_ask=judge_ask, punkt_zip=punkt_zip)
        elif et == "page_image_query":
            if captured_images_b64 is None:
                raise ScoringError("visualwebarena episode missing captured page_images_b64")
            cur = eval_page_image_queries(
                captured_images_b64,
                eval_spec,
                vqa_fn=vqa_fn,
                ref_images_b64=ref_images_b64,
                site_urls=urls,
                raw_dir=raw_dir,
            )
        else:
            raise ScoringError(f"visualwebarena unsupported eval_type: {et!r}")
        if not math.isfinite(cur):
            raise ScoringError(f"visualwebarena non-finite score {cur!r} from {et}")
        total *= cur
    return float(total)


# ---- Safe allowlisted dispatcher for upstream `func:` helpers (zero `eval()`) ----


def reddit_get_post_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    parts = parsed.path.split("/")
    if len(parts) < 4 or parts[1] != "f":
        return url
    return f"{parsed.scheme}://{parsed.netloc}/f/{parts[2]}/{parts[3]}/"


def _shopping_auth_token(shopping_url: str) -> str:
    payload = json.dumps(dict(ACCOUNTS["shopping_site_admin"])).encode("utf-8")
    req = urllib.request.Request(
        f"{shopping_url.rstrip('/')}/rest/default/V1/integration/admin/token",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return str(json.loads(resp.read().decode("utf-8")))


def _shopping_get_latest_order_url(shopping_url: str) -> str:
    token = _shopping_auth_token(shopping_url)
    q = urllib.parse.urlencode(
        {
            "searchCriteria[sortOrders][0][field]": "created_at",
            "searchCriteria[sortOrders][0][direction]": "DESC",
            "searchCriteria[pageSize]": "1",
        }
    )
    req = urllib.request.Request(
        f"{shopping_url.rstrip('/')}/rest/V1/orders?{q}",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    order_id = int(obj["items"][0]["increment_id"])
    return f"{shopping_url.rstrip('/')}/sales/order/view/order_id/{order_id}/"


def _shopping_get_sku_reviews(shopping_url: str, sku: str) -> list[dict[str, Any]]:
    token = _shopping_auth_token(shopping_url)
    req = urllib.request.Request(
        f"{shopping_url.rstrip('/')}/rest/V1/products/{urllib.parse.quote(sku, safe='')}/reviews",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return list(data) if isinstance(data, list) else []


def _parse_func_call(expr: str) -> tuple[str, list[Any]]:
    """Parse `func_name(arg1, arg2)` safely with `ast.parse` — never calls `eval()`."""
    tree = ast.parse(expr.strip(), mode="eval")
    if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
        raise ScoringError(f"visualwebarena unsupported func expression: {expr!r}")
    name = tree.body.func.id
    args: list[Any] = []
    for node in tree.body.args:
        if isinstance(node, ast.Name) and node.id in {"__page__", "page"}:
            args.append("__page__")
        elif isinstance(node, ast.Constant):
            args.append(node.value)
        else:
            raise ScoringError(f"visualwebarena unsupported func argument in {expr!r}")
    return name, args


def resolve_program_url(raw_url: str, *, last_url: str, site_urls: Mapping[str, str]) -> str:
    url = substitute_placeholders(raw_url, site_urls)
    if not url.startswith("func:"):
        return url
    expr = url.split("func:", 1)[1].replace("__last_url__", last_url)
    name, args = _parse_func_call(expr)
    if name == "reddit_get_post_url" and len(args) == 1:
        return reddit_get_post_url(str(args[0]))
    if name == "shopping_get_latest_order_url" and not args:
        return _shopping_get_latest_order_url(site_urls["shopping"])
    raise ScoringError(f"visualwebarena unknown program_html url helper: {name!r}")


def _eval_js_query_text(page: Any, selector: str) -> str:
    try:
        res = page.evaluate("(sel) => { try { const el = document.querySelector(sel); return el ? el.textContent : ''; } catch (e) { return ''; } }", selector)
        return str(res or "")
    except Exception:
        return ""


def _eval_reddit_comment_tree(page: Any) -> dict[str, Any]:
    script = """() => {
      function build(node, level) {
        if (!node) return {};
        const u = node.querySelector('.fg-inherit');
        const sc = node.querySelector('.vote__net-score');
        const ct = node.querySelector('.comment__content');
        const tm = node.querySelector('.comment__main > header > h1 > span > time');
        let tree = {
          username: u ? u.outerText : '',
          net_score: sc ? parseInt(sc.outerText) : 0,
          content: ct ? ct.outerText : '',
          time: tm ? tm.dateTime : '',
          children: []
        };
        node.querySelectorAll('.comment').forEach((child) => {
          if (parseInt(child.getAttribute('data-level')) === level + 1) {
            tree.children.push(build(child, level + 1));
          }
        });
        return tree;
      }
      return build(document.querySelector('#main'), 0);
    }"""
    try:
        res = page.evaluate(script)
        return res if isinstance(res, dict) else {}
    except Exception:
        return {}


def _eval_shopping_order_products(page: Any) -> list[dict[str, Any]]:
    script = """() => {
      try {
        return [...document.querySelector('#my-orders-table').getElementsByTagName('tbody')].map((x) => {
          return [...x.getElementsByTagName('td')].reduce((obj, y) => {
            const key = (y.className || '').split(' ')[1];
            obj[key] = y.outerText;
            if (key === 'name' && y.querySelector('dl')) {
              const opts = {};
              const kids = [...y.querySelector('dl').children];
              for (let i = 0; i < kids.length; i += 2) {
                opts[kids[i].outerText] = kids[i + 1] ? kids[i + 1].outerText : '';
              }
              obj.options = opts;
            }
            return obj;
          }, {});
        });
      } catch (e) { return []; }
    }"""
    try:
        res = page.evaluate(script)
        return res if isinstance(res, list) else []
    except Exception:
        return []


def run_locator_func(expr: str, page: Any, site_urls: Mapping[str, str]) -> Any:
    """Dispatch upstream `func:...` locator helpers safely without `eval()`."""
    name, args = _parse_func_call(expr)
    if name == "get_query_text" and len(args) == 2:
        return _eval_js_query_text(page, str(args[1]))
    if name == "get_query_text_lowercase" and len(args) == 2:
        return _eval_js_query_text(page, str(args[1])).lower()
    if name == "reddit_get_latest_comment_content_by_username" and len(args) == 2:
        uname = str(args[1])
        tree = _eval_reddit_comment_tree(page)
        best_t, best_c = "", ""

        def _dfs(node: Mapping[str, Any]) -> None:
            nonlocal best_t, best_c
            if node.get("username") == uname and str(node.get("time", "")) > best_t:
                best_t = str(node.get("time", ""))
                best_c = str(node.get("content", ""))
            for ch in node.get("children") or ():
                _dfs(ch)

        if tree:
            _dfs(tree)
        return best_c
    if name == "reddit_get_parent_comment_username_of_latest_comment_by_username" and len(args) == 2:
        uname = str(args[1])
        tree = _eval_reddit_comment_tree(page)
        best_t, best_u = "", ""

        def _dfs_parent(node: Mapping[str, Any]) -> None:
            nonlocal best_t, best_u
            for ch in node.get("children") or ():
                if ch.get("username") == uname and str(ch.get("time", "")) > best_t:
                    best_t = str(ch.get("time", ""))
                    best_u = str(node.get("username", ""))
                else:
                    _dfs_parent(ch)

        if tree:
            _dfs_parent(tree)
        return best_u
    if name == "shopping_get_order_product_name_list":
        return " |OR| ".join(str(p.get("name", "")) for p in _eval_shopping_order_products(page))
    if name == "shopping_get_order_product_quantity" and len(args) == 2:
        skus = str(args[1]).split(" |OR| ") if "|OR|" in str(args[1]) else [str(args[1])]
        for p in _eval_shopping_order_products(page):
            if str(p.get("sku", "")).strip() in skus:
                try:
                    return int(str(p.get("qty", ""))[7:])
                except ValueError:
                    return 0
        return 0
    if name == "shopping_get_order_product_option" and len(args) == 3:
        sku, opt_name = str(args[1]), str(args[2])
        for p in _eval_shopping_order_products(page):
            if str(p.get("sku", "")).strip() == sku:
                opts = p.get("options") or {}
                return str(opts.get(opt_name, ""))
        return ""
    if name == "shopping_get_product_attributes" and len(args) == 2:
        attr = str(args[1]).lower()
        script = """(attr) => {
          try {
            const terms = attr.split(' |or| ');
            return Array.from(document.querySelector('#productDetails_detailBullets_sections1 > tbody').children)
              .filter(x => terms.some(t => x.children[0].outerText.toLowerCase().includes(t)))
              .map(x => x.children[1].outerText).join(', ');
          } catch (e) { return ''; }
        }"""
        try:
            return str(page.evaluate(script, attr) or "")
        except Exception:
            return ""
    if name == "shopping_get_product_price":
        try:
            res = page.evaluate(
                "() => { const el = document.querySelector('#maincontent > div.columns > div > div.product-info-main > div.product-info-price > div.price-box.price-final_price > span > span'); const v = el ? parseFloat(el.outerText.substr(1)) : 0; return v || 0; }"
            )
            return res if isinstance(res, (int, float)) else 0
        except Exception:
            return 0
    if name == "shopping_get_num_reviews":
        try:
            res = page.evaluate(
                "() => { const el = document.querySelector('#tab-label-reviews-title'); const v = el ? parseInt(el.outerText.split(' ')[1]) : 0; return v || 0; }"
            )
            return int(res) if res else 0
        except Exception:
            return 0
    if name == "shopping_get_rating_as_percentage":
        try:
            res = page.evaluate(
                "() => { const el = document.querySelector('.rating-result'); const v = el ? parseFloat(el.title.replace('%', '')) : 0; return v || 0; }"
            )
            return res if isinstance(res, (int, float)) else 0
        except Exception:
            return 0
    if name in {
        "shopping_get_sku_latest_review_author",
        "shopping_get_sku_latest_review_rating",
        "shopping_get_sku_latest_review_text",
        "shopping_get_sku_latest_review_title",
    } and len(args) == 1:
        revs = _shopping_get_sku_reviews(site_urls["shopping"], str(args[0]))
        if not revs:
            return ""
        if name.endswith("_author"):
            return str(revs[-1].get("nickname", ""))
        if name.endswith("_rating"):
            return str(revs[-1]["ratings"][0]["percent"])
        if name.endswith("_text"):
            return str(revs[-1].get("detail", ""))
        return str(revs[-1].get("title", ""))
    raise ScoringError(f"visualwebarena unsupported program_html locator helper: {name!r}")


# ---- Host readiness ----


@functools.cache
def amd64_problem() -> str | None:
    from .. import sandbox

    sandbox.docker_supports_platform.cache_clear()
    problem = sandbox.docker_supports_platform("linux/amd64")
    if problem is None:
        return None
    return (
        f"{problem}; VisualWebArena site containers (classifieds, shopping, reddit) are linux/amd64; "
        "set VWA_SITE_URLS to point at running sites or run on an x86_64/QEMU-enabled host"
    )


def check_ready() -> None:
    """Verify scorer libraries, Playwright, and linux/amd64 Docker support (unless VWA_SITE_URLS is set)."""
    require_scorer_modules("visualwebarena", "nltk.tokenize.punkt", "PIL", "skimage.metrics")
    problems: list[str] = []
    if not os.environ.get("VWA_SITE_URLS", "").strip() and not os.environ.get("CLASSIFIEDS", "").strip():
        amd64 = amd64_problem()
        if amd64:
            problems.append(amd64)
    try:
        __import__("playwright")
    except ImportError:
        problems.append("`playwright` is not installed for live VisualWebArena browser episodes")
    if problems:
        raise Misconfigured("visualwebarena is not ready: " + "; ".join(problems))


# ---- Shared browser driver wiring & BenchRunner Env ----


def resolve_vwa_start_urls(
    raw_start_url: str,
    site_urls: Mapping[str, str],
    sites: Sequence[str] = (),
) -> list[str]:
    """Split VWA multi-tab `' |AND| '` start URLs and substitute site placeholders."""
    urls: list[str] = []
    for part in str(raw_start_url or "").split(" |AND| "):
        resolved = substitute_placeholders(part.strip(), site_urls).strip()
        if resolved:
            urls.append(resolved)
    if not urls:
        fallback = site_urls.get(sites[0], "about:blank") if sites else "about:blank"
        urls.append(fallback)
    return urls


def _capture_vwa_eval_evidence(
    page: Any,
    eval_spec: Mapping[str, Any],
    site_urls: Mapping[str, str],
) -> dict[str, Any]:
    """Collect read-only terminal URL, `program_html` DOM values, and `page_image_query` image bytes before closing."""
    assert page is not None
    last_url = str(page.url)
    eval_types = eval_spec.get("eval_types") or []
    html_vals: list[Any] | None = None
    img_groups: list[list[str]] | None = None

    if "program_html" in eval_types:
        html_vals = []
        for target in eval_spec.get("program_html") or ():
            t_url = resolve_program_url(str(target.get("url", "last")), last_url=last_url, site_urls=site_urls)
            if t_url != "last":
                page.goto(t_url, wait_until="domcontentloaded", timeout=30_000)
            elif page.url != last_url:
                page.goto(last_url, wait_until="domcontentloaded", timeout=30_000)
            wait_page_settled(page, net_ms=3_000, spinner_ms=4_000)
            locator = str(target.get("locator", ""))
            if not locator.strip():
                val: Any = page.content()
            elif locator.startswith(("document.", "[...document.")):
                try:
                    val = str(page.evaluate(f"() => {locator}") or "")
                except Exception:
                    val = ""
            elif locator.startswith("lambda:"):
                try:
                    expr = locator[len("lambda:") :].strip()
                    val = page.evaluate(expr)
                    if not val:
                        val = None
                except Exception:
                    val = None
            elif locator.startswith("func:"):
                val = run_locator_func(locator.split("func:", 1)[1], page, site_urls)
            else:
                raise ScoringError(f"visualwebarena unsupported program_html locator: {locator!r}")
            html_vals.append(val)

    if "page_image_query" in eval_types:
        img_groups = []
        for query in eval_spec.get("page_image_query") or ():
            t_url = resolve_program_url(str(query.get("eval_image_url", "last")), last_url=last_url, site_urls=site_urls)
            if t_url != "last":
                page.goto(t_url, wait_until="domcontentloaded", timeout=30_000)
            elif page.url != last_url:
                page.goto(last_url, wait_until="domcontentloaded", timeout=30_000)
            wait_page_settled(page, net_ms=3_000, spinner_ms=4_000)
            cls = str(query.get("eval_image_class", ""))
            if not cls.strip():
                elems = page.get_by_role("img").all()
            elif cls.startswith("."):
                elems = []
                for el in page.query_selector_all(cls):
                    if el.evaluate('e => e.tagName === "IMG"'):
                        elems.append(el)
                    else:
                        elems.extend(el.query_selector_all("img"))
            else:
                raise ScoringError(f"visualwebarena unknown eval_image_class locator: {cls!r}")
            b64_list: list[str] = []
            for img_el in elems:
                src = img_el.get_attribute("src")
                if not src:
                    continue
                img_url = src if src.startswith(("http://", "https://")) else urllib.parse.urljoin(page.url, src)
                try:
                    req = urllib.request.Request(img_url, headers={"User-Agent": "BenchRunner/visualwebarena"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        b64_list.append(base64.b64encode(resp.read()).decode("ascii"))
                except Exception:
                    continue
            img_groups.append(b64_list)

    return {
        "page_url": last_url,
        "program_html_values": html_vals,
        "captured_images_b64": img_groups,
    }


_VWA_SHORTCUTS: Mapping[str, tuple[str, dict[str, Any]]] = {
    "noop": ("scroll", {"delta_y": 0}),
    "stop_empty": ("stop", {"answer": ""}),
}


def parse_vwa_action(raw: str) -> tuple[str, dict[str, Any]]:
    tool, args, obj = parse_tool_action(raw, shortcuts=_VWA_SHORTCUTS)
    if tool == "invalid" and obj is not None and "answer" in obj and len(obj) <= 2:
        return "stop", {"answer": str(obj["answer"])}
    return tool, args


class VisualWebArenaEnv:
    """BenchRunner `Env` for VisualWebArena (910 multimodal tasks across Classifieds, Reddit, Shopping)."""

    name = "visualwebarena"

    def __init__(
        self,
        *,
        raw_dir: Path | None = None,
        tasks: Mapping[int, TaskRow] | None = None,
        backend_factory: Callable[[], Any] | None = None,
        site_urls: Mapping[str, str] | None = None,
        lease: Any = None,
        capture_screenshot: bool = False,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self._raw_dir = raw_dir
        self._tasks = dict(tasks) if tasks is not None else None
        self._backend_factory = backend_factory
        self._site_urls = dict(site_urls) if site_urls is not None else None
        self._lease = lease
        self._capture_screenshot = bool(capture_screenshot)
        self._max_steps = max_steps
        self._backend: Any = None
        self._task: TaskRow | None = None
        self._resolved_starts: list[str] = []
        self._step_count = 0
        self._stopped = False
        self._answer = ""
        self._consecutive_invalid = 0
        self._action_history: list[tuple[str, str]] = []
        self._evidence: dict[str, Any] = {}
        self._har_entries: list[dict[str, Any]] = []
        self._mutated_sites: list[str] = []

    @property
    def har_entries(self) -> list[dict[str, Any]]:
        return list(self._har_entries)

    def _task_map(self) -> dict[int, TaskRow]:
        if self._tasks is None:
            self._tasks = load_tasks(self._raw_dir)
        return self._tasks

    def _urls(self, required: Sequence[str] = ()) -> dict[str, str]:
        if self._lease is not None:
            leased = dict(getattr(self._lease, "urls", None) or {})
            urls = {**(dict(self._site_urls) if self._site_urls is not None else {}), **leased}
            missing = [site for site in required if not str(urls.get(site, "")).strip()]
            if missing:
                raise Unavailable(
                    f"{self.name}: active resource lease is missing required site key(s): "
                    f"{', '.join(sorted(missing))} (leased: {sorted(leased)})"
                )
            return urls
        return dict(self._site_urls) if self._site_urls is not None else site_urls_from_env()

    def reset(self, seed: int) -> Observation:
        tmap = self._task_map()
        sid = int(seed)
        if sid not in tmap:
            raise ValueError(f"unknown visualwebarena seed {sid}")
        self.close()
        self._task = tmap[sid]
        self._step_count = 0
        self._stopped = False
        self._answer = ""
        self._consecutive_invalid = 0
        self._action_history = []
        self._evidence = {}
        self._har_entries = []
        self._mutated_sites = []
        eff_sites = required_sites(self._task.sites, self._task.start_url)
        urls = self._urls(eff_sites)
        self._resolved_starts = resolve_vwa_start_urls(self._task.start_url, urls, eff_sites)
        login_sites = {s: urls[s] for s in eff_sites if s in urls} if self._task.require_login else None
        if self._backend_factory is None:
            self._backend = BrowserSession(record_har=True, capture_screenshot=self._capture_screenshot)
        else:
            self._backend = self._backend_factory()
        if isinstance(self._backend, BrowserSession):
            snap = self._backend.start(
                self._resolved_starts[0],
                start_urls=self._resolved_starts,
                login_sites=login_sites,
                input_images=self._task.input_images,
                capture_initial_screenshot=True,
            )
        else:
            snap = self._backend.start(self._resolved_starts[0], input_images=self._task.input_images)
        return self._format_obs(snap)

    def _format_obs(self, snap: Mapping[str, Any], *, last_error: str = "") -> Observation:
        assert self._task is not None
        header = [
            f"VisualWebArena {self._task.suite}-{self._task.task_id:03d}: {self._task.intent}",
            f"Sites: {', '.join(self._task.sites)}",
            f"URL: {snap.get('url', '')}",
            f"Title: {snap.get('title', '')}",
        ]
        if self._task.input_images:
            header.append(f"Input Images ({len(self._task.input_images)}): {', '.join(self._task.input_images)}")
        text = "\n".join(header) + "\n\n" + str(snap.get("text", ""))
        urls = self._urls()
        eff_sites = required_sites(self._task.sites, self._task.start_url)
        task_site_urls = {s: urls[s] for s in eff_sites if s in urls} or urls
        extra: dict[str, Any] = {
            "suite": self._task.suite,
            "task_id": self._task.task_id,
            "sites": list(self._task.sites),
            "start_urls": list(self._resolved_starts),
            "input_images": list(self._task.input_images),
            "input_images_count": len(self._task.input_images),
        }
        if isinstance(self._backend, BrowserSession) and self._backend.input_images_b64:
            extra["images"] = self._backend.input_images_b64
        return Observation(
            text=text,
            menu=(
                Choice(id="noop", text="scroll(0)"),
                Choice(id="stop_empty", text="stop('')"),
            ),
            tools=TOOLS,
            data=build_obs_data(
                snap,
                benchmark=self.name,
                instruction=self._task.intent,
                site_urls=task_site_urls,
                step=self._step_count,
                max_steps=self._max_steps,
                last_error=last_error,
                extra=extra,
            ),
        )

    def _finalize(self, answer: str) -> None:
        assert self._task is not None and self._backend is not None
        self._stopped = True
        self._answer = answer
        urls = self._urls(required_sites(self._task.sites, self._task.start_url))
        if isinstance(self._backend, BrowserSession):
            self._evidence = _capture_vwa_eval_evidence(self._backend.page, self._task.eval_spec, urls)
            self._har_entries = self._backend.finish_and_collect_har()
            self._backend = None
            self._mutated_sites = har_mutated_sites(self._har_entries, urls)
            if self._lease is not None and hasattr(self._lease, "mark_dirty") and self._mutated_sites:
                self._lease.mark_dirty(*self._mutated_sites)
        else:
            self._evidence = self._backend.capture_eval_evidence(self._task.eval_spec, urls)
            self.close()

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._task is None or self._backend is None:
            raise RuntimeError("call reset() before step()")
        tool, args = parse_vwa_action(action)
        self._step_count += 1
        if tool == "stop":
            ans = str(args.get("answer", ""))
            self._finalize(ans)
            return (
                Observation(text="", menu=(), data={"stopped": True, "page_url": self._evidence.get("page_url", "")}),
                Outcome(done=True, note="stop"),
            )

        sig = (tool, json.dumps(args, sort_keys=True))
        self._action_history.append(sig)
        last_error = ""
        if tool == "invalid":
            self._consecutive_invalid += 1
            last_error = f"Invalid VisualWebArena action: {args.get('raw', '')}"
            snap: dict[str, Any] = {"url": "", "title": "", "text": last_error}
            note = "invalid_action"
        else:
            self._consecutive_invalid = 0
            try:
                snap = self._backend.execute(tool, args)
                last_error = str(snap.get("last_error") or "")
                note = "browser_error" if last_error else "ok"
            except Exception as exc:
                last_error = f"Browser action error ({tool}): {exc}"
                snap = {"url": "", "title": "", "text": last_error}
                note = "browser_error"

        # Upstream `run.py::early_stop` termination rules (max_steps=30, 3 parsing failures, 5 repeating actions).
        early_reason = ""
        if self._step_count >= self._max_steps:
            early_reason = f"Early stop: Reach max steps {self._max_steps}"
        elif self._consecutive_invalid >= PARSING_FAILURE_TH:
            early_reason = f"Early stop: Failed to parse actions for {PARSING_FAILURE_TH} times"
        elif len(self._action_history) >= REPEATING_ACTION_FAILURE_TH and all(
            a == sig for a in self._action_history[-REPEATING_ACTION_FAILURE_TH:]
        ):
            early_reason = f"Early stop: Same action for {REPEATING_ACTION_FAILURE_TH} times"

        if early_reason:
            self._finalize(early_reason)
            return (
                Observation(text=str(snap.get("text", "")), menu=(), data={"step": self._step_count, "early_stop": early_reason}),
                Outcome(done=True, note=early_reason),
            )
        return self._format_obs(snap, last_error=last_error), Outcome(done=False, note=note)

    def metrics(self) -> dict[str, Any]:
        return {
            "seed": self._task.seed if self._task else -1,
            "suite": self._task.suite if self._task else "",
            "task_id": self._task.task_id if self._task else -1,
            "stopped": self._stopped,
            "answer": self._answer,
            "page_url": self._evidence.get("page_url", ""),
            "program_html_values": self._evidence.get("program_html_values"),
            "captured_images_b64": self._evidence.get("captured_images_b64"),
            "environment_urls": self._urls(),
            "steps": self._step_count,
            "har_entries": len(self._har_entries),
            "mutated_sites": list(self._mutated_sites),
        }

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None


def make_env(
    *,
    raw_dir: Path | None = None,
    site_urls: Mapping[str, str] | None = None,
    lease: Any = None,
    capture_screenshot: bool = False,
) -> VisualWebArenaEnv:
    return VisualWebArenaEnv(raw_dir=raw_dir, site_urls=site_urls, lease=lease, capture_screenshot=capture_screenshot)


__all__ = [
    "ACCOUNTS",
    "DEFAULT_SITE_URLS",
    "DEFAULT_SSIM_THRESHOLD",
    "MAX_STEPS",
    "OFFICIAL_JUDGE_MODEL",
    "OFFICIAL_VQA_MODEL",
    "PARSING_FAILURE_TH",
    "REPEATING_ACTION_FAILURE_TH",
    "SCORER_SYMBOL",
    "SITES",
    "SUITES",
    "SUITE_FILES",
    "SUITE_SEED_OFFSETS",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "TaskRow",
    "VisualWebArenaEnv",
    "amd64_problem",
    "build_fuzzy_match_messages",
    "build_ua_match_messages",
    "check_ready",
    "clean_answer",
    "clean_url",
    "compare_inequality",
    "eval_page_image_queries",
    "eval_program_html_values",
    "eval_string_match",
    "eval_url_match",
    "evaluate_visualwebarena",
    "exact_match",
    "get_image_ssim",
    "load_tasks",
    "make_env",
    "must_exclude",
    "must_include",
    "parse_fuzzy_match_reply",
    "parse_ua_match_reply",
    "parse_vwa_action",
    "reddit_get_post_url",
    "required_sites",
    "resolve_input_image_urls",
    "resolve_program_url",
    "resolve_vwa_start_urls",
    "run_locator_func",
    "site_urls_from_env",
    "str_2_int",
    "substitute_placeholders",
    "word_tokenize",
]
