"""Upstream's evaluation loop for the IFEval and IFBench adapters, and the libraries their checkers import.

Transcribed (Apache-2.0) from the evaluators of record:

- google-research/google-research@e6890f85757dd84e27ca6df2dd30651dafad28e0
  `instruction_following_eval/evaluation_lib.py`: `test_instruction_following_strict`,
  `test_instruction_following_loose` and the prompt/instruction-level accuracies of `print_report`;
- allenai/IFBench@36e538d6c7fd293a810c662db36f2e359f87855d `evaluation_lib.py`: the same loop, which also drops
  `None` kwargs before `build_description` (so do we, at ingest: `clean_kwargs`).

The checker classes are transcribed in `ifeval.py` and `ifbench.py`. Three things upstream leaves to its runtime
are pinned here instead:

- nltk data (`punkt_tab`, `stopwords`, `averaged_perceptron_tagger_eng`) is fetched at ingest from
  nltk/nltk_data@`NLTK_DATA_COMMIT` (the files `nltk.download` serves today) into `<benchmark>/raw/nltk_data` and read
  from there. It is never downloaded at score time; a missing or altered file stops the run (`Misconfigured`).
- `langdetect` is unseeded upstream, so its verdict on a borderline text changes between upstream runs. We return
  upstream's most likely verdict: the majority over detector seeds 0..`LANGDETECT_SEEDS - 1`.
- When a kwarg is missing or invalid, upstream's `build_description` draws a random value (IFEval keys 1122 and 1129
  ask for the letter '#' and '!', which upstream replaces with a random ASCII letter). We evaluate every outcome of
  that draw and return the majority verdict (a tie counts as not followed).

nltk itself is the installed release (its version is in `grading_revision`), with one exception: nltk 3.10 runs
`RegexpTokenizer` through the third-party `regex` engine, whose `\\w` differs from stdlib `re` on combining marks (a
Hindi sentence counts 6 words instead of 11). Both upstreams ran stdlib `re` (IFBench's uv.lock pins nltk 3.9.2), so
word counts use `WordTokenizer`, nltk 3.9's tokenizer. Upstream constructs that backtrack quadratically on hostile
output are replaced by the linear scans below (`count_line_items`, `count_lazy_brackets`, `double_angle_titles`,
`quoted_special_field`), each checked against the original regex by a fuzz test.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import stat
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from .. import dataset
from ..dataset import Case, Source
from ..runner import Record
from ..types import Misconfigured, ScoringError
from ._scorer_deps import require_scorer_modules, scorer_module

NLTK_DATA_COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
LANGDETECT_SEEDS = 25


def _nltk_source(package: str, sha256: str) -> Source:
    return Source(
        file=f"nltk_data/{package}",
        url=f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_COMMIT}/packages/{package}",
        sha256=sha256,
    )


PUNKT_TAB = _nltk_source("tokenizers/punkt_tab.zip", "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106")
STOPWORDS = _nltk_source("corpora/stopwords.zip", "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b")
PERCEPTRON_TAGGER_ENG = _nltk_source(
    "taggers/averaged_perceptron_tagger_eng.zip", "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b"
)

_NLTK_LOCK = threading.Lock()
_NLTK_READY: set[str] = set()
_LANGDETECT_LOCK = threading.Lock()


# -- Libraries ---------------------------------------------------------------------------------------------


class Library:
    """Lazy handle on a library an upstream checker imports, so transcribed bodies keep upstream's `nltk.pos_tag(...)`.

    A missing library raises `Misconfigured`. For `nltk`, the benchmark's pinned nltk data must be in its dataset
    directory and is put first on `nltk.data.path` before any attribute is handed out.
    """

    def __init__(self, name: str, *, benchmark: str, nltk_sources: Sequence[Source] = ()) -> None:
        self._name = name
        self._benchmark = benchmark
        self._nltk_sources = tuple(nltk_sources)

    def module(self) -> ModuleType:
        mod = scorer_module(self._name, benchmark=self._benchmark)
        if self._nltk_sources:
            _use_pinned_nltk_data(mod, self._benchmark, self._nltk_sources)
        return mod

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("__"):
            raise AttributeError(attr)
        return getattr(self.module(), attr)


def _use_pinned_nltk_data(nltk: ModuleType, benchmark: str, sources: Sequence[Source]) -> None:
    raw = dataset.default_data_dir() / benchmark / "raw"
    root = str(raw / "nltk_data")
    if root not in _NLTK_READY:
        with _NLTK_LOCK:
            if root not in _NLTK_READY:
                for source in sources:
                    path = raw / source.file
                    if not path.is_file() or dataset.sha256(path) != source.sha256:
                        raise Misconfigured(
                            f"{benchmark}: the upstream checkers need the pinned nltk data file {path}, which is missing or altered; "
                            f"run `benchrunner ingest {benchmark} --fetch`"
                        )
                _make_private(Path(root), benchmark)
                _NLTK_READY.add(root)
    if root not in nltk.data.path:
        with _NLTK_LOCK:
            if root not in nltk.data.path:
                nltk.data.path.insert(0, root)


def _make_private(root: Path, benchmark: str) -> None:
    """nltk >= 3.10 refuses data another account could write: drop group/other write bits on our own pinned copy."""
    for current, dirs, files in os.walk(root):
        for entry in (current, *(os.path.join(current, name) for name in (*dirs, *files))):
            info = os.lstat(entry)
            if not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                continue
            if info.st_uid != os.geteuid():
                raise Misconfigured(f"{benchmark}: {entry} is writable by another account; nltk will not read it")
            os.chmod(entry, stat.S_IMODE(info.st_mode) & ~(stat.S_IWGRP | stat.S_IWOTH))


class WordTokenizer:
    r"""Upstream's `nltk.tokenize.RegexpTokenizer(r"\w+")` as every nltk release before 3.10 runs it, IFBench's pinned
    3.9.2 included: stdlib `re` with `re.UNICODE | re.MULTILINE | re.DOTALL`, `findall`. nltk 3.10 moved it to the
    `regex` engine, whose `\w` also matches combining marks, so it counts the words of Devanagari text differently."""

    _regexp = re.compile(r"\w+", re.UNICODE | re.MULTILINE | re.DOTALL)

    def tokenize(self, text: str) -> list[str]:
        return self._regexp.findall(text)


def detected_as(text: str, language: str, *, benchmark: str) -> bool:
    """Upstream's `langdetect.detect(text) == language`, as the majority verdict over detector seeds.

    Raises `LangDetectException` exactly when upstream's `detect` does (a text without features), independent of
    the seed. A detector owns its `random.Random`, so concurrent calls do not disturb each other.
    """
    factory_module = scorer_module("langdetect.detector_factory", benchmark=benchmark, package="langdetect")
    with _LANGDETECT_LOCK:
        factory_module.init_factory()
    factory = factory_module._factory
    needed = LANGDETECT_SEEDS // 2 + 1
    hits = misses = 0
    for seed in range(LANGDETECT_SEEDS):
        detector = factory.create()
        detector.seed = seed
        detector.append(text)
        if detector.detect() == language:
            hits += 1
        else:
            misses += 1
        if hits >= needed or misses >= needed:
            break
    return hits >= needed


def check_ready(benchmark: str, modules: Sequence[str], nltk_sources: Sequence[Source]) -> None:
    """Plan-time probe: the checker libraries are installed and the pinned nltk data is in the dataset directory."""
    require_scorer_modules(benchmark, *modules)
    if nltk_sources:
        Library("nltk", benchmark=benchmark, nltk_sources=nltk_sources).module()


def grading_revision(*libraries: str) -> str:
    """Library versions, nltk data and this module's source: verdicts depend on all three, source hashing sees none."""
    versions = []
    for name in libraries:
        try:
            versions.append(f"{name}=={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            versions.append(f"{name}==absent")
    own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return ";".join([*versions, f"nltk_data@{NLTK_DATA_COMMIT[:12]}", f"langdetect_seeds={LANGDETECT_SEEDS}", f"if_checkers={own}"])


# -- Random draws in `build_description` -------------------------------------------------------------------


class _Draw(Exception):
    def __init__(self, outcomes: list[Any]) -> None:
        super().__init__(f"upstream draws one of {len(outcomes)} values")
        self.outcomes = outcomes


class UpstreamRandom:
    """Stands in for the module-level `random` upstream's `build_description` draws from when a kwarg is missing or invalid.

    Unpinned, a draw raises `_Draw` with every outcome; `instances` then builds one checker per outcome.
    """

    def __init__(self, pick: int | None = None) -> None:
        self._pick = pick
        self._drawn = False

    def choice(self, seq: Sequence[Any]) -> Any:
        return self._draw(list(seq))

    def randint(self, a: int, b: int) -> int:
        return self._draw(list(range(a, b + 1)))

    def generate_keywords(self, num_keywords: int) -> list[str]:
        raise ValueError(f"upstream would sample {num_keywords} random keyword(s) from its WORD_LIST")

    def _draw(self, outcomes: list[Any]) -> Any:
        if self._pick is None:
            raise _Draw(outcomes)
        if self._drawn:
            raise ValueError("upstream would draw more than one random value")
        self._drawn = True
        return outcomes[self._pick]


def instances(registry: Mapping[str, type], instruction_id: str, kwargs: Mapping[str, Any]) -> list[Any]:
    """Upstream's `instruction_cls(instruction_id).build_description(**kwargs)`: one checker, or one per random outcome."""
    cls = registry[instruction_id]
    checker = cls(instruction_id)
    try:
        checker.build_description(**kwargs)
        return [checker]
    except _Draw as draw:
        built = []
        for pick in range(len(draw.outcomes)):
            checker = cls(instruction_id)
            checker._rng = UpstreamRandom(pick)
            checker.build_description(**kwargs)
            built.append(checker)
        return built


# -- Linear-time equivalents of upstream regexes that backtrack quadratically on hostile output -------------

_NON_SPACE = re.compile(r"\S")


def count_line_items(value: str, marker: str, *, then_not_marker: bool) -> int:
    r"""`len(re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE))` (`marker="*"`, `then_not_marker=True`) or
    `len(re.findall(r"^\s*-.*$", value, flags=re.MULTILINE))` (`marker="-"`, `then_not_marker=False`).

    The regex rescans a run of blank lines from every line start in it; this reads each character once. A match
    starts at a line start, `\s*` (which crosses newlines) reaches the next non-space character, which must be the
    marker (followed by any character but the marker, a newline included), and `.*$` runs to the end of that line;
    the search resumes there.
    """
    n = len(value)
    count = resume = 0
    first_non_space = -1
    start = 0
    while True:
        if start >= resume:
            if first_non_space < start:
                found = _NON_SPACE.search(value, start)
                first_non_space = found.start() if found else n
            q = first_non_space
            if q < n and value[q] == marker and (not then_not_marker or (q + 1 < n and value[q + 1] != marker)):
                count += 1
                end = value.find("\n", q + (2 if then_not_marker else 1))
                resume = n if end == -1 else end
        newline = value.find("\n", start)
        if newline == -1:
            return count
        start = newline + 1


def count_lazy_brackets(value: str) -> int:
    r"""`len(re.findall(r"\[.*?\]", value))` without rescanning a line from every unmatched `[`."""
    count = pos = 0
    line_end = -1
    while True:
        i = value.find("[", pos)
        if i == -1:
            return count
        if line_end < i:
            line_end = value.find("\n", i)
            line_end = len(value) if line_end == -1 else line_end
        j = value.find("]", i + 1, line_end)
        if j == -1:
            pos = line_end  # no `[` later on this line has a `]` after it either
        else:
            count += 1
            pos = j + 1


def double_angle_titles(value: str) -> list[str]:
    r"""`re.findall(r"<<[^\n]+>>", value)` without the per-`<<` rescan: at most one match per line, from its first
    `<<` to its last `>>` (greedy `[^\n]+`), provided at least one character lies between them."""
    titles = []
    for line in value.split("\n"):
        i = line.find("<<")
        k = line.rfind(">>")
        if i != -1 and k >= i + 3:
            titles.append(line[i : k + 2])
    return titles


_SPECIAL_CHARACTER = re.compile(r"[^\d\w\s]")


def quoted_special_field(field: str) -> bool:
    r"""`re.match(r'".*[^\d\w\s].*"', field) is not None` without backtracking over every pair of positions.

    `.` stops at a newline, so the match lives on the field's first line: an opening `"`, then some character that
    is neither a word character nor a space before the last `"` of that line.
    """
    if not field.startswith('"'):
        return False
    end = field.find("\n", 1)
    line = field[1:] if end == -1 else field[1:end]
    close = line.rfind('"')
    return close > 0 and _SPECIAL_CHARACTER.search(line, 0, close) is not None


# -- evaluation_lib ----------------------------------------------------------------------------------------


def _loose_responses(response: str) -> list[str]:
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    return [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]


def follow_flags(
    registry: Mapping[str, type],
    response: str,
    instruction_ids: Sequence[str],
    kwargs_list: Sequence[Mapping[str, Any]],
    *,
    loose: bool,
) -> list[bool]:
    """`test_instruction_following_strict` / `_loose`: one followed-or-not flag per instruction.

    A checker that raises (e.g. `json.loads` exceeding the recursion limit on deeply nested brackets) stops upstream's
    whole evaluation, so there is no upstream verdict: `ScoringError`, never a 0.
    """
    all_responses = _loose_responses(response) if loose else [response]
    flags = []
    for instruction_id, kwargs in zip(instruction_ids, kwargs_list, strict=True):
        checkers = instances(registry, instruction_id, kwargs)
        try:
            # The loose loop stops at the first variant that passes; `any` calls `check_following` in the same order.
            votes = [any(r.strip() and checker.check_following(r) for r in all_responses) for checker in checkers]
        except (Misconfigured, ScoringError):
            raise
        except Exception as exc:
            raise ScoringError(f"upstream checker {instruction_id} raised {type(exc).__name__} on this response: {exc}"[:500]) from exc
        flags.append(2 * sum(votes) > len(votes))
    return flags


def clean_kwargs(raw_kwargs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Upstream's kwargs from a Hugging Face row: drop the `None` fields of the struct (IFBench's
    `{key: value for key, value in kwargs.items() if value is not None}`). Values keep their type: IFBench's own
    `IFBench_test.jsonl` passes `N=5.0`, so a float stays a float."""
    return {str(key): val for key, val in (raw_kwargs or {}).items() if val is not None}


def response_text(output: Any) -> str:
    """The generated text of a `GENERATE` output; a missing output scores like upstream's missing response (all False)."""
    if output is None:
        return ""
    if isinstance(output, Mapping):
        value = output.get("text", output.get("output"))
        return "" if value is None else str(value)
    return str(output)


def grade(registry: Mapping[str, type], output: Any, answer: Mapping[str, Any]) -> dict[str, float]:
    """Strict and loose verdicts of one response, at prompt level and as the followed fraction of its instructions."""
    instruction_ids = list(answer.get("instruction_id_list") or ())
    kwargs_list = [dict(kw) for kw in answer.get("kwargs") or ()]
    if not instruction_ids or len(instruction_ids) != len(kwargs_list):
        raise ScoringError("key holds no instruction list matching its kwargs")
    text = response_text(output)
    strict = follow_flags(registry, text, instruction_ids, kwargs_list, loose=False)
    loose = follow_flags(registry, text, instruction_ids, kwargs_list, loose=True)
    n = len(instruction_ids)
    return {
        "prompt_strict": float(all(strict)),
        "instruction_acc": sum(strict) / n,
        "prompt_loose": float(all(loose)),
        "instruction_loose": sum(loose) / n,
    }


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`print_report` of the strict and the loose results file: prompt-level and (micro) instruction-level accuracy."""
    if not cases:
        return {}
    prompts = {"strict": 0.0, "loose": 0.0}
    followed = {"strict": 0, "loose": 0}
    total = 0
    for case in cases:
        metrics = records[case.id].metrics
        n = len(answers[case.id]["instruction_id_list"])
        total += n
        prompts["strict"] += metrics["prompt_strict"]
        prompts["loose"] += metrics["prompt_loose"]
        followed["strict"] += round(metrics["instruction_acc"] * n)
        followed["loose"] += round(metrics["instruction_loose"] * n)
    return {
        "prompt_level_strict": prompts["strict"] / len(cases),
        "instruction_level_strict": followed["strict"] / total,
        "prompt_level_loose": prompts["loose"] / len(cases),
        "instruction_level_loose": followed["loose"] / total,
    }


def validate_kwargs(registry: Mapping[str, type], instruction_ids: Sequence[str], kwargs_list: Sequence[Mapping[str, Any]]) -> None:
    """Ingest-time check that upstream can build every instruction of a row (unknown id or unusable kwargs raise)."""
    unknown = [iid for iid in instruction_ids if iid not in registry]
    if unknown:
        raise ValueError(f"unsupported instruction_id(s): {unknown}")
    for instruction_id, kwargs in zip(instruction_ids, kwargs_list, strict=True):
        instances(registry, instruction_id, kwargs)


def read_upstream_responses(path: Path) -> dict[str, str]:
    """Upstream's `read_prompt_to_response_dict` (IFBench variant: a stripped prompt also finds its response)."""
    responses: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            example = json.loads(line)
            responses[example["prompt"]] = example["response"]
            stripped = example["prompt"].strip()
            if stripped != example["prompt"]:
                responses[stripped] = example["response"]
    return responses


def upstream_response(responses: Mapping[str, str], prompt: str) -> str | None:
    """Upstream's `get_response_for_prompt`: the exact prompt, else the stripped prompt."""
    if prompt in responses:
        return responses[prompt]
    return responses.get(prompt.strip())


__all__ = [
    "LANGDETECT_SEEDS",
    "NLTK_DATA_COMMIT",
    "PERCEPTRON_TAGGER_ENG",
    "PUNKT_TAB",
    "STOPWORDS",
    "Library",
    "UpstreamRandom",
    "check_ready",
    "clean_kwargs",
    "detected_as",
    "follow_flags",
    "grade",
    "grading_revision",
    "instances",
    "read_upstream_responses",
    "response_text",
    "summary",
    "upstream_response",
    "validate_kwargs",
]
