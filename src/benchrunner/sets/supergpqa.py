"""SuperGPQA: 26,529 graduate-level 4-to-10-option questions across 285 academic subfields.

Upstream: M-A-P / ByteDance 2025, `SuperGPQA/SuperGPQA` @ `e31e8bf3e7089aef808be5ddecafd4538dee6e41` (ODC-BY data;
its `data/SuperGPQA-all.jsonl` is byte-identical to the Hugging Face `m-a-p/SuperGPQA` file read here). Evaluator of
record: `eval/eval.py::process_single_file` in `zero-shot` mode (the chat-model setting): `extract_option_labels`
(three letter patterns, case-insensitive, on the last line and then on the whole reply; letters A-J whatever the
option count), falling back to `extract_option_content` (an option's exact text), and `predict == answer_letter`.
The README reports Overall accuracy sample-wise and as the mean over subfields, fields and disciplines, plus
Easy/Middle/Hard sample-wise accuracy (`calculate_total_row`). Code transcribed with attribution.

How the upstream decision rule maps onto a closed case:

- Every question (upstream evaluates all of SuperGPQA-all); options keep upstream's order, option `i` is
  `"ABCDEFGHIJ"[i]`. `data.upstream_prompt` is upstream's zero-shot prompt (`infer/data_loader.py::load_data`).
- `upstream_choice(text, options)` applies upstream's extraction: one-hot on the extracted letter; `None` (decline)
  for upstream's miss, a lowercase letter, or a letter past the last option, which upstream all score wrong.
- Headline: upstream's Overall (sample) accuracy, `summary["overall_sample"]`, the plain mean of `correct`.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "4430d4458112c7d4497fdcf94d7cc223313d6acf"
UPSTREAM_COMMIT = "e31e8bf3e7089aef808be5ddecafd4538dee6e41"
SOURCES = (
    Source(
        file="SuperGPQA-all.jsonl",
        url=f"https://huggingface.co/datasets/m-a-p/SuperGPQA/resolve/{COMMIT}/SuperGPQA-all.jsonl",
        sha256="28b998e70205ee95e540317b5adc06a06552a3961fb50b153df126b833f7a910",
    ),
)

# -- upstream config/prompt/zero-shot.yaml, infer/data_loader.py and eval/eval.py (SuperGPQA/SuperGPQA @ e31e8bf) --
ZERO_SHOT_TEMPLATE = (
    "Answer the following multiple choice question. There is only one correct answer. The last line of your response "
    "should be in the format 'Answer: $LETTER' (without quotes), where LETTER is one of A, B, C, D, E, F, G, H, I, or J."
    "\n\n{}\n"
)


def upstream_prompt(question: str, options: Sequence[str]) -> str:
    return ZERO_SHOT_TEMPLATE.format(question + "\n" + "\n".join(f"{chr(65 + i)}) {option}" for i, option in enumerate(options)))


# eval.py builds these with non-raw f-strings; the values below are those strings, character for character.
_WRAP = r"(?:[\*\$\{(\[\\(]*?(?:(?:\\boxed|\\mathbf|\\mathrm|\\text){)?)*\s*"
_CONTENT_WRAP = r"(?:[\*\$\{\(\[\\(]*?(?:(?:\\boxed|\\mathbf|\\mathrm|\\text){)?)*\s*"
_TAIL = r"(?:\\?\}?\$?\)?\]?\}?)*(?:[\s:\.\*)]|$)"
_LEADS = (r"[Tt]he\s+(?:\w+\s+)?(?:answer|option)(?:\w+\s+)?\s+is?:?\s*", r"(?i:Answer)[\*\s]*:\s*", "^[^\\w\r\n]*")
_CONTENT_LEADS = (r"[Tt]he\s+(?:\w+\s+)?(?:answer|option)(?:\w+\s+)?\s+is:?\s*", r"(?i:Answer)\s*", "^[^\\w\r\n]*")


def label_patterns(option_str: str) -> list[str]:
    return [lead + _WRAP + "([" + option_str + "])" + _TAIL for lead in _LEADS]


def content_patterns(options_alternation: str) -> list[str]:
    return [lead + _CONTENT_WRAP + "(" + options_alternation + ")" + _TAIL for lead in _CONTENT_LEADS]


# The patterns backtrack exponentially on runs of the wrapper/tail characters and quadratically on long whitespace
# runs; upstream bounds every search at 5 s (`safe_regex_search`: a timed-out search is no match). A text with such a
# run is searched in a fresh interpreter killed after the same 5 s; any other text directly (same result).
_RISKY = re.compile(r"[*$\\{}()\[\]]{8,}|\s{500,}")
REGEX_TIMEOUT_S = 5.0
_CHILD = "import json, re, sys; p, t, f = json.load(sys.stdin); json.dump(re.split(p, t, maxsplit=1, flags=f), sys.stdout)"


def _search(pattern: str, text: str, flags: int = 0) -> str | None:
    """`safe_regex_search(pattern, text, flags)`, returning the first group, or None for no match or a timeout."""
    if _RISKY.search(text) is None:
        match = re.search(pattern, text, flags)
        return match.group(1) if match else None
    try:
        child = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD],
            input=json.dumps([pattern, text, int(flags)]),
            capture_output=True,
            text=True,
            timeout=REGEX_TIMEOUT_S,
            check=True,
            env={},
        )
    except subprocess.TimeoutExpired:
        return None
    parts = json.loads(child.stdout)
    return parts[1] if len(parts) == 3 else None


def extract_option_labels(text: str, options: str = "ABCDEFGHIJ") -> str | None:
    """Upstream `extract_option_labels`."""
    text = text.rstrip()
    last_line = text.split("\n")[-1]
    option_str = "".join(chr(65 + i) for i in range(len(options))) if options else "ABCDEFGHIJ"
    patterns = label_patterns(option_str)
    for target in (last_line, text):
        for pattern in patterns:
            found = _search(pattern, target, re.IGNORECASE)
            if found is not None:
                return found
    return None


def extract_option_content(text: str, options_content: Sequence[str]) -> str | None:
    """Upstream `extract_option_content`: an option's exact text after the same cues (case-sensitive)."""
    escaped = [re.escape(option) for option in options_content]
    joined = "|".join(escaped)
    text = text.rstrip()
    last_line = text.split("\n")[-1]
    patterns = content_patterns(joined)
    for target in (last_line, text):
        for pattern in patterns:
            found = _search(pattern, target)
            if found is not None:
                if found in escaped:
                    return options_content[escaped.index(found)]
                return found
    return None


def upstream_prediction(text: str, options: Sequence[str]) -> str | None:
    """`process_single_file`, zero-shot: the label, else the matched option's letter, else None (a miss)."""
    predict = extract_option_labels(text, "ABCDEFGHIJ")
    if predict is None:
        content = extract_option_content(text, list(options))
        predict = chr(list(options).index(content) + 65) if content else None
    return predict


def upstream_choice(text: str, options: Sequence[str]) -> list[float] | None:
    """One-hot on upstream's prediction, or None when upstream scores it wrong without naming an option."""
    predict = upstream_prediction(text, options)
    letters = [chr(65 + i) for i in range(len(options))]
    if predict not in letters:
        return None
    return [float(letter == predict) for letter in letters]


# -- data ------------------------------------------------------------------------------------------------
def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    for line in (raw / "SuperGPQA-all.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        options = list(row["options"])
        answer = ord(row["answer_letter"]) - 65
        if not 0 <= answer < len(options) or options[answer] != row["answer"]:
            raise ValueError(f"SuperGPQA {row['uuid']}: answer_letter {row['answer_letter']!r} does not name the answer")
        question = row["question"]
        norm = " ".join(question.lower().split())
        yield closed.pair(
            str(row["uuid"]),
            question.strip(),
            [("Which option is the correct answer?", [option.strip() for option in options], answer)],
            group="q-" + hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest(),
            band=f"{row['discipline']}: {row['difficulty']}",
            data={
                "discipline": row["discipline"],
                "field": row["field"],
                "subfield": row["subfield"],
                "difficulty": row["difficulty"],
                "is_calculation": bool(row["is_calculation"]),
                "upstream_prompt": upstream_prompt(question, options),
            },
            fixed=True,
        )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`calculate_total_row`: sample-wise, subfield-, field- and discipline-wise Overall, and per-difficulty accuracy."""
    groups: dict[str, dict[Any, list[float]]] = {
        name: defaultdict(list) for name in ("sample", "subfield", "field", "discipline", "difficulty")
    }
    for case in cases:
        record = records.get(case.id)
        if record is None:
            continue
        data = case.payload["data"]
        acc = float(record.metrics["correct"])
        groups["sample"][None].append(acc)
        groups["subfield"][(data["discipline"], data["field"], data["subfield"])].append(acc)
        groups["field"][(data["discipline"], data["field"])].append(acc)
        groups["discipline"][data["discipline"]].append(acc)
        groups["difficulty"][data["difficulty"]].append(acc)
    if not groups["sample"]:
        return {}
    out = {}
    for level in ("sample", "subfield", "field", "discipline"):
        means = [sum(hits) / len(hits) for hits in groups[level].values()]
        out[f"overall_{level}"] = sum(means) / len(means)
    for difficulty, hits in sorted(groups["difficulty"].items()):
        out[f"{difficulty}_sample"] = sum(hits) / len(hits)
    return out


BENCHMARK = closed.benchmark(
    "supergpqa",
    read,
    area="General academic",
    mission="Select the single correct option among graduate-level academic choices.",
    sources=SOURCES,
    licence="ODC-BY",
    heldout=0.8,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="SuperGPQA/SuperGPQA",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="eval/eval.py::process_single_file",
    ),
    scorer_note=(
        "Headline is summary `overall_sample` (upstream's Overall (sample) accuracy, the plain mean of `correct`), with "
        "upstream's subfield-, field- and discipline-wise means and easy/middle/hard accuracies beside it. `correct` is "
        "upstream's zero-shot verdict (extract_option_labels, then extract_option_content, predict == answer_letter; a "
        "miss scores 0). A closed solver reproduces it with `upstream_choice` on a reply to `data.upstream_prompt` "
        "(temperature 0, 4,096 tokens). Not reproduced: upstream's 5 s per-regex timeout (a timed-out search counts as "
        "no match) and the five-shot setting for base models."
    ),
)
