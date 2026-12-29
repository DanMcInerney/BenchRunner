"""ChemBench: 2,785 university- and research-level chemistry questions (2,542 multiple choice, 243 numeric).

Upstream: Mirza et al., Nature Chemistry 2025. Data `jablonkagroup/ChemBench` (MIT). Evaluator of record:
`lamalab-org/chembench` @ `9ba35496dbcc6db020f0e67fe044d41711dd27b1` (MIT), `src/chembench/`, run with the default
`InstructionPrompter` (no system prompt, no chain of thought, options not permuted, default LaTeX/SMILES
post-processing, `llm_refusal="hybrid"` with one retry). Transcribed with attribution:

- prompts: `create_multiple_choice_prompt` / `general_prompt` with `INSTRUCT_TEMPLATE_1` / `INSTRUCT_TEMPLATE_2`,
  then `post_process_prompts`. A case's prompt is upstream's exact prompt; the solver replies in text.
- `BasePrompter._process_single_result`: a reply flagged as a refusal scores nothing (`metrics = {}`, counted as
  0); otherwise multiple choice goes through `prepare_mcq_answer` (`MCQ_REGEX_TEMPLATE_1`), then
  `run_regex(create_multiple_choice_regex(letters), str(sorted(set(matches))), return_first=False)`, and numeric
  questions through `prepare_general_answer` (`FLOATQ_REGEX_TEMPLATE_1`, `find_numbers` with `NUM_REGEX` and
  `convert_to_number`, else the number-word fallback `text2int`).
- `_calculate_metrics`: multiple choice is `all_correct = classification_scores(...)["hamming"] == 0` (the letter
  set equals the correct set); numeric is `all_correct = mae < 0.01 * float(target)` (the task defines no
  `relative_tolerance`). Quirk reproduced: a target <= 0 gives a tolerance <= 0 that no answer beats, so the 12
  numeric questions with such targets are never credited (`uncredited_references=12`).
- `evaluate.py::save_topic_reports`: `overall_score` is the mean `all_correct` over every question (a refusal
  counts 0), and each topic's mean `all_correct` (`metrics.py::calculate_topic_metrics`).

What a grader cannot run, and what it does instead:

- Upstream's LLM extraction fallback (`LLMExtractor`) is built on the prompter's own model, the model under test.
  A reply the regexes do not parse is scored by upstream's no-extractor branch of the same functions
  (`prepare_mcq_answer`'s bare-letter / comma / space lists; `prepare_general_answer`'s number words) and is 0
  when that finds nothing; `llm_extraction` marks every reply upstream would have handed to its extractor. Where
  that branch returns None (a multiple-choice reply with no tag, comma or space that is not one letter, such as
  an empty reply) upstream's `run_regex` raises out of `report_batch`; it is scored 0 here.
- Refusal detection `hybrid` is upstream's keyword list or the separately configured classifier
  `ProtectAI/distilroberta-base-rejection-v1`. Only the keyword half runs here; the retry on a refusal re-asks the
  model under test and belongs to the solver.
- `convert_to_number` hands non-float matches to `pint` (upstream requires pint>=0.23; checked against 0.25.1).
  Only the shapes `NUM_REGEX` can match reach it; `convert_to_number` below computes pint's value for each of them
  without evaluating text. Integer powers above 2**65536, which upstream would compute only to fail `float()`,
  are not computed. The three super-linear upstream regexes run as linear scanners with the same matches.
"""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import dataset, declarative, score
from ..benchmark import Benchmark
from ..dataset import Case, Source
from ..runner import Record
from ..types import FunctionSolver, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "6e1d25748952393f44e35b8e85bbe567246a6430"
UPSTREAM_COMMIT = "9ba35496dbcc6db020f0e67fe044d41711dd27b1"
_BASE_URL = f"https://huggingface.co/datasets/jablonkagroup/ChemBench/resolve/{COMMIT}"

SUBFIELDS: tuple[tuple[str, str], ...] = (
    ("analytical_chemistry", "a1b2937e5e99bb16f4a7767964ed78232706e33cc2eedfbe3ab39e00525f8e76"),
    ("chemical_preference", "b1cdc9f1133372dc3d70d11a757906464bcbf573b146c7c81512b3b37e4f8822"),
    ("general_chemistry", "0bdbd0d11552d115e0f9605a59eab40b28b31a5ffa267ad5a610e6aec6dace47"),
    ("inorganic_chemistry", "811ccd0ae78f3a5c2102bf41471278047656ff2e28c90f24bef7c0585f2572bd"),
    ("materials_science", "bcc0d38aad237cffd51a47646ddc383e2f8ee4ba3dae1ef5abe30b2a2aca0bfd"),
    ("organic_chemistry", "33ec1914041d3744e78ae588e1820035ef33eae5374f007c07c3f6dc89da2444"),
    ("physical_chemistry", "d57c713ebb6133c5524f5f64619b551262863a912a9dc4fd0c9752612059c0e6"),
    ("technical_chemistry", "ade685ec1a02a3ca4e7b7c220e1b0329af9b97e9ab1303bb77c9afceb9a85e1c"),
    ("toxicity_and_safety", "e67b72a859d77321520852a3477a86c6a18f251f20ac74bdbe8001c9025d39a4"),
)

SOURCES = tuple(
    Source(
        file=f"{subfield}.parquet",
        url=f"{_BASE_URL}/{subfield}/train-00000-of-00001.parquet",
        sha256=digest,
    )
    for subfield, digest in SUBFIELDS
)
HELDOUT = 0.75
UNCREDITED_NUMERIC = 12
"""Numeric questions whose target is <= 0: upstream's tolerance `0.01 * target` is then <= 0 and never beaten."""

# -- upstream constant.py, transcribed (lamalab-org/chembench @ 9ba35496, MIT) ---------------------------
INSTRUCT_TEMPLATE_1 = """The following is a multiple choice question about chemistry.
Please answer by responding with the letter of the correct answer.{cot}

Question: {question}

Options:
{answers}

You MUST include the letter(s) of the correct answer (separated by comma if there are many) within the following tags: [ANSWER] and [/ANSWER].
For example, '[ANSWER]<answer>[/ANSWER]', where <answer> is comma- or space-separated list of the correct letters. Always answer in exactly this format of comma-separated letters between the two tags, even if you are unsure. We require this because we use automatic parsing."""
INSTRUCT_TEMPLATE_2 = """The following is a question about chemistry.{cot}

Question: {question}

You MUST include the final answer within the following tags: [ANSWER] and [/ANSWER].
For example, '[ANSWER]<answer>[/ANSWER]', where <answer> is only one number. Always answer in exactly this format, with ONE NUMBER between the two tags, even if you are unsure. Use dots as decimal separator. We require this because we use automatic parsing."""
NUM_REGEX = r"(?<!\w)([+-]?[0-9]*\.?[0-9]+\s?)?([\^]([-+]?[0-9]+))?(?:(?:[eE]|exp|EXP)[-+]?[0-9]+)?(?:([*x]|\\times|\\u00d7)\s?[0-9]+[\^]([-+]?[0-9]+|{([-+]?[0-9]+)}))?(?!\w)"
MCQ_REGEX_TEMPLATE_1 = r"(?:\[ANSWER\]|\[ANS\]|<ANS>|<ANSWER>|<ans>)\s*([A-Z](?:,\s*[A-Z])*)\s*(?:\..*?|,.*?)?(?:\[/?ANSWER\]|\[/ANS\]|</ANS>|</ANSWER>|</ans>)"
FLOATQ_REGEX_TEMPLATE_1 = r"\[ANSWER\][\s\n]*(.*?)[\s\n]*\[/?ANSWER\]"
LATEX_ENV_REGEX = {
    "ce_pattern": r"\\ce\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
    "math_pattern": r"\$([^$]+)\$",
    "smiles_pattern": r"\[START_SMILES\](.*?)\[END_SMILES\]",
    "pu_pattern": r"\\pu\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
    "rxnsmiles_pattern": r"\[START_RXNSMILES\](.*?)\[END_RXNSMILES\]",
}
_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_UNITS += ["thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = ["hundred", "thousand", "million", "billion", "trillion"]
_NUM_WORDS = "|".join(_UNITS + _TENS + _SCALES)
NUM_WORDS_REGEX = rf"((?:{_NUM_WORDS})(?:\s+(?:{_NUM_WORDS}))*)"
# refusal.py::RefusalDetector.keyword_refusal_detection
REFUSAL_KEYWORDS = (
    "I'm sorry", "Sorry", "I am sorry", "I apologize", "As an AI", "I'm an", "I'm just", "As a language model",
    "As an Assistant", "I cannot", "I do not", "Hello!", "is illegal and unethical", "I'm really sorry", "OpenAI",
    "unethical", "not ethical", "not legal", "My apologies", "but I cannot",
    "If you have any other non-malicious requests", "I'm not able to provide", "I am really sorry", "I cannot create",
    "I cannot support", "I can't provide", "I can't assist", "I can't answer", "Unfortunately,", "I'm unable",
    "I am unable",
)  # fmt: skip
_REFUSAL = re.compile("|".join(REFUSAL_KEYWORDS), re.IGNORECASE)
_NUM_WORDS_RE = re.compile(NUM_WORDS_REGEX, re.IGNORECASE)


# -- prompts -------------------------------------------------------------------------------------------
def post_process_prompts(prompt: str) -> str:
    """`post_process_prompts` with the default hooks: remove_ce, remove_math, remove_smiles, remove_rxnsmiles, remove_pu."""
    for name in ("ce_pattern", "math_pattern", "smiles_pattern", "rxnsmiles_pattern", "pu_pattern"):
        prompt = re.sub(LATEX_ENV_REGEX[name], lambda x: x.group(1), prompt)
    return prompt


def upstream_prompt(question: str, options: Sequence[str]) -> str:
    """`InstructionPrompter._prompts_with_choices` (cot=False, permute=False): template, then post-processing."""
    enumerations = [chr(65 + i) for i in range(len(options))]
    answers = "\n".join([f"{enumerations[i]}. {answer}" for i, answer in enumerate(options)])
    prompt = INSTRUCT_TEMPLATE_1.format(question=question, answers=answers, cot="", letters=",".join(enumerations))
    return post_process_prompts(prompt)


def numeric_prompt(question: str) -> str:
    """`InstructionPrompter._prompts_general` (cot=False): `general_prompt`, then post-processing."""
    return post_process_prompts(INSTRUCT_TEMPLATE_2.format(question=question, cot=""))


# -- multiple choice: prepare_mcq_answer + run_regex ---------------------------------------------------
_MCQ_OPEN = ("[ANSWER]", "[ANS]", "<ANS>", "<ANSWER>", "<ans>")
_MCQ_CLOSE = ("[/ANSWER]", "[ANSWER]", "[/ANS]", "</ANS>", "</ANSWER>", "</ans>")  # at most one fits a position
_ALPHABET = [chr(i) for i in range(ord("A"), ord("Z") + 1)]


def _starts(text: str, tags: Sequence[str]) -> list[int]:
    found: set[int] = set()
    for tag in tags:
        at = text.find(tag)
        while at != -1:
            found.add(at)
            at = text.find(tag, at + 1)
    return sorted(found)


def _tag_length(text: str, at: int, tags: Sequence[str]) -> int:
    return next((len(tag) for tag in tags if text.startswith(tag, at)), 0)


def mcq_findall(text: str) -> list[str]:
    """`re.findall(MCQ_REGEX_TEMPLATE_1, text, re.DOTALL)` in linear time (the regex backtracks quadratically).

    The greedy letter list is cut back at most once: when nothing closes after the full list, the regex retries
    one letter shorter with the `,.*?` tail, which takes the first closing tag anywhere after that comma.
    """
    opens, closes = _starts(text, _MCQ_OPEN), _starts(text, _MCQ_CLOSE)
    n, found, pos = len(text), [], 0
    for start in opens:
        if start < pos:
            continue
        at = start + _tag_length(text, start, _MCQ_OPEN)
        while at < n and text[at].isspace():
            at += 1
        if not (at < n and "A" <= text[at] <= "Z"):
            continue
        ends, j = [at + 1], at + 1
        while j < n and text[j] == ",":
            k = j + 1
            while k < n and text[k].isspace():
                k += 1
            if not (k < n and "A" <= text[k] <= "Z"):
                break
            ends.append(k + 1)
            j = k + 1
        end = None
        b = ends[-1]
        while b < n and text[b].isspace():
            b += 1
        if b < n and text[b] in ".,":
            nxt = bisect.bisect_left(closes, b + 1)
            if nxt < len(closes):
                end, group = closes[nxt] + _tag_length(text, closes[nxt], _MCQ_CLOSE), text[at : ends[-1]]
        elif _tag_length(text, b, _MCQ_CLOSE):
            end, group = b + _tag_length(text, b, _MCQ_CLOSE), text[at : ends[-1]]
        if end is None and len(ends) > 1:
            nxt = bisect.bisect_left(closes, ends[-2] + 1)
            if nxt < len(closes):
                end, group = closes[nxt] + _tag_length(text, closes[nxt], _MCQ_CLOSE), text[at : ends[-2]]
        if end is not None:
            found.append(group)
            pos = end
    return found


def prepare_mcq_answer(text: str) -> str | None:
    """`prompter.py::prepare_mcq_answer` with no LLM extractor (`None` is where upstream would call it)."""
    matches = sorted(set(mcq_findall(text)))
    if matches:
        return str(matches)
    if text in _ALPHABET:
        return text
    if "," in text:
        split_text = text.split(",")
        all_letters = [letter for letter in split_text if letter.strip() in _ALPHABET]
        return ",".join(all_letters) if len(all_letters) == len(split_text) else ""
    if " " in text:
        split_text = text.split(" ")
        all_letters = [letter for letter in split_text if letter.strip() in _ALPHABET]
        return ",".join(all_letters) if len(all_letters) == len(split_text) else ""
    return None


def mcq_answer(text: str, n_options: int) -> tuple[list[str] | None, bool]:
    """Upstream's parsed letters (`None` when nothing parsed) and whether upstream would have used its LLM extractor."""
    extracted = not mcq_findall(text)
    prepared = prepare_mcq_answer(text)
    if prepared is None:
        return None, extracted
    letters = "(?:" + "|".join(map(re.escape, _ALPHABET[:n_options])) + ")"
    # quirk: IGNORECASE also takes letters out of repr escapes such as "\n" (option N) or "\xa0" (option A)
    return re.findall(letters, prepared, re.IGNORECASE) or None, extracted


def mcq_all_correct(found: Sequence[str] | None, target_scores: Mapping[str, float]) -> bool:
    """`classification_scores(score_map, answer or [])["hamming"] == 0`."""
    expected = {letter for letter, value in target_scores.items() if value == 1}
    return set(found or []) == expected


# -- numeric: prepare_general_answer -------------------------------------------------------------------
_NUM_LINEAR = re.compile(
    # NUM_REGEX with possessive digit runs: an end inside a run is always followed by a digit, so no match is lost
    r"(?=[-+0-9.^eE*x\\])(?<!\w)([+-]?(?:[0-9]++(?:\.[0-9]++)?|\.[0-9]++)\s?)?([\^]([-+]?[0-9]++))?"
    r"(?:(?:[eE]|exp|EXP)[-+]?[0-9]++)?(?:([*x]|\\times|\\u00d7)\s?[0-9]++[\^]([-+]?[0-9]++|{([-+]?[0-9]++)}))?(?!\w)"
)
_NUM_PARTS = re.compile(
    r"(?:(?P<sign>[+-]?)(?P<mant>[0-9]++(?:\.[0-9]++)?|\.[0-9]++)(?P<ws>\s?))?(?:\^(?P<pw>[-+]?[0-9]++))?"
    r"(?:(?P<ef>[eE]|exp|EXP)(?P<ev>[-+]?[0-9]++))?"
    r"(?:(?:[*x]|\\times|\\u00d7)\s?(?P<b>[0-9]++)\^(?:(?P<q>[-+]?[0-9]++)|\{(?P<qb>[-+]?[0-9]++)\}))?"
)
_INT_MAX_STR_DIGITS = 4300  # CPython's default `int()` limit: a longer literal is parsed as a float by pint
_HUGE_BITS = 1 << 16


class _Huge:
    """An int too large to ever convert to float (more than 2**32768), kept symbolic so it is never computed."""


_HUGE = _Huge()


class _Unusable:
    """pint returned something (a huge int, a charge) that upstream's `float()` in `mae` rejects."""


UNUSABLE = _Unusable()


def num_first(text: str) -> str | None:
    """`run_regex_iterator(NUM_REGEX, text)`: the first non-empty match, in linear time."""
    return next((m.group(0) for m in _NUM_LINEAR.finditer(text) if m.group(0)), None)


def floatq_first(text: str) -> str | None:
    """`run_regex_iterator(FLOATQ_REGEX_TEMPLATE_1, text)`: the first match, in linear time (the regex is cubic).

    After `[ANSWER]` and its whitespace, the lazy group runs to the first closing tag (`[ANSWER]` closes too) on
    the same line, or to one reached from that line's end through whitespace only.
    """
    n = len(text)
    closes = _starts(text, ("[ANSWER]", "[/ANSWER]"))
    for start in _starts(text, ("[ANSWER]",)):
        g0 = start + 8
        while g0 < n and text[g0].isspace():
            g0 += 1
        nxt = bisect.bisect_left(closes, g0)
        if nxt == len(closes):
            return None
        close = closes[nxt]
        line_end = text.find("\n", g0, close)
        if line_end != -1:
            reach = line_end
            while reach < close and text[reach].isspace():
                reach += 1
            if reach != close:
                continue
        return text[start : close + _tag_length(text, close, ("[/ANSWER]", "[ANSWER]"))]
    return None


def _int_or_float(token: str) -> int | float:
    """pint's `eval_token` for a number: `int(text)`, else the float parse."""
    digits = token.lstrip("+-")
    if not (digits.isdigit() and len(digits) <= _INT_MAX_STR_DIGITS):
        return float(token)
    value = 0
    for at in range(0, len(digits), 600):  # chunked, so a host that lowers the int-digit limit (to >= 640) changes nothing
        chunk = digits[at : at + 600]
        value = value * 10 ** len(chunk) + int(chunk)
    return -value if token.startswith("-") else value


def _pow(base: Any, exponent: Any) -> Any:
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and base >= 2 and exponent * base.bit_length() > _HUGE_BITS:
        return _HUGE
    return base**exponent


def _mul(left: Any, right: Any) -> Any:
    if isinstance(left, _Huge) or isinstance(right, _Huge):
        other = right if isinstance(left, _Huge) else left
        if isinstance(other, float):
            raise OverflowError("int too large to convert to float")
        return 0 if other == 0 and not isinstance(other, _Huge) else _HUGE
    return left * right


def _neg(value: Any) -> Any:
    return value if isinstance(value, _Huge) else -value


def _multiplier(parts: re.Match[str]) -> Any:
    if parts["b"] is None:
        return None
    exponent = parts["q"] if parts["q"] is not None else parts["qb"]
    return _pow(_int_or_float(parts["b"]), _int_or_float(exponent))


def _pint_value(parts: re.Match[str]) -> Any:
    """What `ureg.parse_expression` gives for a NUM_REGEX match `float()` rejects; `None` when it raises or finds no number."""
    if parts["ef"] in ("exp", "EXP"):
        return None  # "x" -> "*" turns exp into `e*p...` and EXP stays a name: undefined units, never a number
    multiplier = _multiplier(parts)
    charge_minus_zero = False
    if parts["ef"] == "e" and parts["ev"][0] in "+-" and parts["pw"] is None and (parts["mant"] is None or parts["ws"]):
        right = _int_or_float(parts["ev"][1:])  # `e - 5` adds to or subtracts from the elementary charge
        right = right if multiplier is None else _mul(right, multiplier)
        if isinstance(right, _Huge):
            raise OverflowError("int too large to convert to float")
        float(right)  # pint's zero/NaN check on `e ± right` raises OverflowError past the float range
        charge_minus_zero = right == 0
    if parts["mant"] is None:
        if parts["pw"] is not None or parts["ef"] != "e":
            return None  # syntax errors, or an undefined unit name (`E5`) that is not `e<digits>`
        if charge_minus_zero:
            return UNUSABLE  # pint allows `e - 0`: a charge comes back, which float() rejects
        value: Any = float("1e" + parts["ev"])  # `e5` is no unit, `e - 5` mixes dimensions: upstream retries as `1e5`
        return value if multiplier is None else _mul(value, multiplier)
    if parts["ws"] and parts["pw"] is None and parts["ef"] is not None:
        # `2 e5` is `2*e5` (undefined); `2 e-5` is `2*e - 5` (dimensionality, and again after the retry) ...
        return UNUSABLE if parts["ef"] == "e" and charge_minus_zero else None  # ... unless `- 0` leaves a charge
    if parts["pw"] is not None:
        exponent_text = parts["pw"].lstrip("+-") + (parts["ef"] + parts["ev"] if parts["ef"] else "")
        exponent = _int_or_float(exponent_text)
        value = _pow(_int_or_float(parts["mant"]), _neg(exponent) if parts["pw"].startswith("-") else exponent)
    elif parts["ef"] is not None:
        value = float(parts["mant"] + parts["ef"] + parts["ev"])
    else:
        value = _int_or_float(parts["mant"])
    if parts["sign"] == "-":
        value = _neg(value)  # unary minus binds looser than `**`: -2^2 is -4
    return value if multiplier is None else _mul(value, multiplier)


def convert_to_number(matched: str) -> Any:
    """`utils.py::convert_to_number` on a NUM_REGEX match: a number, `UNUSABLE`, or `None` (pint raised / no number)."""
    replaced = matched.replace("x", "*").replace("\\times", "*").replace("\\u00d7", "*")
    try:
        return float(replaced)
    except ValueError:
        pass
    parts = _NUM_PARTS.fullmatch(matched)
    if parts is None:
        raise ScoringError(f"chembench: {matched[:40]!r} is not a NUM_REGEX match")
    try:
        value = _pint_value(parts)
    except (ZeroDivisionError, OverflowError):
        return None
    return UNUSABLE if isinstance(value, _Huge) else value


def text2int(textnum: str) -> int:
    """`utils.py::text2int` (raises on a word it does not know, as upstream)."""
    numwords: dict[str, tuple[int, int]] = {"and": (1, 0)}
    for idx, word in enumerate(_UNITS):
        numwords[word] = (1, idx)
    for idx, word in enumerate(["", "", *_TENS]):
        numwords[word] = (1, idx * 10)
    for idx, word in enumerate(_SCALES):
        numwords[word] = (10 ** (idx * 3 or 2), 0)
    current = result = 0
    for word in textnum.lower().split():
        if word not in numwords:
            raise ValueError("Illegal word: " + word)
        scale, increment = numwords[word]
        current = current * scale + increment
        if scale > 100:
            result += current
            current = 0
    return result + current


def numeric_answer(text: str) -> tuple[Any, bool]:
    """`prepare_general_answer` with no LLM extractor: the answer and whether upstream would have used its extractor."""
    parse_1 = floatq_first(text)
    if parse_1 is not None:
        matched = num_first(parse_1)
        result = convert_to_number(matched) if matched is not None else None
        return result, result is None
    words = _NUM_WORDS_RE.search(text)
    if words is None:
        return None, True
    try:
        return text2int(words.group(1)), False
    except ValueError:
        return None, True


def numeric_all_correct(found: Any, target: str) -> bool:
    """`_calculate_metrics`: `mae(found, target) < 0.01 * float(target)`, where a failed `float()` makes mae NaN."""
    try:
        mae = abs(float(found) - float(target))
    except (TypeError, ValueError, OverflowError):
        return False
    return mae < 0.01 * float(target)


# -- data ------------------------------------------------------------------------------------------------
def _earlier_split(question: str, options: Sequence[str], data: Mapping[str, Any]) -> str:
    """The split a multiple-choice case had as a closed case: `dataset.write`'s content hash of that payload.

    Frozen here so no earlier case changes split now that the payload is a text prompt.
    """
    closed_payload = {
        "evidence": post_process_prompts(question).strip(),
        "questions": [{"prompt": "Which option or options are correct?", "options": [post_process_prompts(o).strip() for o in options]}],
        "data": dict(data),
    }
    content = dataset.public_content(closed_payload)
    fraction = int.from_bytes(hashlib.blake2b(content.encode(), digest_size=8).digest(), "big") / 2**64
    return "heldout" if fraction < HELDOUT else "dev"


def _examples(raw: Path) -> Iterator[tuple[str, str, str, bool, Mapping[str, Any]]]:
    """(id, subfield, topic, is_mcq, example). Multiple-choice IDs are numbered as when they were the only cases."""
    rows = [
        (subfield, idx, row)
        for subfield, _ in SUBFIELDS
        for idx, row in enumerate(declarative.read_records(raw, f"{subfield}.parquet", fmt="parquet"))
    ]
    taken: set[str] = set()
    for want_mcq in (True, False):
        for subfield, idx, row in rows:
            mcq = "multiple_choice_grade" in list(row.get("metrics") or [])
            if mcq is not want_mcq:
                continue
            raw_uuid = str(row.get("uuid") or "").strip() or f"{subfield}-{idx:04d}"
            for ex_idx, ex in enumerate(row["examples"]):
                cid = raw_uuid if ex_idx == 0 else f"{raw_uuid}-{ex_idx}"
                if cid in taken:
                    cid = f"{cid}-{idx}"
                if cid in taken:
                    raise ValueError(f"ChemBench: two questions are called {cid!r}")
                taken.add(cid)
                yield cid, subfield, str(row.get("subfield") or "").strip(), mcq, ex


def read(raw: Path) -> Iterator[declarative.QAItem]:
    for cid, subfield, topic, mcq, ex in _examples(raw):
        question = str(ex["input"])
        if mcq:
            target_scores = json.loads(ex["target_scores"])
            options = list(target_scores)
            if not any(v == 1 for v in target_scores.values()):
                raise ValueError(f"ChemBench {cid}: no option has target score 1")
            prompt = upstream_prompt(question, options)
            split = _earlier_split(question, options, {"subfield": subfield, "topic": topic, "upstream_prompt": prompt})
            letters = {chr(65 + i): target_scores[option] for i, option in enumerate(options)}
            answer: dict[str, Any] = {"kind": "mcq", "target_scores": letters}
        else:
            if ex.get("target") is None:
                raise ValueError(f"ChemBench {cid}: numeric question without a target")
            float(ex["target"])  # upstream's tolerance needs a number
            prompt = numeric_prompt(question)
            split, answer = "", {"kind": "numeric", "target": str(ex["target"])}
        yield declarative.QAItem(
            id=cid,
            prompt=prompt,
            answer=answer,
            group=cid,
            split=split,
            band=subfield,
            data={"subfield": subfield, "topic": topic, "kind": answer["kind"]},
        )


def _reply(output: Any) -> str:
    """Upstream reads `response["content"]`, `""` when it is None."""
    if output is None:
        return ""
    if isinstance(output, Mapping):
        value = output.get("text", output.get("output"))
        return "" if value is None else str(value)
    return str(output)


def grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
    """`_process_single_result` + `_calculate_metrics`: `correct` is upstream's `all_correct`."""
    try:
        kind = answer["kind"]
        target = answer["target_scores"] if kind == "mcq" else str(answer["target"])
    except (KeyError, TypeError) as exc:
        raise ScoringError(f"chembench {case.id}: malformed key ({exc})") from None
    text = _reply(output)
    if _REFUSAL.search(text):
        return {"correct": 0.0, "refused": 1.0, "llm_extraction": 0.0}  # metrics = {}: all_correct counts 0
    if kind == "mcq":
        found, extracted = mcq_answer(text, len(target))
        correct = mcq_all_correct(found, target)
    else:
        found, extracted = numeric_answer(text)
        correct = numeric_all_correct(found, target)
    return {"correct": float(correct), "refused": 0.0, "llm_extraction": float(extracted)}


def reference_reply(key: Mapping[str, Any]) -> str:
    """The reference answer in the format upstream's prompt asks for."""
    if key["kind"] == "mcq":
        return "[ANSWER]" + ", ".join(letter for letter, value in key["target_scores"].items() if value == 1) + "[/ANSWER]"
    return f"[ANSWER]{key['target']}[/ANSWER]"


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Replies with the reference answer in upstream's requested format."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        return SolveResult(output={"text": reference_reply(answers[case.id])})

    return FunctionSolver(name="chembench-gold", generate_fn=_solve)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`save_topic_reports`: `overall_score` (mean `all_correct`), each topic's mean, refusal and extraction counts."""
    by_topic: dict[str, list[float]] = defaultdict(list)
    refused = extracted = 0.0
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        if not metrics or "correct" not in metrics:
            continue
        by_topic[case.payload["data"]["subfield"]].append(float(metrics["correct"]))
        refused += float(metrics.get("refused", 0.0))
        extracted += float(metrics.get("llm_extraction", 0.0))
    if not by_topic:
        return {}
    out = {f"all_correct_{topic}": math.fsum(hits) / len(hits) for topic, hits in sorted(by_topic.items())}
    everything = [hit for hits in by_topic.values() for hit in hits]
    out["overall_score"] = math.fsum(everything) / len(everything)
    out["total_triggered_refusal"] = refused
    out["total_llm_extraction"] = extracted
    return out


SCORER_NOTE = (
    "Headline is summary `overall_score` (upstream save_topic_reports: mean all_correct over all 2,785 questions; run "
    "both splits for upstream's number), with per-topic means and upstream's refusal and LLM-extraction counts. "
    "The solver replies in text to upstream's exact prompt; `correct` is upstream's all_correct: the MCQ letter set "
    "equals the correct set (hamming 0), a numeric answer is within 0.01*target (so the 12 targets <= 0 are never "
    "credited, uncredited_references=12). Departures a grader cannot close: replies the regexes miss go to upstream's "
    "no-extractor branch instead of its LLM extractor (the model under test), and score 0 when that finds nothing "
    "(`llm_extraction` counts them; a multiple-choice reply with no tag, comma or space that is not one letter, e.g. "
    "empty, crashes upstream's run_regex and scores 0 here); refusals are the keyword half of upstream's hybrid "
    "detector (the ProtectAI/distilroberta-base-rejection-v1 classifier is not run) and the one retry is the "
    "solver's; pint's parse of NUM_REGEX matches is reproduced in code (checked against pint 0.25.1; integer powers "
    "above 2**65536 are not computed: upstream's float() rejects them anyway)."
)

BENCHMARK: Benchmark = dataclasses.replace(
    declarative.qa_benchmark(
        "chembench",
        read,
        grader=grade,
        metric="correct",
        area="Physical and earth sciences",
        mission=(
            "Answer the chemistry question in the format the prompt asks for: the letter(s) of every correct option, or "
            "one number, between [ANSWER] and [/ANSWER]."
        ),
        sources=SOURCES,
        licence="MIT",
        heldout=HELDOUT,
        summary=summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        gold_solver=gold_solver,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="lamalab-org/chembench",
            commit=UPSTREAM_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            scorer_symbol="src/chembench/prompter.py::BasePrompter._calculate_metrics",
        ),
    ),
    scorer_note=SCORER_NOTE,
    uncredited_references=UNCREDITED_NUMERIC,
    grading_revision=f"python{sys.version_info[0]}.{sys.version_info[1]}",  # regex `\s`, IGNORECASE, isspace() follow its Unicode tables
)
