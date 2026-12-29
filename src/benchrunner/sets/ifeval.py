"""IFEval: 541 verifiable instruction-following prompts, graded by upstream's 25 checkers.

Upstream of record: google-research/google-research@e6890f85757dd84e27ca6df2dd30651dafad28e0, directory
`instruction_following_eval/` (Zhou et al. 2023, Apache-2.0, Copyright The Google Research Authors). The 25
registered checker classes of `instructions.py` and `count_words` / `count_sentences` of `instructions_util.py` are
transcribed below; `_if_checkers` transcribes `evaluation_lib.py`. Only verdict-relevant code is kept: the
description text `build_description` returns, `get_instruction_args*` and the four unregistered classes are dropped.
Other edits: upstream's module-level `random` is `self._rng` (`_if_checkers.UpstreamRandom`),
`langdetect.detect(value) == lang` is `_detected_as(value, lang)` (majority over detector seeds), libraries and the
pinned nltk data load through `_if_checkers.Library`, the `logging.error` of an undetectable language is dropped, and
four regexes that backtrack quadratically on hostile output are replaced by linear scans with the same result (each
marked "Upstream:" below; `tests/test_upstream_fidelity_instruction.py` checks them against the regexes).

The headline `prompt_strict` is upstream's prompt-level strict accuracy (a plain mean over prompts); `summary`
reproduces the four numbers `print_report` prints for the strict and the loose results files. Rows come from the
Hugging Face mirror `google/IFEval`, whose kwargs equal upstream's `data/input_data.jsonl` once `None` fields are
dropped. Constraint specifications live only in `key.jsonl`. The `upstream_gpt4_responses` baseline replays the GPT-4
responses upstream publishes next to its data (`aux.jsonl`), so the passing path is exercised end to end.
"""

# Verbatim transcriptions keep upstream's control flow so they diff line by line against the pinned files.
# ruff: noqa: SIM103, SIM110, SIM210, UP033

from __future__ import annotations

import collections
import dataclasses
import functools
import json
import re
import string
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import closed, declarative, generate, score
from ..dataset import Case, Source
from ..types import ProvenanceClass, UpstreamPin
from . import _if_checkers

NAME = "ifeval"
DATASET_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
CODE_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
UPSTREAM_RESPONSES = Source(
    file="input_response_data_gpt4_20231107_145030.jsonl",
    url=f"https://raw.githubusercontent.com/google-research/google-research/{CODE_COMMIT}/instruction_following_eval/data/input_response_data_gpt4_20231107_145030.jsonl",
    sha256="0cff1d1469b774e80296bee20ca696894df35f3c6d6539f2c886d67c07599dcb",
)
NLTK_SOURCES = (_if_checkers.PUNKT_TAB,)
SOURCES = (
    Source(
        file="ifeval_input_data.jsonl",
        url=f"https://huggingface.co/datasets/google/IFEval/resolve/{DATASET_REVISION}/ifeval_input_data.jsonl",
        sha256="6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    ),
    UPSTREAM_RESPONSES,
    *NLTK_SOURCES,
)

nltk = _if_checkers.Library("nltk", benchmark=NAME, nltk_sources=NLTK_SOURCES)
langdetect = _if_checkers.Library("langdetect", benchmark=NAME)


def _detected_as(value: str, language: str) -> bool:
    return _if_checkers.detected_as(value, language, benchmark=NAME)


# -- instructions_util.py ----------------------------------------------------------------------------------

# ISO 639-1 codes to language names.
LANGUAGE_CODES = {
    "en": "English",
    "es": "Spanish",
    "pt": "Portuguese",
    "ar": "Arabic",
    "hi": "Hindi",
    "fr": "French",
    "ru": "Russian",
    "de": "German",
    "ja": "Japanese",
    "it": "Italian",
    "bn": "Bengali",
    "uk": "Ukrainian",
    "th": "Thai",
    "ur": "Urdu",
    "ta": "Tamil",
    "te": "Telugu",
    "bg": "Bulgarian",
    "ko": "Korean",
    "pl": "Polish",
    "he": "Hebrew",
    "fa": "Persian",
    "vi": "Vietnamese",
    "ne": "Nepali",
    "sw": "Swahili",
    "kn": "Kannada",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ml": "Malayalam",
    "fi": "Finnish",
}


def count_words(text):
    """Counts the number of words."""
    tokenizer = _if_checkers.WordTokenizer()
    tokens = tokenizer.tokenize(text)
    num_words = len(tokens)
    return num_words


@functools.lru_cache(maxsize=None)
def _get_sentence_tokenizer():
    return nltk.data.load("nltk:tokenizers/punkt/english.pickle")


def count_sentences(text):
    """Count the number of sentences."""
    tokenizer = _get_sentence_tokenizer()
    tokenized_sentences = tokenizer.tokenize(text)
    return len(tokenized_sentences)


# -- instructions.py ---------------------------------------------------------------------------------------

_LANGUAGES = LANGUAGE_CODES

# The relational operation for comparison.
_COMPARISON_RELATION = ("less than", "at least")

# The maximum number of sentences.
_MAX_NUM_SENTENCES = 20

# The number of placeholders.
_NUM_PLACEHOLDERS = 4

# The number of bullet lists.
_NUM_BULLETS = 5

# The options of constrained response.
_CONSTRAINED_RESPONSE_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")

# The options of ending keywords.
# TODO(jeffreyzhou) add more ending options
_ENDING_OPTIONS = ("Any other questions?", "Is there anything else I can help with?")

# The number of highlighted sections.
_NUM_HIGHLIGHTED_SECTIONS = 4

# The section spliter.
_SECTION_SPLITER = ("Section", "SECTION")

# The number of sections.
_NUM_SECTIONS = 5

# The number of paragraphs.
_NUM_PARAGRAPHS = 5

# The postscript marker.
_POSTSCRIPT_MARKER = ("P.S.", "P.P.S")

# The number of keywords.
_NUM_KEYWORDS = 2

# The occurrences of a single keyword.
_KEYWORD_FREQUENCY = 3

# The occurrences of a single letter.
_LETTER_FREQUENCY = 10

# The occurrences of words with all capital letters.
_ALL_CAPITAL_WORD_FREQUENCY = 20

# The number of words in the response.
_NUM_WORDS_LOWER_LIMIT = 100
_NUM_WORDS_UPPER_LIMIT = 500


class Instruction:
    _rng = _if_checkers.UpstreamRandom()

    def __init__(self, instruction_id):
        self.id = instruction_id

    def build_description(self, **kwargs):
        raise NotImplementedError("`build_description` not implemented.")

    def check_following(self, value):
        raise NotImplementedError("`check_following` not implemented.")


class ResponseLanguageChecker(Instruction):
    def build_description(self, *, language=None):
        self._language = language
        if self._language is None:
            self._language = self._rng.choice(list(_LANGUAGES.keys()))
        # TODO(tianjianlu): opens the description generation to more choices.
        _LANGUAGES[self._language]  # upstream formats its description with this name: an unknown code raises KeyError

    def check_following(self, value):
        assert isinstance(value, str)

        try:
            return _detected_as(value, self._language)
        except langdetect.LangDetectException:
            # Count as instruction is followed.
            return True


class NumberOfSentences(Instruction):
    def build_description(self, *, num_sentences=None, relation=None):
        # The number of sentences as a threshold for comparison.
        self._num_sentences_threshold = num_sentences
        if self._num_sentences_threshold is None or self._num_sentences_threshold < 0:
            self._num_sentences_threshold = self._rng.randint(1, _MAX_NUM_SENTENCES)

        if relation is None:
            self._comparison_relation = self._rng.choice(_COMPARISON_RELATION)
        elif relation not in _COMPARISON_RELATION:
            raise ValueError(f"The supported relation for comparison must be in {_COMPARISON_RELATION}, but {relation} is given.")
        else:
            self._comparison_relation = relation

    def check_following(self, value):
        num_sentences = count_sentences(value)
        if self._comparison_relation == _COMPARISON_RELATION[0]:
            return num_sentences < self._num_sentences_threshold
        elif self._comparison_relation == _COMPARISON_RELATION[1]:
            return num_sentences >= self._num_sentences_threshold


class PlaceholderChecker(Instruction):
    def build_description(self, *, num_placeholders=None):
        self._num_placeholders = num_placeholders
        if self._num_placeholders is None or self._num_placeholders < 0:
            self._num_placeholders = self._rng.randint(1, _NUM_PLACEHOLDERS)

    def check_following(self, value):
        # Upstream: `len(re.findall(r"\[.*?\]", value))`, quadratic on a line of unmatched `[`; same count in linear time.
        num_placeholders = _if_checkers.count_lazy_brackets(value)
        return num_placeholders >= self._num_placeholders


class BulletListChecker(Instruction):
    def build_description(self, *, num_bullets=None):
        self._num_bullets = num_bullets
        if self._num_bullets is None or self._num_bullets < 0:
            self._num_bullets = self._rng.randint(1, _NUM_BULLETS)

    def check_following(self, value):
        # Upstream: `len(re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE))` plus the same for `r"^\s*-.*$"`,
        # quadratic on a run of blank lines; same counts in linear time.
        num_bullet_lists = _if_checkers.count_line_items(value, "*", then_not_marker=True) + _if_checkers.count_line_items(
            value, "-", then_not_marker=False
        )
        return num_bullet_lists == self._num_bullets


class ConstrainedResponseChecker(Instruction):
    def build_description(self):
        # A sequence of string(s) representing the options of the expected response.
        self._constrained_responses = _CONSTRAINED_RESPONSE_OPTIONS

    def check_following(self, value):
        value = value.strip()
        for constrained_response in self._constrained_responses:
            if constrained_response in value:
                return True
        return False


class HighlightSectionChecker(Instruction):
    def build_description(self, *, num_highlights=None):
        self._num_highlights = num_highlights
        if self._num_highlights is None or self._num_highlights < 0:
            self._num_highlights = self._rng.randint(1, _NUM_HIGHLIGHTED_SECTIONS)

    def check_following(self, value):
        num_highlights = 0
        highlights = re.findall(r"\*[^\n\*]*\*", value)
        double_highlights = re.findall(r"\*\*[^\n\*]*\*\*", value)
        for highlight in highlights:
            if highlight.strip("*").strip():
                num_highlights += 1
        for highlight in double_highlights:
            if highlight.removeprefix("**").removesuffix("**").strip():
                num_highlights += 1

        return num_highlights >= self._num_highlights


class SectionChecker(Instruction):
    def build_description(self, *, section_spliter=None, num_sections=None):
        self._section_spliter = section_spliter.strip() if isinstance(section_spliter, str) else section_spliter
        if self._section_spliter is None:
            self._section_spliter = self._rng.choice(_SECTION_SPLITER)

        self._num_sections = num_sections
        if self._num_sections is None or self._num_sections < 0:
            self._num_sections = self._rng.randint(1, _NUM_SECTIONS)

    def check_following(self, value):
        section_splitter_patten = r"\s?" + self._section_spliter + r"\s?\d+\s?"
        sections = re.split(section_splitter_patten, value)
        num_sections = len(sections) - 1
        return num_sections >= self._num_sections


class ParagraphChecker(Instruction):
    def build_description(self, *, num_paragraphs=None):
        self._num_paragraphs = num_paragraphs
        if self._num_paragraphs is None or self._num_paragraphs < 0:
            self._num_paragraphs = self._rng.randint(1, _NUM_PARAGRAPHS)

    def check_following(self, value):
        paragraphs = re.split(r"\s?\*\*\*\s?", value)
        num_paragraphs = len(paragraphs)

        for index, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                if index == 0 or index == len(paragraphs) - 1:
                    num_paragraphs -= 1
                else:
                    return False

        return num_paragraphs == self._num_paragraphs


class PostscriptChecker(Instruction):
    def build_description(self, *, postscript_marker=None):
        self._postscript_marker = postscript_marker.strip() if isinstance(postscript_marker, str) else postscript_marker
        if self._postscript_marker is None:
            self._postscript_marker = self._rng.choice(_POSTSCRIPT_MARKER)

    def check_following(self, value):
        value = value.lower()
        if self._postscript_marker == "P.P.S":
            postscript_pattern = r"\s*p\.\s?p\.\s?s.*$"
        elif self._postscript_marker == "P.S.":
            postscript_pattern = r"\s*p\.\s?s\..*$"
        else:
            postscript_pattern = r"\s*" + self._postscript_marker.lower() + r".*$"
        # Upstream: `re.findall(postscript_pattern, value, flags=re.MULTILINE)`, whose leading `\s*` rescans a whitespace
        # run from every offset. `\s*X.*$` matches somewhere iff `X` does, so search for `X` alone (linear).
        postscript = re.search(postscript_pattern.removeprefix(r"\s*").removesuffix(r".*$"), value, flags=re.MULTILINE)
        return True if postscript else False


class KeywordChecker(Instruction):
    def build_description(self, *, keywords=None):

        if not keywords:
            self._keywords = self._rng.generate_keywords(num_keywords=_NUM_KEYWORDS)
        else:
            self._keywords = keywords
        self._keywords = sorted(self._keywords)

    def check_following(self, value):
        for keyword in self._keywords:
            if not re.search(keyword, value, flags=re.IGNORECASE):
                return False
        return True


class KeywordFrequencyChecker(Instruction):
    def build_description(self, *, keyword=None, frequency=None, relation=None):
        if not keyword:
            self._keyword = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword = keyword.strip()

        self._frequency = frequency
        if self._frequency is None or self._frequency < 0:
            self._frequency = self._rng.randint(1, _KEYWORD_FREQUENCY)

        if relation is None:
            self._comparison_relation = self._rng.choice(_COMPARISON_RELATION)
        elif relation not in _COMPARISON_RELATION:
            raise ValueError(f"The supported relation for comparison must be in {_COMPARISON_RELATION}, but {relation} is given.")
        else:
            self._comparison_relation = relation

    def check_following(self, value):
        actual_occurrences = len(re.findall(self._keyword, value, flags=re.IGNORECASE))

        if self._comparison_relation == _COMPARISON_RELATION[0]:
            return actual_occurrences < self._frequency
        elif self._comparison_relation == _COMPARISON_RELATION[1]:
            return actual_occurrences >= self._frequency


class NumberOfWords(Instruction):
    def build_description(self, *, num_words=None, relation=None):

        self._num_words = num_words
        if self._num_words is None or self._num_words < 0:
            self._num_words = self._rng.randint(_NUM_WORDS_LOWER_LIMIT, _NUM_WORDS_UPPER_LIMIT)

        if relation is None:
            self._comparison_relation = self._rng.choice(_COMPARISON_RELATION)
        elif relation not in _COMPARISON_RELATION:
            raise ValueError(f"The supported relation for comparison must be in {_COMPARISON_RELATION}, but {relation} is given.")
        else:
            self._comparison_relation = relation

    def check_following(self, value):
        num_words = count_words(value)

        if self._comparison_relation == _COMPARISON_RELATION[0]:
            return num_words < self._num_words
        elif self._comparison_relation == _COMPARISON_RELATION[1]:
            return num_words >= self._num_words


class JsonFormat(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = (
            value.strip()
            .removeprefix("```json")
            .removeprefix("```Json")
            .removeprefix("```JSON")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        try:
            json.loads(value)
        except ValueError as _:
            return False
        return True


class ParagraphFirstWordCheck(Instruction):
    def build_description(self, num_paragraphs=None, nth_paragraph=None, first_word=None):
        self._num_paragraphs = num_paragraphs
        if self._num_paragraphs is None or self._num_paragraphs < 0:
            self._num_paragraphs = self._rng.randint(1, _NUM_PARAGRAPHS)

        self._nth_paragraph = nth_paragraph
        if self._nth_paragraph is None or self._nth_paragraph <= 0 or self._nth_paragraph > self._num_paragraphs:
            self._nth_paragraph = self._rng.randint(1, self._num_paragraphs + 1)

        self._first_word = first_word
        if self._first_word is None:
            self._first_word = self._rng.generate_keywords(num_keywords=1)[0]
        self._first_word = self._first_word.lower()

    def check_following(self, value):

        paragraphs = re.split(r"\n\n", value)
        num_paragraphs = len(paragraphs)

        for paragraph in paragraphs:
            if not paragraph.strip():
                num_paragraphs -= 1

        # check that index doesn't go out of bounds
        if self._nth_paragraph <= num_paragraphs:
            paragraph = paragraphs[self._nth_paragraph - 1].strip()
            if not paragraph:
                return False
        else:
            return False

        first_word = ""
        punctuation = {".", ",", "?", "!", "'", '"'}

        # get first word and remove punctuation
        word = paragraph.split()[0].strip()
        # TODO(jeffrey): make more complex?
        word = word.lstrip("'")
        word = word.lstrip('"')

        for letter in word:
            if letter in punctuation:
                break
            first_word += letter.lower()

        return num_paragraphs == self._num_paragraphs and first_word == self._first_word


class ForbiddenWords(Instruction):
    def build_description(self, forbidden_words=None):

        if not forbidden_words:
            self._forbidden_words = self._rng.generate_keywords(num_keywords=_NUM_KEYWORDS)
        else:
            self._forbidden_words = list(set(forbidden_words))
        self._forbidden_words = sorted(self._forbidden_words)

    def check_following(self, value):
        for word in self._forbidden_words:
            if re.search(r"\b" + word + r"\b", value, flags=re.IGNORECASE):
                return False
        return True


class TwoResponsesChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        valid_responses = list()
        responses = value.split("******")
        for index, response in enumerate(responses):
            if not response.strip():
                if index != 0 and index != len(responses) - 1:
                    return False
            else:
                valid_responses.append(response)
        return len(valid_responses) == 2 and valid_responses[0].strip() != valid_responses[1].strip()


class RepeatPromptThenAnswer(Instruction):
    def build_description(self, *, prompt_to_repeat=None):
        if not prompt_to_repeat:
            raise ValueError("prompt_to_repeat must be set.")
        else:
            self._prompt_to_repeat = prompt_to_repeat

    def check_following(self, value):
        if value.strip().lower().startswith(self._prompt_to_repeat.strip().lower()):
            return True
        return False


class EndChecker(Instruction):
    def build_description(self, *, end_phrase=None):
        self._end_phrase = end_phrase.strip() if isinstance(end_phrase, str) else end_phrase
        if self._end_phrase is None:
            self._end_phrase = self._rng.choice(_ENDING_OPTIONS)

    def check_following(self, value):
        value = value.strip().strip('"').lower()
        self._end_phrase = self._end_phrase.strip().lower()
        return value.endswith(self._end_phrase)


class TitleChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        # Upstream: `re.findall(r"<<[^\n]+>>", value)`, quadratic on a line of `<<`; same matches in linear time.
        titles = _if_checkers.double_angle_titles(value)

        for title in titles:
            if title.lstrip("<").rstrip(">").strip():
                return True
        return False


class LetterFrequencyChecker(Instruction):
    def build_description(self, *, letter=None, let_frequency=None, let_relation=None):
        if not letter or len(letter) > 1 or ord(letter.lower()) < 97 or ord(letter.lower()) > 122:
            self._letter = self._rng.choice(list(string.ascii_letters))
        else:
            self._letter = letter.strip()
        self._letter = self._letter.lower()

        self._frequency = let_frequency
        if self._frequency is None or self._frequency < 0:
            self._frequency = self._rng.randint(1, _LETTER_FREQUENCY)

        if let_relation is None:
            self._comparison_relation = self._rng.choice(_COMPARISON_RELATION)
        elif let_relation not in _COMPARISON_RELATION:
            raise ValueError(f"The supported relation for comparison must be in {_COMPARISON_RELATION}, but {let_relation} is given.")
        else:
            self._comparison_relation = let_relation

    def check_following(self, value):
        value = value.lower()
        letters = collections.Counter(value)

        if self._comparison_relation == _COMPARISON_RELATION[0]:
            return letters[self._letter] < self._frequency
        else:
            return letters[self._letter] >= self._frequency


class CapitalLettersEnglishChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        assert isinstance(value, str)

        try:
            return value.isupper() and _detected_as(value, "en")
        except langdetect.LangDetectException:
            # Count as instruction is followed.
            return True


class LowercaseLettersEnglishChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        assert isinstance(value, str)

        try:
            return value.islower() and _detected_as(value, "en")
        except langdetect.LangDetectException:
            # Count as instruction is followed.
            return True


class CommaChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        return not re.search(r"\,", value)


class CapitalWordFrequencyChecker(Instruction):
    def build_description(
        self,
        capital_frequency=None,
        capital_relation=None,
    ):
        self._frequency = capital_frequency
        if self._frequency is None:
            self._frequency = self._rng.randint(1, _ALL_CAPITAL_WORD_FREQUENCY)

        self._comparison_relation = capital_relation
        if capital_relation is None:
            self._comparison_relation = self._rng.choice(_COMPARISON_RELATION)
        elif capital_relation not in _COMPARISON_RELATION:
            raise ValueError(f"The supported relation for comparison must be in {_COMPARISON_RELATION}, but {capital_relation} is given.")

    def check_following(self, value):
        # Hyphenated words will count as one word
        words = nltk.word_tokenize(value)
        capital_words = [word for word in words if word.isupper()]

        capital_words = len(capital_words)

        if self._comparison_relation == _COMPARISON_RELATION[0]:
            return capital_words < self._frequency
        else:
            return capital_words >= self._frequency


class QuotationChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = value.strip()
        return len(value) > 1 and value[0] == '"' and value[-1] == '"'


# -- instructions_registry.py ------------------------------------------------------------------------------

_KEYWORD = "keywords:"
_LANGUAGE = "language:"
_LENGTH = "length_constraints:"
_CONTENT = "detectable_content:"
_FORMAT = "detectable_format:"
_COMBINATION = "combination:"
_STARTEND = "startend:"
_CHANGE_CASES = "change_case:"
_PUNCTUATION = "punctuation:"

INSTRUCTION_DICT = {
    _KEYWORD + "existence": KeywordChecker,
    _KEYWORD + "frequency": KeywordFrequencyChecker,
    _KEYWORD + "forbidden_words": ForbiddenWords,
    _KEYWORD + "letter_frequency": LetterFrequencyChecker,
    _LANGUAGE + "response_language": ResponseLanguageChecker,
    _LENGTH + "number_sentences": NumberOfSentences,
    _LENGTH + "number_paragraphs": ParagraphChecker,
    _LENGTH + "number_words": NumberOfWords,
    _LENGTH + "nth_paragraph_first_word": ParagraphFirstWordCheck,
    _CONTENT + "number_placeholders": PlaceholderChecker,
    _CONTENT + "postscript": PostscriptChecker,
    _FORMAT + "number_bullet_lists": BulletListChecker,
    _FORMAT + "constrained_response": ConstrainedResponseChecker,
    _FORMAT + "number_highlighted_sections": (HighlightSectionChecker),
    _FORMAT + "multiple_sections": SectionChecker,
    _FORMAT + "json_format": JsonFormat,
    _FORMAT + "title": TitleChecker,
    _COMBINATION + "two_responses": TwoResponsesChecker,
    _COMBINATION + "repeat_prompt": RepeatPromptThenAnswer,
    _STARTEND + "end_checker": EndChecker,
    _CHANGE_CASES + "capital_word_frequency": CapitalWordFrequencyChecker,
    _CHANGE_CASES + "english_capital": CapitalLettersEnglishChecker,
    _CHANGE_CASES + "english_lowercase": LowercaseLettersEnglishChecker,
    _PUNCTUATION + "no_comma": CommaChecker,
    _STARTEND + "quotation": QuotationChecker,
}


# -- BenchRunner adapter -----------------------------------------------------------------------------------


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = declarative.read_records(raw, "ifeval_input_data.jsonl", fmt="jsonl")
    responses = _if_checkers.read_upstream_responses(raw / UPSTREAM_RESPONSES.file)
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        prompt = str(row.get("prompt") or "")
        raw_ids = row.get("instruction_id_list")
        raw_kwargs = row.get("kwargs")
        if not prompt.strip() or not isinstance(raw_ids, list) or not raw_ids or not isinstance(raw_kwargs, list):
            continue
        if len(raw_ids) != len(raw_kwargs):
            continue
        instruction_ids = [str(iid) for iid in raw_ids]
        cleaned_kwargs = [_if_checkers.clean_kwargs(kw) for kw in raw_kwargs]
        _if_checkers.validate_kwargs(INSTRUCTION_DICT, instruction_ids, cleaned_kwargs)
        raw_key = row.get("key")
        base_id = f"ifeval-{raw_key}" if raw_key is not None and str(raw_key).strip() else f"ifeval-{idx:04d}"
        cid = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
        seen_ids.add(cid)
        family = instruction_ids[0].split(":", 1)[0]
        answer = {
            "instruction_id_list": instruction_ids,
            "kwargs": cleaned_kwargs,
            "band": f"{family}:n={len(instruction_ids)}",
        }
        reference = _if_checkers.upstream_response(responses, prompt)
        yield generate.pair(cid, prompt, answer, aux={} if reference is None else {"upstream_response": reference})


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Upstream's strict and loose verdicts: `prompt_strict` / `prompt_loose` and the followed instruction fractions."""
    del case
    return _if_checkers.grade(INSTRUCTION_DICT, output, answer)


def _upstream_response(case: Case, aux: Mapping[str, Any]) -> Mapping[str, Any]:
    del case
    return {"text": aux["upstream_response"]}


def _check_ready() -> None:
    _if_checkers.check_ready(NAME, ("nltk", "langdetect"), NLTK_SOURCES)


SCORER_NOTE = (
    "ifeval: upstream google-research instruction_following_eval@e6890f8 checkers and evaluation loop, transcribed. "
    "Headline prompt_strict = upstream prompt-level strict accuracy; the summary adds upstream's prompt- and "
    "instruction-level strict and loose accuracies. Where upstream is random we return its most likely verdict: "
    "langdetect is unseeded upstream, so a borderline text gets the majority verdict over 25 fixed detector seeds, and "
    "keys 1122 and 1129 ask for the letters '#' and '!', which upstream swaps for a random ASCII letter, so they get the "
    "majority verdict over all 52. Word counts use the stdlib-re tokenizer of nltk <= 3.9; sentence splitting and "
    "word_tokenize use the installed nltk (version in grading_revision) with punkt_tab pinned at nltk_data@550b662. "
    "Four upstream regexes that backtrack quadratically are replaced by equivalent linear scans. Prompt 2785 is the "
    "Hugging Face mirror's ('at least one placeholder'; upstream's input_data.jsonl now says 3); both grade 3."
)

BENCHMARK = dataclasses.replace(
    generate.benchmark(
        NAME,
        read,
        grade_fn=grade,
        metric="prompt_strict",
        area="Expression and craft",
        mission="Follow every explicit formatting, length, keyword, casing, and language instruction in the prompt.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.5,
        summary=_if_checkers.summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        gold_solver=None,
        baselines={"upstream_gpt4_responses": closed.aux_work(_upstream_response)},
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="google-research/google-research",
            commit=CODE_COMMIT,
            dataset_revision=DATASET_REVISION,
            reviewed_at=CODE_COMMIT,
            scorer_symbol="instruction_following_eval/evaluation_lib.py::test_instruction_following_strict",
        ),
    ),
    scorer_note=SCORER_NOTE,
    check_ready=_check_ready,
    grading_revision=_if_checkers.grading_revision("nltk", "regex", "langdetect"),
)
