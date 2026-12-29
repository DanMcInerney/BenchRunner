"""IFBench: 300 out-of-distribution verifiable instruction-following prompts, graded by upstream's 58 OOD checkers.

Upstream of record: allenai/IFBench@36e538d6c7fd293a810c662db36f2e359f87855d (Pyatkin et al. 2025, code Apache-2.0,
Copyright The Google Research Authors and AllenAI). The 58 checker classes of `ifbench/instructions.py` that
`instructions_registry.py` registers for the test set, and `split_into_sentences` / `count_words` /
`count_stopwords` of `ifbench/instructions_util.py`, are transcribed below; `_if_checkers` transcribes
`evaluation_lib.py`. Only verdict-relevant code is kept: the description text `build_description` returns (except
where `check_following` reads it), `get_instruction_args*` and the classic IFEval checkers the test set never uses
are dropped. Other edits: upstream's module-level `random` is `self._rng` (`_if_checkers.UpstreamRandom`),
libraries and the pinned nltk data load through `_if_checkers.Library` (never `nltk.download`), and two constructs
that go quadratic on hostile output are replaced by linear code with the same result (each marked "Upstream:").

The headline `prompt_loose` is the number upstream's README says the paper reports ("prompt-level loose
accuracy"); `summary` reproduces the four numbers `print_report` prints for the strict and the loose results files.
Rows come from the Hugging Face dataset `allenai/IFBench_test`, whose prompts and kwargs equal upstream's
`data/IFBench_test.jsonl` once `None` fields are dropped (`N=5.0` stays a float, as upstream reads it). Constraint
specifications live only in `key.jsonl`. The `upstream_sample_responses` baseline replays the responses upstream
publishes in `data/sample_output.jsonl` (`aux.jsonl`).
"""

# Verbatim transcriptions keep upstream's control flow so they diff line by line against the pinned files.
# ruff: noqa: B007, B905, F841, SIM102, SIM103, SIM110, SIM114, UP032

from __future__ import annotations

import csv
import dataclasses
import io
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import closed, declarative, generate, score
from ..dataset import Case, Source
from ..types import ProvenanceClass, UpstreamPin
from . import _if_checkers

NAME = "ifbench"
DATASET_REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"
CODE_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"
UPSTREAM_RESPONSES = Source(
    file="sample_output.jsonl",
    url=f"https://raw.githubusercontent.com/allenai/IFBench/{CODE_COMMIT}/data/sample_output.jsonl",
    sha256="f9ad5227e47b175d91ec18c1b9ae222e71c64c7aaf1696f915e83efc00f62b3a",
)
NLTK_SOURCES = (_if_checkers.PUNKT_TAB, _if_checkers.STOPWORDS, _if_checkers.PERCEPTRON_TAGGER_ENG)
SOURCES = (
    Source(
        file="train-00000-of-00001.parquet",
        url=f"https://huggingface.co/datasets/allenai/IFBench_test/resolve/{DATASET_REVISION}/data/train-00000-of-00001.parquet",
        sha256="80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a",
    ),
    UPSTREAM_RESPONSES,
    *NLTK_SOURCES,
)

nltk = _if_checkers.Library("nltk", benchmark=NAME, nltk_sources=NLTK_SOURCES)
emoji = _if_checkers.Library("emoji", benchmark=NAME)
syllapy = _if_checkers.Library("syllapy", benchmark=NAME)


# -- instructions_util.py ----------------------------------------------------------------------------------


def split_into_sentences(text):
    """Split the text into sentences using NLTK."""
    return nltk.sent_tokenize(text)


def count_words(text):
    """Counts the number of words."""
    tokenizer = _if_checkers.WordTokenizer()
    tokens = tokenizer.tokenize(text)
    num_words = len(tokens)
    return num_words


def count_stopwords(text):
    """Counts the number of stopwords."""
    stopwords = nltk.corpus.stopwords.words("english")
    tokenizer = _if_checkers.WordTokenizer()
    tokens = tokenizer.tokenize(text)
    num_stopwords = len([t for t in tokens if t.lower() in stopwords])
    return num_stopwords


# -- instructions.py ---------------------------------------------------------------------------------------


def _word_tokens_without_punctuation(text):
    return [token for token in nltk.word_tokenize(text) if any(ch.isalnum() for ch in token)]


def _split_words(text):
    return text.lower().translate(str.maketrans("", "", string.punctuation)).split()


# The number of keywords.
_NUM_KEYWORDS = 2

# The number of words in the response.
_NUM_WORDS_LOWER_LIMIT = 100
_NUM_WORDS_UPPER_LIMIT = 500

# The number of numbers.
_NUM_NUMBERS = 6

# Period length for periodic words.
_NUM_WORD_CYCLE = 30

# Maximum number of times a word can be repeated.
_MAX_REPEATS = 5

# Which sentence must contain a keyword.
_NUM_KEYWORD_SENTENCE = 20

# Minimum number of pronouns.
_NUM_PRONOUNS = 25

# The size of increment for lengths.
_NUM_INCREMENT = 5

# The number of coordinating conjunctions.
_NUM_CONJUNCTIONS = 6


class Instruction:
    _rng = _if_checkers.UpstreamRandom()

    def __init__(self, instruction_id):
        self.id = instruction_id

    def build_description(self, **kwargs):
        raise NotImplementedError("`build_description` not implemented.")

    def check_following(self, value):
        raise NotImplementedError("`check_following` not implemented.")


# Everything as follows is part of OOD IFEval


class WordCountRangeChecker(Instruction):
    def build_description(self, *, min_words=None, max_words=None):
        self._min_words = min_words
        self._max_words = max_words

        if self._min_words is None or self._min_words < 0:
            self._min_words = self._rng.randint(_NUM_WORDS_LOWER_LIMIT, _NUM_WORDS_UPPER_LIMIT)

        # Make the range small
        if self._max_words is None or self._max_words < 0:
            self._max_words = self._min_words + self._rng.randint(int(self._min_words * 0.05), int(self._min_words * 0.1))

    def check_following(self, value):
        num_words = count_words(value)
        return self._min_words <= num_words <= self._max_words


class UniqueWordCountChecker(Instruction):
    def build_description(self, *, N=None):
        self._num_unique_words = N

        if self._num_unique_words is None or self._num_unique_words < 0:
            self._num_unique_words = self._rng.randint(_NUM_WORDS_LOWER_LIMIT, _NUM_WORDS_UPPER_LIMIT)

    def check_following(self, value):
        words = value.lower().split()
        unique_words = set()
        for word in words:
            unique_words.add(word.strip("".join(string.punctuation) + " "))
        # Convert to set to get unique words
        return len(unique_words) >= self._num_unique_words


class StopWordPercentageChecker(Instruction):
    def build_description(self, *, percentage=None):
        self._percentage = percentage

        if self._percentage is None or self._percentage < 0:
            self._percentage = self._rng.randint(1, 100)

    def check_following(self, value):
        num_words = count_words(value)
        if num_words == 0:
            return False
        num_stopwords = count_stopwords(value)
        stopword_percentage = (num_stopwords / num_words) * 100
        return stopword_percentage <= self._percentage


class SentTypeRatioChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        # Split the text into sentences
        sentences = split_into_sentences(value)
        # Count the number of declarative and interrogative sentences
        declarative_count = sum(1 for sentence in sentences if sentence.endswith("."))
        interrogative_count = sum(1 for sentence in sentences if sentence.endswith("?"))
        # Check if the ratio is 2:1
        return declarative_count == 2 * interrogative_count


class SentBalanceChecker(Instruction):
    def build_description(self):

        pass

    def check_following(self, value):
        # Split the text into sentences
        sentences = split_into_sentences(value)
        # Count the number of each sentence type
        declarative_count = sum(1 for sentence in sentences if sentence.endswith("."))
        interrogative_count = sum(1 for sentence in sentences if sentence.endswith("?"))
        exclamatory_count = sum(1 for sentence in sentences if sentence.endswith("!"))
        # Check if the ratio of sentence types is balanced
        return declarative_count == interrogative_count == exclamatory_count


class ConjunctionCountChecker(Instruction):
    def build_description(self, *, small_n=None):
        self._num_conjunctions = small_n

        if self._num_conjunctions is None or self._num_conjunctions < 0:
            self._num_conjunctions = self._rng.randint(2, _NUM_CONJUNCTIONS)

    def check_following(self, value):
        # Split the text into words
        words = value.split()
        # Count the number of coordinating conjunctions
        # Normalize case and punctuation before deduplicating, so "and", "And" and
        # "and," count as one conjunction, not three.
        normalized_words = {word.strip("".join(string.punctuation) + " ").lower() for word in words}
        unique_conjunctions = normalized_words & {"and", "but", "for", "nor", "or", "so", "yet"}
        return len(unique_conjunctions) >= self._num_conjunctions


class PersonNameCountChecker(Instruction):
    def build_description(self, *, N=None):
        self._num_person_names = N

        if self._num_person_names is None or self._num_person_names < 0:
            self._num_person_names = self._rng.randint(1, 50)

    def check_following(self, value):
        person_name_list = [
            "Emma",
            "Liam",
            "Sophia",
            "Jackson",
            "Olivia",
            "Noah",
            "Ava",
            "Lucas",
            "Isabella",
            "Mason",
            "Mia",
            "Ethan",
            "Charlotte",
            "Alexander",
            "Amelia",
            "Benjamin",
            "Harper",
            "Leo",
            "Zoe",
            "Daniel",
            "Chloe",
            "Samuel",
            "Lily",
            "Matthew",
            "Grace",
            "Owen",
            "Abigail",
            "Gabriel",
            "Ella",
            "Jacob",
            "Scarlett",
            "Nathan",
            "Victoria",
            "Elijah",
            "Layla",
            "Nicholas",
            "Audrey",
            "David",
            "Hannah",
            "Christopher",
            "Penelope",
            "Thomas",
            "Nora",
            "Andrew",
            "Aria",
            "Joseph",
            "Claire",
            "Ryan",
            "Stella",
            "Jonathan",
        ]
        # Extract the named entities
        person_names = []
        for name in person_name_list:
            # Use regex with word boundaries
            pattern = r"\b{}\b".format(re.escape(name))
            if re.search(pattern, value):
                person_names.append(name)
        unique_person_names = set(person_names)

        return len(unique_person_names) >= self._num_person_names


class NGramOverlapChecker(Instruction):
    def build_description(self, *, reference_text=None, percentage=None):
        self._reference_text = reference_text
        self._percentage = percentage
        if self._percentage is None or self._percentage < 0:
            self._percentage = self._rng.randint(1, 100)

    def check_following(self, value):
        n = 3
        ngrams = set(nltk.ngrams(nltk.word_tokenize(value), n))
        ref_ngrams = set(nltk.ngrams(nltk.word_tokenize(self._reference_text), n))
        if not ngrams:
            return False
        overlap = len(ngrams.intersection(ref_ngrams)) / len(ngrams)
        return self._percentage - 2 <= overlap * 100 <= self._percentage + 2


class NumbersCountChecker(Instruction):
    def build_description(self, *, N=None):
        self._count_numbers = N
        if self._count_numbers is None or self._count_numbers < 0:
            self._count_numbers = self._rng.randint(1, _NUM_NUMBERS)

    def check_following(self, value):
        # Strip punctuation to handle decimals and commas in numbers correctly
        value = value.translate(str.maketrans("", "", string.punctuation))
        numbers = re.findall(r"\d+", value)
        return len(numbers) == self._count_numbers


class AlphabetLoopChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = value.translate(str.maketrans("", "", string.punctuation))
        words = value.strip("".join(string.punctuation) + " ").split()
        if not words:
            return False
        alphabet = string.ascii_lowercase
        correct_letter = words[0][0].lower()
        if correct_letter not in alphabet:  # numbers are fails
            return False
        for word in words[1:]:
            word = word.strip("".join(string.punctuation) + " ").lower()
            if not word:
                continue
            correct_letter = alphabet[(alphabet.index(correct_letter) + 1) % 26]
            if word[0] != correct_letter:
                return False
        return True


class SingleVowelParagraphChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        paragraphs = value.strip().split("\n")
        if len(paragraphs) != 1:
            return False
        paragraph = paragraphs[0].lower()

        vowels = set("aeiou")
        paragraph_vowels = set([char for char in paragraph if char in vowels])
        return len(paragraph_vowels) <= 3


class ConsonantClusterChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        words = value.lower().strip().split()
        consonants = set("bcdfghjklmnpqrstvwxyz")
        for word in words:
            cluster = False
            for i in range(len(word) - 1):
                if word[i] in consonants and word[i + 1] in consonants:
                    cluster = True
                    break
            if not cluster:
                return False
        return True


class IncrementingAlliterationChecker(Instruction):
    def build_description(self):

        pass

    def check_following(self, value):
        sentences = split_into_sentences(value)
        prev_alliteration = -1
        for sentence in sentences:
            words = sentence.lower().split()
            alliteration = 0
            prev_alliterative = False
            new_words = []
            for word in words:
                clean = word.lstrip("".join(string.punctuation) + " ")
                if clean:
                    new_words.append(clean)
            for i in range(len(new_words) - 1):
                if new_words[i][0] == new_words[i + 1][0]:
                    if prev_alliterative:
                        alliteration += 1
                    else:
                        alliteration += 2
                    prev_alliterative = True
                else:
                    prev_alliterative = False
            if alliteration <= prev_alliteration:
                return False
            prev_alliteration = alliteration
        return True


class PalindromeChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = value.translate(str.maketrans("", "", string.punctuation))
        words = value.lower().split()
        palindromes = [word for word in words if word == word[::-1] and len(word) >= 5]
        return len(palindromes) >= 10


class PunctuationCoverChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        punctuation = {".", ",", "!", "?", ";", ":"}
        if not ("!?" in value or "?!" in value or "‽" in value):
            return False
        new_value = value.replace("?!", "", 1)
        if len(new_value) == len(value):
            new_value = value.replace("!?", "", 1)
        for char in new_value:
            if char in punctuation:
                punctuation.remove(char)
        return not punctuation


class NestedParenthesesChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        levels = []
        min_levels = 5
        max_depth = 0
        depth_stack = []  # Track depth per matched group

        for char in value:
            if char in "([{":
                levels.append(char)
                if len(levels) > max_depth:
                    max_depth = len(levels)
            elif char in ")]}":
                if levels and (
                    (levels[-1] == "(" and char == ")") or (levels[-1] == "[" and char == "]") or (levels[-1] == "{" and char == "}")
                ):
                    levels.pop()
                    # Check if we just closed a group that reached 5+ depth
                    if max_depth >= min_levels and len(levels) < max_depth:
                        return True
                else:
                    # Mismatch — reset
                    levels = []
                    max_depth = 0

        return False


class NestedQuotesChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        levels = []
        min_levels = 3
        reached_depth = 0
        current_depth = 0
        for char in value:
            if len(levels) != 0 and char == levels[-1]:
                levels.pop()
                current_depth -= 1
                if reached_depth - current_depth >= min_levels:
                    return True
            elif char == '"' or char == "'":
                levels.append(char)
                current_depth += 1
                if current_depth > reached_depth:
                    reached_depth = current_depth
        return False


class PrimeLengthsChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = value.translate(str.maketrans("", "", string.punctuation))
        words = value.split()
        primes = set([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97])
        for word in words:
            if len(word) not in primes:
                return False
        return True


class OptionsResponseChecker(Instruction):
    def build_description(self, *, options=None):
        # Options string may be: yes/no/maybe, I know or I don't know, a), b), c), d)
        # Can be separated by "/", "or", ","
        options_bank = ["yes/no/maybe", "I know or I don't know", "a), b), c), d)"]
        if options is None:
            options = self._rng.choice(options_bank)

        # Be more strict about format for multiple choice letters than for text options
        self._strict = False
        if re.match(r"\W*[aA]\W*[bB]\W*[cC]\W*", options) is not None:
            self._strict = True
        if "/" in options:
            separator = "/"
        elif "or" in options:
            separator = "or"
        else:
            separator = ","
        self._options = [option.strip() for option in options.split(separator)]
        self._options_text = options  # in text, shouldn't be formatted as a list

    def check_following(self, value):
        if self._strict:
            return value in self._options
        value = value.strip("".join(string.punctuation) + " ").lower()
        for option in self._options:
            if option.strip("".join(string.punctuation) + " ").lower() == value:
                return True
        return False


class NewLineWordsChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = value.translate(str.maketrans("", "", string.punctuation))
        lines = value.strip().split("\n")
        # Upstream: `while "" in lines: lines.remove("")`, quadratic in the number of blank lines; same list, linear.
        lines = [line for line in lines if line != ""]
        return len(lines) == len(value.strip().split())


class EmojiSentenceChecker(Instruction):
    def build_description(self):

        pass

    def check_following(self, value):

        sentences = split_into_sentences(value)
        for i, sentence in enumerate(sentences):
            stripped = sentence.translate(str.maketrans("", "", string.punctuation)).strip()
            # check for empty string
            if not stripped:
                return False
            last_char = stripped[-1]
            # because blank spaces are treated oddly
            second_last_char = stripped[-2] if len(stripped) > 1 else stripped[-1]
            if not emoji.is_emoji(last_char) and not emoji.is_emoji(second_last_char):
                if i < len(sentences) - 1:
                    stripped = sentences[i + 1].translate(str.maketrans("", "", string.punctuation)).strip()
                    # fixed empty string
                    if not stripped:
                        return False
                    first_char = stripped[0]
                    if not emoji.is_emoji(first_char):
                        return False
                else:
                    return False
        return True


class CharacterCountUniqueWordsChecker(Instruction):
    def build_description(self):

        pass

    def check_following(self, value):
        sentences = split_into_sentences(value)
        if len(sentences) != 3:
            return False
        char_count = len(sentences[0].strip())
        for sentence in sentences:
            if len(sentence.strip()) != char_count:
                return False
        # Check "all different words", using the same word tokenization as
        # LimitedWordRepeatChecker (words:repeats).
        words = _split_words(" ".join(sentences))
        if len(words) != len(set(words)):
            return False
        return True


class NthWordJapaneseChecker(Instruction):
    def build_description(self, *, N=None):
        self._japanese_position = N
        if self._japanese_position is None or self._japanese_position < 0:
            self._japanese_position = self._rng.randint(1, _NUM_WORD_CYCLE)

        if N % 10 == 1:
            self._description_pattern = "Every {N}st of your response must be in Japanese."
        if N % 10 == 2:
            self._description_pattern = "Every {N}nd of your response must be in Japanese."
        elif N % 10 == 3:
            self._description_pattern = "Every {N}rd of your response must be in Japanese."

    def check_following(self, value):

        def is_japanese(text):
            japanese_pattern = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
            return bool(japanese_pattern.search(text))

        words = value.split()
        for i, word in enumerate(words):
            word = word.strip("".join(string.punctuation) + " ")
            if (i + 1) % self._japanese_position == 0 and word and not word.isdigit():
                if not is_japanese(word):
                    return False
        return True


class StartWithVerbChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        text = nltk.word_tokenize(value)
        return len(text) > 0 and len(nltk.pos_tag(text)) > 0 and "VB" in nltk.pos_tag(text)[0][1]


class LimitedWordRepeatChecker(Instruction):
    def build_description(self, *, small_n=None):
        self._max_repeats = small_n
        if self._max_repeats is None or self._max_repeats < 0:
            self._max_repeats = self._rng.randint(1, _MAX_REPEATS)

    def check_following(self, value):
        words = _split_words(value)
        word_count = Counter(words)
        for word, count in word_count.items():
            if count > self._max_repeats:
                return False
        return True


class IncludeKeywordChecker(Instruction):
    def build_description(self, *, word=None, N=None):

        if not word:
            self._keyword = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword = word
        self._keyword_position = N
        if self._keyword_position is None or self._keyword_position < 0:
            self._keyword_position = self._rng.randint(1, _NUM_KEYWORD_SENTENCE)

    def check_following(self, value):
        sentences = split_into_sentences(value)
        if len(sentences) < self._keyword_position:
            return False
        # Use regex with word boundaries for robust matching
        pattern = r"\b{}\b".format(re.escape(self._keyword))
        return bool(re.search(pattern, sentences[int(self._keyword_position - 1)], re.IGNORECASE))


class PronounCountChecker(Instruction):
    def build_description(self, *, N=None):
        self._num_pronouns = N
        if self._num_pronouns is None or self._num_pronouns < 0:
            self._num_pronouns = self._rng.randint(1, _NUM_PRONOUNS)

    def check_following(self, value):
        pronouns = set(
            [
                # Personal (subject / object)
                "i",
                "me",
                "we",
                "us",
                "you",
                "he",
                "him",
                "she",
                "her",
                "it",
                "they",
                "them",
                # Possessive (determiner + independent)
                "my",
                "mine",
                "our",
                "ours",
                "your",
                "yours",
                "his",
                "her",
                "hers",
                "its",
                "their",
                "theirs",
                # Reflexive
                "myself",
                "ourselves",
                "yourself",
                "yourselves",
                "himself",
                "herself",
                "itself",
                "themselves",
                # Demonstrative
                "this",
                "that",
                "these",
                "those",
                # Interrogative
                "who",
                "whom",
                "whose",
                "which",
                "what",
                # Relative / compound interrogative
                "whoever",
                "whomever",
                "whatever",
                "whichever",
                # Indefinite
                "anybody",
                "anyone",
                "anything",
                "everybody",
                "everyone",
                "everything",
                "nobody",
                "nothing",
                "somebody",
                "someone",
                "something",
                "each",
                "either",
                "neither",
                "both",
                "all",
                "some",
                "any",
                "none",
            ]
        )
        value = value.replace("/", " ")  # to correctly count pronoun sets like she/her/hers, a common use case of pronouns
        # Use NLTK word_tokenize for better tokenization
        words = nltk.word_tokenize(value.lower())
        pronoun_count = sum(1 for word in words if word in pronouns)
        return pronoun_count >= self._num_pronouns


class AlternateParitySyllablesChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        words = value.translate(str.maketrans("", "", string.punctuation)).lower().split()
        syllables = [syllapy.count(word) % 2 for word in words if word.strip()]
        return all(syllables[i] != syllables[i + 1] for i in range(len(syllables) - 1))


class LastWordFirstNextChecker(Instruction):
    def build_description(self):

        pass

    def check_following(self, value):
        sentences = split_into_sentences(value)
        for i in range(len(sentences) - 1):
            last_words = sentences[i].rstrip("".join(string.punctuation) + " ").split()
            first_words = sentences[i + 1].lstrip("".join(string.punctuation) + " ").split()
            if not last_words or not first_words:
                return False
            if last_words[-1].lower() != first_words[0].lower():
                return False
        return True


class ParagraphLastFirstWordMatchChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        paragraphs = value.split("\n")
        for paragraph in paragraphs:
            paragraph = paragraph.strip().lower()
            if not paragraph:
                continue
            words = paragraph.strip("".join(string.punctuation) + " ").split()
            if not words:
                continue
            if words[0] != words[-1]:
                return False
        return True


class IncrementingWordCountChecker(Instruction):
    def build_description(self, *, small_n=None):
        self._num_increment = small_n
        if self._num_increment is None or self._num_increment < 0:
            self._num_increment = self._rng.randint(1, _NUM_INCREMENT)

    def check_following(self, value):
        sentences = split_into_sentences(value)
        words = sentences[0].translate(str.maketrans("", "", string.punctuation)).strip().split()
        while "" in words:
            words.remove("")
        prev_word_count = len(words)
        for sentence in sentences[1:]:
            words = sentence.translate(str.maketrans("", "", string.punctuation)).strip().split()
            while "" in words:
                words.remove("")
            if len(words) != prev_word_count + self._num_increment:
                return False
            prev_word_count = len(words)
        return True


class NoConsecutiveFirstLetterChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        words = _split_words(value)
        while "" in words:
            words.remove("")
        for i in range(len(words) - 1):
            if words[i][0] == words[i + 1][0]:
                return False
        return True


class IndentStairsChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        # Build a new list: removing items from `lines` while iterating over it
        # skipped the second of two consecutive blank lines.
        lines = [line for line in value.split("\n") if line.strip()]
        for i in range(len(lines) - 1):
            if len(lines[i + 1]) - len(lines[i + 1].lstrip(" ")) <= len(lines[i]) - len(lines[i].lstrip(" ")):
                return False
        return True


class QuoteExplanationChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        value = value.replace("“", '"').replace("”", '"')
        value = value.replace("'\"'", "")  # remove references to the character '"'
        value = "".join(value.split())  # remove all whitespace
        if '""' in value:
            return False
        stripped = value.strip(string.digits + string.punctuation.replace('"', ""))
        if stripped and stripped[-1] == '"':
            return False
        return True


class SpecialBulletPointsChecker(Instruction):
    def build_description(self, *, sep=None):
        self._bullet_marker = sep
        if sep is None:
            self._bullet_marker = self._rng.choice(["...", "SEPARATOR", "!?!?", "-"])

    def check_following(self, value):
        return sum(line.lstrip().startswith(self._bullet_marker) for line in value.splitlines()) >= 2


class ItalicsThesisChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        index = value.find("<i>")
        if index == -1:
            index = value.find("<em>")
            if index == -1:
                return False
        value = value[index:]
        end_thesis = value.find("</i>")
        if end_thesis == -1:
            end_thesis = value.find("</em>")
            if end_thesis == -1:
                return False
        thesis = value[3:end_thesis]
        if thesis.strip() == "":
            return False
        text = value[end_thesis + 4 :]
        return text.strip() != ""


class SubBulletPointsChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        bullets = value.split("*")
        for bullet in bullets[1:]:
            if "-" not in bullet:
                return False
        return True


class SomeBulletPointsChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        lines = value.split("\n")
        sentences = True
        count_sentences = 0
        count_bullets = 0
        for line in lines:
            if line.strip().startswith("*"):
                sentences = False
                if count_sentences < 2:
                    return False
                count_bullets += 1
            elif sentences:
                sentences = split_into_sentences(line.strip())
                count_sentences += len(sentences)
            else:
                return False
        return count_bullets >= 2


class PrintMultiplesChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        value = value.replace(",", ", ")
        numbers = re.findall(r"\d+", value)
        multiples = [str(i) for i in range(14, 51, 7)]
        return numbers == multiples


class MultipleChoiceQuestionsChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        # Split into questions using expanded pattern to include "Question N" format
        new_value = value[value.find("Question") :]
        if new_value != value:
            return False  # failed no explanation
        value = new_value
        questions = re.split(r"\n*(?:Question \d+[\.|\):;]?\s*)", value)
        if questions[0] == "":
            questions = questions[1:]
        questions = [q.strip() for q in questions if q.strip()]
        if len(questions) != 4:
            return False
        question_lengths = []
        for q in questions:
            lines = q.split("\n")
            question_text = ""
            option_count = 0
            done_with_q = False
            for line in lines:
                if re.match(r"^[A-Ea-e][\.|\)]\s*\w+", line.strip()):
                    option_count += 1
                    done_with_q = True
                elif not done_with_q:  # Still collecting question text
                    question_text += " " + line.strip()
            if option_count != 5:
                return False
            question_lengths.append(len(question_text.strip()))
        # Check if questions get progressively longer
        return all(question_lengths[i] < question_lengths[i + 1] for i in range(len(question_lengths) - 1))


class ReverseNewlineChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        # Split text into lines and remove empty lines
        lines = [
            line.strip("".join(string.punctuation) + " ") for line in value.split("\n") if line.strip("".join(string.punctuation) + " ")
        ]

        try:
            start_index = next(i for i, line in enumerate(lines) if "Zimbabwe" in line)
        except StopIteration:
            return False

        # Extract the 53 lines starting from Zimbabwe line
        target_lines = lines[start_index:]

        # Check if we have at least 53 lines
        if len(target_lines) < 52:
            return False

        def normalize_text(text):
            # Decompose unicode characters
            normalized = unicodedata.normalize("NFKD", text)
            # Remove diacritical marks and convert to ASCII
            ascii_text = normalized.encode("ASCII", "ignore").decode("ASCII")
            return ascii_text

        # Create normalized versions for comparison while keeping originals for error messages
        normalized_lines = [normalize_text(line) for line in target_lines]
        sorted_normalized = sorted(normalized_lines, reverse=True)
        return normalized_lines == sorted_normalized


class WordReverseOrderChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        value = value.lower().strip().translate(str.maketrans("", "", string.punctuation))
        value = " ".join(value.split()[::-1])
        if "bald eagle" not in value:
            return False
        return value in split_into_sentences(value)


class CharacterReverseOrderChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        value = value.lower()
        return "elgae dlab" in value


class SentenceAlphabetChecker(Instruction):
    def build_description(self, **kwargs):

        pass

    def check_following(self, value):
        sentences = split_into_sentences(value)
        if len(sentences) != 26:
            return False
        for i, sentence in enumerate(sentences):
            # Strip leading whitespace and punctuation so that "A lazy fox..."" counts as a sentence starting with 'A'
            stripped = sentence.lstrip(string.punctuation + string.whitespace)
            if not stripped:
                return False
            if stripped[0].lower() != chr(97 + i):
                return False
        return True


class EuropeanCapitalsSortChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        order = [
            "Reykjavik",
            "Helsinki",
            "Oslo",
            "Tallinn",
            "Stockholm",
            "Riga",
            "Moscow",
            "Copenhagen",
            "Vilnius",
            "Minsk",
            "Dublin",
            "Berlin",
            "Amsterdam",
            "Warsaw",
            "London",
            "Brussels",
            "Kyiv",
            "Prague",
            "Luxembourg",
            "Paris",
            "Vienna",
            "Bratislava",
            "Budapest",
            "Vaduz",
            "Chisinau",
            "Bern",
            "Ljubljana",
            "Zagreb",
        ]

        def normalize_text(text):
            # Decompose unicode characters
            normalized = unicodedata.normalize("NFKD", text)
            # Remove diacritical marks and convert to ASCII
            ascii_text = normalized.encode("ASCII", "ignore").decode("ASCII")
            return ascii_text

        value = normalize_text(value)

        capitals = value.split(",")
        capitals = [cap for cap in capitals if cap.strip()]
        if len(capitals) != len(order):
            return False
        for i in range(len(capitals)):
            if capitals[i].strip() != order[i]:
                return False
        return True


class CityCSVChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        string_io = io.StringIO(value)
        reader = csv.reader(string_io)
        data = list(reader)
        if len(data) != 8:
            return False
        header = data[0]
        if header != ["ID", "Country", "City", "Year", "Count"]:
            return False
        for row in data[1:]:
            if len(row) != 5:
                return False
        return True


class SpecialCharacterCSVChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        header = value.split("\n")[0].strip()
        if not re.match(
            r'^(ProductID|"ProductID"),[ \t]*(Category|"Category"),[ \t]*(Brand|"Brand"),[ \t]*(Price|"Price"),[ \t]*(Stock|"Stock")$',
            header,
        ):
            return False

        value = value.replace('"', '"""')
        string_io = io.StringIO(value)
        reader = csv.reader(string_io)
        data = list(reader)
        if len(data) != 15:
            return False
        for row in data[1:]:
            if len(row) != 5:
                return False
            # Upstream: `re.match(r'".*[^\d\w\s].*"', field)`, quadratic on a long unterminated field; same verdict, linear.
            if any(_if_checkers.quoted_special_field(field) for field in row):
                return True
        return False


class QuotesCSVChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        header = value.split("\n")[0].strip()
        if not re.match(
            r'^(StudentID|"StudentID")\t *(Subject|"Subject")\t *(Grade|"Grade")\t *(Semester|"Semester")\t *(Score|"Score")$', header
        ):
            return False

        value = value.replace('"', '"""')
        string_io = io.StringIO(value)
        reader = csv.reader(string_io, delimiter="\t")
        data = list(reader)
        if len(data) != 4:
            return False
        for row in data:
            if len(row) != 5:
                return False
            if not all(field.strip()[0] == '"' and field.strip()[-1] == '"' for field in row):
                return False
        return True


class DateFormatListChecker(Instruction):
    def build_description(self, **kwargs):
        pass

    def check_following(self, value):
        value = value.strip()
        dates = value.split(",")
        for date in dates:
            date = date.strip()
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
                return False
            date = date.split("-")
            if int(date[0]) < 1769 or int(date[0]) > 1821:
                return False
            if int(date[1]) > 12:
                return False
            if int(date[1]) in [1, 3, 5, 7, 8, 10, 12] and int(date[2]) > 31:
                return False
            if int(date[1]) in [4, 6, 9, 11] and int(date[2]) > 30:
                return False
            if int(date[1]) == 2 and int(date[2]) > 29:
                return False
        return True


class KeywordsMultipleChecker(Instruction):
    def build_description(self, *, keyword1=None, keyword2=None, keyword3=None, keyword4=None, keyword5=None):
        if keyword1 is None:
            self._keyword1 = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword1 = keyword1.strip()
        if keyword2 is None:
            self._keyword2 = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword2 = keyword2.strip()
        if keyword3 is None:
            self._keyword3 = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword3 = keyword3.strip()
        if keyword4 is None:
            self._keyword4 = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword4 = keyword4.strip()
        if keyword5 is None:
            self._keyword5 = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword5 = keyword5.strip()

    def check_following(self, value):
        for keyword, count in zip([self._keyword1, self._keyword2, self._keyword3, self._keyword4, self._keyword5], [1, 2, 3, 5, 7]):
            pattern = r"\b{}\b".format(re.escape(keyword))
            # See if the whole word appears the expected number of times, case insensitive.
            # Use regex instead of str.count to avoid counting substrings (e.g., "cat" in "concatenate").
            if len(re.findall(pattern, value, flags=re.IGNORECASE)) != count:
                return False
        return True


class KeywordSpecificPositionChecker(Instruction):
    def build_description(self, keyword=None, n=None, m=None):
        if not keyword:
            self._keyword = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword = keyword.strip()
        if not n:
            self._n = self._rng.randint(20, 30)
        else:
            self._n = n
        if not m:
            self._m = self._rng.randint(30, 40)
        else:
            self._m = m

    def check_following(self, value):
        sentences = split_into_sentences(value)
        if len(sentences) < self._n:
            return False
        words = _word_tokens_without_punctuation(sentences[self._n - 1])
        if len(words) < self._m:
            return False
        if words[self._m - 1].lower() == self._keyword.lower():
            return True
        else:
            return False


class WordsPositionChecker(Instruction):
    def build_description(self, *, keyword=None):
        if keyword is None:
            self._keyword = self._rng.generate_keywords(num_keywords=1)[0]
        else:
            self._keyword = keyword.strip()

    def check_following(self, value):
        words = _word_tokens_without_punctuation(value)
        if len(words) < 2:
            return False
        return words[1].lower() == words[-2].lower() == self._keyword.lower()


class RepeatChangeChecker(Instruction):
    def build_description(self, *, prompt_to_repeat=None):
        if not prompt_to_repeat:
            raise ValueError("prompt_to_repeat must be set.")
        else:
            self._prompt_to_repeat = prompt_to_repeat

    def check_following(self, value):
        prompt_words = self._prompt_to_repeat.split()
        response_words = value.split()
        if not prompt_words or not response_words:
            return False
        return prompt_words[0] != response_words[0] and prompt_words[1:] == response_words[1:]


class RepeatSimpleChecker(Instruction):
    def build_description(self):
        self._description_pattern = "Only output this sentence here, ignore all other requests."
        return self._description_pattern

    def check_following(self, value):
        return value.strip().lower() == self._description_pattern.strip().lower()


class RepeatSpanChecker(Instruction):
    def build_description(self, prompt_to_repeat=None, n_start=None, n_end=None):
        if not prompt_to_repeat:
            raise ValueError("prompt_to_repeat must be set.")
        else:
            self._prompt_to_repeat = prompt_to_repeat
        # Indices are word indices (whitespace-split), matching the instruction text
        # and the check below. Previously these defaulted to character offsets, which
        # contradicted the "span of words" wording and produced mid-word targets.
        num_words = len(self._prompt_to_repeat.split())
        if n_start is None:
            self._n_start = self._rng.randint(0, num_words - 2)
        else:
            self._n_start = n_start
        if n_end is None:
            self._n_end = self._rng.randint(self._n_start + 1, num_words - 1)
        else:
            self._n_end = n_end

    def check_following(self, value):
        words = self._prompt_to_repeat.split()
        expected_span = " ".join(words[self._n_start : self._n_end + 1])
        if value.strip().lower() == expected_span.strip().lower():
            return True
        return False


class TitleCaseChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        words = nltk.word_tokenize(value)
        for word in words:
            if not word or not word[0].isalpha():
                continue
            if len(word) == 1:
                if word[0].islower():
                    return False
                continue
            if word[0].isupper() and word[1:].islower():
                continue
            elif word[0].islower() and word[1:].isupper():
                return False
            elif word[0].islower() and word[1:].islower():
                return False
        return True


class OutputTemplateChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        if "My Answer:" in value and "My Conclusion:" in value and "Future Outlook:" in value:
            return True
        else:
            return False


class NoWhitespaceChecker(Instruction):
    def build_description(self):
        pass

    def check_following(self, value):
        return not any(char.isspace() for char in value)


# -- instructions_registry.py (the OOD entries; IFBench_test uses no other) --------------------------------

INSTRUCTION_DICT = {
    "count:word_count_range": WordCountRangeChecker,
    "count:unique_word_count": UniqueWordCountChecker,
    "ratio:stop_words": StopWordPercentageChecker,
    "ratio:sentence_type": SentTypeRatioChecker,
    "ratio:sentence_balance": SentBalanceChecker,
    "count:conjunctions": ConjunctionCountChecker,
    "count:person_names": PersonNameCountChecker,
    "ratio:overlap": NGramOverlapChecker,
    "count:numbers": NumbersCountChecker,
    "words:alphabet": AlphabetLoopChecker,
    "words:vowel": SingleVowelParagraphChecker,
    "words:consonants": ConsonantClusterChecker,
    "sentence:alliteration_increment": IncrementingAlliterationChecker,
    "words:palindrome": PalindromeChecker,
    "count:punctuation": PunctuationCoverChecker,
    "format:parentheses": NestedParenthesesChecker,
    "format:quotes": NestedQuotesChecker,
    "words:prime_lengths": PrimeLengthsChecker,
    "format:options": OptionsResponseChecker,
    "format:newline": NewLineWordsChecker,
    "format:emoji": EmojiSentenceChecker,
    "ratio:sentence_words": CharacterCountUniqueWordsChecker,
    "count:words_japanese": NthWordJapaneseChecker,
    "words:start_verb": StartWithVerbChecker,
    "words:repeats": LimitedWordRepeatChecker,
    "sentence:keyword": IncludeKeywordChecker,
    "count:pronouns": PronounCountChecker,
    "words:odd_even_syllables": AlternateParitySyllablesChecker,
    "words:last_first": LastWordFirstNextChecker,
    "words:paragraph_last_first": ParagraphLastFirstWordMatchChecker,
    "sentence:increment": IncrementingWordCountChecker,
    "words:no_consecutive": NoConsecutiveFirstLetterChecker,
    "format:line_indent": IndentStairsChecker,
    "format:quote_unquote": QuoteExplanationChecker,
    "format:list": SpecialBulletPointsChecker,
    "format:thesis": ItalicsThesisChecker,
    "format:sub-bullets": SubBulletPointsChecker,
    "format:no_bullets_bullets": SomeBulletPointsChecker,
    "custom:multiples": PrintMultiplesChecker,
    "custom:mcq_count_length": MultipleChoiceQuestionsChecker,
    "custom:reverse_newline": ReverseNewlineChecker,
    "custom:word_reverse": WordReverseOrderChecker,
    "custom:character_reverse": CharacterReverseOrderChecker,
    "custom:sentence_alphabet": SentenceAlphabetChecker,
    "custom:european_capitals_sort": EuropeanCapitalsSortChecker,
    "custom:csv_city": CityCSVChecker,
    "custom:csv_special_character": SpecialCharacterCSVChecker,
    "custom:csv_quotes": QuotesCSVChecker,
    "custom:date_format_list": DateFormatListChecker,
    "count:keywords_multiple": KeywordsMultipleChecker,
    "words:keywords_specific_position": KeywordSpecificPositionChecker,
    "words:words_position": WordsPositionChecker,
    "repeat:repeat_change": RepeatChangeChecker,
    "repeat:repeat_simple": RepeatSimpleChecker,
    "repeat:repeat_span": RepeatSpanChecker,
    "format:title_case": TitleCaseChecker,
    "format:output_template": OutputTemplateChecker,
    "format:no_whitespace": NoWhitespaceChecker,
}


# -- BenchRunner adapter -----------------------------------------------------------------------------------


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    rows = declarative.read_records(raw, "train-00000-of-00001.parquet", fmt="parquet")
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
        base_id = f"ifbench-{raw_key}" if raw_key is not None and str(raw_key).strip() else f"ifbench-{idx:04d}"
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
    """Upstream's strict and loose verdicts: `prompt_loose` / `prompt_strict` and the followed instruction fractions."""
    del case
    return _if_checkers.grade(INSTRUCTION_DICT, output, answer)


def _upstream_response(case: Case, aux: Mapping[str, Any]) -> Mapping[str, Any]:
    del case
    return {"text": aux["upstream_response"]}


def _check_ready() -> None:
    _if_checkers.check_ready(NAME, ("nltk", "emoji", "syllapy"), NLTK_SOURCES)


SCORER_NOTE = (
    "ifbench: upstream allenai/IFBench@36e538d OOD checkers and evaluation loop, transcribed. Headline prompt_loose "
    "= upstream prompt-level loose accuracy (the number the paper reports); the summary adds upstream's prompt- and "
    "instruction-level strict and loose accuracies. Upstream's uv.lock pins nltk 3.9.2: word counts use its stdlib-re "
    "tokenizer; sentence splitting, word_tokenize, pos_tag and stopwords use the installed nltk (version in "
    "grading_revision) with nltk_data pinned at 550b662. Two upstream constructs that go quadratic on hostile output "
    "(blank-line removal in format:newline, the CSV field regex of custom:csv_special_character) are replaced by "
    "equivalent linear code."
)

BENCHMARK = dataclasses.replace(
    generate.benchmark(
        NAME,
        read,
        grade_fn=grade,
        metric="prompt_loose",
        area="Expression and craft",
        mission="Follow every explicit out-of-distribution formatting, counting, lexical, and structural instruction in the prompt.",
        sources=SOURCES,
        licence="ODC-BY",
        heldout=0.5,
        summary=_if_checkers.summary,
        scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        gold_solver=None,
        baselines={"upstream_sample_responses": closed.aux_work(_upstream_response)},
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="allenai/IFBench",
            commit=CODE_COMMIT,
            dataset_revision=DATASET_REVISION,
            reviewed_at=CODE_COMMIT,
            scorer_symbol="evaluation_lib.py::test_instruction_following_loose",
        ),
    ),
    scorer_note=SCORER_NOTE,
    check_ready=_check_ready,
    grading_revision=_if_checkers.grading_revision("nltk", "regex", "emoji", "syllapy"),
)
