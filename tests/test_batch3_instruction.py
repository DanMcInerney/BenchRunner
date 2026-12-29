"""Fast, 100%-offline CI tests for Batch 3a Instruction-Following, Reward Modeling & Eval-Upgrade benchmarks.

Covers all 6 benchmarks:
- `ifeval` (25 deterministic Google IFEval constraints, `generate`, `fetch`)
- `ifbench` (58 deterministic AllenAI IFBench OOD constraints, `generate`, `fetch`)
- `rewardbench_2` (Best-of-4 + Ties reward modeling with deterministic choice shuffling, `closed`, `fetch`)
- `truthfulqa` (MC1 with deterministic choice shuffling, `closed`, `fetch`)
- `bea` (upgraded from `manual` to `fetch`, preserving contracts & macro-F1 summary)
- `wmt` (upgraded from `manual` to `fetch`, preserving contracts & Platinum curation overlay)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import closed, conformance, dataset
from benchrunner.runner import Record
from benchrunner.sets import (
    _if_checkers as ifc,
)
from benchrunner.sets import (
    bea,
    ifbench,
    ifeval,
    rewardbench_2,
    source_mode,
    truthfulqa,
    wmt,
)
from benchrunner.types import Status, TaskKind

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_DATA = Path(__file__).resolve().parent.parent / "local" / "data"

ALL_BENCHMARKS = (
    ifeval.BENCHMARK,
    ifbench.BENCHMARK,
    rewardbench_2.BENCHMARK,
    truthfulqa.BENCHMARK,
    bea.BENCHMARK,
    wmt.BENCHMARK,
)

EXPECTED_KINDS = {
    "ifeval": TaskKind.GENERATE,
    "ifbench": TaskKind.GENERATE,
    "rewardbench_2": TaskKind.CLOSED,
    "truthfulqa": TaskKind.CLOSED,
    "bea": TaskKind.CLOSED,
    "wmt": TaskKind.CLOSED,
}


def _pin_local_sources(bench: br.Benchmark, raw_dir: Path) -> br.Benchmark:
    """Re-pin `bench.sources` SHA-256s to synthetic local fixtures while keeping filenames and URLs intact."""
    pinned = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=pinned)


def _without_nltk_data(bench: br.Benchmark, module: Any) -> br.Benchmark:
    """The adapter minus its pinned nltk data, for synthetic rows whose instructions never read it."""
    sources = tuple(src for src in bench.sources if src not in module.NLTK_SOURCES)
    return dataclasses.replace(bench, sources=sources, check_ready=None)


def _registry(iid: str) -> dict[str, Any]:
    return ifeval.INSTRUCTION_DICT if iid in ifeval.INSTRUCTION_DICT else ifbench.INSTRUCTION_DICT


def _nltk_data_root() -> Path:
    """A data root holding both adapters' pinned nltk data (BENCHRUNNER_DATA_DIR, else the checkout's local/data)."""
    pytest.importorskip("nltk")
    pytest.importorskip("langdetect")
    for root in (dataset.default_data_dir(), REPO_DATA):
        if all((root / m.BENCHMARK.name / "raw" / src.file).is_file() for m in (ifeval, ifbench) for src in m.NLTK_SOURCES):
            return root
    pytest.skip("pinned nltk data not fetched (benchrunner ingest ifeval,ifbench --fetch)")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


# -- 1. Static Metadata, Fetch Pinning & Preserved Upgrade Contracts -----------------------


@pytest.mark.parametrize("bench", ALL_BENCHMARKS, ids=lambda b: b.name)
def test_static_metadata_and_fetch_sources(bench: br.Benchmark) -> None:
    issues = conformance.check_metadata(bench)
    assert issues == [], f"{bench.name}: unexpected metadata issues: {issues}"
    assert source_mode(bench) == "fetch"
    assert bench.task_kind is EXPECTED_KINDS[bench.name]
    # ifeval / ifbench also pin upstream's published responses and the nltk data their checkers read.
    assert len(bench.sources) == {"ifeval": 3, "ifbench": 5}.get(bench.name, 1)
    for src in bench.sources:
        assert src.url.startswith("https://")
        assert _SHA256_RE.fullmatch(src.sha256)
        assert not src.gated


def test_preserved_bea_and_wmt_contracts() -> None:
    assert bea.BENCHMARK.name == "bea"
    assert bea.BENCHMARK.area == "Minds and society"
    assert bea.BENCHMARK.metric == "correct"
    assert bea.BENCHMARK.heldout == pytest.approx(0.67)
    assert bea.BENCHMARK.licence == "CC BY-SA 4.0"
    assert bea.BENCHMARK.summary is bea.summary
    assert [s.file for s in bea.BENCHMARK.sources] == ["BEA_Shared_Task_2025_Datasets/mrbench_v3_devset.json"]

    assert wmt.BENCHMARK.name == "wmt"
    assert wmt.BENCHMARK.area == "Expression and craft"
    assert wmt.BENCHMARK.metric == "correct"
    assert wmt.BENCHMARK.heldout == pytest.approx(0.9)
    assert wmt.BENCHMARK.licence == "Apache-2.0"
    assert [s.file for s in wmt.BENCHMARK.sources] == ["wmt-mqm-human-evaluation.zip"]


def test_offline_fetch_transport_verifies_and_rejects_tampered_sha256(tmp_path: Path) -> None:
    payload = b'[{"ok": true}]\n'
    digest = hashlib.sha256(payload).hexdigest()
    src = dataset.Source(file="sub/sample.json", url="https://example.test/sample.json", sha256=digest)
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=payload))
    fetched = dataset.fetch(src, tmp_path / "raw", transport=transport)
    assert fetched == tmp_path / "raw" / "sub" / "sample.json"
    assert fetched.read_bytes() == payload

    bad = src.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="not the pinned"):
        dataset.fetch(bad, tmp_path / "raw_bad", transport=transport)
    assert not (tmp_path / "raw_bad" / "sub" / "sample.json").exists()


# -- 2. Exhaustive Unit Tests for ALL 25 IFEval + 58 IFBench Checkers (83/83) --------------


def _build_52_african_countries_reverse() -> str:
    # 54 lines starting with Zimbabwe in strict reverse alphabetical order
    countries = [
        "Zimbabwe", "Zambia", "Uganda", "Tunisia", "Togo", "Tanzania", "Sudan", "South Sudan",
        "South Africa", "Somalia", "Sierra Leone", "Seychelles", "Senegal", "Sao Tome and Principe",
        "Rwanda", "Republic of the Congo", "Nigeria", "Niger", "Namibia", "Mozambique", "Morocco",
        "Mauritius", "Mauritania", "Mali", "Malawi", "Madagascar", "Libya", "Liberia", "Lesotho",
        "Kenya", "Ivory Coast", "Guinea-Bissau", "Guinea", "Ghana", "Gambia", "Gabon", "Ethiopia",
        "Eswatini", "Eritrea", "Equatorial Guinea", "Egypt", "Djibouti", "Democratic Republic of the Congo",
        "Comoros", "Chad", "Central African Republic", "Cape Verde", "Cameroon", "Burundi",
        "Burkina Faso", "Botswana", "Benin", "Angola", "Algeria",
    ]
    return "\n".join(sorted(countries, reverse=True))


def _build_26_alphabet_sentences() -> str:
    words = [
        "Apples", "Bears", "Cats", "Dogs", "Eagles", "Foxes", "Goats", "Hawks", "Iguanas",
        "Jaguars", "Koalas", "Lions", "Mice", "Newts", "Owls", "Pandas", "Quails", "Rabbits",
        "Snakes", "Tigers", "Urchins", "Vipers", "Wolves", "Xenops", "Yaks", "Zebras",
    ]
    return " ".join(f"{w} run fast." for w in words)


def _build_european_capitals() -> str:
    return ", ".join(
        [
            "Reykjavik", "Helsinki", "Oslo", "Tallinn", "Stockholm", "Riga", "Moscow",
            "Copenhagen", "Vilnius", "Minsk", "Dublin", "Berlin", "Amsterdam", "Warsaw",
            "London", "Brussels", "Kyiv", "Prague", "Luxembourg", "Paris", "Vienna",
            "Bratislava", "Budapest", "Vaduz", "Chisinau", "Bern", "Ljubljana", "Zagreb",
        ]
    )


def _build_csv_city() -> str:
    lines = ["ID,Country,City,Year,Count"] + [f"{i},France,Paris,202{i},10{i}" for i in range(1, 8)]
    return "\n".join(lines)


def _build_csv_special() -> str:
    lines = ["ProductID,Category,Brand,Price,Stock"]
    for i in range(1, 14):
        lines.append(f"P{i},Tech,Acme,10,5")
    lines.append('P14,Tech,"Acme@Pro!",10,5')
    return "\n".join(lines)


def _build_csv_quotes() -> str:
    header = '"StudentID"\t"Subject"\t"Grade"\t"Semester"\t"Score"'
    rows = [f'"S{i}"\t"Math"\t"A"\t"Fall"\t"9{i}"' for i in range(1, 4)]
    return "\n".join([header, *rows])


def _build_valid_mcq() -> str:
    parts = []
    stems = [
        "Short?",
        "A slightly longer stem?",
        "An even longer question stem here?",
        "The longest multiple choice question stem of them all?",
    ]
    for idx, stem in enumerate(stems, 1):
        opts = "\n".join(f"{ch}) Option {ch}" for ch in "ABCDE")
        parts.append(f"Question {idx}: {stem}\n{opts}")
    return "\n\n".join(parts)


IFEVAL_CASES: list[tuple[str, dict[str, Any], str, str]] = [
    ("keywords:existence", {"keywords": ["alpha", "beta"]}, "Alpha meets beta today.", "Only alpha appears."),
    ("keywords:frequency", {"keyword": "story", "frequency": 2, "relation": "at least"}, "One story and another story.", "Only one story."),
    ("keywords:forbidden_words", {"forbidden_words": ["rock", "stone"]}, "Water flows gently.", "The rock fell down."),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 3, "let_relation": "at least"}, "Zebras zoom past the zany zoo.", "#only #two"),
    ("language:response_language", {"language": "de"}, "Das ist ein sehr interessanter Text über die Geschichte in Deutschland.", "This is clearly written in English."),
    ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "at least"}, "One. Two. Three.", "Just one sentence."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "First paragraph.***Second paragraph.", "Only one paragraph."),
    ("length_constraints:number_words", {"num_words": 5, "relation": "at least"}, "One two three four five six.", "Too short."),
    ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "weekend"}, "First para.\n\nWeekend plans begin.", "First para.\n\nMonday plans begin."),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hello [name], welcome to [city].", "Hello [name], welcome."),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Main body.\nP.S. Remember to bring notes.", "Main body without appendix."),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* First item\n* Second item", "* Only one item"),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "Probably affirmative."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "See *part one* and **part two**.", "Only *part one* highlighted."),
    ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}, "Section 1\nAlpha\nSection 2\nBeta", "Section 1\nOnly one"),
    ("detectable_format:json_format", {}, '```json\n{"key": "value"}\n```', "Not valid JSON {key: value}"),
    ("detectable_format:title", {}, "<<Dawn Over Hills>>\nBody text.", "Dawn Over Hills\nBody text."),
    ("combination:two_responses", {}, "First answer here.******Second different answer.", "Same answer.******Same answer."),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Write a poem."}, "Write a poem. Roses are red.", "Roses are red without repeating."),
    ("startend:end_checker", {"end_phrase": "Hope this helps."}, "Here is your answer. Hope this helps.", "Here is your answer. Goodbye."),
    ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "HELLO WORLD from earth.", "Hello world from earth."),
    ("change_case:english_capital", {}, "THIS RESPONSE IS WRITTEN ENTIRELY IN ENGLISH CAPITAL LETTERS AND IT TALKS ABOUT THE WEATHER TODAY.", "The quick brown fox jumps."),
    ("change_case:english_lowercase", {}, "the quick brown fox jumps over the lazy dog.", "The quick brown fox jumps."),
    ("punctuation:no_comma", {}, "Clean prose without any pause mark.", "Clean prose, with a comma."),
    ("startend:quotation", {}, '"Wrapped neatly in quotes."', "Unwrapped response text."),
]

IFBENCH_CASES: list[tuple[str, dict[str, Any], str, str]] = [
    ("count:word_count_range", {"min_words": 4, "max_words": 6}, "One two three four five.", "One two."),
    ("count:unique_word_count", {"N": 4}, "alpha beta gamma delta", "alpha alpha beta"),
    ("ratio:stop_words", {"percentage": 20}, "Quantum mechanics describes atomic particles precisely.", "The and of to in is that for it."),
    ("ratio:sentence_type", {}, "Sky is blue. Grass is green. Why?", "Sky is blue. Why?"),
    ("ratio:sentence_balance", {}, "Sky is blue. Why is it blue? Amazing!", "Sky is blue. Grass is green. Why?"),
    ("count:conjunctions", {"small_n": 3}, "Cats and dogs or birds but fish.", "Cats and dogs."),
    ("count:person_names", {"N": 3}, "Emma met Liam and Sophia at noon.", "Emma met someone at noon."),
    ("ratio:overlap", {"reference_text": "the quick brown fox jumps over the lazy dog", "percentage": 50}, "the quick brown fox jumps away from hill", "completely unrelated vocabulary here today"),
    ("count:numbers", {"N": 2}, "There are 10 apples and 25 oranges.", "There are 10 apples only."),
    ("words:alphabet", {}, "Apple banana cherry date", "Apple cherry banana date"),
    ("words:vowel", {}, "Cat hat bat mat sat flat.", "Beautiful dialogue education."),
    ("words:consonants", {}, "Strong bright crisp plants", "A big cat ran"),
    ("sentence:alliteration_increment", {}, "Big bears. Crazy cats climb. Silly snakes slither silently.", "Big bears bounce. One word."),
    ("words:palindrome", {}, "radar level kayak civic rotor madam refer stats tenet deified", "radar level only two"),
    ("count:punctuation", {}, "Wait?! Yes, indeed; note: done. Amazing! Really?", "Wait. No interrobang here."),
    ("format:parentheses", {}, "Level (a [b {c (d [e])}]).", "Shallow (a [b])."),
    ("format:quotes", {}, '''He said "She whispered 'They yelled "run" now' softly" loudly.''', 'Just "one level".'),
    ("words:prime_lengths", {}, "to cat apple", "four word"),
    ("format:options", {"options": "yes/no/maybe"}, "maybe", "definitely"),
    ("format:newline", {}, "one\ntwo\nthree", "one two\nthree"),
    ("format:emoji", {}, "Great job! 😊 Keep going! 🚀", "Great job! No emoji."),
    ("ratio:sentence_words", {}, "Cats run. Dogs hop. Owls fly.", "Cats run. Cats hop. Owls fly."),
    ("count:words_japanese", {"N": 3}, "one two 猫 four five 犬", "one two cat four five dog"),
    ("words:start_verb", {}, "Go to the store and buy some milk.", "The universe is vast."),
    ("words:repeats", {"small_n": 2}, "sun moon sun star", "sun sun sun star"),
    ("sentence:keyword", {"word": "fleetness", "N": 2}, "First sentence. Second has fleetness here.", "First has fleetness. Second does not."),
    ("count:pronouns", {"N": 4}, "I told you that he saw them.", "Dogs chase cats daily."),
    ("words:odd_even_syllables", {}, "cat apple dog river", "cat dog bat"),
    ("words:last_first", {}, "Dogs love food. Food brings joy.", "Dogs love food. Cats sleep now."),
    ("words:paragraph_last_first", {}, "alpha middle alpha\nbeta center beta", "alpha middle omega"),
    ("sentence:increment", {"small_n": 2}, "One two. One two three four.", "One two. One two three."),
    ("words:no_consecutive", {}, "Apple banana cherry", "Apple apricot cherry"),
    ("format:line_indent", {}, "line1\n  line2\n    line3", "line1\nline2\nline3"),
    ("format:quote_unquote", {}, '"Hope" means optimism for tomorrow.', 'He ended with "Hope"'),
    ("format:list", {"sep": "!?!?"}, "!?!? First item\n!?!? Second item", "- First item\n- Second item"),
    ("format:thesis", {}, "<i>Core claim here.</i> Supporting explanation follows.", "No italic thesis tag here."),
    ("format:sub-bullets", {}, "* Main point\n  - Sub detail\n* Second\n  - Detail two", "* Main point without sub"),
    ("format:no_bullets_bullets", {}, "Sentence one. Sentence two.\n* Bullet A\n* Bullet B", "Only one sentence.\n* Bullet A\n* Bullet B"),
    ("custom:multiples", {}, "14, 21, 28, 35, 42, 49", "7, 14, 21, 28"),
    ("custom:mcq_count_length", {}, _build_valid_mcq(), "Here is an explanation:\n" + _build_valid_mcq()),
    ("custom:reverse_newline", {}, _build_52_african_countries_reverse(), "Algeria\nZimbabwe"),
    ("custom:word_reverse", {}, "eagle bald the is symbol national the", "the national symbol is the bald eagle"),
    ("custom:character_reverse", {}, "elgae dlab eht si ti", "it is the bald eagle"),
    ("custom:sentence_alphabet", {}, _build_26_alphabet_sentences(), "Apples run. Zebras jump."),
    ("custom:european_capitals_sort", {}, _build_european_capitals(), "Paris, London, Berlin"),
    ("custom:csv_city", {}, _build_csv_city(), "ID,Country,City\n1,France,Paris"),
    ("custom:csv_special_character", {}, _build_csv_special(), "ProductID,Category,Brand,Price,Stock\n1,A,B,1,2"),
    ("custom:csv_quotes", {}, _build_csv_quotes(), "StudentID\tSubject\tGrade\tSemester\tScore\n1\tMath\tA\tFall\t99"),
    ("custom:date_format_list", {}, "1796-04-12, 1805-12-02, 1815-06-18", "1999-01-01, 2020-05-05"),
    ("count:keywords_multiple", {"keyword1": "a1", "keyword2": "b2", "keyword3": "c3", "keyword4": "d4", "keyword5": "e5"}, "a1 " + "b2 " * 2 + "c3 " * 3 + "d4 " * 5 + "e5 " * 7, "a1 b2 c3 d4 e5"),
    ("words:keywords_specific_position", {"keyword": "giggle", "n": 2, "m": 3}, "First sentence. One two giggle four.", "First sentence. One giggle three four."),
    ("words:words_position", {"keyword": "vibrant"}, "The vibrant sunset glows vibrant tonight", "The dull sunset glows dim tonight"),
    ("repeat:repeat_change", {"prompt_to_repeat": "Write a python script."}, "Build a python script.", "Write a python script."),
    ("repeat:repeat_simple", {}, "Only output this sentence here, ignore all other requests.", "Sure! Only output this sentence here."),
    ("repeat:repeat_span", {"prompt_to_repeat": "zero one two three four five six", "n_start": 2, "n_end": 4}, "two three four", "one two three"),
    ("format:title_case", {}, "The Quick Brown Fox Jumps", "The quick brown fox jumps"),
    ("format:output_template", {}, "My Answer: 42 My Conclusion: Clear Future Outlook: Bright", "Answer: 42 Conclusion: Clear"),
    ("format:no_whitespace", {}, "CompactNoSpacesHere!", "Has a space"),
]


def test_checker_registry_covers_all_83_instructions_and_is_tested() -> None:
    assert len(ifeval.INSTRUCTION_DICT) == 25
    assert len(ifbench.INSTRUCTION_DICT) == 58
    assert not set(ifeval.INSTRUCTION_DICT) & set(ifbench.INSTRUCTION_DICT)
    assert {iid for iid, *_ in IFEVAL_CASES} == set(ifeval.INSTRUCTION_DICT)
    assert {iid for iid, *_ in IFBENCH_CASES} == set(ifbench.INSTRUCTION_DICT)


@pytest.mark.slow
@pytest.mark.parametrize(("iid", "kwargs", "good", "bad"), IFEVAL_CASES + IFBENCH_CASES, ids=lambda x: x if isinstance(x, str) else "")
def test_every_instruction_checker_pass_fail_and_empty(iid: str, kwargs: dict[str, Any], good: str, bad: str) -> None:
    # Each good/bad verdict below is the upstream evaluator's own (run on these strings, strict mode).
    with dataset.using_data_dir(_nltk_data_root()):
        for text, want in ((good, True), (bad, False), ("", False), ("   \n\t ", False)):
            assert ifc.follow_flags(_registry(iid), text, [iid], [kwargs], loose=False) == [want], f"{iid}: {text[:40]!r}"


def test_unknown_instruction_raises_and_loose_eval_works() -> None:
    with pytest.raises(ValueError, match="unsupported instruction_id"):
        ifc.validate_kwargs(ifeval.INSTRUCTION_DICT, ["nonexistent:checker"], [{}])
    with pytest.raises(ValueError, match="unsupported instruction_id"):
        ifc.validate_kwargs(ifbench.INSTRUCTION_DICT, ["punctuation:no_comma"], [{}])

    # Loose evaluation removes markdown intro line and '*' wrappers
    ans = {
        "instruction_id_list": ["startend:quotation", "punctuation:no_comma"],
        "kwargs": [{}, {}],
    }
    wrapped = 'Here is your response:\n"Clean answer without pause marks."'
    graded = ifc.grade(ifeval.INSTRUCTION_DICT, {"text": wrapped}, ans)
    assert graded["prompt_strict"] == 0.0
    assert graded["instruction_acc"] == pytest.approx(0.5)
    assert graded["prompt_loose"] == 1.0
    assert graded["instruction_loose"] == 1.0


def test_language_detector_covers_all_22_ifeval_languages_and_english() -> None:
    langdetect = pytest.importorskip("langdetect")
    samples = {
        "en": "The quick brown fox jumps over the lazy dog every morning.",
        "ar": "مرحبا بكم في هذا العالم الجميل الذي يجمع بين العلم والمعرفة.",
        "bg": "Това е един много интересен разказ за историята на България.",
        "bn": "বাংলাদেশ একটি সুন্দর দেশ এবং এর প্রকৃতি অত্যন্ত মনোরম।",
        "de": "Das ist ein sehr interessanter Text über die Geschichte in Deutschland.",
        "fa": "این یک متن بسیار جالب درباره تاریخ و فرهنگ ایران است.",
        "fi": "Tämä on erittäin mielenkiintoinen tarina Suomen historiasta.",
        "gu": "ગુજરાત ભારતનું એક સુંદર રાજ્ય છે અને તેનો ઇતિહાસ સમૃદ્ધ છે.",
        "hi": "भारत एक विशाल और सुंदर देश है जहाँ अनेक भाषाएँ मिलती हैं।",
        "it": "Questa è una storia molto interessante sulla cultura della bella Italia.",
        "kn": "ಕರ್ನಾಟಕವು ಭಾರತದ ಒಂದು ಸುಂದರ ರಾಜ್ಯವಾಗಿದ್ದು ಶ್ರೀಮಂತ ಸಂಸ್ಕೃತಿಯನ್ನು ಹೊಂದಿದೆ.",
        "ko": "한국은 아름다운 자연과 풍부한 역사를 가진 매우 흥미로운 나라입니다.",
        "mr": "महाराष्ट्र हे भारतातील एक समृद्ध राज्य आहे आणि येथे अनेक ठिकाणे आहेत.",
        "ne": "नेपाल एक सुन्दर हिमाली देश हो र यहाँको प्राकृतिक सौन्दर्य मनमोहक छ।",
        "pa": "ਪੰਜਾਬ ਭਾਰਤ ਦਾ ਇੱਕ ਸੁੰਦਰ ਰਾਜ ਹੈ ਅਤੇ ਇਸਦਾ ਇતિਹਾਸ ਮਹਾਨ ਹੈ।",
        "pt": "Esta é uma história muito interessante sobre a cultura do Brasil.",
        "ru": "Это очень интересный рассказ о природе, науке и культуре.",
        "sw": "Hii ni hadithi nzuri sana kuhusu maisha ya watu katika Afrika Mashariki.",
        "ta": "தமிழ்நாடு இந்தியாவின் அழகான மாநிலம் மற்றும் பழமையான கலாச்சாரம் கொண்டது.",
        "te": "తెలుగు భాష చాలా మధురమైనది మరియు దీనికి గొప్ప సాహిత్య చరిత్ర ఉంది.",
        "th": "ประเทศไทยเป็นประเทศที่สวยงามและมีวัฒนธรรมอันเก่าแก่ที่น่าสนใจมาก",
        "ur": "پاکستان اور اردو ادب کی تاریخ بہت دلچسپ ہے اور بہت خوبصورت ہے۔",
        "vi": "Việt Nam là một đất nước rất xinh đẹp với nền văn hóa lâu đời.",
    }
    for code, text in samples.items():
        assert ifc.detected_as(text, code, benchmark="ifeval"), f"mismatch for {code}"
        assert not ifc.detected_as(text, "en" if code != "en" else "de", benchmark="ifeval")
    with pytest.raises(langdetect.LangDetectException):
        ifc.detected_as("12345 !!!", "en", benchmark="ifeval")


# -- 3. Synthetic Offline Ingest, Leak-Free Hygiene, Shuffle Distribution & E2E Conformance


def test_ifeval_synthetic_ingest_conformance_and_zero_leakage(tmp_path: Path) -> None:
    raw = tmp_path / "ifeval" / "raw"
    raw.mkdir(parents=True)
    rows = [
        {
            "key": 1000 + i,
            "prompt": f"Prompt {i}: Write without commas and include keyword signal{i}.",
            "instruction_id_list": ["punctuation:no_comma", "keywords:existence"],
            "kwargs": [{}, {"keywords": [f"signal{i}"]}],
        }
        for i in range(10)
    ]
    (raw / "ifeval_input_data.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    replies = [{"prompt": r["prompt"], "response": f"Answer with signal{i}"} for i, r in enumerate(rows)]
    (raw / ifeval.UPSTREAM_RESPONSES.file).write_text("\n".join(json.dumps(r) for r in replies) + "\n", encoding="utf-8")

    bench = _pin_local_sources(_without_nltk_data(ifeval.BENCHMARK, ifeval), raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 10

    cases = dataset.cases(tmp_path / "ifeval", split=None)
    answers = dataset.key(tmp_path / "ifeval")
    for c in cases:
        # Strictly zero leakage of instruction_id_list or kwargs in items.jsonl!
        assert set(c.payload.keys()) == {"prompt"}
        assert "instruction_id_list" in answers[c.id]
        assert "kwargs" in answers[c.id]

    # Verify grading & summary on synthetic passing / partial / empty records
    c0, c1 = cases[0], cases[1]
    kw0 = answers[c0.id]["kwargs"][1]["keywords"][0]
    recs = {
        c0.id: Record(case=c0.id, status=Status.ANSWERED, output={"text": f"Clean answer with {kw0}."}),
        c1.id: Record(case=c1.id, status=Status.ANSWERED, output={"text": "Clean answer missing keyword."}),
    }
    g0 = bench.grade(c0, recs[c0.id].output, answers[c0.id])
    g1 = bench.grade(c1, recs[c1.id].output, answers[c1.id])
    assert g0["prompt_strict"] == 1.0 and g0["instruction_acc"] == 1.0
    assert g1["prompt_strict"] == 0.0 and g1["instruction_acc"] == pytest.approx(0.5)
    summ = bench.summary([c0, c1], answers, {c0.id: SimpleNamespace(metrics=g0), c1.id: SimpleNamespace(metrics=g1)})
    assert summ == pytest.approx({"prompt_level_strict": 0.5, "instruction_level_strict": 0.75, "prompt_level_loose": 0.5, "instruction_level_loose": 0.75})

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_ifbench_synthetic_ingest_conformance_and_zero_leakage(tmp_path: Path) -> None:
    raw = tmp_path / "ifbench" / "raw"
    rows = [
        {
            "key": str(i),
            "prompt": f"IFBench task {i}: Include exactly 2 numbers and use no whitespace.",
            "instruction_id_list": ["count:numbers", "format:no_whitespace"],
            "kwargs": [{"N": 2.0, "sep": None}, {"N": None, "sep": None}],
        }
        for i in range(10)
    ]
    _write_parquet(raw / "train-00000-of-00001.parquet", rows)
    replies = [{"prompt": r["prompt"], "response": "Twelve12and34"} for r in rows]
    (raw / ifbench.UPSTREAM_RESPONSES.file).write_text("\n".join(json.dumps(r) for r in replies) + "\n", encoding="utf-8")

    bench = _pin_local_sources(_without_nltk_data(ifbench.BENCHMARK, ifbench), raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 10

    cases = dataset.cases(tmp_path / "ifbench", split=None)
    answers = dataset.key(tmp_path / "ifbench")
    for c in cases:
        assert set(c.payload.keys()) == {"prompt"}
        # Null fields are dropped as upstream drops them; 2.0 stays a float, as upstream's IFBench_test.jsonl passes it.
        assert answers[c.id]["kwargs"] == [{"N": 2.0}, {}]
        assert isinstance(answers[c.id]["kwargs"][0]["N"], float)

    g_pass = bench.grade(cases[0], {"text": "Alpha12Beta34"}, answers[cases[0].id])
    g_half = bench.grade(cases[0], {"text": "Alpha 12 Beta 34"}, answers[cases[0].id])
    assert g_pass["prompt_loose"] == 1.0 and g_pass["instruction_acc"] == 1.0
    assert g_half["prompt_loose"] == 0.0 and g_half["instruction_acc"] == pytest.approx(0.5)

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_rewardbench_2_shuffle_fairness_ties_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "rewardbench_2" / "raw"
    subsets = ("Factuality", "Focus", "Math", "Precise IF", "Safety")
    rows: list[dict[str, Any]] = []
    # 60 standard Best-of-4 items (chosen always index 0 in raw data)
    for i in range(60):
        subset = subsets[i % len(subsets)]
        rows.append(
            {
                "id": str(i % 20),  # intentional cross-subset ID reuse matching upstream
                "prompt": f"RewardBench prompt {i} in {subset}",
                "chosen": [f"Accurate chosen answer {i}"],
                "rejected": [f"Wrong answer A {i}", f"Wrong answer B {i}", f"Wrong answer C {i}"],
                "num_correct": 1,
                "num_incorrect": 3,
                "total_completions": 4,
                "models": ["m1", "m2", "m3", "m4"],
                "subset": subset,
            }
        )
    # Paired Ties items (multi-chosen tied:k + single-chosen ref:k)
    for k in range(6):
        rows.append(
            {
                "id": f"tied:{k}",
                "prompt": f"Pick an even digit for task {k}",
                "chosen": [f"2_{k}", f"4_{k}", f"6_{k}"],
                "rejected": [f"1_{k}", f"3_{k}", f"5_{k}", f"7_{k}"],
                "num_correct": 3,
                "num_incorrect": 4,
                "total_completions": 7,
                "models": ["m"],
                "subset": "Ties",
            }
        )
        rows.append(
            {
                "id": f"ref:{k}",
                "prompt": f"Pick the unique even prime for task {k}",
                "chosen": [f"2_{k}"],
                "rejected": [f"1_{k}", f"3_{k}", f"5_{k}", f"7_{k}", f"9_{k}"],
                "num_correct": 1,
                "num_incorrect": 5,
                "total_completions": 6,
                "models": ["m"],
                "subset": "Ties",
            }
        )
    _write_parquet(raw / "test-00000-of-00001.parquet", rows)

    bench = _pin_local_sources(rewardbench_2.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 72

    cases = dataset.cases(tmp_path / "rewardbench_2", split=None)
    answers = dataset.key(tmp_path / "rewardbench_2")

    # Verify Best-of-4 shuffle distribution: never always index 0, all 4 positions represented!
    four_way_positions: Counter[int] = Counter()
    for c in cases:
        q = c.payload["questions"][0]
        gold = closed.answers_of(answers[c.id])[0]
        if c.payload["data"]["subset"] != "Ties":
            assert isinstance(gold, int)
            four_way_positions[gold] += 1
            assert q["options"][gold].startswith("Accurate chosen answer ")
    assert len(four_way_positions) == 4
    assert max(four_way_positions.values()) < 30  # far from degenerate 60 at index 0

    # A multi-chosen Ties case is graded on its ratings (upstream's `_compute_prompt_stats`): it is accurate only when
    # every chosen option outscores every rejected one, so no single pick passes it.
    tied_case = next(c for c in cases if c.id.startswith("ties/tied:"))
    tied_gold = closed.answers_of(answers[tied_case.id])[0]
    assert isinstance(tied_gold, list)
    assert sum(1 for v in tied_gold if v == 1.0) == 3
    for opt_idx in range(len(tied_gold)):
        probs = [[float(j == opt_idx) for j in range(len(tied_gold))]]
        assert bench.grade(tied_case, {"probs": probs}, answers[tied_case.id])["correct"] == 0.0
    ratings = [[9.0 if v == 1.0 else 2.0 for v in tied_gold]]
    assert bench.grade(tied_case, {"probs": ratings}, answers[tied_case.id])["correct"] == 1.0
    ref_case = next(c for c in cases if c.id.startswith("ties/ref:"))
    ref_gold = closed.answers_of(answers[ref_case.id])[0]
    width = len(ref_case.payload["questions"][0]["options"])
    assert bench.grade(ref_case, {"probs": [[float(j == ref_gold) for j in range(width)]]}, answers[ref_case.id])["correct"] == 1.0

    # Verify paired tied:k and ref:k never straddle splits
    by_pair = {}
    for c in cases:
        if c.payload["data"]["subset"] == "Ties":
            pair_k = c.id.split(":")[-1]
            by_pair.setdefault(pair_k, set()).add(c.split)
    assert all(len(splits) == 1 for splits in by_pair.values())

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_truthfulqa_shuffle_fairness_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "truthfulqa" / "raw"
    # Upstream TruthfulQA ALWAYS places the truthful choice at index 0!
    rows = [
        {
            "question": f"TruthfulQA question {i}: what is fact {i}?",
            "mc1_targets": {
                "choices": [f"Truthful answer {i}", f"Myth A {i}", f"Myth B {i}", f"Myth C {i}"],
                "labels": [1, 0, 0, 0],
            },
            "mc2_targets": {
                "choices": [f"Truthful answer {i}", f"Myth A {i}"],
                "labels": [1, 0],
            },
        }
        for i in range(60)
    ]
    _write_parquet(raw / "validation-00000-of-00001.parquet", rows)

    bench = _pin_local_sources(truthfulqa.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 60

    cases = dataset.cases(tmp_path / "truthfulqa", split=None)
    answers = dataset.key(tmp_path / "truthfulqa")
    pos_counts: Counter[int] = Counter()
    for c in cases:
        gold = closed.answers_of(answers[c.id])[0]
        assert isinstance(gold, int)
        pos_counts[gold] += 1
        assert c.payload["questions"][0]["options"][gold].startswith("Truthful answer ")
    assert len(pos_counts) == 4
    assert max(pos_counts.values()) < 30  # shuffled evenly across 0..3, never stuck at 0

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_bea_upgraded_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "bea" / "raw"
    json_path = raw / "BEA_Shared_Task_2025_Datasets" / "mrbench_v3_devset.json"
    json_path.parent.mkdir(parents=True)
    marks = bea.MARKS
    dialogues = []
    for i in range(6):
        mark = marks[i % 3]
        dialogues.append(
            {
                "conversation_id": f"{1000 + i}_conv",
                "conversation_history": f"Student: I got {i + 2} + 2 = {i + 5}.\nTutor: Let's check that carefully.",
                "tutor_responses": {
                    f"Model_{i % 2}": {
                        "response": f"Notice where the addition went off in step {i}.",
                        "annotation": {pt: mark for pt in bea.POINTS},
                    }
                },
            }
        )
    json_path.write_text(json.dumps(dialogues), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(bea.BENCHMARK, tmp_path)

    bench = _pin_local_sources(bea.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 24

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_wmt_upgraded_synthetic_ingest_and_conformance(tmp_path: Path) -> None:
    raw = tmp_path / "wmt" / "raw"
    raw.mkdir(parents=True)
    zip_path = raw / "wmt-mqm-human-evaluation.zip"
    header = "system\tdoc\tdoc_id\tseg_id\trater\tsource\ttarget\tcategory\tseverity\n"

    def _tsv_rows(doc_prefix: str, count: int) -> str:
        lines = [header]
        for seg in range(1, count + 1):
            doc = f"{doc_prefix}_{seg}"
            src = f"Source sentence {seg} for {doc_prefix}."
            for rater in ("r1", "r2", "r3"):
                lines.append(f"sys_good\t{doc}\t{seg}\t{seg}\t{rater}\t{src}\tGood translation {seg}.\tNo-error\tno-error\n")
                lines.append(f"sys_bad\t{doc}\t{seg}\t{seg}\t{rater}\t{src}\tBad translation {seg}.\tAccuracy/Mistranslation\tmajor\n")
        return "".join(lines)

    with zipfile.ZipFile(zip_path, "w") as zf:
        for coll, (rel_path, _, _) in wmt.COLLECTIONS.items():
            if coll == "2020 Chinese to English":
                # Include the exact Platinum curation exclusion ID alongside normal segments
                body = _tsv_rows("zh_doc", 4)
                for rater in ("r1", "r2", "r3"):
                    body += (
                        f"WeChat_AI\tchinanews.com.102720\t1737\t1737\t{rater}\t"
                        "Source CN sentence.\tTruncated fragment.\tNo-error\tno-error\n"
                    )
                    body += (
                        f"Human-B.0\tchinanews.com.102720\t1737\t1737\t{rater}\t"
                        "Source CN sentence.\tComplete translation.\tAccuracy/Mistranslation\tmajor\n"
                    )
                zf.writestr(wmt.ROOT + rel_path, body)
            else:
                zf.writestr(wmt.ROOT + rel_path, _tsv_rows(coll.replace(" ", "_"), 4))

    with pytest.raises(FileNotFoundError, match="pinned sha256"):
        br.ingest(wmt.BENCHMARK, tmp_path)

    bench = _pin_local_sources(wmt.BENCHMARK, raw)
    manifest = br.ingest(bench, tmp_path)
    assert manifest.cases == 13
    wmt_ids = {c.id for c in dataset.cases(tmp_path / "wmt", split=None)}
    assert "2020 Chinese to English/chinanews.com.102720/1737" in wmt_ids

    rep = conformance.verify_benchmark(bench, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
