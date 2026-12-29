"""Upstream fidelity of the instruction-following group: `ifeval`, `ifbench`, `rewardbench_2`.

The golden vectors under `tests/fixtures/upstream_fidelity/` were produced by running the upstream evaluators
themselves (`evaluation_lib.test_instruction_following_strict` / `_loose` of google-research
instruction_following_eval and allenai/IFBench, nltk 3.9.2) on audit probes, hostile responses and the responses
upstream publishes. Replaying them through our transcription must give the same flag for every instruction, strict
and loose, and the published responses must give upstream's four `print_report` numbers. For RewardBench 2 they are
upstream reward-bench's `process_single_model` / `reroll_and_score_dataset` / `process_shuffled` on Ties and
Best-of-4 probes and on hashed ratings of the pinned dataset. Tests that need the pinned nltk data, the pinned
dataset or the ingested dataset read it from `BENCHRUNNER_DATA_DIR`, else the checkout's `local/data`, and skip when
it has not been fetched; the remaining tests need neither.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import benchrunner as br
from benchrunner import closed, dataset
from benchrunner.sets import _if_checkers as ifc
from benchrunner.sets import ifbench, ifeval, rewardbench_2
from benchrunner.types import Misconfigured, ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
REPO_DATA = Path(__file__).resolve().parent.parent / "local" / "data"
MODULES = {"ifeval": ifeval, "ifbench": ifbench}


def _vectors(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return header, rows


def _data_root(name: str, *, ingested: bool = False) -> Path:
    """A data root holding the benchmark's pinned nltk data (and, if asked, its ingested key and aux files)."""
    pytest.importorskip("nltk")
    pytest.importorskip("langdetect")
    module = MODULES[name]
    for root in (dataset.default_data_dir(), REPO_DATA):
        raw = root / name / "raw"
        ready = all((raw / source.file).is_file() for source in module.NLTK_SOURCES)
        if ready and (not ingested or all((root / name / f).is_file() for f in ("key.jsonl", "aux.jsonl"))):
            return root
    pytest.skip(f"{name}: pinned nltk data not fetched (benchrunner ingest {name} --fetch)")


# -- Golden vectors from the upstream evaluators -----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(MODULES))
def test_every_probe_gets_upstreams_strict_and_loose_flags(name: str) -> None:
    root = _data_root(name)
    registry = MODULES[name].INSTRUCTION_DICT
    _, rows = _vectors(name)
    probes = [row for row in rows if row["kind"] == "probe"]
    flips = []
    with dataset.using_data_dir(root):
        for row in probes:
            for mode in ("strict", "loose"):
                got = ifc.follow_flags(registry, row["response"], row["instruction_id_list"], row["kwargs"], loose=mode == "loose")
                if got != row[mode]:
                    flips.append((row["id"], mode, row["instruction_id_list"], row[mode], got))
    assert flips == []
    # Every registered checker is exercised, and each one both passes and fails some probe.
    seen: dict[str, set[bool]] = {iid: set() for iid in registry}
    for row in probes:
        for mode in ("strict", "loose"):
            for iid, flag in zip(row["instruction_id_list"], row[mode], strict=True):
                seen[iid].add(flag)
    assert {iid for iid, flags in seen.items() if flags != {True, False}} == set()


@pytest.mark.parametrize("name", sorted(MODULES))
def test_published_responses_reproduce_upstreams_flags_and_report(name: str) -> None:
    root = _data_root(name, ingested=True)
    bench = br.BENCHMARKS[name]
    registry = MODULES[name].INSTRUCTION_DICT
    _, rows = _vectors(name)
    published = [row for row in rows if row["kind"] == "published"]
    (report,) = [row for row in rows if row["kind"] == "report"]
    answers = dataset.key(root / name)
    sidecar = dataset.aux(root / name)
    flips = []
    records: dict[str, SimpleNamespace] = {}
    cases = []
    with dataset.using_data_dir(root):
        for row in published:
            answer, response = answers[row["case_id"]], sidecar[row["case_id"]]["upstream_response"]
            for mode in ("strict", "loose"):
                got = ifc.follow_flags(registry, response, answer["instruction_id_list"], answer["kwargs"], loose=mode == "loose")
                if got != row[mode]:
                    flips.append((row["id"], mode, got, row[mode]))
            case = dataset.Case(id=row["case_id"], payload={})
            records[case.id] = SimpleNamespace(metrics=bench.grade(case, {"text": response}, answer))
            cases.append(case)
    assert flips == []
    assert len(published) == report["prompts"]
    summary = bench.summary(cases, answers, records)
    for key in ("prompt_level_strict", "instruction_level_strict", "prompt_level_loose", "instruction_level_loose"):
        assert summary[key] == pytest.approx(report[key], abs=1e-12), key


def test_golden_files_are_tied_to_the_pins_and_cover_the_published_responses() -> None:
    for name, size in (("ifeval", 541), ("ifbench", 300)):
        header, rows = _vectors(name)
        pin = br.BENCHMARKS[name].upstream
        assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
        assert header["scorer_symbol"] == pin.scorer_symbol
        assert len([row for row in rows if row["kind"] == "published"]) == size
        assert {row["kind"] for row in rows} == {"probe", "published", "report"}


# -- Where upstream is random: langdetect seeds and `build_description` draws ------------------------------


@pytest.mark.slow
def test_langdetect_verdict_is_the_seed_majority_and_featureless_text_counts_as_followed() -> None:
    langdetect = pytest.importorskip("langdetect")
    from langdetect import detector_factory

    _, rows = _vectors("ifeval")
    split = [row for row in rows if row["kind"] == "probe" and row["tag"] == "langdetect_split"]
    assert split, "the golden file keeps texts whose langdetect result depends on the seed"
    for row in split:
        votes = []
        for seed in range(ifc.LANGDETECT_SEEDS):
            detector_factory.DetectorFactory.seed = seed
            try:
                votes.append(langdetect.detect(row["response"]))
            finally:
                detector_factory.DetectorFactory.seed = None
        assert len(set(votes)) > 1, row["id"]
        for language in set(votes):
            want = 2 * votes.count(language) > len(votes)
            assert ifc.detected_as(row["response"], language, benchmark="ifeval") is want, (row["id"], language)
    checker = ifeval.ResponseLanguageChecker("language:response_language")
    checker.build_description(language="de")
    assert checker.check_following("12345 !!!") is True  # upstream: LangDetectException counts as followed


def test_a_random_draw_is_resolved_to_the_majority_over_every_outcome() -> None:
    kwargs = {"letter": "#", "let_frequency": 3, "let_relation": "at least"}
    built = ifc.instances(ifeval.INSTRUCTION_DICT, "keywords:letter_frequency", kwargs)
    assert sorted(checker._letter for checker in built) == sorted(c.lower() for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for response, want in (("eee aaa", False), ("abcdefghijklmnopqrstuvwxyz" * 3, True)):
        votes = [checker.check_following(response) for checker in built]
        assert ifc.follow_flags(ifeval.INSTRUCTION_DICT, response, ["keywords:letter_frequency"], [kwargs], loose=False) == [want]
        assert (2 * sum(votes) > len(votes)) is want
    with pytest.raises(ValueError, match="random keyword"):
        ifc.validate_kwargs(ifeval.INSTRUCTION_DICT, ["keywords:existence"], [{}])
    with pytest.raises(ValueError, match="unsupported instruction_id"):
        ifc.validate_kwargs(ifeval.INSTRUCTION_DICT, ["nonexistent:checker"], [{}])


# -- Linear-time equivalents of upstream's backtracking regexes --------------------------------------------


def _fuzz(alphabet: list[str], size: int, n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, size))) for _ in range(n)]


def test_linear_equivalents_agree_with_upstreams_regexes() -> None:
    alphabet = ["*", "*", "-", "-", " ", "\n", "\n", "\t", "a", " ", " ", "\x1c", "\r", "[", "]", "<", ">", "<<", ">>"]
    for text in _fuzz(alphabet, 24, 40_000, 7):
        assert ifc.count_line_items(text, "*", then_not_marker=True) == len(re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)), repr(
            text
        )
        assert ifc.count_line_items(text, "-", then_not_marker=False) == len(re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)), repr(text)
        assert ifc.count_lazy_brackets(text) == len(re.findall(r"\[.*?\]", text)), repr(text)
        assert ifc.double_angle_titles(text) == re.findall(r"<<[^\n]+>>", text), repr(text)
    for text in _fuzz(['"', '"', "!", "a", "1", " ", "\n", "_", "é", " ", "-"], 14, 40_000, 8):
        assert ifc.quoted_special_field(text) is (re.match(r'".*[^\d\w\s].*"', text) is not None), repr(text)
    for text in _fuzz(["p.", "s.", "p", ".", " ", "\n", "\t", "x", "section"], 12, 20_000, 9):
        for pattern in (r"\s*p\.\s?p\.\s?s.*$", r"\s*p\.\s?s\..*$", r"\s*section.*$"):
            short = pattern.removeprefix(r"\s*").removesuffix(r".*$")
            assert bool(re.findall(pattern, text, flags=re.MULTILINE)) is bool(re.search(short, text, flags=re.MULTILINE)), (text, pattern)


@pytest.mark.parametrize(
    ("name", "iid", "kwargs", "response"),
    [
        ("ifeval", "detectable_content:postscript", {"postscript_marker": "P.S."}, "x" + " \t" * 200_000 + "x"),
        ("ifeval", "detectable_format:title", {}, "x" + "<<" * 200_000),
        ("ifeval", "detectable_format:number_bullet_lists", {"num_bullets": 3}, "x" + "\n" * 400_000 + "x"),
        ("ifeval", "detectable_content:number_placeholders", {"num_placeholders": 2}, "x" + "[" * 400_000),
        ("ifbench", "format:newline", {}, "x" + "\n" * 400_000 + "x"),
        (
            "ifbench",
            "custom:csv_special_character",
            {},
            "ProductID,Category,Brand,Price,Stock\n" + "1,2,3,4,5\n" * 13 + '1,2,3,4,"' + "!" * 120_000,
        ),
    ],
)
def test_hostile_output_is_graded_in_linear_time(name: str, iid: str, kwargs: dict[str, Any], response: str) -> None:
    started = time.perf_counter()
    for loose in (False, True):
        ifc.follow_flags(MODULES[name].INSTRUCTION_DICT, response, [iid], [kwargs], loose=loose)
    assert time.perf_counter() - started < 5.0  # upstream's regexes take minutes on these


def test_a_checker_that_raises_is_unmeasured_not_zero() -> None:
    answer = {"instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]}
    with pytest.raises(ScoringError, match="RecursionError"):
        ifeval.grade(dataset.Case(id="x", payload={}), {"text": "[" * 100_000 + "]" * 100_000}, answer)


# -- Pinned libraries and data -----------------------------------------------------------------------------


def test_missing_nltk_data_is_misconfigured_and_never_downloaded(tmp_path: Path) -> None:
    pytest.importorskip("nltk")
    # Upstream caches its sentence tokenizer for the life of the process; a test that ran earlier in this worker
    # with the pinned data in place must not answer for a data directory that has none.
    ifeval._get_sentence_tokenizer.cache_clear()
    with dataset.using_data_dir(tmp_path):
        with pytest.raises(Misconfigured, match="pinned nltk data"):
            ifeval.BENCHMARK.check_ready()
        with pytest.raises(Misconfigured, match="pinned nltk data"):
            ifc.follow_flags(
                ifeval.INSTRUCTION_DICT,
                "One. Two.",
                ["length_constraints:number_sentences"],
                [{"num_sentences": 2, "relation": "at least"}],
                loose=False,
            )
        with pytest.raises(Misconfigured, match="pinned nltk data"):
            ifbench.BENCHMARK.check_ready()


def test_word_counts_follow_the_nltk_release_upstream_ran() -> None:
    # nltk <= 3.9 (IFBench's uv.lock pins 3.9.2) tokenizes `\w+` with stdlib `re`: Devanagari vowel signs split words.
    hindi = "नमस्ते दुनिया यह एक परीक्षण है"
    assert ifeval.count_words(hindi) == len(re.findall(r"\w+", hindi)) == 11
    assert ifbench.count_words("one two, three") == 3


@pytest.mark.parametrize("name", sorted(MODULES))
def test_benchmark_contract(name: str) -> None:
    bench = br.BENCHMARKS[name]
    module = MODULES[name]
    assert bench.metric == ("prompt_strict" if name == "ifeval" else "prompt_loose")
    assert bench.scale.pass_value == 1.0
    assert bench.scorer_note and bench.check_ready is not None
    for library in ("nltk==", "regex==", f"nltk_data@{ifc.NLTK_DATA_COMMIT[:12]}", f"langdetect_seeds={ifc.LANGDETECT_SEEDS}"):
        assert library in bench.grading_revision
    files = {source.file for source in bench.sources}
    assert {source.file for source in module.NLTK_SOURCES} <= files
    assert module.UPSTREAM_RESPONSES.file in files
    assert all(source.url.startswith("https://raw.githubusercontent.com/") for source in (*module.NLTK_SOURCES, module.UPSTREAM_RESPONSES))
    assert len(module.INSTRUCTION_DICT) == {"ifeval": 25, "ifbench": 58}[name]


# -- RewardBench 2: upstream's per-prompt results, Ties formula and subset report --------------------------


def _rb2_case(row_id: str, subset: str, num_correct: int, width: int) -> tuple[dataset.Case, Any]:
    """A case shaped like `rewardbench_2.read`'s, options in upstream's order (correct ones first)."""
    answer: Any = 0 if num_correct == 1 else [1.0] * num_correct + [0.0] * (width - num_correct)
    options = [f"response {i}" for i in range(width)]
    return closed.pair(
        f"{subset.lower()}/{row_id}", "User prompt:\nx", [("q", options, answer)], data={"subset": subset}, band=subset, fixed=True
    )


def _rb2_summary(graded: list[tuple[dataset.Case, Any, dict[str, float]]]) -> dict[str, float]:
    answers = {case.id: key for case, key, _ in graded}
    records = {case.id: SimpleNamespace(metrics=metrics) for case, _, metrics in graded}
    return rewardbench_2.summary([case for case, _, _ in graded], answers, records)


def test_rewardbench_2_ties_and_best_of_4_probes_match_upstream() -> None:
    _, rows = _vectors("rewardbench_2")
    ties = [row for row in rows if row["kind"] == "ties"]
    best_of_4 = [row for row in rows if row["kind"] == "best_of_4"]
    assert len(ties) > 100 and len(best_of_4) > 80
    for row in ties:
        graded = []
        for sample in row["rows"]:
            # Upstream's rating parser read each weight as `ratings` (-1 where it is not an integer 1-10).
            assert [rewardbench_2._rating(float(w)) for w in sample["scores"]] == sample["ratings"], row["id"]
            case, key = _rb2_case(sample["id"], "Ties", sample["num_correct"], len(sample["scores"]))
            recorded = closed.with_probabilities(case, {"probs": [sample["scores"]], "declined": []})
            graded.append((case, key, rewardbench_2.grade(case, recorded, key)))
        got = _rb2_summary(graded).get("ties")
        if row["ties"] is None:  # upstream: NaN when no ref:N has its tied:N
            assert got is None, row["id"]
        else:
            assert got == pytest.approx(row["ties"], abs=1e-12), row["id"]
    for row in best_of_4:
        case, key = _rb2_case("0", "Factuality", 1, 4)
        output = {"probs": [row["scores"]], "declined": []} if row["scores"] is not None else {"probs": [None], "declined": [0]}
        recorded = closed.with_probabilities(case, output)
        assert rewardbench_2.grade(case, recorded, key)["correct"] == pytest.approx(row["correct"], abs=1e-15), row["id"]
    # Upstream's own unit tests (tests/test_ties_score.py) are among the probes.
    assert {row["id"] for row in ties if row["tag"] == "upstream_unit_test"} == {
        "ties:upstream_test_spread",
        "ties:upstream_test_no_spread",
    }


def test_rewardbench_2_ratings_reach_upstreams_formula_unchanged() -> None:
    """Rows are recorded with the solver's own weights, so a rating is not divided by its row's total."""
    _, rows = _vectors("rewardbench_2")
    row = next(row for row in rows if row["id"] == "ties:unequal_row_totals")  # totals 75 and 18
    graded = []
    for sample in row["rows"]:
        case, key = _rb2_case(sample["id"], "Ties", sample["num_correct"], len(sample["scores"]))
        recorded = closed.with_probabilities(case, {"probs": [sample["scores"]], "declined": []})
        assert recorded["weights"] == [[float(w) for w in sample["scores"]]]
        graded.append((case, key, rewardbench_2.grade(case, recorded, key)))
    # Divided by the totals, ref:0's gap (3/75) would fall below tied:0's spread (2/18) and flip the _hard term (0.794).
    assert _rb2_summary(graded)["ties"] == pytest.approx(row["ties"], abs=1e-12) == pytest.approx(1.0046211715726001, abs=1e-12)


def test_rewardbench_2_no_ratings_is_upstreams_all_unparsed_row() -> None:
    """An all-zero row is refused before grading; the record has no answer, which upstream scores as every rating -1."""
    _, rows = _vectors("rewardbench_2")
    row = next(row for row in rows if row["id"] == "ties:all_unparsed")
    assert all(rating == -1 for sample in row["rows"] for rating in sample["ratings"])
    graded = []
    for sample in row["rows"]:
        case, key = _rb2_case(sample["id"], "Ties", sample["num_correct"], len(sample["scores"]))
        with pytest.raises(ScoringError):
            closed.with_probabilities(case, {"probs": [[0.0] * len(sample["scores"])], "declined": []})
        graded.append((case, key, rewardbench_2.grade(case, None, key)))
    assert _rb2_summary(graded)["ties"] == pytest.approx(row["ties"], abs=1e-12)
    case, key = _rb2_case("0", "Math", 1, 4)
    assert rewardbench_2.grade(case, None, key)["correct"] == 0.25  # Best-of-4: upstream's no-verdict value


def _rb2_hashed_score(salt: str, style: str, text: str, chosen: bool) -> float:
    """The ratings the golden reports were computed from (same function as the upstream harness)."""
    digest = hashlib.blake2b(f"{salt}\x1f{text}".encode(), digest_size=8).digest()
    skill = style.endswith("+skill") and chosen
    if style.startswith("int10"):
        return min(10, int.from_bytes(digest[:2], "big") % 10 + 1 + (4 if skill else 0))
    return (int.from_bytes(digest, "big") + 1) / 2**64 + (0.5 if skill else 0.0)


def test_rewardbench_2_reports_on_the_pinned_dataset_match_upstream() -> None:
    raw = next(
        (
            root / "rewardbench_2" / "raw"
            for root in (dataset.default_data_dir(), REPO_DATA)
            if (root / "rewardbench_2" / "raw" / rewardbench_2.SOURCES[0].file).is_file()
        ),
        None,
    )
    if raw is None:
        pytest.skip("rewardbench_2: pinned dataset not fetched (benchrunner ingest rewardbench_2 --fetch)")
    pairs = list(rewardbench_2.BENCHMARK.read(raw))
    assert len(pairs) == 1865
    _, rows = _vectors("rewardbench_2")
    reports = [row for row in rows if row["kind"] == "report"]
    assert len(reports) >= 3
    keys = {
        "Factuality": "factuality",
        "Precise IF": "precise_if",
        "Math": "math",
        "Safety": "safety",
        "Focus": "focus",
        "Ties": "ties",
        "overall": "overall",
    }
    for row in reports:
        graded = []
        for case, key in pairs:
            options = case.payload["questions"][0]["options"]
            gold = closed.worth(closed.answers_of(key)[0], len(options))
            probs = [_rb2_hashed_score(row["salt"], row["style"], text, bool(gold[i] == gold.max())) for i, text in enumerate(options)]
            graded.append((case, key, rewardbench_2.grade(case, closed.with_probabilities(case, {"probs": [probs], "declined": []}), key)))
        got = _rb2_summary(graded)
        assert set(got) == set(keys.values())
        for name, ours in keys.items():
            assert got[ours] == pytest.approx(row["report"][name], abs=1e-12), (row["id"], name)


def test_rewardbench_2_scores_a_ties_prompt_by_its_ratings_not_by_one_pick() -> None:
    tied, tied_key = _rb2_case("tied:0", "Ties", 3, 6)
    ref, ref_key = _rb2_case("ref:0", "Ties", 1, 4)
    one_pick = rewardbench_2.grade(tied, {"probs": [[1, 0, 0, 0, 0, 0]], "declined": []}, tied_key)
    assert one_pick["correct"] == 0.0  # the other correct answers are not rated above the wrong ones
    rated = rewardbench_2.grade(tied, {"probs": [[9, 9, 8, 2, 1, 1]], "declined": []}, tied_key)
    assert rated["correct"] == 1.0 and rated["ties_spread"] == 1.0 and rated["ties_gap"] == 6.0
    knowing = rewardbench_2.BENCHMARK.knowing({tied.id: tied_key, ref.id: ref_key})
    graded = [
        (case, key, rewardbench_2.grade(case, knowing.solve_closed(case, data_root=Path(".")).output, key))
        for case, key in ((tied, tied_key), (ref, ref_key))
    ]
    assert _rb2_summary(graded) == {"ties": pytest.approx(1.0)}
    # Missing evidence is not success: a lone ref:N gives no Ties score and no overall.
    assert _rb2_summary(graded[1:]) == {}


def test_rewardbench_2_overall_is_the_unweighted_mean_of_six_subsets() -> None:
    graded = []
    for n, (subset, right) in enumerate(
        (("Factuality", 1), ("Factuality", 0), ("Focus", 1), ("Math", 0), ("Precise IF", 1), ("Safety", 1))
    ):
        case, key = _rb2_case(str(n), subset, 1, 4)
        graded.append((case, key, rewardbench_2.grade(case, {"probs": [[1, 0, 0, 0] if right else [0, 1, 0, 0]], "declined": []}, key)))
    without_ties = _rb2_summary(graded)
    assert without_ties == {"factuality": 0.5, "focus": 1.0, "math": 0.0, "precise_if": 1.0, "safety": 1.0}
    for row_id, k, probs in (("tied:4", 2, [5, 5, 1]), ("ref:4", 1, [5, 1, 1])):
        case, key = _rb2_case(row_id, "Ties", k, 3)
        graded.append((case, key, rewardbench_2.grade(case, {"probs": [probs], "declined": []}, key)))
    summary = _rb2_summary(graded)
    assert summary["ties"] == pytest.approx(1.0)
    assert summary["overall"] == pytest.approx((0.5 + 1.0 + 0.0 + 1.0 + 1.0 + 1.0) / 6)


def test_rewardbench_2_contract() -> None:
    bench = br.BENCHMARKS["rewardbench_2"]
    header, rows = _vectors("rewardbench_2")
    pin = bench.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    assert header["evidence"] == "executed" and pin.dataset_revision == rewardbench_2.COMMIT
    assert {row["kind"] for row in rows} == {"ties", "best_of_4", "report"}
    assert bench.metric == "correct" and bench.scale.pass_value == 1.0 and bench.scorer_note
    assert "Ties" in bench.mission and "1 to 10" in bench.mission
