"""Upstream fidelity of the domain-specialist adapters: `wmt`, `forecastbench`, `lichess`, `m5`.

Each test replays golden vectors captured from the upstream evaluator (or, for the two derived tasks,
from the upstream artefact their gold rests on) through this repository's code. The header line of
every vector file names the upstream repository, commit, symbol and how the vectors were produced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchrunner import closed, dataset, score
from benchrunner.runner import Record
from benchrunner.sets import forecastbench, lichess, m5, wmt
from benchrunner.types import ProvenanceClass, Status

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "upstream_fidelity"
DERIVED = FIXTURES / "upstream_fidelity_specialists"


def _vectors(path: Path) -> tuple[dict, list[dict]]:
    header, *probes = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return header, probes


# -- wmt ---------------------------------------------------------------------------------------


def test_wmt_mqm_weights_reproduce_upstream_published_segment_averages():
    """The gold of every pair is the MQM gap; its weights must give upstream's own segment averages."""
    header, probes = _vectors(DERIVED / "wmt_mqm_segments.jsonl")
    assert (header["upstream_repo"], header["upstream_commit"]) == (wmt.BENCHMARK.upstream.repo, wmt.BENCHMARK.upstream.commit)
    assert len(probes) > 100
    covered = {tag for probe in probes for tag in probe["tags"]}
    assert {"non-translation", "minor-punct", "neutral", "no-error", "major", "minor", "source-error"} <= covered
    for probe in probes:
        per_rater: dict[str, float] = {}
        for rater, category, severity in probe["annotations"]:
            per_rater[rater] = per_rater.get(rater, 0.0) + wmt._cost(category, severity)
        ours = sum(per_rater.values()) / len(per_rater)
        # Upstream stores the average negated and rounded to six decimals.
        assert ours == pytest.approx(-probe["upstream_mqm_avg_score"], abs=1e-5), probe["id"]


@pytest.mark.parametrize(
    ("category", "severity", "weight"),
    [
        ("Non-translation!", "Major", 25.0),  # 2020 spelling
        ("non_translation", "major", 25.0),  # 2022 three-rating file spelling (was weighted 5)
        ("Fluency/Punctuation", "Minor", 0.1),
        ("fluency/punctuation", "major", 5.0),
        ("Accuracy/Mistranslation", "Major", 5.0),
        ("Style/Awkward", "Minor", 1.0),
        ("source_error", "minor", 1.0),  # upstream's published 2022 averages count source errors
        ("Style/Awkward", "Neutral", 0.0),
        ("No-error", "no-error", 0.0),
    ],
)
def test_wmt_cost_follows_the_readme_weights(category, severity, weight):
    assert wmt._cost(category, severity) == weight


def test_wmt_is_labelled_a_derived_task():
    pin = wmt.BENCHMARK.upstream
    assert pin.upstream is False and pin.provenance is ProvenanceClass.HARNESS_DERIVED
    assert pin.repo == "google/wmt-mqm-human-evaluation" and pin.commit == wmt.COMMIT == pin.dataset_revision
    assert "Derived task" in wmt.BENCHMARK.scorer_note and "mt-metrics-eval" in wmt.BENCHMARK.scorer_note
    # A derived task carries no `upstream_fidelity/` vectors (the coverage test lists upstream benchmarks only).
    assert not (GOLDEN / "wmt.jsonl").exists()


# -- forecastbench -----------------------------------------------------------------------------


def _forecastbench_scenario(scenario: str):
    header, rows = _vectors(GOLDEN / "forecastbench.jsonl")
    probes = [row for row in rows if row["scenario"] == scenario and not row["id"].startswith("aggregate:")]
    aggregate = next(row for row in rows if row["id"] == f"aggregate:{scenario}")
    cases, answers, records = [], {}, {}
    for probe in probes:
        case, key = closed.pair(probe["case_id"], "", [("Event?", ["Yes", "No"], 0 if probe["resolved_to"] == 1.0 else 1)], data={"due": probe["due"]})
        cases.append(case)
        answers[case.id] = key
        f = probe["forecast"]
        records[case.id] = (
            Record(case=case.id, status=Status.DECLINED)
            if f is None
            else Record(case=case.id, status=Status.ANSWERED, output={"probs": [[f, 1.0 - f]]})
        )
    scored = score.scored(cases, answers, records, forecastbench.grade, "brier", summary=forecastbench.summary, scale=forecastbench.BENCHMARK.scale)
    return header, probes, aggregate, scored


def test_forecastbench_vectors_are_tied_to_the_pin():
    header, rows = _vectors(GOLDEN / "forecastbench.jsonl")
    pin = forecastbench.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.provenance is ProvenanceClass.UPSTREAM_DERIVED and pin.reviewed_at == pin.commit
    # Every upstream dataset source appears among the probes.
    assert {row["source"] for row in rows if "source" in row} == set(forecastbench.SOURCES)


@pytest.mark.parametrize("scenario", ["A", "B", "C"])
def test_forecastbench_row_brier_matches_upstream_including_imputation(scenario):
    _, probes, aggregate, scored = _forecastbench_scenario(scenario)
    compared = 0
    for probe in probes:
        ours = scored.values[probe["case_id"]]
        if probe["upstream_brier_score"] is None:
            # Upstream dropped this round (over the 5% imputation cutoff); there is no row to compare.
            assert probe["due"] not in aggregate["kept_rounds"]
            continue
        assert ours["brier"] == pytest.approx(probe["upstream_brier_score"], abs=1e-12), probe["id"]
        assert ours["skipped"] == float(probe["upstream_imputed"]), probe["id"]
        compared += 1
    assert compared == sum(probe["due"] in aggregate["kept_rounds"] for probe in probes)


@pytest.mark.parametrize("scenario", ["A", "B", "C"])
def test_forecastbench_summary_reproduces_upstream_leaderboard_or_withholds_it(scenario):
    _, probes, aggregate, scored = _forecastbench_scenario(scenario)
    rounds = {probe["due"] for probe in probes}
    assert scored.upstream["rounds_dropped"] == len(rounds - set(aggregate["kept_rounds"]))
    if set(aggregate["kept_rounds"]) == rounds:
        # Upstream's rescaled difficulty-adjusted Brier equals the plain mean on a fully forecast question set.
        assert aggregate["two_way_fixed_effects_dataset"] == pytest.approx(aggregate["brier_score_dataset"], abs=1e-12)
        assert scored.upstream["difficulty_adjusted_brier_dataset"] == pytest.approx(aggregate["two_way_fixed_effects_dataset"], abs=1e-12)
        assert scored.upstream["brier_index_dataset"] == pytest.approx(aggregate["brier_index_dataset"], abs=1e-9)
        assert scored.metrics["brier"].mean == pytest.approx(aggregate["two_way_fixed_effects_dataset"], abs=1e-12)
    else:
        # A dropped round makes upstream's score depend on other forecasters' fixed effects: withheld.
        assert "difficulty_adjusted_brier_dataset" not in scored.upstream and "brier_index_dataset" not in scored.upstream
        if aggregate["kept_rounds"]:
            assert aggregate["two_way_fixed_effects_dataset"] != pytest.approx(aggregate["brier_score_dataset"], abs=1e-6)


# -- lichess -----------------------------------------------------------------------------------


def test_lichess_vectors_are_tied_to_the_pin_and_both_upstreams_agree():
    header, probes = _vectors(GOLDEN / "lichess.jsonl")
    pin = lichess.BENCHMARK.upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert pin.provenance is ProvenanceClass.UPSTREAM_DERIVED and pin.reviewed_at == pin.commit == lichess.LILA_COMMIT
    assert all((p["upstream_lila"] == "win") == p["upstream_searchless_chess"] for p in probes)
    kinds = {p["kind"].split("_at_")[0] for p in probes}
    assert {"gold", "wrong_first", "wrong_second", "wrong_last", "check_not_solution", "other_mate", "other_promotion", "mate_off_solution"} <= kinds
    assert any("castles" in p["id"] for p in probes)
    # Held-out answers stay out of the repository: probes use dev puzzles or puzzles outside the sample.
    assert all(p["puzzle_id"] in lichess.DEV_PUZZLES or p["origin"] in ("out_of_sample", "synthetic") for p in probes)
    assert not any(p["puzzle_id"].startswith(lichess.SAMPLE) for p in probes if p["origin"] == "out_of_sample")


def _lichess_env(tmp_path: Path, probes: list[dict]) -> lichess.LichessPuzzle:
    rows = {p["puzzle_id"]: {"fen": p["fen"], "moves": p["moves"]} for p in probes}
    (tmp_path / dataset.KEY).write_text("".join(json.dumps({"id": f"puzzle-{pid}", "answer": ans}) + "\n" for pid, ans in rows.items()))
    return lichess.LichessPuzzle(root=tmp_path)


def test_lichess_env_reproduces_upstream_verdicts_move_by_move(tmp_path):
    pytest.importorskip("chess", reason="the lichess environment needs python-chess (the `episodes` extra)")
    _, probes = _vectors(GOLDEN / "lichess.jsonl")
    env = _lichess_env(tmp_path, probes)
    for probe in probes:
        obs = env.reset(lichess._seed(probe["puzzle_id"]))
        for n, attempt in enumerate(probe["attempts"]):
            assert attempt in {choice.id for choice in obs.menu}, probe["id"]
            obs, outcome = env.step(attempt)
            # Upstream decides on the last attempted move and not before.
            assert outcome.done is (n == len(probe["attempts"]) - 1), probe["id"]
        assert outcome.success is (probe["upstream_lila"] == "win"), probe["id"]
        assert env.metrics() == {"solved": float(probe["upstream_lila"] == "win")}, probe["id"]
        assert not obs.menu


def test_lichess_episode_hides_the_line_and_rejects_moves_off_the_menu(tmp_path):
    pytest.importorskip("chess", reason="the lichess environment needs python-chess (the `episodes` extra)")
    _, probes = _vectors(GOLDEN / "lichess.jsonl")
    gold = next(p for p in probes if p["kind"] == "gold" and len(p["attempts"]) >= 3)
    env = _lichess_env(tmp_path, [gold])
    obs = env.reset(lichess._seed(gold["puzzle_id"]))
    # The opponent's opening move is announced; no later move of the line appears before it is played.
    assert gold["moves"][0] in obs.text and not any(f"({uci})" in obs.text for uci in gold["moves"][2:])
    assert obs.data == {"fen": obs.text.rsplit("FEN: ", 1)[1]}
    with pytest.raises(ValueError):
        env.step("a1a1")
    obs, outcome = env.step(gold["attempts"][0])
    assert not outcome.done and gold["moves"][2] in obs.text
    env.step(next(c.id for c in obs.menu if c.id != gold["attempts"][1]))
    with pytest.raises(RuntimeError):
        env.step(gold["attempts"][1])


def test_lichess_ids_seeds_and_unfinished_episodes():
    assert {lichess._puzzle_id(lichess._seed(pid)) for pid in lichess.DEV_PUZZLES} == lichess.DEV_PUZZLES
    with pytest.raises(ValueError):
        lichess._seed("0416")
    case = dataset.Case(id="puzzle-0416t", payload={"seed": lichess._seed("0416t")}, group="g", split="dev")
    # No output (declined, stopped early) is a failed puzzle, as on lichess.org.
    assert lichess.BENCHMARK.grade(case, None, {})["solved"] == 0.0
    graded = lichess.BENCHMARK.grade(case, {"score": 1.0, "success": True, "ticks": 2, "upstream": {"solved": 1.0}}, {})
    assert graded["solved"] == 1.0
    assert lichess.BENCHMARK.kind == "episode" and lichess.BENCHMARK.metric == "solved"


# -- m5 ----------------------------------------------------------------------------------------


def test_m5_is_labelled_a_derived_task_and_says_how_it_differs():
    pin = m5.BENCHMARK.upstream
    assert pin.upstream is False and pin.provenance is ProvenanceClass.HARNESS_DERIVED
    note = m5.BENCHMARK.scorer_note
    for fact in ("Derived task", "WSPL", "42,840 series", "28-day", "PAVA", "first non-zero", "dollar"):
        assert fact in note, fact
    assert not (GOLDEN / "m5.jsonl").exists()


def test_m5_summary_aggregates_graded_metrics_and_never_regrades():
    cases = [dataset.Case(id=f"m5-{i}", payload={"questions": []}) for i in range(3)]

    class Graded:
        def __init__(self, spl: float) -> None:
            self.metrics = {"spl": spl}

    # No answers are passed: a summary that regraded would need them. The unmeasured case has no record.
    assert m5.summary(cases, {}, {"m5-0": Graded(0.5), "m5-1": Graded(1.5)}) == {"spl": pytest.approx(1.0)}
    assert m5.summary(cases, {}, {}) == {}
