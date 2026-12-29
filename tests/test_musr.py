"""MuSR Team Allocation uses the supplied narrative and label as separate inputs."""

import csv

import pytest

from benchrunner import BENCHMARKS, closed
from benchrunner.sets import musr

STORY = "Ari prefers drafting.\nLéa and Sam work well together."
QUESTION = "Who drafts alone?"
OPTIONS = ["Ari", "Léa", "Sam"]


def _write(raw, *rows):
    with (raw / musr.SOURCE.file).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["narrative", "question", "choices", "answer_index", "answer_choice"])
        writer.writerows(rows)


def test_team_allocation_preserves_evidence_and_scores_choice_text_under_shuffle(tmp_path):
    bench = BENCHMARKS["musr"]
    assert bench.area == "Markets and operations"
    assert bench.sources == (musr.SOURCE,)
    _write(tmp_path, (STORY, QUESTION, OPTIONS, 0, "Ari"))
    ((case, key),) = bench.read(tmp_path)
    options = case.payload["questions"][0]["options"]
    assert case.payload == {"evidence": STORY, "questions": [{"prompt": QUESTION, "options": options}]}
    assert sorted(options) == OPTIONS
    for idx, name in enumerate(options):
        assert bench.grade(case, closed.sure(case, [idx]), key)["correct"] == float(name == "Ari")
    # eval.py replaces an answer naming no choice by a random choice, so no single choice earns its expectation.
    assert bench.grade(case, {"probs": [[1, 1, 0]]}, key)["correct"] == pytest.approx(1 / 3)
    assert bench.grade(case, None, key)["correct"] == pytest.approx(1 / 3)

    # Changing only the ground truth cannot affect the public case or split.
    _write(tmp_path, (STORY, QUESTION, OPTIONS, 2, "Sam"))
    ((same, other_key),) = bench.read(tmp_path)
    assert case == same
    assert bench.grade(same, closed.sure(same, [options.index("Sam")]), other_key)["correct"] == 1


def test_team_allocation_groups_related_prompts_by_story(tmp_path):
    _write(
        tmp_path,
        (STORY, QUESTION, OPTIONS, 0, "Ari"),
        (STORY.replace("\n", "  "), "Who works with Sam?", OPTIONS, 1, "Léa"),
        ("Sam drafts alone.", QUESTION, OPTIONS, 2, "Sam"),
    )
    first, related, different = [case for case, _ in musr.read(tmp_path)]
    assert first.group == related.group != different.group
    assert len({first.id, related.id, different.id}) == 3


@pytest.mark.parametrize(
    ("options", "index", "label"),
    [
        (OPTIONS, -1, "Sam"),
        (OPTIONS, 1, "Sam"),
        (["Ari", "Ari ", "Sam"], 0, "Ari"),
        (["Ari", "Léa"], 0, "Ari"),
        (["Ari", "", "Sam"], 0, "Ari"),
    ],
)
def test_team_allocation_rejects_inconsistent_records(tmp_path, options, index, label):
    _write(tmp_path, (STORY, QUESTION, options, index, label))
    with pytest.raises(ValueError, match="Team Allocation"):
        list(musr.read(tmp_path))
