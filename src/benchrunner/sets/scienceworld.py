"""ScienceWorld: 30 elementary-science tasks in an interactive text simulator (Wang et al., EMNLP 2022).

Upstream of record: `allenai/ScienceWorld` @ `5d569f9e4ff43ab6242a3622f7e25f9bc367ccd1` (Apache-2.0), executed as the
byte-identical `scienceworld==1.2.3` wheel. The repository ships no evaluator script, so the protocol is the one behind
the paper's Table 2 (see `envs/scienceworld.py`): one episode per test variation under `envStepLimit=100` and the
`easy` simplifications, each episode scored by its last `info['score']` with failure counted as 0, averaged within each
task and then over the 30 tasks, on a 0-1 scale (paper App. C.2; `cognitiveailab/t5-scienceworld` `main.py`).

The per-case metric `score` is that episode score. The headline is not a plain mean over episodes but a mean of per-task
means, so `summary` reports it as `average` (Table 2's "Average" row) beside `score_<task-name>` for every task run.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .. import episode, score
from ..dataset import Case
from ..envs.scienceworld import (
    DEV_SEEDS,
    ENV_STEP_LIMIT,
    HELDOUT_SEEDS,
    JAR_SHA256,
    MAX_TICKS,
    POLICIES,
    RUNTIME,
    SIMPLIFICATIONS,
    ScienceWorld,
    check_ready,
    resolve_seed,
)
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "5d569f9e4ff43ab6242a3622f7e25f9bc367ccd1"


def _meta(seed: int) -> dict[str, object]:
    task, variation = resolve_seed(seed)
    return {"task": task, "variation": variation, "simplifications": SIMPLIFICATIONS, "env_step_limit": ENV_STEP_LIMIT}


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Paper Table 2: the mean episode score of each task, and `average`, the mean over tasks of those means."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is not None:
            by_task[str(case.payload["task"])].append(float(record.metrics["score"]))
    if not by_task:
        return {}
    means = {task: sum(values) / len(values) for task, values in sorted(by_task.items())}
    out = {f"score_{task}": value for task, value in means.items()}
    out["average"] = sum(means.values()) / len(means)
    return out


SCORER_NOTE = (
    "Each step is upstream's ScienceWorldEnv.step (scienceworld==1.2.3) and the episode score is its last "
    "info['score'] with the failure sentinel (-100) counted as 0, on the paper's 0-1 scale. Protocol of the paper's "
    "Table 2: envStepLimit=100, simplifications 'easy' (the official DRRN/T5 baseline scripts), every test variation "
    "once; the headline is the summary value `average`, the mean over tasks of per-task mean scores (`score_<task>`). "
    "The agent sees upstream's observation, look, inventory, task description, score and moves, may send free text, "
    "and is offered info['valid'] as its menu. Departures: (1) agent turns are capped at 2 x envStepLimit = 200 "
    "(t5-scienceworld main.py), since upstream's own API never ends an episode made only of free actions; the T5 "
    "script's stop after 4 identical actions is agent policy and is not applied; (2) each episode runs in a fresh "
    "JVM (upstream's scripts reuse one JVM across variations, and object-listing order then depends on the earlier "
    "episodes); (3) the dev split is the "
    "first dev variation of each task, not the whole dev fold; (4) `average` is over the tasks present in the run; "
    "(5) the RL protocol (10 random test variations per evaluation, last 10% of evaluations) is not reproduced; "
    "(6) upstream's 'easy' preset omits openContainers, unlike paper App. B.5, and is used as shipped. "
    "Upstream quirk kept: the simulator is not reproducible across JVM launches (hash-set iteration order over "
    "objects and the shared scala.util.Random drive animals, weather and the oracle), so repeated trials of a case "
    "can differ, exactly as in upstream. No gold solver: upstream's oracle path (get_gold_action_sequence) varies in "
    "length from run to run and about one in seven exceeds envStepLimit (inclined-plane, boil/freeze/change-of-state "
    "and genetics tasks), so the number of cases it fails to finish is not fixed and no exact offline ceiling exists."
)


BENCHMARK = replace(
    episode.episode_benchmark(
        "scienceworld",
        area="Physical and earth sciences",
        make_env=ScienceWorld,
        mission=(
            "Complete the elementary-science task described in the ScienceWorld task description by acting in the "
            "simulated house: type any action, or pick one of the simulator's valid actions."
        ),
        dev=DEV_SEEDS,
        heldout=HELDOUT_SEEDS,
        max_ticks=MAX_TICKS,
        max_parallel=1,
        question="Which action do you take next?",
        policies=POLICIES,
        metric="score",
        scale=score.Scale(floor=0.0, ceiling=1.0),
        licence="Apache-2.0",
        summary=summary,
        meta=_meta,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_CALLED,
            repo="allenai/ScienceWorld",
            commit=COMMIT,
            dataset_revision=RUNTIME,
            scorer_symbol="scienceworld/scienceworld.py::ScienceWorldEnv.step",
        ),
        scorer_note=SCORER_NOTE,
        check_ready=check_ready,
    ),
    grading_revision=f"{RUNTIME};jar-sha256={JAR_SHA256};simplifications={SIMPLIFICATIONS};envStepLimit={ENV_STEP_LIMIT}",
)

__all__ = ["BENCHMARK", "COMMIT", "SCORER_NOTE", "check_ready", "summary"]
