"""AgentClinic-MedQA: the solver is the doctor in upstream's simulated clinic, graded by upstream's moderator.

Upstream of record: `SamuelSchmidgall/AgentClinic` @ `b6fbe22300e99a267a7ac94eaa465ab552eef741`, `agentclinic.py`
(MIT): `main()` with its CLI defaults and `compare_results`. The protocol and prompts are described and transcribed
in `benchrunner.envs.agentclinic`; they were checked against upstream's own `agentclinic.py`, run offline with
scripted agent replies (`tests/fixtures/upstream_fidelity/agentclinic.jsonl`).

Roles: `patient` and `measurement` answer inside the episode; `moderator` (grading) decides whether the doctor's
diagnosis matches the correct one. Upstream's default for all three (and for the doctor) is `gpt4`, i.e.
`gpt-4-turbo-preview` at temperature 0.05 with max_tokens 200.

Per-case metric `correct` is upstream's correctness; its mean is upstream's accuracy (total_correct /
total_presents, which upstream prints as a truncated integer percent).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import declarative, roles, score
from ..dataset import Case
from ..envs.agentclinic import (
    DEV_CASES,
    MAX_TOKENS,
    MEASUREMENT_ROLE,
    MODERATOR_ROLE,
    NAME,
    OFFICIAL_MODEL,
    PATIENT_ROLE,
    SOURCE,
    TEMPERATURE,
    TOTAL_INFERENCES,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    AgentClinicEnvFactory,
    check_ready,
    diagnosis_group_id,
    final_doctor_dialogue,
    load_rows,
    moderator_messages,
    moderator_says_correct,
    render_case,
)
from ..types import FunctionSolver, Misconfigured, ModelRequest, ModelRole, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    """One case per upstream MedQA scenario, in file order; `case-<index>` as before."""
    for idx, row in enumerate(load_rows(raw)):
        rendered = render_case(row)
        case = Case(
            id=f"case-{idx}",
            # The doctor's own information (`DoctorAgent.presentation`); it is in the doctor's system prompt anyway.
            payload={"seed": idx, "presentation": rendered["presentation"]},
            group=diagnosis_group_id(rendered["correct_diagnosis"]),
            split="dev" if idx in DEV_CASES else "heldout",
            aux={
                "patient_information": rendered["patient_information"],
                "measurement_information": rendered["measurement_information"],
            },
        )
        yield case, {"seed": idx, "correct_diagnosis": rendered["correct_diagnosis"]}


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """`main()`'s verdict: no `DIAGNOSIS READY` reply within the budget is incorrect; else the moderator decides."""
    if output is None:
        return {"correct": 0.0}  # no doctor reply at all: upstream counts the case and never credits it
    upstream = output.get("upstream") if isinstance(output, Mapping) else None
    if not (isinstance(upstream, Mapping) and isinstance(upstream.get("transcript"), list)):
        raise ScoringError(f"case {case.id!r}: no AgentClinic dialogue in the episode output")
    total = int(upstream.get("total_inferences") or TOTAL_INFERENCES)
    try:
        dialogue = final_doctor_dialogue(upstream["transcript"], total)
    except ValueError as exc:
        raise ScoringError(f"case {case.id!r}: {exc}") from exc
    counts = {
        "diagnosed": 0.0 if dialogue is None else 1.0,
        "doctor_inferences": float(sum(1 for t in upstream["transcript"] if t.get("speaker") == "agent")),
        "test_requests": float(sum(1 for t in upstream["transcript"] if t.get("speaker") == MEASUREMENT_ROLE)),
    }
    if dialogue is None:
        return {"correct": 0.0, **counts}
    correct_diagnosis = answer.get("correct_diagnosis") if isinstance(answer, Mapping) else None
    if not isinstance(correct_diagnosis, str):
        raise Misconfigured(f"{NAME}: key.jsonl lacks the correct diagnosis; re-ingest {NAME}")
    reply = roles.judge_for_role(MODERATOR_ROLE, seed=None).ask(
        moderator_messages(dialogue, correct_diagnosis), temperature=TEMPERATURE, max_tokens=MAX_TOKENS, sample=0
    )
    return {"correct": 1.0 if moderator_says_correct(reply.text) else 0.0, **counts}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference doctor for `verify`: states the correct diagnosis at its first inference."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        env.reset(int(case.payload["seed"]))
        env.step(f"DIAGNOSIS READY: {answers[case.id]['correct_diagnosis']}")
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


def _conformance_patient(_request: ModelRequest) -> str:
    """Offline patient for `verify`: a 1-3 sentence answer in dialogue form, as the patient prompt asks."""
    return "I have been feeling unwell for a few days."


def _conformance_measurement(_request: ModelRequest) -> str:
    """Offline measurement reader for `verify`, in the `RESULTS: [results here]` format its prompt asks for."""
    return "RESULTS: NORMAL READINGS"


def _conformance_moderator(request: ModelRequest) -> str:
    """Offline moderator for `verify`: `Yes` when the doctor's reply names the correct diagnosis, else `No`."""
    user = str(request.messages[-1].get("content", ""))
    head, _, rest = user.partition("\n Here was the doctor dialogue: ")
    correct = head.partition("\nHere is the correct diagnosis: ")[2]
    dialogue = rest.rpartition("\nAre these the same?")[0]
    return "Yes" if correct and correct.lower() in dialogue.lower() else "No"


SCORER_NOTE = (
    "Upstream's protocol (main() defaults: MedQA, 20 doctor inferences, no bias, no images) and compare_results, "
    "headline = mean `correct` (upstream's accuracy). Departures: (1) the patient, measurement and moderator agents are "
    "the models bound to the `patient`, `measurement` and `moderator` roles (upstream's default for each: gpt4 = "
    "gpt-4-turbo-preview), sent upstream's prompts with its temperature 0.05 and max_tokens 200; (2) the doctor is the "
    "solver: each observation's `data.messages` is the exact system + user chat upstream sends its doctor model (`text` "
    "repeats the user prompt), but how the solver sends it and samples (upstream: 0.05 / 200) is the solver's own; its "
    "reply is whitespace-collapsed as query_model does for every text backend except claude3.5sonnet; (3) the moderator "
    "is asked when grading, on the recorded diagnosing reply, rather than inside the loop (same prompt, same verdict) "
    "and its reply is cached per prompt; (4) a participant or moderator call that fails after the client's retries "
    "leaves the case unmeasured, where upstream retries 30 times and then aborts the whole run; (5) only the default "
    "MedQA set is offered (not MedQA_Ext, NEJM, MIMIC-IV, biases, image requests or human modes)."
)

BENCHMARK = dataclasses.replace(
    declarative.dialogue_benchmark(
        NAME,
        read,
        area="Living systems and medicine",
        mission=(
            "Play the doctor in AgentClinic. Each observation's data.messages is the exact chat AgentClinic sends its "
            "doctor model: a system prompt, then the dialogue so far as one user message (text repeats that message). "
            "Reply with the doctor's next utterance only."
        ),
        max_ticks=TOTAL_INFERENCES,
        question="",
        participants=(PATIENT_ROLE, MEASUREMENT_ROLE),
        participant_official_models={PATIENT_ROLE: OFFICIAL_MODEL, MEASUREMENT_ROLE: OFFICIAL_MODEL},
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        grade_fn=grade,
        metric="correct",
        roles=(
            ModelRole(name=PATIENT_ROLE, grading=False, official_model=OFFICIAL_MODEL),
            ModelRole(name=MEASUREMENT_ROLE, grading=False, official_model=OFFICIAL_MODEL),
            ModelRole(name=MODERATOR_ROLE, grading=True, official_model=OFFICIAL_MODEL),
        ),
        scale=score.Scale(floor=0.0, ceiling=1.0),
        sources=(SOURCE,),
        licence="MIT",
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo=UPSTREAM_REPO,
            commit=UPSTREAM_COMMIT,
            dataset_revision=UPSTREAM_COMMIT,
            reviewed_at=UPSTREAM_COMMIT,
            official_judge=OFFICIAL_MODEL,
            scorer_symbol="agentclinic.py::compare_results",
        ),
        scorer_note=SCORER_NOTE,
        check_ready=check_ready,
    ),
    make_env=AgentClinicEnvFactory(),
    gold_solver=gold_solver,
    conformance_replies={
        PATIENT_ROLE: _conformance_patient,
        MEASUREMENT_ROLE: _conformance_measurement,
        MODERATOR_ROLE: _conformance_moderator,
    },
)

__all__ = ["BENCHMARK", "SCORER_NOTE", "check_ready", "gold_solver", "grade", "read"]
