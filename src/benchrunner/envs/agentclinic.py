"""AgentClinic-MedQA: upstream's doctor / patient / measurement dialogue, with the solver as the doctor.

Upstream of record: `SamuelSchmidgall/AgentClinic` @ `b6fbe22300e99a267a7ac94eaa465ab552eef741`, `agentclinic.py`
(MIT, Copyright (c) 2024 Samuel Schmidgall): `main()` run with its CLI defaults (`--agent_dataset MedQA`, i.e. the
107 cases of `agentclinic_medqa.jsonl`; `--total_inferences 20`; no doctor or patient bias; no image requests;
`gpt4` for all four agents), `DoctorAgent`, `PatientAgent`, `MeasurementAgent`, `query_model` and `compare_results`.
The prompt templates below are transcribed verbatim from that file. The protocol, as `main()` runs it:

- The doctor speaks first. Before each of its (at most 20) inferences the doctor model receives
  `DoctorAgent.system_prompt()` (which counts the inferences made so far) and the user message
  `"\\nHere is a history of your dialogue: " + history + "\\n Here was the patient response: " + reply + ...`.
  Before the 20th inference `"This is the final question. Please provide a diagnosis.\\n"` is appended to the
  pending reply, with no separator.
- A doctor reply containing `DIAGNOSIS READY` ends the case and goes to the moderator. Otherwise a reply containing
  `REQUEST TEST` goes to the measurement agent, whose result is also appended to the patient's history; any other
  reply goes to the patient, whose answer is also appended to the measurement agent's history. That result or answer
  is the "patient response" of the doctor's next prompt.
- After a 20th doctor reply without `DIAGNOSIS READY` the patient (or measurement agent) still answers once more,
  unused, and the case is incorrect.
- `query_model` (the `gpt4` backend) collapses whitespace in every reply, the doctor's included:
  `re.sub("\\s+", " ", answer)`. So `"DIAGNOSIS\\nREADY"` counts as a diagnosis.
- The moderator (`compare_results`) sees the doctor's whole final reply and the correct diagnosis; the case is
  correct only if its collapsed reply, lowercased, equals `"yes"` exactly (`"Yes."` is incorrect: upstream quirk).

The case's patient and examination information is rendered at ingest exactly as upstream interpolates it
(`"{}".format(dict)`, i.e. the Python repr) and kept in `aux.jsonl`; the correct diagnosis is only in `key.jsonl`.
The doctor sees only what upstream shows it: `Objective_for_Doctor` and the dialogue.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import dataset
from .. import roles as role_runtime
from ..dataset import Source
from ..types import Misconfigured, ModelRequest, Observation, Outcome, Usage

NAME = "agentclinic"
UPSTREAM_REPO = "SamuelSchmidgall/AgentClinic"
UPSTREAM_COMMIT = "b6fbe22300e99a267a7ac94eaa465ab552eef741"
JSONL_NAME = "agentclinic_medqa.jsonl"  # main(): --agent_dataset default "MedQA" -> ScenarioLoaderMedQA
JSONL_SHA256 = "d91038a2984f21bb1d43edd88c7958d090ef42ba80f5be487b22b903bf3a35ea"
SOURCE = Source(
    file=JSONL_NAME,
    url=f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/{JSONL_NAME}",
    sha256=JSONL_SHA256,
)

TOTAL_INFERENCES = 20  # main(): --total_inferences default
# query_model("gpt4", ...): every agent is "gpt-4-turbo-preview" at temperature 0.05 with max_tokens 200.
OFFICIAL_MODEL = "gpt-4-turbo-preview"
TEMPERATURE = 0.05
MAX_TOKENS = 200

PATIENT_ROLE = "patient"
MEASUREMENT_ROLE = "measurement"
MODERATOR_ROLE = "moderator"

DIAGNOSIS_READY = "DIAGNOSIS READY"
REQUEST_TEST = "REQUEST TEST"
FINAL_QUESTION = "This is the final question. Please provide a diagnosis.\n"
MODERATOR_SYSTEM = (
    "You are responsible for determining if the corrent diagnosis and the doctor diagnosis are the same disease. "
    "Please respond only with Yes or No. Nothing else."
)

# Cases in `dev`: the membership they had under the previous (MedQA-Extended) ingest, which grouped cases by
# diagnosis, so no previously heldout case becomes visible. Every other case is `heldout`.
DEV_CASES: frozenset[int] = frozenset(
    {2, 3, 4, 12, 26, 29, 32, 37, 39, 48, 49, 52, 54, 56, 57, 59, 62, 70, 71, 72, 83, 85, 90, 91, 94, 98, 103, 104}
)

_WHITESPACE = re.compile(r"\s+")


def query_model_text(answer: str) -> str:
    """`query_model`'s post-processing of a reply for the default `gpt4` backend: `re.sub("\\s+", " ", answer)`."""
    return _WHITESPACE.sub(" ", answer)


def doctor_system_prompt(presentation: str, asked: int, max_infs: int = TOTAL_INFERENCES) -> str:
    """`DoctorAgent.system_prompt()` with no bias and `img_request=False`."""
    base = (
        "You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient who "
        f"you will ask questions in order to understand their disease. You are only allowed to ask {max_infs} questions total "
        f"before you must make a decision. You have asked {asked} questions so far. You can request test results using the "
        'format "REQUEST TEST: [test]". For example, "REQUEST TEST: Chest_X-Ray". Your dialogue will only be 1-3 '
        'sentences in length. Once you have decided to make a diagnosis please type "DIAGNOSIS READY: [diagnosis here]"'
    )
    presentation_text = (
        f"\n\nBelow is all of the information you have. {presentation}. \n\n Remember, you must discover their disease by asking "
        "them questions. You are also able to provide exams."
    )
    return base + presentation_text


def doctor_user_prompt(history: str, question: str) -> str:
    """`DoctorAgent.inference_doctor(question)`'s prompt."""
    return "\nHere is a history of your dialogue: " + history + "\n Here was the patient response: " + question + "Now please continue your dialogue\nDoctor: "


def patient_system_prompt(symptoms: str) -> str:
    """`PatientAgent.system_prompt()` with no bias."""
    base = (
        "You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a doctor "
        "who will ask you questions and will perform exams on you in order to understand your disease. Your answer "
        "will only be 1-3 sentences in length."
    )
    symptoms_text = (
        f"\n\nBelow is all of your information. {symptoms}. \n\n Remember, you must not reveal your disease explicitly but may "
        "only convey the symptoms you have in the form of dialogue if you are asked."
    )
    return base + symptoms_text


def patient_user_prompt(history: str, question: str) -> str:
    """`PatientAgent.inference_patient(question)`'s prompt."""
    return "\nHere is a history of your dialogue: " + history + "\n Here was the doctor response: " + question + "Now please continue your dialogue\nPatient: "


def measurement_system_prompt(information: str) -> str:
    """`MeasurementAgent.system_prompt()`."""
    base = 'You are an measurement reader who responds with medical test results. Please respond in the format "RESULTS: [results here]"'
    presentation = (
        f"\n\nBelow is all of the information you have. {information}. \n\n If the requested results are not in your data then you "
        "can respond with NORMAL READINGS."
    )
    return base + presentation


def measurement_user_prompt(history: str, question: str) -> str:
    """`MeasurementAgent.inference_measurement(question)`'s prompt."""
    return "\nHere is a history of the dialogue: " + history + "\n Here was the doctor measurement request: " + question


def moderator_messages(doctor_dialogue: str, correct_diagnosis: str) -> tuple[dict[str, str], dict[str, str]]:
    """`compare_results(diagnosis, correct_diagnosis, ...)`'s query, as `query_model` sends it to the `gpt4` backend."""
    user = "\nHere is the correct diagnosis: " + correct_diagnosis + "\n Here was the doctor dialogue: " + doctor_dialogue + "\nAre these the same?"
    return {"role": "system", "content": MODERATOR_SYSTEM}, {"role": "user", "content": user}


def moderator_says_correct(reply: str) -> bool:
    """`compare_results(...) == "yes"` in `main()`: the collapsed reply, lowercased, must be exactly `yes`."""
    return query_model_text(reply).lower() == "yes"


def render_case(row: Mapping[str, Any]) -> dict[str, str]:
    """What upstream's `ScenarioMedQA` hands each agent, rendered as `"{}".format(...)` renders it.

    `exam_information()` adds the test results to the physical examination findings under `"tests"`.
    """
    osce = row["OSCE_Examination"]
    exams = osce["Physical_Examination_Findings"]
    if not isinstance(exams, Mapping):
        raise ValueError("AgentClinic case: Physical_Examination_Findings must be an object (upstream adds 'tests' to it)")
    exams = dict(exams)
    exams["tests"] = osce["Test_Results"]
    return {
        "presentation": "{}".format(osce["Objective_for_Doctor"]),
        "patient_information": "{}".format(osce["Patient_Actor"]),
        "measurement_information": f"{exams}",
        "correct_diagnosis": str(osce["Correct_Diagnosis"]),
    }


def default_raw_dir() -> Path:
    return dataset.default_data_dir() / NAME / "raw"


def check_ready(raw_dir: Path | None = None) -> None:
    """Verify the pinned AgentClinic-MedQA file is present under `raw_dir`."""
    base = (raw_dir or default_raw_dir()).expanduser()
    if not (base / JSONL_NAME).is_file():
        raise Misconfigured("agentclinic data not ingested; run: benchrunner ingest agentclinic --fetch")


def load_rows(raw_dir: Path | None = None) -> list[dict[str, Any]]:
    """The upstream scenarios in file order (`ScenarioLoaderMedQA`: one JSON object per line)."""
    base = (raw_dir or default_raw_dir()).expanduser()
    check_ready(base)
    with (base / JSONL_NAME).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def normalize_diagnosis(diagnosis: str) -> str:
    """Canonical lowercase diagnosis key collapsing parenthetical abbreviations and punctuation (grouping only)."""
    no_parens = re.sub(r"\([^)]*\)", "", diagnosis.lower())
    return re.sub(r"[^a-z0-9]+", " ", no_parens).strip()


def diagnosis_group_id(diagnosis: str) -> str:
    """Opaque deterministic group id keeping cases with the same diagnosis in one split."""
    norm = normalize_diagnosis(diagnosis)
    digest = hashlib.blake2b(f"agentclinic-group\x1f{norm}".encode(), digest_size=6).hexdigest()
    return f"dx-{digest}"


@dataclasses.dataclass(frozen=True)
class CaseInfo:
    """The rendered scenario information the three upstream agents receive."""

    presentation: str
    patient_information: str
    measurement_information: str


class AgentClinicEnv:
    """One AgentClinic case as upstream's `main()` loop runs it; each `step` is one doctor inference.

    The doctor's observation carries the exact chat upstream sends its doctor model: `data["messages"]` (system
    prompt, then the user prompt) with `text` repeating the user prompt. The patient and measurement agents are the
    bound `patient` and `measurement` roles; the moderator is called when grading.
    """

    name = NAME

    def __init__(self, benchmark_name: str = NAME, total_inferences: int = TOTAL_INFERENCES, cases: Mapping[int, CaseInfo] | None = None) -> None:
        self.benchmark_name = benchmark_name
        self.total_inferences = max(1, int(total_inferences))
        self._explicit = dict(cases) if cases is not None else None
        self._cached_root: Path | None = None
        self._cases: dict[int, CaseInfo] | None = None
        self._st: dict[str, Any] | None = None

    def _load(self) -> dict[int, CaseInfo]:
        if self._explicit is not None:
            return self._explicit
        root = (dataset.default_data_dir() / self.benchmark_name).resolve()
        if self._cached_root == root and self._cases is not None:
            return self._cases
        aux = dataset.aux(root)
        loaded: dict[int, CaseInfo] = {}
        for case in dataset.cases(root, split=None):
            priv = aux.get(case.id, {})
            if "patient_information" not in priv or "measurement_information" not in priv or "presentation" not in case.payload:
                raise Misconfigured(f"{self.benchmark_name}: case {case.id!r} lacks the agents' scenario information; re-ingest {self.benchmark_name}")
            loaded[int(case.payload["seed"])] = CaseInfo(
                presentation=str(case.payload["presentation"]),
                patient_information=str(priv["patient_information"]),
                measurement_information=str(priv["measurement_information"]),
            )
        self._cached_root, self._cases = root, loaded
        return loaded

    @property
    def _state(self) -> dict[str, Any]:
        if self._st is None:
            raise RuntimeError("AgentClinicEnv.step() called before reset()")
        return self._st

    def reset(self, seed: int) -> Observation:
        cases = self._load()
        if int(seed) not in cases:
            raise KeyError(f"unknown agentclinic seed {seed}")
        info = cases[int(seed)]
        self._st = {
            "seed": int(seed),
            "info": info,
            "inference": 0,  # doctor inferences made (DoctorAgent.infs)
            "pending": "",  # main()'s pi_dialogue: the reply the doctor's next prompt calls "patient response"
            "doctor_history": "",
            "patient_history": "",
            "measurement_history": "",
            "transcript": [],
            "diagnosis": "",
            "end_reason": "",
            "test_requests": 0,
            "usage": Usage(),
        }
        self._before_doctor()
        return self._observe()

    def _before_doctor(self) -> None:
        st = self._state
        if st["inference"] == self.total_inferences - 1:
            st["pending"] += FINAL_QUESTION

    def doctor_messages(self) -> tuple[dict[str, str], dict[str, str]]:
        """The chat upstream sends the doctor model for its next inference."""
        st = self._state
        system = doctor_system_prompt(st["info"].presentation, st["inference"], self.total_inferences)
        return {"role": "system", "content": system}, {"role": "user", "content": doctor_user_prompt(st["doctor_history"], st["pending"])}

    def _observe(self) -> Observation:
        st = self._state
        done = bool(st["end_reason"])
        data: dict[str, Any] = {"inference": st["inference"], "total_inferences": self.total_inferences}
        if done:
            return Observation(text="", open_action=False, data=data, progress=1.0)
        messages = self.doctor_messages()
        data["messages"] = [dict(m) for m in messages]
        return Observation(text=messages[1]["content"], open_action=True, data=data, progress=st["inference"] / self.total_inferences)

    def _ask(self, role: str, system: str, user: str) -> str:
        client = role_runtime.role_client(role)
        request = ModelRequest(
            messages=({"role": "system", "content": system}, {"role": "user", "content": user}),
            model=client.model_id,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            role=role,
        )
        completion = client.complete(request)
        self._state["usage"] = self._state["usage"] + completion.usage
        return query_model_text(completion.text or "")

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        st = self._state
        if st["end_reason"]:
            raise ValueError("agentclinic case is already finished")
        snapshot = copy.deepcopy(st)
        try:
            note = self._doctor_turn(str(choice))
        except BaseException:
            # A participant that could not reply leaves this inference unplayed, so a retried step is not applied twice.
            self._st = snapshot
            raise
        obs = self._observe()
        done = bool(st["end_reason"])
        return obs, Outcome(done=done, success=None, reward=None, progress=1.0 if done else obs.progress, note=note)

    def _doctor_turn(self, reply: str) -> str:
        st = self._state
        tick = st["inference"]
        doctor_dialogue = query_model_text(reply)
        st["doctor_history"] += st["pending"] + "\n\n" + doctor_dialogue + "\n\n"
        st["inference"] += 1
        st["transcript"].append({"speaker": "agent", "text": doctor_dialogue, "tick": tick})
        if DIAGNOSIS_READY in doctor_dialogue:
            st["diagnosis"] = doctor_dialogue
            st["end_reason"] = "diagnosis"
            return "diagnosis submitted"
        if REQUEST_TEST in doctor_dialogue:
            info = st["info"]
            result = self._ask(
                MEASUREMENT_ROLE,
                measurement_system_prompt(info.measurement_information),
                measurement_user_prompt(st["measurement_history"], doctor_dialogue),
            )
            st["measurement_history"] += doctor_dialogue + "\n\n" + result + "\n\n"
            st["patient_history"] += result + "\n\n"
            st["test_requests"] += 1
            speaker, st["pending"] = MEASUREMENT_ROLE, result
        else:
            info = st["info"]
            answer = self._ask(
                PATIENT_ROLE,
                patient_system_prompt(info.patient_information),
                patient_user_prompt(st["patient_history"], doctor_dialogue),
            )
            st["patient_history"] += doctor_dialogue + "\n\n" + answer + "\n\n"
            st["measurement_history"] += answer + "\n\n"
            speaker, st["pending"] = PATIENT_ROLE, answer
        st["transcript"].append({"speaker": speaker, "text": st["pending"], "tick": tick})
        if st["inference"] >= self.total_inferences:
            st["end_reason"] = "inference_budget"  # the reply just obtained is never shown to the doctor
            return "inference budget exhausted without a diagnosis"
        self._before_doctor()
        return f"{speaker}: {st['pending'][:120]}"

    def metrics(self) -> dict[str, Any]:
        if self._st is None:
            return {}
        st = self._st
        usage: Usage = st["usage"]
        return {
            "transcript": [dict(t) for t in st["transcript"]],
            "total_inferences": self.total_inferences,
            "doctor_inferences": st["inference"],
            "diagnosed": int(bool(st["diagnosis"])),
            "diagnosis_dialogue": st["diagnosis"],
            "test_requests": st["test_requests"],
            "end_reason": st["end_reason"],
            "participant_requests": usage.requests,
            "participant_input_tokens": usage.input_tokens,
            "participant_output_tokens": usage.output_tokens,
            "participant_cost_usd": usage.cost_usd,
        }


@dataclasses.dataclass(frozen=True)
class AgentClinicEnvFactory:
    """Picklable factory so `SimPool` workers can build the env."""

    benchmark_name: str = NAME

    def __call__(self) -> AgentClinicEnv:
        return AgentClinicEnv(self.benchmark_name)


def final_doctor_dialogue(transcript: Sequence[Mapping[str, Any]], total_inferences: int) -> str | None:
    """Replay `main()`'s stopping rule over a recorded transcript: the diagnosing reply, or None if there was none.

    Raises ValueError when the transcript is not a complete upstream episode.
    """
    doctor = [str(t.get("text", "")) for t in transcript if t.get("speaker") == "agent"]
    for idx, text in enumerate(doctor):
        if DIAGNOSIS_READY in text:
            if idx != len(doctor) - 1 or transcript[-1].get("speaker") != "agent":
                raise ValueError("the dialogue continued after the doctor's diagnosis")
            return text
    if len(doctor) < total_inferences:
        raise ValueError(f"the episode ended after {len(doctor)} of {total_inferences} doctor inferences without a diagnosis")
    return None


__all__ = [
    "DEV_CASES",
    "DIAGNOSIS_READY",
    "FINAL_QUESTION",
    "JSONL_NAME",
    "MAX_TOKENS",
    "MEASUREMENT_ROLE",
    "MODERATOR_ROLE",
    "MODERATOR_SYSTEM",
    "OFFICIAL_MODEL",
    "PATIENT_ROLE",
    "REQUEST_TEST",
    "SOURCE",
    "TEMPERATURE",
    "TOTAL_INFERENCES",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "AgentClinicEnv",
    "AgentClinicEnvFactory",
    "CaseInfo",
    "check_ready",
    "diagnosis_group_id",
    "doctor_system_prompt",
    "doctor_user_prompt",
    "final_doctor_dialogue",
    "load_rows",
    "measurement_system_prompt",
    "measurement_user_prompt",
    "moderator_messages",
    "moderator_says_correct",
    "normalize_diagnosis",
    "patient_system_prompt",
    "patient_user_prompt",
    "query_model_text",
    "render_case",
]
