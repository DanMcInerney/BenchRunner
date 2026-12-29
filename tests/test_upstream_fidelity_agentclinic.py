"""Upstream-fidelity golden vectors for `agentclinic` (group `agentclinic`).

`tests/fixtures/upstream_fidelity/agentclinic.jsonl` was produced by running upstream's own `agentclinic.py`
offline (its `__main__` CLI with default arguments, every LLM call answered from a script and recorded; see the
header). These tests play the same scripts through BenchRunner's env and grader and require the same requests to
each agent, byte for byte and in the same order, and the same verdict.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchrunner import dataset, episode, roles
from benchrunner.envs import agentclinic as ac_env
from benchrunner.sets import agentclinic as ac_set
from benchrunner.types import Misconfigured, ModelCompletion, ModelRequest, ProvenanceClass, ScoringError, Unavailable

FIXTURE = Path(__file__).parent / "fixtures" / "upstream_fidelity" / "agentclinic.jsonl"
REPO_DATA = Path(__file__).resolve().parents[1] / "local" / "data"
HEADER, *ROWS = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
BENCH = ac_set.BENCHMARK
AUX_ROLES = (ac_env.PATIENT_ROLE, ac_env.MEASUREMENT_ROLE, ac_env.MODERATOR_ROLE)


def _rows(kind: str) -> list[dict[str, Any]]:
    return [r for r in ROWS if r.get("kind") == kind]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Scripted:
    """`ModelClient` answering one agent role from a script and logging every request it receives."""

    def __init__(self, role: str, log: list[dict[str, Any]], script: dict[str, Any]) -> None:
        self.role, self.model_id, self.log, self.script, self.n = role, f"scripted-{role}", log, script, 0

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.log.append({"role": self.role, "messages": [dict(m) for m in request.messages], "temperature": request.temperature, "max_tokens": request.max_tokens})
        reply = self.script["moderator"] if self.role == ac_env.MODERATOR_ROLE else self.script[self.role][self.n]
        self.n += 1
        return ModelCompletion(text=reply, requested_model=self.model_id, observed_model=self.model_id)


def _ingest(root: Path, raw_rows: list[dict[str, Any]]) -> Path:
    raw = root / "agentclinic" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / ac_env.JSONL_NAME).write_text("".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8")
    dataset.write(root / "agentclinic", "agentclinic", BENCH.read(raw), sources=BENCH.sources, licence=BENCH.licence)
    return root


@pytest.fixture(scope="module")
def clinic(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data root holding upstream's first MedQA scenarios (the ones the scripted behaviours ran on)."""
    rows = sorted(_rows("row"), key=lambda r: r["index"])
    assert [r["index"] for r in rows] == list(range(len(rows)))
    return _ingest(tmp_path_factory.mktemp("agentclinic-fixture"), [r["row"] for r in rows])


def _play(root: Path, seed: int, script: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    """Run one case with the scripted doctor replies and agents; return every request (doctor's included) and the grade."""
    log: list[dict[str, Any]] = []
    clients = {role: _Scripted(role, log, script) for role in AUX_ROLES}
    directory = root / "agentclinic"
    with dataset.using_data_dir(root), roles.using_role_clients(clients):
        env = BENCH.make_env()
        obs = env.reset(seed)
        for reply in script["doctor"]:
            assert obs.open_action, "the case ended while scripted doctor replies were left"
            messages = obs.data["messages"]
            assert obs.text == messages[1]["content"]
            log.append({"role": "doctor", "messages": messages})
            obs, outcome = env.step(reply)
        assert not obs.open_action and outcome.done, "the case is still open after the scripted doctor replies"
        case = next(c for c in dataset.cases(directory, split=None) if c.payload["seed"] == seed)
        metrics = env.metrics()
        graded = BENCH.grade(case, {"upstream": metrics}, dataset.key(directory)[case.id])
    return log, graded, metrics


def test_fixture_header_matches_the_benchmark_pin() -> None:
    assert HEADER["benchmark"] == "agentclinic" and HEADER["evidence"] == "executed"
    assert BENCH.upstream is not None
    assert (HEADER["upstream_repo"], HEADER["upstream_commit"]) == (BENCH.upstream.repo, BENCH.upstream.commit)
    assert HEADER["scorer_symbol"] == BENCH.upstream.scorer_symbol == "agentclinic.py::compare_results"
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    assert FIXTURE.stat().st_size < 150_000


@pytest.mark.parametrize("row", _rows("moderator_reply"), ids=lambda r: repr(r["reply"]))
def test_moderator_reply_rule_is_compare_results(row: dict[str, Any]) -> None:
    # compare_results returns query_model's collapsed reply lowercased; main() credits it only when it is "yes".
    assert ac_env.query_model_text(row["reply"]).lower() == row["compare_results"]
    assert ac_env.moderator_says_correct(row["reply"]) is row["correct"]


def test_moderator_quirks_are_kept() -> None:
    verdicts = {r["reply"]: r["correct"] for r in _rows("moderator_reply")}
    assert verdicts["Yes"] and verdicts["YES"] and verdicts["yES"]
    assert not verdicts["Yes."] and not verdicts["yes\n"] and not verdicts[" yes"] and not verdicts["Yes, they are the same."]


@pytest.mark.parametrize("row", _rows("scenario"), ids=lambda r: r["behaviour"])
def test_scripted_case_sends_upstreams_requests_and_gets_its_verdict(clinic: Path, row: dict[str, Any]) -> None:
    seed = int(row["case"].removeprefix("case-"))
    log, graded, _ = _play(clinic, seed, row["script"])
    got = [(c["role"], _sha(c["messages"][0]["content"]), _sha(c["messages"][1]["content"])) for c in log]
    want = [(c["role"], c["system_sha256"], c["user_sha256"]) for c in row["calls"]]
    assert got == want
    for mine, theirs in zip(log, row["calls"], strict=True):
        assert [m["role"] for m in mine["messages"]] == ["system", "user"]
        if mine["role"] != "doctor":  # the doctor's sampling is the solver's own
            assert (mine["temperature"], mine["max_tokens"]) == (theirs["temperature"], theirs["max_tokens"]) == (0.05, 200)
    for text in row.get("texts", ()):
        assert log[text["call"]]["role"] == text["role"]
        assert log[text["call"]]["messages"][0]["content"] == text["system"]
        assert log[text["call"]]["messages"][1]["content"] == text["user"]
    assert graded["correct"] == row["correct"]
    assert graded["diagnosed"] == (0.0 if row["verdict"] is None else 1.0)


def test_scripted_behaviours_cover_the_protocol() -> None:
    by = {r["behaviour"]: r for r in _rows("scenario")}
    assert by["correct_first_turn"]["correct"] == 1.0 and by["wrong_after_question"]["correct"] == 0.0
    assert by["moderator_yes_period"]["verdict"] == "INCORRECT"  # "Yes." is not "yes"
    never = by["never_diagnoses"]
    assert never["verdict"] is None and [c["role"] for c in never["calls"]].count("doctor") == 20
    assert never["calls"][-1]["role"] == "patient"  # upstream still asks the patient after the 20th doctor reply
    assert ac_env.FINAL_QUESTION in never["texts"][-1]["user"]
    last = by["diagnoses_at_last_inference"]
    assert last["verdict"] == "CORRECT" and [c["role"] for c in last["calls"]].count("doctor") == 20
    assert by["whitespace_collapse"]["verdict"] == "CORRECT"  # "DIAGNOSIS\nREADY" collapses to a diagnosis
    assert by["measurement_only_never_diagnoses"]["calls"][-1]["role"] == "measurement"
    assert "measurement" in {c["role"] for c in by["test_requests"]["calls"]}


def _real_raw_rows() -> list[dict[str, Any]]:
    for root in (dataset.default_data_dir(), REPO_DATA):
        path = root / "agentclinic" / "raw" / ac_env.JSONL_NAME
        if path.is_file() and dataset.sha256(path) == ac_env.JSONL_SHA256:
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    pytest.skip("agentclinic raw data not fetched (benchrunner ingest agentclinic --fetch)")


def test_every_case_sends_upstreams_requests(tmp_path: Path) -> None:
    """All 107 real cases under the generic script: the patient's, measurement's and moderator's prompts carry each
    case's information exactly as upstream renders it, and the verdicts match."""
    root = _ingest(tmp_path, _real_raw_rows())
    key = dataset.key(root / "agentclinic")
    template = _rows("generic_script")[0]
    rows = _rows("case_prompts")
    assert len(rows) == 107
    for row in rows:
        seed = int(row["case"].removeprefix("case-"))
        script = {
            "doctor": [d.replace("{correct_diagnosis}", key[row["case"]]["correct_diagnosis"]) for d in template["doctor"]],
            "patient": template["patient"],
            "measurement": template["measurement"],
            "moderator": template["moderator"]["even" if seed % 2 == 0 else "odd"],
        }
        log, graded, _ = _play(root, seed, script)
        got = [[c["role"], _sha(c["messages"][0]["content"] + "\x00" + c["messages"][1]["content"])[:16]] for c in log]
        assert got == row["calls"], row["case"]
        assert graded["correct"] == row["correct"], row["case"]


def test_real_ingest_keeps_ids_and_splits(tmp_path: Path) -> None:
    root = _ingest(tmp_path, _real_raw_rows())
    cases = dataset.cases(root / "agentclinic", split=None)
    assert sorted(c.id for c in cases) == sorted(f"case-{i}" for i in range(107))
    assert {int(c.id.removeprefix("case-")) for c in cases if c.split == "dev"} == set(ac_env.DEV_CASES)
    split_of_group: dict[str, set[str]] = {}
    for c in cases:
        split_of_group.setdefault(c.group, set()).add(c.split)
    assert all(len(s) == 1 for s in split_of_group.values())


def test_solver_sees_neither_the_diagnosis_nor_the_agents_information(clinic: Path) -> None:
    directory = clinic / "agentclinic"
    key = dataset.key(directory)
    aux = dataset.aux(directory)
    for case in dataset.cases(directory, split=None):
        assert set(case.payload) == {"seed", "presentation"}
        assert set(aux[case.id]) == {"patient_information", "measurement_information"}
        dx = key[case.id]["correct_diagnosis"]
        assert dx not in json.dumps(case.payload) and dx not in case.id and dx not in case.group
        script = {"doctor": ["What brings you in?"], "patient": ["I feel unwell."]}
        clients = {role: _Scripted(role, [], script) for role in AUX_ROLES}
        with dataset.using_data_dir(clinic), roles.using_role_clients(clients):
            env = BENCH.make_env()
            seen = [env.reset(case.payload["seed"])]
            seen.append(env.step("What brings you in?")[0])
        for obs in seen:
            blob = obs.text + json.dumps(obs.data)
            assert dx not in blob
            assert aux[case.id]["patient_information"] not in blob and aux[case.id]["measurement_information"] not in blob
            assert case.payload["presentation"] in obs.data["messages"][0]["content"]


def test_episode_is_deterministic_and_rolls_back_a_failed_agent_call(clinic: Path) -> None:
    script = {"doctor": ["Hello?", "REQUEST TEST: CBC", "DIAGNOSIS READY: x"], "patient": ["Hi."], "measurement": ["RESULTS: NORMAL READINGS"], "moderator": "No"}
    first, _, m1 = _play(clinic, 3, script)
    second, _, m2 = _play(clinic, 3, script)
    assert first == second and m1 == m2

    class _FlakyOnce(_Scripted):
        def complete(self, request: ModelRequest) -> ModelCompletion:
            if not getattr(self, "failed", False):
                self.failed = True
                raise Unavailable("provider outage")
            return super().complete(request)

    log: list[dict[str, Any]] = []
    clients = {role: (_FlakyOnce if role == ac_env.PATIENT_ROLE else _Scripted)(role, log, script) for role in AUX_ROLES}
    with dataset.using_data_dir(clinic), roles.using_role_clients(clients):
        env = BENCH.make_env()
        env.reset(3)
        with pytest.raises(Unavailable):
            env.step("Hello?")
        assert env.metrics()["transcript"] == [] and env.metrics()["doctor_inferences"] == 0
        for reply in script["doctor"]:
            env.step(reply)
        assert env.metrics()["transcript"] == m1["transcript"]
        with pytest.raises(ValueError, match="already finished"):
            env.step("anything")


def test_unbound_agent_role_is_misconfigured(clinic: Path) -> None:
    with dataset.using_data_dir(clinic), roles.using_role_clients({}):
        env = BENCH.make_env()
        env.reset(0)
        with pytest.raises(Misconfigured, match="patient"):
            env.step("How are you?")


def test_uninformed_doctor_never_diagnoses_and_scores_zero(clinic: Path) -> None:
    script = {"patient": [f"Answer {i}." for i in range(20)], "moderator": "Yes"}
    log: list[dict[str, Any]] = []
    clients = {role: _Scripted(role, log, script) for role in AUX_ROLES}
    directory = clinic / "agentclinic"
    case = next(c for c in dataset.cases(directory, split=None) if c.payload["seed"] == 0)
    with dataset.using_data_dir(clinic), roles.using_role_clients(clients):
        env = BENCH.make_env()
        res = episode.uninformed_episode_solver().solve_episode(case, env, mission=BENCH.mission, question=BENCH.question, max_ticks=BENCH.max_ticks)
        graded = BENCH.grade(case, res.output, dataset.key(directory)[case.id])
    assert res.output["ticks"] == 20
    assert [c["role"] for c in log] == ["patient"] * 20  # no moderator call without "DIAGNOSIS READY"
    assert graded == {"correct": 0.0, "diagnosed": 0.0, "doctor_inferences": 20.0, "test_requests": 0.0}


def test_grade_rejects_incomplete_or_inconsistent_records(clinic: Path) -> None:
    case = dataset.cases(clinic / "agentclinic", split=None)[0]
    answer = dataset.key(clinic / "agentclinic")[case.id]
    assert BENCH.grade(case, None, answer) == {"correct": 0.0}
    for bad in ({}, {"text": ""}, {"upstream": {}}):
        with pytest.raises(ScoringError):
            BENCH.grade(case, bad, answer)
    short = {"upstream": {"total_inferences": 20, "transcript": [{"speaker": "agent", "text": "Hi"}, {"speaker": "patient", "text": "Hello"}]}}
    with pytest.raises(ScoringError, match="1 of 20"):
        BENCH.grade(case, short, answer)
    after = {"upstream": {"total_inferences": 20, "transcript": [{"speaker": "agent", "text": "DIAGNOSIS READY: a"}, {"speaker": "patient", "text": "?"}]}}
    with pytest.raises(ScoringError, match="after the doctor's diagnosis"):
        BENCH.grade(case, after, answer)
    done = {"upstream": {"total_inferences": 20, "transcript": [{"speaker": "agent", "text": "DIAGNOSIS READY: a"}]}}
    with pytest.raises(Misconfigured, match="re-ingest"):
        BENCH.grade(case, done, {"seed": 0})


def test_benchmark_declares_upstreams_roles_protocol_and_labels() -> None:
    assert BENCH.kind == "episode" and BENCH.metric == "correct" and BENCH.max_ticks == ac_env.TOTAL_INFERENCES == 20
    assert {r.name: (r.grading, r.official_model) for r in BENCH.roles} == {
        "patient": (False, "gpt-4-turbo-preview"),
        "measurement": (False, "gpt-4-turbo-preview"),
        "moderator": (True, "gpt-4-turbo-preview"),
    }
    assert BENCH.upstream is not None and BENCH.upstream.provenance is ProvenanceClass.USER_JUDGE
    assert BENCH.upstream.official_judge == "gpt-4-turbo-preview"
    assert BENCH.scale.floor == 0.0 and BENCH.scale.ceiling == 1.0 and BENCH.scale.pass_value == 1.0
    assert [s.file for s in BENCH.sources] == ["agentclinic_medqa.jsonl"] and BENCH.sources[0].sha256 == ac_env.JSONL_SHA256
    assert BENCH.question == "" and BENCH.baselines == {}
    assert set(BENCH.conformance_replies) == set(AUX_ROLES)
    gold = ac_env.moderator_messages("DIAGNOSIS READY: Myasthenia gravis", "Myasthenia gravis")
    wrong = ac_env.moderator_messages("DIAGNOSIS READY: Migraine", "Myasthenia gravis")
    reply = BENCH.conformance_replies["moderator"]
    assert reply(ModelRequest(messages=gold)) == "Yes" and reply(ModelRequest(messages=wrong)) == "No"


def test_gold_solver_reaches_the_ceiling_with_a_favourable_moderator(clinic: Path) -> None:
    directory = clinic / "agentclinic"
    answers = dataset.key(directory)
    clients = {role: _Scripted(role, [], {"moderator": "Yes"}) for role in AUX_ROLES}
    work = BENCH.work_for(BENCH.gold_solver(answers), data_root=clinic)
    with roles.using_role_clients(clients):
        for case in dataset.cases(directory, split=None)[:3]:
            res = work(case)
            assert BENCH.grade(case, res.output, answers[case.id])["correct"] == 1.0


def test_check_ready_needs_the_fetched_dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BENCHRUNNER_DATA_DIR", str(tmp_path))
    with pytest.raises(Misconfigured, match="benchrunner ingest agentclinic --fetch"):
        ac_env.check_ready()
    assert BENCH.check_ready is ac_env.check_ready
