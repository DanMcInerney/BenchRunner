"""WorkBench: upstream's structured-outputs agent loop, tools and state-based evaluator (olly-styles/WorkBench)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from benchrunner import episode
from benchrunner.dataset import Case
from benchrunner.envs.workbench import (
    AGENT_STOPPED_MESSAGE,
    ALL_DOMAINS,
    MAX_ITERATIONS,
    MAX_TICKS,
    POLICIES,
    REQUIRED_RAW_FILES,
    SYSTEM_PROMPT,
    WORKBENCH_COMMIT,
    WorkBenchEnv,
    check_ready,
    default_raw_dir,
    load_bundle,
    score_prediction,
)
from benchrunner.llm_solver import LLMSolver
from benchrunner.sets import workbench as wb_set
from benchrunner.types import Misconfigured, ModelCompletion, ProvenanceClass, ToolCall


def _write_synthetic_workbench_fixture(raw_dir: Path) -> Path:
    """Create a compact self-contained offline WorkBench fixture covering all 5 operational domains."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "email_addresses.csv").write_text(
        "alice.chen@atlas.com\nbob.lee@atlas.com\ncara.diaz@atlas.com\n",
        encoding="utf-8",
    )

    def _write_csv(name: str, headers: list[str], rows: list[list[str]]) -> None:
        with (raw_dir / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            w.writerows(rows)

    _write_csv(
        "analytics_data.csv",
        ["date_of_visit", "visitor_id", "page_views", "session_duration_seconds", "traffic_source", "user_engaged"],
        [
            ["2023-11-28", "001", "5", "40.0", "direct", "True"],
            ["2023-11-29", "002", "2", "15.0", "referral", "False"],
        ],
    )
    _write_csv(
        "calendar_events.csv",
        ["event_id", "event_name", "participant_email", "event_start", "duration"],
        [
            ["00000001", "Weekly Sync", "alice.chen@atlas.com", "2023-12-01 09:00:00", "60"],
            ["00000002", "Design Review", "bob.lee@atlas.com", "2023-12-01 10:00:00", "120"],
        ],
    )
    _write_csv(
        "customer_relationship_manager_data.csv",
        [
            "customer_id", "assigned_to_email", "customer_name", "customer_email", "customer_phone",
            "last_contact_date", "product_interest", "status", "follow_up_by", "notes",
        ],
        [
            ["00000001", "alice.chen@atlas.com", "Morgan Wilson", "morgan@example.com", "555-0100", "2023-11-01", "Software", "Lead", "2023-12-05", ""],
            ["00000002", "bob.lee@atlas.com", "Taylor Reed", "taylor@example.com", "555-0101", "2023-11-25", "Hardware", "Proposal", "2023-12-10", ""],
        ],
    )
    _write_csv(
        "emails.csv",
        ["email_id", "inbox/outbox", "sender/recipient", "subject", "sent_datetime", "body"],
        [
            ["00000001", "inbox", "alice.chen@atlas.com", "Update on Launch", "2023-11-28 10:00:00", "Ready to launch."],
        ],
    )
    _write_csv(
        "project_tasks.csv",
        ["task_id", "task_name", "assigned_to_email", "list_name", "due_date", "board"],
        [
            ["00000001", "Ship API", "alice.chen@atlas.com", "In Review", "2023-11-25", "Back end"],
            ["00000002", "Fix Navbar", "bob.lee@atlas.com", "Completed", "2023-11-20", "Front end"],
        ],
    )

    task_hdr = ["task", "outcome", "base_template", "chosen_template", "domains"]
    _write_csv(
        "customer_relationship_manager_tasks_and_outcomes.csv",
        task_hdr,
        [
            [
                "Update the status of Morgan Wilson to qualified in the crm",
                "['customer_relationship_manager.update_customer.func(customer_id=\"00000001\", field=\"status\", new_value=\"Qualified\")']",
                "Update status of {customer}",
                "Update status of {customer}",
                "['customer_relationship_manager']",
            ],
            [
                "Delete Taylor Reed from the crm",
                "['customer_relationship_manager.delete_customer.func(customer_id=\"00000002\")']",
                "Delete {customer}",
                "Delete {customer}",
                "['customer_relationship_manager']",
            ],
        ],
    )
    _write_csv(
        "project_management_tasks_and_outcomes.csv",
        task_hdr,
        [
            [
                "Move any of alice's tasks that are in review to completed",
                "['project_management.update_task.func(task_id=\"00000001\", field=\"list_name\", new_value=\"Completed\")']",
                "Move {name} review to completed",
                "Move {name} review to completed",
                "['project_management']",
            ],
            [
                "Move all of bob's tasks that are in progress to in review",
                "[]",
                "Move {name} progress to review",
                "Move {name} progress to review",
                "['project_management']",
            ],
        ],
    )
    _write_csv(
        "calendar_tasks_and_outcomes.csv",
        task_hdr,
        [
            [
                "Cancel my next meeting with alice",
                "['calendar.delete_event.func(event_id=\"00000001\")']",
                "Cancel next with {name}",
                "Cancel next with {name}",
                "['calendar']",
            ],
            [
                "Rename the next Weekly Sync meeting to Sprint Retro",
                "['calendar.update_event.func(event_id=\"00000001\", field=\"event_name\", new_value=\"Sprint Retro\")']",
                "Rename next {event}",
                "Rename next {event}",
                "['calendar']",
            ],
        ],
    )
    _write_csv(
        "email_tasks_and_outcomes.csv",
        task_hdr,
        [
            [
                "Forward my most recent email from alice to cara",
                "['email.forward_email.func(email_id=\"00000001\", recipient=\"cara.diaz@atlas.com\")']",
                "Forward latest from {a} to {b}",
                "Forward latest from {a} to {b}",
                "['email']",
            ],
            [
                "Reply to the latest email from alice with 'Got it, thank you!'",
                "['email.reply_email.func(email_id=\"00000001\", body=\"Got it, thank you!\")']",
                "Reply latest from {a}",
                "Reply latest from {a}",
                "['email']",
            ],
        ],
    )
    _write_csv(
        "multi_domain_tasks_and_outcomes.csv",
        task_hdr,
        [
            [
                "If alice has any overdue tasks, book a 30 minute meeting with them called 'Catch up on overdue tasks' at the earliest time I'm free tomorrow",
                "['calendar.create_event.func(event_name=\"Catch up on overdue tasks\", participant_email=\"alice.chen@atlas.com\", event_start=\"2023-12-01 12:00:00\", duration=\"30\")']",
                "Book overdue meeting for {name}",
                "Book overdue meeting for {name}",
                "['project_management', 'calendar']",
            ],
            [
                "Send an email to attendees of the first event on December 1. Title it with the event name and tell them 'Remember to attend this event.'",
                "['email.send_email.func(recipient=\"alice.chen@atlas.com\", subject=\"Weekly Sync\", body=\"Remember to attend this event.\")']",
                "Email first event attendees",
                "Email first event attendees",
                "['calendar', 'email']",
            ],
        ],
    )
    _write_csv(
        "analytics_tasks_and_outcomes.csv",
        task_hdr,
        [
            [
                "Can you make a bar chart of total visits since November 28?",
                "['analytics.create_plot.func(time_min=\"2023-11-28\", time_max=\"2023-11-29\", value_to_plot=\"total_visits\", plot_type=\"bar\")']",
                "Plot {metric}",
                "Plot {metric}",
                "['analytics']",
            ],
        ],
    )
    return raw_dir


def _call(tool: str, **arguments: str) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def _seed_of(raw: Path, needle: str) -> int:
    return next(t.seed for t in load_bundle(raw).tasks if needle in t.query)


def test_workbench_metadata_pin_and_missing_data_misconfigured(tmp_path, monkeypatch):
    bench = wb_set.BENCHMARK
    assert (bench.name, bench.area, bench.kind, bench.metric, bench.licence) == (
        "workbench",
        "Markets and operations",
        "episode",
        "score",
        "MIT",
    )
    assert bench.max_ticks == MAX_TICKS == MAX_ITERATIONS == 20  # agent.py::run_agent_structured(max_iterations=20)
    assert bench.scale.floor == pytest.approx(0.0) and bench.scale.ceiling == pytest.approx(1.0)
    pin = bench.upstream
    assert pin is not None and pin.provenance is ProvenanceClass.UPSTREAM_DERIVED
    assert (pin.repo, pin.commit, pin.reviewed_at) == ("olly-styles/WorkBench", WORKBENCH_COMMIT, WORKBENCH_COMMIT)
    assert pin.scorer_symbol == "src/evals/evaluation.py::is_correct"
    assert "headline accuracy = mean score" in bench.scorer_note
    assert len(wb_set.SOURCES) == len(REQUIRED_RAW_FILES) == 12
    assert {s.file for s in wb_set.SOURCES} == set(REQUIRED_RAW_FILES)
    assert all(s.sha256 and WORKBENCH_COMMIT in s.url for s in wb_set.SOURCES)
    assert bench.check_ready is check_ready

    monkeypatch.setenv("BENCHRUNNER_DATA_DIR", str(tmp_path / "missing_wb"))
    with pytest.raises(Misconfigured, match="workbench"):
        check_ready()
    with pytest.raises(Misconfigured, match="workbench"):
        WorkBenchEnv()


@pytest.mark.slow
def test_workbench_observation_is_upstreams_structured_outputs_interface(tmp_path):
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    obs = WorkBenchEnv(raw_dir=raw).reset(0)
    assert obs.text.startswith(SYSTEM_PROMPT + "\n\n")
    assert obs.open_action and [c.id for c in obs.menu] == ["finish"]
    assert len(obs.tools) == 27 and obs.tools[0].name == "email_send_email"
    assert obs.data["max_iterations"] == 20 and obs.data["iteration"] == 0
    assert not any("outcome" in k or "ground" in k for k in obs.data)


@pytest.mark.slow
def test_workbench_gold_trajectory_parallel_calls_and_sanitised_names(tmp_path):
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    env = WorkBenchEnv(raw_dir=raw)
    env.reset(_seed_of(raw, "Update the status of Morgan Wilson"))
    # One turn may hold several calls; dotted and sanitised names both resolve (agent.py::_sanitize_tool_name).
    turn = json.dumps(
        [
            {"tool": "customer_relationship_manager_search_customers", "arguments": {"customer_name": "Morgan"}},
            {"tool": "customer_relationship_manager.update_customer", "arguments": {"customer_id": "00000001", "field": "status", "new_value": "Qualified"}},
        ]
    )
    obs, out = env.step(turn)
    assert not out.done and obs.data["iteration"] == 1 and obs.data["actions_taken"] == 2
    assert "Customer updated successfully." in obs.text
    obs, out = env.step("finish")
    assert out.done and out.success and out.reward == 1.0
    m = env.metrics()
    assert (m["correct"], m["unwanted_side_effects"], m["exact_match"]) == (1.0, 0.0, 1.0)
    assert m["function_calls"] == [
        'customer_relationship_manager.search_customers.func(customer_name="Morgan")',
        'customer_relationship_manager.update_customer.func(customer_id="00000001", field="status", new_value="Qualified")',
    ]
    with pytest.raises(ValueError):
        env.step("finish")


@pytest.mark.slow
@pytest.mark.parametrize("last_words", ["Done. Morgan Wilson is now Qualified.", "", '{"status": "completed"}', '{"tool": "'])
def test_a_reply_without_tool_calls_is_the_final_answer(tmp_path, last_words):
    """agent.py::run_agent_structured: `if not response["tool_calls"]: return AgentResult(output=response["content"], ...)`."""
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    update = {"customer_id": "00000001", "field": "status", "new_value": "Qualified"}
    replies = [
        ModelCompletion(tool_calls=(ToolCall(id="1", name="customer_relationship_manager_update_customer", arguments=update),)),
        ModelCompletion(text=last_words),
    ]

    class Model:
        model_id = "scripted"

        def complete(self, request):
            return replies.pop(0)

    env = WorkBenchEnv(raw_dir=raw)
    case = Case("c", {"seed": _seed_of(raw, "Update the status of Morgan Wilson")})
    LLMSolver(Model()).solve_episode(case, env, mission="", question="", max_ticks=MAX_TICKS)
    assert not replies
    assert (env.metrics()["correct"], env.metrics()["errored"]) == (1.0, 0.0)


@pytest.mark.slow
def test_the_built_in_solver_gets_twenty_turns_however_many_calls_each_makes(tmp_path):
    """agent.py::run_agent_structured counts model turns, runs every call in one and answers each by its id."""
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    names = ("Morgan", "Nobody", "Morgan", "Nobody", "Morgan")
    requests = []

    class Model:
        model_id = "scripted"

        def complete(self, request):
            requests.append(request)
            search = "customer_relationship_manager_search_customers"
            return ModelCompletion(tool_calls=tuple(ToolCall(id=f"{len(requests)}-{i}", name=search, arguments={"customer_name": n}) for i, n in enumerate(names)))

    env = WorkBenchEnv(raw_dir=raw)
    LLMSolver(Model()).solve_episode(Case("c", {"seed": 0}), env, mission="", question="", max_ticks=MAX_TICKS)
    assert (len(requests), env.metrics()["iterations"], env.metrics()["error"]) == (20, 20.0, AGENT_STOPPED_MESSAGE)
    results = [m for m in requests[1].messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == [f"1-{i}" for i in range(5)]
    assert ["Morgan Wilson" in m["content"] for m in results] == [n == "Morgan" for n in names]


@pytest.mark.slow
def test_workbench_wrong_write_is_incorrect_with_side_effect_and_noop_finish_is_correct(tmp_path):
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    env = WorkBenchEnv(raw_dir=raw)
    env.reset(_seed_of(raw, "Update the status of Morgan Wilson"))
    env.step(_call("customer_relationship_manager.update_customer", customer_id="00000001", field="status", new_value="Lost"))
    _, out = env.step(json.dumps({"final_answer": "Done."}))
    assert out.done and not out.success and out.reward == 0.0
    assert env.metrics()["unwanted_side_effects"] == 1.0

    noop = _seed_of(raw, "Move all of bob's tasks that are in progress")
    res = episode.run_policy(WorkBenchEnv(raw_dir=raw), noop, POLICIES["finish_immediately"], max_ticks=MAX_TICKS)
    assert res["score"] == 1.0 and res["upstream"]["no_actions"] == 1.0


@pytest.mark.slow
def test_workbench_tool_exception_aborts_with_error_and_no_actions(tmp_path):
    """inference.py::_run_single_task: a raising tool sets error=str(e) and drops every recorded step."""
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    env = WorkBenchEnv(raw_dir=raw)
    env.reset(_seed_of(raw, "Update the status of Morgan Wilson"))
    env.step(_call("customer_relationship_manager.update_customer", customer_id="00000001", field="status", new_value="Qualified"))
    _, out = env.step(_call("calendar.search_events", Query="sync"))
    assert out.done and out.reward == 0.0
    m = env.metrics()
    assert m["error"] == "search_events() got an unexpected keyword argument 'Query'"
    assert m["function_calls"] == [] and m["unwanted_side_effects"] == 0.0 and m["no_actions"] == 1.0


@pytest.mark.slow
def test_workbench_unknown_tool_and_positional_input_make_the_replay_fail(tmp_path):
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    gold = {"customer_id": "00000001", "field": "status", "new_value": "Qualified"}
    for bad_turn in (_call("calendar.nonexistent", x="1"), json.dumps({"tool": "company_directory.find_email_address", "arguments": ["alice"]})):
        env = WorkBenchEnv(raw_dir=raw)
        env.reset(_seed_of(raw, "Update the status of Morgan Wilson"))
        obs, _ = env.step(bad_turn)
        if "nonexistent" in bad_turn:
            assert obs.text.startswith("[calendar_nonexistent] Tool 'calendar_nonexistent' not found. Available tools: email.send_email")
        env.step(_call("customer_relationship_manager.update_customer", **gold))
        _, out = env.step("finish")
        assert out.done and out.reward == 0.0, bad_turn  # evaluation replay cannot dispatch the first action
        # Upstream quirk: the state matches the ground truth, but a failed dispatch makes it incorrect, so the change counts.
        assert env.metrics()["unwanted_side_effects"] == 1.0


@pytest.mark.slow
def test_workbench_iteration_limit_is_an_error_but_side_effects_ignore_it(tmp_path):
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    seed = _seed_of(raw, "Update the status of Morgan Wilson")
    for value, side_effect in (("Qualified", 0.0), ("Lost", 1.0)):
        env = WorkBenchEnv(raw_dir=raw)
        env.reset(seed)
        for i in range(MAX_ITERATIONS):
            _, out = env.step(_call("customer_relationship_manager.update_customer", customer_id="00000001", field="status", new_value=value))
            assert out.done is (i == MAX_ITERATIONS - 1)
        m = env.metrics()
        assert m["error"] == AGENT_STOPPED_MESSAGE and m["correct"] == 0.0 and out.reward == 0.0
        # metrics.py: has_side_effects(pred, correct_state) is computed before the error veto.
        assert m["unwanted_side_effects"] == side_effect
        assert len(m["function_calls"]) == MAX_ITERATIONS


@pytest.mark.slow
def test_workbench_time_limit_and_invalid_turns(tmp_path):
    raw = _write_synthetic_workbench_fixture(tmp_path / "raw")
    now = [0.0]
    env = WorkBenchEnv(raw_dir=raw, clock=lambda: now[0])
    env.reset(_seed_of(raw, "Update the status of Morgan Wilson"))
    with pytest.raises(ValueError):
        env.step("Sure, I updated it.")  # not a turn: nothing consumed
    with pytest.raises(ValueError):
        env.step(json.dumps({"arguments": {}}))
    env.step(_call("customer_relationship_manager.update_customer", customer_id="00000001", field="status", new_value="Qualified"))
    now[0] = 601.0
    env.step(_call("company_directory.find_email_address", name="alice"))  # this turn's call started at t=0
    _, out = env.step("finish")  # the next model call would start after 600 s
    m = env.metrics()
    assert out.done and m["error"] == AGENT_STOPPED_MESSAGE and m["correct"] == 0.0 and m["iterations"] == 2.0


@pytest.mark.slow
def test_workbench_real_corpus_ids_splits_and_gold_replay():
    raw = default_raw_dir()
    if not all((raw / fn).is_file() for fn in REQUIRED_RAW_FILES):
        pytest.skip(f"workbench raw data not yet fetched at {raw}")
    bundle = load_bundle(raw)
    assert len(bundle.tasks) == 690
    by_domain = {d: sum(t.domain == d for t in bundle.tasks) for d in ALL_DOMAINS}
    assert by_domain == {
        "customer_relationship_manager": 80,
        "project_management": 80,
        "calendar": 110,
        "email": 90,
        "multi_domain": 210,
        "analytics": 120,
    }
    # Case ids of the original 570 operational tasks are unchanged; analytics follows as wb-570..wb-689.
    assert [bundle.tasks[s].task_id for s in (0, 180, 569)] == [
        "customer_relationship_manager-010",
        "multi_domain-047",
        bundle.tasks[569].task_id,
    ]
    assert {t.domain for t in bundle.tasks[570:]} == {"analytics"}
    dev = {t.template_group for t in bundle.tasks if t.split == "dev"}
    held = {t.template_group for t in bundle.tasks if t.split == "heldout"}
    assert dev.isdisjoint(held)
    assert [t.seed for t in bundle.tasks if t.split == "dev"] == [*range(200), *range(570, 610)]
    # Every ground truth replays cleanly and scores itself correct without side effects (upstream's assert).
    for t in bundle.tasks[::7]:
        gt = bundle.outcomes[t.task_id]
        assert score_prediction(gt, gt, "", raw) == {"correct": True, "unwanted_side_effects": False, "exact_match": True, "no_actions": not gt}
