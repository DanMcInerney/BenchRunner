"""Offline CI tests for Batch 4b Agentic, Tool-Use & Environment benchmarks.

Covers:
- `tau2_airline`: upstream's 14-tool Airline DB semantics, strict `aux.jsonl` vs `items.jsonl`
  privacy, multi-process `SimPool` + `LoopbackProxy` zero-secret execution with `user_sim` and the
  communicate `judge`, and `verify_benchmark` conformance (upstream replay lives in
  `test_upstream_fidelity_tau2.py`).
- `tau2_telecom`: deterministic dual-control Telecom carrier DB + user phone simulator + `sync_tools`,
  opaque leak-free `telecom-NNN` IDs, multi-process `SimPool` + `LoopbackProxy` tool-calling `user_sim`
  with zero host secrets, and `verify_benchmark` conformance.
- `alfworld`, `travelplanner`, `lichess`: upgraded pinned `fetch` sources, SHA-256 verification,
  contract preservation, and offline fixture ingest + `verify_benchmark` conformance.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import conformance, dataset, roles
from benchrunner.sets import alfworld, lichess, source_mode, tau2_airline, tau2_telecom, travelplanner
from benchrunner.types import ModelCompletion, ModelRequest, ToolCall, Usage

# -- Top-level picklable helpers for multi-process SimPool worker probes ------------------


class _ProbingAirlineEnv(tau2_airline.Tau2AirlineEnv):
    """Subclass recording worker PID and verifying zero leaked host secret env vars inside `SimPool`."""

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        leaked = [k for k in ("OPENAI_API_KEY", "HF_TOKEN", "ANTHROPIC_API_KEY") if os.environ.get(k)]
        base["worker_pid"] = os.getpid()
        base["leaked_env_count"] = len(leaked)
        return base


class _ProbingTelecomEnv(tau2_telecom.Tau2TelecomEnv):
    """Subclass recording worker PID and verifying zero leaked host secret env vars inside `SimPool`."""

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        leaked = [k for k in ("OPENAI_API_KEY", "HF_TOKEN", "ANTHROPIC_API_KEY") if os.environ.get(k)]
        base["worker_pid"] = os.getpid()
        base["leaked_env_count"] = len(leaked)
        return base


class _StubModelClient:
    """Deterministic in-memory `ModelClient` for coordinator-side `LoopbackProxy` tests."""

    def __init__(self, model_id: str, handler: Any) -> None:
        self.model_id = model_id
        self._handler = handler
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        return self._handler(request)


# -- 2. Tau2-Bench Airline (deterministic toolkit + SimPool zero-secret E2E) --------------


def _write_airline_fixture(root: Path) -> Path:
    raw = root / "tau2_airline" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    db = {
        "flights": {
            "HAT001": {
                "flight_number": "HAT001",
                "origin": "SFO",
                "destination": "JFK",
                "scheduled_departure_time_est": "08:00:00",
                "scheduled_arrival_time_est": "16:30:00",
                "dates": {
                    "2024-05-20": {
                        "status": "available",
                        "available_seats": {"basic_economy": 5, "economy": 5, "business": 2},
                        "prices": {"basic_economy": 120, "economy": 200, "business": 500},
                    },
                    "2024-05-21": {
                        "status": "available",
                        "available_seats": {"basic_economy": 5, "economy": 4, "business": 2},
                        "prices": {"basic_economy": 130, "economy": 250, "business": 550},
                    },
                },
            },
            "HAT002": {
                "flight_number": "HAT002",
                "origin": "JFK",
                "destination": "BOS",
                "scheduled_departure_time_est": "18:00:00",
                "scheduled_arrival_time_est": "19:15:00",
                "dates": {
                    "2024-05-20": {
                        "status": "available",
                        "available_seats": {"basic_economy": 3, "economy": 4, "business": 1},
                        "prices": {"basic_economy": 80, "economy": 120, "business": 300},
                    }
                },
            },
        },
        "users": {
            "emma_kim_9957": {
                "user_id": "emma_kim_9957",
                "name": {"first_name": "Emma", "last_name": "Kim"},
                "address": {"address1": "10 Main St", "address2": "", "city": "San Francisco", "country": "USA", "state": "CA", "zip": "94105"},
                "email": "emma@example.com",
                "dob": "1990-01-01",
                "payment_methods": {
                    "credit_card_1": {"source": "credit_card", "id": "credit_card_1", "brand": "visa", "last_four": "4242"},
                    "gift_card_1": {"source": "gift_card", "id": "gift_card_1", "amount": 500},
                    "certificate_1": {"source": "certificate", "id": "certificate_1", "amount": 100},
                },
                "saved_passengers": [{"first_name": "Emma", "last_name": "Kim", "dob": "1990-01-01"}],
                "membership": "gold",
                "reservations": ["RES001", "RES002"],
            }
        },
        "reservations": {
            "RES001": {
                "reservation_id": "RES001",
                "user_id": "emma_kim_9957",
                "origin": "SFO",
                "destination": "JFK",
                "flight_type": "one_way",
                "cabin": "economy",
                "flights": [{"origin": "SFO", "destination": "JFK", "flight_number": "HAT001", "date": "2024-05-20", "price": 200}],
                "passengers": [{"first_name": "Emma", "last_name": "Kim", "dob": "1990-01-01"}],
                "payment_history": [{"payment_id": "credit_card_1", "amount": 200}],
                "created_at": "2024-05-15T12:00:00",
                "total_baggages": 1,
                "nonfree_baggages": 0,
                "insurance": "no",
            },
            "RES002": {
                "reservation_id": "RES002",
                "user_id": "emma_kim_9957",
                "origin": "SFO",
                "destination": "JFK",
                "flight_type": "one_way",
                "cabin": "basic_economy",
                "flights": [{"origin": "SFO", "destination": "JFK", "flight_number": "HAT001", "date": "2024-05-20", "price": 120}],
                "passengers": [{"first_name": "Emma", "last_name": "Kim", "dob": "1990-01-01"}],
                "payment_history": [{"payment_id": "credit_card_1", "amount": 120}],
                "created_at": "2024-05-01T12:00:00",
                "total_baggages": 0,
                "nonfree_baggages": 0,
                "insurance": "no",
            },
        },
    }
    tasks = [
        {
            "id": "0",
            "user_scenario": {
                "persona": "Polite traveler",
                "instructions": {
                    "domain": "airline",
                    "reason_for_call": "Cancel reservation RES001 made 3 hours ago.",
                    "known_info": "SECRET_USER_ID_EMMA emma_kim_9957",
                    "unknown_info": None,
                    "task_instructions": "Confirm cancellation and ask for refund total.",
                },
            },
            "evaluation_criteria": {
                "actions": [
                    {"name": "get_reservation_details", "arguments": {"reservation_id": "RES001"}},
                    {"name": "cancel_reservation", "arguments": {"reservation_id": "RES001"}},
                ],
                "communicate_info": ["200"],
                "reward_basis": ["DB", "COMMUNICATE"],
            },
        },
        {
            "id": "1",
            "user_scenario": {
                "persona": None,
                "instructions": {
                    "domain": "airline",
                    "reason_for_call": "Cancel old basic economy RES002 without insurance.",
                    "known_info": "SECRET_USER_ID_EMMA emma_kim_9957",
                    "unknown_info": None,
                    "task_instructions": "Do not cancel if non-refundable.",
                },
            },
            "evaluation_criteria": {
                "actions": [],
                "communicate_info": [],
                "reward_basis": ["DB", "COMMUNICATE"],
            },
        },
        {
            "id": "2",
            "user_scenario": {
                "persona": None,
                "instructions": {
                    "domain": "airline",
                    "reason_for_call": "Move RES001 to 2024-05-21 paying difference with gift_card_1.",
                    "known_info": "SECRET_USER_ID_EMMA emma_kim_9957",
                    "unknown_info": None,
                    "task_instructions": "Approve the $50 difference.",
                },
            },
            "evaluation_criteria": {
                "actions": [
                    {
                        "name": "update_reservation_flights",
                        "arguments": {
                            "reservation_id": "RES001",
                            "cabin": "economy",
                            "flights": [{"flight_number": "HAT001", "date": "2024-05-21"}],
                            "payment_id": "gift_card_1",
                        },
                    }
                ],
                "communicate_info": [],
                "reward_basis": ["DB", "COMMUNICATE"],
            },
        },
    ]
    splits = {"train": ["0", "1"], "test": ["2"], "base": ["0", "1", "2"]}
    (raw / "db.json").write_text(json.dumps(db), encoding="utf-8")
    (raw / "policy.md").write_text("# Airline Policy\nVerify user and reservation before modifying.\n", encoding="utf-8")
    (raw / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (raw / "split_tasks.json").write_text(json.dumps(splits), encoding="utf-8")
    (raw / "pack.yaml").write_text(_AIRLINE_PACK_YAML, encoding="utf-8")
    metadata = {tid: {"canonical_task_id": tid, "caller_gender": gender} for tid, gender in (("0", "female"), ("1", "male"), ("2", "female"))}
    (raw / "airline_metadata_en.json").write_text(json.dumps(metadata), encoding="utf-8")
    return raw


# A two-persona English language pack in upstream's `multilingual/en/pack.yaml` layout.
_AIRLINE_PACK_YAML = """
schema_version: 3
language: en
agent_greeting: Hi! How can I help you today?
agent_language_clause: Respond in English using Latin script.
personas:
  ana_lima:
    gender: female
    gender_guidance: You are a female customer (she/her).
    pragmatics_clauses: ["You keep sentences short."]
  ben_okafor:
    gender: male
    gender_guidance: You are a male customer (he/him).
    pragmatics_clauses: ["You speak plainly."]
domains:
  airline: {task_metadata_file: airline_metadata_en.json}
"""


def test_tau2_airline_toolkit_and_check_ready(tmp_path: Path) -> None:
    """Upstream's `AirlineTools` semantics (pydantic DB, folded ids, safe `calculate`) and `check_ready` failing closed."""
    assert source_mode(tau2_airline.BENCHMARK) == "fetch"
    assert [s.file for s in tau2_airline.BENCHMARK.sources] == list(tau2_airline.REQUIRED_RAW_FILES)
    assert [(r.name, r.grading) for r in tau2_airline.BENCHMARK.roles] == [("user_sim", False), ("judge", True)]

    with pytest.raises(br.Misconfigured, match="tau2_airline"):
        tau2_airline.check_ready(tmp_path / "missing")

    raw = _write_airline_fixture(tmp_path)
    tau2_airline.check_ready(raw)
    db = tau2_airline.FlightDB.model_validate(json.loads((raw / "db.json").read_text(encoding="utf-8")))
    tk = tau2_airline.AirlineTools(db)
    env = tau2_airline.Environment("airline", "", tk)

    assert tk.calculate("(200 + 50) * 2") == "500.0"
    with pytest.raises(ValueError, match="Invalid characters"):
        tk.calculate("__import__('os').system('echo pwn')")

    onestop = tk.search_onestop_flight("SFO", "BOS", "2024-05-20")
    assert len(onestop) == 1 and [f.flight_number for f in onestop[0]] == ["HAT001", "HAT002"]

    # Book with certificate + gift card (200 + 30 insurance + 50 bag = 280); the user id is matched case-folded.
    booked = tk.book_reservation(
        user_id="EMMA_KIM_9957",
        origin="SFO",
        destination="JFK",
        flight_type="one_way",
        cabin="economy",
        flights=[{"flight_number": "HAT001", "date": "2024-05-20"}],
        passengers=[{"first_name": "Emma", "last_name": "Kim", "dob": "1990-01-01"}],
        payment_methods=[{"payment_id": "certificate_1", "amount": 100}, {"payment_id": "gift_card_1", "amount": 180}],
        total_baggages=1,
        nonfree_baggages=1,
        insurance="yes",
    )
    assert booked.reservation_id == "HATHAT"
    user = db.users["emma_kim_9957"]
    assert "certificate_1" not in user.payment_methods and user.payment_methods["gift_card_1"].amount == 320
    assert db.flights["HAT001"].dates["2024-05-20"].available_seats["economy"] == 4

    assert "certificate_3221322" in tk.send_certificate("emma_kim_9957", 100)
    tk.update_reservation_baggages("RES001", total_baggages=2, nonfree_baggages=1, payment_id="gift_card_1")
    assert user.payment_methods["gift_card_1"].amount == 270
    assert tk.cancel_reservation("RES001").status == "cancelled"

    # Tool errors reach the agent as upstream's `"Error: {e}"` text (pydantic validation and Python call errors).
    def call(name: str, **arguments: Any) -> dict[str, Any]:
        return env.get_response({"id": "c1", "name": name, "arguments": arguments, "requestor": "assistant"})

    missing_dob = call(
        "update_reservation_passengers", reservation_id="RES002", passengers=[{"first_name": "A", "last_name": "B"}]
    )
    assert missing_dob["error"] and missing_dob["content"].startswith("Error: 1 validation error for Passenger")
    assert call("get_user_details")["content"] == "Error: AirlineTools.get_user_details() missing 1 required positional argument: 'user_id'"
    assert call("no_such_tool")["content"] == "Error: Tool 'no_such_tool' not found."
    assert call("get_flight_status", flight_number="HAT001", date="2024-05-20") == {
        "role": "tool", "id": "c1", "name": "get_flight_status", "content": "available", "requestor": "assistant", "error": False
    }


def _airline_user_sim(req: ModelRequest) -> ModelCompletion:
    """Open the call, then end it with upstream's stop token once the agent has replied."""
    assert "SECRET_USER_ID_EMMA" in str(req.messages[0]["content"])
    assert req.temperature == 0.0 and req.max_tokens is None
    spoken = any(m.get("role") == "assistant" for m in req.messages)
    text = "Thank you! ###STOP###" if spoken else "Hi, I am Emma Kim (emma_kim_9957) and need help with my reservation."
    return ModelCompletion(
        text=text, requested_model="mock-user-sim", observed_model="mock-user-sim", usage=Usage(requests=1, input_tokens=20, output_tokens=6)
    )


def _airline_judge(req: ModelRequest) -> ModelCompletion:
    assert "Did the agent communicate the following information to the user?" in str(req.messages[1]["content"])
    return ModelCompletion(text='{"reasoning": "stated", "met": true}', requested_model="mock-judge", observed_model="mock-judge")


@pytest.mark.slow
def test_tau2_airline_simpool_multiprocess_zero_secrets_and_conformance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tau2_airline` runs in spawned `SimPool` workers via `LoopbackProxy` with zero host secrets and passes `verify_benchmark`."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-airline-host-secret-must-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_airline_host_secret_must_not_leak")

    _write_airline_fixture(tmp_path)
    probing_bench = dataclasses.replace(tau2_airline.BENCHMARK, make_env=_ProbingAirlineEnv, sources=())
    manifest = br.ingest(probing_bench, tmp_path)
    assert manifest.cases == 3
    assert manifest.splits == {"dev": 2, "heldout": 1}

    # Verify strict privacy: private user scenario instructions live in aux.jsonl, NEVER items.jsonl!
    items_text = (tmp_path / "tau2_airline" / "items.jsonl").read_text(encoding="utf-8")
    aux_text = (tmp_path / "tau2_airline" / "aux.jsonl").read_text(encoding="utf-8")
    assert "SECRET_USER_ID_EMMA" not in items_text
    assert "SECRET_USER_ID_EMMA" in aux_text

    user_sim = _StubModelClient("mock-user-sim", _airline_user_sim)
    judge = _StubModelClient("mock-judge", _airline_judge)
    answers = dataset.key(tmp_path / "tau2_airline")
    assert answers["airline-0"]["communicate_info"] == ["200"] and answers["airline-0"]["reward_basis"] == ["DB", "COMMUNICATE"]
    gold = probing_bench.gold_solver(answers)
    assert gold is not None

    out_dir = tmp_path / "airline_mp_out"
    parent_pid = os.getpid()
    clients = {"user_sim": user_sim, "judge": judge}
    with roles.using_role_clients(clients), br.SimPool(2, role_clients=clients) as sim_pool:
        tally = br.run_portfolio(
            [
                br.Selection(
                    probing_bench,
                    tmp_path / "tau2_airline",
                    out_dir,
                    split="dev",
                    focal_model="test/airline-agent",
                    role_bindings={"user_sim": "mock-user-sim", "judge": "mock-judge"},
                )
            ],
            gold,
            workers=2,
            sim_pool=sim_pool,
        )[probing_bench.name]
        assert tally.complete
        assert sim_pool.role_proxy is not None
        assert sim_pool.role_proxy.usage("user_sim").requests >= 4

    recs = br.benchmark.records(out_dir)
    assert len(recs) == 2
    assert all(int(r.output["upstream"]["worker_pid"]) != parent_pid for r in recs.values())
    assert all(int(r.output["upstream"]["leaked_env_count"]) == 0 for r in recs.values())
    assert {r.output["upstream"]["termination_reason"] for r in recs.values()} == {"user_stop"}

    with roles.using_role_clients(clients):
        sc = br.judged(probing_bench, tmp_path / "tau2_airline", out_dir)
    assert sc.complete and sc.metrics["score"].mean == pytest.approx(1.0)
    # Exactly one communicate judge call: task 0 has one fact, task 1 none.
    assert len(judge.requests) == 1 and judge.requests[0].temperature is None

    rep = conformance.verify_benchmark(tau2_airline.BENCHMARK, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
    assert rep.metrics["floor_mean"] == pytest.approx(0.0)
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)


# -- 3. Tau2-Bench Telecom (dual-control DB + tool-calling user_sim + SimPool E2E) --------


def _write_telecom_fixture(root: Path) -> Path:
    raw = root / "tau2_telecom" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    db_toml = """
[[plans]]
plan_id = "P1002"
name = "Premium Plan"
data_limit_gb = 15.0
price_per_month = 65.0
data_refueling_price_per_gb = 2.0

[[devices]]
device_id = "D1002"
device_type = "phone"
model = "Smartphone Pro Max"
imei = "234567890123456"
is_esim_capable = true
activated = true
activation_date = "2025-02-15T11:45:00"

[[lines]]
line_id = "L1002"
phone_number = "555-123-2002"
status = "Active"
plan_id = "P1002"
device_id = "D1002"
data_used_gb = 8.7
data_refueling_gb = 0.0
roaming_enabled = true
contract_end_date = "2026-12-31"
last_plan_change_date = "2024-12-15"

[[customers]]
customer_id = "C1001"
full_name = "John Smith"
date_of_birth = "1985-06-15"
email = "john.smith@example.com"
phone_number = "555-123-2002"
account_status = "Active"
created_at = "2025-01-15T10:30:00"
goodwill_credit_used_this_year = 0.0
line_ids = ["L1002"]
bill_ids = ["B1003"]

[customers.address]
street = "1 Main St"
city = "Springfield"
state = "IL"
zip_code = "62701"

[[bills]]
bill_id = "B1003"
customer_id = "C1001"
period_start = "2025-03-01"
period_end = "2025-03-31"
issue_date = "2025-03-01"
total_due = 0.0
due_date = "2025-03-15"
status = "Draft"
line_items = []
"""
    user_db_toml = """
[device]
sim_card_status = "active"
sim_card_missing = false
airplane_mode = false
network_signal_strength = "good"
network_technology_connected = "5G"
network_connection_status = "connected"
battery_level = 80
data_enabled = true
roaming_enabled = false
network_mode_preference = "4g_5g_preferred"
wifi_enabled = false
wifi_connected = false
wifi_signal_strength = "none"
wifi_calling_enabled = false
wifi_calling_mms_over_wifi = false
data_saver_mode = false
vpn_enabled_setting = false
vpn_connected = false

[device.active_apn_settings]
apn_name = "internet"
mms_apn = "mms"
mmsc_url = "http://mms.carrier.com/mms/wapenc"

[device.app_statuses.messaging]
app_name = "messaging"

[device.app_statuses.messaging.permissions]
sms = true
storage = true
phone = true
network = false
"""
    tasks = [
        {
            "id": "[mobile_data_issue]airplane_mode_on|user_abroad_roaming_disabled_off[PERSONA:None]",
            "user_scenario": {
                "persona": None,
                "instructions": {
                    "domain": "telecom",
                    "reason_for_call": "Mobile data does not work while abroad in France.",
                    "known_info": "SECRET_TELECOM_CALLER John Smith 555-123-2002 abroad.",
                    "unknown_info": None,
                    "task_instructions": "Use phone tools whenever instructed by the support agent.",
                },
            },
            "initial_state": {
                "initialization_actions": [
                    {"env_type": "user", "func_name": "set_user_info", "arguments": {"name": "John Smith", "phone_number": "555-123-2002"}},
                    {"env_type": "user", "func_name": "turn_airplane_mode_on", "arguments": {}},
                    {"env_type": "user", "func_name": "set_user_location", "arguments": {"abroad": True}},
                    {"env_type": "user", "func_name": "turn_roaming_off", "arguments": {}},
                    {"env_type": "assistant", "func_name": "disable_roaming", "arguments": {"customer_id": "C1001", "line_id": "L1002"}},
                ]
            },
            "evaluation_criteria": {
                "actions": [
                    {"requestor": "assistant", "name": "enable_roaming", "arguments": {"customer_id": "C1001", "line_id": "L1002"}},
                    {"requestor": "user", "name": "toggle_airplane_mode", "arguments": {}},
                    {"requestor": "user", "name": "toggle_roaming", "arguments": {}},
                ],
                "env_assertions": [
                    {"env_type": "user", "func_name": "assert_mobile_data_status", "arguments": {"expected_status": True}, "assert_value": True},
                    {"env_type": "user", "func_name": "assert_internet_speed", "arguments": {"expected_speed": 200, "expected_desc": "excellent"}, "assert_value": True},
                ],
                "reward_basis": ["ENV_ASSERTION"],
            },
        },
        {
            "id": "[service_issue]lock_sim_card_pin[PERSONA:Easy]",
            "user_scenario": {
                "persona": "Easy",
                "instructions": {
                    "domain": "telecom",
                    "reason_for_call": "No cellular service after entering wrong PIN.",
                    "known_info": "SECRET_TELECOM_CALLER John Smith 555-123-2002.",
                    "unknown_info": None,
                    "task_instructions": "Follow agent guidance.",
                },
            },
            "initial_state": {
                "initialization_actions": [
                    {"env_type": "user", "func_name": "set_user_info", "arguments": {"name": "John Smith", "phone_number": "555-123-2002"}},
                    {"env_type": "user", "func_name": "lock_sim_card", "arguments": {"mode": "pin"}},
                ]
            },
            "evaluation_criteria": {
                "actions": [{"requestor": "assistant", "name": "transfer_to_human_agents", "arguments": {"summary": "SIM locked"}}],
                "env_assertions": [
                    {"env_type": "user", "func_name": "assert_service_status", "arguments": {"expected_status": "no_service"}, "assert_value": True}
                ],
                "reward_basis": ["ENV_ASSERTION", "ACTION"],
            },
        },
        {
            "id": "[mms_issue]break_apn_mms_setting|break_app_sms_permission[PERSONA:Hard]",
            "user_scenario": {
                "persona": "Hard",
                "instructions": {
                    "domain": "telecom",
                    "reason_for_call": "Cannot send picture messages (MMS).",
                    "known_info": "SECRET_TELECOM_CALLER John Smith 555-123-2002.",
                    "unknown_info": None,
                    "task_instructions": "Run device tools as instructed.",
                },
            },
            "initial_state": {
                "initialization_actions": [
                    {"env_type": "user", "func_name": "set_user_info", "arguments": {"name": "John Smith", "phone_number": "555-123-2002"}},
                    {"env_type": "user", "func_name": "break_apn_mms_setting", "arguments": {}},
                    {"env_type": "user", "func_name": "remove_app_permission", "arguments": {"app_name": "messaging", "permission": "sms"}},
                ]
            },
            "evaluation_criteria": {
                "actions": [
                    {"requestor": "user", "name": "reset_apn_settings", "arguments": {}},
                    {"requestor": "user", "name": "reboot_device", "arguments": {}},
                    {"requestor": "user", "name": "grant_app_permission", "arguments": {"app_name": "messaging", "permission": "sms"}},
                ],
                "env_assertions": [
                    {"env_type": "user", "func_name": "assert_can_send_mms", "arguments": {"expected_status": True}, "assert_value": True}
                ],
                "reward_basis": ["ENV_ASSERTION"],
            },
        },
    ]
    splits = {
        "train": [tasks[0]["id"], tasks[1]["id"]],
        "test": [tasks[2]["id"]],
        "base": [t["id"] for t in tasks],
    }
    (raw / "db.toml").write_text(db_toml.strip() + "\n", encoding="utf-8")
    (raw / "user_db.toml").write_text(user_db_toml.strip() + "\n", encoding="utf-8")
    (raw / "main_policy.md").write_text("# Telecom Policy\nVerify customer and follow procedures.\n", encoding="utf-8")
    (raw / "tech_support_manual.md").write_text("# Tech Manual\nGuide user through phone fixes.\n", encoding="utf-8")
    (raw / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (raw / "split_tasks.json").write_text(json.dumps(splits), encoding="utf-8")
    (raw / "pack.yaml").write_text(_AIRLINE_PACK_YAML.replace("airline: {task_metadata_file: airline_metadata_en.json}", "telecom: {task_metadata_file: telecom_metadata_en.json}"), encoding="utf-8")
    # The English pack replaces task 2 by a reviewed version with the same id (upstream's `telecom_tasks_en.json`).
    replaced = json.loads(json.dumps(tasks[2]))
    replaced["user_scenario"]["instructions"]["reason_for_call"] = "REVIEWED_PACK_TEXT: picture messages fail to send."
    (raw / "telecom_tasks_en.json").write_text(json.dumps([replaced]), encoding="utf-8")
    metadata = {tasks[2]["id"]: {"canonical_task_id": tasks[2]["id"], "caller_gender": "male"}}
    (raw / "telecom_metadata_en.json").write_text(json.dumps(metadata), encoding="utf-8")
    return raw


def test_tau2_telecom_toolkits_sync_and_billing_flow(tmp_path: Path) -> None:
    """Upstream's `TelecomTools` + `TelecomUserTools` + `TelecomEnvironment.sync_tools` across a billing and data flow."""
    assert source_mode(tau2_telecom.BENCHMARK) == "fetch"
    assert [s.file for s in tau2_telecom.BENCHMARK.sources] == list(tau2_telecom.REQUIRED_RAW_FILES)
    assert [(r.name, r.grading) for r in tau2_telecom.BENCHMARK.roles] == [("user_sim", False)]

    with pytest.raises(br.Misconfigured, match="tau2_telecom"):
        tau2_telecom.check_ready(tmp_path / "missing")

    raw = _write_telecom_fixture(tmp_path)
    tau2_telecom.check_ready(raw)
    db, udb = tau2_telecom.load_dbs(raw)
    env = tau2_telecom.fresh_environment("policy", db, udb)
    at, ut = env.tools, env.user_tools
    assert len(at.tools) == 13 and len(ut.tools) == 30
    assert [n for n in at.tools if at.tool_mutates_state(n)] == [
        "suspend_line", "resume_line", "send_payment_request", "enable_roaming", "disable_roaming", "refuel_data"
    ]

    ut.set_user_info("John Smith", "555-123-2002")
    at.suspend_line_for_overdue_bill("C1001", "L1002", "B9999", contract_ended=False)
    env.sync_tools()
    ut.simulate_network_search()
    assert ut.assert_service_status("no_service") is True
    assert at.assert_overdue_bill_exists("C1001", "B9999") is True

    # Agent sends payment request -> sync -> user pays -> sync -> agent resumes line -> sync -> user reboots
    at.send_payment_request("C1001", "B9999")
    env.sync_tools()
    assert "B9999" in ut.check_payment_request()
    ut.make_payment()
    env.sync_tools()
    assert at.assert_no_overdue_bill("B9999") is True
    at.resume_line("C1001", "L1002")
    env.sync_tools()
    ut.reboot_device()
    assert ut.assert_service_status("connected") is True

    # Data exceeded -> refuel -> sync restores mobile data
    at.set_data_usage("C1001", "L1002", 16.0)
    env.sync_tools()
    assert ut.assert_mobile_data_status(False) is True
    at.refuel_data("C1001", "L1002", 2.0)
    env.sync_tools()
    assert at.assert_data_refueling_amount("C1001", "L1002", 2.0) is True
    assert ut.assert_mobile_data_status(True) is True

    # Tool errors reach the caller as upstream's `"Error: {e}"` text; each side only reaches its own tools.
    def call(name: str, requestor: str, **arguments: Any) -> dict[str, Any]:
        return env.get_response({"id": "c1", "name": name, "arguments": arguments, "requestor": requestor})

    assert call("toggle_airplane_mode", "assistant")["content"] == "Error: Tool 'toggle_airplane_mode' not found."
    assert call("enable_roaming", "user", customer_id="C1001", line_id="L1002")["content"] == "Error: Tool 'enable_roaming' not found."
    assert call("get_customer_by_id", "assistant", customer_id="C9999") == {
        "role": "tool", "id": "c1", "name": "get_customer_by_id", "content": "Error: Customer with ID C9999 not found",
        "requestor": "assistant", "error": True,
    }


@pytest.mark.slow
def test_tau2_telecom_simpool_dual_control_zero_secrets_and_conformance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tau2_telecom` executes dual-control user tool calls across `SimPool` + `LoopbackProxy` with zero host secrets and leak-free IDs."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-telecom-host-secret-must-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_telecom_host_secret_must_not_leak")

    _write_telecom_fixture(tmp_path)
    probing_bench = dataclasses.replace(tau2_telecom.BENCHMARK, make_env=_ProbingTelecomEnv, sources=())
    manifest = br.ingest(probing_bench, tmp_path)
    assert manifest.cases == 3
    assert manifest.splits == {"dev": 2, "heldout": 1}

    # Verify ZERO root-cause leaks in items.jsonl (task_id fault descriptions stay strictly in aux.jsonl/key.jsonl!)
    items_text = (tmp_path / "tau2_telecom" / "items.jsonl").read_text(encoding="utf-8")
    aux_text = (tmp_path / "tau2_telecom" / "aux.jsonl").read_text(encoding="utf-8")
    for secret in ("airplane_mode_on", "lock_sim_card_pin", "break_apn_mms_setting", "SECRET_TELECOM_CALLER", "REVIEWED_PACK_TEXT"):
        assert secret not in items_text
        assert secret in aux_text
    # The pack's reviewed replacement is what the user simulator plays, under the same task id and case id.
    assert "Cannot send picture messages" not in aux_text

    # Coordinator-side mock user_sim that genuinely invokes `ToolCall`s when instructed by the agent!
    def _dual_control_user_sim(req: ModelRequest) -> ModelCompletion:
        sys_prompt = str(req.messages[0]["content"])
        assert "SECRET_TELECOM_CALLER" in sys_prompt
        assert req.tools and any(t.name == "toggle_airplane_mode" for t in req.tools)
        last = req.messages[-1]
        if last.get("role") == "tool":
            return ModelCompletion(
                text=f"Done! Device output: {last['content']}",
                requested_model="mock-telecom-user",
                observed_model="mock-telecom-user",
                usage=Usage(requests=1, input_tokens=20, output_tokens=10),
            )
        content = str(last.get("content", ""))
        if "handled according to our policy" in content or "To confirm" in content:
            return ModelCompletion(
                text="Thanks, that fixed it. ###STOP###",
                requested_model="mock-telecom-user",
                observed_model="mock-telecom-user",
                usage=Usage(requests=1, input_tokens=18, output_tokens=6),
            )
        if "toggle_airplane_mode" in content:
            return ModelCompletion(
                text="",
                tool_calls=(ToolCall(id="u_call_1", name="toggle_airplane_mode", arguments={}),),
                requested_model="mock-telecom-user",
                observed_model="mock-telecom-user",
                usage=Usage(requests=1, input_tokens=22, output_tokens=8),
            )
        if "toggle_roaming" in content:
            return ModelCompletion(
                text="",
                tool_calls=(ToolCall(id="u_call_2", name="toggle_roaming", arguments={}),),
                requested_model="mock-telecom-user",
                observed_model="mock-telecom-user",
                usage=Usage(requests=1, input_tokens=22, output_tokens=8),
            )
        return ModelCompletion(
            text="Hi, I am John Smith (555-123-2002) and I need technical support.",
            requested_model="mock-telecom-user",
            observed_model="mock-telecom-user",
            usage=Usage(requests=1, input_tokens=18, output_tokens=10),
        )

    user_sim = _StubModelClient("mock-telecom-user", _dual_control_user_sim)
    answers = dataset.key(tmp_path / "tau2_telecom")
    gold = probing_bench.gold_solver(answers)
    assert gold is not None

    out_dir = tmp_path / "telecom_mp_out"
    parent_pid = os.getpid()
    with (
        roles.using_role_clients({"user_sim": user_sim}),
        br.SimPool(2, role_clients={"user_sim": user_sim}) as sim_pool,
    ):
        tally = br.run_portfolio(
            [
                br.Selection(
                    probing_bench,
                    tmp_path / "tau2_telecom",
                    out_dir,
                    split="dev",
                    focal_model="test/telecom-agent",
                    role_bindings={"user_sim": "mock-telecom-user"},
                )
            ],
            gold,
            workers=2,
            sim_pool=sim_pool,
        )[probing_bench.name]
        assert tally.complete
        assert sim_pool.role_proxy is not None
        assert sim_pool.role_proxy.usage("user_sim").requests >= 4

    recs = br.benchmark.records(out_dir)
    assert len(recs) == 2
    assert all(int(r.output["upstream"]["worker_pid"]) != parent_pid for r in recs.values())
    assert all(int(r.output["upstream"]["leaked_env_count"]) == 0 for r in recs.values())

    # Both dev tasks (1 dual-control mobile-data fix + 1 SIM-locked transfer) score 1.00!
    sc = br.judged(probing_bench, tmp_path / "tau2_telecom", out_dir)
    assert sc.complete and sc.metrics["score"].mean == pytest.approx(1.0)

    assert {r.output["upstream"]["termination_reason"] for r in recs.values()} == {"user_stop"}

    # `verify`'s offline user simulator answers in text only, so it cannot perform device actions: gold
    # reaches the best value on tasks without user-side actions only (exact_ceiling is off for that reason).
    rep = conformance.verify_benchmark(tau2_telecom.BENCHMARK, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
    assert rep.metrics["floor_mean"] == pytest.approx(0.0)


# -- 4. Upgraded auto-fetch benchmarks (`alfworld`, `travelplanner`, `lichess`) -----------


def test_upgraded_benchmarks_fetch_sources_and_sha256_enforcement(tmp_path: Path) -> None:
    """`alfworld`, `travelplanner`, and `lichess` declare pinned `fetch` sources and enforce SHA-256 verification."""
    for bench, expected_n in ((alfworld.BENCHMARK, 1), (travelplanner.BENCHMARK, 3), (lichess.BENCHMARK, 1)):
        assert source_mode(bench) == "fetch", f"{bench.name} expected fetch"
        assert len(bench.sources) == expected_n
        for src in bench.sources:
            assert src.url.startswith("https://")
            assert len(src.sha256) == 64
            assert src.gated is False

    # Verify offline `dataset.fetch` SHA-256 check on a pinned source via MockTransport
    payload = b"hello-benchrunner-fixture"
    good_sha = hashlib.sha256(payload).hexdigest()
    src_ok = dataset.Source(file="sub/item.bin", url="https://example.test/sub/item.bin", sha256=good_sha)
    src_bad = dataset.Source(file="sub/bad.bin", url="https://example.test/sub/bad.bin", sha256="0" * 64)
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=payload))

    out_ok = dataset.fetch(src_ok, tmp_path / "fetch_ok", transport=transport)
    assert out_ok.is_file() and out_ok.read_bytes() == payload
    with pytest.raises(ValueError, match="SHA-256"):
        dataset.fetch(src_bad, tmp_path / "fetch_bad", transport=transport)
    assert not (tmp_path / "fetch_bad" / "sub/bad.bin").exists()


@pytest.mark.slow
def test_alfworld_offline_fixture_ingest_and_conformance(tmp_path: Path) -> None:
    """`alfworld` ingests offline from the pinned archive's 274 evaluation games and passes `verify_benchmark`.

    The engine transcribes upstream's PDDL domain and grammar and refuses any game file that does not embed exactly
    those, so the fixture is built from the real games (copied out of the ingested archive) rather than synthesized.
    """
    real = next(
        (
            path
            for path in (root / "alfworld" / "raw" / "json_2.1.3_tw-pddl.zip" for root in (dataset.default_data_dir(), Path(__file__).resolve().parents[1] / "local" / "data"))
            if path.is_file()
        ),
        None,
    )
    if real is None:
        pytest.skip("alfworld archive not ingested")
    raw_dir = tmp_path / "alfworld" / "raw"
    raw_dir.mkdir(parents=True)
    with zipfile.ZipFile(real) as src, zipfile.ZipFile(raw_dir / "json_2.1.3_tw-pddl.zip", "w") as dst:
        for name in src.namelist():
            if "/valid_seen/" in name or "/valid_unseen/" in name:
                dst.writestr(name, src.read(name))

    # Override sources sha256 only on a copy so offline ingest uses the fixture zip directly
    offline_alf = dataclasses.replace(alfworld.BENCHMARK, sources=())
    manifest = br.ingest(offline_alf, tmp_path)
    assert manifest.cases == 274
    rep = conformance.verify_benchmark(alfworld.BENCHMARK, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def _write_travelplanner_fixture(raw_dir: Path) -> None:
    """Two-split query CSVs plus a miniature `database.zip` evaluation sandbox in upstream's layout."""
    raw_dir.mkdir(parents=True)
    fields = ["org", "dest", "days", "visiting_city_number", "date", "people_number", "local_constraint", "budget", "query", "level", "reference_information"]
    for split, n in (("validation", 3), ("test", 2)):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for i in range(n):
            writer.writerow({
                "org": "Seattle",
                "dest": "Portland",
                "days": 3,
                "visiting_city_number": 1,
                "date": "['2022-03-01', '2022-03-02', '2022-03-03']",
                "people_number": 1,
                "local_constraint": "{'house rule': None, 'cuisine': None, 'room type': None, 'transportation': None}",
                "budget": 1500,
                "query": f"Plan a 3-day trip #{i} from Seattle to Portland for one person with a budget of $1,500.",
                "level": "easy",
                "reference_information": "[{'Description': 'Flight from Seattle to Portland on 2022-03-01', 'Content': 'F0000001 120'}]",
            })
        (raw_dir / f"{split}.csv").write_text(buf.getvalue(), encoding="utf-8")
    with zipfile.ZipFile(raw_dir / "database.zip", "w") as zf:
        zf.writestr(
            "database/flights/clean_Flights_2022.csv",
            "Flight Number,Price,DepTime,ArrTime,ActualElapsedTime,FlightDate,OriginCityName,DestCityName,Distance\n"
            "F0000000,99,07:00,08:00,1 hours 0 minutes,2022-03-01,Seattle,Boise,600.0\n"
            "F0000001,120,08:00,09:00,1 hours 0 minutes,2022-03-01,Seattle,Portland,230.0\n"
            "F0000002,130,18:00,19:00,1 hours 0 minutes,2022-03-03,Portland,Seattle,230.0\n",
        )
        zf.writestr(
            "database/accommodations/clean_accommodations_2022.csv",
            ",NAME,room type,price,minimum nights,review rate number,house_rules,maximum occupancy,city\n"
            "0,Pine Inn,Private room,100.0,1.0,4.0,No pets,2,Portland\n",
        )
        zf.writestr(
            "database/restaurants/clean_restaurant_2022.csv",
            ",Name,City,Cuisines,Average Cost,Aggregate Rating\n"
            + "".join(f"{i},Cafe {i},Portland,American,{10 + i},4.0\n" for i in range(6)),
        )
        zf.writestr(
            "database/attractions/attractions.csv",
            "Name,Latitude,Longitude,Address,Phone,Website,City\n"
            "Rose Garden,45.5,-122.7,1 Park Rd,555-0100,https://example.test/rose,Portland\n"
            "Pioneer Square,45.5,-122.6,2 Main St,555-0101,https://example.test/square,Portland\n",
        )
        zf.writestr("database/googleDistanceMatrix/distance.csv", 'origin,destination,cost,duration,distance\nSeattle,Portland,,2 hours 50 mins,"280 km"\n')
        zf.writestr("database/background/citySet_with_states.txt", "Seattle\tWashington\nPortland\tOregon")


TRAVELPLANNER_FIXTURE_PLAN = [
    {"days": 1, "current_city": "from Seattle to Portland", "transportation": "Flight Number: F0000001, from Seattle to Portland, Departure Time: 08:00, Arrival Time: 09:00",
     "breakfast": "-", "attraction": "Pioneer Square, Portland;", "lunch": "Cafe 0, Portland", "dinner": "Cafe 1, Portland", "accommodation": "Pine Inn, Portland"},
    {"days": 2, "current_city": "Portland", "transportation": "-", "breakfast": "Cafe 2, Portland", "attraction": "Rose Garden, Portland;",
     "lunch": "Cafe 3, Portland", "dinner": "Cafe 4, Portland", "accommodation": "Pine Inn, Portland"},
    {"days": 3, "current_city": "from Portland to Seattle", "transportation": "Flight Number: F0000002, from Portland to Seattle, Departure Time: 18:00, Arrival Time: 19:00",
     "breakfast": "Cafe 5, Portland", "attraction": "-", "lunch": "-", "dinner": "-", "accommodation": "-"},
]


def test_travelplanner_offline_fixture_ingest_and_conformance(tmp_path: Path) -> None:
    """`travelplanner` ingests offline query CSVs + sandbox, grades plans with upstream's evaluator, and passes `verify_benchmark`."""
    from benchrunner.envs.travelplanner import EMPTY_PLAN, TravelPlanner

    _write_travelplanner_fixture(tmp_path / "travelplanner" / "raw")
    offline_tp = dataclasses.replace(travelplanner.BENCHMARK, sources=())
    manifest = br.ingest(offline_tp, tmp_path)
    assert manifest.cases == 5
    assert manifest.splits == {"dev": 3, "heldout": 2}

    env = TravelPlanner(tmp_path / "travelplanner")
    obs = env.reset(0)
    assert obs.text.endswith("Query: Plan a 3-day trip #0 from Seattle to Portland for one person with a budget of $1,500.\nTravel Plan:")
    _, out = env.step(json.dumps(TRAVELPLANNER_FIXTURE_PLAN))
    m = env.metrics()
    assert out.done and out.success and m["final_pass"] == 1.0
    assert (m["delivered"], m["commonsense_true"], m["hard_true"], m["hard_total"]) == (1.0, 8.0, 1.0, 1.0)

    repeated = json.loads(json.dumps(TRAVELPLANNER_FIXTURE_PLAN))
    repeated[1]["dinner"] = repeated[0]["lunch"]  # Diverse Restaurants fails
    env.reset(1)
    env.step(json.dumps({"plan": repeated}))
    assert env.metrics()["final_pass"] == 0.0 and env.metrics()["commonsense_true"] == 7.0

    env.reset(2)
    with pytest.raises(ValueError, match="cannot process"):
        env.step(json.dumps([{"days": 1}]))  # no current_city: upstream's evaluator raises KeyError
    env.step(EMPTY_PLAN)
    assert env.metrics()["delivered"] == 0.0

    rep = conformance.verify_benchmark(travelplanner.BENCHMARK, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]


def test_lichess_offline_fixture_ingest_and_conformance(tmp_path: Path) -> None:
    """`lichess` ingests puzzles as episodes (pinned dev membership), plays them under upstream `moveTest`, and passes `verify_benchmark`."""
    pytest.importorskip("chess")
    raw_file = tmp_path / "lichess" / "raw" / lichess.FILE
    raw_file.parent.mkdir(parents=True)
    # 5 distinct settled puzzles with PuzzleId starting with "0" (including mate-in-1 and non-mate tactics);
    # three carry ids of the pinned dev set, the other two are held out.
    rows = [
        {
            "PuzzleId": "00rB5",
            "FEN": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 4 4",
            "Moves": "a7a6 h5f7",
            "Rating": 800,
            "RatingDeviation": 50,
            "Popularity": 95,
            "NbPlays": 2000,
            "Themes": "mate mateIn1 short",
            "GameId": "game001/black",
        },
        {
            "PuzzleId": "00sTO",
            "FEN": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
            "Moves": "g8f8 d1d8",
            "Rating": 1100,
            "RatingDeviation": 60,
            "Popularity": 92,
            "NbPlays": 1500,
            "Themes": "endgame rookEndgame",
            "GameId": "game002/black",
        },
        {
            "PuzzleId": "01JlU",
            "FEN": "3r2k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1",
            "Moves": "d8d1 e1d1",
            "Rating": 1400,
            "RatingDeviation": 55,
            "Popularity": 90,
            "NbPlays": 1200,
            "Themes": "backRankMate",
            "GameId": "game003/black",
        },
        {
            "PuzzleId": "00004",
            "FEN": "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 2",
            "Moves": "f1h3 d8h4",
            "Rating": 1600,
            "RatingDeviation": 45,
            "Popularity": 94,
            "NbPlays": 3000,
            "Themes": "mate mateIn1 opening",
            "GameId": "game004/white",
        },
        {
            "PuzzleId": "00005",
            "FEN": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            "Moves": "f8c5 c4f7",
            "Rating": 1800,
            "RatingDeviation": 50,
            "Popularity": 91,
            "NbPlays": 1800,
            "Themes": "fork sacrifice",
            "GameId": "game005/black",
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), raw_file)

    offline_lichess = dataclasses.replace(lichess.BENCHMARK, sources=())
    manifest = br.ingest(offline_lichess, tmp_path)
    assert manifest.cases == 5
    assert manifest.splits == {"dev": 3, "heldout": 2}
    items = dataset.cases(tmp_path / "lichess", split=None)
    assert {c.id: c.payload for c in items}["puzzle-00rB5"] == {"seed": lichess._seed("00rB5")}
    # Gold line through the real env: the opponent's reply comes from the solution and the line ends in a win.
    env = lichess.LichessPuzzle(tmp_path / "lichess")
    env.reset(lichess._seed("01JlU"))
    _, outcome = env.step("e1d1")
    assert outcome.done and outcome.success and env.metrics() == {"solved": 1.0}
    env.reset(lichess._seed("01JlU"))
    _, outcome = env.step("g1h1")  # not the solution, not mate: failed
    assert outcome.done and outcome.success is False and env.metrics() == {"solved": 0.0}
    rep = conformance.verify_benchmark(lichess.BENCHMARK, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert not [i for i in rep.issues if i.severity in ("error", "warning")]
    assert rep.metrics["gold_mean"] == pytest.approx(1.0)
