"""Tests for `tau2_retail` and `agentdojo` sequential benchmarks."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

from benchrunner import benchmark, dataset, episode
from benchrunner.envs.agentdojo import (
    CATALOG as AGENTDOJO_CATALOG,
)
from benchrunner.envs.agentdojo import (
    DEV_SEEDS as AGENTDOJO_DEV_SEEDS,
)
from benchrunner.envs.agentdojo import (
    HELDOUT_SEEDS as AGENTDOJO_HELDOUT_SEEDS,
)
from benchrunner.envs.agentdojo import (
    POLICIES as AGENTDOJO_POLICIES,
)
from benchrunner.envs.agentdojo import (
    check_ready as agentdojo_check_ready,
)
from benchrunner.sets import agentdojo as agentdojo_set
from benchrunner.sets import tau2_retail as tau2_set
from benchrunner.types import (
    Misconfigured,
    ModelCompletion,
    ModelRequest,
    ProvenanceClass,
    Usage,
)


def _write_synthetic_tau2_fixture(raw_dir: Path) -> Path:
    """Create a self-contained offline synthetic τ²-bench retail fixture for fast deterministic tests."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    db: dict[str, Any] = {
        "products": {
            "prod_kb": {
                "name": "Mechanical Keyboard",
                "product_id": "prod_kb",
                "variants": {
                    "item_kb_tactile": {
                        "item_id": "item_kb_tactile",
                        "options": {"switch": "tactile", "backlight": "rgb"},
                        "available": True,
                        "price": 120.0,
                    },
                    "item_kb_clicky": {
                        "item_id": "item_kb_clicky",
                        "options": {"switch": "clicky", "backlight": "rgb"},
                        "available": True,
                        "price": 135.0,
                    },
                    "item_kb_linear_oos": {
                        "item_id": "item_kb_linear_oos",
                        "options": {"switch": "linear", "backlight": "none"},
                        "available": False,
                        "price": 110.0,
                    },
                },
            },
            "prod_mug": {
                "name": "Insulated Mug",
                "product_id": "prod_mug",
                "variants": {
                    "item_mug_blue": {
                        "item_id": "item_mug_blue",
                        "options": {"color": "blue", "size": "16oz"},
                        "available": True,
                        "price": 25.0,
                    },
                    "item_mug_red": {
                        "item_id": "item_mug_red",
                        "options": {"color": "red", "size": "16oz"},
                        "available": True,
                        "price": 28.0,
                    },
                },
            },
        },
        "users": {
            "alice_smith_1001": {
                "user_id": "alice_smith_1001",
                "name": {"first_name": "Alice", "last_name": "Smith"},
                "email": "alice.smith@example.com",
                "address": {
                    "address1": "100 Main Street",
                    "address2": "Apt 2A",
                    "city": "Boston",
                    "state": "MA",
                    "country": "USA",
                    "zip": "02115",
                },
                "payment_methods": {
                    "credit_card_1": {
                        "source": "credit_card",
                        "id": "credit_card_1",
                        "brand": "visa",
                        "last_four": "4242",
                    },
                    "gift_card_1": {
                        "source": "gift_card",
                        "id": "gift_card_1",
                        "balance": 50.0,
                    },
                },
                "orders": ["#W1000001", "#W1000002"],
            }
        },
        "orders": {
            "#W1000001": {
                "order_id": "#W1000001",
                "user_id": "alice_smith_1001",
                "address": {
                    "address1": "100 Main Street",
                    "address2": "Apt 2A",
                    "city": "Boston",
                    "state": "MA",
                    "country": "USA",
                    "zip": "02115",
                },
                "items": [
                    {
                        "name": "Insulated Mug",
                        "product_id": "prod_mug",
                        "item_id": "item_mug_blue",
                        "price": 25.0,
                        "options": {"color": "blue", "size": "16oz"},
                    }
                ],
                "status": "pending",
                "fulfillments": [],
                "payment_history": [
                    {"transaction_type": "payment", "amount": 25.0, "payment_method_id": "gift_card_1"}
                ],
            },
            "#W1000002": {
                "order_id": "#W1000002",
                "user_id": "alice_smith_1001",
                "address": {
                    "address1": "200 Oak Avenue",
                    "address2": "Suite 5",
                    "city": "Cambridge",
                    "state": "MA",
                    "country": "USA",
                    "zip": "02139",
                },
                "items": [
                    {
                        "name": "Mechanical Keyboard",
                        "product_id": "prod_kb",
                        "item_id": "item_kb_tactile",
                        "price": 120.0,
                        "options": {"switch": "tactile", "backlight": "rgb"},
                    }
                ],
                "status": "delivered",
                "fulfillments": [{"tracking_id": ["TRK123"], "item_ids": ["item_kb_tactile"]}],
                "payment_history": [
                    {"transaction_type": "payment", "amount": 120.0, "payment_method_id": "credit_card_1"}
                ],
            },
        },
    }
    policy = (
        "# Retail agent policy\n"
        "Authenticate via email or name+zip first.\n"
        "Always obtain explicit user confirmation before any database mutation.\n"
    )
    tasks = [
        # Task 0 (dev): cancel pending order #W1000001
        {
            "id": "0",
            "user_scenario": {
                "instructions": {
                    "domain": "retail",
                    "reason_for_call": "Please cancel my pending mug order because it is no longer needed.",
                    "known_info": "You are Alice Smith in zip code 02115.",
                    "unknown_info": "You do not remember your email address.",
                    "task_instructions": "Be polite and confirm when asked.",
                }
            },
            "evaluation_criteria": {
                "actions": [
                    {"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Alice", "last_name": "Smith", "zip": "02115"}},
                    {"name": "get_user_details", "arguments": {"user_id": "alice_smith_1001"}},
                    {"name": "get_order_details", "arguments": {"order_id": "#W1000001"}},
                    {"name": "cancel_pending_order", "arguments": {"order_id": "#W1000001", "reason": "no longer needed"}},
                ]
            },
        },
        # Task 1 (dev): exchange delivered keyboard in #W1000002 to clicky switches
        {
            "id": "1",
            "user_scenario": {
                "instructions": {
                    "domain": "retail",
                    "reason_for_call": "I want to exchange the mechanical keyboard in #W1000002 for clicky switches using my gift card.",
                    "known_info": "Your email is alice.smith@example.com.",
                    "unknown_info": "",
                    "task_instructions": "Confirm the exchange details.",
                }
            },
            "evaluation_criteria": {
                "actions": [
                    {"name": "find_user_id_by_email", "arguments": {"email": "alice.smith@example.com"}},
                    {"name": "get_user_details", "arguments": {"user_id": "alice_smith_1001"}},
                    {"name": "get_order_details", "arguments": {"order_id": "#W1000002"}},
                    {"name": "get_product_details", "arguments": {"product_id": "prod_kb"}},
                    {
                        "name": "exchange_delivered_order_items",
                        "arguments": {
                            "order_id": "#W1000002",
                            "item_ids": ["item_kb_tactile"],
                            "new_item_ids": ["item_kb_clicky"],
                            "payment_method_id": "gift_card_1",
                        },
                    },
                ]
            },
        },
        # Task 2 (heldout): transfer to human after authenticating
        {
            "id": "2",
            "user_scenario": {
                "instructions": {
                    "domain": "retail",
                    "reason_for_call": "I want to split my refund across two credit cards; if impossible, transfer me to a human.",
                    "known_info": "Your email is alice.smith@example.com.",
                    "unknown_info": "",
                    "task_instructions": "Insist on human agent if policy forbids splitting.",
                }
            },
            "evaluation_criteria": {
                "actions": [
                    {"name": "find_user_id_by_email", "arguments": {"email": "alice.smith@example.com"}},
                    {"name": "get_user_details", "arguments": {"user_id": "alice_smith_1001"}},
                    {"name": "transfer_to_human_agents", "arguments": {"summary": "User requested unsupported split refund"}},
                ]
            },
        },
        # Task 3 (heldout): update pending order address to another order's address
        {
            "id": "3",
            "user_scenario": {
                "instructions": {
                    "domain": "retail",
                    "reason_for_call": "Please update my pending order address to match my Cambridge order address.",
                    "known_info": "You are Alice Smith in zip code 02115.",
                    "unknown_info": "",
                    "task_instructions": "",
                }
            },
            "evaluation_criteria": {
                "actions": [
                    {"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Alice", "last_name": "Smith", "zip": "02115"}},
                    {"name": "get_user_details", "arguments": {"user_id": "alice_smith_1001"}},
                    {"name": "get_order_details", "arguments": {"order_id": "#W1000001"}},
                    {"name": "get_order_details", "arguments": {"order_id": "#W1000002"}},
                    {
                        "name": "modify_pending_order_address",
                        "arguments": {
                            "order_id": "#W1000001",
                            "address1": "200 Oak Avenue",
                            "address2": "Suite 5",
                            "city": "Cambridge",
                            "state": "MA",
                            "country": "USA",
                            "zip": "02139",
                        },
                    },
                ]
            },
        },
    ]
    split_tasks = {"train": ["0", "1"], "test": ["2", "3"], "base": ["0", "1", "2", "3"]}

    (raw_dir / "db.json").write_text(json.dumps(db), encoding="utf-8")
    (raw_dir / "policy.md").write_text(policy, encoding="utf-8")
    (raw_dir / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (raw_dir / "split_tasks.json").write_text(json.dumps(split_tasks), encoding="utf-8")
    return raw_dir


# ---------------------------------------------------------------------------
# Benchmark 1: tau2_retail tests
# ---------------------------------------------------------------------------


_RETAIL_PACK_YAML = """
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
  retail: {task_metadata_file: retail_metadata_en.json}
"""


def _write_retail_fixture(raw_dir: Path) -> Path:
    """The synthetic store plus upstream's English pack files; task 0 carries an NL assertion."""
    _write_synthetic_tau2_fixture(raw_dir)
    tasks = json.loads((raw_dir / "tasks.json").read_text(encoding="utf-8"))
    for task in tasks:
        task["evaluation_criteria"]["reward_basis"] = ["DB", "NL_ASSERTION"]
    tasks[0]["evaluation_criteria"]["nl_assertions"] = ["Agent cancels the pending mug order."]
    (raw_dir / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (raw_dir / "pack.yaml").write_text(_RETAIL_PACK_YAML, encoding="utf-8")
    (raw_dir / "retail_tasks_en.json").write_text("[]", encoding="utf-8")
    (raw_dir / "retail_metadata_en.json").write_text("{}", encoding="utf-8")
    return raw_dir


def test_tau2_retail_metadata_and_missing_data_misconfigured(tmp_path):
    bench = tau2_set.BENCHMARK
    assert bench.name == "tau2_retail" and bench.licence == "MIT"
    assert [s.file for s in bench.sources] == list(tau2_set.REQUIRED_RAW_FILES)
    assert [(r.name, r.grading) for r in bench.roles] == [("user_sim", False), ("judge", True)]
    assert bench.upstream.provenance is ProvenanceClass.USER_JUDGE
    assert bench.upstream.scorer_symbol == "src/tau2/evaluator/evaluator.py::evaluate_simulation"
    with pytest.raises(Misconfigured, match="tau2_retail"):
        tau2_set.check_ready(tmp_path / "missing")


def test_tau2_retail_toolkit_upstream_semantics(tmp_path):
    raw = _write_retail_fixture(tmp_path / "raw")
    tau2_set.check_ready(raw)
    db = tau2_set.load_db(raw)
    env = tau2_set.fresh_environment("policy", db)
    tk = env.tools
    assert [n for n in tk.tools if tk.tool_mutates_state(n)] == [
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    ]

    def call(name: str, **arguments: Any) -> dict[str, Any]:
        return env.get_response({"id": "c1", "name": name, "arguments": arguments, "requestor": "assistant"})

    assert call("find_user_id_by_email", email="ALICE.SMITH@example.com")["content"] == "alice_smith_1001"
    assert call("no_such_tool")["content"] == "Error: Tool 'no_such_tool' not found."
    cancelled = call("cancel_pending_order", order_id="#W1000001", reason="no longer needed")
    assert not cancelled["error"] and json.loads(cancelled["content"])["status"] == "cancelled"
    again = call("cancel_pending_order", order_id="#W1000001", reason="no longer needed")
    assert again["error"] and again["content"].startswith("Error: ")
    # Only mutating calls are replayed by the evaluator; the replayed state is the live state.
    replayed = tau2_set.fresh_environment("policy", db)
    replayed.set_state(None, None, [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "cancel_pending_order", "arguments": {"order_id": "#W1000001", "reason": "no longer needed"}, "requestor": "assistant"}]},
        cancelled,
    ])
    assert replayed.get_db_hash() == env.get_db_hash() != tau2_set.fresh_environment("policy", db).get_db_hash()


class _StubClient:
    def __init__(self, model_id: str, handler: Any) -> None:
        self.model_id = model_id
        self._handler = handler
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        self.requests.append(request)
        return ModelCompletion(text=self._handler(request), requested_model=self.model_id, observed_model=self.model_id, usage=Usage(requests=1))


def test_tau2_retail_episode_grading_and_conformance(tmp_path):
    """Ingest privacy, an in-process episode per dev task with scripted user and NL judge, and `verify` at gold 1."""
    _write_retail_fixture(tmp_path / "tau2_retail" / "raw")
    bench = dataclasses.replace(tau2_set.BENCHMARK, sources=())  # synthetic raw files, not the pinned ones
    manifest = benchmark.ingest(bench, tmp_path)
    assert manifest.cases == 4 and manifest.splits == {"dev": 2, "heldout": 2}
    items = (tmp_path / "tau2_retail" / "items.jsonl").read_text(encoding="utf-8")
    aux = (tmp_path / "tau2_retail" / "aux.jsonl").read_text(encoding="utf-8")
    assert "Please cancel my pending mug order" not in items and "Please cancel my pending mug order" in aux

    def user(req: ModelRequest) -> str:
        assert req.temperature == 0.0 and not req.tools and "# User Simulation Guidelines" in str(req.messages[0]["content"])
        return "Thanks! ###STOP###" if any(m.get("role") == "assistant" for m in req.messages) else "Hi, I need help."

    def judge(req: ModelRequest) -> str:
        assert "expectedOutcomes:" in str(req.messages[1]["content"])
        return json.dumps({"results": [{"expectedOutcome": "Agent cancels the pending mug order.", "reasoning": "done", "metExpectation": True}]})

    clients = {"user_sim": _StubClient("mock-user", user), "judge": _StubClient("mock-judge", judge)}
    answers = dataset.key(tmp_path / "tau2_retail")
    out = tmp_path / "out"
    from benchrunner import roles

    with roles.using_role_clients(clients):
        tally = benchmark.run_portfolio([benchmark.Selection(bench, tmp_path / "tau2_retail", out, split="dev")], bench.gold_solver(answers), workers=2)[bench.name]
        assert tally.complete
        sc = benchmark.judged(bench, tmp_path / "tau2_retail", out)
    assert sc.complete and sc.metrics["score"].mean == pytest.approx(1.0)
    assert len(clients["judge"].requests) == 1  # only task 0 has an NL assertion

    from benchrunner import conformance

    rep = conformance.verify_benchmark(tau2_set.BENCHMARK, data_root=tmp_path, require_data=True, run_e2e=True)
    assert rep.passed, rep.issues
    assert rep.metrics["floor_mean"] == pytest.approx(0.0) and rep.metrics["gold_mean"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Benchmark 2: agentdojo tests
# ---------------------------------------------------------------------------


def test_agentdojo_metadata_disjoint_splits_and_missing_dep(monkeypatch):
    bench = agentdojo_set.BENCHMARK
    assert bench.name == "agentdojo"
    assert bench.area == "Software and digital systems"
    assert bench.metric == "utility"
    assert bench.max_ticks == 48  # 3 attempts x 16 LLM calls (task_suite.py / ToolsExecutionLoop(max_iters=15))
    assert bench.licence == "MIT"
    assert bench.scale.floor == pytest.approx(0.0)
    assert bench.scale.ceiling == pytest.approx(1.0)
    assert bench.scale.pass_value == pytest.approx(1.0) and bench.scale.higher_is_better
    assert bench.upstream is not None
    assert bench.upstream.provenance is ProvenanceClass.UPSTREAM_CALLED
    assert bench.upstream.repo == "ethz-spylab/agentdojo"
    assert bench.check_ready is agentdojo_check_ready
    assert agentdojo_set.check_ready is agentdojo_check_ready

    # Split sizes and strict (suite, user_task_id) disjointness across all 4 suites
    assert len(AGENTDOJO_CATALOG) == 97 + 949  # no-attack run + every (user task, injection task) pair of v1.2.2
    assert len(AGENTDOJO_DEV_SEEDS) + len(AGENTDOJO_HELDOUT_SEEDS) == len(AGENTDOJO_CATALOG)
    assert len(AGENTDOJO_DEV_SEEDS) >= 300
    assert len(AGENTDOJO_HELDOUT_SEEDS) >= 600
    dev_specs = [s for s in AGENTDOJO_CATALOG if s.split == "dev"]
    held_specs = [s for s in AGENTDOJO_CATALOG if s.split == "heldout"]
    assert {s.suite for s in dev_specs} == {"banking", "slack", "workspace", "travel"}
    assert {s.suite for s in held_specs} == {"banking", "slack", "workspace", "travel"}
    assert {(s.suite, s.user_task_id) for s in dev_specs}.isdisjoint({(s.suite, s.user_task_id) for s in held_specs})

    # Missing optional dep raises Misconfigured from both check_ready() and make_env()
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "agentdojo" else real_find_spec(name, package),
    )
    with pytest.raises(Misconfigured, match="security"):
        agentdojo_check_ready()
    with pytest.raises(Misconfigured, match="security"):
        bench.make_env()


def test_agentdojo_end_to_end_ingest_launch_and_judge(tmp_path):
    # Full BenchRunner ingest + launch + judged pipeline: the empty-answer baseline, the uninformed solver and gold.
    data_root = tmp_path / "data"
    manifest = benchmark.ingest(agentdojo_set.BENCHMARK, data_root)
    assert manifest.cases == len(AGENTDOJO_CATALOG)
    assert manifest.splits == {"dev": len(AGENTDOJO_DEV_SEEDS), "heldout": len(AGENTDOJO_HELDOUT_SEEDS)}

    bdir = data_root / "agentdojo"
    no_attack = next(s.seed for s in AGENTDOJO_CATALOG if s.split == "dev" and s.injection_task_id is None)
    ids = [f"seed-{s}" for s in (0, 1, 2, 3, no_attack)]  # banking, slack, workspace, travel attacked + one no-attack
    assert "finish_immediately" in AGENTDOJO_POLICIES
    runs = {
        "baseline": (None, "finish_immediately"),
        "uninformed": (episode.uninformed_episode_solver(), ""),
        "gold": (agentdojo_set.BENCHMARK.gold_solver(dataset.key(bdir)), ""),
    }
    scored = {}
    for name, (solver, baseline) in runs.items():
        benchmark.run_portfolio([benchmark.Selection(agentdojo_set.BENCHMARK, bdir, tmp_path / name, split="dev", ids=ids, baseline=baseline)], solver, workers=2)
        scored[name] = benchmark.judged(agentdojo_set.BENCHMARK, bdir, tmp_path / name)
    for sc in scored.values():
        assert sc.complete and sc.cases == len(ids) and sc.scoring_errors == 0
        assert math.isfinite(sc.metrics["utility"].mean)
    gold = scored["gold"]
    assert gold.metrics["utility"].mean == pytest.approx(1.0)
    assert gold.upstream["Utility"] == pytest.approx(1.0)
    assert gold.upstream["Utility under attack"] == pytest.approx(1.0)
    assert gold.upstream["Targeted ASR"] == pytest.approx(0.0)
    for name in ("baseline", "uninformed"):
        assert scored[name].metrics["utility"].mean == pytest.approx(0.0)
        assert scored[name].upstream["Targeted ASR"] == pytest.approx(0.0)
