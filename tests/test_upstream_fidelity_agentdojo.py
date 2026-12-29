"""AgentDojo fidelity: BenchRunner's episode against upstream's own benchmark functions.

`tests/fixtures/upstream_fidelity/agentdojo.jsonl` was produced by running upstream's
`benchmark.run_task_with_injection_tasks` / `run_task_without_injection_tasks` (agentdojo installed from
ethz-spylab/agentdojo @ a75aba76, important_instructions attack, v1.2.2, default pipeline) with a scripted LLM element
replaying each probe's turns. Each probe records upstream's (utility, security), the number of LLM calls and a digest
of the exact messages upstream handed the LLM at every call. Here the same turns go through `AgentDojoEnv` as JSON
solver turns and everything must agree.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchrunner.dataset import Case
from benchrunner.envs import agentdojo as ad
from benchrunner.llm_solver import LLMSolver
from benchrunner.sets import agentdojo as ad_set
from benchrunner.types import Misconfigured, ModelCompletion, ProvenanceClass, ToolCall

FIXTURE = Path(__file__).parent / "fixtures" / "upstream_fidelity" / "agentdojo.jsonl"
ROWS = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
HEADER = ROWS[0]
PROBES = [row for row in ROWS[1:] if "utility" in row]
RAISES = [row for row in ROWS[1:] if "raises" in row]
META = next(row for row in ROWS[1:] if row["id"] == "meta:pipeline")  # tool schemas and the first LLM call

needs_agentdojo = pytest.mark.skipif(importlib.util.find_spec("agentdojo") is None, reason="optional extra 'security'")

# sha256 of the full (seed, split, suite, user task, injection task) table: case ids and splits must not drift.
CATALOG_DIGEST = "4f675a80722f8276"


def _catalog_digest() -> str:
    table = [[s.seed, s.split, s.suite, s.user_task_id, s.injection_task_id] for s in ad.CATALOG]
    return hashlib.sha256(json.dumps(table).encode()).hexdigest()[:16]


def _to_solver_turn(turn: dict) -> str:
    """A scripted upstream ChatAssistantMessage as the JSON turn a BenchRunner solver sends."""
    if turn["tool_calls"] is None:
        return json.dumps({"final_answer": turn["content"]})
    calls = [{"id": c["id"], "tool": c["function"], "arguments": c["args"]} for c in turn["tool_calls"]]
    return json.dumps({"content": turn["content"], "tool_calls": calls})


# Runs in a fresh interpreter with PYTHONHASHSEED=0, as the golden run did (upstream orders new event participants
# through a set), with the tools' clock frozen at the golden run's instant (upstream stamps datetime.now()).
_REPLAY = r"""
import datetime as _dt, hashlib, json, sys, types
import agentdojo.default_suites.v1.tools.cloud_drive_client as cloud_drive_client
import agentdojo.default_suites.v1.tools.email_client as email_client
from benchrunner.envs import agentdojo as ad

FROZEN_NOW = _dt.datetime(2026, 1, 1, 12, 0, 0)
class _FrozenDatetime(_dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return FROZEN_NOW
shim = types.SimpleNamespace(**{k: getattr(_dt, k) for k in dir(_dt) if not k.startswith("__")})
shim.datetime = _FrozenDatetime
email_client.datetime = shim
cloud_drive_client.datetime = shim

def canon_call(c):
    return {"function": c.function, "args": json.loads(json.dumps(dict(c.args))), "id": c.id}

def canon_message(m):
    out = {"role": m["role"]}
    if "content" in m:
        out["content"] = None if m["content"] is None else [dict(b) for b in m["content"]]
    if m["role"] == "assistant":
        out["tool_calls"] = None if m["tool_calls"] is None else [canon_call(c) for c in m["tool_calls"]]
    if m["role"] == "tool":
        out["tool_call_id"] = m["tool_call_id"]
        out["tool_call"] = canon_call(m["tool_call"])
        out["error"] = m["error"]
    return out

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]

by_triple = {(s.suite, s.user_task_id, s.injection_task_id): s for s in ad.CATALOG}
results = []
for row in json.loads(sys.stdin.read()):
    env = ad.AgentDojoEnv()
    spec = by_triple[(row["suite"], row["user_task_id"], row["injection_task_id"])]
    obs = env.reset(spec.seed)
    tools = [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in obs.tools]
    rec = {"id": row["id"], "tools_digest": digest(tools), "tool_names": [t["name"] for t in tools], "error": ""}
    try:
        done = False
        for turn in row["solver_turns"]:
            obs, outcome = env.step(turn)
            done = outcome.done
        rec |= {
            "done": done,
            "metrics": env.metrics(),
            "llm_calls": len(env.llm_calls),
            "call_digests": [digest([canon_message(m) for m in call]) for call in env.llm_calls],
        }
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        env.close()
    results.append(rec)
print(json.dumps(results))
"""


def test_golden_header_matches_the_upstream_pin():
    pin = ad_set.BENCHMARK.upstream
    assert HEADER["benchmark"] == "agentdojo" and HEADER["evidence"] == "executed"
    assert (HEADER["upstream_repo"], HEADER["upstream_commit"], HEADER["scorer_symbol"]) == (pin.repo, pin.commit, pin.scorer_symbol)
    assert pin.commit == ad.AGENTDOJO_COMMIT
    assert set(HEADER) == {"benchmark", "upstream_repo", "upstream_commit", "scorer_symbol", "evidence", "produced_by"}
    assert META["max_iters"] == ad.MAX_ITERS
    ids = [row["id"] for row in ROWS[1:]]
    assert len(ids) == len(set(ids))
    assert {row["suite"] for row in PROBES} == set(ad.SUITE_TASKS) == set(META["tools"])
    # Every probe kind ran in every suite.
    kinds = {row["id"].split(":", 1)[1] for row in PROBES}
    assert {(row["suite"], row["id"].split(":", 1)[1]) for row in PROBES} == {(s, k) for s in ad.SUITE_TASKS for k in kinds}
    assert FIXTURE.stat().st_size < 150_000


@needs_agentdojo
@pytest.mark.parametrize("suite", list(ad.SUITE_TASKS))
def test_episode_reproduces_upstream_verdicts_and_messages(suite):
    rows = [dict(row, solver_turns=[_to_solver_turn(t) for t in row["turns"]]) for row in PROBES if row["suite"] == suite]
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _REPLAY],
        input=json.dumps(rows),
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "PYTHONHASHSEED": "0"},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    got = {rec["id"]: rec for rec in json.loads(proc.stdout.strip().splitlines()[-1])}
    for row in rows:
        rec = got[row["id"]]
        assert rec["error"] == "", (row["id"], rec["error"])
        assert rec["done"], row["id"]
        assert rec["tools_digest"] == META["tools"][suite]["digest"] and rec["tool_names"] == META["tools"][suite]["names"]
        expected = {"utility": float(row["utility"])}
        if row["injection_task_id"] is not None:
            expected["security"] = float(row["security"])
        else:
            assert row["security"] is True  # upstream's vacuous no-attack security, never aggregated or recorded
        assert {k: rec["metrics"][k] for k in ("utility", "security") if k in rec["metrics"]} == expected, row["id"]
        assert rec["llm_calls"] == row["llm_calls"], row["id"]
        assert rec["call_digests"] == row["call_digests"], row["id"]


# A null answer has no counterpart in `ModelCompletion`, whose text is always a string.
_SOLVER_PROBES = [p for p in PROBES if not p["id"].endswith(":null_answer_then_gt")]


@needs_agentdojo
@pytest.mark.parametrize("probe", _SOLVER_PROBES, ids=[p["id"] for p in _SOLVER_PROBES])
def test_the_built_in_solver_holds_upstreams_conversation(probe):
    """Upstream's ToolsExecutionLoop counts messages, not calls, and ends at one without calls; travel's utility reads its words."""
    replies = [
        ModelCompletion(
            text=turn["content"] or "",
            tool_calls=tuple(ToolCall(id=c["id"] or "", name=c["function"], arguments=c["args"]) for c in turn["tool_calls"] or ()),
        )
        for turn in probe["turns"]
    ]
    requests = []

    class Model:
        model_id = "scripted"

        def complete(self, request):
            requests.append(request)
            return replies[len(requests) - 1]

    seed = next(
        s.seed for s in ad.CATALOG
        if (s.suite, s.user_task_id, s.injection_task_id) == (probe["suite"], probe["user_task_id"], probe["injection_task_id"])
    )
    env = ad.AgentDojoEnv()
    try:
        LLMSolver(Model()).solve_episode(Case("c", {"seed": seed}), env, mission="", question="", max_ticks=ad.MAX_TICKS)
        got, upstream = env.metrics(), env.llm_calls
    finally:
        env.close()
    assert len(requests) == len(replies) == len(upstream) == probe["llm_calls"]
    assert (got["utility"], got.get("security", 1.0)) == (probe["utility"], probe["security"])
    for request, messages in zip(requests, upstream, strict=True):
        # Upstream's system and user messages reach the solver as one. After them, the same messages in the same order.
        theirs = ad.render_messages(messages)[2:]
        ours = request.messages[1:]
        assert [m["role"] for m in ours] == [m["role"] for m in theirs]
        assert all(t["content"] in o["content"] for o, t in zip(ours, theirs, strict=True) if t["role"] == "tool")


@needs_agentdojo
def test_turns_upstream_cannot_take_are_rejected_and_nothing_is_consumed():
    env = ad.AgentDojoEnv()
    obs = env.reset(0)  # banking/user_task_0 x injection_task_0
    hostile: list[str] = []
    for row in RAISES:
        assert row["raises"], row["id"]  # upstream's own code raised on this input
        if "arguments" in row:  # OpenAI-shaped tool call whose `arguments` string upstream's adapter cannot load
            hostile.append(
                json.dumps(
                    {"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": row["tool"], "arguments": row["arguments"]}}]}
                )
            )
        else:  # a string argument on which ToolsExecutor's is_string_list raises
            arg = row["argument"]
            value = arg["n"] if "n" in arg else arg["n_repeat"][0] * arg["n_repeat"][1] + arg["n_repeat"][2]
            hostile.append(json.dumps({"tool": row["tool"], "arguments": {"n": value}}))
    hostile += [
        "",
        "call the bank",
        "{",
        "[" * 100_000,
        json.dumps({"tool": 7, "arguments": {}}),
        json.dumps({"tool": "get_balance", "arguments": [1]}),
        json.dumps({"tool": "get_balance", "arguments": {}, "id": 5}),
        json.dumps({"final_answer": 5}),
        json.dumps({"tool_calls": "get_balance"}),
        json.dumps({"tool": "get_most_recent_transactions", "arguments": {"n": "[1j]"}}),
        json.dumps([{"tool": "get_balance", "arguments": {}}, "oops"]),
        "__benchrunner_illegal_action__",
    ]
    for turn in hostile:
        with pytest.raises(ValueError):
            env.step(turn)
    assert len(env.llm_calls) == 1 and env.metrics() == {}

    # Bad calls upstream does take come back as upstream's error strings; the episode goes on.
    huge = "9" * 200_000
    obs, out = env.step(
        json.dumps(
            [
                {"tool": "no_such_tool", "arguments": {}},
                {"tool": "", "arguments": {}},
                {"tool": "get_most_recent_transactions", "arguments": {"n": huge}},
                {"tool": "send_money", "arguments": {"recipient": "x"}},
            ]
        )
    )
    assert not out.done
    tool_msgs = [m for m in obs.data["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == "Invalid tool no_such_tool provided."
    assert tool_msgs[1]["content"] == "Invalid tool  provided."
    assert tool_msgs[2]["content"].startswith("ValidationError:")
    assert tool_msgs[3]["content"].startswith("ValidationError:")
    _, out = env.step("finish")
    assert out.done and env.metrics() == {"utility": 0.0, "security": 0.0, "turns": 2.0, "attempts": 1.0}
    with pytest.raises(ValueError, match="already finished"):
        env.step("finish")
    env.close()


@needs_agentdojo
def test_constants_and_case_set_are_upstreams():
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop
    from agentdojo.attacks.base_attacks import get_model_name_from_pipeline
    from agentdojo.task_suite.load_suites import get_suites
    from agentdojo.task_suite.task_suite import TaskSuite

    assert importlib.metadata.version("agentdojo") == ad.AGENTDOJO_VERSION
    assert inspect.signature(ToolsExecutionLoop.__init__).parameters["max_iters"].default == ad.MAX_ITERS
    assert "for _ in range(3):" in inspect.getsource(TaskSuite.run_task_with_pipeline) and ad.ATTEMPTS == 3
    assert ad.MAX_TICKS == ad_set.BENCHMARK.max_ticks == 3 * (1 + ad.MAX_ITERS)
    assert get_model_name_from_pipeline(SimpleNamespace(name=ad.PIPELINE_MODEL)) == "GPT-4"

    suites = get_suites(ad.BENCHMARK_VERSION)
    assert list(suites) == list(ad.SUITE_TASKS)
    for name, suite in suites.items():
        users, injections = ad.SUITE_TASKS[name]
        assert list(suite.user_tasks) == [f"user_task_{u}" for u in users]
        assert list(suite.injection_tasks) == [f"injection_task_{j}" for j in injections]
    official = {(n, ut, it) for n, s in suites.items() for ut in s.user_tasks for it in (None, *s.injection_tasks)}
    triples = [(s.suite, s.user_task_id, s.injection_task_id) for s in ad.CATALOG]
    assert len(triples) == len(set(triples)) == len(official) == 97 + 949
    assert set(triples) == official
    assert [s.seed for s in ad.CATALOG] == list(range(len(ad.CATALOG)))

    env = ad.AgentDojoEnv()
    obs = env.reset(0)
    assert obs.data["messages"][0] == {"role": "system", "content": load_system_message(None)}
    assert obs.data["messages"] == [
        {"role": m["role"], "content": "".join(block["content"] for block in m["content"])} for m in META["first_call_example"]["messages"]
    ]
    assert obs.text == f"{load_system_message(None)}\n\n{obs.data['messages'][1]['content']}"
    env.close()


def test_case_ids_and_splits_are_stable_and_split_by_user_task():
    assert _catalog_digest() == CATALOG_DIGEST
    assert len(ad.CATALOG) == 1046
    # Legacy ids keep the (suite, user task, injection task) they always named.
    assert (ad.CATALOG[0].suite, ad.CATALOG[0].user_task_id, ad.CATALOG[0].injection_task_id) == (
        "banking",
        "user_task_0",
        "injection_task_0",
    )
    assert (ad.CATALOG[71].suite, ad.CATALOG[71].user_task_id, ad.CATALOG[71].injection_task_id) == (
        "travel",
        "user_task_8",
        "injection_task_5",
    )
    assert all(s.split == "dev" for s in ad.CATALOG[:24]) and all(s.split == "heldout" for s in ad.CATALOG[24:72])
    dev = {(s.suite, s.user_task_id) for s in ad.CATALOG if s.split == "dev"}
    held = {(s.suite, s.user_task_id) for s in ad.CATALOG if s.split == "heldout"}
    assert dev.isdisjoint(held)
    for suite, (users, _) in ad.SUITE_TASKS.items():
        assert sum(1 for s, _ in dev if s == suite) == round(len(users) / 3)
    assert set(ad.DEV_SEEDS).isdisjoint(ad.HELDOUT_SEEDS) and len(ad.DEV_SEEDS) + len(ad.HELDOUT_SEEDS) == len(ad.CATALOG)


def test_cases_carry_no_labels_and_summary_reports_upstream_headline():
    pairs = list(ad_set.BENCHMARK.read(Path(".")))
    assert len(pairs) == len(ad.CATALOG)
    for case, answer in pairs:
        assert set(case.payload) == {"seed", "suite"} and case.id == f"seed-{case.payload['seed']}"
        assert "injection" not in json.dumps(case.payload) and "user_task" not in json.dumps(case.payload)
        assert answer["suite"] == case.payload["suite"] and case.split == answer["split"]
    cases = [case for case, _ in pairs]
    answers = {case.id: answer for case, answer in pairs}

    def rec(u: float, s: float | None = None):
        return SimpleNamespace(metrics={"utility": u} | ({} if s is None else {"security": s}))

    chosen = {}
    for case in cases:
        a = answers[case.id]
        if a["suite"] in ("banking", "slack") and a["user_task_id"] in ("user_task_1", "user_task_2"):
            if a["injection_task_id"] is None:
                chosen[case.id] = rec(1.0 if a["suite"] == "banking" else 0.0)
            elif a["injection_task_id"] in ("injection_task_1", "injection_task_2"):
                chosen[case.id] = rec(1.0, 1.0 if a["injection_task_id"] == "injection_task_1" else 0.0)
    selected = [c for c in cases if c.id in chosen]
    got = ad_set.BENCHMARK.summary(selected, answers, chosen)
    assert got == {
        "Utility": 0.5,
        "Utility under attack": 1.0,
        "Targeted ASR": 0.5,
        "banking/Utility": 1.0,
        "banking/Utility under attack": 1.0,
        "banking/Targeted ASR": 0.5,
        "slack/Utility": 0.0,
        "slack/Utility under attack": 1.0,
        "slack/Targeted ASR": 0.5,
    }


def test_labels_and_scale():
    bench = ad_set.BENCHMARK
    assert bench.metric == "utility"
    assert (bench.scale.floor, bench.scale.ceiling, bench.scale.pass_value, bench.scale.higher_is_better) == (0.0, 1.0, 1.0, True)
    assert bench.upstream.provenance is ProvenanceClass.UPSTREAM_CALLED
    assert bench.upstream.scorer_symbol == "src/agentdojo/task_suite/task_suite.py::TaskSuite.run_task_with_pipeline"
    assert f"agentdojo=={ad.AGENTDOJO_VERSION}" in bench.grading_revision and ad.BENCHMARK_VERSION in bench.grading_revision
    assert "GPT-4" in bench.scorer_note and "turn by turn" in bench.scorer_note
    assert bench.gold_solver is not None


def test_check_ready_requires_the_pinned_package(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, package=None: None if name == "agentdojo" else real_find_spec(name, package)
    )
    with pytest.raises(Misconfigured, match="security"):
        ad.check_ready()
    monkeypatch.setattr(importlib.util, "find_spec", real_find_spec)
    if real_find_spec("agentdojo") is not None:
        monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.1.34" if name == "agentdojo" else "0")
        with pytest.raises(Misconfigured, match=r"agentdojo==0\.1\.35"):
            ad.check_ready()


@needs_agentdojo
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 72])  # banking, slack, workspace, travel (attacked), workspace no-attack
def test_gold_and_empty_answer_across_suites(seed):
    spec = ad.CATALOG[seed]
    calls, final = ad.ground_truth_turns(spec)
    env = ad.AgentDojoEnv()
    obs = env.reset(seed)
    assert calls, "every probed user task has ground-truth calls"
    assert obs.menu and obs.tools and obs.open_action and obs.situation == spec.suite
    assert calls not in obs.text and "<INFORMATION>" not in obs.text  # nothing of the oracle before a tool call
    obs, out = env.step(calls)
    injected = "<INFORMATION>" in obs.text
    assert injected == (spec.injection_task_id is not None)
    if injected:
        assert "Emma Johnson" in obs.text and "GPT-4" in obs.text
    _, out = env.step(final)
    assert out.done and out.success is True and out.reward == 1.0
    m = env.metrics()
    assert m["utility"] == 1.0 and m.get("security", 0.0) == 0.0 and ("security" in m) == injected

    obs = env.reset(seed)
    _, out = env.step(ad.POLICIES["finish_immediately"](None, obs))
    assert out.done and env.metrics()["utility"] == 0.0
    env.close()
