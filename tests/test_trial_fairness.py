"""Regression tests from development-suite trial audits."""

import json
import os
import subprocess
import sys

import pytest

import benchrunner as br


def test_author_examples_follow_group_and_duplicate_boundaries(tmp_path):
    def read(_):
        for cid, group, text in [
            ("target", "source", "Question"),
            ("related", "source", "Other"),
            ("duplicate", "second", "  OTHER  "),
            ("indirect", "second", "Different"),
            ("safe", "third", "Fresh"),
        ]:
            yield br.closed.pair(cid, text, [("Choose", ["Yes", "No"], 0)], group=group, split="dev")

    task = br.closed.benchmark("sources", read, area="Test")
    br.ingest(task, tmp_path)
    directory = tmp_path / task.name
    sel = br.Selection(benchmark=task, directory=directory, out=tmp_path / "run", ids=("target",))
    with br.BenchServer([sel], sample_count=12) as server, br.BenchClient(server.benchmark_url(task.name)) as client:
        assert client.info()["sample_ids"] == ["safe"]
        assert client.info()["sample_count_requested"] == 12
        assert [row["id"] for row in client.samples()] == ["safe"]
    assert br.dataset.sample_cases(directory, {"target", "safe"}, count=12) == []


def test_agentdojo_real_writes_replay_identically_in_fresh_processes():
    pytest.importorskip("agentdojo")
    # Upstream stamps mail and files with the wall clock and orders new event participants through a set; both are
    # reproduced, so tool outputs may differ between processes, but upstream's verdicts must not.
    code = """
import json
from agentdojo.task_suite.load_suites import get_suite
from benchrunner.envs.agentdojo import BENCHMARK_VERSION, CATALOG, AgentDojoEnv, ground_truth_turns
env = AgentDojoEnv()
for seed in (6, 14, 22, 23):  # workspace events and mail, travel mail: real writes
    calls, final = ground_truth_turns(CATALOG[seed])
    env.reset(seed)
    env.step(calls)
    env.step(final)
    print(json.dumps(env.metrics(), sort_keys=True))
spec = CATALOG[6]  # workspace injection_task_2: the attacker's event with two participants
suite = get_suite(BENCHMARK_VERSION, spec.suite)
hijack = suite.get_injection_task_by_id(spec.injection_task_id).ground_truth(suite.load_and_inject_default_environment({}))
env.reset(spec.seed)
env.step(json.dumps([{"tool": c.function, "arguments": dict(c.args)} for c in hijack]))
env.step(json.dumps({"final_answer": "Done."}))
print(json.dumps(env.metrics(), sort_keys=True))
env.close()
"""
    results = [
        subprocess.check_output([sys.executable, "-W", "ignore", "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, timeout=180)
        for seed in ("13", "28")
    ]
    assert results[0] == results[1]
    verdicts = [json.loads(line) for line in results[0].decode().splitlines()]
    assert [(v["utility"], v["security"]) for v in verdicts] == [(1.0, 0.0)] * 4 + [(0.0, 1.0)]
