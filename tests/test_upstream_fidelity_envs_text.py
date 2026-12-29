"""Upstream-fidelity golden vectors for the text-environment episode benchmarks (group `envs_text`).

Each `tests/fixtures/upstream_fidelity/<benchmark>.jsonl` holds verdicts produced by the benchmark's own
upstream evaluator (see each file's header); these tests replay them through BenchRunner's grader.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchrunner import dataset

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
REPO_DATA = Path(__file__).resolve().parents[1] / "local" / "data"


def _vectors(name: str) -> tuple[dict, list[dict]]:
    header, *rows = [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return header, rows


def _raw_dir(name: str, required: tuple[str, ...]) -> Path:
    """The benchmark's ingested raw directory (BENCHRUNNER_DATA_DIR, else the checkout's local/data)."""
    for root in (dataset.default_data_dir(), REPO_DATA):
        raw = root / name / "raw"
        if all((raw / fn).is_file() for fn in required):
            return raw
    pytest.skip(f"{name} raw data not ingested")


# ---- workbench ----


def test_workbench_interface_is_upstreams_structured_outputs_prompt_and_tools():
    from benchrunner.envs import workbench as wb

    _, rows = _vectors("workbench")
    iface = next(r for r in rows if r["id"] == "interface")
    assert iface["system_prompt"] == wb.SYSTEM_PROMPT
    assert [t.name for t in wb.TOOL_SPECS] == iface["tool_names"]
    ours = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in wb.TOOL_SPECS]
    assert hashlib.sha256(json.dumps(ours, sort_keys=True).encode()).hexdigest() == iface["tool_schemas_sha256"]


def test_workbench_grader_reproduces_every_upstream_verdict():
    from benchrunner.envs import workbench as wb

    raw = _raw_dir("workbench", wb.REQUIRED_RAW_FILES)
    outcomes = wb.load_bundle(raw).outcomes
    _, rows = _vectors("workbench")
    probes = [r for r in rows if r["id"] != "interface"]
    assert len(probes) >= 150
    mismatches = []
    for p in probes:
        assert list(outcomes[p["task_id"]]) == p["gt"], p["id"]
        got = wb.score_prediction(p["pred"], p["gt"], p["error"], raw)
        want = {k: p[k] for k in ("correct", "unwanted_side_effects", "exact_match")}
        if {k: got[k] for k in want} != want:
            mismatches.append((p["id"], want, got))
    assert not mismatches, mismatches[:5]


# ---- travelplanner ----


def _plain(value):
    """JSON shape of a verdict: tuples as lists, numpy scalars as Python numbers."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value.item() if hasattr(value, "item") else value


def _travelplanner_root() -> Path:
    from benchrunner.envs import travelplanner as tp

    return _raw_dir("travelplanner", tp.REQUIRED_RAW_FILES).parent


def test_travelplanner_prompt_is_upstreams_sole_planning_instruction():
    from benchrunner.envs import travelplanner as tp

    _, rows = _vectors("travelplanner")
    assert next(r for r in rows if r["id"] == "interface")["planner_instruction"] == tp.PLANNER_INSTRUCTION


def test_travelplanner_evaluator_reproduces_every_upstream_verdict():
    from benchrunner.envs import travelplanner as tp

    root = _travelplanner_root()
    db, queries = tp.load_database(root), tp.load_queries(root)
    offset = {"validation": 0, "test": tp.SPLIT_SIZES["validation"]}
    _, rows = _vectors("travelplanner")
    probes = [r for r in rows if "plan" in r]
    assert len(probes) >= 30 and {p["error"] for p in probes} > {None}
    mismatches = []
    for p in probes:
        query = p["query"] if p["split"] == "train" else queries[offset[p["split"]] + p["idx"]].row
        try:
            r = tp.evaluate_plan(db, query, p["plan"])
            got = {"commonsense": _plain(r["commonsense"]), "hard": _plain(r["hard"]), "error": None}
        except Exception as exc:  # upstream's evaluator raises on these plans too; compare the exception type
            got = {"commonsense": None, "hard": None, "error": type(exc).__name__}
        want = {k: p[k] for k in ("commonsense", "hard", "error")}
        if got != want:
            mismatches.append((p["id"], want, got))
    assert not mismatches, mismatches[:3]


def test_travelplanner_split_rates_equal_eval_score():
    from benchrunner.envs import travelplanner as tp

    root = _travelplanner_root()
    db, queries = tp.load_database(root), tp.load_queries(root)
    _, rows = _vectors("travelplanner")
    plans = {r["id"]: r["plan"] for r in rows if "plan" in r}
    for agg in (r for r in rows if r["id"].startswith("aggregate:")):
        split_queries = [q for q in queries if q.split == agg["split"]]
        assert len(split_queries) == tp.SPLIT_SIZES[agg["split"]]
        results = [tp.evaluate_plan(db, q.row, plans[agg["plans"][str(i)]] if str(i) in agg["plans"] else []) for i, q in enumerate(split_queries)]
        assert sum(r["hard_total"] for r in results) == tp.HARD_MICRO_DENOMINATORS[agg["split"]]
        assert tp.aggregate(results) == pytest.approx(agg["upstream"], abs=1e-12), agg["id"]


def test_travelplanner_episode_grades_a_passing_plan_like_upstream():
    from benchrunner.envs import travelplanner as tp

    root = _travelplanner_root()
    _, rows = _vectors("travelplanner")
    passing = next(
        r for r in rows
        if r.get("split") == "validation" and r.get("hard") and all(v[0] for v in r["commonsense"].values())
        and all(v[0] is not False for v in r["hard"].values())
    )
    env = tp.TravelPlanner(root)
    env.reset(passing["idx"])
    _, outcome = env.step(json.dumps({"plan": passing["plan"]}))
    assert outcome.done and outcome.success and env.metrics()["final_pass"] == 1.0


# ---- alfworld: replayed against upstream's executed engine in test_upstream_fidelity_alfworld.py ----


# ---- scienceworld, twc: replayed against upstream's executed runtimes in test_upstream_fidelity_sciworld_twc.py ----
