"""Every upstream benchmark carries golden vectors captured from its upstream evaluator.

The files under `tests/fixtures/upstream_fidelity/` are the implementation-independent evidence that an
adapter scores the way its upstream does: verdicts produced by upstream's own scorer (or, where that
cannot run, written from the rule as read and labelled so), which the per-group fidelity tests replay
through our grader. Requiring one file per benchmark, tied to the repository and commit the adapter
pins, means an adapter cannot be registered, and a pin cannot be moved, without renewing the evidence.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

import benchrunner as br

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
HEADER_KEYS = {"benchmark", "upstream_repo", "upstream_commit", "scorer_symbol", "evidence", "produced_by"}
UPSTREAM_BENCHMARKS = sorted(name for name, bench in br.BENCHMARKS.items() if bench.upstream is not None and bench.upstream.upstream)


def _rows(name: str) -> list[dict]:
    path = FIXTURES / f"{name}.jsonl"
    assert path.is_file(), f"{name}: no golden vectors at {path.relative_to(Path(__file__).parent)}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("name", UPSTREAM_BENCHMARKS)
def test_benchmark_has_golden_vectors_tied_to_its_upstream_pin(name):
    header, *probes = _rows(name)
    pin = br.BENCHMARKS[name].upstream

    assert set(header) >= HEADER_KEYS, f"{name}: header lacks {sorted(HEADER_KEYS - set(header))}"  # extra keys: run settings a replay reads
    assert header["benchmark"] == name
    assert (header["upstream_repo"], header["upstream_commit"]) == (pin.repo, pin.commit)
    assert header["evidence"] in ("executed", "read")
    assert header["scorer_symbol"].strip() and header["produced_by"].strip()
    revision = br.BENCHMARKS[name].environment_revision
    if revision or "environment_revision" in header:
        assert revision and header.get("environment_revision") == revision, f"{name}: renew environment evidence"
        filename, test = header["transition_test"].split("::")
        assert Path(filename).name == filename and filename.startswith("test_") and test.startswith("test_")
        tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        assert any(isinstance(node, ast.FunctionDef) and node.name == test for node in tree.body), f"{name}: missing transition test"
    assert probes, f"{name}: the golden-vector file has a header but no probes"
    ids = [probe["id"] for probe in probes]
    assert len(set(ids)) == len(ids), f"{name}: duplicate probe ids"


def test_no_golden_vectors_are_left_behind_for_unregistered_benchmarks():
    assert sorted(path.stem for path in FIXTURES.glob("*.jsonl")) == UPSTREAM_BENCHMARKS
