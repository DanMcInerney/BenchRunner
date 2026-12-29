"""Tests for neutral diagnostics, payload hygiene, split overlaps, readiness refusals, and symmetric run labels."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner.cli import app
from benchrunner.sets.planted import planted


class _MiniEpisodeEnv:
    """Deterministic 2-step episode env for testing episode diagnostics and readiness probes."""

    def __init__(self) -> None:
        self._step = 0
        self._score = 0.0

    def reset(self, seed: int) -> br.Observation:
        self._step = 0
        self._score = 0.0
        return br.Observation(
            text=f"seed={seed}",
            menu=(br.Choice(id="best", text="Best action"), br.Choice(id="noop", text="No-op")),
            data={"seed": seed},
        )

    def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
        self._step += 1
        if choice == "best":
            self._score += 0.5
        done = self._step >= 2
        return (
            br.Observation(text=f"step={self._step}", menu=() if done else (br.Choice(id="best", text="Best"), br.Choice(id="noop", text="No-op"))),
            br.Outcome(done=done, success=(self._score >= 1.0) if done else None, reward=self._score if done else None),
        )


@pytest.mark.slow
def test_payload_hygiene_split_overlaps_effective_floor_and_diagnose(tmp_path):
    """lint_payloads, split_overlaps, effective_floor (shortcuts + climatology + episodes), and diagnose_benchmark work cleanly."""
    # 1. Payload hygiene linter catches split & private keys (including nested list-of-dicts) and allows clean payloads.
    dirty_cases = [
        br.Case(
            id="d1",
            payload={
                "evidence": "x",
                "split_hint": "dev",
                "data": {
                    "held_out": False,
                    "gold": 1,
                    "candidates": [{"sql": "SELECT 1", "votes": 5, "drafts": 2}],
                },
            },
            group="g1",
            split="dev",
        ),
        br.Case(
            id="d2",
            payload={"evidence": "x", "data": {"patterns": [1, 2], "functions": [{"name": "f", "description": "d", "parameters": {}}]}},
            group="g1",
            split="heldout",
        ),
    ]
    issues = br.lint_payloads(dirty_cases)
    assert any("payload.split_hint" in s for s in issues)
    assert any("data.held_out" in s for s in issues)
    assert any("data.gold" in s for s in issues)
    assert any("data.candidates[].votes" in s for s in issues)
    assert any("data.candidates[].drafts" in s for s in issues)
    assert any("data.patterns" in s for s in issues)
    assert not any("functions" in s for s in issues)

    # 2. Split overlap detector catches shared group and normalized content across dev vs heldout.
    g_ov, c_ov = br.split_overlaps(dirty_cases)
    assert g_ov == 1
    assert c_ov == 0  # payloads differ in `data`; identical payloads yield content_overlap == 1:
    dup_cases = [
        br.Case(id="a", payload={"evidence": "Hello  World"}, group="ga", split="dev"),
        br.Case(id="b", payload={"evidence": "hello world"}, group="gb", split="heldout"),
    ]
    assert br.split_overlaps(dup_cases) == (0, 1)

    # 3. Pathological closed benchmark with shortcut leak (`first=1.0`): effective_floor catches it!
    leaky = br.closed.benchmark(
        "leaky_diag",
        lambda _raw: planted(cases=60, seed=5, first=1.0),
        area="Audit",
        baselines={"pick_first": br.closed.code_work(lambda c: br.closed.sure(c, [0] * len(c.payload["questions"])))},
    )
    br.ingest(leaky, tmp_path)
    prof_leaky = br.diagnose_benchmark(leaky, tmp_path, workers=2)
    assert prof_leaky.ingested is True
    assert prof_leaky.effective_floor == pytest.approx(1.0)
    assert prof_leaky.effective_floor_source == "first"
    assert prof_leaky.best_code_skill is not None and prof_leaky.best_code_skill == pytest.approx(1.0)
    assert prof_leaky.best_code_effective_skill == pytest.approx(0.0)
    assert prof_leaky.group_overlap == 0 and prof_leaky.content_overlap == 0

    # 4. Binary Brier benchmark with per-source base-rate skew -> climatology & climatology:source floor!
    def read_brier(_raw: Path):
        for i in range(40):
            src = "src_a" if i < 20 else "src_b"
            # src_a: 90% Yes (18/20); src_b: 10% Yes (2/20) -> overall p_bar=0.5 (0.25), per-source Brier=0.09!
            outcome = (i % 20) < 18 if src == "src_a" else (i % 20) < 2
            yield br.closed.pair(
                f"fb-{i:02d}",
                f"Series {i} from {src}",
                [("Will it happen?", ["Yes", "No"], 0 if outcome else 1)],
                group=f"g-{i:02d}",
                data={"source": src},
                fixed=True,
            )

    def brier_grade(case: br.Case, output: Any, answer: Any) -> dict[str, float]:
        g = br.closed.grade(case, output, answer)
        return {**g, "brier": 0.5 * g["brier"]}

    b_brier = br.closed.benchmark(
        "brier_diag",
        read_brier,
        area="Forecasting",
        grade_fn=brier_grade,
        metric="brier",
        scale=br.Scale(ceiling=0.0, floor=0.25, higher_is_better=False),
    )
    br.ingest(b_brier, tmp_path)
    prof_brier = br.diagnose_benchmark(b_brier, tmp_path, workers=2)
    assert prof_brier.audit_scores["climatology"] == pytest.approx(0.25)
    assert prof_brier.audit_scores["climatology:source"] == pytest.approx(0.09)
    assert prof_brier.effective_floor == pytest.approx(0.09)
    assert prof_brier.effective_floor_source == "climatology:source"

    # 5. Episode benchmark diagnostics: runs uninformed_episode_solver + code baseline cleanly.
    b_ep = br.episode.episode_benchmark(
        "mini_ep",
        area="Sim",
        make_env=_MiniEpisodeEnv,
        mission="Pick best",
        dev=(1, 2, 3, 4, 5, 6),
        heldout=(10, 11),
        max_ticks=4,
        policies={"always_best": lambda _e, _obs: "best"},
    )
    br.ingest(b_ep, tmp_path)
    prof_ep = br.diagnose_benchmark(b_ep, tmp_path, episode_limit=4, workers=2)
    assert prof_ep.ingested is True
    assert prof_ep.effective_floor_source == "uninformed_episode"
    assert prof_ep.effective_floor is not None and 0.0 <= prof_ep.effective_floor <= 1.0
    assert len(prof_ep.baselines) == 1
    assert prof_ep.baselines[0].name == "always_best" and prof_ep.baselines[0].mean == pytest.approx(1.0)
    assert prof_ep.baselines[0].n_cases == 4
    assert prof_ep.best_code_skill == pytest.approx(1.0)

    # 6. Un-ingested & unready benchmarks never crash diagnose_benchmark.
    def _missing_dep() -> None:
        raise br.Misconfigured("optional simulator extra missing")

    b_unready = br.episode.episode_benchmark(
        "unready_ep",
        area="Sim",
        make_env=_MiniEpisodeEnv,
        mission="x",
        dev=(1,),
        heldout=(2,),
        check_ready=_missing_dep,
    )
    prof_unready = br.diagnose_benchmark(b_unready, tmp_path)
    assert prof_unready.ingested is False
    assert any("not ready" in n for n in prof_unready.notes)
    assert any("not ingested" in n for n in prof_unready.notes)

    md = br.format_diagnostics_markdown([prof_leaky, prof_brier, prof_ep, prof_unready])
    assert "leaky_diag" in md and "brier_diag" in md and "mini_ep" in md and "unready_ep" in md

    # 7. CLI `benchrunner diagnose` works in both JSON and Markdown formats.
    br.ingest(br.BENCHMARKS["planted"], tmp_path)
    cli = CliRunner()
    r_json = cli.invoke(app, ["diagnose", "planted", "--format", "json", "--no-baselines", "--data", str(tmp_path)])
    assert r_json.exit_code == 0, r_json.output
    docs = json.loads(r_json.output)
    assert len(docs) == 1 and docs[0]["benchmark"] == "planted" and docs[0]["ingested"] is True

    r_md = cli.invoke(app, ["diagnose", "planted", "--format", "markdown", "--no-baselines", "--data", str(tmp_path)])
    assert r_md.exit_code == 0, r_md.output
    assert "| area | benchmark |" in r_md.output and "planted" in r_md.output


def test_build_plan_catches_check_ready_misconfigured(tmp_path):
    """build_plan turns check_ready() Misconfigured into a durable Refusal."""
    def _fail_ready() -> None:
        raise br.Misconfigured("requires optional extra 'games'")

    b_blocked = br.episode.episode_benchmark(
        "blocked_sim",
        area="Games",
        make_env=_MiniEpisodeEnv,
        mission="play",
        dev=(1, 2),
        heldout=(3,),
        check_ready=_fail_ready,
    )
    b_closed = br.closed.benchmark("ok_closed", lambda _raw: planted(cases=10, seed=9), area="Test")
    br.ingest(b_closed, tmp_path)
    dev_cases = br.dataset.cases(tmp_path / "ok_closed", split="dev")
    assert len(dev_cases) >= 2

    # Strict manifest rejects removed legacy `curation_sha256` field (zero backcompat shims).
    legacy = json.loads((tmp_path / "ok_closed" / br.dataset.MANIFEST).read_text(encoding="utf-8"))
    legacy["curation_sha256"] = "deadbeef" * 8
    with pytest.raises(ValueError, match="curation_sha256"):
        br.Manifest.model_validate(legacy)

    solver = br.FunctionSolver(
        name="all-kinds",
        closed_fn=lambda c, r: br.SolveResult(output={"probs": []}),
        episode_fn=lambda c, e, m, q, mt: br.SolveResult(output={}),
    )
    sels = [
        br.Selection(b_blocked, tmp_path / "blocked_sim", tmp_path / "out" / "blocked_sim", split="dev"),
        br.Selection(b_closed, tmp_path / "ok_closed", tmp_path / "out" / "ok_closed", split="dev"),
    ]
    plan = br.build_plan(sels, solver=solver)
    assert len(plan.refusals) == 1
    assert plan.refusals[0].benchmark == "blocked_sim"
    assert "requires optional extra 'games'" in plan.refusals[0].reason
    assert plan.refusals[0].remedy
    assert len(plan.coordinates) == len(dev_cases)


def test_diagnose_generate_and_classification_climatology(tmp_path):
    """diagnose handles generate tasks and imbalanced classification climatology cleanly."""
    b_gen = br.generate.benchmark(
        "gen_diag",
        lambda _raw: [br.generate.pair(f"g-{i:02d}", f"Compute {i}+1", str(i + 1), split="dev") for i in range(8)],
        area="Math",
    )
    br.ingest(b_gen, tmp_path)
    prof_gen = br.diagnose_benchmark(b_gen, tmp_path)
    assert prof_gen.ingested is True and prof_gen.effective_floor == pytest.approx(0.0)
    assert prof_gen.effective_floor_source == "scale_floor" and prof_gen.option_width_min is None

    def read_imb(_raw: Path):
        for i in range(20):
            yield br.closed.pair(f"c-{i:02d}", f"Text {i}", [("True?", ["Yes", "No"], 0 if i < 16 else 1)], fixed=True)

    b_imb = br.closed.benchmark("imb_cls", read_imb, area="Test")
    br.ingest(b_imb, tmp_path)
    prof_imb = br.diagnose_benchmark(b_imb, tmp_path)
    assert prof_imb.audit_scores["climatology"] == pytest.approx(0.8)
    assert prof_imb.effective_floor is not None and prof_imb.effective_floor >= 0.8 - 1e-9


def test_symmetric_run_labels_in_compare(tmp_path):
    """Colliding run paths expand symmetrically in compare (`table`), with `#1/#2` only for identical paths."""
    from benchrunner.benchmark import _run_labels

    # Deep nested collisions expand symmetrically by +1 parent together!
    assert _run_labels(
        [Path("runs/bench_s1/rsi_audit/spider"), Path("runs/bench_s2/rsi_audit/spider")]
    ) == ["bench_s1/rsi_audit/spider", "bench_s2/rsi_audit/spider"]

    # Only colliding subgroup expands; distinct siblings stay minimal.
    assert _run_labels(
        [Path("runs/x/a/spider"), Path("runs/y/a/spider"), Path("runs/z/b/spider"), Path("runs/w/medxpert")]
    ) == ["x/a/spider", "y/a/spider", "b/spider", "medxpert"]

    # Literally identical paths get deterministic #1/#2 suffix.
    assert _run_labels([Path("runs/a/spider"), Path("runs/a/spider")]) == ["runs/a/spider#1", "runs/a/spider#2"]

    # End-to-end check in `benchmark.table`!
    br.ingest(br.BENCHMARKS["planted"], tmp_path)
    p_dir = tmp_path / "planted"
    r1 = tmp_path / "runs" / "bench_s1" / "rsi_audit" / "planted"
    r2 = tmp_path / "runs" / "bench_s2" / "rsi_audit" / "planted"
    br.run_portfolio([br.Selection(br.BENCHMARKS["planted"], p_dir, r1, split="dev", limit=6)], br.benchmark.impostor_solver("first"), workers=2)
    br.run_portfolio([br.Selection(br.BENCHMARKS["planted"], p_dir, r2, split="dev", limit=6)], br.benchmark.impostor_solver("longest"), workers=2)

    tbl = br.benchmark.table(br.BENCHMARKS["planted"], p_dir, [r1, r2])
    assert "bench_s1/rsi_audit/planted" in tbl
    assert "bench_s2/rsi_audit/planted" in tbl
    assert str(tmp_path) not in tbl


def test_diagnose_keeps_the_pinned_provenance_class_when_the_scorer_carries_a_note(tmp_path):
    """Every adapter states its remaining departures in `scorer_note`; that does not make an upstream call local."""
    pin = br.UpstreamPin(provenance=br.ProvenanceClass.UPSTREAM_CALLED, repo="acme/eval", commit="a" * 40, scorer_symbol="eval.py::score")
    bench = dataclasses.replace(
        br.generate.benchmark("noted", lambda _raw: [br.generate.pair(f"n-{i}", f"Say {i}.", str(i)) for i in range(4)], upstream=pin),
        scorer_note="Runs upstream's scorer; decoding settings are not imposed.",
    )
    br.ingest(bench, tmp_path)
    profile = br.diagnose_benchmark(bench, tmp_path, run_baselines=False, workers=1)
    assert profile.upstream_provenance == "upstream_called"
    assert bench.scorer_note in profile.notes
