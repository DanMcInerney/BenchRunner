"""Standalone core tests for BenchRunner (zero dependency on Instinct)."""

from __future__ import annotations

import ast
import dataclasses
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import benchrunner as br
from benchrunner.sets.planted import planted


@pytest.mark.slow
def test_cli_lists_benchmarks_without_lichess_extras(tmp_path):
    # Import the registry from scratch, even when the dev environment has every extra.
    script = """
import sys
sys.modules.update(chess=None, pyarrow=None)
from benchrunner.cli import app
app()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, "list", "--data", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "| lichess | episode |" in result.stdout


@pytest.mark.slow
def test_zero_instinct_imports_anywhere_in_benchrunner():
    """BenchRunner must remain 100% independent of `instinct`."""
    src = Path(__file__).resolve().parents[1] / "src" / "benchrunner"
    offenders: list[str] = []
    for path in sorted(src.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "instinct" or alias.name.startswith("instinct."):
                        offenders.append(f"{path.relative_to(src)}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and (node.module == "instinct" or node.module.startswith("instinct.")):
                offenders.append(f"{path.relative_to(src)}: from {node.module}")
    assert offenders == []


PUBLIC_ROOTS = {"LICENSE", "README.md", "AGENTS.md", "docs", "assets", "pyproject.toml", "src", "suites", ".agents", "scripts"}


def _public_files(root: Path) -> set[Path]:
    # Keep local notes out of release checks, even beside the public guides.
    if (root / ".git").exists():
        names = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *PUBLIC_ROOTS], cwd=root, text=True
        )
        return {root / name for name in names.split("\0") if name and (root / name).is_file()}
    # Source archives have no Git metadata.
    files = set()
    for name in PUBLIC_ROOTS:
        target = root / name
        if target.is_file():
            files.add(target)
        else:
            files.update(p for p in target.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return files


def test_public_documentation_links_resolve():
    root = Path(__file__).resolve().parents[1]
    files = _public_files(root)
    for doc in files:
        if doc.suffix != ".md":
            continue
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            path = link.partition("#")[0]
            if not path or "://" in path:
                continue
            destination = (doc.parent / path).resolve()
            assert destination in files and destination.is_file(), f"{doc.relative_to(root)} links to missing or private {link}"


def test_repository_hygiene_no_personal_paths_or_legacy_references():
    """Code, scripts, docs, and skills contain no personal paths or legacy `instinct` references."""
    repo_root = Path(__file__).resolve().parents[1]
    for required in PUBLIC_ROOTS - {"scripts"}:
        assert (repo_root / required).exists()
    assert (repo_root / ".agents" / "skills" / "bench-architect").is_dir()
    forbidden = (
        ("personal home path", re.compile(r"(/home/|/Users/|C:\\Users\\)", re.IGNORECASE)),
        ("personal ~/robotics or ~/repos path", re.compile(r"~/(robotics|repos)\b", re.IGNORECASE)),
        (
            "implicit Path.home() personal directory",
            re.compile(r"""Path\.home\(\)\s*/\s*["'](robotics|repos)["']""", re.IGNORECASE),
        ),
        ("legacy instinct reference", re.compile(r"instinct", re.IGNORECASE)),
    )
    offenders: list[str] = []
    for path in _public_files(repo_root):
        rel = path.relative_to(repo_root)
        if path.suffix in {".pyc", ".gif", ".mp4"}:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for label, pattern in forbidden:
                if pattern.search(line):
                    offenders.append(f"{rel}:{lineno}: {label}: {line.strip()}")
    assert offenders == []


def test_default_data_dir_and_robotics_runtimes_ignore_personal_host_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Data dir and external robotics runtimes rely solely on explicit env vars/active venv, never personal host dirs."""
    from benchrunner.envs import libero as libero_env
    from benchrunner.envs import rtb as rtb_env

    fake_home = tmp_path / "home"
    (fake_home / ".cache" / "instinct" / "benchmarks").mkdir(parents=True)
    for personal_parent in ("robotics", "repos"):
        rtb_root = fake_home / personal_parent / "robotaskbench"
        (rtb_root / "suites" / "standard").mkdir(parents=True)
        (rtb_root / "suites" / "standard" / "manifest.json").write_text("{}", encoding="utf-8")
        (rtb_root / ".venv" / "bin").mkdir(parents=True)
        (rtb_root / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    (fake_home / "robotics" / "libero-env" / "bin").mkdir(parents=True)
    (fake_home / "robotics" / "libero-env" / "bin" / "python").write_text("", encoding="utf-8")
    (fake_home / "robotics" / "LIBERO" / "libero" / "libero" / "bddl_files").mkdir(parents=True)

    monkeypatch.setenv("HOME", str(fake_home))
    for var in ("BENCHRUNNER_DATA_DIR", "RTB_REPO", "RTB_PYTHON", "LIBERO_ROOT", "LIBERO_PYTHON"):
        monkeypatch.delenv(var, raising=False)

    # 1. `default_data_dir()` never falls back to `~/.cache/instinct/benchmarks`.
    assert br.dataset.default_data_dir() == fake_home / ".cache" / "benchrunner" / "benchmarks"
    custom_env_dir = tmp_path / "env_data"
    monkeypatch.setenv("BENCHRUNNER_DATA_DIR", str(custom_env_dir))
    assert br.dataset.default_data_dir() == custom_env_dir
    ctx_dir = tmp_path / "ctx_data"
    with br.dataset.using_data_dir(ctx_dir):
        assert br.dataset.default_data_dir() == ctx_dir

    # 2. `rtb` and `libero` refuse implicit `~/robotics` / `~/repos` directories when env vars are unset,
    #    while `estimated_trial_weight` remains purely declarative without probing host runtimes.
    monkeypatch.setattr(rtb_env, "has_module", lambda _name: False)
    monkeypatch.setattr(libero_env, "has_module", lambda _name: False)
    with pytest.raises(br.Misconfigured):
        rtb_env.resolve_runtime()
    with pytest.raises(br.Misconfigured):
        libero_env.resolve_runtime()
    assert br.pool.estimated_trial_weight(br.BENCHMARKS["rtb"]) > br.pool.estimated_trial_weight(br.BENCHMARKS["dm_control"])
    assert br.pool.estimated_trial_weight(br.BENCHMARKS["libero"]) > br.pool.estimated_trial_weight(br.BENCHMARKS["dm_control"])

    # 3. Explicit env vars resolve cleanly (including `RTB_REPO` with its own `.venv` or explicit `RTB_PYTHON`).
    explicit_rtb = tmp_path / "ext_rtb"
    (explicit_rtb / "suites" / "standard").mkdir(parents=True)
    (explicit_rtb / "suites" / "standard" / "manifest.json").write_text("{}", encoding="utf-8")
    (explicit_rtb / ".venv" / "bin").mkdir(parents=True)
    rtb_py = explicit_rtb / ".venv" / "bin" / "python"
    rtb_py.write_text("", encoding="utf-8")
    monkeypatch.setenv("RTB_REPO", str(explicit_rtb))
    assert rtb_env.resolve_runtime() == (rtb_py, explicit_rtb)
    with pytest.raises(br.Misconfigured, match="differs from the pin"):
        rtb_env.check_ready()
    alt_rtb_py = tmp_path / "alt_rtb_python"
    alt_rtb_py.write_text("", encoding="utf-8")
    monkeypatch.setenv("RTB_PYTHON", str(alt_rtb_py))
    assert rtb_env.resolve_runtime() == (alt_rtb_py, explicit_rtb)

    explicit_libero_py = tmp_path / "ext_libero_venv" / "bin" / "python"
    explicit_libero_py.parent.mkdir(parents=True)
    explicit_libero_py.write_text("", encoding="utf-8")
    monkeypatch.setenv("LIBERO_PYTHON", str(explicit_libero_py))
    assert libero_env.resolve_runtime() == (explicit_libero_py, None)
    explicit_libero_root = tmp_path / "ext_libero_repo"
    (explicit_libero_root / "libero" / "libero" / "bddl_files").mkdir(parents=True)
    monkeypatch.setenv("LIBERO_ROOT", str(explicit_libero_root))
    assert libero_env.resolve_runtime() == (explicit_libero_py, explicit_libero_root)
    libero_env.check_ready()


def test_registry_covers_twelve_areas_equally():
    balanced = [br.BENCHMARKS[name] for name in br.SUITES["balanced24"]]
    assert len(balanced) == 24
    assert len({b.name for b in balanced}) == 24
    assert all(br.source_mode(b) == "fetch" for b in balanced)
    counts = Counter(b.area for b in balanced)
    assert len(counts) >= 12
    assert {b.task_kind for b in balanced} == set(br.TaskKind)
    # Popular suite spans all 4 TaskKinds (ungated); full registry has 108 real benchmarks spanning all 4 TaskKinds and 0 manual.
    popular = [br.BENCHMARKS[name] for name in br.SUITES["popular"]]
    assert len(popular) == 12
    assert {b.task_kind for b in popular} == set(br.TaskKind)
    all_real = [b for k, b in br.BENCHMARKS.items() if k != "planted"]
    assert len(all_real) == 108
    assert {b.task_kind for b in all_real} == set(br.TaskKind)
    assert all(br.source_mode(b) != "manual" for b in all_real)


def test_run_never_sees_answers_and_survives_key_deletion(tmp_path):
    marked = br.closed.benchmark(
        "marked",
        lambda _raw: ((case, {"answers": ans, "marker": f"SECRET-{case.id}"}) for case, ans in planted(cases=30, seed=1)),
    )
    br.ingest(marked, tmp_path)
    directory = tmp_path / "marked"
    assert "SECRET-" in (directory / br.dataset.KEY).read_text()
    assert "SECRET-" not in (directory / br.dataset.ITEMS).read_text()

    seen_payloads: list[str] = []

    def _solve(case: br.Case, _root: Path) -> br.SolveResult:
        seen_payloads.append(json.dumps(case.payload))
        return br.SolveResult(output={"probs": [[1.0 / len(q["options"])] * len(q["options"]) for q in case.payload["questions"]], "declined": []})

    solver = br.FunctionSolver(name="spy", closed_fn=_solve)
    assert br.run_portfolio([br.Selection(marked, directory, tmp_path / "run_dev", split="dev")], solver, workers=4)[marked.name].complete
    assert seen_payloads and not any("SECRET-" in s for s in seen_payloads)
    assert "SECRET-" not in (tmp_path / "run_dev" / "records.jsonl").read_text()

    (directory / br.dataset.KEY).unlink()
    assert br.run_portfolio([br.Selection(marked, directory, tmp_path / "run_held", split="heldout")], solver, workers=4)[marked.name].complete
    with pytest.raises(FileNotFoundError):
        br.judged(marked, directory, tmp_path / "run_held")


def test_split_isolation_groups_and_duplicates(tmp_path):
    pairs = [(dataclasses.replace(case, group=f"doc-{i // 4}"), ans) for i, (case, ans) in enumerate(planted(cases=120, seed=2))]
    for case, ans in pairs[:10]:
        loud = {"evidence": case.payload["evidence"].upper().replace("\n", "\n  "), "questions": case.payload["questions"]}
        pairs.append((br.Case(id=f"dup-{case.id}", payload=loud, group=f"mirror-{case.id}"), ans))
    m1 = br.dataset.write(tmp_path / "one", "x", pairs)
    m2 = br.dataset.write(tmp_path / "two", "x", list(reversed(pairs)))
    assert m1.items_sha256 == m2.items_sha256
    assert m1.copies == 10
    dev_groups = {c.group for c in br.dataset.cases(tmp_path / "one", split="dev")}
    held_groups = {c.group for c in br.dataset.cases(tmp_path / "one", split="heldout")}
    assert dev_groups.isdisjoint(held_groups)


def test_runner_resume_mend_faults_and_patience(tmp_path):
    bench = br.closed.benchmark("tiny", lambda _raw: planted(cases=20, seed=3))
    br.ingest(bench, tmp_path)
    cases = br.dataset.cases(tmp_path / "tiny", split="dev")
    rec_file = tmp_path / "records.jsonl"
    calls: list[str] = []

    def first_pass(case: br.Case) -> br.SolveResult:
        calls.append(case.id)
        if case.id == cases[0].id:
            raise br.Declined("refused")
        if case.id == cases[1].id:
            raise br.Unavailable("transient network error")
        return br.SolveResult(output={"probs": [[1.0 / len(q["options"])] * len(q["options"]) for q in case.payload["questions"]], "declined": []})

    t1 = br.engine.run_stream(cases, first_pass, rec_file, workers=2, patience=10)
    assert not t1.complete
    assert t1.ended[br.Status.DECLINED] == 1
    assert t1.ended[br.Status.UNANSWERED] == 1

    # Corrupt trailing half-line and verify _mend + resume only re-asks the UNANSWERED case.
    with open(rec_file, "a") as fh:
        fh.write('{"case": "partial_corrupt')
    calls.clear()
    def second_pass(c: br.Case) -> br.SolveResult:
        calls.append(c.id)
        return br.SolveResult(output={"probs": [[1.0 / len(q["options"])] * len(q["options"]) for q in c.payload["questions"]], "declined": []})

    t2 = br.engine.run_stream(cases, second_pass, rec_file, workers=2)
    assert t2.complete
    assert calls == [cases[1].id]

    # Misconfigured aborts immediately with Stopped.
    def bad_cfg(_c: br.Case) -> br.SolveResult:
        raise br.Misconfigured("bad api key")

    with pytest.raises(br.Stopped, match="misconfigured"):
        br.engine.run_stream(cases, bad_cfg, tmp_path / "bad.jsonl", workers=1)


def test_case_id_leak_detector_catches_suffix_leak():
    leaky_cases = []
    leaky_ans = {}
    clean_cases = []
    clean_ans = {}
    for i in range(80):
        y = i % 2
        c1, a1 = br.closed.pair(f"storm-{i:03d}-{'ab'[y]}", f"obs {i}", [("RI?", ["Yes", "No"], y)], fixed=True)
        leaky_cases.append(c1)
        leaky_ans[c1.id] = a1
        c2, a2 = br.closed.pair(f"storm-{i:03d}", f"obs {i}", [("RI?", ["Yes", "No"], y)], fixed=True)
        clean_cases.append(c2)
        clean_ans[c2.id] = a2
    assert br.audit.case_id_leaks(leaky_cases, leaky_ans)
    assert br.audit.case_id_leaks(clean_cases, clean_ans) == []


def test_graded_worth_and_upstream_metrics(tmp_path):
    def read(_raw):
        for i in range(20):
            worth_vec = [1.0, 1.0, 0.0, 0.0] if i % 2 == 0 else [0.0, 0.0, 1.0, 0.0]
            yield br.closed.pair(f"g-{i}", f"case {i}", [("pick", ["a", "bb", "ccc", "dddd"], worth_vec)], fixed=True)

    b = br.closed.benchmark("graded", read)
    br.ingest(b, tmp_path)
    checks = br.check(b, tmp_path / "graded", tmp_path / "scratch", workers=4)
    assert all(c.passed for c in checks), checks


def test_episode_zero_reward_and_portfolio_equal_area_weight(tmp_path):
    class ZeroRewardEnv:
        def reset(self, seed: int) -> br.Observation:
            return br.Observation(text=f"seed {seed}", menu=(br.Choice(id="go", text="go"),))

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            return br.Observation(text="done", menu=()), br.Outcome(reward=0.0, success=True, done=True)

    ep_b = br.episode.episode_benchmark(
        "zero",
        area="Area One",
        make_env=ZeroRewardEnv,
        mission="finish",
        dev=(0, 1),
        heldout=(2,),
        policies={"always": lambda _e, obs: obs.menu[0].id},
    )
    br.ingest(ep_b, tmp_path)
    out = tmp_path / "runs" / "zero"
    br.run_portfolio([br.Selection(ep_b, tmp_path / "zero", out, split="dev", baseline="always")], None, workers=2)
    sc = br.judged(ep_b, tmp_path / "zero", out)
    assert sc.metrics["score"].mean == pytest.approx(0.0)
    assert sc.metrics["success"].mean == pytest.approx(1.0)

    # Equal-area weighting: 2 benchmarks in Area A (score 1.0) + 1 benchmark in Area B (score 0.0) => 0.50.
    r1 = br.PortfolioRow("Area A", "a1", "score", sc, br.Scale(floor=0.0, ceiling=1.0))
    sc_hi = dataclasses.replace(sc, metrics={"score": br.Estimate(1.0, 1.0, 1.0, 2)})
    summary = br.portfolio_summary([r1, br.PortfolioRow("Area B", "b1", "score", sc_hi), br.PortfolioRow("Area B", "b2", "score", sc_hi)])
    assert summary["macro_skill"] == pytest.approx(0.5)


def test_multi_answer_brier_bits_and_m5_plateau_continuity():
    """Multi-1.0 credit vectors score total accepted mass; M5 inverse CDF is continuous across flat plateaus."""
    from benchrunner.sets.m5 import _decode_quantiles
    from benchrunner.sets.mmlu_pro import upstream_options

    # 1. Multi-answer credit (e.g. Lichess dual mates / MedCalc ±5% tolerance bins).
    c, key = br.closed.pair("multi", "ev", [("pick", ["a", "b", "c", "d"], [0.0, 1.0, 1.0, 0.0])], fixed=True)
    # Putting 0.95 on the SECOND valid option (index 2) must score nearly 0 brier/bits, NOT penalize against argmax (index 1).
    g = br.closed.grade(c, {"probs": [[0.02, 0.01, 0.95, 0.02]]}, key)
    assert g["correct"] == pytest.approx(1.0)
    assert g["brier"] < 0.01 and g["bits"] < 0.1

    # 2. M5 midpoint inverse CDF continuity across a flat 0.5 plateau.
    thresholds = [5.0, 15.0, 30.0, 60.0, 110.0, 180.0, 295.0]
    q_flat, kl_flat = _decode_quantiles(thresholds, [[0.5, 0.5]] * len(thresholds), 0.0, 350.0)
    q_tilt, _ = _decode_quantiles(
        thresholds,
        [[0.5 + 1e-6 * (3 - j), 0.5 - 1e-6 * (3 - j)] for j in range(len(thresholds))],
        0.0,
        350.0,
    )
    assert kl_flat == pytest.approx(0.0)
    assert q_flat[4] == pytest.approx(60.0, abs=1e-6)  # median threshold (index 3 of 7), NOT 295.0!
    assert q_flat == pytest.approx(q_tilt, abs=1e-3)

    # 3. MMLU-Pro drops "N/A" padding exactly as upstream's `preprocess` does: an exact match only, order kept.
    assert upstream_options({"options": ["Alpha", "N/A", "Beta", " N/A", "n/a", "N/A"]}) == ["Alpha", "Beta", " N/A", "n/a"]


def test_case_split_private_aux_stratification_and_honest_portfolio_floor(tmp_path):
    """Case.split & Case.aux never leak into items.jsonl; banded slices stratify proportionally; portfolio uses audit.floor."""

    def read(_raw: Path):
        for i in range(40):
            band = f"cls-{i % 4}"
            yield br.closed.pair(
                f"ex-{i:02d}",
                f"evidence {i}",
                [("Yes or no?", ["Yes", "No"], i % 2)],
                group=f"g-{i:02d}",
                split="dev" if i < 20 else "heldout",
                aux={"secret_score": [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0]},
                band=band,
                fixed=True,
            )

    def aux_baseline(case: br.Case, aux: dict[str, object]) -> dict[str, object]:
        return br.closed.leaning(case, [aux["secret_score"]])

    bench = br.closed.benchmark("cleanbench", read, area="Test", baselines={"ref": br.closed.aux_work(aux_baseline)})
    m1 = br.ingest(bench, tmp_path)
    items_text = (tmp_path / "cleanbench" / br.dataset.ITEMS).read_text()
    assert "secret_score" not in items_text and "split_hint" not in items_text
    assert (tmp_path / "cleanbench" / br.dataset.AUX).is_file()

    # Input-order invariance holds even with stratified ordering.
    m2 = br.dataset.write(tmp_path / "rev", "cleanbench", list(reversed(list(read(tmp_path)))))
    assert m1.items_sha256 == m2.items_sha256

    # Small limit=8 on dev (20 items across 4 bands of 5) hits exact 2 per band.
    dev8 = br.dataset.cases(tmp_path / "cleanbench", split="dev", limit=8)
    ans = br.dataset.key(tmp_path / "cleanbench")
    band_counts = Counter(ans[c.id]["band"] for c in dev8)
    assert set(band_counts.values()) == {2}, band_counts

    # Private aux baseline works cleanly via launch() without aux ever entering Case.payload.
    out_b = tmp_path / "run_base"
    br.run_portfolio([br.Selection(bench, tmp_path / "cleanbench", out_b, split="dev", limit=8, baseline="ref")], None, workers=2)
    sc_b = br.judged(bench, tmp_path / "cleanbench", out_b)
    assert sc_b.metrics["correct"].mean == pytest.approx(1.0)

    # Portfolio floor uses `audit.floor` (including shortcut leaks), matching score.report().
    leaky = br.closed.benchmark("leaky", lambda _raw: planted(cases=80, seed=4, first=1.0), area="Leak")
    br.ingest(leaky, tmp_path)
    sel = br.Selection(leaky, tmp_path / "leaky", tmp_path / "run_leaky", split="dev", limit=40)
    br.run_portfolio([sel], br.benchmark.impostor_solver("first"), workers=4)
    (row,) = br.portfolio_rows([sel])
    assert row.floor is not None and row.floor > 0.65
    assert row.scale.skill(row.scored.metrics["correct"].mean, row.floor) == pytest.approx(0.0, abs=1e-6)

    # Every real benchmark in registry declares an UpstreamPin.
    missing_pin = [k for k, b in br.BENCHMARKS.items() if k != "planted" and b.upstream is None]
    assert missing_pin == []


def test_scale_normalize_preserves_brier_strict_propriety_and_below_floor_gradient():
    """Scale.normalize maps natural domain [domain_worst, ceiling] -> [0, 1] without clamping at skill floor."""
    # 1. Brier strict propriety on forecastbench (worst=1.0, floor=0.25, ceiling=0.0).
    for name in ("forecastbench",):
        sc = br.BENCHMARKS[name].scale
        assert sc.domain_worst == pytest.approx(1.0)
        assert sc.floor == pytest.approx(0.25)
        assert sc.ceiling == pytest.approx(0.0)
        assert sc.normalize(0.0) == pytest.approx(1.0)
        assert sc.normalize(0.25) == pytest.approx(0.75)
        assert sc.normalize(0.50) == pytest.approx(0.50)
        assert sc.normalize(1.0) == pytest.approx(0.0)
        # Strict gradient continues past chance floor=0.25 (never flat 0.0 above 0.25).
        assert sc.normalize(0.30) > sc.normalize(0.60) > sc.normalize(0.95) > sc.normalize(1.0)
        # skill() remains anchored at floor=0.25.
        assert sc.skill(0.25) == pytest.approx(0.0)
        assert sc.skill(0.0) == pytest.approx(1.0)

        # True probability p=0.55: expected normalized Brier E[1 - (q - Y)^2] is uniquely maximized at q=0.55.
        p_true = 0.55

        def _expected_norm(q: float, s: br.Scale = sc, p: float = p_true) -> float:
            return p * s.normalize((q - 1.0) ** 2) + (1.0 - p) * s.normalize((q - 0.0) ** 2)

        truthful = _expected_norm(p_true)
        for bad_q in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
            assert truthful > _expected_norm(bad_q), f"{name}: q={bad_q} beat truthful p={p_true}"

    # 2. Higher-is-better benchmarks with floor > domain_worst retain strict below-floor gradient.
    signed = br.Scale(ceiling=100.0, floor=0.0, worst=-100.0, higher_is_better=True)
    assert signed.domain_worst == pytest.approx(-100.0)
    assert signed.normalize(-100.0) == pytest.approx(0.0)
    assert signed.normalize(-50.0) == pytest.approx(0.25)
    assert signed.normalize(0.0) == pytest.approx(0.50)
    assert signed.normalize(100.0) == pytest.approx(1.0)
    assert signed.skill(0.0) == pytest.approx(0.0)

    drv = br.BENCHMARKS["driving"].scale
    assert drv.domain_worst == pytest.approx(0.0)
    assert drv.normalize(0.20) == pytest.approx(0.20)
    assert drv.normalize(0.51) == pytest.approx(0.51)
    assert drv.normalize(0.10) < drv.normalize(0.40) < drv.normalize(0.51)

    ac = br.BENCHMARKS["agentclinic"].scale
    assert ac.domain_worst == pytest.approx(0.0)
    assert ac.normalize(0.05) == pytest.approx(0.05)

    disp = br.BENCHMARKS["dispatch"].scale
    assert disp.domain_worst == pytest.approx(-100.0)
    assert disp.normalize(-100.0) == pytest.approx(0.0)
    assert disp.normalize(-50.0) < disp.normalize(-1.0) < disp.normalize(0.0) < disp.normalize(10.0)
    assert disp.normalize(10.0) == pytest.approx(1.0)

    m5 = br.BENCHMARKS["m5"].scale
    assert m5.domain_worst == float("inf")
    assert m5.normalize(0.0) == pytest.approx(1.0)
    assert 0 < m5.normalize(6.2) < m5.normalize(1.0) < m5.normalize(0.4) < 1.0

    # 3. Non-finite and flat-span edge handling.
    hi = br.Scale(ceiling=1.0, worst=0.0, higher_is_better=True)
    lo = br.Scale(ceiling=0.0, worst=1.0, higher_is_better=False)
    assert hi.normalize(float("nan")) == 0.0
    assert lo.normalize(float("nan")) == 0.0
    assert hi.normalize(float("inf")) == 1.0 and hi.normalize(float("-inf")) == 0.0
    assert lo.normalize(float("-inf")) == 1.0 and lo.normalize(float("inf")) == 0.0
    flat_hi = br.Scale(ceiling=0.5, worst=0.5, higher_is_better=True)
    assert flat_hi.normalize(0.5) == 1.0 and flat_hi.normalize(0.4) == 0.0
    flat_lo = br.Scale(ceiling=0.5, worst=0.5, higher_is_better=False)
    assert flat_lo.normalize(0.5) == 1.0 and flat_lo.normalize(0.6) == 0.0

    # 4. Every registered benchmark has a coherent natural domain bound relative to ceiling and floor.
    for bname, bench in br.BENCHMARKS.items():
        sc = bench.scale
        if sc.higher_is_better:
            assert sc.domain_worst < sc.ceiling, f"{bname}: {sc}"
            if sc.floor is not None:
                assert sc.domain_worst <= sc.floor < sc.ceiling, f"{bname}: {sc}"
        else:
            assert sc.domain_worst > sc.ceiling, f"{bname}: {sc}"
            if sc.floor is not None:
                assert sc.domain_worst >= sc.floor > sc.ceiling, f"{bname}: {sc}"


def test_unified_tie_aware_helpers_and_multilabel_parity():
    """Shared tie-aware helpers keep per-case positive_share F1 and upstream.multilabel_f1 identical on ties."""
    assert br.closed.top_indices([0.5, 0.5]).tolist() == [0, 1]
    assert br.closed.top_indices(None).tolist() == []
    assert br.closed.top_indices([float("nan"), float("nan")]).tolist() == []
    assert br.closed.tie_weights([0.5, 0.5]).tolist() == pytest.approx([0.5, 0.5])
    assert br.closed.tie_weights([0.2, 0.4, 0.4]).tolist() == pytest.approx([0.0, 0.5, 0.5])
    assert br.closed.positive_share([0.5, 0.5]) == pytest.approx(0.5)
    assert br.closed.positive_share([0.6, 0.4]) == pytest.approx(1.0)
    assert br.closed.positive_share([0.4, 0.6]) == pytest.approx(0.0)
    assert br.closed.positive_share(None) == pytest.approx(0.0)

    def _per_case_f1(case: br.Case, output: dict | None, key: object) -> float:
        gold = br.closed.answers_of(key)
        _, preds = br.closed.grade_with_predictions(case, output, key)
        said = [br.closed.positive_share(row) for row in preds]
        marked = [float(a == 0) for a in gold]
        total = sum(said) + sum(marked)
        return 2.0 * sum(s * m for s, m in zip(said, marked, strict=True)) / total if total else 1.0

    # 19-class multi-label case: first 3 labels positive (0), remaining 16 negative (1).
    classes = tuple(f"class-{i:02d}" for i in range(19))
    qs = [(f"Has {name}?", ["Yes", "No"], 0 if i < 3 else 1) for i, name in enumerate(classes)]
    case, key = br.closed.pair("patch-tie", "multi-label item", qs, fixed=True)

    # Uniform [0.5, 0.5] predictions: single-case per-case positive_share F1 matches analytical expectation.
    tied_out = {"probs": [[0.5, 0.5]] * len(classes)}
    g_tied = _per_case_f1(case, tied_out, key)
    expected_tied_f1 = (2.0 * 1.5) / (9.5 + 3.0)  # tp=1.5, said=9.5, marked=3.0
    assert g_tied == pytest.approx(expected_tied_f1)

    # Mixed assertive yes, assertive no, tied [0.5, 0.5], and None skipped.
    mixed_probs: list[list[float] | None] = [
        [0.9, 0.1],  # TP = 1.0
        [0.5, 0.5],  # TP = 0.5, FN = 0.5
        None,        # FN = 1.0
        [0.5, 0.5],  # FP = 0.5
        [0.8, 0.2],  # FP = 1.0
        *([[0.1, 0.9]] * (len(classes) - 5)),
    ]
    mixed_out = {"probs": mixed_probs}
    g_mixed = _per_case_f1(case, mixed_out, key)
    assert g_mixed == pytest.approx((2.0 * 1.5) / (3.0 + 3.0))
