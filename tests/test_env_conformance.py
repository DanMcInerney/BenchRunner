"""Parameterized `Env` conformance contract run across every registered `EPISODE` benchmark.

Verifies for EVERY registered `TaskKind.EPISODE` benchmark:
1. Deterministic replay from `seed` (identical initial `Observation` and multi-step rollout)
2. Finite non-empty legal `menu` with unique non-empty IDs/texts whenever not `done`
3. Clean handling of invalid actions (`ValueError` without crashing or corrupting state)
4. Bounded step latency (`reset` and `step`)
5. Working `uninformed_episode_solver()` grading cleanly to a finite metric value
6. Graceful `Misconfigured` plan-time refusal via `plan.build_plan()` when an optional
   simulator dependency or required ingested dataset is absent
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner import dataset, episode, plan
from benchrunner.types import Choice, Misconfigured, TaskKind

EPISODE_NAMES: tuple[str, ...] = tuple(
    sorted(name for name, bench in br.BENCHMARKS.items() if name != "planted" and bench.task_kind is TaskKind.EPISODE)
)

# Optional simulator module probed by `check_ready()` for each package-backed EPISODE benchmark.
OPTIONAL_DEP_MODULE: dict[str, str] = {
    "driving": "highway_env",
    "dispatch": "pyvrp",
    "hanabi": "pyspiel",
    "crafter": "crafter",
    "agentdojo": "agentdojo",
    "scienceworld": "scienceworld",
    "twc": "textworld_express",
    "metaworld": "metaworld",
    "gym_robotics": "gymnasium_robotics",
    "dm_control": "dm_control",
}

# Environment variable disabling external-venv discovery for external-process EPISODE benchmarks.
EXTERNAL_ENV_UNREADY_VARS: dict[str, dict[str, str]] = {
    "rtb": {"RTB_PYTHON": "", "RTB_REPO": ""},
    "libero": {"LIBERO_PYTHON": "", "LIBERO_ROOT": ""},
    "openra_rl": {"OPENRA_RL_URL": "http://127.0.0.1:1"},
    "llm_pysc2": {"LLM_PYSC2_URL": "http://127.0.0.1:1"},
    "webarena_verified": {"WEBARENA_VERIFIED_PYTHON": "/nonexistent/python", "WEBARENA_SITE_URLS": ""},
}

# Representative valid seed per benchmark (first dev seed).
SAMPLE_SEEDS: dict[str, int] = {
    "driving": 100,
    "dispatch": 0,
    "alfworld": 0,
    "travelplanner": 0,
    "hanabi": 100,
    "crafter": 100,
    "tau2_retail": 0,
    "workbench": 0,
    "agentdojo": 0,
    "scienceworld": 0,
    "twc": 10000,
    "agentclinic": 0,
    "rtb": 0,
    "libero": 0,
    "metaworld": 0,
    "gym_robotics": 0,
    "dm_control": 0,
    "lichess": 957557,  # puzzle 0416t (seeds are base-62 puzzle ids)
}


def _seed_workbench_fixture(raw_dir: Path) -> None:
    """Minimal self-contained offline WorkBench fixture when upstream CSVs are not cached."""
    import csv as _csv

    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "email_addresses.csv").write_text("alice.chen@atlas.com\nbob.lee@atlas.com\n", encoding="utf-8")

    def _write_csv(name: str, headers: list[str], rows: list[list[str]]) -> None:
        with (raw_dir / name).open("w", encoding="utf-8", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(headers)
            w.writerows(rows)

    _write_csv(
        "analytics_data.csv",
        ["date_of_visit", "visitor_id", "page_views", "session_duration_seconds", "traffic_source", "user_engaged"],
        [["2023-11-28", "001", "5", "42.0", "direct", "True"]],
    )
    _write_csv(
        "calendar_events.csv",
        ["event_id", "event_name", "participant_email", "event_start", "duration"],
        [["00000001", "Weekly Sync", "alice.chen@atlas.com", "2023-12-01 09:00:00", "60"]],
    )
    _write_csv(
        "customer_relationship_manager_data.csv",
        ["customer_id", "assigned_to_email", "customer_name", "customer_email", "customer_phone", "last_contact_date", "product_interest", "status", "follow_up_by", "notes"],
        [["00000001", "alice.chen@atlas.com", "Morgan Wilson", "morgan@example.com", "555-0100", "2023-11-01", "Software", "Lead", "2023-12-05", ""]],
    )
    _write_csv(
        "emails.csv",
        ["email_id", "inbox/outbox", "sender/recipient", "subject", "sent_datetime", "body"],
        [["00000001", "inbox", "alice.chen@atlas.com", "Project Update", "2023-11-28 10:00:00", "All good."]],
    )
    _write_csv(
        "project_tasks.csv",
        ["task_id", "task_name", "assigned_to_email", "list_name", "due_date", "board"],
        [["00000001", "Ship API", "alice.chen@atlas.com", "In Progress", "2023-12-01", "Back end"]],
    )
    _write_csv(
        "customer_relationship_manager_tasks_and_outcomes.csv",
        ["task", "outcome", "base_template", "chosen_template", "domains"],
        [
            [
                "Update the status of Morgan Wilson to qualified in the crm",
                "['customer_relationship_manager.update_customer.func(customer_id=\"00000001\", field=\"status\", new_value=\"Qualified\")']",
                "Update status of {customer}",
                "Update status of {customer}",
                "['customer_relationship_manager']",
            ],
            [
                "Delete Morgan Wilson from the crm",
                "['customer_relationship_manager.delete_customer.func(customer_id=\"00000001\")']",
                "Delete {customer}",
                "Delete {customer}",
                "['customer_relationship_manager']",
            ],
        ],
    )
    for empty_dom in ("project_management", "calendar", "email", "multi_domain", "analytics"):
        _write_csv(f"{empty_dom}_tasks_and_outcomes.csv", ["task", "outcome", "base_template", "chosen_template", "domains"], [])


@contextlib.contextmanager
def _ready_env_context(name: str, tmp_path: Path) -> Iterator[Path]:
    """Ensure `name` has ready local data (using real cache if present, else synthetic fixture in `tmp_path`)."""
    bench = br.BENCHMARKS[name]
    real_root = dataset.default_data_dir()
    ready_in_real = True
    if bench.check_ready is not None:
        try:
            with dataset.using_data_dir(real_root):
                bench.check_ready()
        except Misconfigured:
            ready_in_real = False
    if ready_in_real:
        real_root.mkdir(parents=True, exist_ok=True)
        with dataset.using_data_dir(real_root):
            yield real_root
        return

    # Provide self-contained synthetic offline fixtures for newly added data-backed benchmarks.
    if name == "workbench":
        _seed_workbench_fixture(tmp_path / "workbench" / "raw")
        with dataset.using_data_dir(tmp_path):
            yield tmp_path
        return
    pytest.skip(f"{name} optional data/dependency not available in local environment")


def _close_env(env: Any) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def _assert_valid_menu(menu: tuple[Choice, ...], name: str) -> None:
    assert isinstance(menu, tuple), f"{name}: obs.menu must be a tuple"
    assert len(menu) > 0, f"{name}: non-terminal observation must expose non-empty menu"
    ids = [c.id for c in menu]
    assert len(ids) == len(set(ids)), f"{name}: duplicate choice IDs in menu"
    assert all(isinstance(c.id, str) and c.id.strip() for c in menu), f"{name}: empty choice ID"
    assert all(isinstance(c.text, str) and c.text.strip() for c in menu), f"{name}: empty choice text"


def test_episode_registry_contains_existing_and_new_benchmarks() -> None:
    """All 5 existing + 6 new sequential partial-observability EPISODE benchmarks are registered."""
    expected = {
        "alfworld",
        "dispatch",
        "driving",
        "travelplanner",
        "hanabi",
        "crafter",
        "tau2_retail",
        "tau2_airline",
        "tau2_telecom",
        "workbench",
        "agentdojo",
        "scienceworld",
        "twc",
        "agentclinic",
    }
    assert expected.issubset(set(EPISODE_NAMES))


@pytest.mark.parametrize("name", EPISODE_NAMES)
def test_env_conformance_determinism_menu_invalid_latency_and_uninformed(name: str, tmp_path: Path) -> None:
    """Shared contract verified across every EPISODE benchmark."""
    bench = br.BENCHMARKS[name]
    assert bench.make_env is not None, f"{name}: missing make_env"
    if name == "agentclinic":
        pytest.skip(
            "agentclinic: open-action doctor dialogue with LLM patient/measurement roles (no menu); determinism, rollback, "
            "step-after-done and uninformed grading are checked in test_upstream_fidelity_agentclinic.py"
        )
    if name.startswith("tau2_"):
        pytest.skip(
            f"{name}: open-action customer-service dialogue with an LLM user simulator (no menu); reset determinism, "
            "termination, invalid output and grading are replayed against upstream in test_upstream_fidelity_tau2.py"
        )
    if name == "scienceworld":
        pytest.skip(
            "scienceworld: upstream's simulator is not reproducible across JVM launches, so reset determinism is checked "
            "under -XX:hashCode=2; menu, free text, termination, latency and uninformed grading are replayed against "
            "upstream in test_upstream_fidelity_sciworld_twc.py and test_envs_sci_med.py"
        )
    if name in ("webarena_verified", "visualwebarena", "online_mind2web", "openra_rl", "llm_pysc2", "videogamebench_dos", "excytin"):
        pytest.skip(
            f"{name}: live browser/Docker-backed episode environment (Playwright sync loop or container service); "
            f"determinism, action handling, and grading are checked in test_upstream_fidelity_{name}.py"
        )
    if bench.roles:
        pytest.skip(
            f"{name}: an open-action exchange with model role(s) {', '.join(role.name for role in bench.roles)} (no menu, "
            "data-keyed seeds); its reset, termination and grading are replayed by `verify` with the stand-in roles "
            "(test_benchmark_conformance_e2e.py) and against upstream in its test_upstream_fidelity_* file"
        )
    seed = SAMPLE_SEEDS.get(name, 0)

    with _ready_env_context(name, tmp_path) as active_root:
        env1 = bench.make_env()
        env2 = bench.make_env()
        try:
            # 1. Deterministic reset & bounded reset latency
            t0 = time.monotonic()
            obs1 = env1.reset(seed)
            reset_s = time.monotonic() - t0
            assert reset_s < 15.0, f"{name}: reset took {reset_s:.2f}s (>15s)"

            obs2 = env2.reset(seed)
            assert obs1.text == obs2.text, f"{name}: non-deterministic reset text"
            assert [c.id for c in obs1.menu] == [c.id for c in obs2.menu], f"{name}: non-deterministic reset menu"
            assert obs1.situation == obs2.situation, f"{name}: non-deterministic reset situation"
            assert obs1.data == obs2.data, f"{name}: non-deterministic reset data"
            _assert_valid_menu(obs1.menu, name)

            # 2. Invalid action handling (raises ValueError without corrupting state)
            if name == "alfworld":  # upstream's TextWorld env takes any text: "Nothing happens." uses a step
                for env in (env1, env2):
                    assert env.step("__benchrunner_illegal_action__")[0].text == "Nothing happens."
            elif name == "twc":  # upstream's TextWorldExpressEnv takes any text: an unknown command uses a move
                for env in (env1, env2):
                    reply = env.step("__benchrunner_illegal_action__")[0].data["observation"]
                    assert reply == "Unknown action: I'm not sure what you mean."
            else:
                with pytest.raises(ValueError):
                    env1.step("__benchrunner_illegal_action__")

            # 3. Deterministic multi-step replay, finite non-empty menu before done, bounded step latency
            cur1, cur2 = obs1, obs2
            for _ in range(3):
                if not cur1.menu:
                    break
                choice = cur1.menu[0].id
                ts = time.monotonic()
                cur1, out1 = env1.step(choice)
                step_s = time.monotonic() - ts
                assert step_s < 5.0, f"{name}: step took {step_s:.2f}s (>5s)"

                cur2, out2 = env2.step(choice)
                assert cur1.text == cur2.text, f"{name}: non-deterministic step text"
                assert [c.id for c in cur1.menu] == [c.id for c in cur2.menu], f"{name}: non-deterministic step menu"
                assert out1.done == out2.done and out1.reward == out2.reward and out1.success == out2.success
                if out1.done:
                    break
                _assert_valid_menu(cur1.menu, name)
        finally:
            _close_env(env1)
            _close_env(env2)

        # 4. Working uninformed_episode_solver() + finite grade on primary metric
        solver = episode.uninformed_episode_solver()
        case = dataset.Case(id=f"seed-{seed}", payload={"seed": seed}, group=f"seed-{seed}", split="dev")
        max_ticks = min(bench.max_ticks, 25) if bench.max_ticks > 0 else 20
        env3 = bench.make_env()
        try:
            res = solver.solve_episode(
                case,
                env3,
                mission=bench.mission,
                question=bench.question,
                max_ticks=max_ticks,
                benchmark=bench.name,
            )
        finally:
            _close_env(env3)
        graded = bench.grade(case, res.output, {"seed": seed, "split": "dev"})
        assert bench.metric in graded, f"{name}: primary metric {bench.metric!r} missing from grade {graded}"
        assert math.isfinite(graded[bench.metric]), f"{name}: non-finite metric {graded[bench.metric]!r}"
        assert active_root.is_dir()


# Episode benchmarks served entirely from their ingested directory by pure-Python code: nothing can be missing at
# plan time, so they define no readiness probe. Listed by name so a new simulator cannot skip its probe unnoticed.
NO_RUNTIME_DEPENDENCY = frozenset({"casino", "mt_bench"})
# Episode benchmarks whose readiness probe is a scorer library (`sets/_scorer_deps.py`), and the module it imports.
SCORER_DEP_MODULE: dict[str, str] = {
    "sotopia": "json_repair",
    "clembench_taboo": "nltk",
    "videogamebench_dos": "PIL",
    "online_mind2web": "PIL",
    "visualwebarena": "PIL",
}


def test_only_the_dependency_free_episode_benchmarks_lack_a_readiness_probe() -> None:
    assert {name for name in EPISODE_NAMES if br.BENCHMARKS[name].check_ready is None} == NO_RUNTIME_DEPENDENCY


@pytest.mark.parametrize("name", [name for name in EPISODE_NAMES if name not in NO_RUNTIME_DEPENDENCY])
def test_env_conformance_plan_refuses_when_unready(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing optional simulator dependency, scorer library or raw data produces a graceful plan-time `Refusal`."""
    bench = br.BENCHMARKS[name]
    assert bench.check_ready is not None, f"{name}: EPISODE benchmark must define check_ready()"

    # Write a minimal ingested directory in tmp_path (without raw/ data) so plan.build_plan reaches check_ready().
    bdir = tmp_path / name
    case = dataset.Case(id="seed-0", payload={"seed": 0}, group="seed-0", split="dev")
    dataset.write(bdir, name, [(case, {"seed": 0, "split": "dev"})])

    dep_mod = OPTIONAL_DEP_MODULE.get(name)
    ext_vars = EXTERNAL_ENV_UNREADY_VARS.get(name)
    if dep_mod is not None:
        real_find_spec = importlib.util.find_spec

        def _blocked_find_spec(mod_name: str, package: str | None = None):
            if mod_name == dep_mod or mod_name.startswith(dep_mod + "."):
                return None
            return real_find_spec(mod_name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _blocked_find_spec)
    elif name in SCORER_DEP_MODULE:
        from benchrunner.sets import _scorer_deps

        scorer_mod = SCORER_DEP_MODULE[name]
        real_import = _scorer_deps.importlib.import_module

        def _blocked_import(mod_name: str, package: str | None = None):
            if mod_name == scorer_mod or mod_name.startswith(scorer_mod + "."):
                raise ImportError(f"No module named {mod_name!r}")
            return real_import(mod_name, package)

        monkeypatch.setattr(_scorer_deps.importlib, "import_module", _blocked_import)
    elif ext_vars is not None:
        for k, v in ext_vars.items():
            monkeypatch.setenv(k, v)
    else:
        # Data-backed benchmark (`alfworld`, `travelplanner`, `tau2_retail`, `agentclinic`):
        # point data dir to empty `tmp_path` lacking raw files.
        monkeypatch.setenv("BENCHRUNNER_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))  # and no pinned runtime (`native.py`)

    with dataset.using_data_dir(tmp_path), pytest.raises(Misconfigured):
        bench.check_ready()

    sel = br.Selection(benchmark=bench, directory=bdir, out=tmp_path / "out" / name, split="dev", limit=1)
    rp = plan.build_plan([sel], solver=episode.uninformed_episode_solver())
    assert len(rp.refusals) == 1, f"{name}: expected 1 plan-time Refusal, got {rp.refusals}"
    assert rp.refusals[0].benchmark == name
    assert not rp.coordinates
