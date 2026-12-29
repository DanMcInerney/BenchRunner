"""EURO-NeurIPS 2022 dynamic VRPTW dispatch environment.

Runs the upstream `VRPEnvironment` and `tools.validate_dynamic_epoch_solution` from
`euro-neurips-vrp-2022-quickstart.zip` (ortec/euro-neurips-vrp-2022-quickstart @ 77a1a24), paired
with `pyvrp` (fixed iteration budget) as the per-epoch routing solver. At each decision epoch, the
agent chooses which cohort of deferrable orders to dispatch alongside the mandatory
`must_dispatch` orders; the final epoch (and any epoch with zero optional orders) steps
automatically. The episode cost is upstream's: the sum of `VRPEnvironment.final_costs` (each
epoch's driving duration), which `controller.py` prints as "Cost of solution".

Failures follow their owner. Upstream fails an episode whose epoch exceeds `epoch_tlim` ("Time
exceeded", the solver's limit: scored as the domain worst). A route rejected by
`validate_dynamic_epoch_solution` was built by BenchRunner's pyvrp step, not the agent, so the
episode is left unmeasured (`metrics()` omits the headline, and grading raises `ScoringError`).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..dataset import default_data_dir
from ..types import Choice, Env, Misconfigured, Observation, Outcome

RAW_ZIP = "euro-neurips-vrp-2022-quickstart.zip"
ARCHIVE_PREFIX = "euro-neurips-vrp-2022-quickstart-77a1a24e6b30baf3aab8931c020302c3975ca77e/"

# Candidate dispatch cohorts at each dynamic epoch (always unioned with must_dispatch).
ACTIONS: tuple[tuple[str, str], ...] = (
    ("dispatch_none", "Hold all optional orders; dispatch must-dispatch only (lazy)"),
    ("dispatch_all", "Dispatch all open optional orders now (greedy)"),
    ("early_1h", "Add optional orders whose time window opens within 1 hour"),
    ("early_2h", "Add optional orders whose time window opens within 2 hours"),
    ("early_3h", "Add optional orders whose time window opens within 3 hours"),
    ("tight_2h", "Add optional orders with at most 2 hours of window slack left"),
    ("tight_3h", "Add optional orders with at most 3 hours of window slack left"),
    ("near_must", "Add optional orders within 10 minutes drive of a must-dispatch order"),
    ("tight_or_near", "Add optional orders with <=2h slack or within 10 minutes of must-dispatch"),
    ("dense_half", "Add the denser half of optional orders (closest nearest-neighbour drive)"),
)

_SOLVER_ITERS = 150
_SOLVER_SEED = 42


def _has_module(name: str) -> bool:
    if name in sys.modules and sys.modules[name] is None:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def check_ready(root: Path | None = None) -> None:
    """Verify `pyvrp` is installed and upstream EURO-NeurIPS VRP archive is available, else raise `Misconfigured`."""
    if not _has_module("pyvrp"):
        raise Misconfigured("dispatch requires optional package `pyvrp`; install with `uv sync --extra simulators`")
    base = (root or default_data_dir() / "dispatch").expanduser()
    work = _work_dir(base)
    has_work = (work / "environment.py").is_file() and (work / "tools.py").is_file()
    has_zip = (base / "raw" / RAW_ZIP).is_file()
    if not (has_work or has_zip):
        raise Misconfigured(f"dispatch upstream archive missing at {base / 'raw' / RAW_ZIP}; run `benchrunner ingest dispatch`")


def _work_dir(root: Path | None = None) -> Path:
    return (root or default_data_dir() / "dispatch").expanduser() / "work"


def _load_upstream(root: Path | None = None) -> tuple[types.ModuleType, types.ModuleType]:
    """Load upstream `tools.py` and `environment.py` without polluting `sys.modules['tools']`."""
    work = _work_dir(root)
    if not (work / "environment.py").exists() or not (work / "tools.py").exists():
        extract_upstream(root)
    t_spec = importlib.util.spec_from_file_location("_benchrunner_vrp_tools", work / "tools.py")
    assert t_spec and t_spec.loader
    tools_mod = importlib.util.module_from_spec(t_spec)
    t_spec.loader.exec_module(tools_mod)

    env_src = (work / "environment.py").read_text(encoding="utf-8")
    env_mod = types.ModuleType("_benchrunner_vrp_env")
    env_mod.__dict__["tools"] = tools_mod
    exec(compile(env_src.replace("import tools\n", ""), str(work / "environment.py"), "exec"), env_mod.__dict__)
    return env_mod, tools_mod


def extract_upstream(root: Path | None = None, *, limit_instances: int = 120) -> list[str]:
    """Extract upstream `environment.py`, `tools.py`, and ORTEC VRPTW instances from the raw zip."""
    base = (root or default_data_dir() / "dispatch").expanduser()
    zpath = base / "raw" / RAW_ZIP
    if not zpath.exists():
        raise FileNotFoundError(f"missing EURO-NeurIPS VRP archive at {zpath}")
    work = _work_dir(base)
    inst_dir = work / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        for fn in ("environment.py", "tools.py"):
            dst = work / fn
            if not dst.exists():
                dst.write_bytes(zf.read(ARCHIVE_PREFIX + fn))
        names = sorted(
            n.split("/instances/", 1)[1]
            for n in zf.namelist()
            if "/instances/ORTEC-" in n and n.endswith(".txt") and "/qualification/" not in n and "/test/" not in n
        )[:limit_instances]
        for nm in names:
            dst = inst_dir / nm
            if not dst.exists():
                dst.write_bytes(zf.read(ARCHIVE_PREFIX + "instances/" + nm))
    return names


def build_mask(ei: dict[str, Any], action: str) -> np.ndarray:
    """Turn a cohort action name into the boolean request mask (depot + must_dispatch + selected)."""
    must = np.asarray(ei["must_dispatch"], dtype=bool)
    mask = must.copy()
    mask[0] = True
    tw = np.asarray(ei["time_windows"])
    dm = np.asarray(ei["duration_matrix"])
    slack = tw[:, 1] - dm[0, :]
    if action == "dispatch_all":
        mask[:] = True
    elif action == "dispatch_none":
        pass
    elif action == "early_1h":
        mask |= tw[:, 0] <= 3600
    elif action == "early_2h":
        mask |= tw[:, 0] <= 7200
    elif action == "early_3h":
        mask |= tw[:, 0] <= 10800
    elif action == "tight_2h":
        mask |= slack <= 7200
    elif action == "tight_3h":
        mask |= slack <= 10800
    elif action == "near_must":
        if must.any():
            m = np.flatnonzero(must)
            d = np.minimum(dm[:, m].min(axis=1), dm[m, :].min(axis=0))
            mask |= d <= 600
    elif action == "tight_or_near":
        mask |= slack <= 7200
        if must.any():
            m = np.flatnonzero(must)
            d = np.minimum(dm[:, m].min(axis=1), dm[m, :].min(axis=0))
            mask |= d <= 600
    elif action == "dense_half":
        opt = np.flatnonzero(~must & (np.arange(len(must)) > 0))
        if len(opt) > 1:
            sub = dm[np.ix_(opt, opt)].astype(float)
            np.fill_diagonal(sub, np.inf)
            nn = sub.min(axis=1)
            mask[opt[nn <= np.median(nn)]] = True
    else:
        raise ValueError(f"unknown dispatch action: {action}")
    mask[0] = True
    return mask


def solve_epoch(ei: dict[str, Any], mask: np.ndarray, *, max_iter: int = _SOLVER_ITERS) -> list[list[int]]:
    """Route the selected requests for one epoch with `pyvrp` under a fixed iteration cap."""
    import pyvrp
    from pyvrp.stop import MaxIterations

    idx = np.flatnonzero(mask)
    if len(idx) <= 1:
        return []
    dm = np.ascontiguousarray(ei["duration_matrix"][np.ix_(idx, idx)], dtype=np.int64)
    tw = ei["time_windows"][idx]
    st = ei["service_times"][idx]
    dem = ei["demands"][idx]
    cap = int(ei["capacity"])
    coords = ei["coords"][idx]
    locs = [pyvrp.Location(int(coords[k, 0]), int(coords[k, 1])) for k in range(len(idx))]
    depots = [pyvrp.Depot(0, tw_early=int(tw[0, 0]), tw_late=int(tw[0, 1]))]
    clients = [
        pyvrp.Client(
            k,
            delivery=[int(dem[k])],
            service_duration=int(st[k]),
            tw_early=int(tw[k, 0]),
            tw_late=int(tw[k, 1]),
        )
        for k in range(1, len(idx))
    ]
    vtypes = [pyvrp.VehicleType(len(idx) - 1, capacity=[cap], tw_early=int(tw[0, 0]), tw_late=int(tw[0, 1]))]
    data = pyvrp.ProblemData(locs, clients, depots, vtypes, [dm], [dm])
    res = pyvrp.solve(data, stop=MaxIterations(max_iter), seed=_SOLVER_SEED, display=False)
    req_idx = ei["request_idx"][idx]
    routes = [
        [int(req_idx[act.idx + 1]) for act in r if act.type == pyvrp.ActivityType.CLIENT]
        for r in res.best.routes()
    ]
    return [rt for rt in routes if rt]


def _run_fixed(env_mod: types.ModuleType, inst: dict[str, Any], seed: int, action: str) -> float:
    env = env_mod.VRPEnvironment(seed=seed, instance=inst, epoch_tlim=3600, is_static=False)
    obs, _ = env.reset()
    total = 0.0
    done = False
    while not done:
        ei = obs["epoch_instance"]
        sol = solve_epoch(ei, build_mask(ei, action))
        obs, rew, done, info = env.step(sol)
        if info.get("error") is not None:
            raise RuntimeError(f"upstream VRP validation failed: {info['error']}")
        total += float(-rew)
    return total


def prepare(root: Path | None = None, *, n_instances: int = 120) -> list[dict[str, Any]]:
    """Extract ORTEC instances and precompute upstream `greedy` and `lazy` reference costs."""
    base = (root or default_data_dir() / "dispatch").expanduser()
    manifest = base / "instances.json"
    if manifest.exists():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        if len(rows) >= n_instances:
            return rows
    names = extract_upstream(base, limit_instances=n_instances)
    env_mod, tools_mod = _load_upstream(base)
    inst_dir = _work_dir(base) / "instances"

    def measure(pair: tuple[int, str]) -> dict[str, Any]:
        idx, nm = pair
        inst = tools_mod.read_vrplib(str(inst_dir / nm))
        env_seed = idx + 1
        greedy = _run_fixed(env_mod, inst, env_seed, "dispatch_all")
        lazy = _run_fixed(env_mod, inst, env_seed, "dispatch_none")
        return {
            "seed": idx,
            "instance": nm,
            "env_seed": env_seed,
            "split": "dev" if idx < n_instances // 2 else "heldout",
            "greedy_cost": round(greedy, 1),
            "lazy_cost": round(lazy, 1),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(measure, enumerate(names)))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


class Dispatch(Env):
    """Dynamic VRPTW dispatch episode backed by the upstream EURO-NeurIPS 2022 simulator."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = (root or default_data_dir() / "dispatch").expanduser()
        self._env_mod: types.ModuleType | None = None
        self._tools_mod: types.ModuleType | None = None
        self._manifest: list[dict[str, Any]] | None = None
        self._env: Any = None
        self._obs: dict[str, Any] | None = None
        self._info: dict[str, Any] = {}
        self._meta: dict[str, Any] = {}
        self._total_cost = 0.0
        self._epochs_done = 0
        self._done = False
        self._failed = False
        self._error = ""

    def _ready(self) -> tuple[types.ModuleType, types.ModuleType, list[dict[str, Any]]]:
        if self._env_mod is None or self._tools_mod is None:
            self._env_mod, self._tools_mod = _load_upstream(self._root)
        if self._manifest is None:
            self._manifest = prepare(self._root)
        return self._env_mod, self._tools_mod, self._manifest

    def reset(self, seed: int) -> Observation:
        env_mod, tools_mod, manifest = self._ready()
        self._meta = manifest[seed % len(manifest)]
        inst = tools_mod.read_vrplib(str(_work_dir(self._root) / "instances" / self._meta["instance"]))
        self._env = env_mod.VRPEnvironment(seed=int(self._meta["env_seed"]), instance=inst, epoch_tlim=3600, is_static=False)
        self._obs, self._info = self._env.reset()
        self._total_cost = 0.0
        self._epochs_done = 0
        self._done = False
        self._failed = False
        self._error = ""
        self._skip_forced()
        return self._observe()

    def _skip_forced(self) -> tuple[int, float]:
        """Auto-step epochs where zero optional orders exist (e.g. the final epoch); return `(count, cost)`."""
        forced_epochs = 0
        forced_cost = 0.0
        while not self._done and self._obs is not None:
            ei = self._obs["epoch_instance"]
            n_req = len(ei["request_idx"]) - 1
            n_must = int(ei["must_dispatch"].sum())
            if n_req - n_must > 0:
                break
            mask = ei["must_dispatch"].copy()
            mask[0] = True
            sol = solve_epoch(ei, mask)
            self._obs, rew, self._done, info = self._env.step(sol)
            self._epochs_done += 1
            if info.get("error") is not None:
                self._fail(info["error"])
                break
            cost = float(-rew)
            self._total_cost += cost
            forced_epochs += 1
            forced_cost += cost
        return forced_epochs, forced_cost

    def _observe(self) -> Observation:
        if self._done or self._obs is None:
            return Observation(text="Dispatch day finished.", menu=())
        ei = self._obs["epoch_instance"]
        ep = int(self._obs["current_epoch"])
        start_ep = int(self._info["start_epoch"])
        end_ep = int(self._info["end_epoch"])
        n_req = len(ei["request_idx"]) - 1
        must = np.asarray(ei["must_dispatch"], dtype=bool)
        n_must = int(must.sum())
        n_opt = n_req - n_must
        cap = int(ei["capacity"])
        dem = ei["demands"]
        tw = ei["time_windows"]
        dm = ei["duration_matrix"]
        slack = tw[1:, 1] - dm[0, 1:]
        opt_mask = ~must[1:]
        opt_open_1h = int((opt_mask & (tw[1:, 0] <= 3600)).sum())
        opt_open_2h = int((opt_mask & (tw[1:, 0] <= 7200)).sum())
        opt_tight_2h = int((opt_mask & (slack <= 7200)).sum())
        opt_tight_3h = int((opt_mask & (slack <= 10800)).sum())
        total_trucks = float(dem[1:].sum()) / max(1, cap)
        must_trucks = float(dem[must].sum()) / max(1, cap)

        # Deduplicate actions that produce the exact same request mask this epoch, keeping aliases.
        seen_masks: dict[bytes, str] = {}
        action_alias: dict[str, str] = {}
        menu: list[Choice] = []
        action_stats: dict[str, dict[str, Any]] = {}
        for aid, desc in ACTIONS:
            m = build_mask(ei, aid)
            key = m.tobytes()
            n_send = int(m[1:].sum())
            n_defer = n_req - n_send
            trucks = round(float(dem[m].sum()) / max(1, cap), 2)
            action_stats[aid] = {"send": n_send, "defer": n_defer, "truckloads": trucks}
            if key in seen_masks and aid not in ("dispatch_all", "dispatch_none"):
                action_alias[aid] = seen_masks[key]
                continue
            seen_masks.setdefault(key, aid)
            action_alias[aid] = aid
            menu.append(Choice(id=aid, text=f"{desc} -> send {n_send}/{n_req} orders ({trucks:.1f} trucks), defer {n_defer}"))

        remaining = end_ep - ep
        scene = (
            f"Dynamic VRPTW dispatch — {self._meta['instance']}\n"
            f"Epoch {ep - start_ep + 1} of {end_ep - start_ep + 1} ({remaining} epoch(s) remaining after this)\n"
            f"Open orders: {n_req} ({n_must} must-dispatch, {n_opt} optional) | "
            f"Total demand: {total_trucks:.1f} truckloads ({must_trucks:.1f} mandatory, capacity={cap})\n"
            f"Optional orders breakdown: open<=1h={opt_open_1h}, open<=2h={opt_open_2h}, "
            f"slack<=2h={opt_tight_2h}, slack<=3h={opt_tight_3h}\n"
            f"Cumulative driving time so far: {self._total_cost:.0f} s"
        )
        return Observation(
            text=scene,
            menu=tuple(menu),
            data={
                "epoch": ep - start_ep + 1,
                "epochs_total": end_ep - start_ep + 1,
                "remaining_epochs": remaining,
                "open": n_req,
                "must": n_must,
                "optional": n_opt,
                "cumulative_cost": round(self._total_cost, 1),
                "actions": action_stats,
                "action_alias": action_alias,
            },
        )

    def _score(self) -> float:
        """Normalized saving from lazy (0.0) to greedy (1.0); >1.0 beats greedy."""
        if self._failed or self._total_cost <= 0:
            return 0.0
        lazy = float(self._meta["lazy_cost"])
        greedy = float(self._meta["greedy_cost"])
        return (lazy - self._total_cost) / max(1.0, lazy - greedy)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._done or self._obs is None:
            return self._observe(), Outcome(note="already finished", done=True, success=not self._failed, reward=self._score())
        ei = self._obs["epoch_instance"]
        mask = build_mask(ei, choice)
        n_send = int(mask[1:].sum())
        n_req = len(ei["request_idx"]) - 1
        sol = solve_epoch(ei, mask)
        self._obs, rew, self._done, info = self._env.step(sol)
        self._epochs_done += 1
        if info.get("error") is not None:
            self._fail(info["error"])
            return self._observe(), Outcome(note=f"upstream rejected the epoch: {info['error']}", done=True, success=False, reward=0.0)
        epoch_cost = float(-rew)
        self._total_cost += epoch_cost
        forced_epochs, forced_cost = self._skip_forced()
        forced_note = f" + {forced_cost:.0f} s across {forced_epochs} forced final epoch(s)" if forced_epochs else ""
        note = f"{choice}: dispatched {n_send}/{n_req} orders, epoch driving time {epoch_cost:.0f} s{forced_note} (total {self._total_cost:.0f} s)"
        if self._done:
            return self._observe(), Outcome(note=note, done=True, success=not self._failed, reward=self._score())
        return self._observe(), Outcome(note=note)

    def _fail(self, error: Any) -> None:
        self._failed = True
        self._done = True
        self._error = str(error)

    def _harness_failed(self) -> bool:
        """A rejected route came from BenchRunner's pyvrp routing, not the agent; only "Time exceeded" is the agent's."""
        return self._failed and self._error != "Time exceeded"

    def metrics(self) -> dict[str, float]:
        greedy = float(self._meta.get("greedy_cost", 1.0))
        lazy = float(self._meta.get("lazy_cost", 1.0))
        out = {
            "driving_time": round(self._total_cost, 1),
            "greedy_time": greedy,
            "lazy_time": lazy,
            "epochs": float(self._epochs_done),
            "vs_greedy_pct": round(100.0 * (greedy - self._total_cost) / max(1.0, greedy), 3) if self._done and not self._failed else -100.0,
            "vs_lazy_pct": round(100.0 * (lazy - self._total_cost) / max(1.0, lazy), 3) if self._done and not self._failed else -100.0,
        }
        if self._done and not self._failed:
            out["cost"] = float(sum(self._env.final_costs.values()))  # upstream controller.py "Cost of solution"
        if self._harness_failed():
            del out["vs_greedy_pct"], out["vs_lazy_pct"]  # unmeasured: grading raises ScoringError
        return out


def _fixed(name: str):
    def _policy(_env: Dispatch, obs: Observation) -> str:
        ids = {o.id for o in obs.menu}
        target = obs.data.get("action_alias", {}).get(name, name)
        return target if target in ids else obs.menu[0].id

    return _policy


POLICIES = {
    "greedy": _fixed("dispatch_all"),
    "lazy": _fixed("dispatch_none"),
    "tight_or_near": _fixed("tight_or_near"),
}
