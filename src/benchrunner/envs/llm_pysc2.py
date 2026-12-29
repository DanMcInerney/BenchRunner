"""LLM-PySC2 (`NKAI-Decision-Team/LLM-PySC2`): StarCraft II LLM Decision Environment HTTP client and container driver.

Upstream of record:
- Code & maps: `NKAI-Decision-Team/LLM-PySC2` @ `551c863475c0c4a96a181080974d24b59589e9f3` (v0.1, Apache-2.0).
- Evaluator: `llm_pysc2/lib/log_analyse.py::analyse` and `analyse_all` over PySC2 terminal `TimeStep`
  (`step_type == StepType.LAST`, `win = (reward == 1 and discount == 0)`, `tie = (reward == 0 and discount == 0)`,
  `lose = (reward == -1 and discount == 0)`, `killed_resource = killed_minerals + 2 * killed_vespene`,
  `lost_resource = lost_minerals + 2 * lost_vespene`, `ave_kill_death_ratio = ave_killed_resource / ave_lost_resource`).
- Engine runtime: Blizzard headless Linux StarCraft II 4.10 (`x86_64`) packaged in a local `linux/amd64` Docker
  image (`docker/llm_pysc2/Dockerfile`, default tag `benchrunner/llm-pysc2:0.1`) or an external HTTP server at
  `LLM_PYSC2_URL`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .. import dataset, resources
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec, Unavailable

UPSTREAM_REPO = "NKAI-Decision-Team/LLM-PySC2"
UPSTREAM_COMMIT = "551c863475c0c4a96a181080974d24b59589e9f3"
UPSTREAM_VERSION = "0.1"
DEFAULT_IMAGE = f"benchrunner/llm-pysc2:{UPSTREAM_VERSION}"
SCORER_SYMBOL = "llm_pysc2/lib/log_analyse.py::analyse_all"
MAX_STEPS = 120
MAX_ACTION_CHARS = 65_536

BANDS: tuple[str, ...] = ("level1", "level2", "level3", "smac")

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="issue_actions",
        description=(
            "Submit an LLM-PySC2 tactical response in upstream format (`Analysis:` + `Actions:` with "
            "`Team <Name>:` blocks and `<Action_Name(args)>` calls, plus optional `Communications:` when enabled)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Upstream LLM-PySC2 formatted Analysis / Actions / Communications response.",
                }
            },
            "required": ["text"],
        },
    ),
)


@dataclass(frozen=True)
class Scenario:
    seed: int
    map_name: str
    suite: str  # "llm_pysc2" | "llm_smac"
    band: str  # "level1" | "level2" | "level3" | "smac"
    task: int | None
    level: int | None
    description: str
    time_limit_s: int
    multi_agent: bool
    communication: bool = False


_TASK_SPECS: tuple[tuple[int, str, int, bool, bool], ...] = (
    (1, "2 Adept harass Zerg base (micro)", 90, False, False),
    (2, "3 Phoenix harass Zerg base (path & task planning)", 90, False, False),
    (3, "6 Stalker intercept Zerg airdrops (defense & adaptability)", 60, False, False),
    (4, "12 Stalkers in 3 teams vs Zerg army (multi-team micro)", 90, False, False),
    (5, "2 Colossus, 3 Disruptor, 4 Sentry, 12 Stalkers vs Zerg (4-agent coop)", 90, True, False),
    (6, "1 Archon, 6 HighTemplar, 4 Sentry, 12 Stalkers vs Zerg (4-agent AOE coop)", 90, True, False),
    (7, "Commander + Mothership + Air + 12 Stalkers vs Zerg (4-agent w/ comm)", 90, True, True),
    (8, "Commander + Developer + Airborne + WarpPrism + 12 Stalkers (5-agent multiline)", 120, True, True),
)

_SMAC_SPECS: tuple[tuple[int, str, str, bool], ...] = (
    (401, "2s3z", "SMAC 2 Stalkers + 3 Zealots vs mirror", False),
    (402, "3s_vs_3z", "SMAC 3 Stalkers vs 3 Zealots (kiting)", False),
    (403, "2s_vs_1sc", "SMAC 2 Stalkers vs 1 Spine Crawler", False),
    (404, "1c3s5z", "SMAC 1 Colossus + 3 Stalkers + 5 Zealots vs mirror", False),
    (405, "2c_vs_64zg", "SMAC 2 Colossi vs 64 Zerglings", False),
    (406, "3s5z", "SMAC 3 Stalkers + 5 Zealots vs mirror", False),
    (407, "3s5z_vs_3s6z", "SMAC 3 Stalkers + 5 Zealots vs 3 Stalkers + 6 Zealots", False),
    (408, "3s_vs_4z", "SMAC 3 Stalkers vs 4 Zealots (kiting)", False),
    (409, "3s_vs_5z", "SMAC 3 Stalkers vs 5 Zealots (kiting)", False),
)

SCENARIOS: tuple[Scenario, ...] = (
    *(
        Scenario(
            seed=level * 100 + task,
            map_name=f"pvz_task{task}_level{level}",
            suite="llm_pysc2",
            band=f"level{level}",
            task=task,
            level=level,
            description=f"PvZ Task {task} (Level {level}): {desc}",
            time_limit_s=tlim,
            multi_agent=ma,
            communication=comm,
        )
        for level in (1, 2, 3)
        for task, desc, tlim, ma, comm in _TASK_SPECS
    ),
    *(
        Scenario(
            seed=seed,
            map_name=mname,
            suite="llm_smac",
            band="smac",
            task=None,
            level=None,
            description=desc,
            time_limit_s=120,
            multi_agent=ma,
            communication=False,
        )
        for seed, mname, desc, ma in _SMAC_SPECS
    ),
)

_BY_SEED: dict[int, Scenario] = {sc.seed: sc for sc in SCENARIOS}
_BY_MAP: dict[str, Scenario] = {sc.map_name: sc for sc in SCENARIOS}

# Dev (11): 3 active-combat llm_smac scenarios first (fast & runnable on Linux SC2 4.10) + all 8 llm_pysc2 level1 scenarios.
DEV_SEEDS: tuple[int, ...] = (401, 402, 406, *(sc.seed for sc in SCENARIOS if sc.band == "level1"))
# Heldout (22): all 16 llm_pysc2 level2+level3 scenarios + remaining 6 llm_smac scenarios.
HELDOUT_SEEDS: tuple[int, ...] = tuple(sc.seed for sc in SCENARIOS if sc.seed not in DEV_SEEDS)


def resolve_seed(seed: int) -> Scenario:
    sc = _BY_SEED.get(int(seed))
    if sc is None:
        raise ValueError(f"invalid llm_pysc2 seed {seed}")
    return sc


def case_id_for_seed(seed: int) -> str:
    return resolve_seed(seed).map_name


def band_for_seed(seed: int) -> str:
    return resolve_seed(seed).band


# ---- Upstream `llm_pysc2/lib/log_analyse.py` scoring & aggregation ----


def _finite_float(val: Any, *, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ScoringError(f"llm_pysc2 field {field!r} must be numeric, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ScoringError(f"llm_pysc2 field {field!r} is non-finite: {val!r}")
    return out


def _category_pair(cat: Mapping[str, Any], key: str) -> float:
    """Read upstream `score_by_category.<key>.army + score_by_category.<key>.economy`."""
    sub = cat.get(key)
    if isinstance(sub, Mapping):
        return _finite_float(sub.get("army", 0.0), field=f"{key}.army") + _finite_float(
            sub.get("economy", 0.0), field=f"{key}.economy"
        )
    if isinstance(sub, Sequence) and not isinstance(sub, (str, bytes)) and len(sub) >= 3:
        # PySC2 `ScoreByCategory` named indices: [0]=none, [1]=army, [2]=economy, [3]=technology, [4]=upgrade.
        return _finite_float(sub[1], field=f"{key}[1]") + _finite_float(sub[2], field=f"{key}[2]")
    return 0.0


def extract_log_analyse_metrics(terminal: Mapping[str, Any]) -> dict[str, Any]:
    """Reproduce `llm_pysc2/lib/log_analyse.py::analyse` + `analyse_all` per-episode quantities verbatim.

    Accepts either:
    - a terminal dict emitted by `_llm_pysc2_server.py`, or
    - a raw PySC2-shaped terminal `TimeStep` dict (`step_type`, `reward`, `discount`,
      `score_by_vital`, `score_by_category`, `score_cumulative`).
    """
    if not isinstance(terminal, Mapping):
        raise ScoringError(f"llm_pysc2 expected mapping terminal payload, got {type(terminal).__name__}")

    # PySC2 `environment.StepType`: FIRST=0, MID=1, LAST=2.
    if "step_type" in terminal:
        step_type = int(_finite_float(terminal["step_type"], field="step_type"))
        is_last = step_type == 2
    elif "finished" in terminal:
        is_last = bool(terminal["finished"])
        step_type = 2 if is_last else 1
    else:
        is_last = "reward" in terminal or "win" in terminal
        step_type = 2 if is_last else 1

    # Upstream `log_analyse.py:66-81` ignores unfinished episodes (`step_type != LAST`),
    # and classifies finished ones strictly by `(reward, discount)`.
    if not is_last:
        win = tie = lose = 0.0
    elif "reward" in terminal and "discount" in terminal:
        reward = _finite_float(terminal["reward"], field="reward")
        discount = _finite_float(terminal["discount"], field="discount")
        win = 1.0 if (reward == 1.0 and discount == 0.0) else 0.0
        tie = 1.0 if (reward == 0.0 and discount == 0.0) else 0.0
        lose = 1.0 if (reward == -1.0 and discount == 0.0) else 0.0
    else:
        win = 1.0 if _finite_float(terminal.get("win", 0.0), field="win") == 1.0 else 0.0
        tie = 1.0 if _finite_float(terminal.get("tie", 0.0), field="tie") == 1.0 else 0.0
        lose = 1.0 if _finite_float(terminal.get("lose", 0.0), field="lose") == 1.0 else 0.0

    # Vital totals: `log_analyse.py:127-129` sums columns [0] (life) + [1] (shields), omitting [2] (energy).
    raw_vital = terminal.get("score_by_vital")
    if isinstance(raw_vital, Sequence) and not isinstance(raw_vital, (str, bytes)) and len(raw_vital) >= 3:
        damage_dealt = _finite_float(raw_vital[0][0], field="vital[0][0]") + _finite_float(raw_vital[0][1], field="vital[0][1]")
        damage_taken = _finite_float(raw_vital[1][0], field="vital[1][0]") + _finite_float(raw_vital[1][1], field="vital[1][1]")
        healed = _finite_float(raw_vital[2][0], field="vital[2][0]") + _finite_float(raw_vital[2][1], field="vital[2][1]")
    else:
        damage_dealt = _finite_float(terminal.get("damage_dealt", 0.0), field="damage_dealt")
        damage_taken = _finite_float(terminal.get("damage_taken", 0.0), field="damage_taken")
        healed = _finite_float(terminal.get("healed", 0.0), field="healed")

    # Category totals: `log_analyse.py:131-137` weights vespene 2x (`minerals + 2 * vespene`).
    raw_cat = terminal.get("score_by_category")
    if isinstance(raw_cat, Mapping):
        killed_minerals = _category_pair(raw_cat, "killed_minerals")
        killed_vespene = _category_pair(raw_cat, "killed_vespene")
        lost_minerals = _category_pair(raw_cat, "lost_minerals")
        lost_vespene = _category_pair(raw_cat, "lost_vespene")
        killed_resource = killed_minerals + 2.0 * killed_vespene
        lost_resource = lost_minerals + 2.0 * lost_vespene
    elif "killed_resource" in terminal or "lost_resource" in terminal:
        killed_resource = _finite_float(terminal.get("killed_resource", 0.0), field="killed_resource")
        lost_resource = _finite_float(terminal.get("lost_resource", 0.0), field="lost_resource")
    else:
        killed_minerals = _finite_float(terminal.get("killed_minerals", 0.0), field="killed_minerals")
        killed_vespene = _finite_float(terminal.get("killed_vespene", 0.0), field="killed_vespene")
        lost_minerals = _finite_float(terminal.get("lost_minerals", 0.0), field="lost_minerals")
        lost_vespene = _finite_float(terminal.get("lost_vespene", 0.0), field="lost_vespene")
        killed_resource = killed_minerals + 2.0 * killed_vespene
        lost_resource = lost_minerals + 2.0 * lost_vespene

    kd = (killed_resource / lost_resource) if lost_resource != 0.0 else None
    result = "win" if win else ("tie" if tie else ("lose" if lose else "unfinished"))
    return {
        "finished": bool(is_last),
        "step_type": step_type,
        "result": result,
        "win": win,
        "tie": tie,
        "lose": lose,
        "damage_dealt": damage_dealt,
        "damage_taken": damage_taken,
        "healed": healed,
        "killed_resource": killed_resource,
        "lost_resource": lost_resource,
        "kill_death_ratio": kd,
    }


def aggregate_log_analyse(episodes: Sequence[Mapping[str, Any]]) -> dict[str, float | None] | None:
    """Reproduce `llm_pysc2/lib/log_analyse.py::analyse_all` headline aggregation verbatim."""
    total_win = 0.0
    total_tie = 0.0
    total_lose = 0.0
    total_damage_dealt = 0.0
    total_damage_taken = 0.0
    total_healed = 0.0
    total_killed_resource = 0.0
    total_lost_resource = 0.0
    num_experiments = 0

    for ep in episodes:
        m = extract_log_analyse_metrics(ep)
        if not m["finished"]:
            continue
        cnt = int(m["win"] + m["tie"] + m["lose"])
        if cnt == 0:
            continue
        num_experiments += cnt
        total_win += float(m["win"])
        total_tie += float(m["tie"])
        total_lose += float(m["lose"])
        total_damage_dealt += float(m["damage_dealt"])
        total_damage_taken += float(m["damage_taken"])
        total_healed += float(m["healed"])
        total_killed_resource += float(m["killed_resource"])
        total_lost_resource += float(m["lost_resource"])

    if num_experiments <= 0:
        return None

    ave_killed = total_killed_resource / num_experiments
    ave_lost = total_lost_resource / num_experiments
    return {
        "rate_win": 100.0 * total_win / num_experiments,
        "rate_tie": 100.0 * total_tie / num_experiments,
        "rate_lose": 100.0 * total_lose / num_experiments,
        "ave_damage_dealt": total_damage_dealt / num_experiments,
        "ave_damage_taken": total_damage_taken / num_experiments,
        "ave_healed": total_healed / num_experiments,
        "ave_killed_resource": ave_killed,
        "ave_lost_resource": ave_lost,
        "ave_kill_death_ratio": (ave_killed / ave_lost) if ave_lost != 0.0 else None,
    }


# ---- Action parsing & observation formatting ----


def parse_llm_pysc2_action(raw: str) -> str:
    """Normalize a BenchRunner menu choice, JSON tool call, or raw LLM-PySC2 reply into upstream text."""
    if not isinstance(raw, str):
        return "Actions:\n  Team Default:\n    <No_Operation()>"
    text = raw[:MAX_ACTION_CHARS].strip()
    if not text or text == "no_op":
        return "Actions:\n  Team Default:\n    <No_Operation()>"
    if text == "stop":
        return "Actions:\n  Team Default:\n    <Stop()>"
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if isinstance(obj, Mapping):
            args = obj.get("arguments")
            if isinstance(args, Mapping) and isinstance(args.get("text"), str):
                return args["text"][:MAX_ACTION_CHARS]
            if isinstance(obj.get("text"), str):
                return obj["text"][:MAX_ACTION_CHARS]
            if isinstance(obj.get("action"), str):
                return parse_llm_pysc2_action(obj["action"])
    return text


def _format_obs_text(sc: Scenario, query: Mapping[str, Any], *, include_intro: bool) -> str:
    agent_name = str(query.get("agent_name", "CombatGroup"))
    game_time = query.get("game_time_s", 0.0)
    decision = query.get("decision", 1)
    parts: list[str] = [
        f"LLM-PySC2 | Map: {sc.map_name} ({sc.suite}) | Agent: {agent_name} | GameTime: {game_time}s | Turn: {decision}",
        f"Scenario: {sc.description}",
    ]
    if include_intro:
        sp = str(query.get("system_prompt", "")).strip()
        eip = str(query.get("example_input", "")).strip()
        eop = str(query.get("example_output", "")).strip()
        if sp:
            parts.append("=== System Instructions ===\n" + sp)
        if eip and eop:
            parts.append("=== Example Input ===\n" + eip + "\n=== Example Output ===\n" + eop)
    obs_text = str(query.get("observation_text", "")).strip()
    if obs_text:
        parts.append("=== Current Observation ===\n" + obs_text)
    return "\n\n".join(parts)


# ---- Docker & HTTP transport ----


def image_ref() -> str:
    return os.environ.get("LLM_PYSC2_IMAGE", "").strip() or DEFAULT_IMAGE


def default_replay_dir() -> Path:
    explicit = os.environ.get("LLM_PYSC2_REPLAY_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    return (dataset.default_data_dir() / "llm_pysc2" / "replays").resolve()


def default_render_mode() -> str:
    mode = os.environ.get("LLM_PYSC2_RENDER_MODE", "2d").strip().lower()
    return mode if mode in {"none", "2d", "rgb"} else "2d"


def _host_can_emulate_amd64() -> bool:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        return True
    if platform.system() == "Darwin":
        return True
    binfmt = Path("/proc/sys/fs/binfmt_misc/qemu-x86_64")
    if binfmt.is_file():
        with contextlib.suppress(OSError):
            return "enabled" in binfmt.read_text(encoding="utf-8", errors="ignore").lower()
    return False


def supports_pvz_maps() -> bool:
    """Return True iff the active runtime advertises SC2 >= 5.0.13 (build >= 92440) needed by `pvz_task*`."""
    url = os.environ.get("LLM_PYSC2_URL", "").strip()
    if not url:
        # Local Docker image bundles Blizzard headless Linux SC2 4.10 (build 75689).
        return False
    try:
        resp = httpx.get(f"{url.rstrip('/')}/health", timeout=5.0)
        if resp.status_code != 200:
            return False
        build = int(resp.json().get("sc2_build") or 0)
        return build >= 92440
    except (httpx.HTTPError, ValueError, TypeError):
        return False


def check_ready() -> None:
    """Verify either an active `LLM_PYSC2_URL` server or Docker + `benchrunner/llm-pysc2:0.1` (`linux/amd64`)."""
    url = os.environ.get("LLM_PYSC2_URL", "").strip()
    if url:
        try:
            resp = httpx.get(f"{url.rstrip('/')}/health", timeout=5.0)
            if resp.status_code == 200 and resp.json().get("ok"):
                return
            raise Misconfigured(f"LLM_PYSC2_URL={url!r} unhealthy on /health: HTTP {resp.status_code} {resp.text[:200]}")
        except (httpx.HTTPError, ValueError) as exc:
            raise Misconfigured(f"LLM_PYSC2_URL={url!r} unreachable: {exc}") from exc

    img_name = image_ref()
    if not _host_can_emulate_amd64():
        raise Misconfigured(
            f"llm_pysc2 uses Blizzard's x86_64 Linux SC2 binary ({img_name}, linux/amd64); "
            f"host {platform.machine()} has no qemu-x86_64 binfmt_misc registered"
        )
    ok, detail = resources.docker_available(timeout_s=10.0)
    if not ok:
        raise Misconfigured(f"llm_pysc2 requires Docker (image {img_name}) or LLM_PYSC2_URL: {detail}")
    if not resources.docker_image_exists(img_name, timeout_s=15.0):
        raise Misconfigured(
            f"llm_pysc2 Docker image {img_name} is not built locally; build it with:\n"
            f"  docker buildx build --load --platform linux/amd64 --build-arg SC2_EULA=iagreetotheeula "
            f"--build-arg SC2_DOWNLOAD=1 --build-context envs=src/benchrunner/envs "
            f"-f docker/llm_pysc2/Dockerfile -t {img_name} docker/llm_pysc2\n"
            f"or point LLM_PYSC2_URL at a running _llm_pysc2_server.py instance"
        )


class _LLMPySC2HTTPClient:
    """HTTP/JSON client for `_llm_pysc2_server.py` with optional per-episode Docker container lifecycle."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        replay_dir: Path | None = None,
        render_mode: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._explicit_url = base_url or os.environ.get("LLM_PYSC2_URL", "").strip() or None
        self._replay_dir = replay_dir
        self._render_mode = render_mode or default_render_mode()
        self._http = http_client
        self._owns_http = http_client is None
        self._container: resources.DockerContainer | None = None
        self._url: str | None = self._explicit_url
        self._mounted_replay_dir: Path | None = None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=480.0 if self._render_mode == "rgb" else 300.0)
        return self._http

    def _translate_host_path(self, container_path: Any) -> str | None:
        if not isinstance(container_path, str) or not container_path:
            return None
        if self._mounted_replay_dir is not None and container_path.startswith("/replays/"):
            return str(self._mounted_replay_dir / container_path[len("/replays/") :])
        return container_path

    def start(self, sc: Scenario) -> dict[str, Any]:
        self.stop()
        if not self._explicit_url and sc.suite == "llm_pysc2" and not supports_pvz_maps():
            raise Unavailable(
                f"LLM-PySC2 scenario {sc.map_name!r} requires SC2 >= 5.0.13 (build >= 92440); "
                "local Linux Docker image bundles headless SC2 4.10 (build 75689). "
                "Point LLM_PYSC2_URL at a Windows/macOS SC2 >= 5.0.13 host to run pvz_task* maps."
            )
        host_replays = self._replay_dir or default_replay_dir()
        host_replays.mkdir(parents=True, exist_ok=True)
        self._mounted_replay_dir = host_replays

        if self._explicit_url:
            self._url = self._explicit_url.rstrip("/")
            target_replay_dir = str(host_replays)
        else:
            port = resources.free_tcp_port()
            cname = f"br-llmpysc2-{sc.map_name}-{sc.seed}-{os.getpid()}-{port}"
            img_name = image_ref()
            container = resources.DockerContainer(cname, img_name, benchmark="llm_pysc2")
            try:
                container.start(
                    platform="linux/amd64",
                    ports={f"127.0.0.1:{port}": 8000},
                    volumes={host_replays: "/replays"},
                    env={"LLM_PYSC2_RENDER_MODE": self._render_mode},
                    auto_rm=True,
                    timeout_s=60.0,
                )
                self._container = container
                self._url = f"http://127.0.0.1:{port}"
                target_replay_dir = "/replays"
                container.wait_http(
                    f"{self._url}/health",
                    timeout_s=90.0,
                    interval_s=0.5,
                    check_fn=lambda r: r.status_code == 200 and bool(r.json().get("ok")),
                    client=self._client(),
                )
            except (RuntimeError, TimeoutError, OSError) as exc:
                self.stop()
                raise Unavailable(f"LLM-PySC2 container {cname} failed to start ({img_name}): {exc}") from exc

        payload = {
            "map_name": sc.map_name,
            "suite": sc.suite,
            "task": sc.task,
            "level": sc.level,
            "seed": sc.seed,
            "save_replay": True,
            "replay_dir": target_replay_dir,
            "render_mode": self._render_mode,
            "reset_timeout_s": 420.0 if self._render_mode == "rgb" else 180.0,
        }
        try:
            return self._post("/reset", payload)
        except Exception:
            self.stop()
            raise

    def step(self, action_text: str) -> dict[str, Any]:
        return self._post("/step", {"action": action_text})

    def _post(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        assert self._url is not None
        try:
            timeout = 480.0 if self._render_mode == "rgb" else 300.0
            resp = self._client().post(f"{self._url}{path}", json=dict(payload), timeout=timeout)
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise Unavailable(f"LLM-PySC2 {path} failed: {exc}") from exc
        if not isinstance(data, Mapping):
            raise Unavailable(f"LLM-PySC2 {path} returned non-object payload")
        if resp.status_code >= 400 or data.get("kind") in ("error", "unsupported"):
            raise Unavailable(f"LLM-PySC2 {path} error: {data.get('error') or resp.text[:300]}")
        out = dict(data)
        if out.get("kind") == "done" and isinstance(out.get("terminal"), Mapping):
            term = dict(out["terminal"])
            if "replay_path" in term:
                term["replay_path"] = self._translate_host_path(term["replay_path"])
            if "video_path" in term:
                term["video_path"] = self._translate_host_path(term["video_path"])
            out["terminal"] = term
        return out

    def stop(self) -> None:
        if self._url is not None and self._http is not None:
            with contextlib.suppress(Exception):
                self._http.post(f"{self._url}/close", json={}, timeout=10.0)
        if self._container is not None:
            with contextlib.suppress(Exception):
                self._container.remove(force=True, timeout_s=20.0)
            self._container = None
        if self._owns_http and self._http is not None:
            with contextlib.suppress(Exception):
                self._http.close()
            self._http = None


class LLMPySC2Env:
    """BenchRunner `Env` driving unmodified `NKAI-Decision-Team/LLM-PySC2` over HTTP/JSON."""

    name = "llm_pysc2"

    def __init__(
        self,
        *,
        client_factory: Callable[[], Any] | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self._client_factory = client_factory or _LLMPySC2HTTPClient
        self._max_steps = max_steps
        self._client: Any = None
        self._scenario: Scenario | None = None
        self._last_query: dict[str, Any] = {}
        self._terminal: dict[str, Any] = {}
        self._seen_agents: set[str] = set()
        self._step_count = 0

    def reset(self, seed: int) -> Observation:
        self.close()
        self._scenario = resolve_seed(seed)
        self._step_count = 0
        self._last_query = {}
        self._terminal = {}
        self._seen_agents = set()
        self._client = self._client_factory()
        event = self._client.start(self._scenario)
        if event.get("kind") == "done":
            term = event.get("terminal")
            self._terminal = dict(term) if isinstance(term, Mapping) else {}
            self.close()
            return Observation(
                text=f"Match ended before first decision: result={self._terminal.get('result', 'unfinished')}",
                menu=(),
                data=self._terminal,
            )
        self._last_query = dict(event)
        return self._make_obs()

    def _make_obs(self) -> Observation:
        assert self._scenario is not None
        agent_name = str(self._last_query.get("agent_name", "CombatGroup"))
        include_intro = agent_name not in self._seen_agents
        self._seen_agents.add(agent_name)
        return Observation(
            text=_format_obs_text(self._scenario, self._last_query, include_intro=include_intro),
            menu=(
                Choice(id="no_op", text="Issue <No_Operation()> for current team"),
                Choice(id="stop", text="Issue <Stop()> for current team"),
            ),
            tools=TOOLS,
            data={
                "map_name": self._scenario.map_name,
                "suite": self._scenario.suite,
                "band": self._scenario.band,
                "agent_name": agent_name,
                "observation_text": self._last_query.get("observation_text", ""),
                "game_loop": self._last_query.get("game_loop", 0),
                "game_time_s": self._last_query.get("game_time_s", 0.0),
                "step": self._step_count,
            },
        )

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._scenario is None or self._client is None:
            raise RuntimeError("call reset() before step()")
        action_text = parse_llm_pysc2_action(action)
        event = self._client.step(action_text)
        self._step_count += 1
        if event.get("kind") == "done":
            term = event.get("terminal")
            self._terminal = dict(term) if isinstance(term, Mapping) else {}
            metrics = extract_log_analyse_metrics(self._terminal)
            self.close()
            return (
                Observation(
                    text=f"Match ended: result={metrics['result']} (win={int(metrics['win'])}, tie={int(metrics['tie'])}, lose={int(metrics['lose'])})",
                    menu=(),
                    data={**self._terminal, **metrics},
                ),
                Outcome(
                    done=True,
                    reward=float(metrics["win"]),
                    success=bool(metrics["win"]),
                    note=str(metrics["result"]),
                ),
            )
        self._last_query = dict(event)
        if self._step_count >= self._max_steps:
            self._terminal = {
                "finished": False,
                "step_type": 1,
                "result": "max_steps",
                "win": 0.0,
                "tie": 0.0,
                "lose": 0.0,
            }
            self.close()
            return (
                Observation(text="Match stopped at BenchRunner max_steps before SC2 terminal state.", menu=(), data=self._terminal),
                Outcome(done=True, reward=0.0, success=False, note="max_steps"),
            )
        return self._make_obs(), Outcome(done=False, reward=0.0, note="ok")

    def metrics(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "map_name": self._scenario.map_name if self._scenario else "",
            "suite": self._scenario.suite if self._scenario else "",
            "band": self._scenario.band if self._scenario else "",
            "steps": self._step_count,
            "terminal": dict(self._terminal),
        }
        if self._terminal:
            out.update(extract_log_analyse_metrics(self._terminal))
            if self._terminal.get("replay_path"):
                out["replay_path"] = self._terminal["replay_path"]
            if self._terminal.get("video_path"):
                out["video_path"] = self._terminal["video_path"]
        return out

    def close(self) -> None:
        if self._client is not None:
            self._client.stop()
            self._client = None


def make_env() -> LLMPySC2Env:
    return LLMPySC2Env()


__all__ = [
    "BANDS",
    "DEFAULT_IMAGE",
    "DEV_SEEDS",
    "HELDOUT_SEEDS",
    "MAX_STEPS",
    "SCENARIOS",
    "SCORER_SYMBOL",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "UPSTREAM_VERSION",
    "LLMPySC2Env",
    "Scenario",
    "aggregate_log_analyse",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "default_render_mode",
    "default_replay_dir",
    "extract_log_analyse_metrics",
    "image_ref",
    "make_env",
    "parse_llm_pysc2_action",
    "resolve_seed",
    "supports_pvz_maps",
]
