"""OpenRA-RL (`yxc20089/OpenRA-RL`) Red Alert RTS OpenEnv HTTP client and container driver.

Upstream of record:
- Engine & server: `yxc20089/OpenRA-RL` @ `0fa2239e9bb41711adb1094eaf9c97ba72ee7cb6` (v0.4.1, GPL-3.0).
- Container image: `ghcr.io/yxc20089/openra-rl:0.4.1` (multi-arch `linux/amd64` + `linux/arm64`).

Licence boundary: `OpenRA-RL` is GPL-3.0. This MIT-licensed BenchRunner module contains zero upstream source
code; it acts strictly as an external OpenEnv HTTP/JSON client (`GET /health`, `POST /reset`, `POST /step`)
communicating with upstream's unmodified `ghcr.io/yxc20089/openra-rl:0.4.1` server container or an already-running
endpoint configured via `OPENRA_RL_URL`.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from .. import resources
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec, Unavailable

UPSTREAM_REPO = "yxc20089/OpenRA-RL"
UPSTREAM_COMMIT = "0fa2239e9bb41711adb1094eaf9c97ba72ee7cb6"
UPSTREAM_VERSION = "0.4.1"
IMAGE_REF = f"ghcr.io/yxc20089/openra-rl:{UPSTREAM_VERSION}"
IMAGE_DIGEST = "sha256:c7c5b1591833bd39ca4031d5afb4a7ff7ec1b8fb6d923d35a1c62126716da1d7"
SCORER_SYMBOL = "openra_env/bench_export.py::build_bench_export"
DEFAULT_MAP = "singles.oramap"
MAX_STEPS = 400
DEFAULT_STEP_STRIDE = 15

# v0.4.1's background reader can consume the final observation between two
# decisions. Enable the upstream bridge's own terminal message before starting
# the image's normal server. Only the dedicated container can provide it.
_SERVER = """import logging, runpy
log = logging.getLogger("openra_env.server.bridge_client")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("BR-BRIDGE %(message)r"))
log.addHandler(handler)
runpy.run_module("openra_env.server.app", run_name="__main__")
"""

TIERS: tuple[str, ...] = ("beginner", "easy", "medium", "hard", "brutal")
DEV_SEEDS_PER_TIER: tuple[int, ...] = (100, 101)
HELDOUT_SEEDS_PER_TIER: tuple[int, ...] = (200, 201, 202, 203)

ACTION_TYPES: tuple[str, ...] = (
    "no_op",
    "move",
    "attack_move",
    "attack",
    "stop",
    "harvest",
    "build",
    "train",
    "deploy",
    "sell",
    "repair",
    "place_building",
    "cancel_production",
    "set_rally_point",
    "guard",
    "set_stance",
    "enter_transport",
    "unload",
    "power_down",
    "set_primary",
    "surrender",
)

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="issue_commands",
        description=(
            "Submit a list of OpenRA-RL commands (`action`, optional `actor_id`, `target_actor_id`, "
            "`target_x`, `target_y`, `item_type`, `queued`) for one Red Alert RTS step."
        ),
        parameters={
            "type": "object",
            "properties": {
                "commands": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": list(ACTION_TYPES)},
                            "actor_id": {"type": "integer"},
                            "target_actor_id": {"type": "integer"},
                            "target_x": {"type": "integer"},
                            "target_y": {"type": "integer"},
                            "item_type": {"type": "string"},
                            "queued": {"type": "boolean"},
                        },
                        "required": ["action"],
                    },
                }
            },
            "required": ["commands"],
        },
    ),
)


@dataclass(frozen=True)
class Scenario:
    tier: str
    match_seed: int
    map_name: str = DEFAULT_MAP


def encode_seed(tier: str, match_seed: int) -> int:
    return TIERS.index(tier) * 10_000 + int(match_seed)


def resolve_seed(seed: int) -> Scenario:
    t_idx, match_seed = divmod(int(seed), 10_000)
    if not (0 <= t_idx < len(TIERS)):
        raise ValueError(f"invalid openra_rl seed {seed}")
    return Scenario(tier=TIERS[t_idx], match_seed=match_seed)


DEV_SEEDS: tuple[int, ...] = tuple(encode_seed(tier, s) for tier in TIERS for s in DEV_SEEDS_PER_TIER)
HELDOUT_SEEDS: tuple[int, ...] = tuple(encode_seed(tier, s) for tier in TIERS for s in HELDOUT_SEEDS_PER_TIER)


def case_id_for_seed(seed: int) -> str:
    sc = resolve_seed(seed)
    return f"{sc.tier}-s{sc.match_seed}"


def band_for_seed(seed: int) -> str:
    return resolve_seed(seed).tier


# ---- Bench export metric extraction (pure schema mapping over upstream HTTP JSON) ----


def extract_bench_metrics(obs: Mapping[str, Any], *, cumulative_reward: float | None = None) -> dict[str, Any]:
    """Extract OpenRA-Bench outcome fields from upstream's final `OpenRAObservation` JSON dict."""
    if not isinstance(obs, Mapping):
        raise ScoringError(f"openra_rl expected mapping observation, got {type(obs).__name__}")
    mil = obs.get("military") if isinstance(obs.get("military"), Mapping) else {}
    raw_result = obs.get("result", "")
    result = raw_result if isinstance(raw_result, str) else str(raw_result or "")
    # Upstream `bench_export.py` compares exact lowercase string `result == "win"`.
    win = float(result == "win")
    if obs.get("result_source") == "bridge_log":
        # The terminal message supplies only the tick and verdict.
        return {"win": win, "result": result, "ticks": int(obs["tick"])}
    kills_cost = int(mil.get("kills_cost", 0) or 0)
    deaths_cost = int(mil.get("deaths_cost", 0) or 0)
    kd_ratio = round(kills_cost / max(deaths_cost, 1), 2)
    out: dict[str, Any] = {
        "win": win,
        "result": result,
        "ticks": int(obs.get("tick", 0) or 0),
        "kills_cost": kills_cost,
        "deaths_cost": deaths_cost,
        "kd_ratio": float(kd_ratio),
        "assets_value": int(mil.get("assets_value", 0) or 0),
        "explored_percent": float(obs.get("explored_percent", 0.0) or 0.0),
    }
    if cumulative_reward is not None:
        out["reward"] = float(cumulative_reward)
    return out


# ---- Action parsing & observation formatting ----


def parse_openra_action(raw: str) -> dict[str, Any]:
    """Parse BenchRunner menu/JSON action strings into upstream `OpenRAAction` JSON (`{"commands": [...]}`)."""
    text = raw.strip()
    if not text or text == "no_op":
        return {"commands": [{"action": "no_op"}]}
    if text == "surrender":
        return {"commands": [{"action": "surrender"}]}
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if isinstance(obj, Mapping):
            if isinstance(obj.get("arguments"), Mapping) and isinstance(obj["arguments"].get("commands"), list):
                return {"commands": list(obj["arguments"]["commands"])}
            if isinstance(obj.get("commands"), list):
                return {"commands": list(obj["commands"])}
            if isinstance(obj.get("action"), str):
                return {"commands": [dict(obj)]}
    return {"commands": [{"action": "no_op"}]}


def _format_obs_text(sc: Scenario, obs: Mapping[str, Any], step_count: int, max_steps: int) -> str:
    eco = obs.get("economy") if isinstance(obs.get("economy"), Mapping) else {}
    mil = obs.get("military") if isinstance(obs.get("military"), Mapping) else {}
    units = obs.get("units") if isinstance(obs.get("units"), list) else []
    buildings = obs.get("buildings") if isinstance(obs.get("buildings"), list) else []
    enemies = obs.get("visible_enemies") if isinstance(obs.get("visible_enemies"), list) else []
    return (
        f"OpenRA Red Alert | Map: {sc.map_name} | Opponent: {sc.tier} | Seed: {sc.match_seed}\n"
        f"Tick: {obs.get('tick', 0)} | Step: {step_count}/{max_steps} | Explored: {obs.get('explored_percent', 0)}%\n"
        f"Economy: cash={eco.get('cash', 0)} ore={eco.get('ore', 0)} "
        f"power={eco.get('power_provided', 0)}/{eco.get('power_drained', 0)} harvesters={eco.get('harvester_count', 0)}\n"
        f"Military: units={len(units)} buildings={len(buildings)} visible_enemies={len(enemies)} "
        f"kills_cost={mil.get('kills_cost', 0)} deaths_cost={mil.get('deaths_cost', 0)} assets={mil.get('assets_value', 0)}"
    )


# ---- Docker & OpenEnv HTTP transport ----


def check_ready() -> None:
    """Verify either an active `OPENRA_RL_URL` OpenEnv endpoint or Docker + `ghcr.io/yxc20089/openra-rl:0.4.1`."""
    url = os.environ.get("OPENRA_RL_URL", "").strip()
    if url:
        try:
            resp = httpx.get(f"{url.rstrip('/')}/health", timeout=5.0)
            if resp.status_code == 200:
                return
            raise Misconfigured(f"OPENRA_RL_URL={url!r} returned HTTP {resp.status_code} on /health")
        except httpx.HTTPError as exc:
            raise Misconfigured(f"OPENRA_RL_URL={url!r} unreachable: {exc}") from exc

    ok, detail = resources.docker_available(timeout_s=10.0)
    if not ok:
        raise Misconfigured(f"openra_rl requires Docker (image {IMAGE_REF}) or OPENRA_RL_URL: {detail}")
    if not resources.docker_image_exists(IMAGE_REF, timeout_s=15.0):
        raise Misconfigured(
            f"openra_rl Docker image {IMAGE_REF} is not pulled locally; run `docker pull {IMAGE_REF}` "
            "or point OPENRA_RL_URL at a running OpenRA-RL server"
        )


class _StreamEnded(Unavailable):
    """The bridge stopped reading. Only an explicit engine verdict can settle the game."""


class _OpenEnvHTTPClient:
    """Standard OpenEnv client (`GET /health`, persistent WebSocket `/ws` reset/step/close) with optional container lifecycle."""

    def __init__(self, *, base_url: str | None = None, http_client: httpx.Client | None = None) -> None:
        self._explicit_url = base_url or os.environ.get("OPENRA_RL_URL", "").strip() or None
        self._http = http_client
        self._owns_http = http_client is None
        self._container: resources.DockerContainer | None = None
        self._url: str | None = self._explicit_url
        self._ws: Any = None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=180.0)
        return self._http

    def _ws_url(self) -> str:
        assert self._url is not None
        base = self._url.rstrip("/")
        if base.startswith("https://"):
            return "wss://" + base[len("https://") :] + "/ws"
        if base.startswith("http://"):
            return "ws://" + base[len("http://") :] + "/ws"
        return base + "/ws"

    def _ws_call(self, payload: Mapping[str, Any], *, op: str) -> dict[str, Any]:
        if self._ws is None:
            raise Unavailable(f"OpenRA-RL WebSocket is not connected for {op}")
        try:
            self._ws.send(json.dumps(dict(payload)))
            raw = self._ws.recv(timeout=180.0)
        except Exception as exc:
            raise Unavailable(f"OpenRA-RL /ws {op} failed: {exc}") from exc
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw)
        except ValueError as exc:
            raise Unavailable(f"OpenRA-RL /ws {op} returned invalid JSON: {str(raw)[:200]}") from exc
        if not isinstance(msg, Mapping):
            raise Unavailable(f"OpenRA-RL /ws {op} returned non-object payload")
        if msg.get("type") == "error":
            err = msg.get("data")
            if op == "step" and isinstance(err, Mapping) and err.get("message") == "Game connection lost (observation stream ended)":
                raise _StreamEnded(str(err["message"]))
            raise Unavailable(f"OpenRA-RL /ws {op} error: {err}")
        data = msg.get("data")
        return dict(data) if isinstance(data, Mapping) else dict(msg)

    def start(self, sc: Scenario) -> dict[str, Any]:
        self.stop()
        if self._explicit_url:
            self._url = self._explicit_url.rstrip("/")
        else:
            port = resources.free_tcp_port()
            cname = f"br-openra-{sc.tier}-{sc.match_seed}-{os.getpid()}-{port}"
            container = resources.DockerContainer(cname, IMAGE_REF, benchmark="openra_rl")
            try:
                # v0.4.1 takes map_name from YAML at construction, before a /reset.
                with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as cfg:
                    json.dump({"game": {"map_name": sc.map_name, "seed": sc.match_seed, "headless": True},
                               "opponent": {"bot_type": sc.tier}, "planning": {"enabled": False}}, cfg)
                    cfg.flush()
                    container.start(
                        command=("python", "-c", _SERVER),
                        ports={f"127.0.0.1:{port}": 8000},
                        env={"BOT_TYPE": sc.tier, "PLANNING_ENABLED": "false", "RECORD_REPLAYS": "false"},
                        volumes={cfg.name: "/app/config.yaml:ro"},
                        auto_rm=True,
                        timeout_s=60.0,
                    )
                self._container = container
                self._url = f"http://127.0.0.1:{port}"
                container.wait_http(f"{self._url}/health", timeout_s=90.0, interval_s=1.0, client=self._client())
            except (RuntimeError, TimeoutError, OSError) as exc:
                self.stop()
                raise Unavailable(f"OpenRA-RL container {cname} failed to start ({IMAGE_REF}): {exc}") from exc

        try:
            from websockets.sync.client import connect as ws_connect
        except ImportError as exc:
            self.stop()
            raise Misconfigured("openra_rl requires the 'websockets' package (pip install websockets)") from exc

        try:
            self._ws = ws_connect(self._ws_url(), max_size=32 * 1024 * 1024, open_timeout=30.0, close_timeout=10.0)
            return self._ws_call(
                {
                    "type": "reset",
                    "data": {
                        "seed": sc.match_seed,
                        "episode_id": f"{sc.tier}-{sc.match_seed}",
                        "bot_type": sc.tier,
                        "map_name": sc.map_name,
                    },
                },
                op="reset",
            )
        except Exception as exc:
            self.stop()
            if isinstance(exc, Unavailable):
                raise
            raise Unavailable(f"OpenRA-RL /ws connect failed ({self._ws_url()}): {exc}") from exc

    def step(self, action_payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._ws_call({"type": "step", "data": dict(action_payload)}, op="step")

    def terminal_result(self, last_tick: int) -> tuple[int, str] | None:
        if self._container is None:
            return None
        try:
            logs = self._container.logs(tail=250)
        except (OSError, RuntimeError, TimeoutError):
            return None
        verdicts = re.findall(r"^BR-BRIDGE 'Game over at tick (\d+): (win|lose|draw)'$", logs, re.MULTILINE)
        if len(verdicts) != 1 or int(verdicts[0][0]) < last_tick:
            return None
        return int(verdicts[0][0]), verdicts[0][1]

    def stop(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                self._ws.send(json.dumps({"type": "close"}))
            with contextlib.suppress(Exception):
                self._ws.close()
            self._ws = None
        if self._container is not None:
            with contextlib.suppress(Exception):
                self._container.remove(force=True, timeout_s=20.0)
            self._container = None
        if self._owns_http and self._http is not None:
            with contextlib.suppress(Exception):
                self._http.close()
            self._http = None


class OpenRARLEnv:
    """BenchRunner `Env` driving upstream's unmodified OpenRA-RL Red Alert RTS server over HTTP/JSON."""

    name = "openra_rl"

    def __init__(
        self,
        *,
        client_factory: Callable[[], Any] | None = None,
        max_steps: int = MAX_STEPS,
        scenario: Callable[[int], Scenario] = resolve_seed,
        step_stride: int | None = None,
        include_spatial_map: bool | None = None,
    ) -> None:
        self._client_factory = client_factory or _OpenEnvHTTPClient
        self._max_steps = max_steps
        self._resolve_scenario = scenario
        if step_stride is not None:
            self._step_stride = max(1, int(step_stride))
        elif client_factory is not None:
            self._step_stride = 1
        else:
            raw_stride = os.environ.get("OPENRA_STEP_STRIDE", "").strip()
            self._step_stride = max(1, int(raw_stride)) if raw_stride.isdigit() else DEFAULT_STEP_STRIDE
        if include_spatial_map is not None:
            self._include_spatial_map = bool(include_spatial_map)
        else:
            self._include_spatial_map = os.environ.get("OPENRA_INCLUDE_SPATIAL_MAP", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
        self._client: Any = None
        self._scenario: Scenario | None = None
        self._last_obs: dict[str, Any] = {}
        self._step_count = 0
        self._cum_reward = 0.0

    def _clean_obs(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(obs)
        if not self._include_spatial_map:
            out.pop("spatial_map", None)
        return out

    def reset(self, seed: int) -> Observation:
        self.close()
        self._scenario = self._resolve_scenario(seed)
        self._step_count = 0
        self._cum_reward = 0.0
        self._client = self._client_factory()
        data = self._client.start(self._scenario)
        obs = data.get("observation") if isinstance(data.get("observation"), Mapping) else data
        self._last_obs = self._clean_obs(obs)
        return self._make_obs()

    def _make_obs(self) -> Observation:
        assert self._scenario is not None
        return Observation(
            text=_format_obs_text(self._scenario, self._last_obs, self._step_count, self._max_steps),
            menu=(
                Choice(id="no_op", text="issue_commands([no_op])"),
                Choice(id="surrender", text="issue_commands([surrender])"),
            ),
            tools=TOOLS,
            data={
                "tier": self._scenario.tier,
                "match_seed": self._scenario.match_seed,
                "tick": self._last_obs.get("tick", 0),
                "step": self._step_count,
                "observation": self._last_obs,
            },
        )

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._scenario is None or self._client is None:
            raise RuntimeError("call reset() before step()")
        payload = parse_openra_action(action)
        step_reward = 0.0
        for step in range(self._step_stride):
            try:
                data = self._client.step(payload if step == 0 else {"commands": [{"action": "no_op"}]})
            except _StreamEnded:
                terminal = self._client.terminal_result(int(self._last_obs.get("tick") or 0))
                if terminal is None:
                    raise
                tick, result = terminal
                self._last_obs = {"tick": tick, "result": result, "result_source": "bridge_log",
                                  "map_info": self._last_obs.get("map_info", {})}
                env_done = True
                break
            obs = data.get("observation") if isinstance(data.get("observation"), Mapping) else data
            self._last_obs = self._clean_obs(obs)
            step_reward += float(data.get("reward") or 0.0)
            env_done = bool(data.get("done", self._last_obs.get("done", False)))
            if env_done:
                break
        self._cum_reward += step_reward
        self._step_count += 1
        stop_reason = self._stop_reason()
        done = env_done or bool(stop_reason)
        metrics = extract_bench_metrics(self._last_obs, cumulative_reward=self._cum_reward)
        if done:
            self.close()
            return (
                Observation(text=f"Match ended: result={metrics['result'] or 'timeout'}", menu=(), data=metrics),
                Outcome(
                    done=True,
                    reward=metrics["win"],
                    success=bool(metrics["win"]),
                    note=metrics["result"] or stop_reason or "engine_done",
                ),
            )
        return self._make_obs(), Outcome(done=False, reward=step_reward, note="ok")

    def _stop_reason(self) -> str:
        return "max_steps" if self._step_count >= self._max_steps else ""

    def metrics(self) -> dict[str, Any]:
        return {
            "tier": self._scenario.tier if self._scenario else "",
            "match_seed": self._scenario.match_seed if self._scenario else -1,
            "steps": self._step_count,
            "final_observation": self._last_obs,
            **extract_bench_metrics(self._last_obs, cumulative_reward=self._cum_reward),
        }

    def close(self) -> None:
        if self._client is not None:
            self._client.stop()
            self._client = None


def make_env() -> OpenRARLEnv:
    return OpenRARLEnv()


__all__ = [
    "ACTION_TYPES",
    "DEFAULT_MAP",
    "DEFAULT_STEP_STRIDE",
    "DEV_SEEDS",
    "HELDOUT_SEEDS",
    "IMAGE_DIGEST",
    "IMAGE_REF",
    "MAX_STEPS",
    "SCORER_SYMBOL",
    "TIERS",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "UPSTREAM_VERSION",
    "OpenRARLEnv",
    "Scenario",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "encode_seed",
    "extract_bench_metrics",
    "make_env",
    "parse_openra_action",
    "resolve_seed",
]
