#!/usr/bin/env python3
"""HTTP/JSON bridge server running unmodified `NKAI-Decision-Team/LLM-PySC2` inside Docker or a local SC2 venv.

Exposes a minimal turn-by-turn HTTP API (`GET /health`, `POST /reset`, `POST /step`, `POST /close`)
around upstream's unmodified `sc2_env.SC2Env` + `MainAgent` + `LLMAgent` + `DataRecorder` +
`llm_pysc2.lib.log_analyse.analyse`.

Security & isolation:
- Runs strictly on the container's HTTP port (bound to `127.0.0.1` on the host by BenchRunner).
- Never requires or reads any LLM API keys; solver completions arrive via `POST /step`.
- Supports `.SC2Replay` saving and optional 2D tactical / 3D OSMesa RGB MP4 recording.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Prevent `llm_pysc2/lib/log_analyse.py` from executing its module-level CLI code on import,
# while still calling its exact `analyse()` function directly when scoring episodes.
UPSTREAM_COMMIT = "551c863475c0c4a96a181080974d24b59589e9f3"


def _ensure_absl_flags_parsed() -> None:
    from absl import flags

    if not flags.FLAGS.is_parsed():
        flags.FLAGS([sys.argv[0]])


def _detect_osmesa() -> str | None:
    try:
        out = subprocess.check_output(["/sbin/ldconfig", "-p"], text=True, timeout=5)
    except Exception:
        return None
    for candidate in ("libOSMesa.so", "libOSMesa.so.8", "libOSMesa.so.6"):
        for line in out.splitlines():
            if line.strip().startswith(candidate) and "=>" in line:
                path = line.split("=>", 1)[1].strip()
                if Path(path).is_file():
                    return path
    return None


def _detect_sc2_binary() -> tuple[str | None, int]:
    sc2_path = Path(os.environ.get("SC2PATH", "/opt/StarCraftII")).expanduser()
    versions_dir = sc2_path / "Versions"
    if not versions_dir.is_dir():
        return None, 0
    bases = sorted(p for p in versions_dir.iterdir() if p.is_dir() and p.name.startswith("Base"))
    for base in reversed(bases):
        exe = base / "SC2_x64"
        if not exe.is_file():
            exe = base / "SC2_x64.exe"
        if exe.is_file():
            try:
                build = int(base.name[4:])
            except ValueError:
                build = 0
            return str(exe), build
    return None, 0


def _extract_terminal_metrics(obs: Any) -> dict[str, Any]:
    """Extract terminal episode verdict and resource/vital totals matching `llm_pysc2/lib/log_analyse.py`."""
    from pysc2.env import environment

    step_type = int(obs.step_type)
    is_last = obs.step_type == environment.StepType.LAST
    reward = float(obs.reward) if obs.reward is not None else 0.0
    discount = float(obs.discount) if obs.discount is not None else 1.0

    # Exact upstream `llm_pysc2/lib/log_analyse.py:75-81` win / tie / lose rules.
    win = 1 if (is_last and reward == 1 and discount == 0) else 0
    tie = 1 if (is_last and reward == 0 and discount == 0) else 0
    lose = 1 if (is_last and reward == -1 and discount == 0) else 0

    o = obs.observation
    score_c = o.score_cumulative
    score_bc = o.score_by_category
    score_bv = o.score_by_vital

    # Exact upstream `llm_pysc2/lib/log_analyse.py:127-137` formulas:
    # vital indices: [0]=dealt, [1]=taken, [2]=healed; columns: [0]=life, [1]=shields (upstream omits [2]=energy).
    damage_dealt = float(score_bv[0][0] + score_bv[0][1])
    damage_taken = float(score_bv[1][0] + score_bv[1][1])
    healed = float(score_bv[2][0] + score_bv[2][1])

    killed_minerals = float(score_bc.killed_minerals.army + score_bc.killed_minerals.economy)
    killed_vespene = float(score_bc.killed_vespene.army + score_bc.killed_vespene.economy)
    lost_minerals = float(score_bc.lost_minerals.army + score_bc.lost_minerals.economy)
    lost_vespene = float(score_bc.lost_vespene.army + score_bc.lost_vespene.economy)

    killed_resource = killed_minerals + 2.0 * killed_vespene
    lost_resource = lost_minerals + 2.0 * lost_vespene
    kill_death_ratio = (killed_resource / lost_resource) if lost_resource != 0 else None

    game_loop = int(o.game_loop[0]) if hasattr(o.game_loop, "__len__") else int(o.game_loop)
    score_total = float(score_c[0]) if len(score_c) > 0 else 0.0

    result = "win" if win else ("tie" if tie else ("lose" if lose else "unfinished"))
    return {
        "result": result,
        "finished": bool(is_last),
        "step_type": step_type,
        "reward": reward,
        "discount": discount,
        "win": float(win),
        "tie": float(tie),
        "lose": float(lose),
        "damage_dealt": damage_dealt,
        "damage_taken": damage_taken,
        "healed": healed,
        "killed_minerals": killed_minerals,
        "killed_vespene": killed_vespene,
        "lost_minerals": lost_minerals,
        "lost_vespene": lost_vespene,
        "killed_resource": killed_resource,
        "lost_resource": lost_resource,
        "kill_death_ratio": kill_death_ratio,
        "score_cumulative": score_total,
        "game_loop": game_loop,
        "game_time_s": round(game_loop / 22.4, 2),
    }


def _render_2d_frame(obs: Any, *, size: int = 384) -> Any:
    """Render a lightweight 2D tactical frame from `raw_units` + `feature_minimap` heightmap."""
    import numpy as np
    from PIL import Image, ImageDraw

    o = obs.observation
    hmap = np.asarray(o.feature_minimap.height_map, dtype=np.float32)
    hmin, hmax = float(hmap.min()), float(hmap.max())
    norm = (
        ((hmap - hmin) / (hmax - hmin) * 55.0 + 18.0).astype(np.uint8)
        if hmax > hmin
        else np.full_like(hmap, 30, dtype=np.uint8)
    )
    rgb = np.stack([norm, (norm * 1.05).clip(0, 255).astype(np.uint8), (norm * 1.15).clip(0, 255).astype(np.uint8)], axis=-1)
    img = Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)

    raw_units = o.raw_units
    if len(raw_units) > 0:
        xs = np.asarray([u.x for u in raw_units], dtype=np.float32)
        ys = np.asarray([u.y for u in raw_units], dtype=np.float32)
        hi = max(float(xs.max(initial=0.0)), float(ys.max(initial=0.0)))
        world_max = 32.0 if hi <= 32.0 else (64.0 if hi <= 64.0 else max(96.0, hi + 4.0))
        scale = size / world_max
        for u in raw_units:
            cx = int(max(0, min(size - 1, u.x * scale)))
            cy = int(max(0, min(size - 1, size - u.y * scale)))
            alliance = int(u.alliance)
            if alliance == 1:  # Self (Protoss)
                color = (60, 195, 255)
            elif alliance == 4:  # Enemy (Zerg)
                color = (255, 80, 80)
            else:  # Neutral / minerals
                color = (140, 150, 165)
            r = max(2, min(8, round(float(u.radius) * scale * 0.85) or 3))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(15, 20, 28))
            h_ratio = int(u.health_ratio)
            if h_ratio > 0 and alliance in (1, 4):
                frac = max(0.0, min(1.0, float(h_ratio) / 255.0))
                bw = max(6, r * 2)
                bx0, by0 = cx - bw // 2, max(0, cy - r - 4)
                draw.rectangle((bx0, by0, bx0 + bw, by0 + 2), fill=(35, 35, 35))
                hp_col = (80, 235, 110) if frac > 0.5 else ((245, 200, 60) if frac > 0.25 else (245, 65, 65))
                draw.rectangle((bx0, by0, bx0 + int(bw * frac), by0 + 2), fill=(hp_col))

    game_loop = int(o.game_loop[0]) if hasattr(o.game_loop, "__len__") else int(o.game_loop)
    mins, secs = divmod(int(game_loop / 22.4), 60)
    draw.rectangle((4, 4, 136, 22), fill=(10, 14, 22))
    draw.text((10, 7), f"t={mins:02d}:{secs:02d}  loop={game_loop}", fill=(235, 240, 245))
    return img


def _encode_frames_to_mp4(frames: list[Any], out_path: Path, fps: int = 8) -> tuple[str | None, str]:
    if not frames:
        return None, "no frames captured"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory(prefix="sc2frames_") as td:
            tmp = Path(td)
            for idx, frame in enumerate(frames):
                frame.save(tmp / f"f_{idx:05d}.png")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp / "f_%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            clean_ffmpeg_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
            res = subprocess.run(cmd, env=clean_ffmpeg_env, capture_output=True, text=True, check=False, timeout=120)
            if res.returncode == 0 and out_path.is_file():
                return str(out_path), ""
            err = f"ffmpeg exit={res.returncode}: {res.stderr.strip()[:300]}"
    else:
        err = "ffmpeg not found"
    # Fallback to animated GIF via Pillow if ffmpeg failed.
    gif_path = out_path.with_suffix(".gif")
    with contextlib.suppress(Exception):
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0)
        if gif_path.is_file():
            return str(gif_path), err
    return None, err


def _build_upstream_config(suite: str, map_name: str, task: int | None) -> Any:
    """Instantiate upstream's exact `AgentConfig` matching `experiment_llm_pysc2.py` or `experiment_llm_smac.py`."""
    if suite == "llm_smac":
        from llm_pysc2.bin.experiment_llm_smac import get_config as get_smac_config

        return get_smac_config(map_name)
    from llm_pysc2.bin.experiment_llm_pysc2 import get_config as get_pysc2_config

    if task is None:
        # Derive task index 1..8 from `pvz_task{N}_level{L}`.
        stem = map_name.split("_")[1]
        task = int(stem.replace("task", ""))
    return get_pysc2_config(int(task))


class _EpisodeSession:
    """Owns one live StarCraft II + `LLM-PySC2` episode synchronized over queues."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._out_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._in_q: queue.Queue[str | None] = queue.Queue()
        self._query_lock = threading.Lock()
        self._abort = threading.Event()
        self._active = False
        self._decision_count = 0
        self._latest_game_loop = 0

    def start(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close()
        self._out_q = queue.Queue()
        self._in_q = queue.Queue()
        self._abort = threading.Event()
        self._active = True
        self._decision_count = 0
        self._latest_game_loop = 0

        self._thread = threading.Thread(target=self._run_episode, args=(dict(params),), daemon=True)
        self._thread.start()
        return self._wait_event(timeout=float(params.get("reset_timeout_s", 180.0)))

    def step(self, action_text: str, *, timeout: float = 180.0) -> dict[str, Any]:
        if not self._active:
            return {"kind": "error", "error": "no active episode; call /reset first"}
        self._in_q.put(action_text)
        return self._wait_event(timeout=timeout)

    def _wait_event(self, *, timeout: float) -> dict[str, Any]:
        try:
            event = self._out_q.get(timeout=timeout)
        except queue.Empty:
            self.close()
            return {"kind": "error", "error": f"LLM-PySC2 episode timed out after {timeout:.1f}s"}
        if event.get("kind") in ("done", "error"):
            self._active = False
        return event

    def close(self) -> None:
        self._abort.set()
        self._active = False
        # Unblock any waiting bridge query threads.
        for _ in range(8):
            with contextlib.suppress(Exception):
                self._in_q.put_nowait(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=15.0)
        self._thread = None

    def _run_episode(self, params: dict[str, Any]) -> None:
        env = None
        try:
            _ensure_absl_flags_parsed()
            # Upstream `pysc2.maps` already registers `llm_pysc2` and `llm_smac` maps automatically.
            from llm_pysc2.agents import LLMAgent, MainAgent
            from llm_pysc2.lib import llm_client
            from pysc2.env import available_actions_printer, sc2_env

            map_name = str(params["map_name"])
            suite = str(params.get("suite", "llm_pysc2"))
            task = params.get("task")
            seed = int(params.get("seed", 0))
            _, sc2_build = _detect_sc2_binary()
            if suite == "llm_pysc2" and 0 < sc2_build < 92440:
                self._out_q.put(
                    {
                        "kind": "unsupported",
                        "error": (
                            f"Map {map_name!r} uses Void.SC2Mod authored for SC2 >= 5.0.13 (build 92440); "
                            f"local SC2 binary is build {sc2_build} (Blizzard headless Linux 4.10). "
                            "Run llm_smac maps on Linux SC2 4.10, or point LLM_PYSC2_URL at a Windows/macOS SC2 >= 5.0.13 host."
                        ),
                    }
                )
                return
            render_mode = str(params.get("render_mode", os.environ.get("LLM_PYSC2_RENDER_MODE", "none"))).lower()
            save_replay = bool(params.get("save_replay", True))
            replay_dir_raw = str(params.get("replay_dir") or os.environ.get("LLM_PYSC2_REPLAY_DIR", "/replays")).strip()
            replay_dir = Path(replay_dir_raw) if replay_dir_raw else None
            if replay_dir is not None:
                replay_dir.mkdir(parents=True, exist_ok=True)
            frame_stride = max(1, int(params.get("frame_stride", 8)))
            max_frames_cap = max(0, int(params.get("max_video_frames", 400)))
            max_env_steps = int(params.get("max_env_steps", 0))

            session = self

            class _BridgeClient:
                """Drop-in `llm_client` forwarding upstream observations to BenchRunner over HTTP."""

                def __init__(self, name: str, log_id: int, config: Any) -> None:
                    self.agent_name = name
                    self.log_id = log_id
                    self.config = config
                    self.model_name = "benchrunner_bridge"
                    self.system_prompt = ""
                    self.example_i_prompt = ""
                    self.example_o_prompt = ""
                    self.query_time = 0.0
                    self.ave_query_time = 0.0
                    self.query_token_in = 0
                    self.ave_query_token_in = 0.0
                    self.query_token_out = 0
                    self.ave_query_token_out = 0.0

                def query(self, obs_prompt: str, base64_image: str | None = None) -> str:
                    with session._query_lock:
                        if session._abort.is_set():
                            return ""
                        t0 = time.monotonic()
                        session._decision_count += 1
                        session._out_q.put(
                            {
                                "kind": "query",
                                "decision": session._decision_count,
                                "agent_name": self.agent_name,
                                "system_prompt": self.system_prompt,
                                "example_input": self.example_i_prompt,
                                "example_output": self.example_o_prompt,
                                "observation_text": obs_prompt,
                                "has_image": base64_image is not None,
                                "game_loop": session._latest_game_loop,
                                "game_time_s": round(session._latest_game_loop / 22.4, 2),
                            }
                        )
                        reply = session._in_q.get()
                        dt = time.monotonic() - t0
                        self.query_time = dt
                        self.ave_query_time = dt
                        if reply is None or session._abort.is_set():
                            return ""
                        return str(reply)

            llm_client.FACTORY["benchrunner_bridge"] = _BridgeClient

            config = _build_upstream_config(suite, map_name, task)
            config.LLM_SIMULATION_TIME = 0
            config.MAX_LLM_WAITING_TIME = 3600
            config.MAX_LLM_RUNTIME_ERROR_TIME = 3600
            config.reset_llm(
                model_name="benchrunner_bridge",
                api_base="http://bridge.local",
                api_key="bridge",
                ENABLE_IMAGE_RGB=False,
                ENABLE_IMAGE_FEATURE=False,
            )

            want_rgb = render_mode == "rgb"
            if want_rgb:
                osmesa_full = _detect_osmesa()
                if osmesa_full:
                    # PySC2's Linux.start passes bare `libOSMesa.so.8` which SC2 4.10 fails to open by relative path;
                    # bind the exact absolute library path so headless 3D OpenGL rendering via llvmpipe succeeds.
                    from pysc2.run_configs import platforms as _sc2_platforms

                    def _start_with_osmesa(self_cfg: Any, want_rgb: bool = True, **kw: Any) -> Any:
                        extra = list(kw.pop("extra_args", []))
                        if want_rgb:
                            extra += ["-osmesapath", osmesa_full]
                            # PySC2's Linux.__init__ copies os.environ (os._Environ, a MutableMapping, not dict).
                            # Prepend system libdirs ahead of SC2's bundled 2019 libstdc++.so.6 so Mesa can dlopen,
                            # and default to softpipe so qemu-x86_64 emulation avoids LLVM JIT CPUID aborts.
                            if self_cfg.env is not None:
                                cur_ld = self_cfg.env.get("LD_LIBRARY_PATH", "")
                                self_cfg.env["LD_LIBRARY_PATH"] = f"/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:{cur_ld}".rstrip(":")
                                self_cfg.env.setdefault("GALLIUM_DRIVER", "softpipe")
                        return _sc2_platforms.LocalBase.start(self_cfg, want_rgb=want_rgb, extra_args=extra, **kw)

                    _sc2_platforms.Linux.start = _start_with_osmesa

            aif = sc2_env.parse_agent_interface_format(
                feature_screen=128,
                feature_minimap=64,
                rgb_screen=256 if want_rgb else None,
                rgb_minimap=64 if want_rgb else None,
                action_space="FEATURES" if want_rgb else None,
                use_feature_units=True,
                use_raw_units=True,
            )
            players = [
                sc2_env.Agent(sc2_env.Race.protoss, "BenchRunner"),
                sc2_env.Bot(sc2_env.Race.random, sc2_env.Difficulty.very_hard, sc2_env.BotBuild.random),
            ]
            replay_prefix = f"{map_name}_s{seed}_{int(time.time())}"
            raw_env = sc2_env.SC2Env(
                map_name=map_name,
                players=players,
                agent_interface_format=aif,
                step_mul=1,
                random_seed=seed,
                disable_fog=False,
                visualize=False,
                save_replay_episodes=1 if (save_replay and replay_dir is not None) else 0,
                replay_dir=str(replay_dir) if (save_replay and replay_dir is not None) else None,
                replay_prefix=replay_prefix,
            )
            env = available_actions_printer.AvailableActionsPrinter(raw_env)

            agent = MainAgent(config=config, SubAgent=LLMAgent)
            agent.setup(env.observation_spec()[0], env.action_spec()[0])
            timesteps = env.reset()
            agent.reset()

            frames: list[Any] = []
            env_steps = 0
            calib_steps = 0
            last_ts = timesteps[0]

            while not self._abort.is_set():
                ts = timesteps[0]
                last_ts = ts
                o = ts.observation
                gl = int(o.game_loop[0]) if hasattr(o.game_loop, "__len__") else int(o.game_loop)
                self._latest_game_loop = gl

                if render_mode in ("rgb", "2d") and (env_steps % frame_stride == 0) and len(frames) < max_frames_cap:
                    if render_mode == "rgb" and "rgb_screen" in o:
                        import numpy as np
                        from PIL import Image

                        frames.append(Image.fromarray(np.asarray(o["rgb_screen"], dtype=np.uint8), mode="RGB"))
                    elif render_mode == "2d":
                        frames.append(_render_2d_frame(ts))

                # Guard against Linux SC2 4.10 clamping the camera at the map edge on narrow 32x32 SMAC maps,
                # where upstream `main_agent_func0` otherwise loops forever subtracting `world_x_offset`.
                if not agent.world_xy_calibration:
                    calib_steps += 1
                    if calib_steps > 12:
                        agent.world_x_offset = 0
                        agent.world_y_offset = 0
                        agent.world_xy_calibration = True

                action = agent.step(ts)
                env_steps += 1
                if ts.last() or (max_env_steps > 0 and env_steps >= max_env_steps):
                    break
                timesteps = env.step([action])

            if self._abort.is_set():
                return

            replay_path: str | None = None
            if save_replay and replay_dir is not None:
                matches = sorted(replay_dir.glob(f"{replay_prefix}*.SC2Replay"))
                if matches:
                    replay_path = str(matches[-1])
                else:
                    with contextlib.suppress(Exception):
                        saved = raw_env.save_replay(str(replay_dir), prefix=replay_prefix)
                        if saved:
                            replay_path = str(saved)

            video_path: str | None = None
            video_error = ""
            if frames and replay_dir is not None:
                video_path, video_error = _encode_frames_to_mp4(frames, replay_dir / f"{replay_prefix}_{render_mode}.mp4")

            terminal = _extract_terminal_metrics(last_ts)
            terminal["decisions"] = self._decision_count
            terminal["env_steps"] = env_steps
            terminal["frames_captured"] = len(frames)
            terminal["render_mode"] = render_mode
            terminal["map_name"] = map_name
            terminal["suite"] = suite
            terminal["seed"] = seed
            terminal["log_dir"] = str(getattr(agent, "log_dir_path", ""))
            if replay_path:
                terminal["replay_path"] = replay_path
            if video_path:
                terminal["video_path"] = video_path
            if video_error:
                terminal["video_error"] = video_error

            self._out_q.put({"kind": "done", "terminal": terminal})
        except Exception as exc:
            self._out_q.put(
                {
                    "kind": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                }
            )
        finally:
            if env is not None:
                with contextlib.suppress(Exception):
                    env.close()


_SESSION = _EpisodeSession()
_HTTP_LOCK = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:
        if self.path == "/health":
            sc2_bin, sc2_build = _detect_sc2_binary()
            sc2_path = Path(os.environ.get("SC2PATH", "/opt/StarCraftII")).expanduser()
            maps_ok = (sc2_path / "Maps" / "llm_pysc2" / "pvz_task1_level1.SC2Map").is_file() and (
                sc2_path / "Maps" / "llm_smac" / "2s3z.SC2Map"
            ).is_file()
            self._send_json(
                200 if (sc2_bin and maps_ok) else 503,
                {
                    "ok": bool(sc2_bin and maps_ok),
                    "sc2_path": str(sc2_path),
                    "sc2_binary": sc2_bin,
                    "sc2_build": sc2_build,
                    "maps_ready": maps_ok,
                    "osmesa_lib": _detect_osmesa(),
                    "upstream_commit": UPSTREAM_COMMIT,
                },
            )
            return
        self._send_json(404, {"error": f"unknown path {self.path}"})

    def do_POST(self) -> None:
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        with _HTTP_LOCK:
            if self.path == "/reset":
                res = _SESSION.start(body)
                kind = res.get("kind")
                code = 422 if kind == "unsupported" else (500 if kind == "error" else 200)
                self._send_json(code, res)
                return
            if self.path == "/step":
                res = _SESSION.step(str(body.get("action", "")), timeout=float(body.get("timeout_s", 180.0)))
                code = 500 if res.get("kind") == "error" else 200
                self._send_json(code, res)
                return
            if self.path == "/close":
                _SESSION.close()
                self._send_json(200, {"ok": True})
                return
        self._send_json(404, {"error": f"unknown path {self.path}"})


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), _Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _SESSION.close()
        server.server_close()


if __name__ == "__main__":
    main()
