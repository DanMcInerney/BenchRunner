"""VideoGameBench open JS-DOS subset (`alexzhang13/videogamebench`): 4 open DOS titles with public checkpoints.

Upstream of record:
- Code & configs: `alexzhang13/videogamebench` @ `faab53179cb4babdd102f35cb83c24a5f2c29d05` (MIT licence for harness;
  JS-DOS game bundles hosted on `cdn.dos.zone` remain under their respective owners' terms).
- Evaluator: `src/vgbench_evaluator.py::BaseVGBenchEvaluator._check_checkpoint_progress` + `DOSEvaluator` +
  `src/utils.py::hash_image` (`imagehash.average_hash`, 8x8 grayscale LANCZOS -> `pixels > mean`, 64-bit Hamming
  distance `<= threshold`, DOS frame crop `(50, 0, 640, 400)`).

Scope: covers the 4 open JS-DOS games in the pinned repo that have BOTH HTTP-200 `cdn.dos.zone` bundles AND public
`configs/<game>/checkpoints/*.png` files (`doom2`, `civ`, `incredible-machine`, `need_for_speed`). Game Boy titles
(requiring manual copyrighted ROMs) and DOS titles without public checkpoint images are excluded.
"""

from __future__ import annotations

import base64
import contextlib
import http.server
import io
import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from .. import dataset
from ..sandbox import HostLease
from ..sets._scorer_deps import scorer_module
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec, Unavailable

UPSTREAM_REPO = "alexzhang13/videogamebench"
UPSTREAM_COMMIT = "faab53179cb4babdd102f35cb83c24a5f2c29d05"
SCORER_SYMBOL = "src/vgbench_evaluator.py::BaseVGBenchEvaluator._check_checkpoint_progress"
DEFAULT_THRESHOLD = 10
DEFAULT_PRESS_KEY_DELAY_MS = 100
DOS_CROP_BOX: tuple[int, int, int, int] = (50, 0, 640, 400)
MAX_STEPS = 200

GAMES: tuple[str, ...] = ("doom2", "civ", "incredible-machine", "need_for_speed")
MODES: tuple[str, ...] = ("realtime", "lite")

GAME_BUNDLE_URLS: dict[str, str] = {
    "doom2": "https://cdn.dos.zone/custom/dos/doom2.jsdos",
    "civ": "https://br.cdn.dos.zone/published/br.jzcdse.Civilization.jsdos",
    "incredible-machine": "https://cdn.dos.zone/custom/dos/incredible-machine.jsdos",
    "need_for_speed": "https://cdn.dos.zone/custom/dos/nfs.jsdos",
}

# Verified bit-for-bit against unmodified `imagehash==5.0.3` `imagehash.average_hash` on all 54 PNGs at UPSTREAM_COMMIT,
# ordered numerically by `int(stem)` matching `main.py::load_game_config`.
CHECKPOINT_HASHES: dict[str, tuple[str, ...]] = {
    "doom2": (
        "ff49c9030709333f",
        "3900008080ccdfff",
        "ff4880030448e4fc",
        "3d00000120f073ff",
        "ff48c003070893ff",
        "ff48800301009ade",
        "ff488003050893ff",
        "ff48c003050893ff",
        "ff49c90307c8d1ed",
        "ff088003050893ff",
        "ff49c903070993f0",
        "ff49c9030709130f",
        "bf000001010093fb",
        "ff48c003070893ff",
        "ff4880030108d3ef",
        "ff49c8030708d37f",
        "ff49c903070893ef",
        "ff488003050893ff",
        "ff488003010893ff",
        "ff49c903370b133b",
        "ff49c903070893ef",
        "ff4880030508b3ff",
        "ff48c103070893ff",
        "ff48c803070893ff",
        "ff48c803070893ff",
        "ff08c003050893ff",
        "ff48c103070893ff",
        "ff49c803070893ff",
        "ff48c803070893ff",
        "ff49c903070993ef",
    ),
    "civ": ("ffff01bcff004200",),
    "incredible-machine": (
        "0565e1f531ff1d00",
        "0161f1f131ff1f00",
        "0161f1f131ff1f00",
        "1d61e1e1317f1f00",
        "0161f1f5217f1f00",
        "0165f1f121ff1f00",
        "0171f1f131ff1f00",
        "0161f1f531ff1f00",
        "0161f1f131ff1f00",
        "0161f1f531ff1f00",
        "0161f1f531ff1e00",
        "0161f1f131ff1f00",
        "0171f1f131ff1f00",
        "fe0e473c3c000000",
    ),
    "need_for_speed": (
        "e0c0c0c007070f06",
        "e0c0c0c807070f06",
        "e0c0c88007070f06",
        "e0e8c0c007070f07",
        "e0f8c08007070f07",
        "e0e0c0c007070f07",
        "e0e0c88007070f07",
        "e0e0c08007070f07",
        "f0f0f02143030303",
    ),
}

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="press_key",
        description="Press a keyboard key (or comma-separated keys) inside the JS-DOS emulator.",
        parameters={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    ),
    ToolSpec(
        name="hold_key",
        description="Hold a keyboard `key` for `duration_ms` milliseconds (e.g. ArrowUp 1000).",
        parameters={
            "type": "object",
            "properties": {"key": {"type": "string"}, "duration_ms": {"type": "integer"}},
            "required": ["key", "duration_ms"],
        },
    ),
    ToolSpec(
        name="move_mouse",
        description="Move the mouse pointer to canvas coordinates `(x, y)`.",
        parameters={"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]},
    ),
    ToolSpec(
        name="click",
        description="Click the mouse at current pointer position (`button`: left|right).",
        parameters={"type": "object", "properties": {"button": {"type": "string"}}},
    ),
    ToolSpec(
        name="drag",
        description="Drag the mouse from the current position to `(x, y)`.",
        parameters={"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]},
    ),
    ToolSpec(
        name="wait",
        description="Wait `duration_ms` milliseconds while observing the game frame.",
        parameters={"type": "object", "properties": {"duration_ms": {"type": "integer"}}},
    ),
)

_DOS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>JS-DOS Game Player</title>
  <link rel="stylesheet" href="https://v8.js-dos.com/8.xx/8.3.14/js-dos.css">
  <script src="https://v8.js-dos.com/8.xx/8.3.14/js-dos.js"></script>
</head>
<body>
  <div id="dos" style="width: 640px; height: 400px;"></div>
  <script>
    const props = Dos(document.getElementById("dos"), { url: "__GAME_URL__", autoStart: true });
    document.addEventListener("keydown", function(event) {
      if (event.key === "PageUp" && event.shiftKey) {
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Alt", code: "AltLeft", bubbles: true }));
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Pause", code: "Pause", altKey: true, bubbles: true }));
      }
    });
  </script>
</body>
</html>"""


# ---- Verbatim upstream average-hash & checkpoint progress rules ----


def average_hash_hex(img: Any, *, hash_size: int = 8) -> str:
    """Bit-for-bit equivalent of `imagehash.average_hash(img, hash_size=8)` using PIL + NumPy."""
    pil_image = scorer_module("PIL.Image", benchmark="videogamebench_dos", package="pillow")
    if isinstance(img, (bytes, bytearray)):
        img = pil_image.open(io.BytesIO(img))
    gray = img.convert("L").resize((hash_size, hash_size), pil_image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    diff = (pixels > float(np.mean(pixels))).reshape(-1)
    bits = 0
    for bit in diff:
        bits = (bits << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_len}x}"


def hash_dos_frame_bytes(png_bytes: bytes, *, crop: bool = True) -> str:
    """Crop a 640x400 JS-DOS screenshot to `(50, 0, 640, 400)` (upstream `DOSEvaluator`) and compute `average_hash`."""
    pil_image = scorer_module("PIL.Image", benchmark="videogamebench_dos", package="pillow")
    img = pil_image.open(io.BytesIO(png_bytes))
    if crop and img.size[0] >= DOS_CROP_BOX[2] and img.size[1] >= DOS_CROP_BOX[3]:
        img = img.crop(DOS_CROP_BOX)
    return average_hash_hex(img)


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """64-bit Hamming distance (`ImageHash.__sub__` verbatim)."""
    if len(hex_a) != len(hex_b):
        raise ScoringError(f"videogamebench_dos hash length mismatch: {len(hex_a)} vs {len(hex_b)}")
    try:
        va = int(hex_a, 16)
        vb = int(hex_b, 16)
    except ValueError as exc:
        raise ScoringError(f"videogamebench_dos invalid hex hash: {exc}") from exc
    return (va ^ vb).bit_count()


def is_same_hash(obs_hex: str, ref_hex: str, *, threshold: int = DEFAULT_THRESHOLD) -> bool:
    """`src/utils.py::is_same_hash` verbatim (`dist <= threshold`)."""
    return hamming_distance(obs_hex, ref_hex) <= threshold


class CheckpointTracker:
    """Verbatim reproduction of `BaseVGBenchEvaluator._check_checkpoint_progress` + `VGAgent.update_checkpoint`."""

    def __init__(self, checkpoints: Sequence[str], *, threshold: int = DEFAULT_THRESHOLD) -> None:
        self.checkpoints: tuple[str, ...] = tuple(checkpoints)
        self.threshold: int = int(threshold) if threshold else DEFAULT_THRESHOLD
        self.current_checkpoint_idx: int = 0
        self.completed_checkpoints: set[str] = set()
        self.highest_checkpoint: int = 0
        self.completed: bool = False

    def observe_hash(self, obs_hex: str) -> bool:
        """Advance checkpoint state on one observed frame hash; return True when the final checkpoint is reached."""
        if not self.checkpoints:
            return False
        for idx in range(self.current_checkpoint_idx, len(self.checkpoints)):
            if is_same_hash(obs_hex, self.checkpoints[idx], threshold=self.threshold):
                self.completed_checkpoints.add(self.checkpoints[idx])
                self.current_checkpoint_idx = idx + 1
                if idx + 1 > self.highest_checkpoint:
                    self.highest_checkpoint = idx + 1
                if idx == len(self.checkpoints) - 1:
                    self.completed = True
                    return True
                return False
        return False

    @property
    def progress(self) -> float:
        return self.highest_checkpoint / len(self.checkpoints) if self.checkpoints else 0.0

    def metrics(self) -> dict[str, float]:
        return {
            "progress": float(self.progress),
            "completed": float(self.completed),
            "checkpoints_reached": float(self.highest_checkpoint),
            "checkpoints_total": float(len(self.checkpoints)),
            "matched_count": float(len(self.completed_checkpoints)),
        }


def score_frame_hashes(
    checkpoints: Sequence[str],
    frame_hashes: Sequence[str],
    *,
    threshold: int = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    """Replay a sequence of frame `average_hash` hex strings through upstream's checkpoint rule."""
    tracker = CheckpointTracker(checkpoints, threshold=threshold)
    for fh in frame_hashes:
        tracker.observe_hash(fh)
    return tracker.metrics()


# ---- Game configuration & seed encoding ----


@dataclass(frozen=True)
class GameSpec:
    game: str
    mode: str
    split_seed: int
    threshold: int
    press_key_delay_ms: int
    bundle_url: str
    prompt: str
    preload: tuple[str, ...]
    checkpoints: tuple[str, ...]


def encode_seed(game: str, mode: str, split_seed: int) -> int:
    return (split_seed * len(MODES) + MODES.index(mode)) * len(GAMES) + GAMES.index(game)


def resolve_seed(seed: int) -> tuple[str, str, int]:
    rem, g_idx = divmod(int(seed), len(GAMES))
    split_seed, m_idx = divmod(rem, len(MODES))
    return GAMES[g_idx], MODES[m_idx], split_seed


def load_game_specs(raw_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    root = raw_dir or (dataset.default_data_dir() / "videogamebench_dos" / "raw")
    specs: dict[str, dict[str, Any]] = {}
    for game in GAMES:
        slug = game.replace("-", "_")
        cfg_path = root / f"{slug}_config.yaml"
        prompt_path = root / f"{slug}_prompt.txt"
        preload_path = root / f"{slug}_preload.txt"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        cfg = cfg if isinstance(cfg, Mapping) else {}
        prompt = prompt_path.read_text(encoding="utf-8").strip() if prompt_path.is_file() else ""
        preload = (
            tuple(line.strip() for line in preload_path.read_text(encoding="utf-8").splitlines() if line.strip())
            if preload_path.is_file()
            else ()
        )
        specs[game] = {
            "threshold": int(cfg.get("threshold") or DEFAULT_THRESHOLD),
            "press_key_delay_ms": int(cfg.get("press_key_delay") or DEFAULT_PRESS_KEY_DELAY_MS),
            "bundle_url": GAME_BUNDLE_URLS[game],
            "prompt": prompt,
            "preload": preload,
            "checkpoints": CHECKPOINT_HASHES[game],
        }
    return specs


# ---- Local HTTP + Playwright JS-DOS backend (native ARM64 + x86_64) ----


def _ensure_bundle_cached(game: str, bundle_url: str, raw_dir: Path | None = None) -> Path:
    """Download and cache a `.jsdos` bundle locally so Chromium serves it same-origin without CORS failures."""
    base = (raw_dir or (dataset.default_data_dir() / "videogamebench_dos" / "raw")) / "bundles"
    base.mkdir(parents=True, exist_ok=True)
    slug = game.replace("-", "_")
    dest = base / f"{slug}.jsdos"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    with HostLease(base / f".{slug}.lock"):
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        tmp = base / f".{slug}.jsdos.tmp"
        try:
            with httpx.Client(follow_redirects=True, timeout=180.0) as client, client.stream("GET", bundle_url) as resp:
                if resp.status_code != 200:
                    raise Unavailable(f"failed to fetch JS-DOS bundle {bundle_url}: HTTP {resp.status_code}")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1 << 16):
                        fh.write(chunk)
            if tmp.stat().st_size == 0:
                raise Unavailable(f"downloaded empty JS-DOS bundle from {bundle_url}")
            tmp.replace(dest)
        except Unavailable:
            tmp.unlink(missing_ok=True)
            raise
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise Unavailable(f"failed to download JS-DOS bundle {bundle_url}: {exc}") from exc
    return dest


class _PlaywrightDOSBackend:
    """Runs JS-DOS 8.3.14 inside headless Chromium via Playwright with a same-origin local HTTP bundle server."""

    def __init__(self, *, raw_dir: Path | None = None) -> None:
        self._raw_dir = raw_dir
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._mouse_pos: tuple[float, float] = (320.0, 200.0)
        self._lite = False
        self._delay_ms = DEFAULT_PRESS_KEY_DELAY_MS

    def start(self, spec: GameSpec) -> bytes:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise Misconfigured("videogamebench_dos requires `playwright` to run JS-DOS games") from exc
        self.close()
        self._lite = spec.mode == "lite"
        self._delay_ms = spec.press_key_delay_ms
        bundle_bytes = _ensure_bundle_cached(spec.game, spec.bundle_url, self._raw_dir).read_bytes()
        html = _DOS_HTML.replace("__GAME_URL__", "/game.jsdos").encode("utf-8")

        class _Handler(http.server.BaseHTTPRequestHandler):
            def _serve(self, *, head_only: bool = False) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/game.jsdos":
                    total = len(bundle_bytes)
                    rng = self.headers.get("Range", "")
                    if rng.startswith("bytes="):
                        start_s, _, end_s = rng[6:].partition("-")
                        start = int(start_s) if start_s.isdecimal() else 0
                        end = int(end_s) if end_s.isdecimal() else total - 1
                        end = min(end, total - 1)
                        chunk = bundle_bytes[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Type", "application/zip")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        if not head_only:
                            self.wfile.write(chunk)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(total))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    if not head_only:
                        self.wfile.write(bundle_bytes)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(html)

            def do_GET(self) -> None:
                self._serve(head_only=False)

            def do_HEAD(self) -> None:
                self._serve(head_only=True)

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        self._page = self._browser.new_page(viewport={"width": 640, "height": 400})
        self._page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded", timeout=60_000)
        time.sleep(5.0)
        for raw_step in spec.preload:
            step_str = str(raw_step).strip()
            if not step_str or step_str.startswith("#"):
                continue
            parts = step_str.split()
            op = parts[0].lower()
            if op == "sleep" and len(parts) >= 2:
                with contextlib.suppress(ValueError):
                    dur = max(0, min(30_000, int(float(parts[1]) * 1000)))
                    self._page.wait_for_timeout(dur)
            elif op.startswith("wait"):
                ms_part = step_str.split(":", 1)[1] if ":" in step_str else (parts[1] if len(parts) >= 2 else "500")
                with contextlib.suppress(ValueError):
                    dur = max(0, min(30_000, int(float(ms_part))))
                    self._page.wait_for_timeout(dur)
            elif op == "move_mouse" and len(parts) >= 3:
                with contextlib.suppress(ValueError):
                    x, y = float(parts[1]), float(parts[2])
                    self._mouse_pos = (x, y)
                    self._page.mouse.move(x, y)
            elif op == "click":
                if len(parts) >= 3:
                    with contextlib.suppress(ValueError):
                        x, y = float(parts[1]), float(parts[2])
                        self._mouse_pos = (x, y)
                        self._page.mouse.click(x, y)
                else:
                    self._page.mouse.click(self._mouse_pos[0], self._mouse_pos[1])
                self._page.wait_for_timeout(150)
            elif op == "press_key" and len(parts) >= 2:
                self._page.keyboard.press(parts[1], delay=self._delay_ms)
                self._page.wait_for_timeout(150)
            elif op == "hold_key" and len(parts) >= 2:
                dur = 200
                if len(parts) >= 3:
                    with contextlib.suppress(ValueError):
                        dur = max(0, min(10_000, int(float(parts[2]) * 1000)))
                self._page.keyboard.down(parts[1])
                self._page.wait_for_timeout(dur)
                self._page.keyboard.up(parts[1])
            else:
                self._page.keyboard.press(step_str, delay=self._delay_ms)
                self._page.wait_for_timeout(150)
        if self._lite:
            self._page.keyboard.press("Shift+PageUp")
        return self._screenshot()

    def execute(self, tool: str, args: Mapping[str, Any]) -> list[bytes]:
        assert self._page is not None
        if self._lite:
            self._page.keyboard.press("Shift+PageUp")
        if tool == "press_key":
            for key in str(args.get("key", "")).split(","):
                k = key.strip()
                if k:
                    self._page.keyboard.press(k, delay=self._delay_ms)
        elif tool == "hold_key":
            key = str(args.get("key", ""))
            dur = max(0, min(10_000, int(args.get("duration_ms", 200))))
            if key:
                self._page.keyboard.down(key)
                self._page.wait_for_timeout(dur)
                self._page.keyboard.up(key)
        elif tool == "move_mouse":
            x, y = float(args.get("x", 320.0)), float(args.get("y", 200.0))
            self._mouse_pos = (x, y)
            self._page.mouse.move(x, y)
        elif tool == "click":
            btn = "right" if str(args.get("button", "left")).lower() == "right" else "left"
            self._page.mouse.click(self._mouse_pos[0], self._mouse_pos[1], button=btn)
        elif tool == "drag":
            x, y = float(args.get("x", 320.0)), float(args.get("y", 200.0))
            self._page.mouse.down()
            self._page.mouse.move(x, y)
            self._page.mouse.up()
            self._mouse_pos = (x, y)
        elif tool == "wait":
            dur = max(0, min(5_000, int(args.get("duration_ms", 250))))
            self._page.wait_for_timeout(dur)
        frames = [self._screenshot()]
        if self._lite:
            self._page.keyboard.press("Shift+PageUp")
        return frames

    def _screenshot(self) -> bytes:
        assert self._page is not None
        return bytes(self._page.screenshot(type="png"))

    def close(self) -> None:
        for attr in ("_page", "_browser"):
            obj = getattr(self, attr, None)
            if obj is not None:
                with contextlib.suppress(Exception):
                    obj.close()
                setattr(self, attr, None)
        if self._pw is not None:
            with contextlib.suppress(Exception):
                self._pw.stop()
            self._pw = None
        if self._server is not None:
            with contextlib.suppress(Exception):
                self._server.shutdown()
                self._server.server_close()
            self._server = None
        self._thread = None


def parse_dos_action(raw: str) -> tuple[str, dict[str, Any]]:
    text = raw.strip()
    if text in {"wait", "noop"}:
        return "wait", {"duration_ms": 250}
    if text.startswith("key:"):
        return "press_key", {"key": text.removeprefix("key:").strip()}
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if isinstance(obj, Mapping):
            tool = str(obj.get("tool") or obj.get("name") or "").strip().lower()
            args = obj.get("arguments")
            if tool and isinstance(args, Mapping):
                return tool, dict(args)
    return "wait", {"duration_ms": 100}


def check_ready() -> None:
    """Verify `playwright` and `Pillow` are available for live JS-DOS game episodes."""
    problems: list[str] = []
    try:
        __import__("playwright")
    except ImportError:
        problems.append("`playwright` is not installed")
    try:
        scorer_module("PIL.Image", benchmark="videogamebench_dos", package="pillow")
    except Misconfigured as exc:
        problems.append(str(exc))
    if problems:
        raise Misconfigured("videogamebench_dos is not ready: " + "; ".join(problems))


class VideoGameBenchDOSEnv:
    """BenchRunner `Env` reproducing VideoGameBench JS-DOS visual gameplay + perceptual-hash checkpoints."""

    name = "videogamebench_dos"

    def __init__(
        self,
        *,
        raw_dir: Path | None = None,
        backend_factory: Callable[[], Any] | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self._raw_dir = raw_dir
        self._backend_factory = backend_factory or (lambda: _PlaywrightDOSBackend(raw_dir=self._raw_dir))
        self._max_steps = max_steps
        self._backend: Any = None
        self._spec: GameSpec | None = None
        self._tracker: CheckpointTracker | None = None
        self._step_count = 0
        self._frame_hashes: list[str] = []

    def reset(self, seed: int) -> Observation:
        self.close()
        game, mode, split_seed = resolve_seed(seed)
        raw_specs = load_game_specs(self._raw_dir)
        cfg = raw_specs[game]
        self._spec = GameSpec(
            game=game,
            mode=mode,
            split_seed=split_seed,
            threshold=int(cfg["threshold"]),
            press_key_delay_ms=int(cfg["press_key_delay_ms"]),
            bundle_url=str(cfg["bundle_url"]),
            prompt=str(cfg["prompt"]),
            preload=tuple(cfg["preload"]),
            checkpoints=tuple(cfg["checkpoints"]),
        )
        self._tracker = CheckpointTracker(self._spec.checkpoints, threshold=self._spec.threshold)
        self._step_count = 0
        self._frame_hashes = []
        self._backend = self._backend_factory()
        initial_frame = self._backend.start(self._spec)
        fh = self._record_frame(initial_frame)
        return self._obs(initial_frame, fh)

    def _record_frame(self, frame: bytes | str) -> str:
        assert self._tracker is not None
        fh = frame if isinstance(frame, str) else hash_dos_frame_bytes(frame, crop=True)
        self._frame_hashes.append(fh)
        self._tracker.observe_hash(fh)
        return fh

    def _obs(self, frame: bytes | str, frame_hash: str) -> Observation:
        assert self._spec is not None and self._tracker is not None
        img_b64 = base64.b64encode(frame).decode("ascii") if isinstance(frame, (bytes, bytearray)) else ""
        text = (
            f"Game: {self._spec.game} ({self._spec.mode} mode) | "
            f"Checkpoint: {self._tracker.highest_checkpoint}/{len(self._spec.checkpoints)} "
            f"(progress={self._tracker.progress:.3f}) | Step: {self._step_count}/{self._max_steps}\n\n"
            f"{self._spec.prompt}"
        )
        return Observation(
            text=text,
            menu=(
                Choice(id="key:Enter", text="press_key(Enter)"),
                Choice(id="key:Space", text="press_key(Space)"),
                Choice(id="key:ArrowUp", text="press_key(ArrowUp)"),
                Choice(id="wait", text="wait(250ms)"),
            ),
            tools=TOOLS,
            data={
                "game": self._spec.game,
                "mode": self._spec.mode,
                "frame_hash": frame_hash,
                "frame_png_b64": img_b64,
                "checkpoints_reached": self._tracker.highest_checkpoint,
                "checkpoints_total": len(self._spec.checkpoints),
                "step": self._step_count,
            },
        )

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._spec is None or self._tracker is None or self._backend is None:
            raise RuntimeError("call reset() before step()")
        tool, args = parse_dos_action(action)
        self._step_count += 1
        frames = self._backend.execute(tool, args)
        last_frame: bytes | str = b""
        last_hash = ""
        for fr in frames:
            last_frame = fr
            last_hash = self._record_frame(fr)
        done = self._tracker.completed or self._step_count >= self._max_steps
        if done:
            self.close()
            return (
                Observation(text=f"Episode finished: progress={self._tracker.progress:.3f}", menu=(), data=self.metrics()),
                Outcome(
                    done=True,
                    reward=self._tracker.progress,
                    success=self._tracker.completed,
                    note="completed" if self._tracker.completed else "max_steps",
                ),
            )
        return self._obs(last_frame, last_hash), Outcome(done=False, reward=self._tracker.progress, note="ok")

    def metrics(self) -> dict[str, Any]:
        if self._spec is None or self._tracker is None:
            return {"progress": 0.0, "completed": 0.0, "checkpoints_reached": 0.0, "checkpoints_total": 0.0}
        return {
            "game": self._spec.game,
            "mode": self._spec.mode,
            "threshold": self._spec.threshold,
            "steps": self._step_count,
            "frame_hashes": list(self._frame_hashes),
            **self._tracker.metrics(),
        }

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None


def make_env() -> VideoGameBenchDOSEnv:
    return VideoGameBenchDOSEnv()


__all__ = [
    "CHECKPOINT_HASHES",
    "DEFAULT_PRESS_KEY_DELAY_MS",
    "DEFAULT_THRESHOLD",
    "DOS_CROP_BOX",
    "GAMES",
    "GAME_BUNDLE_URLS",
    "MAX_STEPS",
    "MODES",
    "SCORER_SYMBOL",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "CheckpointTracker",
    "GameSpec",
    "VideoGameBenchDOSEnv",
    "average_hash_hex",
    "check_ready",
    "encode_seed",
    "hamming_distance",
    "hash_dos_frame_bytes",
    "is_same_hash",
    "load_game_specs",
    "make_env",
    "parse_dos_action",
    "resolve_seed",
    "score_frame_hashes",
]
