"""WebArena-Verified (`ServiceNow/webarena-verified`) browser environment and upstream evaluator driver.

Upstream of record:
- Code & dataset: `ServiceNow/webarena-verified` @ `6473f72db5dcefc97b5725b59e734504edc28a21` (v1.2.3, Apache-2.0).
- Evaluator: `webarena_verified/api/internal/evaluator.py::WebArenaVerifiedEvaluator.evaluate_task`
  (`AgentResponseEvaluator` + `NetworkEventEvaluator`, zero LLM judge).

Why an isolated harness venv: `webarena-verified==1.2.3` pins `pydantic==2.12.0` while BenchRunner uses
`pydantic>=2.14.4`. Following `sets/swebench_lite.py`, `ensure_harness()` installs `webarena-verified==1.2.3`
into its own isolated venv under `<data>/webarena_verified_harness/<commit>/venv` (or uses `WEBARENA_VERIFIED_PYTHON`),
so `grade()` calls upstream's unmodified evaluator verbatim without altering BenchRunner's dependency graph.

Environment: 5 of 6 `am1n3e/webarena-verified-*` site containers (`shopping`, `shopping_admin`, `gitlab`,
`reddit`, `map`) are `linux/amd64`-only (`wikipedia` is `linux/arm64`). `check_ready()` refuses hosts whose
Docker daemon cannot execute `linux/amd64` containers, matching `terminal_bench.py` and `swebench_lite.py`.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import dataset
from ..sandbox import worker_env
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec, Unavailable
from ._browser import (
    COMMON_BROWSER_TOOLS,
    BrowserSession,
    build_obs_data,
    har_mutated_sites,
    parse_tool_action,
)

UPSTREAM_REPO = "ServiceNow/webarena-verified"
UPSTREAM_COMMIT = "6473f72db5dcefc97b5725b59e734504edc28a21"
UPSTREAM_VERSION = "1.2.3"
HARNESS_PACKAGE = f"webarena-verified=={UPSTREAM_VERSION}"
HARNESS_PYTHON = "3.12"
SCORER_SYMBOL = "webarena_verified/api/internal/evaluator.py::WebArenaVerifiedEvaluator.evaluate_task"
MAX_STEPS = 30

SITES: tuple[str, ...] = ("shopping", "shopping_admin", "reddit", "gitlab", "wikipedia", "map")

DEFAULT_SITE_URLS: dict[str, str] = {
    "shopping": "http://localhost:7770",
    "shopping_admin": "http://localhost:7780/admin",
    "reddit": "http://localhost:9999",
    "gitlab": "http://localhost:8023",
    "wikipedia": "http://localhost:8888",
    "map": "http://localhost:3000",
}

DEFAULT_ENV_CTRL_URLS: dict[str, str] = {
    "shopping": "http://localhost:7771",
    "shopping_admin": "http://localhost:7781",
    "reddit": "http://localhost:9998",
    "gitlab": "http://localhost:8024",
    "wikipedia": "http://localhost:8889",
    "map": "http://localhost:3001",
}

SITE_PLACEHOLDERS: dict[str, str] = {
    "__SHOPPING__": "shopping",
    "__SHOPPING_ADMIN__": "shopping_admin",
    "__REDDIT__": "reddit",
    "__GITLAB__": "gitlab",
    "__WIKIPEDIA__": "wikipedia",
    "__MAP__": "map",
}


def required_sites(sites: Sequence[str], start_urls: Sequence[str] = ()) -> tuple[str, ...]:
    """Union declared `sites` with any `__SITE__` placeholders referenced by `start_urls`."""
    found = {str(s) for s in sites if s}
    joined = " ".join(str(u) for u in start_urls if u)
    if joined:
        for placeholder, site in SITE_PLACEHOLDERS.items():
            if placeholder in joined:
                found.add(site)
    return tuple(sorted(found))

_SUBMIT_TOOL = ToolSpec(
    name="submit",
    description=(
        "Submit the WebArena-Verified FinalAgentResponse JSON object "
        "({task_type: RETRIEVE|MUTATE|NAVIGATE, status: SUCCESS|..., retrieved_data: [...]|null, error_details: ...|null}) "
        "and end the episode."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task_type": {"type": "string"},
            "status": {"type": "string"},
            "retrieved_data": {"type": ["array", "null"]},
            "error_details": {"type": ["string", "null"]},
        },
        "required": ["task_type", "status"],
    },
)

TOOLS: tuple[ToolSpec, ...] = (*COMMON_BROWSER_TOOLS, _SUBMIT_TOOL)

_NON_SCHEMA_SUBMIT_KEYS: frozenset[str] = frozenset({"early_stop", "capture_screenshot"})

_EVAL_WORKER_SCRIPT = """
import json, logging, sys
logging.disable(logging.CRITICAL)
from webarena_verified.api import WebArenaVerified
from webarena_verified.types.config import WebArenaVerifiedConfig

req = json.loads(sys.stdin.read())
envs = {site: {"urls": [url]} for site, url in req["environment_urls"].items()}
cfg = WebArenaVerifiedConfig(environments=envs)
wa = WebArenaVerified(config=cfg)
res = wa.evaluate_task(
    task_id=int(req["task_id"]),
    agent_response=req["agent_response"],
    network_trace=req["network_trace"],
)
print(json.dumps(res.model_dump(mode="json")))
"""


@dataclass(frozen=True)
class TaskRow:
    task_id: int
    intent_template_id: int
    sites: tuple[str, ...]
    start_urls: tuple[str, ...]
    intent: str
    is_hard: bool
    revision: int
    evaluators: tuple[str, ...]


def site_urls_from_env() -> dict[str, str]:
    urls = dict(DEFAULT_SITE_URLS)
    raw = os.environ.get("WEBARENA_SITE_URLS", "").strip()
    if raw:
        try:
            overrides = json.loads(raw)
        except ValueError as exc:
            raise Misconfigured(f"WEBARENA_SITE_URLS must be valid JSON mapping: {exc}") from exc
        if isinstance(overrides, Mapping):
            for k, v in overrides.items():
                if k in urls and isinstance(v, str) and v.strip():
                    urls[k] = v.strip()
    for site in SITES:
        env_key = f"WEBARENA_{site.upper()}_URL"
        val = os.environ.get(env_key, "").strip()
        if val:
            urls[site] = val
    return urls


def resolve_start_urls(raw_urls: Sequence[str] | tuple[str, ...], site_urls: Mapping[str, str]) -> list[str]:
    out: list[str] = []
    for url in raw_urls:
        resolved = str(url)
        for token, site in SITE_PLACEHOLDERS.items():
            if token in resolved and site in site_urls:
                resolved = resolved.replace(token, site_urls[site].rstrip("/"))
        out.append(resolved)
    return out


def load_tasks(raw_dir: Path | None = None) -> dict[int, TaskRow]:
    root = raw_dir or (dataset.default_data_dir() / "webarena_verified" / "raw")
    data_path = root / "webarena-verified.json"
    if not data_path.is_file():
        return {}
    hard_path = root / "webarena-verified-hard.json"
    hard_ids: set[int] = set()
    if hard_path.is_file():
        hard_ids = {int(tid) for tid in json.loads(hard_path.read_text(encoding="utf-8")).get("task_ids", ())}
    rows = json.loads(data_path.read_text(encoding="utf-8"))
    out: dict[int, TaskRow] = {}
    for row in rows:
        tid = int(row["task_id"])
        out[tid] = TaskRow(
            task_id=tid,
            intent_template_id=int(row["intent_template_id"]),
            sites=tuple(str(s) for s in row.get("sites", ())),
            start_urls=tuple(str(u) for u in row.get("start_urls", ())),
            intent=str(row["intent"]),
            is_hard=tid in hard_ids,
            revision=int(row.get("revision", 1)),
            evaluators=tuple(str(e.get("evaluator", "")) for e in row.get("eval", ())),
        )
    return out


# ---- Isolated upstream harness venv & Docker amd64 readiness ----


def harness_dir(root: Path | None = None) -> Path:
    return (root or dataset.default_data_dir()).expanduser() / "webarena_verified_harness" / UPSTREAM_COMMIT


def harness_python(root: Path | None = None) -> Path | None:
    """Locate the pinned `webarena-verified==1.2.3` interpreter, or None if absent/mismatched."""
    override = os.environ.get("WEBARENA_VERIFIED_PYTHON", "").strip()
    if override:
        py = Path(override).expanduser()
        return py if py.is_file() else None
    venv = harness_dir(root) / "venv"
    py = venv / "bin" / "python"
    if not py.is_file():
        return None
    meta = list((venv / "lib").glob(f"python*/site-packages/webarena_verified-{UPSTREAM_VERSION}.dist-info/METADATA"))
    return py if meta else None


def ensure_harness(root: Path | None = None) -> Path:
    """Install `webarena-verified==1.2.3` into its own isolated venv (never the BenchRunner venv)."""
    from .. import sandbox

    existing = harness_python(root)
    if existing is not None:
        return existing
    target = harness_dir(root)
    try:
        sandbox.ensure_venv(target / "venv", (HARNESS_PACKAGE,), python=HARNESS_PYTHON)
    except RuntimeError as exc:
        raise Misconfigured(f"webarena-verified harness install failed: {exc}") from exc
    installed = harness_python(root)
    if installed is None:
        raise Misconfigured(f"webarena-verified harness venv under {target} lacks version {UPSTREAM_VERSION}")
    return installed


@functools.cache
def amd64_problem() -> str | None:
    """Return why this host cannot run upstream's `linux/amd64` site containers, or None if it can."""
    from .. import sandbox

    sandbox.docker_supports_platform.cache_clear()
    problem = sandbox.docker_supports_platform("linux/amd64")
    if problem is None:
        return None
    return (
        f"{problem}; 5 of 6 upstream am1n3e/webarena-verified-* site images (shopping, shopping_admin, gitlab, "
        "reddit, map) are linux/amd64 only; run on an x86_64 host or enable Rosetta/QEMU emulation for Docker"
    )


def check_ready() -> None:
    """Verify linux/amd64 Docker support, pinned evaluator venv, and Playwright availability."""
    problems: list[str] = []
    if not os.environ.get("WEBARENA_SITE_URLS", "").strip():
        amd64 = amd64_problem()
        if amd64:
            problems.append(amd64)
    if harness_python() is None:
        problems.append(
            f"webarena-verified=={UPSTREAM_VERSION} evaluator venv not installed; "
            "run `python -m benchrunner.sets.webarena_verified setup` or set WEBARENA_VERIFIED_PYTHON"
        )
    try:
        __import__("playwright")
    except ImportError:
        problems.append("`playwright` is not installed for live WebArena-Verified browser episodes")
    if problems:
        raise Misconfigured("webarena_verified is not ready: " + "; ".join(problems))


# ---- Upstream evaluator invocation & result interpretation ----


def run_evaluator(
    task_id: int,
    agent_response: Any,
    network_trace: list[dict[str, Any]],
    *,
    environment_urls: Mapping[str, str] | None = None,
    python_path: Path | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Execute unmodified `webarena-verified==1.2.3` `WebArenaVerified.evaluate_task` in its isolated venv."""
    py = python_path or harness_python()
    if py is None:
        raise Misconfigured(
            f"webarena-verified=={UPSTREAM_VERSION} evaluator venv not installed; "
            "run `python -m benchrunner.sets.webarena_verified setup` or set WEBARENA_VERIFIED_PYTHON"
        )
    payload = {
        "task_id": int(task_id),
        "agent_response": agent_response,
        "network_trace": network_trace,
        "environment_urls": dict(environment_urls or site_urls_from_env()),
    }
    try:
        res = subprocess.run(
            [str(py), "-c", _EVAL_WORKER_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=worker_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ScoringError(f"webarena-verified evaluator timed out after {timeout_s:.0f}s on task {task_id}") from exc
    if res.returncode != 0:
        raise ScoringError(f"webarena-verified evaluator exited {res.returncode}: {res.stderr.strip()[-300:]}")
    try:
        return json.loads(res.stdout)
    except ValueError as exc:
        raise ScoringError(f"webarena-verified evaluator returned invalid JSON: {exc}") from exc


def interpret_result(result: Mapping[str, Any]) -> dict[str, float]:
    """Map upstream's `TaskEvalResult` JSON to BenchRunner metrics, keeping infra errors out of `0.0`."""
    if not isinstance(result, Mapping):
        raise ScoringError(f"webarena_verified expected mapping result, got {type(result).__name__}")
    status = str(result.get("status", "")).lower()
    if status == "success":
        return {"success": 1.0}
    if status in {"failure", "partial_match"}:
        return {"success": 0.0}
    if status == "error":
        err = str(result.get("error_msg") or "")
        # Hostile agent JSON payloads (e.g. runaway recursion depth) fail upstream evaluation -> 0.0.
        if "maximum recursion depth" in err.lower():
            return {"success": 0.0}
        # Missing/empty HAR traces, missing configs, or crashed evaluators are harness/infra failures.
        raise ScoringError(f"webarena_verified upstream evaluator error: {err or 'unknown error'}")
    raise ScoringError(f"webarena_verified unexpected upstream eval status: {status!r}")


# ---- Browser episode environment (runner-owned HAR recording + injectable backend seam) ----


_WA_SHORTCUTS: Mapping[str, tuple[str, dict[str, Any]]] = {
    "noop": ("scroll", {"delta_y": 0}),
    "submit_empty": (
        "submit",
        {"task_type": "RETRIEVE", "status": "UNKNOWN_ERROR", "retrieved_data": None, "error_details": "aborted"},
    ),
}


def parse_browser_action(raw: str) -> tuple[str, dict[str, Any]]:
    tool, args, obj = parse_tool_action(raw, shortcuts=_WA_SHORTCUTS)
    if tool == "invalid" and obj is not None and "task_type" in obj and "status" in obj:
        return "submit", dict(obj)
    return tool, args


def sanitize_agent_response(args: Mapping[str, Any]) -> dict[str, Any]:
    """Strip non-schema harness hint keys before upstream `FinalAgentResponse` validation."""
    return {k: v for k, v in args.items() if k not in _NON_SCHEMA_SUBMIT_KEYS}


def _reset_sites_if_configured(sites: tuple[str, ...]) -> None:
    if os.environ.get("WEBARENA_AUTO_RESET", "0").strip() not in {"1", "true", "yes"}:
        return
    for site in sites:
        ctrl = DEFAULT_ENV_CTRL_URLS.get(site)
        if not ctrl:
            continue
        req = urllib.request.Request(f"{ctrl}/reset", method="POST", data=b"")
        try:
            with urllib.request.urlopen(req, timeout=60):
                pass
        except (urllib.error.URLError, TimeoutError) as exc:
            raise Misconfigured(f"webarena_verified env-ctrl reset failed for {site} at {ctrl}: {exc}") from exc


class WebArenaVerifiedEnv:
    """BenchRunner `Env` for WebArena-Verified with runner-owned Playwright HAR capture."""

    name = "webarena_verified"

    def __init__(
        self,
        *,
        raw_dir: Path | None = None,
        tasks: Mapping[int, TaskRow] | None = None,
        backend_factory: Callable[[], Any] | None = None,
        site_urls: Mapping[str, str] | None = None,
        lease: Any = None,
        capture_screenshot: bool = False,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self._raw_dir = raw_dir
        self._tasks = dict(tasks) if tasks is not None else None
        self._backend_factory = backend_factory
        self._site_urls = dict(site_urls) if site_urls is not None else None
        self._lease = lease
        self._capture_screenshot = bool(capture_screenshot)
        self._max_steps = max_steps
        self._backend: Any = None
        self._task: TaskRow | None = None
        self._resolved_starts: list[str] = []
        self._step_count = 0
        self._submitted = False
        self._agent_response: Any = None
        self._network_trace: list[dict[str, Any]] = []

    def _task_map(self) -> dict[int, TaskRow]:
        if self._tasks is None:
            self._tasks = load_tasks(self._raw_dir)
        return self._tasks

    def _urls(self, required: Sequence[str] = ()) -> dict[str, str]:
        if self._lease is not None:
            leased = dict(getattr(self._lease, "urls", None) or {})
            urls = {**(dict(self._site_urls) if self._site_urls is not None else {}), **leased}
            missing = [site for site in required if not str(urls.get(site, "")).strip()]
            if missing:
                raise Unavailable(
                    f"{self.name}: active resource lease is missing required site key(s): "
                    f"{', '.join(sorted(missing))} (leased: {sorted(leased)})"
                )
            return urls
        return dict(self._site_urls) if self._site_urls is not None else site_urls_from_env()

    def _mark_lease_dirty(self) -> None:
        if self._lease is not None and hasattr(self._lease, "mark_dirty") and self._network_trace:
            dirty = har_mutated_sites(self._network_trace, self._urls())
            if dirty:
                self._lease.mark_dirty(*dirty)

    def reset(self, seed: int) -> Observation:
        tmap = self._task_map()
        tid = int(seed)
        if tid not in tmap:
            raise ValueError(f"unknown webarena_verified task_id {tid}")
        self.close()
        self._task = tmap[tid]
        self._step_count = 0
        self._submitted = False
        self._agent_response = None
        self._network_trace = []
        if self._lease is None and self._site_urls is None:
            _reset_sites_if_configured(self._task.sites)
        eff_sites = required_sites(self._task.sites, self._task.start_urls)
        urls = self._urls(eff_sites)
        resolved_starts = resolve_start_urls(self._task.start_urls, urls)
        start_url = resolved_starts[0] if resolved_starts else urls.get(self._task.sites[0], "about:blank")
        self._resolved_starts = resolved_starts or [start_url]
        headers = {"X-M2-Admin-Auto-Login": "true"} if "shopping_admin" in eff_sites else None
        login_sites = {s: urls[s] for s in eff_sites if s in urls}
        if self._backend_factory is None:
            self._backend = BrowserSession(record_har=True, capture_screenshot=self._capture_screenshot)
        else:
            self._backend = self._backend_factory()
        if isinstance(self._backend, BrowserSession):
            snap = self._backend.start(
                start_url,
                start_urls=self._resolved_starts,
                extra_headers=headers,
                login_sites=login_sites,
            )
        else:
            snap = self._backend.start(start_url, extra_headers=headers)
        return self._format_obs(snap, start_urls=resolved_starts)

    def _format_obs(
        self,
        snap: Mapping[str, Any],
        *,
        start_urls: list[str] | None = None,
        last_error: str = "",
    ) -> Observation:
        assert self._task is not None
        header = [
            f"Task {self._task.task_id}: {self._task.intent}",
            f"Sites: {', '.join(self._task.sites)}",
            f"URL: {snap.get('url', '')}",
            f"Title: {snap.get('title', '')}",
        ]
        if start_urls:
            header.append(f"Start URLs: {', '.join(start_urls)}")
        text = "\n".join(header) + "\n\n" + str(snap.get("text", ""))
        urls = self._urls()
        eff_sites = required_sites(self._task.sites, self._task.start_urls)
        task_site_urls = {s: urls[s] for s in eff_sites if s in urls} or urls
        return Observation(
            text=text,
            menu=(
                Choice(id="noop", text="scroll(0)"),
                Choice(id="submit_empty", text="submit(UNKNOWN_ERROR)"),
            ),
            tools=TOOLS,
            data=build_obs_data(
                snap,
                benchmark=self.name,
                instruction=self._task.intent,
                site_urls=task_site_urls,
                step=self._step_count,
                max_steps=self._max_steps,
                last_error=last_error,
                extra={
                    "task_id": self._task.task_id,
                    "sites": list(self._task.sites),
                    "start_urls": list(self._resolved_starts),
                },
            ),
        )

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._task is None or self._backend is None:
            raise RuntimeError("call reset() before step()")
        tool, args = parse_browser_action(action)
        self._step_count += 1
        if tool == "submit":
            self._submitted = True
            self._agent_response = sanitize_agent_response(args)
            self._network_trace = self._backend.finish_and_collect_har()
            self._backend = None
            self._mark_lease_dirty()
            return (
                Observation(text="", menu=(), data={"submitted": True, "trace_events": len(self._network_trace)}),
                Outcome(done=True, note="submitted"),
            )
        last_error = ""
        if tool == "invalid":
            last_error = f"Invalid browser action: {args.get('raw', '')}"
            snap: dict[str, Any] = {"url": "", "title": "", "text": last_error}
            note = "invalid_action"
        else:
            try:
                snap = self._backend.execute(tool, args)
                last_error = str(snap.get("last_error") or "")
                note = "browser_error" if last_error else "ok"
            except Exception as exc:
                last_error = f"Browser action error ({tool}): {exc}"
                snap = {"url": "", "title": "", "text": last_error}
                note = "browser_error"
        if self._step_count >= self._max_steps:
            self._network_trace = self._backend.finish_and_collect_har()
            self._backend = None
            self._mark_lease_dirty()
            return (
                Observation(text=str(snap.get("text", "")), menu=(), data={"step": self._step_count, "max_steps": self._max_steps}),
                Outcome(done=True, reward=0.0, success=False, note="max_steps reached"),
            )
        return self._format_obs(snap, last_error=last_error), Outcome(done=False, note=note)

    def metrics(self) -> dict[str, Any]:
        return {
            "task_id": self._task.task_id if self._task else -1,
            "submitted": self._submitted,
            "agent_response": self._agent_response,
            "network_trace": self._network_trace,
            "environment_urls": self._urls(),
            "steps": self._step_count,
        }

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None


def make_env(
    *,
    raw_dir: Path | None = None,
    site_urls: Mapping[str, str] | None = None,
    lease: Any = None,
    capture_screenshot: bool = False,
) -> WebArenaVerifiedEnv:
    return WebArenaVerifiedEnv(raw_dir=raw_dir, site_urls=site_urls, lease=lease, capture_screenshot=capture_screenshot)


__all__ = [
    "DEFAULT_ENV_CTRL_URLS",
    "DEFAULT_SITE_URLS",
    "HARNESS_PACKAGE",
    "MAX_STEPS",
    "SCORER_SYMBOL",
    "SITES",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "UPSTREAM_VERSION",
    "TaskRow",
    "WebArenaVerifiedEnv",
    "amd64_problem",
    "check_ready",
    "ensure_harness",
    "harness_dir",
    "harness_python",
    "interpret_result",
    "load_tasks",
    "make_env",
    "parse_browser_action",
    "required_sites",
    "resolve_start_urls",
    "run_evaluator",
    "sanitize_agent_response",
    "site_urls_from_env",
]
