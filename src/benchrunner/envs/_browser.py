"""Shared headless Chromium driver for BenchRunner web environments.

Single owner of:
- Explicit `BrowserState` lifecycle (`IDLE | READY | BLOCKED_CAPTCHA | CLOSED`)
- Thread-local Chromium reuse (`--disable-dev-shm-usage`) + per-episode `BrowserContext` & HAR tempdirs
- Cached per-origin `storage_state` auto-login + `X-M2-Admin-Auto-Login` header
- Structured DOM extraction (`data-wa-id`, ARIA `checked`/`pressed`, slider `min`/`max`/`valuenow`,
  tables, headings, alerts, rating metrics, viewport geometry, tabs, compact text)
- Settled navigation, blank-body retry, robust actions (`wa_id`/`element_id` or `selector`),
  compact JPEG screenshots, downscaled JPEG input-image caching, and non-bypassing CAPTCHA detection.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import re
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from .. import dataset, resources
from ..types import Misconfigured, ToolSpec, Unavailable

DEFAULT_VIEWPORT: tuple[int, int] = (1280, 800)
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
ADMIN_AUTO_LOGIN_HEADER = "admin:admin1234"

# Standard public test-user credentials baked into upstream WebArena & VisualWebArena Docker images.
SITE_LOGIN_SPECS: dict[str, dict[str, str]] = {
    "shopping": {"login_path": "/customer/account/login/", "user_sel": "#email", "pass_sel": "#pass", "submit_sel": "#send2", "username": "emma.lopez@gmail.com", "password": "Password.123"},
    "reddit": {"login_path": "/login", "user_sel": 'input[name="_username"]', "pass_sel": 'input[name="_password"]', "submit_sel": 'button[type="submit"]', "username": "MarvelsGrantMan136", "password": "test1234"},
    "classifieds": {"login_path": "/index.php?page=login", "user_sel": "#email", "pass_sel": "#password", "submit_sel": 'button[type="submit"]', "username": "blake.sullivan@gmail.com", "password": "Password.123"},
    "gitlab": {"login_path": "users/sign_in", "user_sel": "#user_login", "pass_sel": "#user_password", "submit_sel": 'button[type="submit"], input[type="submit"]', "username": "byteblaze", "password": "hello1234"},
}


def _tool(name: str, desc: str, props: dict[str, dict[str, Any]], req: Sequence[str] = ()) -> ToolSpec:
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if req:
        schema["required"] = list(req)
    return ToolSpec(name=name, description=desc, parameters=schema)


_TARGET_PROPS: dict[str, dict[str, Any]] = {"wa_id": {"type": "string"}, "selector": {"type": "string"}}
_SHOT_PROP: dict[str, dict[str, Any]] = {"capture_screenshot": {"type": "boolean"}}

COMMON_BROWSER_TOOLS: tuple[ToolSpec, ...] = (
    _tool("goto", "Navigate the browser page to `url`.", {"url": {"type": "string"}}, ("url",)),
    _tool("click", "Click the element matching `wa_id` or Playwright CSS/text `selector`.", {**_TARGET_PROPS, **_SHOT_PROP}),
    _tool("click_xy", "Click viewport coordinates `(x, y)` (normalized `[0, 1]` or pixels).", {"x": {"type": "number"}, "y": {"type": "number"}, **_SHOT_PROP}, ("x", "y")),
    _tool("fill", "Clear and fill `value` into `wa_id`/`selector` (optionally press Enter if `press_enter` is true).", {**_TARGET_PROPS, "value": {"type": "string"}, "press_enter": {"type": "boolean"}, **_SHOT_PROP}, ("value",)),
    _tool("press", "Press keyboard `key` on `wa_id`/`selector` or active element.", {"key": {"type": "string"}, **_TARGET_PROPS}, ("key",)),
    _tool("select_option", "Select `value` or `label` in `<select>` matching `wa_id`/`selector`.", {**_TARGET_PROPS, "value": {"type": "string"}, "label": {"type": "string"}}),
    _tool("scroll", "Scroll vertically by `delta_y` pixels (+down, -up).", {"delta_y": {"type": "integer"}}, ("delta_y",)),
    _tool("go_back", "Navigate back in browser history (guarded at the start page).", {}),
    _tool("switch_tab", "Switch active focus to open browser tab `index` (0-based).", {"index": {"type": "integer"}}, ("index",)),
)

# Read-only anti-bot / CAPTCHA / WAF gate detector (NEVER attempts to solve or bypass challenges).
_CAPTCHA_RE = re.compile(
    r"(verify\s+you\s+are\s+human|are\s+you\s+a\s+robot|press\s+&\s+hold|cf-turnstile|"
    r"checking\s+your\s+browser\s+before\s+accessing|just\s+a\s+moment\.\.\.|"
    r"pardon\s+our\s+interruption|access\s+denied[\s\S]{0,200}reference\s+#|recaptcha|hcaptcha|"
    r"complete\s+the\s+verification\s+test|select\s+icons\s+in\s+the\s+correct\s+order|"
    r"client\s+ip:[\s\S]{0,120}reference\s+id:|enable\s+javascript\s+and\s+cookies\s+to\s+continue|"
    r"perimeterx|ddos-guard)",
    re.I,
)
_CAPTCHA_URL_RE = re.compile(r"(?://verify\.|/tripverify|/cdn-cgi/challenge|/px-captcha|/captcha)", re.I)

# In-browser structured DOM perception (~15-35 ms, zero site hardcoding).
_EXTRACT_DOM_JS = r"""
(maxElements) => {
  const vw = window.innerWidth || 1280, vh = window.innerHeight || 800;
  const docEl = document.documentElement;
  const scrollY = Math.round(window.scrollY || (docEl ? docEl.scrollTop : 0) || 0);
  const maxScrollY = Math.max(0, Math.round(((docEl ? docEl.scrollHeight : 0) || 0) - vh));
  document.querySelectorAll('[data-wa-id]').forEach(el => el.removeAttribute('data-wa-id'));

  const isVis = (el) => {
    if (!el || !el.getBoundingClientRect) return false;
    const s = window.getComputedStyle(el);
    if (!s || s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity || '1') === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 2 && r.height >= 2;
  };
  const clean = (s, cap = 120) => (s ? String(s).replace(/\s+/g, ' ').trim().slice(0, cap) : '');
  const box = (r) => ({
    x: Math.round(Math.max(0, Math.min(1, (r.left + r.width / 2) / vw)) * 10000) / 10000,
    y: Math.round(Math.max(0, Math.min(1, (r.top + r.height / 2) / vh)) * 10000) / 10000,
    w: Math.round((r.width / vw) * 10000) / 10000, h: Math.round((r.height / vh) * 10000) / 10000,
    in_viewport: r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw,
  });
  const labelFor = (el) => {
    const aria = el.getAttribute('aria-label') || '';
    if (aria.trim()) return clean(aria, 100);
    const lby = el.getAttribute('aria-labelledby');
    if (lby) { const ref = document.getElementById(lby); if (ref && ref.innerText) return clean(ref.innerText, 100); }
    if (el.id) { const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`); if (lbl && lbl.innerText) return clean(lbl.innerText, 100); }
    const wrap = el.closest('label');
    if (wrap && wrap.innerText) return clean(wrap.innerText, 100);
    const imgAlt = el.querySelector('img[alt]') ? el.querySelector('img[alt]').getAttribute('alt') : '';
    const val = (el.tagName === 'INPUT' && ['submit', 'button'].includes((el.type || '').toLowerCase())) ? clean(el.value || '', 80) : '';
    return clean(el.innerText || el.textContent || '', 100) || val || el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('alt') || imgAlt || clean(el.getAttribute('name') || '', 60);
  };

  const sel = 'a[href],button,input:not([type="hidden"]),select,textarea,[role="button"],[role="link"],[role="tab"],[role="menuitem"],[role="checkbox"],[role="radio"],[role="combobox"],[role="option"],[role="switch"],[role="slider"],summary,th[data-sort],th a,.data-grid-th';
  const seen = new Set(), candidates = [];

  for (const inp of document.querySelectorAll('input[type="checkbox"], input[type="radio"]')) {
    if (isVis(inp)) continue;
    const inpId = inp.getAttribute('id') || '';
    const lblEl = (inpId ? document.querySelector(`label[for="${CSS.escape(inpId)}"]`) : null) || inp.closest('label');
    if (!lblEl || !isVis(lblEl) || seen.has(lblEl)) continue;
    const r = lblEl.getBoundingClientRect();
    if (r.right < -20 || r.left > vw + 20 || r.top > vh * 2.5 || r.bottom < -vh * 0.5) continue;
    seen.add(lblEl);
    const wrap = lblEl.closest('.admin__field, .field, .form-group, tr, li, div');
    const titleEl = wrap ? wrap.querySelector('label.admin__field-label, .label, legend, span') : null;
    const lblTxt = clean((titleEl && titleEl !== lblEl ? titleEl.innerText : '') || lblEl.getAttribute('data-text-on') || lblEl.innerText || inp.getAttribute('name') || 'toggle', 90);
    const b = box(r);
    candidates.push({
      el: lblEl, prio: (b.in_viewport ? 40 : 0) + 45, top: r.top, left: r.left,
      item: Object.assign({
        tag: 'switch', role: 'switch', type: (inp.getAttribute('type') || 'checkbox').toLowerCase(),
        label: lblTxt, placeholder: '', value: inp.checked ? 'on' : 'off', href: '',
        checked: Boolean(inp.checked), disabled: Boolean(inp.disabled), options: null,
        min: null, max: null, valuenow: null, section: 'main', form_id: '',
      }, b),
    });
  }

  for (const el of document.querySelectorAll(sel)) {
    if (seen.has(el) || !isVis(el)) continue;
    seen.add(el);
    const r = el.getBoundingClientRect();
    if (r.right < -20 || r.left > vw + 20 || r.top > vh * 2.5 || r.bottom < -vh * 0.5) continue;
    const tag = el.tagName.toLowerCase(), type = (el.getAttribute('type') || '').toLowerCase(), role = (el.getAttribute('role') || '').toLowerCase();
    const label = clean(labelFor(el), 100), href = tag === 'a' ? (el.getAttribute('href') || '').slice(0, 180) : '';
    const minA = el.getAttribute('min') ?? el.getAttribute('aria-valuemin');
    const maxA = el.getAttribute('max') ?? el.getAttribute('aria-valuemax');
    const nowA = el.getAttribute('aria-valuenow') ?? (type === 'range' ? (el.value || null) : null);
    if (!label && !href && !['input', 'select', 'textarea'].includes(tag) && role !== 'slider' && nowA === null) continue;

    const b = box(r);
    const inMain = Boolean(el.closest('main, [role="main"], #maincontent, .page-main, .content, article, form, table'));
    const inNav = Boolean(el.closest('nav, header, aside, [role="navigation"], .menu-wrapper, .admin__menu'));
    const disabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
    let value = '', options = null;
    if (tag === 'input' || tag === 'textarea') value = clean(el.value || '', 80);
    else if (tag === 'select') {
      const si = el.selectedIndex;
      value = (si >= 0 && el.options[si]) ? clean(el.options[si].text, 60) : '';
      options = Array.from(el.options).slice(0, 250).map(o => ({ value: String(o.value), text: clean(o.text, 60), selected: Boolean(o.selected) }));
    }
    const ac = el.getAttribute('aria-checked'), ap = el.getAttribute('aria-pressed');
    let checked = null;
    if (type === 'checkbox' || type === 'radio') checked = Boolean(el.checked);
    else if (ac === 'true' || ac === 'false') checked = ac === 'true';
    else if (ap === 'true' || ap === 'false') checked = ap === 'true';

    const form = el.closest('form');
    const formId = form ? String(form.getAttribute('id') || form.getAttribute('name') || form.getAttribute('action') || 'form').slice(0, 48) : '';
    let prio = (b.in_viewport ? 40 : 0) + (inMain ? 25 : 0) + (inNav ? 5 : 0) + (disabled ? -30 : 0);
    if (['input', 'select', 'textarea'].includes(tag) || role === 'slider') prio += 20;
    if (tag === 'button' || role === 'button' || type === 'submit') prio += 12;

    candidates.push({
      el, prio, top: r.top, left: r.left,
      item: Object.assign({
        tag, role, type, label, placeholder: clean(el.getAttribute('placeholder') || '', 60),
        value, href, checked, disabled, options,
        min: (minA !== null && minA !== '') ? String(minA) : null,
        max: (maxA !== null && maxA !== '') ? String(maxA) : null,
        valuenow: (nowA !== null && nowA !== '') ? String(nowA) : null,
        section: inMain ? 'main' : (inNav ? 'nav' : 'page'), form_id: formId,
      }, b),
    });
  }

  candidates.sort((a, b) => (b.prio - a.prio) || (a.top - b.top) || (a.left - b.left));
  const kept = candidates.slice(0, maxElements || 120).sort((a, b) => (a.top - b.top) || (a.left - b.left));
  const elements = kept.map((c, i) => { const id = `e${i + 1}`; c.el.setAttribute('data-wa-id', id); return Object.assign({ id }, c.item); });

  const tables = [];
  for (const tbl of Array.from(document.querySelectorAll('table')).slice(0, 8)) {
    if (!isVis(tbl)) continue;
    const headers = Array.from(tbl.querySelectorAll('thead th, tr:first-child th')).map(th => clean(th.innerText, 60)).filter(Boolean).slice(0, 20);
    const rows = [];
    for (const tr of Array.from(tbl.querySelectorAll('tbody tr, tr')).slice(0, 45)) {
      if (!isVis(tr)) continue;
      const cells = Array.from(tr.querySelectorAll('td')).map(td => clean(td.innerText, 100));
      if (cells.length && cells.some(Boolean)) rows.push(cells.slice(0, 20));
    }
    if (rows.length) tables.push({ headers, rows: rows.slice(0, 35), total_rows: rows.length });
  }

  const headings = Array.from(document.querySelectorAll('h1, h2, h3')).filter(isVis).map(h => clean(h.innerText, 100)).filter(Boolean).slice(0, 15);
  const alerts = Array.from(document.querySelectorAll('[role="alert"], .alert, .message-error, .message-success, .message-warning, .flash-alert, .flash-notice, .error, .mage-error'))
    .filter(isVis).map(a => clean(a.innerText, 180)).filter(Boolean).slice(0, 8);

  const metrics = [], metricSeen = new Set();
  for (const mEl of document.querySelectorAll('[title*="%"], [aria-label*="%"], [aria-label*="star" i], [aria-label*="rating" i], .rating-result[title]')) {
    if (!isVis(mEl)) continue;
    const rawVal = clean(mEl.getAttribute('title') || mEl.getAttribute('aria-label') || '', 60);
    if (!rawVal) continue;
    const card = mEl.closest('li, article, tr, .product-item, .review-item, .card, section, div');
    const ctxEl = card ? card.querySelector('h1, h2, h3, h4, a[href]') : null;
    const ctx = ctxEl ? clean(ctxEl.innerText, 70) : '';
    const display = ctx ? `${rawVal} (${ctx})` : rawVal;
    if (!metricSeen.has(display)) {
      metricSeen.add(display);
      metrics.push({ value: rawVal, context: ctx, display });
      if (metrics.length >= 20) break;
    }
  }

  const bodyText = (document.body && document.body.innerText) ? document.body.innerText : '';
  const compactText = bodyText.split('\n').map(l => l.trim()).filter(Boolean).join('\n').slice(0, 16000);
  return {
    documentStart: performance.timeOrigin, url: window.location.href, title: document.title || '', scroll_y: scrollY, max_scroll_y: maxScrollY,
    scroll_pct: maxScrollY > 0 ? Math.round((scrollY / maxScrollY) * 100) : 100, viewport: [vw, vh],
    headings, alerts, metrics, tables, elements, text: compactText,
  };
}
"""

_SPINNER_BUSY_JS = """() => {
  for (const el of document.querySelectorAll('[aria-busy="true"], .loading-mask, .admin__data-grid-loading-mask, .spinner, .loader')) {
    const st = window.getComputedStyle(el), r = el.getBoundingClientRect();
    if (st && st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity || '1') > 0 && r.width > 4 && r.height > 4) return true;
  }
  const bt = (document.body && document.body.innerText) ? document.body.innerText : '';
  return bt.includes('Please wait...') && bt.length < 4000;
}"""


class BrowserState(StrEnum):
    """Explicit lifecycle state for one `BrowserSession`."""

    IDLE = "idle"
    READY = "ready"
    BLOCKED_CAPTCHA = "blocked_captcha"
    CLOSED = "closed"


_STATE_TRANSITIONS: dict[BrowserState, frozenset[BrowserState]] = {
    BrowserState.IDLE: frozenset({BrowserState.READY, BrowserState.BLOCKED_CAPTCHA, BrowserState.CLOSED}),
    BrowserState.READY: frozenset({BrowserState.READY, BrowserState.BLOCKED_CAPTCHA, BrowserState.CLOSED}),
    BrowserState.BLOCKED_CAPTCHA: frozenset({BrowserState.CLOSED}),
    BrowserState.CLOSED: frozenset({BrowserState.CLOSED}),
}

_PW_LOCAL = threading.local()
_LOGIN_CACHE_LOCK = threading.Lock()
_LOGIN_STATE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _wait_load(page: Any, state: str, timeout: int) -> None:
    with contextlib.suppress(Exception):
        page.wait_for_load_state(state, timeout=timeout)


def get_thread_browser() -> Any:
    """Return a connected thread-local headless Chromium browser (reused across episodes in a worker thread)."""
    browser = getattr(_PW_LOCAL, "browser", None)
    if browser is not None:
        with contextlib.suppress(Exception):
            if browser.is_connected():
                return browser
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise Misconfigured("web environments require `playwright` to run live browser episodes") from exc
    if (pw := getattr(_PW_LOCAL, "pw", None)) is not None:
        with contextlib.suppress(Exception):
            pw.stop()
    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox"])
    _PW_LOCAL.pw, _PW_LOCAL.browser = pw, browser
    return browser


def close_thread_browser() -> None:
    """Close and release the calling thread's cached Chromium browser and Playwright driver."""
    for attr in ("browser", "pw"):
        if (obj := getattr(_PW_LOCAL, attr, None)) is not None:
            with contextlib.suppress(Exception):
                obj.close() if attr == "browser" else obj.stop()
            setattr(_PW_LOCAL, attr, None)


def invalidate_login_cache(base_url: str | None = None) -> None:
    """Drop cached per-origin login `storage_state` entries (all, or those matching `base_url`)."""
    with _LOGIN_CACHE_LOCK:
        if base_url is None:
            _LOGIN_STATE_CACHE.clear()
        else:
            norm = base_url.rstrip("/")
            for key in [k for k in _LOGIN_STATE_CACHE if k[1] == norm]:
                _LOGIN_STATE_CACHE.pop(key, None)


resources.REPLICA_RESET_HOOKS.append(invalidate_login_cache)  # a restored site no longer knows its old sessions


def _login_origin_storage_state(browser: Any, site: str, base_url: str) -> dict[str, Any] | None:
    spec = SITE_LOGIN_SPECS.get(site)
    if spec is None or not base_url:
        return None
    norm = base_url.rstrip("/")
    cache_key = (site, norm)
    with _LOGIN_CACHE_LOCK:
        if (cached := _LOGIN_STATE_CACHE.get(cache_key)) is not None:
            return cached
    ctx = browser.new_context(viewport={"width": DEFAULT_VIEWPORT[0], "height": DEFAULT_VIEWPORT[1]})
    try:
        page = ctx.new_page()
        page.goto(urljoin(norm + "/", spec["login_path"].lstrip("/")), wait_until="domcontentloaded", timeout=45_000)
        page.locator(spec["user_sel"]).first.fill(spec["username"], timeout=15_000)
        page.locator(spec["pass_sel"]).first.fill(spec["password"], timeout=15_000)
        page.locator(spec["submit_sel"]).first.click(timeout=15_000)
        _wait_load(page, "domcontentloaded", 30_000)
        page.wait_for_timeout(400)
        state = dict(ctx.storage_state())
        with _LOGIN_CACHE_LOCK:
            _LOGIN_STATE_CACHE[cache_key] = state
        return state
    finally:
        with contextlib.suppress(Exception):
            ctx.close()


def detect_captcha(url: str, title: str, text: str, n_elements: int) -> bool:
    """Read-only anti-bot / CAPTCHA / WAF gate detector (never solves or bypasses challenges)."""
    return n_elements < 20 and bool(_CAPTCHA_RE.search(f"{title}\n{text[:1500]}") or _CAPTCHA_URL_RE.search(url))


def wait_page_settled(page: Any, *, net_ms: int = 2_500, spinner_ms: int = 4_000) -> None:
    """Wait for `networkidle` and any visible loading mask / spinner to clear."""
    _wait_load(page, "networkidle", net_ms)
    deadline = time.monotonic() + (spinner_ms / 1000.0)
    while time.monotonic() < deadline:
        try:
            if not page.evaluate(_SPINNER_BUSY_JS):
                return
        except Exception:
            return
        page.wait_for_timeout(250)


def load_and_compress_image(url: str, *, cache_dir: Path | None = None, max_dim: int = 768, quality: int = 80) -> tuple[Path, str]:
    """Cache raw image on disk (for `upload_file`) and return a compact downscaled JPEG base64 string."""
    if url.startswith(("http://", "https://")):
        root = cache_dir or (dataset.default_data_dir() / "visualwebarena" / "input_images_cache")
        root.mkdir(parents=True, exist_ok=True)
        suffix = Path(urllib.parse.urlparse(url).path).suffix or ".png"
        dest = root / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}{suffix}"
        if not dest.is_file():
            req = urllib.request.Request(url, headers={"User-Agent": "BenchRunner/browser"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                dest.write_bytes(resp.read())
    else:
        dest = Path(url)
    from PIL import Image

    with Image.open(io.BytesIO(dest.read_bytes())) as img:
        rgb = img.convert("RGB") if img.mode != "RGB" else img.copy()
        if max_dim > 0 and max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return dest, base64.b64encode(buf.getvalue()).decode("ascii")


def har_mutated_sites(entries: Sequence[Mapping[str, Any]], site_urls: Mapping[str, str]) -> list[str]:
    """Return sorted site keys whose origin received a mutating HTTP request (delegates to `resources.is_har_mutating`)."""
    return sorted(site for site, url in site_urls.items() if url and resources.is_har_mutating(entries, url))


def parse_tool_action(
    raw: str,
    *,
    shortcuts: Mapping[str, tuple[str, dict[str, Any]]] | None = None,
) -> tuple[str, dict[str, Any], Mapping[str, Any] | None]:
    """Recursion-safe parser for `{"tool": ..., "arguments": {...}}` JSON and menu shortcuts."""
    text = raw.strip()
    if shortcuts and text in shortcuts:
        t, a = shortcuts[text]
        return t, dict(a), None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if isinstance(obj, Mapping):
            tool = str(obj.get("tool") or obj.get("name") or "").strip().lower()
            args = obj.get("arguments")
            if tool and isinstance(args, Mapping):
                return tool, dict(args), obj
            return "invalid", {"raw": text[:200]}, obj
    return "invalid", {"raw": text[:200]}, None


def build_obs_data(
    snap: Mapping[str, Any],
    *,
    benchmark: str,
    instruction: str,
    site_urls: Mapping[str, str],
    step: int,
    max_steps: int,
    last_error: str = "",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standardized structured `Observation.data` payload across all 3 web benchmarks."""
    data: dict[str, Any] = {
        "benchmark": benchmark, "instruction": instruction,
        "url": str(snap.get("url") or ""), "title": str(snap.get("title") or ""),
        "elements": list(snap.get("elements") or ()), "tables": list(snap.get("tables") or ()),
        "headings": list(snap.get("headings") or ()), "alerts": list(snap.get("alerts") or ()),
        "metrics": list(snap.get("metrics") or ()), "tabs": list(snap.get("tabs") or ()),
        "scroll_y": int(snap.get("scroll_y") or 0), "max_scroll_y": int(snap.get("max_scroll_y") or 0),
        "scroll_pct": int(snap.get("scroll_pct", 100)), "can_go_back": bool(snap.get("can_go_back", False)),
        "site_urls": dict(site_urls), "step": int(step), "max_steps": int(max_steps),
        "last_error": str(last_error or snap.get("last_error") or ""),
        "screenshot_b64": str(snap.get("screenshot_b64") or ""),
    }
    if extra:
        data.update(extra)
    return data


class BrowserSession:
    """Single-episode Playwright browser session backed by a reusable thread-local Chromium instance."""

    def __init__(
        self,
        *,
        record_har: bool = False,
        capture_screenshot: bool = False,
        record_judge_screenshots: bool = False,
        detect_captcha_enabled: bool = False,
        user_agent: str | None = None,
        viewport: tuple[int, int] = DEFAULT_VIEWPORT,
        screenshot_quality: int = 65,
        max_elements: int = 120,
        action_timeout_ms: int = 20_000,
    ) -> None:
        self._state = BrowserState.IDLE
        self._record_har = bool(record_har)
        self._capture_screenshot = bool(capture_screenshot)
        self._record_judge_screenshots = bool(record_judge_screenshots)
        self._detect_captcha_enabled = bool(detect_captcha_enabled)
        self._user_agent, self._viewport = user_agent, viewport
        self._screenshot_quality, self._max_elements, self._action_timeout_ms = screenshot_quality, max_elements, action_timeout_ms
        self._context: Any = None
        self._page: Any = None
        self._har_dir: tempfile.TemporaryDirectory[str] | None = None
        self._har_path: Path | None = None
        self._nav_histories: dict[int, list[str]] = {}
        self._last_elements_by_id: dict[str, dict[str, Any]] = {}
        self._input_image_paths: list[Path] = []
        self._input_images_b64: dict[str, str] = {}

    @property
    def state(self) -> BrowserState:
        return self._state

    @property
    def page(self) -> Any:
        return self._page

    @property
    def input_images_b64(self) -> dict[str, str]:
        return dict(self._input_images_b64)

    def transition(self, target: BrowserState) -> None:
        if target not in _STATE_TRANSITIONS[self._state]:
            raise RuntimeError(f"invalid BrowserState transition: {self._state.value} -> {target.value}")
        self._state = target

    def start(
        self,
        start_url: str = "",
        *,
        start_urls: Sequence[str] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        login_sites: Mapping[str, str] | None = None,
        input_images: Sequence[str] = (),
        capture_initial_screenshot: bool = False,
    ) -> dict[str, Any]:
        if self._state is not BrowserState.IDLE:
            raise RuntimeError(f"BrowserSession.start() requires IDLE state, got {self._state.value}")
        try:
            browser = get_thread_browser()
            ctx_headers = dict(extra_headers or {})
            if ctx_headers.get("X-M2-Admin-Auto-Login") == "true":
                ctx_headers["X-M2-Admin-Auto-Login"] = ADMIN_AUTO_LOGIN_HEADER

            cookies: list[dict[str, Any]] = []
            origins: list[dict[str, Any]] = []
            for site, base_url in sorted((login_sites or {}).items()):
                if site == "shopping_admin":
                    ctx_headers["X-M2-Admin-Auto-Login"] = ADMIN_AUTO_LOGIN_HEADER
                elif st := _login_origin_storage_state(browser, site, base_url):
                    cookies.extend(st.get("cookies", ()))
                    origins.extend(st.get("origins", ()))

            self._input_image_paths, self._input_images_b64 = [], {}
            for idx, img_url in enumerate(input_images):
                p, b64 = load_and_compress_image(img_url)
                self._input_image_paths.append(p)
                self._input_images_b64[f"input_image_{idx}"] = b64

            ctx_kwargs: dict[str, Any] = {"viewport": {"width": self._viewport[0], "height": self._viewport[1]}}
            if self._record_har:
                self._har_dir = tempfile.TemporaryDirectory(prefix="br-browser-har-")
                self._har_path = Path(self._har_dir.name) / "network.har"
                ctx_kwargs.update({"record_har_path": str(self._har_path), "record_har_content": "embed"})
            if self._user_agent:
                ctx_kwargs["user_agent"] = self._user_agent
            if ctx_headers:
                ctx_kwargs["extra_http_headers"] = ctx_headers
            if cookies or origins:
                ctx_kwargs["storage_state"] = {"cookies": cookies, "origins": origins}

            self._context = browser.new_context(**ctx_kwargs)
            self._page = self._context.new_page()
            self._nav_histories = {}
            urls = [u for u in (start_urls if start_urls is not None else [start_url]) if u] or ["about:blank"]
            for idx, url in enumerate(urls):
                pg = self._page if idx == 0 else self._context.new_page()
                pg.set_default_timeout(self._action_timeout_ms)
                for attempt in range(2):
                    try:
                        pg.goto(url, wait_until="domcontentloaded", timeout=75_000)
                        break
                    except Exception:
                        if attempt == 1:
                            raise
                _wait_load(pg, "load", 12_000)
                _wait_load(pg, "networkidle", 4_000)
                self._nav_histories[id(pg)] = [str(pg.url)] if pg.url else []

            self._page.bring_to_front()
            wait_page_settled(self._page)
            self.transition(BrowserState.READY)
            return self._snapshot(need_screenshot=self._capture_screenshot or capture_initial_screenshot)
        except Exception:
            self.close()
            raise

    def _locate(self, args: Mapping[str, Any]) -> Any:
        assert self._page is not None
        if wa_id := (args.get("wa_id") or args.get("element_id")):
            return self._page.locator(f'[data-wa-id="{wa_id}"]').first
        if sel := args.get("selector"):
            return self._page.locator(str(sel)).first
        raise ValueError(f"Missing wa_id or selector in action args: {dict(args)}")

    def _cur_history(self) -> list[str]:
        assert self._page is not None
        return self._nav_histories.setdefault(id(self._page), [])

    def _maybe_switch_popup(self, pages_before: Sequence[Any]) -> None:
        if self._context is not None and len(self._context.pages) > len(pages_before):
            self._page = self._context.pages[-1]
            _wait_load(self._page, "domcontentloaded", 15_000)
            wait_page_settled(self._page)
            self._nav_histories.setdefault(id(self._page), [str(self._page.url)] if self._page.url else [])

    def _exec_click(self, args: Mapping[str, Any]) -> str:
        assert self._page is not None and self._context is not None
        wa_id = args.get("wa_id") or args.get("element_id")
        loc, pages_before, url_before = self._locate(args), list(self._context.pages), str(self._page.url)
        base_before = url_before.split("#")[0]
        if loc.count() == 0:
            meta = self._last_elements_by_id.get(str(wa_id)) if wa_id else None
            if meta and meta.get("in_viewport") and meta.get("x") is not None and meta.get("y") is not None:
                self._page.mouse.click(float(meta["x"]) * self._viewport[0], float(meta["y"]) * self._viewport[1])
                _wait_load(self._page, "domcontentloaded", 6_000)
                wait_page_settled(self._page, net_ms=2_000, spinner_ms=2_500)
                self._maybe_switch_popup(pages_before)
                return ""
            return f"click error: element {wa_id or args.get('selector')!r} detached from DOM"

        link_href = ""
        with contextlib.suppress(Exception):
            link_href = str(loc.evaluate(
                "el => { const a = el.closest('a[href]'); const h = a ? (a.getAttribute('href') || '') : ''; "
                "return (h && !h.startsWith('#') && !h.toLowerCase().startsWith('javascript:')) ? a.href : ''; }",
                timeout=1_500,
            ) or "")
        expects_nav = bool(link_href.startswith(("http://", "https://")) and link_href.split("#")[0] != base_before)
        nav_started = False

        def _url_changed() -> bool:
            return str(self._page.url).split("#")[0] != base_before

        def _do_click() -> None:
            try:
                loc.scroll_into_view_if_needed(timeout=2_500)
                loc.click(timeout=4_000, no_wait_after=True)
            except Exception:
                if nav_started or _url_changed():
                    return
                try:
                    loc.click(force=True, timeout=2_500, no_wait_after=True)
                except Exception:
                    if not nav_started and not _url_changed():
                        loc.evaluate("el => el.click()", timeout=1_500)

        if expects_nav:
            def _on_req(req: Any) -> None:
                nonlocal nav_started
                with contextlib.suppress(Exception):
                    if req.is_navigation_request() and req.frame == self._page.main_frame and str(req.url or "").split("#")[0] != base_before:
                        nav_started = True

            self._page.on("request", _on_req)
            try:
                _do_click()
                t_chk = time.monotonic() + 1.2
                while not nav_started and time.monotonic() < t_chk:
                    if _url_changed() or len(self._context.pages) > len(pages_before):
                        nav_started = True
                        break
                    self._page.wait_for_timeout(100)
                if nav_started:
                    t_nav = time.monotonic() + 22.0
                    while not _url_changed() and len(self._context.pages) == len(pages_before) and time.monotonic() < t_nav:
                        self._page.wait_for_timeout(150)
                    _wait_load(self._page, "domcontentloaded", 15_000)
                elif not _url_changed() and len(self._context.pages) == len(pages_before):
                    self._page.goto(link_href, wait_until="domcontentloaded", timeout=28_000)
            finally:
                with contextlib.suppress(Exception):
                    self._page.remove_listener("request", _on_req)
        else:
            _do_click()
            _wait_load(self._page, "domcontentloaded", 8_000)
        wait_page_settled(self._page)
        self._maybe_switch_popup(pages_before)
        return ""

    def _exec_fill(self, tool: str, args: Mapping[str, Any]) -> str:
        assert self._page is not None
        loc = self._locate(args)
        if loc.count() == 0:
            return f"{tool} error: input {args.get('wa_id') or args.get('element_id') or args.get('selector')!r} detached from DOM"
        val = str(args.get("value", ""))
        loc.scroll_into_view_if_needed(timeout=3_000)
        # Explicit clear before fill so Magento `#search` and JS-bound inputs never concatenate text.
        with contextlib.suppress(Exception):
            loc.fill("", timeout=4_000)
        remaining = ""
        with contextlib.suppress(Exception):
            remaining = str(loc.input_value(timeout=1_500) or "")
        if remaining:
            with contextlib.suppress(Exception):
                loc.click(timeout=2_500)
                self._page.keyboard.press("Control+A")
                self._page.keyboard.press("Backspace")
        loc.fill(val, timeout=8_000)
        if tool == "fill_submit" or args.get("press_enter"):
            with contextlib.suppress(Exception), self._page.expect_navigation(wait_until="domcontentloaded", timeout=20_000):
                loc.press("Enter", timeout=8_000, no_wait_after=True)
            wait_page_settled(self._page)
        else:
            self._page.wait_for_timeout(200)
        return ""

    def execute(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if self._state is BrowserState.BLOCKED_CAPTCHA:
            raise Unavailable("captcha_blocked")
        if self._state is not BrowserState.READY or self._page is None or self._context is None:
            raise RuntimeError(f"BrowserSession cannot execute in state {self._state.value}")

        need_shot = self._capture_screenshot or bool(args.get("capture_screenshot")) or tool == "screenshot"
        err = ""
        try:
            if tool == "click":
                err = self._exec_click(args)
            elif tool == "click_xy":
                pages_before = list(self._context.pages)
                x, y = float(args.get("x", 0.5)), float(args.get("y", 0.5))
                if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                    x, y = x * self._viewport[0], y * self._viewport[1]
                self._page.mouse.click(x, y)
                wait_page_settled(self._page, net_ms=2_000, spinner_ms=2_500)
                self._maybe_switch_popup(pages_before)
            elif tool in {"fill", "fill_submit"}:
                err = self._exec_fill(tool, args)
            elif tool == "select_option":
                loc = self._locate(args)
                if loc.count() == 0:
                    err = f"select_option error: select {args.get('wa_id') or args.get('selector')!r} detached from DOM"
                else:
                    val, lbl = args.get("value"), args.get("label")
                    if val is not None:
                        try:
                            loc.select_option(value=str(val), timeout=8_000)
                        except Exception:
                            loc.select_option(label=str(lbl or val), timeout=8_000)
                    elif lbl is not None:
                        loc.select_option(label=str(lbl), timeout=8_000)
                    _wait_load(self._page, "domcontentloaded", 10_000)
                    wait_page_settled(self._page, net_ms=2_000, spinner_ms=3_000)
            elif tool == "upload_file":
                idx = int(args.get("image_index", 0))
                if 0 <= idx < len(self._input_image_paths):
                    self._locate(args).set_input_files(str(self._input_image_paths[idx]), timeout=15_000)
                else:
                    err = f"upload_file image_index={idx} out of range (have {len(self._input_image_paths)})"
            elif tool == "press":
                key = str(args.get("key") or "Enter")
                if args.get("wa_id") or args.get("element_id") or args.get("selector"):
                    self._locate(args).press(key, timeout=10_000)
                else:
                    self._page.keyboard.press(key)
                _wait_load(self._page, "domcontentloaded", 8_000)
                wait_page_settled(self._page, net_ms=1_500, spinner_ms=2_000)
            elif tool in {"scroll", "scroll_down", "scroll_up"}:
                dy = int(args.get("delta_y", 550 if tool == "scroll" else 600))
                dy = -abs(dy) if tool == "scroll_up" else (abs(dy) if tool == "scroll_down" else dy)
                self._page.mouse.wheel(0, dy)
                self._page.wait_for_timeout(250)
            elif tool == "goto" and (url := str(args.get("url") or "")):
                self._page.goto(url, wait_until="domcontentloaded", timeout=35_000)
                wait_page_settled(self._page)
            elif tool in {"go_back", "back"}:
                hist = self._cur_history()
                if len(hist) > 1:
                    self._page.go_back(wait_until="domcontentloaded", timeout=15_000)
                    if not self._page.url or self._page.url == "about:blank":
                        with contextlib.suppress(Exception):
                            self._page.go_forward(wait_until="domcontentloaded", timeout=10_000)
                    else:
                        hist.pop()
                    wait_page_settled(self._page, net_ms=2_000, spinner_ms=2_500)
                else:
                    err = "already at start page; cannot go back"
            elif tool == "switch_tab":
                idx = int(args.get("index", 0))
                if 0 <= idx < len(self._context.pages):
                    self._page = self._context.pages[idx]
                    self._page.bring_to_front()
                else:
                    err = f"switch_tab index={idx} out of range (have {len(self._context.pages)})"
            elif tool == "noop":
                self._page.wait_for_timeout(200)
            elif tool != "screenshot":
                err = f"Unknown browser action: {tool}"
        except Exception as exc:
            err = f"{tool} error: {str(exc)[:220]}"
        return self._snapshot(need_screenshot=need_shot, last_error=err)

    def _snapshot(self, *, need_screenshot: bool = False, last_error: str = "") -> dict[str, Any]:
        assert self._page is not None
        snap: dict[str, Any] | None = None
        last_snap_err = ""
        tabs: list[dict[str, Any]] = []
        shot_b64 = ""
        for attempt in range(4):
            try:
                cand = self._page.evaluate(_EXTRACT_DOM_JS, self._max_elements)
                if not str(cand.get("text") or "").strip() and not cand.get("elements") and attempt < 3:
                    _wait_load(self._page, "domcontentloaded", 8_000)
                    wait_page_settled(self._page, net_ms=2_500, spinner_ms=3_500)
                    self._page.wait_for_timeout(350)
                    continue
                tabs = []
                if self._context is not None:
                    for idx, pg in enumerate(self._context.pages):
                        with contextlib.suppress(Exception):
                            tabs.append({"index": idx, "url": str(pg.url), "title": str(pg.title() or "")[:80], "active": pg is self._page})
                shot_b64 = ""
                if need_screenshot or self._record_judge_screenshots:
                    with contextlib.suppress(Exception):
                        shot_b64 = base64.b64encode(
                            self._page.screenshot(type="jpeg", quality=self._screenshot_quality, full_page=False)
                        ).decode("ascii")
                if need_screenshot:
                    # Retry the observation after navigation or an update, never the triggering action.
                    latest = self._page.evaluate(_EXTRACT_DOM_JS, self._max_elements)
                    if cand != latest:
                        if attempt < 3:
                            self._page.wait_for_timeout(100)
                            continue
                        # A live counter or animation need not prevent a coherent text-only observation.
                        cand = latest
                        need_screenshot = False  # Keep the independent judge frame.
                        cand["alerts"].append("Page changed during capture. Screenshot omitted.")
                for tab in tabs:
                    if tab["active"]:
                        tab.update(url=cand["url"], title=cand["title"][:80])
                cand.pop("documentStart", None)
                snap = cand
                break
            except Exception as exc:
                last_snap_err = str(exc)
                if "context was destroyed" in last_snap_err.lower() or "navigation" in last_snap_err.lower():
                    _wait_load(self._page, "domcontentloaded", 15_000)
                    wait_page_settled(self._page, net_ms=2_500, spinner_ms=3_500)
                    continue
                break

        if snap is None:
            tabs, shot_b64 = [], ""
            snap = {
                "url": str(self._page.url or ""), "title": "", "scroll_y": 0, "max_scroll_y": 0, "scroll_pct": 100,
                "viewport": list(self._viewport), "headings": [], "alerts": [f"DOM snapshot error: {last_snap_err}"],
                "metrics": [], "tables": [], "elements": [], "text": "",
            }

        self._last_elements_by_id = {str(e.get("id")): e for e in snap.get("elements") or () if isinstance(e, Mapping)}
        cur_url = str(snap.get("url") or self._page.url or "")
        hist = self._cur_history()
        if cur_url and cur_url != "about:blank" and (not hist or hist[-1] != cur_url):
            hist.append(cur_url)

        snap.update({"tabs": tabs, "can_go_back": len(hist) > 1, "last_error": last_error})

        blocked = self._detect_captcha_enabled and detect_captcha(
            cur_url, str(snap.get("title") or ""), str(snap.get("text") or ""), len(snap.get("elements") or ())
        )
        if blocked:
            self.transition(BrowserState.BLOCKED_CAPTCHA)
        snap["captcha_blocked"] = blocked

        snap["screenshot_b64"] = shot_b64 if need_screenshot else ""
        if self._record_judge_screenshots:
            snap["judge_screenshot_b64"] = shot_b64
        return snap

    def capture_final_screenshot(self) -> str:
        """Capture one post-settle compact JPEG frame (used by WebJudge right before `stop`)."""
        if self._page is None or self._state is not BrowserState.READY:
            return ""
        wait_page_settled(self._page, net_ms=1_500, spinner_ms=2_000)
        with contextlib.suppress(Exception):
            return base64.b64encode(
                self._page.screenshot(type="jpeg", quality=self._screenshot_quality, full_page=False)
            ).decode("ascii")
        return ""

    def element_label(self, wa_id: Any) -> str:
        meta = self._last_elements_by_id.get(str(wa_id)) if wa_id else None
        return str(meta.get("label") or "") if meta else ""

    _STATIC_HAR_MIME_PREFIXES = ("image/", "font/", "audio/", "video/")
    _STATIC_HAR_MIMES = frozenset(
        {"text/css", "application/javascript", "text/javascript", "application/x-javascript", "application/font-woff"}
    )
    _MAX_HAR_HTML_BYTES = 32_768

    @classmethod
    def _trim_har_entries(cls, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop static asset response bodies and large HTML pages from HAR entries while keeping all API/JSON payloads."""
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            resp = entry.get("response")
            if not isinstance(resp, dict):
                continue
            content = resp.get("content")
            if not isinstance(content, dict) or "text" not in content:
                continue
            mime = str(content.get("mimeType") or "").split(";", 1)[0].strip().lower()
            text = content.get("text")
            if (
                mime.startswith(cls._STATIC_HAR_MIME_PREFIXES)
                or mime in cls._STATIC_HAR_MIMES
                or (mime == "text/html" and isinstance(text, str) and len(text) > cls._MAX_HAR_HTML_BYTES)
            ):
                content.pop("text", None)
                content.pop("encoding", None)
        return entries

    def finish_and_collect_har(self) -> list[dict[str, Any]]:
        """Close the episode context to flush HAR, parse entries, and clean up tempfiles."""
        entries: list[dict[str, Any]] = []
        if self._context is not None:
            with contextlib.suppress(Exception):
                self._context.close()
            self._context = None
        self._page = None
        if self._har_path is not None and self._har_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                entries = self._trim_har_entries(
                    list(json.loads(self._har_path.read_text(encoding="utf-8")).get("log", {}).get("entries", []))
                )
        self.close()
        return entries

    def close(self) -> None:
        if self._context is not None:
            with contextlib.suppress(Exception):
                self._context.close()
            self._context = None
        self._page = None
        if self._har_dir is not None:
            with contextlib.suppress(Exception):
                self._har_dir.cleanup()
            self._har_dir = self._har_path = None
        if self._state is not BrowserState.CLOSED:
            self.transition(BrowserState.CLOSED)


__all__ = [
    "ADMIN_AUTO_LOGIN_HEADER",
    "COMMON_BROWSER_TOOLS",
    "DEFAULT_USER_AGENT",
    "DEFAULT_VIEWPORT",
    "SITE_LOGIN_SPECS",
    "BrowserSession",
    "BrowserState",
    "build_obs_data",
    "close_thread_browser",
    "detect_captcha",
    "get_thread_browser",
    "har_mutated_sites",
    "invalidate_login_cache",
    "load_and_compress_image",
    "parse_tool_action",
    "wait_page_settled",
]
