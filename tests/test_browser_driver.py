"""Fast unit tests for the shared browser driver (`envs/_browser.py`) and 3 wired web environments."""

from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from benchrunner.envs import _browser as br_browser
from benchrunner.envs import online_mind2web as om2w_env
from benchrunner.envs import visualwebarena as vwa_env
from benchrunner.envs import webarena_verified as wav_env
from benchrunner.types import Unavailable


class _FakeLocator:
    def __init__(self, page: _FakePage, selector: str) -> None:
        self._page = page
        self._selector = selector
        self.first = self

    def count(self) -> int:
        return 0 if self._selector in self._page.detached_selectors else 1

    def scroll_into_view_if_needed(self, timeout: int = 0) -> None:
        del timeout
        self._page.events.append(("scroll_into_view", self._selector))

    def click(self, timeout: int = 0, no_wait_after: bool = False, force: bool = False) -> None:
        del timeout, no_wait_after
        self._page.events.append(("click", self._selector, force))
        if self._page.spawn_popup_on_click:
            self._page.spawn_popup_on_click = False
            popup = _FakePage(self._page.context, url="http://localhost:7770/popup", title="Popup Tab", text="Popup body")
            self._page.context.pages.append(popup)

    def fill(self, value: str, timeout: int = 0) -> None:
        del timeout
        self._page.events.append(("fill", self._selector, value))
        if value == "" and self._page.sticky_input_value:
            return
        self._page.input_values[self._selector] = value

    def input_value(self, timeout: int = 0) -> str:
        del timeout
        return self._page.input_values.get(self._selector, self._page.sticky_input_value)

    def press(self, key: str, timeout: int = 0, no_wait_after: bool = False) -> None:
        del timeout, no_wait_after
        self._page.events.append(("press", self._selector, key))

    def select_option(self, *, value: str | None = None, label: str | None = None, timeout: int = 0) -> None:
        del timeout
        if value is not None and value == "BAD_VAL":
            raise RuntimeError("option value not found")
        self._page.events.append(("select_option", self._selector, value, label))

    def set_input_files(self, path: str, timeout: int = 0) -> None:
        del timeout
        self._page.events.append(("upload", self._selector, path))

    def evaluate(self, script: str, timeout: int = 0) -> Any:
        del script, timeout
        return ""


class _FakeMouse:
    def __init__(self, page: _FakePage) -> None:
        self._page = page

    def click(self, x: float, y: float) -> None:
        self._page.events.append(("mouse_click", x, y))

    def wheel(self, dx: int, dy: int) -> None:
        self._page.events.append(("wheel", dx, dy))


class _FakeKeyboard:
    def __init__(self, page: _FakePage) -> None:
        self._page = page

    def press(self, key: str) -> None:
        self._page.events.append(("key", key))
        if key == "Backspace":
            self._page.sticky_input_value = ""


class _FakePage:
    def __init__(
        self,
        context: _FakeContext,
        *,
        url: str = "about:blank",
        title: str = "Page",
        text: str = "Hello world",
        elements: list[dict[str, Any]] | None = None,
        blank_snaps_before_ready: int = 0,
    ) -> None:
        self.context = context
        self.url = url
        self._title = title
        self._text = text
        self._elements = list(elements) if elements is not None else [
            {
                "id": "e1", "tag": "input", "role": "", "type": "search", "label": "Search",
                "placeholder": "Search", "value": "", "href": "", "checked": None, "disabled": False,
                "options": None, "min": None, "max": None, "valuenow": None,
                "x": 0.5, "y": 0.25, "w": 0.2, "h": 0.05, "in_viewport": True, "section": "main", "form_id": "search",
            }
        ]
        self.blank_snaps_before_ready = blank_snaps_before_ready
        self.detached_selectors: set[str] = set()
        self.sticky_input_value: str = ""
        self.input_values: dict[str, str] = {}
        self.spawn_popup_on_click: bool = False
        self.events: list[tuple[Any, ...]] = []
        self.mouse = _FakeMouse(self)
        self.keyboard = _FakeKeyboard(self)
        self.main_frame = object()
        self.screenshot_bytes = b"\xff\xd8\xff\xe0FAKEJPEG"
        self.settle_calls = 0

    def set_default_timeout(self, ms: int) -> None:
        self.events.append(("timeout", ms))

    def goto(self, url: str, wait_until: str = "domcontentloaded", timeout: int = 0) -> None:
        del wait_until, timeout
        self.url = url
        self.events.append(("goto", url))

    def title(self) -> str:
        return self._title

    def bring_to_front(self) -> None:
        self.events.append(("bring_to_front", self.url))

    def wait_for_load_state(self, state: str, timeout: int = 0) -> None:
        del timeout
        if state == "networkidle":
            self.settle_calls += 1
        self.events.append(("wait_load", state))

    def wait_for_timeout(self, ms: int) -> None:
        self.events.append(("wait_ms", ms))

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(self, selector)

    def expect_navigation(self, wait_until: str = "domcontentloaded", timeout: int = 0) -> Any:
        del wait_until, timeout
        return contextlib.nullcontext()

    def go_back(self, wait_until: str = "domcontentloaded", timeout: int = 0) -> None:
        del wait_until, timeout
        self.url = "http://localhost:7770/"
        self.events.append(("go_back",))

    def go_forward(self, wait_until: str = "domcontentloaded", timeout: int = 0) -> None:
        del wait_until, timeout
        self.events.append(("go_forward",))

    def on(self, event: str, handler: Any) -> None:
        del event, handler

    def remove_listener(self, event: str, handler: Any) -> None:
        del event, handler

    def content(self) -> str:
        return f"<html><body>{self._text}</body></html>"

    def evaluate(self, script: str, arg: Any = None) -> Any:
        del arg
        if "loading-mask" in script:
            return False
        if "data-wa-id" in script:
            if self.blank_snaps_before_ready > 0:
                self.blank_snaps_before_ready -= 1
                return {
                    "url": self.url, "title": "", "scroll_y": 0, "max_scroll_y": 0, "scroll_pct": 100,
                    "viewport": [1280, 800], "headings": [], "alerts": [], "metrics": [], "tables": [],
                    "elements": [], "text": "",
                }
            return {
                "url": self.url, "title": self._title, "scroll_y": 0, "max_scroll_y": 400, "scroll_pct": 0,
                "viewport": [1280, 800], "headings": ["Heading 1"], "alerts": [], "metrics": [], "tables": [],
                "elements": list(self._elements), "text": self._text,
            }
        return "evaluated-dom-value"

    def screenshot(self, *, type: str = "jpeg", quality: int = 65, full_page: bool = False) -> bytes:
        self.events.append(("screenshot", type, quality, full_page))
        return self.screenshot_bytes


class _FakeContext:
    def __init__(self, kwargs: dict[str, Any], har_entries: list[dict[str, Any]] | None = None) -> None:
        self.kwargs = kwargs
        self.pages: list[_FakePage] = []
        self.closed = False
        self._har_entries = har_entries if har_entries is not None else [
            {"request": {"method": "GET", "url": "http://localhost:7770/"}, "response": {"status": 200}}
        ]

    def new_page(self) -> _FakePage:
        pg = _FakePage(self)
        self.pages.append(pg)
        return pg

    def storage_state(self) -> dict[str, Any]:
        return {"cookies": [{"name": "sid", "value": "abc"}], "origins": []}

    def close(self) -> None:
        self.closed = True
        har_path = self.kwargs.get("record_har_path")
        if har_path:
            Path(har_path).write_text(json.dumps({"log": {"entries": self._har_entries}}), encoding="utf-8")


class _FakeBrowser:
    def __init__(self, har_entries: list[dict[str, Any]] | None = None) -> None:
        self.contexts: list[_FakeContext] = []
        self._har_entries = har_entries

    def is_connected(self) -> bool:
        return True

    def new_context(self, **kwargs: Any) -> _FakeContext:
        ctx = _FakeContext(kwargs, har_entries=self._har_entries)
        self.contexts.append(ctx)
        return ctx


class _FakeLease:
    def __init__(self, urls: dict[str, str]) -> None:
        self.urls = urls
        self.dirty: list[str] = []

    def mark_dirty(self, *keys: str) -> None:
        self.dirty.extend(keys)


def test_browser_state_transitions_and_guards() -> None:
    session = br_browser.BrowserSession()
    assert session.state is br_browser.BrowserState.IDLE

    with pytest.raises(RuntimeError, match="cannot execute in state idle"):
        session.execute("noop", {})

    session.transition(br_browser.BrowserState.READY)
    session.transition(br_browser.BrowserState.READY)
    session.transition(br_browser.BrowserState.BLOCKED_CAPTCHA)
    with pytest.raises(RuntimeError, match="invalid BrowserState transition"):
        session.transition(br_browser.BrowserState.READY)
    with pytest.raises(Unavailable, match="captcha_blocked"):
        session.execute("noop", {})

    session.close()
    assert session.state is br_browser.BrowserState.CLOSED
    session.close()  # idempotent
    with pytest.raises(RuntimeError, match="invalid BrowserState transition"):
        session.transition(br_browser.BrowserState.READY)
    with pytest.raises(RuntimeError, match="requires IDLE state"):
        session.start("http://example.com")


@pytest.mark.parametrize(
    ("url", "title", "text", "n_elements", "expected"),
    [
        ("https://www.example.com/", "Access Denied", "Access Denied\nYou don't have permission\nReference #18.2a3b4c", 2, True),
        ("https://shop.example.com/", "Just a moment...", "Checking your browser before accessing cf-turnstile", 3, True),
        ("https://verify.trip.com/challenge", "Verification", "Please continue", 4, True),
        ("https://example.com/px-captcha", "Bot check", "Press & Hold", 1, True),
        ("https://example.com/search", "Results", "Protected by reCAPTCHA in footer", 25, False),
        ("https://example.com/about", "About Us", "Simple static page with 3 links", 3, False),
    ],
)
def test_detect_captcha_read_only(url: str, title: str, text: str, n_elements: int, expected: bool) -> None:
    assert br_browser.detect_captcha(url, title, text, n_elements) is expected


def test_vwa_and_split_and_wa_non_schema_stripping() -> None:
    urls = {"classifieds": "http://10.0.0.1:9980/", "reddit": "http://10.0.0.2:9999"}
    assert vwa_env.resolve_vwa_start_urls("__CLASSIFIEDS__/a |AND| __REDDIT__/f/tech", urls) == [
        "http://10.0.0.1:9980/a",
        "http://10.0.0.2:9999/f/tech",
    ]
    assert vwa_env.resolve_vwa_start_urls("__CLASSIFIEDS__", urls) == ["http://10.0.0.1:9980"]
    assert vwa_env.resolve_vwa_start_urls("", urls, ("reddit",)) == ["http://10.0.0.2:9999"]

    cleaned = wav_env.sanitize_agent_response(
        {
            "task_type": "RETRIEVE",
            "status": "SUCCESS",
            "retrieved_data": ["Item A"],
            "error_details": None,
            "early_stop": True,
            "capture_screenshot": False,
        }
    )
    assert cleaned == {"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["Item A"], "error_details": None}


def test_load_and_compress_image_resizes_and_preserves_raw(tmp_path: Path) -> None:
    src = tmp_path / "large.png"
    raw_img = Image.new("RGBA", (1600, 1200), (20, 120, 220, 255))
    raw_img.save(src, format="PNG")
    raw_size = src.stat().st_size

    out_path, b64 = br_browser.load_and_compress_image(str(src), max_dim=768, quality=80)
    assert out_path == src
    with Image.open(out_path) as preserved:
        assert preserved.size == (1600, 1200)
        assert preserved.format == "PNG"

    jpeg_bytes = base64.b64decode(b64)
    with Image.open(io.BytesIO(jpeg_bytes)) as compressed:
        assert compressed.format == "JPEG"
        assert compressed.mode == "RGB"
        assert compressed.size == (768, 576)
    assert len(jpeg_bytes) <= raw_size or len(jpeg_bytes) < 40_000


def test_action_parsing_across_all_three_envs() -> None:
    assert wav_env.parse_browser_action('{"tool": "fill", "arguments": {"wa_id": "e2", "value": "shoes", "press_enter": true}}') == (
        "fill",
        {"wa_id": "e2", "value": "shoes", "press_enter": True},
    )
    assert wav_env.parse_browser_action('{"tool": "switch_tab", "arguments": {"index": 1}}') == ("switch_tab", {"index": 1})
    assert wav_env.parse_browser_action('{"task_type": "NAVIGATE", "status": "SUCCESS"}') == (
        "submit",
        {"task_type": "NAVIGATE", "status": "SUCCESS"},
    )
    assert vwa_env.parse_vwa_action('{"tool": "click", "arguments": {"selector": "button.buy"}}') == ("click", {"selector": "button.buy"})
    assert vwa_env.parse_vwa_action('{"answer": "blue kayak"}') == ("stop", {"answer": "blue kayak"})
    assert om2w_env.parse_om2w_action("stop") == ("stop", {"answer": ""})
    assert om2w_env.parse_om2w_action("noop") == ("scroll", {"delta_y": 0})


def test_browser_session_actions_settling_and_har(monkeypatch: pytest.MonkeyPatch) -> None:
    mutating_har = [
        {"request": {"method": "POST", "url": "http://10.0.0.1:7770/checkout/cart/add"}, "response": {"status": 200}},
        {"request": {"method": "POST", "url": "http://10.0.0.2:9999/login"}, "response": {"status": 302}},
    ]
    fake_browser = _FakeBrowser(har_entries=mutating_har)
    monkeypatch.setattr(br_browser, "get_thread_browser", lambda: fake_browser)
    br_browser.invalidate_login_cache()

    session = br_browser.BrowserSession(record_har=True, capture_screenshot=False)
    snap = session.start(
        "http://10.0.0.1:7770/home",
        start_urls=["http://10.0.0.1:7770/home", "http://10.0.0.1:7770/tab2"],
        extra_headers={"X-M2-Admin-Auto-Login": "true"},
    )
    assert session.state is br_browser.BrowserState.READY
    ctx = fake_browser.contexts[-1]
    assert ctx.kwargs["extra_http_headers"]["X-M2-Admin-Auto-Login"] == br_browser.ADMIN_AUTO_LOGIN_HEADER
    assert len(ctx.pages) == 2
    assert len(snap["tabs"]) == 2 and snap["tabs"][0]["active"] is True
    assert snap["screenshot_b64"] == ""

    # Sticky input value triggers Control+A + Backspace explicit clear before fill + press_enter.
    page0 = ctx.pages[0]
    page0.sticky_input_value = "old query"
    page0.blank_snaps_before_ready = 1  # triggers blank-body retry!
    snap_fill = session.execute("fill", {"wa_id": "e1", "value": "new query", "press_enter": True})
    assert snap_fill["text"] == "Hello world"
    assert ("fill", '[data-wa-id="e1"]', "") in page0.events
    assert ("key", "Control+A") in page0.events
    assert ("key", "Backspace") in page0.events
    assert ("fill", '[data-wa-id="e1"]', "new query") in page0.events
    assert ("press", '[data-wa-id="e1"]', "Enter") in page0.events

    # Detached element falls back immediately to in-viewport pixel coordinates.
    page0.detached_selectors.add('[data-wa-id="e1"]')
    session.execute("click", {"wa_id": "e1"})
    assert ("mouse_click", 640.0, 200.0) in page0.events

    # Normalized click_xy converts [0,1] to viewport pixels; pixel click_xy stays pixels.
    session.execute("click_xy", {"x": 0.25, "y": 0.5})
    session.execute("click_xy", {"x": 300, "y": 400})
    assert ("mouse_click", 320.0, 400.0) in page0.events
    assert ("mouse_click", 300.0, 400.0) in page0.events

    # switch_tab & per-tab go_back start-page guard, then goto -> go_back.
    snap_tab = session.execute("switch_tab", {"index": 1})
    assert snap_tab["tabs"][1]["active"] is True
    assert snap_tab["can_go_back"] is False
    snap_back = session.execute("go_back", {})
    assert "already at start page" in snap_back["last_error"]
    snap_nav = session.execute("goto", {"url": "http://10.0.0.1:7770/tab2/details"})
    assert snap_nav["can_go_back"] is True
    snap_back2 = session.execute("go_back", {})
    assert snap_back2["last_error"] == ""

    # select_option falls back from value to label when value misses; popup tab auto-switches on click.
    page1 = ctx.pages[1]
    session.execute("select_option", {"selector": "select#sort", "value": "BAD_VAL", "label": "Price"})
    assert ("select_option", "select#sort", None, "Price") in page1.events
    page1.spawn_popup_on_click = True
    snap_pop = session.execute("click", {"selector": "a.open-popup"})
    assert snap_pop["url"] == "http://localhost:7770/popup"
    assert len(snap_pop["tabs"]) == 3 and snap_pop["tabs"][2]["active"] is True

    # Cached per-origin login storage_state executes login once across sessions.
    s_login1 = br_browser.BrowserSession()
    s_login1.start("http://10.0.0.9:7770/", login_sites={"shopping": "http://10.0.0.9:7770"})
    n_ctx_after_first = len(fake_browser.contexts)
    s_login1.close()
    s_login2 = br_browser.BrowserSession()
    s_login2.start("http://10.0.0.9:7770/", login_sites={"shopping": "http://10.0.0.9:7770"})
    assert len(fake_browser.contexts) == n_ctx_after_first + 1  # no extra login context on cache hit
    assert fake_browser.contexts[-1].kwargs["storage_state"]["cookies"][0]["name"] == "sid"
    s_login2.close()
    br_browser.invalidate_login_cache("http://10.0.0.9:7770")

    # HAR collection closes context, cleans up tempdir, and detects only true mutations.
    har_dir_path = Path(ctx.kwargs["record_har_path"]).parent
    entries = session.finish_and_collect_har()
    assert session.state is br_browser.BrowserState.CLOSED
    assert ctx.closed and not har_dir_path.exists()
    assert len(entries) == 2
    assert br_browser.har_mutated_sites(entries, {"shopping": "http://10.0.0.1:7770", "reddit": "http://10.0.0.2:9999"}) == ["shopping"]


def test_envs_integration_lease_structured_obs_and_captcha(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mutating_har = [{"request": {"method": "POST", "url": "http://10.0.0.5:9980/item/create"}, "response": {"status": 200}}]
    fake_browser = _FakeBrowser(har_entries=mutating_har)
    monkeypatch.setattr(br_browser, "get_thread_browser", lambda: fake_browser)

    # 1. WebArenaVerifiedEnv with lease + submit non-schema key stripping + structured obs.data.
    wa_lease = _FakeLease({"shopping": "http://10.0.0.5:9980"})
    wa_task = wav_env.TaskRow(
        task_id=7, intent_template_id=1, sites=("shopping",), start_urls=("__SHOPPING__/a", "__SHOPPING__/b"),
        intent="Find product", is_hard=False, revision=1, evaluators=("AgentResponseEvaluator",),
    )
    wa_env = wav_env.WebArenaVerifiedEnv(tasks={7: wa_task}, lease=wa_lease, max_steps=5)
    obs = wa_env.reset(7)
    assert obs.data["instruction"] == "Find product"
    assert obs.data["benchmark"] == "webarena_verified"
    assert obs.data["start_urls"] == ["http://10.0.0.5:9980/a", "http://10.0.0.5:9980/b"]
    assert obs.data["elements"][0]["id"] == "e1"
    _, out = wa_env.step(
        json.dumps({"tool": "submit", "arguments": {"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["X"], "early_stop": True, "capture_screenshot": True}})
    )
    assert out.done
    assert wa_env.metrics()["agent_response"] == {"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["X"]}
    assert wa_lease.dirty == ["shopping"]

    # 2. VisualWebArenaEnv: multi-tab |AND|, input image compression, initial JPEG screenshot, settled program_html, HAR mutation.
    img_path = tmp_path / "ref.png"
    Image.new("RGB", (900, 600), (10, 20, 30)).save(img_path, format="PNG")
    vwa_lease = _FakeLease({"classifieds": "http://10.0.0.5:9980"})
    vwa_task = vwa_env.TaskRow(
        seed=0, suite="classifieds", task_id=0, intent_template_id=0, sites=("classifieds",),
        start_url="__CLASSIFIEDS__/p1 |AND| __CLASSIFIEDS__/p2", intent="Post item",
        input_images=(str(img_path),), require_login=False, require_reset=False,
        overall_difficulty="easy", visual_difficulty="easy", reasoning_difficulty="easy",
        eval_spec={"eval_types": ["program_html"], "program_html": [{"url": "__CLASSIFIEDS__/check", "locator": "document.title"}]},
    )
    ve = vwa_env.VisualWebArenaEnv(tasks={0: vwa_task}, lease=vwa_lease, max_steps=5)
    vobs = ve.reset(0)
    assert vobs.data["start_urls"] == ["http://10.0.0.5:9980/p1", "http://10.0.0.5:9980/p2"]
    assert vobs.data["screenshot_b64"] != ""  # 1 initial viewport frame on reset
    assert "input_image_0" in vobs.data["images"]
    vpage = fake_browser.contexts[-1].pages[0]
    settle_before = vpage.settle_calls
    _, vout = ve.step('{"tool": "stop", "arguments": {"answer": "done"}}')
    assert vout.done
    assert vpage.settle_calls > settle_before  # wait_page_settled called after program_html goto
    assert ve.metrics()["mutated_sites"] == ["classifieds"]
    assert vwa_lease.dirty == ["classifieds"]

    # 3. OnlineMind2WebEnv: decoupled WebJudge JPEG frames + final frame before stop + CAPTCHA -> Unavailable.
    om_task = om2w_env.TaskRow(
        seed=0, task_id="om-1", confirmed_task="Search flights", website="https://example.com/", reference_length=3, level="easy"
    )
    oe = om2w_env.OnlineMind2WebEnv(tasks={0: om_task}, capture_screenshot=False, max_steps=5)
    oobs = oe.reset(0)
    assert oobs.data["instruction"] == "Search flights"
    assert oobs.data["screenshot_b64"] == ""  # agent vision off
    assert len(oe.metrics()["screenshots_b64"]) == 1  # WebJudge still captured frame 0
    fake_browser.contexts[-1].pages[0].screenshot_bytes = b"\xff\xd8\xff\xe0FINALJPG"
    _, oout = oe.step('{"tool": "stop", "arguments": {"answer": "ignored"}}')
    assert oout.done
    assert len(oe.metrics()["screenshots_b64"]) == 2  # final post-settle frame captured before stop

    # CAPTCHA wall raises Unavailable("captcha_blocked") on reset AND mid-episode step.
    captcha_task = om2w_env.TaskRow(
        seed=1, task_id="om-2", confirmed_task="Book hotel", website="https://verify.trip.com/bot", reference_length=3, level="easy"
    )
    oe_cap = om2w_env.OnlineMind2WebEnv(tasks={1: captcha_task}, max_steps=5)
    with pytest.raises(Unavailable, match="captcha_blocked"):
        oe_cap.reset(1)

    oe_step_cap = om2w_env.OnlineMind2WebEnv(tasks={0: om_task}, max_steps=5)
    oe_step_cap.reset(0)
    with pytest.raises(Unavailable, match="captcha_blocked"):
        oe_step_cap.step('{"tool": "goto", "arguments": {"url": "https://verify.trip.com/challenge"}}')


def test_required_sites_unions_start_url_placeholders_and_har_trims_large_html() -> None:
    """Bugs #5 and #9 regressions: cross-site `__REDDIT__` placeholder keys & large `text/html` HAR trimming."""
    from benchrunner.dataset import Case
    from benchrunner.sets import visualwebarena as vwa_set
    from benchrunner.sets import webarena_verified as wa_set

    vwa_case = Case(
        id="classifieds-231",
        payload={
            "sites": ["classifieds"],
            "start_url": "__REDDIT__/f/Maine/99914 |AND| __CLASSIFIEDS__",
        },
    )
    assert vwa_set._resource_keys(vwa_case) == ("classifieds", "reddit")

    wa_case = Case(
        id="task-999",
        payload={
            "sites": ["shopping"],
            "start_urls": ["__SHOPPING_ADMIN__/sales/order/", "__SHOPPING__"],
        },
    )
    assert wa_set._resource_keys(wa_case) == ("shopping", "shopping_admin")

    entries = [
        {"response": {"content": {"mimeType": "text/html; charset=utf-8", "text": "x" * 40_000}}},
        {"response": {"content": {"mimeType": "text/html", "text": "<html>small</html>"}}},
        {"response": {"content": {"mimeType": "application/json", "text": '{"ok":true}' * 5_000}}},
        {"response": {"content": {"mimeType": "image/png", "text": "AAAA", "encoding": "base64"}}},
    ]
    trimmed = br_browser.BrowserSession._trim_har_entries(entries)
    assert "text" not in trimmed[0]["response"]["content"]
    assert trimmed[1]["response"]["content"]["text"] == "<html>small</html>"
    assert "text" in trimmed[2]["response"]["content"]  # JSON never trimmed
    assert "text" not in trimmed[3]["response"]["content"]


@pytest.mark.slow
@pytest.mark.parametrize("navigate", [True, False])
def test_chromium_publishes_controls_text_and_pixels_from_one_page(tmp_path, monkeypatch, navigate):
    playwright = pytest.importorskip("playwright.sync_api")
    start, result = tmp_path / "start.html", tmp_path / "result.html"
    start.write_text('<button onclick="window.clicked=true">Search</button>')
    result.write_text('<body style="background:lime"><table><tr><td>TKT-093</td></tr></table></body>')
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("Chromium unavailable")
        with pw.chromium.launch(headless=True) as browser:
            monkeypatch.setattr(br_browser, "get_thread_browser", lambda: browser)
            session = br_browser.BrowserSession(capture_screenshot=True)
            initial = session.start(start.as_uri())
            page = session.page
            screenshot = page.screenshot
            def during_capture(**kw):
                assert page.evaluate("window.clicked")
                if navigate:
                    page.goto(result.as_uri())
                else:
                    page.set_content(result.read_text())
                monkeypatch.setattr(page, "screenshot", screenshot)
                return screenshot(**kw)

            monkeypatch.setattr(page, "screenshot", during_capture)
            snap = session.execute("click", {"wa_id": initial["elements"][0]["id"]})
            assert snap["url"] == (result if navigate else start).as_uri()
            assert "TKT-093" in snap["text"] and not snap["elements"]
            assert snap["tables"][0]["rows"] == [["TKT-093"]]
            assert next(t for t in snap["tabs"] if t["active"])["url"] == snap["url"]
            with Image.open(io.BytesIO(base64.b64decode(snap["screenshot_b64"]))) as image:
                assert image.getpixel((100, 100))[1] > 240 and image.getpixel((100, 100))[0] < 15
            session.close()


def test_continuous_page_changes_never_publish_a_mixed_snapshot(monkeypatch):
    browser = _FakeBrowser()
    monkeypatch.setattr(br_browser, "get_thread_browser", lambda: browser)
    session = br_browser.BrowserSession(capture_screenshot=True, record_judge_screenshots=True)
    session.start("https://example.test")
    page = session.page

    def unstable(**kw):
        page._text += " changed"
        return page.screenshot_bytes

    monkeypatch.setattr(page, "screenshot", unstable)
    snap = session.execute("screenshot", {})
    assert snap["elements"] and snap["text"] == page._text and not snap["screenshot_b64"]
    assert base64.b64decode(snap["judge_screenshot_b64"]) == page.screenshot_bytes
    assert not snap["last_error"] and "Screenshot omitted" in snap["alerts"][-1]
    session.close()


@pytest.mark.parametrize("record", [False, True])
def test_text_only_snapshot_uses_one_dom_read_even_with_live_updates(monkeypatch, record):
    monkeypatch.setattr(br_browser, "get_thread_browser", lambda: _FakeBrowser())
    session = br_browser.BrowserSession(capture_screenshot=False, record_judge_screenshots=record)
    session.start("https://example.test")
    page = session.page
    read = page.evaluate

    def update(script, *args):
        page._text += " tick"
        return read(script, *args)

    monkeypatch.setattr(page, "evaluate", update)
    snap = session.execute("noop", {})
    assert snap["text"] == "Hello world tick" and snap["elements"] and not snap["last_error"]
    assert not snap["alerts"] and not snap["screenshot_b64"]
    if record:
        assert base64.b64decode(snap["judge_screenshot_b64"]) == page.screenshot_bytes
    session.close()


def test_snapshot_error_does_not_report_a_successful_action_as_failed(monkeypatch):
    monkeypatch.setattr(br_browser, "get_thread_browser", lambda: _FakeBrowser())
    session = br_browser.BrowserSession(capture_screenshot=True)
    session.start("https://example.test")
    page = session.page

    def redirect(*args):
        raise RuntimeError("navigation interrupted the read")

    monkeypatch.setattr(page, "evaluate", redirect)
    snap = session.execute("fill", {"wa_id": "e1", "value": "cedar"})
    assert page.input_values['[data-wa-id="e1"]'] == "cedar"
    assert not snap["last_error"] and "DOM snapshot error" in snap["alerts"][0]
    assert not snap["elements"] and not snap["screenshot_b64"]
    session.close()
