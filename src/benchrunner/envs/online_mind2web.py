"""Online-Mind2Web (`OSU-NLP-Group/Online-Mind2Web`): live web environment & faithful WebJudge evaluator.

Upstream of record:
- Code & WebJudge evaluator: `OSU-NLP-Group/Online-Mind2Web` @ `1a8db93168d5d7870402b7f453160e1c557153c8` (MIT license).
- Dataset: 300 live web tasks (81 easy, 143 medium, 76 hard) from `osunlp/Online-Mind2Web` (CC-BY-4.0), sourced
  via the ungated CC-BY-4.0 Hugging Face mirror `hud-evals/Online-Mind2Web` @ `223f978192e8e56b56f22c0b9f7771c3b73ae17d`
  (includes the 2025-11-03 36-task CAPTCHA/dead-site refresh; see `SCORER_NOTE` regarding the 16 subsequent task
  refreshes gated on `osunlp/Online-Mind2Web`).
- Evaluator transcribed with attribution from `src/methods/webjudge_online_mind2web.py::WebJudge_Online_Mind2Web_eval`
  and `src/utils.py` (`encode_image`, `extract_predication`).

All upstream WebJudge prompts, parameters, and parsing quirks are preserved verbatim:
1. Three-stage pipeline: `identify_key_points` -> per-screenshot `judge_image` (`score_threshold = 3`, unparseable
   score -> `0`) -> `WebJudge_Online_Mind2Web_eval` outcome judgment (capped at `MAX_IMAGE = 50` screenshots, using
   the shorter prompt without snapshot thoughts when 0 screenshots pass the threshold).
2. `extract_predication`: checks `"success" in response.lower().split("status:")[1]` (splits on the FIRST `status:`,
   substring match, returns `0` on missing `status:` / `IndexError`).
3. Only factual actions (never agent thoughts or final response text) are passed in `Action History`, and episodes
   start directly at the task's specified `website` URL (never Google Search).
"""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import dataset
from ..sets._scorer_deps import require_scorer_modules, scorer_module
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec, Unavailable
from ._browser import (
    COMMON_BROWSER_TOOLS,
    DEFAULT_USER_AGENT,
    BrowserSession,
    BrowserState,
    build_obs_data,
    parse_tool_action,
)

UPSTREAM_REPO = "OSU-NLP-Group/Online-Mind2Web"
UPSTREAM_COMMIT = "1a8db93168d5d7870402b7f453160e1c557153c8"
DATASET_REPO = "hud-evals/Online-Mind2Web"
DATASET_REVISION = "223f978192e8e56b56f22c0b9f7771c3b73ae17d"
DATA_FILE = "online_mind2web.parquet"
SCORER_SYMBOL = "src/methods/webjudge_online_mind2web.py::WebJudge_Online_Mind2Web_eval"
OFFICIAL_JUDGE_MODEL = "gpt-6-luna"
SCORE_THRESHOLD = 3
MAX_IMAGE = 50
MAX_STEPS = 30
JUDGE_MAX_TOKENS = 512

LEVELS: tuple[str, ...] = ("easy", "medium", "hard")

# Verbatim prompts from `OSU-NLP-Group/Online-Mind2Web` @ `1a8db93168d5d7870402b7f453160e1c557153c8`
# (`src/methods/webjudge_online_mind2web.py`, MIT license).

KEY_POINTS_SYSTEM_MSG = """You are an expert tasked with analyzing a given task to identify the key points explicitly stated in the task description.

**Objective**: Carefully analyze the task description and extract the critical elements explicitly mentioned in the task for achieving its goal.

**Instructions**:
1. Read the task description carefully.
2. Identify and extract **key points** directly stated in the task description.
   - A **key point** is a critical element, condition, or step explicitly mentioned in the task description.
   - Do not infer or add any unstated elements.
   - Words such as "best," "highest," "cheapest," "latest," "most recent," "lowest," "closest," "highest-rated," "largest," and "newest" must go through the sort function(e.g., the key point should be "Filter by highest").

**Respond with**:
- **Key Points**: A numbered list of the explicit key points for completing this task, one per line, without explanations or additional details."""

JUDGE_IMAGE_SYSTEM_MSG = """You are an expert evaluator tasked with determining whether an image contains information about the necessary steps to complete a task.

**Objective**: Analyze the provided image and decide if it shows essential steps or evidence required for completing the task. Use your reasoning to explain your decision before assigning a score.

**Instructions**:
1. Provide a detailed description of the image, including its contents, visible elements, text (if any), and any notable features.

2. Carefully examine the image and evaluate whether it contains necessary steps or evidence crucial to task completion:  
- Identify key points that could be relevant to task completion, such as actions, progress indicators, tool usage, applied filters, or step-by-step instructions.  
- Does the image show actions, progress indicators, or critical information directly related to completing the task?  
- Is this information indispensable for understanding or ensuring task success?
- If the image contains partial but relevant information, consider its usefulness rather than dismissing it outright.

3. Provide your response in the following format:  
- **Reasoning**: Explain your thought process and observations. Mention specific elements in the image that indicate necessary steps, evidence, or lack thereof.  
- **Score**: Assign a score based on the reasoning, using the following scale:  
    - **1**: The image does not contain any necessary steps or relevant information.  
    - **2**: The image contains minimal or ambiguous information, unlikely to be essential.  
    - **3**: The image includes some relevant steps or hints but lacks clarity or completeness.  
    - **4**: The image contains important steps or evidence that are highly relevant but not fully comprehensive.  
    - **5**: The image clearly displays necessary steps or evidence crucial for completing the task.

Respond with:  
1. **Reasoning**: [Your explanation]  
2. **Score**: [1-5]"""

OUTCOME_SYSTEM_MSG = """You are an expert in evaluating the performance of a web navigation agent. The agent is designed to help a human user navigate a website to complete a task. Given the user's task, the agent's action history, key points for task completion, some potentially important web pages in the agent's trajectory and their reasons, your goal is to determine whether the agent has completed the task and achieved all requirements.

Your response must strictly follow the following evaluation criteria!
*Important Evaluation Criteria*:
1: The filtered results must be displayed correctly. If filters were not properly applied (i.e., missing selection, missing confirmation, or no visible effect in results), the task is not considered successful.
2: You must carefully check whether these snapshots and action history meet these key points. Ensure that specific filter conditions, such as "best," "highest," "cheapest," "latest," "most recent," "lowest," "closest," "highest-rated," "largest," and "newest" are correctly applied using the filter function(e.g., sort function).
3: Certain key points or requirements should be applied by the filter. Otherwise, a search with all requirements as input will be deemed a failure since it cannot guarantee that all results meet the requirements!
4: If the task requires filtering by a specific range of money, years, or the number of beds and bathrooms, the applied filter must exactly match the given requirement. Any deviation results in failure. To ensure the task is successful, the applied filter must precisely match the specified range without being too broad or too narrow.
Examples of Failure Cases:
- If the requirement is less than $50, but the applied filter is less than $25, it is a failure.
- If the requirement is $1500-$2500, but the applied filter is $2000-$2500, it is a failure.
- If the requirement is $25-$200, but the applied filter is $0-$200, it is a failure.
- If the required years are 2004-2012, but the filter applied is 2001-2012, it is a failure.
- If the required years are before 2015, but the applied filter is 2000-2014, it is a failure.
- If the task requires exactly 2 beds, but the filter applied is 2+ beds, it is a failure.
5: Some tasks require a submission action or a display of results to be considered successful.
6: If the retrieved information is invalid or empty(e.g., No match was found), but the agent has correctly performed the required action, it should still be considered successful.
7: If the current page already displays all available items, then applying a filter is not necessary. As long as the agent selects items that meet the requirements (e.g., the cheapest or lowest price), the task is still considered successful.

*IMPORTANT*
Format your response into two lines as shown below:

Thoughts: <your thoughts and reasoning process based on double-checking each key points and the evaluation criteria>
Status: "success" or "failure"
"""

OUTCOME_PROMPT_WITH_THOUGHTS = """User Task: {task}

Key Points: {key_points}

Action History:
{last_actions}

The potentially important snapshots of the webpage in the agent's trajectory and their reasons:
{thoughts}"""

OUTCOME_PROMPT_NO_IMAGES = """User Task: {task}

Key Points: {key_points}

Action History:
{last_actions}"""

_STOP_TOOL = ToolSpec(
    name="stop",
    description="Finish the live web navigation episode (note: WebJudge scores factual actions + screenshots only).",
    parameters={"type": "object", "properties": {"answer": {"type": "string"}}},
)

TOOLS: tuple[ToolSpec, ...] = (*COMMON_BROWSER_TOOLS, _STOP_TOOL)

_SCORE_DIGIT_RE = re.compile(r"[1-5]")


@dataclass(frozen=True)
class TaskRow:
    seed: int
    task_id: str
    confirmed_task: str
    website: str
    reference_length: int
    level: str


def website_group(url: str) -> str:
    host = (urllib.parse.urlparse(url).netloc or url).lower()
    if host.startswith("www."):
        host = host[4:]
    return host or "unknown"


def load_tasks(raw_dir: Path | None = None) -> dict[int, TaskRow]:
    root = raw_dir or (dataset.default_data_dir() / "online_mind2web" / "raw")
    parquet_path = root / DATA_FILE
    if not parquet_path.is_file():
        return {}
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    out: dict[int, TaskRow] = {}
    for idx, row in enumerate(table.to_pylist()):
        td: Mapping[str, Any] = {}
        raw_eval = row.get("evaluate_tool")
        if isinstance(raw_eval, str) and raw_eval.strip():
            ev_obj = json.loads(raw_eval)
            td = ev_obj.get("arguments", {}).get("arguments", {}).get("task_description", {}) or {}
        elif isinstance(raw_eval, Mapping):
            td = raw_eval.get("arguments", {}).get("arguments", {}).get("task_description", {}) or {}
        if not td:
            td = row
        task_id = str(td["task_id"]).strip()
        confirmed_task = str(td["confirmed_task"]).strip()
        website = str(td["website"]).strip()
        ref_len = int(td.get("reference_length", 0))
        level = str(td.get("level", "unknown")).strip().lower()
        out[idx] = TaskRow(
            seed=idx,
            task_id=task_id,
            confirmed_task=confirmed_task,
            website=website,
            reference_length=ref_len,
            level=level,
        )
    return out


# ---- Faithful WebJudge_Online_Mind2Web_eval transcription ----


def encode_image_b64_to_jpeg(image_b64: str) -> str:
    """Upstream `src/utils.py::encode_image`: decode image bytes, convert RGBA->RGB, encode as JPEG base64."""
    pil_image = scorer_module("PIL.Image", benchmark="online_mind2web", package="pillow")
    try:
        img = pil_image.open(io.BytesIO(base64.b64decode(image_b64)))
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as exc:
        raise ScoringError(f"online_mind2web failed to encode trajectory screenshot to JPEG: {exc}") from exc


def parse_key_points(raw_reply: str) -> str:
    """Exact post-processing from `webjudge_online_mind2web.py:139-147`."""
    kp = str(raw_reply).replace("\n\n", "\n")
    try:
        kp = kp.split("**Key Points**:")[1]
        kp = "\n".join(line.lstrip() for line in kp.splitlines())
    except IndexError:
        kp = kp.split("Key Points:")[-1]
        kp = "\n".join(line.lstrip() for line in kp.splitlines())
    return kp


def parse_image_judge_reply(response: str) -> tuple[int, str]:
    """Exact post-processing from `webjudge_online_mind2web.py:155-165` (unparseable score -> 0)."""
    try:
        score_text = response.split("Score")[1]
        thought = response.split("**Reasoning**:")[-1].strip().lstrip("\n").split("\n\n")[0].replace("\n", " ")
        found = _SCORE_DIGIT_RE.findall(score_text)
        score = int(found[0])
        return score, thought
    except Exception:
        return 0, ""


def extract_prediction(response: str) -> float:
    """Exact transcription of `src/utils.py::extract_predication(response, 'WebJudge_Online_Mind2Web_eval')`.

    Upstream quirks preserved verbatim:
    - Splits on the FIRST occurrence of `'status:'` (case-insensitive) and checks `'success' in ...`.
    - Missing `'status:'` catches `IndexError` and returns `0.0`.
    """
    try:
        if "success" in str(response).lower().split("status:")[1]:
            return 1.0
        return 0.0
    except Exception:
        return 0.0


def build_key_points_messages(task: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": KEY_POINTS_SYSTEM_MSG},
        {"role": "user", "content": [{"type": "text", "text": f"Task: {task}"}]},
    ]


def build_judge_image_messages(task: str, key_points: str, jpg_b64: str) -> list[dict[str, Any]]:
    text = f"**Task**: {task}\n\n**Key Points for Task Completion**: {key_points}\n\nThe snapshot of the web page is shown in the image."
    return [
        {"role": "system", "content": JUDGE_IMAGE_SYSTEM_MSG},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg_b64}", "detail": "high"}},
            ],
        },
    ]


def evaluate_webjudge_online_mind2web(
    task: str,
    action_history: Sequence[str],
    screenshots_b64: Sequence[str],
    judge_ask: Callable[[list[dict[str, Any]], int], str],
    *,
    score_threshold: int = SCORE_THRESHOLD,
) -> dict[str, Any]:
    """Run all 3 stages of upstream `WebJudge_Online_Mind2Web_eval` + `extract_predication`."""
    # Stage 1: Key Point Identification
    kp_raw = judge_ask(build_key_points_messages(task), 0)
    key_points = parse_key_points(kp_raw)

    # Stage 2: Key Screenshot Identification
    encoded_jpegs = [encode_image_b64_to_jpeg(b64) for b64 in screenshots_b64]
    image_scores: list[int] = []
    whole_content_img: list[dict[str, Any]] = []
    whole_thoughts: list[str] = []

    for idx, jpg_b64 in enumerate(encoded_jpegs):
        resp = judge_ask(build_judge_image_messages(task, key_points, jpg_b64), idx + 1)
        sc, thought = parse_image_judge_reply(resp)
        image_scores.append(sc)
        if sc >= score_threshold:
            # Departure note: upstream line 169 tags JPEG bytes as `image/png`; we tag actual JPEG bytes as `image/jpeg`
            # so non-OpenAI multimodal judges (Anthropic/Gemini) do not reject MIME-vs-magic mismatch with HTTP 400.
            whole_content_img.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{jpg_b64}", "detail": "high"},
                }
            )
            if thought != "":
                whole_thoughts.append(thought)

    whole_content_img = whole_content_img[:MAX_IMAGE]
    whole_thoughts = whole_thoughts[:MAX_IMAGE]

    # Stage 3: Outcome Judgment
    formatted_actions = "\n".join(f"{i + 1}. {act}" for i, act in enumerate(action_history))
    if len(whole_content_img) == 0:
        final_text = OUTCOME_PROMPT_NO_IMAGES.format(
            task=task,
            key_points=key_points,
            last_actions=formatted_actions,
        )
    else:
        formatted_thoughts = "\n".join(f"{i + 1}. {th}" for i, th in enumerate(whole_thoughts))
        final_text = OUTCOME_PROMPT_WITH_THOUGHTS.format(
            task=task,
            key_points=key_points,
            last_actions=formatted_actions,
            thoughts=formatted_thoughts,
        )

    final_messages = [
        {"role": "system", "content": OUTCOME_SYSTEM_MSG},
        {"role": "user", "content": [{"type": "text", "text": final_text}, *whole_content_img]},
    ]
    final_reply = judge_ask(final_messages, len(encoded_jpegs) + 1)
    success = extract_prediction(final_reply)
    return {
        "success": success,
        "key_points": key_points,
        "image_scores": image_scores,
        "selected_count": len(whole_content_img),
        "final_text": final_text,
        "final_system": OUTCOME_SYSTEM_MSG,
        "final_reply": final_reply,
    }


# ---- Host readiness & Playwright live-web Env ----


def check_ready() -> None:
    """Verify Pillow (for JPEG screenshot encoding) and Playwright (for live web episodes)."""
    require_scorer_modules("online_mind2web", "PIL")
    try:
        __import__("playwright")
    except ImportError as exc:
        raise Misconfigured(
            "online_mind2web is not ready: `playwright` is not installed for live Online-Mind2Web browser episodes"
        ) from exc


_OM2W_SHORTCUTS: Mapping[str, tuple[str, dict[str, Any]]] = {
    "noop": ("scroll", {"delta_y": 0}),
    "stop": ("stop", {"answer": ""}),
}


def parse_om2w_action(raw: str) -> tuple[str, dict[str, Any]]:
    tool, args, _ = parse_tool_action(raw, shortcuts=_OM2W_SHORTCUTS)
    return tool, args


def _format_factual_action(tool: str, args: Mapping[str, Any], status: str, *, target_label: str = "") -> str:
    """Format one factual action line for WebJudge (excludes solver thoughts / final answers per upstream README)."""
    target = target_label or args.get("label") or args.get("selector") or args.get("wa_id") or args.get("element_id") or ""
    if tool == "goto":
        desc = f"GOTO {args.get('url', '')}"
    elif tool == "click":
        desc = f"CLICK {target}"
    elif tool == "click_xy":
        desc = f"CLICK coords({args.get('x', 0)}, {args.get('y', 0)})"
    elif tool in {"fill", "fill_submit"}:
        desc = f"TYPE {target} -> {str(args.get('value', ''))!r}"
    elif tool == "press":
        desc = f"PRESS {args.get('key', '')}" + (f" on {target}" if target else "")
    elif tool == "select_option":
        desc = f"SELECT {target} -> {str(args.get('value', args.get('label', '')))!r}"
    elif tool in {"scroll", "scroll_down", "scroll_up"}:
        dy = int(args.get("delta_y", 0))
        if tool == "scroll_up":
            dy = -abs(dy)
        desc = f"SCROLL delta_y={dy}"
    elif tool in {"go_back", "back"}:
        desc = "GO_BACK"
    elif tool == "switch_tab":
        desc = f"SWITCH_TAB {args.get('index', 0)}"
    else:
        desc = f"{tool.upper()} {json.dumps(dict(args), sort_keys=True)[:120]}"
    return f"{desc} | {status}"


class OnlineMind2WebEnv:
    """BenchRunner `Env` for Online-Mind2Web (300 live web tasks starting on the specified website)."""

    name = "online_mind2web"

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
        self._site_urls = dict(site_urls) if site_urls is not None else {}
        self._lease = lease
        self._capture_screenshot = bool(capture_screenshot)
        self._max_steps = max_steps
        self._backend: Any = None
        self._task: TaskRow | None = None
        self._step_count = 0
        self._action_history: list[str] = []
        self._screenshots_b64: list[str] = []
        self._urls_visited: list[str] = []

    def _task_map(self) -> dict[int, TaskRow]:
        if self._tasks is None:
            self._tasks = load_tasks(self._raw_dir)
        return self._tasks

    def _record_judge_shot(self, snap: Mapping[str, Any]) -> None:
        shot = snap.get("judge_screenshot_b64") or snap.get("screenshot_b64")
        if shot:
            self._screenshots_b64.append(str(shot))

    def _capture_final_judge_shot(self) -> None:
        if isinstance(self._backend, BrowserSession):
            final_shot = self._backend.capture_final_screenshot()
            if final_shot and (not self._screenshots_b64 or self._screenshots_b64[-1] != final_shot):
                self._screenshots_b64.append(final_shot)

    def _raise_if_captcha_blocked(self, snap: Mapping[str, Any]) -> None:
        if snap.get("captcha_blocked") or getattr(self._backend, "state", None) is BrowserState.BLOCKED_CAPTCHA:
            self.close()
            raise Unavailable("captcha_blocked")

    def reset(self, seed: int) -> Observation:
        tmap = self._task_map()
        sid = int(seed)
        if sid not in tmap:
            raise ValueError(f"unknown online_mind2web seed {sid}")
        self.close()
        self._task = tmap[sid]
        self._step_count = 0
        self._action_history = []
        self._screenshots_b64 = []
        self._urls_visited = []
        if self._backend_factory is None:
            self._backend = BrowserSession(
                record_har=False,
                capture_screenshot=self._capture_screenshot,
                record_judge_screenshots=True,
                detect_captcha_enabled=True,
                user_agent=DEFAULT_USER_AGENT,
            )
        else:
            self._backend = self._backend_factory()
        snap = self._backend.start(self._task.website)
        self._raise_if_captcha_blocked(snap)
        self._record_judge_shot(snap)
        self._urls_visited.append(str(snap.get("url", self._task.website)))
        return self._format_obs(snap)

    def _format_obs(self, snap: Mapping[str, Any], *, last_error: str = "") -> Observation:
        assert self._task is not None
        header = [
            f"Online-Mind2Web Task ({self._task.task_id}): {self._task.confirmed_task}",
            f"Starting Website: {self._task.website}",
            f"URL: {snap.get('url', '')}",
            f"Title: {snap.get('title', '')}",
        ]
        text = "\n".join(header) + "\n\n" + str(snap.get("text", ""))
        return Observation(
            text=text,
            menu=(
                Choice(id="noop", text="scroll(0)"),
                Choice(id="stop", text="stop()"),
            ),
            tools=TOOLS,
            data=build_obs_data(
                snap,
                benchmark=self.name,
                instruction=self._task.confirmed_task,
                site_urls=self._site_urls,
                step=self._step_count,
                max_steps=self._max_steps,
                last_error=last_error,
                extra={
                    "task_id": self._task.task_id,
                    "website": self._task.website,
                },
            ),
        )

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._task is None or self._backend is None:
            raise RuntimeError("call reset() before step()")
        tool, args = parse_om2w_action(action)
        self._step_count += 1
        if tool == "stop":
            # Do NOT append solver's final text answer to `action_history` (per upstream README anti-hallucination rule).
            self._capture_final_judge_shot()
            self.close()
            return (
                Observation(text="", menu=(), data={"stopped": True, "steps": self._step_count}),
                Outcome(done=True, note="stop"),
            )

        last_error = ""
        if tool == "invalid":
            last_error = f"Invalid action: {args.get('raw', '')}"
            snap: dict[str, Any] = {
                "url": self._urls_visited[-1] if self._urls_visited else "",
                "title": "",
                "text": last_error,
            }
            note = "invalid_action"
        else:
            target_label = ""
            if isinstance(self._backend, BrowserSession):
                target_label = self._backend.element_label(args.get("wa_id") or args.get("element_id"))
            try:
                snap = self._backend.execute(tool, args)
            except Unavailable:
                self.close()
                raise
            except Exception as exc:
                last_error = f"Browser error ({tool}): {exc}"
                snap = {
                    "url": self._urls_visited[-1] if self._urls_visited else "",
                    "title": "",
                    "text": last_error,
                }
                note = "browser_error"
                self._action_history.append(_format_factual_action(tool, args, "FAILED", target_label=target_label))
            else:
                self._raise_if_captcha_blocked(snap)
                last_error = str(snap.get("last_error") or "")
                note = "browser_error" if last_error else "ok"
                status = "FAILED" if last_error else "SUCCESS"
                self._action_history.append(_format_factual_action(tool, args, status, target_label=target_label))
                self._record_judge_shot(snap)
                self._urls_visited.append(str(snap.get("url", "")))

        if self._step_count >= self._max_steps:
            self._capture_final_judge_shot()
            self.close()
            return (
                Observation(text=str(snap.get("text", "")), menu=(), data={"step": self._step_count, "max_steps": self._max_steps}),
                Outcome(done=True, note="max_steps reached"),
            )
        return self._format_obs(snap, last_error=last_error), Outcome(done=False, note=note)

    def metrics(self) -> dict[str, Any]:
        return {
            "seed": self._task.seed if self._task else -1,
            "task_id": self._task.task_id if self._task else "",
            "action_history": list(self._action_history),
            "screenshots_b64": list(self._screenshots_b64),
            "urls_visited": list(self._urls_visited),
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
) -> OnlineMind2WebEnv:
    return OnlineMind2WebEnv(raw_dir=raw_dir, site_urls=site_urls, lease=lease, capture_screenshot=capture_screenshot)


__all__ = [
    "DATASET_REPO",
    "DATASET_REVISION",
    "DATA_FILE",
    "JUDGE_IMAGE_SYSTEM_MSG",
    "JUDGE_MAX_TOKENS",
    "KEY_POINTS_SYSTEM_MSG",
    "LEVELS",
    "MAX_IMAGE",
    "MAX_STEPS",
    "OFFICIAL_JUDGE_MODEL",
    "OUTCOME_PROMPT_NO_IMAGES",
    "OUTCOME_PROMPT_WITH_THOUGHTS",
    "OUTCOME_SYSTEM_MSG",
    "SCORER_SYMBOL",
    "SCORE_THRESHOLD",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "OnlineMind2WebEnv",
    "TaskRow",
    "build_judge_image_messages",
    "build_key_points_messages",
    "check_ready",
    "encode_image_b64_to_jpeg",
    "evaluate_webjudge_online_mind2web",
    "extract_prediction",
    "load_tasks",
    "make_env",
    "parse_image_judge_reply",
    "parse_key_points",
    "parse_om2w_action",
    "website_group",
]
