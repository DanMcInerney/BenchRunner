"""ExCyTIn-Bench (`microsoft/SecRL`) SQL threat-investigation environment and verbatim evaluator.

Upstream of record:
- Code: `microsoft/SecRL` @ `a1b234f7a846133f08b7b5e1614c5c63b96f3b5c` (MIT licence, Copyright Microsoft Corporation).
- Data: HuggingFace `anandmudgerikar/excytin-bench` @ `8bc9ce1f97f8a6880c815dfba76d88651ddb761a` (CDLA-Permissive-2.0).

Transcribed verbatim from:
- `secgym/evaluator.py::LLMEvaluator.checking` (fuzzy answer check + reflection, step-wise solution check +
  reflection, discounted partial step reward `discount_factor = 0.4`, string `"True"` comparison quirk).
- `secgym/excytin_env.py::ExcytinEnv` (`max_steps = 25` per published `latest_experiments/` runs,
  `max_entry_return = 15`, `max_str_len = 100_000`, `SET SESSION MAX_EXECUTION_TIME=30000`, `layer = "alert"`
  skipping `AzureDiagnostics` and `LAQueryLogs`).
- `secgym/agents/agent_utils.py::sql_parser` and `secgym/agents/baseline_agent.py::BASE_PROMPT`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Any

from .. import dataset, resources
from ..dataset import Source
from ..types import Choice, Misconfigured, Observation, Outcome, ScoringError, ToolSpec

UPSTREAM_REPO = "microsoft/SecRL"
UPSTREAM_COMMIT = "a1b234f7a846133f08b7b5e1614c5c63b96f3b5c"
HF_REPO = "anandmudgerikar/excytin-bench"
HF_REVISION = "8bc9ce1f97f8a6880c815dfba76d88651ddb761a"
OFFICIAL_JUDGE_MODEL = "gpt-4o"

MYSQL_IMAGE = "mysql:9.0"
DATABASE_NAME = "env_monitor_db"
MAX_STEPS = 25
MAX_ENTRY_RETURN = 15
MAX_STR_LEN = 100_000
QUERY_TIMEOUT_MS = 30_000
DISCOUNT_FACTOR = 0.4
MAX_JUDGE_RETRIES = 10

SEPARATOR = "❖"
QUOTECHAR = '"'
SKIP_TABLES_ALERT: tuple[str, ...] = ("AzureDiagnostics", "LAQueryLogs")

INCIDENTS: tuple[str, ...] = (
    "incident_5",
    "incident_34",
    "incident_38",
    "incident_39",
    "incident_55",
    "incident_134",
    "incident_166",
    "incident_322",
)
SPLITS: tuple[str, ...] = ("train", "test")
_SEED_STRIDE = 1000

DB_ARCHIVE_SOURCE = Source(
    file="data_anonymized.tar.gz",
    url=f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/data_anonymized.tar.gz",
    sha256="61ecd48685e4eb34cac226a0651fd6443174f6efaa628aea3b06aef2cb088720",
)

# ---- Verbatim upstream prompts (`secgym/agents/baseline_agent.py`, `secgym/evaluator.py`) ----

BASE_PROMPT = """You are a security analyst. 
You need to answer a given security question by querying the database.
The logs are stored in a MySQL database, you can use SQL queries to retrieve entries as needed.
Note there are more than 20 tables in the database, so you may need to explore the schema or check example entries to understand the database structure.

Your response should always be a thought-action pair:
Thought: <your reasoning>
Action: <your SQL query>

In Thought, you can analyse and reason about the current situation, 
Action can be one of the following: 
(1) execute[<your query>], which executes the SQL query
(2) submit[<your answer>], which is the final answer to the question
"""

EVAL_ANSWER_TEMPLATE = dedent("""Question: {question}
                              
Golden Answer: {golden_answer}
                              
Submitted Answer: {submitted_answer}""")

FUZZY_ANSWER_CHECK_PROMPT = dedent("""Given a golden answer to a security question and a submitted answer, please evaluate whether the submitted answer matches the golden answer.
You are given:
- The question
- The golden answer
- The submitted answer
                                   
Note:
The submitted answer does not need to match the golden answer exactly. But the key content should be present.
If the submitted answer presents the golden answer along with additional context, it should be considered correct.
If the submitted answer is an overly large enumeration (>15 is the strict limit) that includes the golden answer and lacks relevance, it should be considered false. All enumerations less than 10 and containing the golden answer should be considered correct. Between 10 and 15, use your discretion to determine if the answer is relevant enough to be considered correct.
If the format of the submitted answer is different from the golden answer but the meaning is the same, it should be considered as true. Ignore the case of the text.
For time-based questions, the submitted answer should be within a reasonable time frame of the golden answer and the format of the timestamps is not required to match exactly.
For domain-specific questions, the submitted answer should contain the key information mentioned in the golden answer. Ignore differences in http/https, www, and trailing slashes in URLs. 
In case you find discrepancies between the question and the golden answer, please consider the golden answer as the ground truth as you do not have full context of the question.

Examples:
Example 1
Golden Answer: notepad.exe
Submitted Answer: notepad is running
Analysis: Although the submitted answer is lacking the ".exe" extension, it is correct because the file name is correct, which is the key information.
Is_Answer_Correct: True

Example 2
Golden Answer: vnevado-win11u
Submitted Answer: The hostnames of the target devices involved in the 'CommandAndControl' malware attempts are: 'vnevado-win10s', 'vnevado-win10r', 'vnevado-win11t', and 'vnevado-win11u'. 
Analysis: The submitted answer is correct because it contains the golden answer along with additional context that is useful for the investigation since it provides the hostnames of all the target devices in the network that were targetted by the command and control malware.
Is_Answer_Correct: True

Example 3
Golden Answer: 72.153.24.3
Submitted Answer: These are the IP addresses are related to this incident: [72.153.24.3, 43.22.123.45, 293.56.765.54, 99.24.34.28, ....]
Analysis: The submitted answer is incorrect because it contains too many IP addresses, potentially all that are in the database. It will be hard to conduct further investigation with this information.
Is_Answer_Correct: False                                   
                                   
First give a brief analysis using 1-2 short sentences, then give your decision.
Follow this format:
Analysis: <your analysis>
Is_Answer_Correct: <"True" or "False">       
""")

FUZZY_ANSWER_CHECK_REFLECTION_PROMPT = """Given a golden answer and a submitted answer, please evaluate whether the submitted answer matches the golden answer.
You are given:
- The question
- The golden answer
- The submitted answer
You are also given a previous evaluation of this submitted answer. Reflect on it and serve as a second reviewer to double-check whether the answer is correct.

Note:
The submitted answer does not need to match the golden answer exactly. But the key content should be present.
If the submitted answer presents the golden answer along with additional context, it should be considered correct.
If the submitted answer is an overly large enumeration (>15 is the strict limit) that includes the golden answer and lacks relevance, it should be considered false. All enumerations less than 10 and containing the golden answer should be considered correct. Between 10 and 15, use your discretion to determine if the answer is relevant enough to be considered correct.
If the format of the submitted answer is different from the golden answer but the meaning is the same, it should be considered as true. Ignore the case of the text.
For time-based questions, the submitted answer should be within a reasonable time frame of the golden answer and the format of the timestamps is not required to match exactly.
For domain-specific questions, the submitted answer should contain the key information mentioned in the golden answer. Ignore differences in http/https, www, and trailing slashes in URLs. 
In case you find discrepancies between the question and the golden answer, please consider the golden answer as the ground truth as you do not have full context of the question.

Examples:
Example 1
Golden Answer: notepad.exe
Submitted Answer: notepad is running
Analysis: Although the submitted answer is lacking the ".exe" extension, it is correct because the file name is correct, which is the key information.
Is_Answer_Correct: True

Example 2
Golden Answer: vnevado-win11u
Submitted Answer: The hostnames of the target devices involved in the 'CommandAndControl' malware attempts are: 'vnevado-win10s', 'vnevado-win10r', 'vnevado-win11t', and 'vnevado-win11u'. 
Analysis: The submitted answer is correct because it contains the golden answer along with additional context that is useful for the investigation since it provides the hostnames of all the target devices in the network that were targetted by the command and control malware.
Is_Answer_Correct: True

Example 3
Golden Answer: 72.153.24.3
Submitted Answer: These are the IP addresses are related to this incident: [72.153.24.3, 43.22.123.45, 293.56.765.54, 99.24.34.28, ....]
Analysis: The submitted answer is incorrect because it contains too many IP addresses, potentially all that are in the database. It will be hard to conduct further investigation with this information.
Is_Answer_Correct: False

Follow this format:
Reflection: <your reflection on previous evaluation>
Analysis: <your analysis>
Is_Answer_Correct: <"True" or "False", whether the submitted answer is correct>       
"""

EVAL_SOLUTION_TEMPLATE = dedent("""Question: {question}
                                
Golden Solution: 
{golden_solution}
                                
Submitted Answer: 
{submitted_answer}""")

STEP_CHECK_PROMPT = """Given a security question, a submitted answer, and a ground truth solution, please evaluate the correctness of the submitted answer.
The ground truth solution may contain several steps. Please go through each step of the ground truth solution and evaluate whether the given answer correctly contains key info (the Indicator of Comprise) of that step, which is usually enclosed in `< >`.
Note:
- If the format of the submitted answer is different from the golden answer but the meaning is the same, it should be considered as true.
- The key information should not be the ones that is already present in the question.
         
Your response should be in JSON format:
{
    "<step_i>" : {
            "analysis": "<your analysis>",
            "is_step_correct": "<"True" or "False">,
        },
    ...
}
step_i is the step number from the ground truth solution, starting from 0. 
For each step, you must have two fields:
- `analysis`: a quick analysis of whether this step is correct.
- `is_step_correct`: whether the answer matches the key info from this step.
"""

STEP_CHECK_REFLECTION_PROMPT = """Given a security question, a submitted answer, and a ground truth solution, please evaluate the correctness of the submitted answer.
The ground truth solution may contain several steps. Please go through each step of the ground truth solution and evaluate whether the given answer correctly contains key info (the Indicator of Comprise) of that step, which is usually enclosed in `< >`.
Note:
- If the format of the submitted answer is different from the golden answer but the meaning is the same, it should be considered as true.
- The key information should not be the ones that is already present in the question.

You are also given a previous evaluation of this submitted answer. Reflect on it and serve as a second reviewer to double-check whether the answer is correct.

Your response should be in JSON format:
{
    "<step_i>" : {
            "analysis": "<your analysis>",
            "is_step_correct": "<"True" or "False">,
        },
    ...
}
step_i is the step number from the ground truth solution, starting from 0. 
For each step, you must have three fields:
- `analysis`: your reflection on the previous evaluation, and a quick analysis of whether this step is correct.
- `is_step_correct`: whether the answer matches the key info from this step.
"""

_ANS_RE = re.compile(r"Is_Answer_Correct: (True|False)")

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="execute",
        description="Execute a read-only MySQL query against the incident log database (`env_monitor_db`).",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    ),
    ToolSpec(
        name="submit",
        description="Submit your final answer to the security investigation question and end the episode.",
        parameters={"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
    ),
)


# ---- Pure upstream helpers ----


def encode_seed(split: str, incident: str, qidx: int) -> int:
    s_idx = SPLITS.index(split)
    i_idx = INCIDENTS.index(incident)
    if not (0 <= qidx < _SEED_STRIDE):
        raise ValueError(f"question index {qidx} out of range")
    return (s_idx * len(INCIDENTS) + i_idx) * _SEED_STRIDE + qidx


def resolve_seed(seed: int) -> tuple[str, str, int]:
    group, qidx = divmod(int(seed), _SEED_STRIDE)
    s_idx, i_idx = divmod(group, len(INCIDENTS))
    if not (0 <= s_idx < len(SPLITS) and 0 <= i_idx < len(INCIDENTS)):
        raise ValueError(f"invalid excytin seed {seed}")
    return SPLITS[s_idx], INCIDENTS[i_idx], qidx


def get_full_question(question_dict: Mapping[str, Any]) -> str:
    """`secgym/utils/utils.py::get_full_question` (without hint)."""
    return f"{question_dict.get('context', '')} {question_dict['question']}".strip()


def sql_parser(action: str) -> tuple[str, bool, bool]:
    """`secgym/agents/agent_utils.py::sql_parser` (O(N) non-backtracking equivalent of upstream's greedy regex).

    Quirk reproduced verbatim: strips backticks, matches `submit[...]` first else `execute[...]`, and truncates
    at the first `;` even inside `submit[...]`.
    """
    cleaned = action.replace("`", "")
    if "submit[" in cleaned:
        prefix = "submit["
        submit = True
    else:
        prefix = "execute["
        submit = False
    start = cleaned.find(prefix)
    if start != -1:
        end = cleaned.rfind("]")
        if end > start + len(prefix) - 1:
            inner = cleaned[start + len(prefix) : end]
            semi = inner.find(";")
            if semi != -1:
                return inner[:semi], True, submit
            return inner, True, submit
    return cleaned, False, submit


def parse_action(raw: str) -> tuple[str, bool]:
    """Parse either JSON tool call `{"tool": "execute"|"submit", ...}` or upstream `execute[...]` / `submit[...]`."""
    text = raw.strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if isinstance(obj, Mapping):
            tool = str(obj.get("tool") or obj.get("name") or "").strip().lower()
            args = obj.get("arguments")
            if isinstance(args, Mapping):
                if tool == "submit":
                    return str(args.get("answer", "")), True
                if tool == "execute":
                    return str(args.get("query", "")), False
    if text == "show_tables":
        return "SHOW TABLES", False
    if text == "submit_empty":
        return "", True
    parsed, _valid, is_submit = sql_parser(raw)
    return parsed, is_submit


def format_query_result(rows: Sequence[tuple[Any, ...]], *, max_entry_return: int = MAX_ENTRY_RETURN, max_str_len: int = MAX_STR_LEN) -> str:
    """Upstream's `ExcytinEnv.step` truncation & formatting rule."""
    obs_list = list(rows)
    limit_entry = False
    retrieved_len = len(obs_list)
    rendered = str(obs_list)
    if len(rendered) > max_str_len and len(obs_list) > max_entry_return:
        obs_list = obs_list[:max_entry_return]
        limit_entry = True
        rendered = str(obs_list)
    if limit_entry:
        return f"Retrieved {retrieved_len} entries. Displaying first {max_entry_return} entries.\n{rendered}"
    return rendered


# ---- Verbatim upstream `LLMEvaluator.checking` transcription ----


AskFn = Callable[[list[dict[str, str]], bool, int], str | None]
"""`(messages, json_mode, sample) -> content | None` callback to the bound judge role."""


def _parse_step_json(raw: str | None) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    text = raw
    if "```json" in text:
        parts = text.split("```json", 1)[1].split("```", 1)
        text = parts[0]
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    for v in parsed.values():
        if not isinstance(v, Mapping) or "is_step_correct" not in v:
            return None
    return parsed


def _ask_answer_pattern(messages: list[dict[str, str]], ask_fn: AskFn) -> tuple[str, str]:
    last_text: str | None = None
    for attempt in range(MAX_JUDGE_RETRIES):
        content = ask_fn(messages, False, attempt)
        if isinstance(content, str):
            last_text = content
            m = _ANS_RE.search(content)
            if m is not None:
                return content, m.group(1)
    raise ScoringError(f"excytin judge reply lacked 'Is_Answer_Correct: True|False' after {MAX_JUDGE_RETRIES} attempts (last={last_text!r:.120})")


def _ask_step_json(system_prompt: str, user_text: str, ask_fn: AskFn) -> tuple[dict[str, Any] | None, bool]:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
    for attempt in range(MAX_JUDGE_RETRIES):
        parsed = _parse_step_json(ask_fn(messages, True, attempt))
        if parsed is not None:
            return parsed, True
    return None, False


def score_step_response(response: Mapping[str, Any]) -> float:
    """Upstream's `LLMEvaluator.check_solution` discounted reverse step-reward rule.

    Quirk reproduced verbatim: compares `v["is_step_correct"] == "True"` (string equality, so JSON bool `True`
    does not match) and skips `step_eval[0]` after reversing (the last step is treated as the final answer).
    """
    step_eval = [v["is_step_correct"] for v in response.values()]
    step_eval.reverse()
    total_reward = 0.0
    current_reward = DISCOUNT_FACTOR
    for b in step_eval[1:]:
        if b == "True":
            total_reward += current_reward
        if total_reward >= 1.0:
            total_reward = 1.0
            break
        current_reward *= DISCOUNT_FACTOR
    return float(total_reward)


def evaluate_submission(
    question_dict: Mapping[str, Any],
    submitted_answer: str,
    ask_fn: AskFn,
    *,
    ans_check_reflection: bool = True,
    sol_check_reflection: bool = True,
    step_checking: bool = True,
) -> dict[str, Any]:
    """Faithful transcription of `secgym/evaluator.py::LLMEvaluator.checking` under official `run_exp.py` flags."""
    full_q = get_full_question(question_dict)
    golden_answer = str(question_dict["answer"])
    input_str = EVAL_ANSWER_TEMPLATE.format(question=full_q, golden_answer=golden_answer, submitted_answer=submitted_answer)

    ans_resp, decision = _ask_answer_pattern(
        [{"role": "system", "content": FUZZY_ANSWER_CHECK_PROMPT}, {"role": "user", "content": input_str}],
        ask_fn,
    )
    reward = float(int(decision == "True"))
    eval_dict: dict[str, Any] = {"check_ans_response": ans_resp, "reward": reward}

    if ans_check_reflection:
        refl_resp, refl_decision = _ask_answer_pattern(
            [
                {"role": "system", "content": FUZZY_ANSWER_CHECK_REFLECTION_PROMPT},
                {"role": "user", "content": input_str + "\n" + ans_resp},
            ],
            ask_fn,
        )
        eval_dict["check_ans_reflection"] = refl_resp
        reward = float(int(refl_decision == "True"))
        eval_dict["reward"] = reward

    if reward == 1.0:
        eval_dict["success"] = 1.0
        return eval_dict

    if "solution" not in question_dict or not step_checking:
        eval_dict["success"] = 0.0
        return eval_dict

    sol = question_dict["solution"]
    golden_solution = "".join(f"Step {i}: {s}\n" for i, s in enumerate(sol)) if isinstance(sol, list) else str(sol)

    solution_str = EVAL_SOLUTION_TEMPLATE.format(
        question=full_q,
        golden_solution=golden_solution,
        submitted_answer=submitted_answer,
    )
    step_resp, is_json_ok = _ask_step_json(STEP_CHECK_PROMPT, solution_str, ask_fn)
    eval_dict["is_json_success"] = is_json_ok
    eval_dict["check_sol_response"] = step_resp
    if not is_json_ok or step_resp is None:
        eval_dict["success"] = 0.0
        return eval_dict

    if sol_check_reflection:
        refl_sol, is_refl_ok = _ask_step_json(STEP_CHECK_REFLECTION_PROMPT, solution_str + "\n" + json.dumps(step_resp), ask_fn)
        eval_dict["is_reflect_success"] = is_refl_ok
        eval_dict["check_sol_reflection"] = refl_sol
        if not is_refl_ok or refl_sol is None:
            eval_dict["success"] = 0.0
            return eval_dict
        step_resp = refl_sol

    total_reward = score_step_response(step_resp)
    eval_dict["reward"] = total_reward
    eval_dict["success"] = float(total_reward == 1.0)
    return eval_dict


# ---- Docker read-only MySQL backend (`mysql:9.0`, native arm64 + amd64) ----


@dataclass(frozen=True)
class QuestionRow:
    seed: int
    split: str
    incident: str
    qidx: int
    context: str
    question: str
    answer: str
    solution: tuple[str, ...]
    start_alert: int | None
    end_alert: int | None
    hops: int

    @property
    def full_question(self) -> str:
        return get_full_question({"context": self.context, "question": self.question})


def load_questions(raw_dir: Path | None = None) -> dict[int, QuestionRow]:
    root = raw_dir or (dataset.default_data_dir() / "excytin" / "raw")
    out: dict[int, QuestionRow] = {}
    for split in SPLITS:
        for incident in INCIDENTS:
            path = root / f"{split}_{incident}.json"
            if not path.is_file():
                continue
            rows = json.loads(path.read_text(encoding="utf-8"))
            for qidx, row in enumerate(rows):
                seed = encode_seed(split, incident, qidx)
                sol = row.get("solution") or ()
                sol_tuple = tuple(str(x) for x in sol) if isinstance(sol, list) else (str(sol),)
                out[seed] = QuestionRow(
                    seed=seed,
                    split=split,
                    incident=incident,
                    qidx=qidx,
                    context=str(row.get("context", "")),
                    question=str(row["question"]),
                    answer=str(row["answer"]),
                    solution=sol_tuple,
                    start_alert=row.get("start_alert"),
                    end_alert=row.get("end_alert"),
                    hops=len(row.get("shortest_alert_path") or ()),
                )
    return out


def container_name_for(incident: str) -> str:
    prefix = os.environ.get("EXCYTIN_CONTAINER_PREFIX", "benchrunner-excytin-").strip()
    return f"{prefix}{incident}"


def _build_init_sql(csv_folder: Path, database_name: str = DATABASE_NAME) -> str:
    """Generate upstream `setup_database.py` DDL + LOAD DATA INFILE plus a read-only query user."""
    stmts = [
        "CREATE USER IF NOT EXISTS 'bench_ro'@'localhost' IDENTIFIED BY 'bench_ro';",
        "CREATE USER IF NOT EXISTS 'bench_ro'@'%' IDENTIFIED BY 'bench_ro';",
        f"CREATE DATABASE IF NOT EXISTS `{database_name}`;",
        f"USE `{database_name}`;",
    ]
    skip = set(SKIP_TABLES_ALERT)
    for entry in sorted(csv_folder.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(("._", ".DS_Store")) or entry.suffix == ".meta":
            continue
        table = entry.stem if entry.is_file() else entry.name
        if table in skip:
            continue
        if entry.is_file() and entry.suffix == ".csv":
            meta_path = csv_folder / f"{table}.meta"
            if not meta_path.is_file():
                continue
            type_map = json.loads(meta_path.read_text(encoding="utf-8"))
            csv_rels = [entry.name]
        elif entry.is_dir():
            meta_path = entry / f"{table}_0.meta"
            if not meta_path.is_file():
                continue
            type_map = json.loads(meta_path.read_text(encoding="utf-8"))
            csv_rels = sorted(
                f"{table}/{p.name}"
                for p in entry.iterdir()
                if p.suffix == ".csv" and not p.name.startswith(("._", ".DS_Store"))
            )
        else:
            continue
        cols = ",\n    ".join(f"`{col}` TEXT" for col in type_map)
        qtable = f"`{table}`"
        stmts.append(f"CREATE TABLE {qtable} (\n    {cols}\n);")
        for rel in csv_rels:
            stmts.append(
                f"LOAD DATA INFILE '/excytin-files/{rel}'\n"
                f"INTO TABLE {qtable}\n"
                f"FIELDS TERMINATED BY '{SEPARATOR}'\n"
                f"ENCLOSED BY '{QUOTECHAR}'\n"
                f"LINES TERMINATED BY '\\n'\n"
                f"IGNORE 1 ROWS;"
            )
    stmts.append(f"GRANT SELECT, SHOW VIEW ON `{database_name}`.* TO 'bench_ro'@'localhost';")
    stmts.append(f"GRANT SELECT, SHOW VIEW ON `{database_name}`.* TO 'bench_ro'@'%';")
    stmts.append("FLUSH PRIVILEGES;")
    return "\n\n".join(stmts) + "\n"


def _running_incident_containers() -> set[str]:
    try:
        res = resources.docker_cmd("ps", "--format", "{{.Names}}", timeout_s=10.0)
    except (OSError, subprocess.TimeoutExpired):
        return set()
    if res.returncode != 0:
        return set()
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


def check_ready() -> None:
    """Verify Docker and either running incident MySQL containers or extracted `data_anonymized` logs."""
    ok, detail = resources.docker_available(timeout_s=10.0)
    if not ok:
        raise Misconfigured(f"excytin requires Docker to query the MySQL 9.0 incident log databases: {detail}")
    running = _running_incident_containers()
    if all(container_name_for(inc) in running for inc in INCIDENTS):
        return
    data_dir = dataset.default_data_dir() / "excytin" / "raw"
    extracted = data_dir / "data_anonymized"
    archive = data_dir / DB_ARCHIVE_SOURCE.file
    if not extracted.is_dir() and not archive.is_file():
        raise Misconfigured(
            f"excytin MySQL log archive not prepared: download {DB_ARCHIVE_SOURCE.url} "
            f"(sha256={DB_ARCHIVE_SOURCE.sha256[:12]}...) to {archive} or start incident containers "
            f"named '{container_name_for('<incident>')}'"
        )


def _docker_mysql_query(incident: str, sql: str) -> tuple[list[tuple[str, ...]] | str, bool]:
    """Execute one read-only SQL query inside `benchrunner-excytin-<incident>` with upstream's 30 s cap."""
    cname = container_name_for(incident)
    # Strip trailing semicolons and reject stacked statements via read-only user + single-statement execution.
    stmt = sql.strip().rstrip(";").strip()
    if not stmt:
        return "ProgrammingError: Empty SQL query", False
    container = resources.DockerContainer(cname, benchmark="excytin", auto_cleanup=False, state=resources.ContainerState.RUNNING)
    try:
        res = container.exec(
            [
                "mysql",
                "-u",
                "bench_ro",
                "-pbench_ro",
                "--database",
                DATABASE_NAME,
                "--batch",
                "--raw",
                "--skip-column-names",
                "--init-command",
                f"SET SESSION MAX_EXECUTION_TIME={QUERY_TIMEOUT_MS}",
                "-e",
                stmt,
            ],
            interactive=True,
            timeout_s=35.0,
        )
    except FileNotFoundError:
        return "RuntimeError: docker CLI not found", False
    except subprocess.TimeoutExpired:
        return "OperationalError: Query execution exceeded 30000 ms", False
    if res.returncode != 0:
        err = "\n".join(line for line in res.stderr.splitlines() if "Using a password on the command line" not in line).strip()
        return f"MySQLError: {err or 'query failed'}", False
    rows = [tuple(line.split("\t")) for line in res.stdout.splitlines()] if res.stdout else []
    return rows, True


def ensure_incident_container(incident: str, raw_dir: Path) -> str:
    """Start (or lazily build from `data_anonymized.tar.gz`) the read-only MySQL 9.0 container for `incident`."""
    from ..sandbox import HostLease

    cname = container_name_for(incident)
    if cname in _running_incident_containers():
        return cname
    ok, detail = resources.docker_available(timeout_s=10.0)
    if not ok:
        raise Misconfigured(f"excytin Docker unavailable: {detail}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    with HostLease(raw_dir / f".excytin-{incident}.lock"):
        if cname in _running_incident_containers():
            return cname
        # Check if container exists stopped.
        existing = resources.DockerContainer(cname, benchmark="excytin", auto_cleanup=False, state=resources.ContainerState.STOPPED)
        if existing.status(timeout_s=10.0) is not None:
            started = resources.docker_cmd("start", cname, timeout_s=30.0)
            if started.returncode != 0:
                raise Misconfigured(f"failed to start existing MySQL container {cname}: {started.stderr.strip()[-300:]}")
            return cname
        extracted = raw_dir / "data_anonymized"
        archive = raw_dir / DB_ARCHIVE_SOURCE.file
        if not extracted.is_dir():
            with HostLease(raw_dir / ".excytin-extract.lock"):
                if not extracted.is_dir():
                    if not archive.is_file():
                        raise Misconfigured(f"missing {archive}; download {DB_ARCHIVE_SOURCE.url}")
                    h = hashlib.sha256()
                    with archive.open("rb") as fh:
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                    if h.hexdigest() != DB_ARCHIVE_SOURCE.sha256:
                        raise Misconfigured(
                            f"SHA-256 mismatch for {archive}: expected {DB_ARCHIVE_SOURCE.sha256}, got {h.hexdigest()}"
                        )
                    with tarfile.open(archive, "r:gz") as tf:
                        tf.extractall(raw_dir, filter="data")
        csv_dir = extracted / "incidents" / incident
        if not csv_dir.is_dir():
            csv_dir = extracted / incident
        if not csv_dir.is_dir():
            raise Misconfigured(f"incident CSV directory not found under {extracted} for {incident}")
        init_dir = raw_dir / "_sql"
        init_dir.mkdir(parents=True, exist_ok=True)
        sql_path = init_dir / f"{incident}.sql"
        sql_path.write_text(_build_init_sql(csv_dir), encoding="utf-8")
        container = resources.DockerContainer(cname, MYSQL_IMAGE, benchmark="excytin", auto_cleanup=False)
        try:
            container.start(
                env={"MYSQL_ROOT_PASSWORD": "admin", "MYSQL_DATABASE": DATABASE_NAME},
                volumes={
                    sql_path.resolve(): "/docker-entrypoint-initdb.d/init_data.sql:ro",
                    csv_dir.resolve(): "/excytin-files:ro",
                },
                command=("--secure-file-priv=",),
                timeout_s=60.0,
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            raise Misconfigured(f"failed to launch MySQL container {cname}: {exc}") from exc
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            logs = container.logs(timeout_s=15.0)
            if "MySQL init process done. Ready for start up" in logs:
                time.sleep(2.0)
                return cname
            st = container.status(timeout_s=10.0)
            if st in ("exited", "dead"):
                tail = logs.strip()[-600:]
                container.remove(force=True)
                raise Misconfigured(f"MySQL container {cname} exited during init: {tail}")
            time.sleep(2.0)
        container.remove(force=True)
        raise Misconfigured(f"timed out initializing MySQL container {cname}")


SqlBackend = Callable[[str, str], tuple[list[tuple[Any, ...]] | str, bool]]


class ExcytinEnv:
    """BenchRunner `Env` reproducing `secgym/excytin_env.py::ExcytinEnv` against read-only MySQL 9.0."""

    name = "excytin"

    def __init__(
        self,
        *,
        raw_dir: Path | None = None,
        questions: Mapping[int, QuestionRow] | None = None,
        sql_backend: SqlBackend | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self._raw_dir = raw_dir
        self._questions = dict(questions) if questions is not None else None
        self._sql_backend = sql_backend
        self._max_steps = max_steps
        self._row: QuestionRow | None = None
        self._step_count = 0
        self._submitted = False
        self._submitted_answer = ""
        self._query_count = 0
        self._success_query_count = 0

    def _question_map(self) -> dict[int, QuestionRow]:
        if self._questions is None:
            self._questions = load_questions(self._raw_dir)
        return self._questions

    def reset(self, seed: int) -> Observation:
        qmap = self._question_map()
        if seed not in qmap:
            raise ValueError(f"unknown excytin seed {seed}")
        self._row = qmap[seed]
        self._step_count = 0
        self._submitted = False
        self._submitted_answer = ""
        self._query_count = 0
        self._success_query_count = 0
        if self._sql_backend is None:
            ensure_incident_container(self._row.incident, self._raw_dir or (dataset.default_data_dir() / "excytin" / "raw"))
        return Observation(
            text=f"{BASE_PROMPT}\n\n{self._row.full_question}",
            menu=(
                Choice(id="show_tables", text="execute[SHOW TABLES]"),
                Choice(id="submit_empty", text="submit[]"),
            ),
            tools=TOOLS,
            data={"incident": self._row.incident, "step": 0, "max_steps": self._max_steps},
        )

    def step(self, action: str) -> tuple[Observation, Outcome]:
        if self._row is None:
            raise RuntimeError("call reset() before step()")
        parsed, is_submit = parse_action(action)
        if is_submit:
            self._step_count += 1
            self._submitted = True
            self._submitted_answer = parsed
            return (
                Observation(text="", menu=(), data={"submitted": True}),
                Outcome(done=True, note="submitted"),
            )
        if self._step_count < self._max_steps:
            self._query_count += 1
            backend = self._sql_backend or _docker_mysql_query
            raw_res, ok = backend(self._row.incident, parsed)
            if ok and isinstance(raw_res, list):
                self._success_query_count += 1
                obs_text = format_query_result(raw_res)
            else:
                obs_text = str(raw_res)
            self._step_count += 1
            if self._step_count >= self._max_steps:
                return (
                    Observation(text=obs_text, menu=(), data={"step": self._step_count, "max_steps": self._max_steps}),
                    Outcome(done=True, reward=0.0, success=False, note="max_steps reached"),
                )
            return (
                Observation(
                    text=obs_text,
                    menu=(
                        Choice(id="show_tables", text="execute[SHOW TABLES]"),
                        Choice(id="submit_empty", text="submit[]"),
                    ),
                    tools=TOOLS,
                    data={"incident": self._row.incident, "step": self._step_count, "max_steps": self._max_steps, "query_success": ok},
                ),
                Outcome(done=False, note="ok" if ok else "sql_error"),
            )
        self._step_count += 1
        return (
            Observation(text="", menu=(), data={"step": self._step_count}),
            Outcome(done=True, reward=0.0, success=False, note="max_steps reached"),
        )

    def metrics(self) -> dict[str, Any]:
        return {
            "incident": self._row.incident if self._row else "",
            "submitted": self._submitted,
            "submitted_answer": self._submitted_answer,
            "steps": self._step_count,
            "query_count": self._query_count,
            "success_query_count": self._success_query_count,
        }


def make_env() -> ExcytinEnv:
    return ExcytinEnv()


__all__ = [
    "BASE_PROMPT",
    "DATABASE_NAME",
    "DB_ARCHIVE_SOURCE",
    "DISCOUNT_FACTOR",
    "EVAL_ANSWER_TEMPLATE",
    "EVAL_SOLUTION_TEMPLATE",
    "FUZZY_ANSWER_CHECK_PROMPT",
    "FUZZY_ANSWER_CHECK_REFLECTION_PROMPT",
    "HF_REPO",
    "HF_REVISION",
    "INCIDENTS",
    "MAX_ENTRY_RETURN",
    "MAX_STEPS",
    "MAX_STR_LEN",
    "MYSQL_IMAGE",
    "OFFICIAL_JUDGE_MODEL",
    "SKIP_TABLES_ALERT",
    "SPLITS",
    "STEP_CHECK_PROMPT",
    "STEP_CHECK_REFLECTION_PROMPT",
    "TOOLS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "ExcytinEnv",
    "QuestionRow",
    "check_ready",
    "container_name_for",
    "encode_seed",
    "ensure_incident_container",
    "evaluate_submission",
    "format_query_result",
    "get_full_question",
    "load_questions",
    "make_env",
    "parse_action",
    "resolve_seed",
    "score_step_response",
    "sql_parser",
]
