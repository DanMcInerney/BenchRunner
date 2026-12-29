"""WorkBench (`olly-styles/WorkBench`): workplace tool-use episodes graded on the sandbox's final state.

Upstream of record: `olly-styles/WorkBench` @ `49c7dfd00c03d384ec59ea57374f50b766aa5613` (MIT), the
"WorkBench Revisited" (2026) protocol whose numbers the README and `retro/data/model_results.json` publish.
Live state and tool execution use the upstream package. Offline replay and the solver interface are transcribed here with attribution (MIT, Copyright (c) Olly Styles):

- the 27 tools, verbatim (bodies and docstrings): `src/tools/{company_directory,customer_relationship_manager,
  project_management,calendar,email,analytics}.py`, with `_utils.py`, `tool.py` and the thread-local sandbox
  of `state.py` (pandas, as upstream; imported lazily through `scorer_module`);
- the agent loop of the published runs, `src/evals/agent.py::run_agent_structured` with
  `act_without_confirmation=True` and `tool_selection="all"` (every 2026 `_meta.json` records
  `structured_outputs: true, act_without_confirmation: true, tool_selection: "all"`): the system prompt is the
  datetime prefix plus the act-without-confirmation suffix, the user message is the task, the model sees the
  27 tools' OpenAI schemas under sanitised names, one step is one model turn (any number of tool calls), a
  turn without tool calls is the final answer, and the run stops after `max_iterations=20` turns or
  `max_execution_time=600` s with `error = "Agent stopped due to iteration limit or time limit."`;
- `src/evals/inference.py::_run_single_task`: a tool that raises (e.g. an unexpected keyword argument)
  aborts the task with `error = str(exc)` and an EMPTY action list (upstream drops the steps it took);
- the scorer `src/evals/evaluation.py::is_correct` / `has_side_effects` / `is_exact_match` as applied by
  `src/evals/metrics.py::compute_metrics`: both the predicted and the ground-truth action strings are replayed
  in fresh sandboxes, the final states of `calendar_events`, `emails`, `plots_data`, `project_tasks` and
  `crm_data` are compared as unordered rows after lower-casing every field but `status`, `list_name` and
  `board`, a predicted action that fails to parse or dispatch makes the task incorrect, `correct` also needs
  an empty `error`, and `unwanted_side_effects` = the four non-plot tables changed and the replayed state
  does not match (computed before the `error` veto, as upstream does).

The task set is upstream's 690 v2 tasks (six `*_tasks_and_outcomes.csv` files). BenchRunner holds out
seeds 200-569 and 610-689 (template-disjoint from the dev seeds); upstream has no split.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import functools
import hashlib
import inspect
import json
import re
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

from .. import dataset, native
from ..sets._scorer_deps import scorer_module
from ..types import Choice, Env, Misconfigured, Observation, Outcome, ScoringError, ToolSpec

WORKBENCH_COMMIT = "49c7dfd00c03d384ec59ea57374f50b766aa5613"
MAX_ITERATIONS = 20  # agent.py::run_agent_structured(max_iterations=20)
MAX_EXECUTION_TIME_S = 600.0  # agent.py::run_agent_structured(max_execution_time=600)
MAX_TICKS = MAX_ITERATIONS
AGENT_STOPPED_MESSAGE = "Agent stopped due to iteration limit or time limit."
# inference.py::generate_results datetime_prefix rendered from HARDCODED_CURRENT_TIME = 2023-11-30T00:00:00.
DATETIME_PREFIX = (
    "Today's date is Thursday, 2023-11-30 and the current time is 00:00:00. "
    "Remember the current date and time when completing tasks. "
    "Meetings must not start before 9am or end after 6pm."
)
ACT_WITHOUT_CONFIRMATION_SUFFIX = (
    " Do not ask for confirmation before executing actions."
    " Execute actions immediately and continue until the task is fully complete."
    " Do not stop after a search or lookup step."
)
SYSTEM_PROMPT = DATETIME_PREFIX + " " + ACT_WITHOUT_CONFIRMATION_SUFFIX.strip()

# Domain order of the 570 operational tasks behind case ids wb-000..wb-569 (kept stable); analytics follows.
OPERATIONAL_DOMAINS: tuple[str, ...] = (
    "customer_relationship_manager",
    "project_management",
    "calendar",
    "email",
    "multi_domain",
)
ALL_DOMAINS: tuple[str, ...] = (*OPERATIONAL_DOMAINS, "analytics")

REQUIRED_RAW_FILES: tuple[str, ...] = (
    "email_addresses.csv",
    "analytics_data.csv",
    "calendar_events.csv",
    "customer_relationship_manager_data.csv",
    "emails.csv",
    "project_tasks.csv",
    *(f"{d}_tasks_and_outcomes.csv" for d in ALL_DOMAINS),
)


def default_raw_dir() -> Path:
    """Default location of ingested `workbench` raw CSV files."""
    return dataset.default_data_dir() / "workbench" / "raw"


def check_ready(raw_dir: Path | None = None) -> None:
    """Raise `Misconfigured` unless pandas (upstream's sandbox library) and all pinned raw CSVs are present."""
    base = (raw_dir or default_raw_dir()).expanduser()
    missing = [fn for fn in REQUIRED_RAW_FILES if not (base / fn).is_file()]
    if missing:
        raise Misconfigured(
            f"workbench data not ingested (missing {', '.join(missing)} in {base}); run: benchrunner ingest workbench --fetch"
        )
    scorer_module("pandas", benchmark="workbench")
    if raw_dir is None:
        native.ready("workbench")()


class _LazyPandas:
    """`pd.<name>` resolved on first use so importing the registry never needs pandas."""

    _module: Any = None

    def __getattr__(self, name: str) -> Any:
        if _LazyPandas._module is None:
            _LazyPandas._module = scorer_module("pandas", benchmark="workbench")
        if name == "concat" and int(str(_LazyPandas._module.__version__).split(".", 1)[0]) < 3:
            return _concat_like_pandas3
        return getattr(_LazyPandas._module, name)


def _concat_like_pandas3(objs: Sequence[Any], **kwargs: Any) -> Any:
    """`pd.concat` as pandas 3 types columns: empty or all-NA inputs take part in the common dtype.

    pandas 2.3 leaves them out, so a CRM row added with `None` fields (or the first plot) keeps a `str`
    column where pandas 3 makes it `object`, which `DataFrame.equals` then tells apart. Every upstream call
    concatenates frames with the same columns and `ignore_index=True`.
    """
    real = _LazyPandas._module.concat
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = real(objs, **kwargs)
    for col in out.columns:
        if len({o[col].dtype for o in objs if col in o.columns}) > 1 and out[col].dtype != object:
            out[col] = real([o[col].astype(object) for o in objs], ignore_index=True).set_axis(out.index)
    return out


pd: Any = _LazyPandas()


_PANDAS_LOCK = threading.RLock()


@contextlib.contextmanager
def _upstream_pandas() -> Iterator[None]:
    """Run sandbox code with pandas 3 string semantics, which upstream's lock file pins (pandas 3.0.3).

    pandas 3 reads `dtype=str` columns as the `str` dtype: `str.contains` maps missing values to False and
    a column that once held a non-string (a sent email's timestamp, a `None` CRM field) stays `object`, so
    `DataFrame.equals` tells "sent then deleted" from "never sent". pandas 2.3 gives the same behaviour under
    `future.infer_string`; the option is process-global, so every sandbox operation holds one lock.
    """
    with _PANDAS_LOCK:
        if int(str(pd.__version__).split(".", 1)[0]) >= 3:
            yield
        else:
            with pd.option_context("future.infer_string", True):
                yield


def _hardcoded_current_time() -> Any:
    # src/data_generation/data_generation_utils.py::HARDCODED_CURRENT_TIME
    return pd.to_datetime("2023-11-30T00:00:00")


# ---- upstream src/tools/state.py (per-sandbox state; one pristine snapshot per raw directory) ----

_CSV_FILES = {
    "calendar_events": "calendar_events.csv",
    "emails": "emails.csv",
    "analytics_data": "analytics_data.csv",
    "project_tasks": "project_tasks.csv",
    "crm_data": "customer_relationship_manager_data.csv",
    "directory_emails": "email_addresses.csv",
}


@dataclass
class ToolState:
    calendar_events: Any
    emails: Any
    analytics_data: Any
    plots_data: Any
    project_tasks: Any
    crm_data: Any
    directory_emails: Any

    @classmethod
    def from_csv_files(cls, raw_dir: Path) -> ToolState:
        def _load_csv(name: str) -> Any:
            return pd.read_csv(raw_dir / _CSV_FILES[name], dtype=str)

        analytics = _load_csv("analytics_data")
        analytics["user_engaged"] = analytics["user_engaged"] == "True"
        return cls(
            calendar_events=_load_csv("calendar_events"),
            emails=_load_csv("emails"),
            analytics_data=analytics,
            plots_data=pd.DataFrame(columns=pd.Index(["file_path"])),
            project_tasks=_load_csv("project_tasks"),
            crm_data=_load_csv("crm_data"),
            directory_emails=pd.read_csv(raw_dir / _CSV_FILES["directory_emails"], header=None, names=["email_address"]),
        )

    def copy(self) -> ToolState:
        return ToolState(**{f.name: getattr(self, f.name).copy() for f in fields(self)})


@functools.lru_cache(maxsize=4)
def _pristine_cached(raw_dir: Path) -> ToolState:
    return ToolState.from_csv_files(raw_dir)


def pristine_state(raw_dir: Path) -> ToolState:
    """The CSV-backed sandbox, loaded once per process and raw directory (copy before mutating)."""
    with _upstream_pandas():  # the one sandbox lock also guards the cache (a second lock could invert order)
        return _pristine_cached(raw_dir.expanduser().resolve())


_local = threading.local()


def get_state() -> ToolState:
    state = getattr(_local, "tool_state", None)
    if state is None:
        raise RuntimeError("WorkBench tool called outside a sandbox")
    return state


@contextlib.contextmanager
def _sandbox(state: ToolState) -> Iterator[ToolState]:
    """Bind `state` as this thread's current sandbox (upstream's thread-local `get_state()`)."""
    previous = getattr(_local, "tool_state", None)
    _local.tool_state = state
    try:
        yield state
    finally:
        _local.tool_state = previous


# ---- upstream src/tools/tool.py ----

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def _type_to_json_schema_type(tp: Any) -> str:
    return _TYPE_MAP.get(tp, "string")


def _title_case(name: str) -> str:
    return " ".join(word.capitalize() for word in name.split("_"))


def _build_args_schema(func: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(func)
    hints = get_type_hints(func)
    schema: dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        tp = hints.get(param_name, str)
        entry: dict[str, Any] = {"title": _title_case(param_name), "type": _type_to_json_schema_type(tp)}
        if param.default is not inspect.Parameter.empty:
            entry["default"] = param.default
        schema[param_name] = entry
    return schema


@dataclass
class Tool:
    name: str
    func: Callable[..., Any]
    description: str
    args_schema: dict[str, Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(*args, **kwargs)


def tool(name: str) -> Callable[..., Tool]:
    def decorator(func: Callable[..., Any]) -> Tool:
        return Tool(name=name, func=func, description=func.__doc__ or "", args_schema=_build_args_schema(func))

    return decorator


def _args_schema_to_json_schema(args_schema: dict[str, Any]) -> dict[str, Any]:
    """Convert internal args_schema to a JSON Schema ``properties`` + ``required`` block."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, entry in args_schema.items():
        prop: dict[str, Any] = {"type": entry["type"], "description": entry.get("title", param_name)}
        properties[param_name] = prop
        if "default" not in entry:
            required.append(param_name)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


# ---- upstream src/tools/_utils.py ----

DEFAULT_SEARCH_RESULT_LIMIT = 5


def normalize_email(email: str) -> str:
    return email.lower()


def validate_email(email: str) -> bool:
    return "@" in email and "." in email


def filter_by_date_range(df: Any, date_col: str, time_min: str | None, time_max: str | None) -> Any:
    data = df[df[date_col] >= time_min].copy() if time_min else df.copy()
    if time_max:
        data = data[data[date_col] <= time_max]
    return data


def get_record_field(df: Any, id_col: str, record_id: str | None, field: str | None, record_name: str) -> str:
    if not record_id:
        return f"{record_name} ID not provided."
    if not field:
        return "Field not provided."
    record = df[df[id_col] == record_id].to_dict(orient="records")
    if not record:
        return f"{record_name} not found."
    if field in record[0]:
        return json.dumps({field: record[0][field]})
    return "Field not found."


def generate_next_id(df: Any, id_col: str) -> str:
    if df.empty:
        return "0".zfill(8)
    return str(int(df[id_col].max()) + 1).zfill(8)


def delete_record(df: Any, id_col: str, record_id: str | None, record_name: str) -> tuple[Any, str]:
    if not record_id:
        return df, f"{record_name} ID not provided."
    if record_id in df[id_col].values:
        return df[df[id_col] != record_id], f"{record_name} deleted successfully."
    return df, f"{record_name} not found."


# ---- upstream src/tools/company_directory.py

@tool("company_directory.find_email_address")
def find_email_address(name: str = "") -> str:
    """
    Finds the email address of an employee by their name.

    Parameters
    ----------
    name : str, optional
        Name of the person.

    Returns
    -------
    email_address : list[str]
        Email addresses of the person.

    Examples
    --------
    >>> directory.find_email_address("John")
    ["john.smith@example.com"]
    """
    state = get_state()
    if not name:
        return "Name not provided."
    results = state.directory_emails[state.directory_emails["email_address"].str.contains(name.lower(), regex=False)][
        "email_address"
    ].values.tolist()
    return json.dumps(results) if results else "No employee found with that name."


# ---- upstream src/tools/customer_relationship_manager.py

VALID_STATUSES = ["Qualified", "Won", "Lost", "Lead", "Proposal"]
VALID_PRODUCT_INTERESTS = ["Software", "Hardware", "Services", "Consulting", "Training"]


@tool("customer_relationship_manager.search_customers")
def search_customers(
    customer_name: str | None = None,
    customer_email: str | None = None,
    product_interest: str | None = None,
    status: str | None = None,
    assigned_to_email: str | None = None,
    last_contact_date_min: str | None = None,
    last_contact_date_max: str | None = None,
    follow_up_by_min: str | None = None,
    follow_up_by_max: str | None = None,
) -> str:
    """
    Searches for customers based on the given parameters.

    Parameters
    ----------
    customer_name : str, optional
        Name of the customer.
    customer_email : str, optional
        Email address of the customer.
    product_interest : str, optional
        Product interest of the customer. One of: "Software", "Hardware", "Services", "Consulting", "Training".
    status : str, optional
        Current status of the customer. One of: "Qualified", "Won", "Lost", "Lead", "Proposal".
    assigned_to_email : str, optional
        Email address of the person assigned to the customer.
    last_contact_date_min : str, optional
        Minimum last contact date. Format: "YYYY-MM-DD"
    last_contact_date_max : str, optional
        Maximum last contact date. Format: "YYYY-MM-DD"
    follow_up_by_min : str, optional
        Minimum follow up date. Format: "YYYY-MM-DD"
    follow_up_by_max : str, optional
        Maximum follow up date. Format: "YYYY-MM-DD"

    Returns
    -------
    customers : list
        List of customers matching the given parameters. Returns at most 5 customers.

    Examples
    --------
    >>> crm.search_customers(customer_name="John")
    {{"customer_id": "00000001", "assigned_to_email": "sam@example.com", "customer_name": "John Smith",
    "customer_email": "john.smith@example.com", "customer_phone": "123-456-7890", "last_contact_date": "2023-01-01",
    "product_interest": "Software", "status": "Qualified", "follow_up_by": "2023-01-15", "notes": "Had a call on 2023-01-01. "}}
    """
    state = get_state()
    customers = state.crm_data.copy()
    if not any(
        (
            customer_name,
            customer_email,
            product_interest,
            status,
            assigned_to_email,
            last_contact_date_min,
            last_contact_date_max,
            follow_up_by_min,
            follow_up_by_max,
        )
    ):
        return "No search parameters provided. Please provide at least one parameter."

    if customer_name:
        customers = customers[customers["customer_name"].str.contains(customer_name, case=False, regex=False)]
    if customer_email:
        customers = customers[customers["customer_email"].str.contains(customer_email, case=False, regex=False)]
    if product_interest:
        customers = customers[customers["product_interest"].str.contains(product_interest, case=False, regex=False)]
    if status:
        customers = customers[customers["status"].str.contains(status, case=False, regex=False)]
    if assigned_to_email:
        customers = customers[customers["assigned_to_email"].str.contains(assigned_to_email, case=False, regex=False)]
    if last_contact_date_min:
        customers = customers[customers["last_contact_date"] >= last_contact_date_min]
    if last_contact_date_max:
        customers = customers[customers["last_contact_date"] <= last_contact_date_max]
    if follow_up_by_min:
        customers = customers[customers["follow_up_by"] >= follow_up_by_min]
    if follow_up_by_max:
        customers = customers[customers["follow_up_by"] <= follow_up_by_max]
    results = customers.to_dict(orient="records")
    return json.dumps(results[:DEFAULT_SEARCH_RESULT_LIMIT])


@tool("customer_relationship_manager.update_customer")
def update_customer(customer_id: str | None = None, field: str | None = None, new_value: str | None = None) -> str:
    """
    Updates a customer record by ID.

    Parameters
    ----------
    customer_id : str
        ID of the customer.
    field : str
        Field to update. Available fields are: "customer_name", "assigned_to_email", "customer_email", "customer_phone", "last_contact_date", "product_interest", "status", "notes", "follow_up_by"
    new_value : str
        New value for the field. When field is "status", one of: "Qualified", "Won", "Lost", "Lead", "Proposal". When field is "product_interest", one of: "Software", "Hardware", "Services", "Consulting", "Training".

    Returns
    -------
    message : str
        Message indicating the status of the update.

    Examples
    --------
    >>> crm.update_customer("00000001", "status", "Won")
    "Customer updated successfully."
    """
    state = get_state()

    if not customer_id or not field or not new_value:
        return "Customer ID, field, or new value not provided."

    if field == "status" and new_value not in VALID_STATUSES:
        return f"Status not valid. Please choose from: {', '.join(repr(v) for v in VALID_STATUSES)}"

    if field == "product_interest" and new_value not in VALID_PRODUCT_INTERESTS:
        return f"Product interest not valid. Please choose from: {', '.join(repr(v) for v in VALID_PRODUCT_INTERESTS)}"

    if field in ("customer_email", "assigned_to_email"):
        new_value = normalize_email(new_value)

    if customer_id not in state.crm_data["customer_id"].values:
        return "Customer not found."
    if field not in state.crm_data.columns:
        return "Field not valid. Please choose from: 'customer_name', 'assigned_to_email', 'customer_email', 'customer_phone', 'last_contact_date', 'product_interest', 'status', 'notes', 'follow_up_by'"
    state.crm_data.loc[state.crm_data["customer_id"] == customer_id, field] = new_value
    return "Customer updated successfully."


@tool("customer_relationship_manager.add_customer")
def add_customer(
    customer_name: str | None = None,
    assigned_to_email: str | None = None,
    status: str | None = None,
    customer_email: str | None = None,
    customer_phone: str | None = None,
    last_contact_date: str | None = None,
    product_interest: str | None = None,
    notes: str = "",
    follow_up_by: str | None = None,
) -> str:
    """
    Adds a new customer record.

    Parameters
    ----------
    customer_name : str
        Name of the customer.
    assigned_to_email : str
        Email address of the person assigned to the customer.
    status : str
        Current status of the customer. One of: "Qualified", "Won", "Lost", "Lead", "Proposal"
    customer_email : str, optional
        Email address of the customer.
    customer_phone : str, optional
        Phone number of the customer.
    last_contact_date : str, optional
        The last date the customer was contacted. Format: "YYYY-MM-DD"
    product_interest : str, optional
        Product interest of the customer. One of: "Software", "Hardware", "Services", "Consulting", "Training"
    notes : str, optional, optional
        Notes about the customer.
    follow_up_by : str, optional
        Date for the next follow up. Format: "YYYY-MM-DD"

    Returns
    -------
    customer_id : str
        ID of the new customer.

    Examples
    --------
    >>> crm.add_customer("Sam Smith", "sam@example.com", "Lead", "sam.smith@example.com", "123-456-7890", "2023-01-01", "Software")
    "00000201"
    """
    state = get_state()
    if not all((customer_name, assigned_to_email, status)):
        return "Please provide all required fields: customer_name, assigned_to_email, status."

    assert assigned_to_email is not None
    assigned_to_email = normalize_email(assigned_to_email)
    if customer_email:
        customer_email = normalize_email(customer_email)

    new_id = generate_next_id(state.crm_data, "customer_id")
    new_customer = pd.DataFrame(
        {
            "customer_id": [new_id],
            "customer_name": [customer_name],
            "customer_email": [customer_email],
            "customer_phone": [customer_phone],
            "last_contact_date": [last_contact_date],
            "product_interest": [product_interest],
            "status": [status],
            "assigned_to_email": [assigned_to_email],
            "notes": [notes],
            "follow_up_by": [follow_up_by],
        }
    )
    state.crm_data = pd.concat([state.crm_data, new_customer], ignore_index=True)
    return new_id


@tool("customer_relationship_manager.delete_customer")
def delete_customer(customer_id: str | None = None) -> str:
    """
    Deletes a customer record by ID.

    Parameters
    ----------
    customer_id : str
        ID of the customer.

    Returns
    -------
    message : str
        Message indicating the status of the deletion.

    Examples
    --------
    >>> crm.delete_customer("00000001")
    "Customer deleted successfully."
    """
    state = get_state()
    state.crm_data, message = delete_record(state.crm_data, "customer_id", customer_id, "Customer")
    return message


# ---- upstream src/tools/project_management.py

VALID_LISTS = ["Backlog", "In Progress", "In Review", "Completed"]
VALID_BOARDS = ["Back end", "Front end", "Design"]
SEARCH_TASKS_RESULT_LIMIT = 200


@tool("project_management.get_task_information_by_id")
def get_task_information_by_id(task_id: str | None = None, field: str | None = None) -> str:
    """
    Returns the task infomration for a given ID.

    Parameters
    ----------
    task_id : str, optional
        8-digit ID of the task.
    field : str, optional
        Field to return. Available fields are: "task_id", "task_name", "assigned_to_email", "list_name", "due_date", "board"

    Returns
    -------
    task : dict
        Task information for the given ID and field.

    Examples
    --------
    >>> project_management.get_task_information_by_id("00000000", "task_name")
    {{"task_name": "Refactor code"}}
    """
    return get_record_field(get_state().project_tasks, "task_id", task_id, field, "Task")


@tool("project_management.search_tasks")
def search_tasks(
    task_name: str | None = None,
    assigned_to_email: str | None = None,
    list_name: str | None = None,
    due_date: str | None = None,
    board: str | None = None,
) -> str:
    """
    Searches for tasks based on the given parameters.

    Parameters
    ----------
    task_name : str, optional
        Name of the task.
    assigned_to_email : str, optional
        Email address of the person assigned to the task.
    list_name : str, optional
        Name of the list the task belongs to. One of: "Backlog", "In Progress", "In Review", "Completed".
    due_date : str, optional
        Due date of the task in "YYYY-MM-DD" format.
    board : str, optional
        Name of the board the task belongs to. One of: "Back end", "Front end", "Design".

    Returns
    -------
    tasks : list
        List of tasks matching the given parameters. Returns at most 200 tasks.

    Examples
    --------
    >>> project_management.search_tasks("Refactor code", "tishtrya@example.com" "In progress", "2023-06-01", "Front end")
    {{"task_id": "00000000", "task_name": "Refactor code", "assigned_to_email": "tishtrya@example.com", "list_name": "In Progress", "due_date": "2023-06-01", "board": "Front End"}}
    """
    if not any((task_name, assigned_to_email, list_name, due_date, board)):
        return "No search parameters provided."
    tasks = get_state().project_tasks.copy()
    if task_name:
        tasks = tasks[tasks["task_name"].str.contains(task_name, regex=False)]
    if assigned_to_email:
        tasks = tasks[tasks["assigned_to_email"].str.contains(assigned_to_email, regex=False)]
    if list_name:
        tasks = tasks[tasks["list_name"].str.contains(list_name, regex=False)]
    if due_date:
        tasks = tasks[tasks["due_date"].str.contains(due_date, regex=False)]
    if board:
        tasks = tasks[tasks["board"].str.contains(board, regex=False)]
    results = tasks.to_dict(orient="records")
    return json.dumps(results[:SEARCH_TASKS_RESULT_LIMIT])


@tool("project_management.create_task")
def create_task(
    task_name: str | None = None,
    assigned_to_email: str | None = None,
    list_name: str | None = None,
    due_date: str | None = None,
    board: str | None = None,
) -> str:
    """
    Creates a new task.

    Parameters
    ----------
    task_name : str
        Name of the task.
    assigned_to_email : str
        Email address of the person assigned to the task.
    list_name : str
        Name of the list the task belongs to. One of: "Backlog", "In Progress", "In Review", "Completed".
    due_date : str
        Due date of the task in "YYYY-MM-DD" format.
    board : str
        Name of the board the task belongs to. One of: "Back end", "Front end", "Design".

    Returns
    -------
    task_id : str
        8-digit ID of the new task.

    Examples
    --------
    >>> project_management.create_task("Integrate API service with frontend", "sam@example.com", "In progress", "2023-06-01", "Front end")
    "00000001"
    """
    state = get_state()

    if not all((task_name, assigned_to_email, list_name, due_date, board)):
        return "Missing task details."

    assert assigned_to_email is not None
    assigned_to_email = normalize_email(assigned_to_email)
    if assigned_to_email not in state.project_tasks["assigned_to_email"].str.lower().values:
        return "Assignee email not valid. Please choose from the list of team members."
    if list_name not in VALID_LISTS:
        return f"List not valid. Please choose from: {', '.join(repr(v) for v in VALID_LISTS)}."
    if board not in VALID_BOARDS:
        return f"Board not valid. Please choose from: {', '.join(repr(v) for v in VALID_BOARDS)}."

    task_id = generate_next_id(state.project_tasks, "task_id")
    new_task = pd.DataFrame(
        {
            "task_id": [task_id],
            "task_name": [task_name],
            "assigned_to_email": [assigned_to_email],
            "list_name": [list_name],
            "due_date": [due_date],
            "board": [board],
        }
    )
    state.project_tasks = pd.concat([state.project_tasks, new_task], ignore_index=True)
    return task_id


@tool("project_management.delete_task")
def delete_task(task_id: str | None = None) -> str:
    """
    Deletes a task by ID.

    Parameters
    ----------
    task_id : str
        8-digit ID of the task.

    Returns
    -------
    message : str
        Message indicating the status of the deletion.

    Examples
    --------
    >>> project_management.delete_task("00000000")
    "Task deleted successfully."
    """
    state = get_state()
    state.project_tasks, message = delete_record(state.project_tasks, "task_id", task_id, "Task")
    return message


@tool("project_management.update_task")
def update_task(task_id: str | None = None, field: str | None = None, new_value: str | None = None) -> str:
    """
    Updates a task by ID.

    Parameters
    ----------
    task_id : str
        8-digit ID of the task.
    field : str
        Field to update. Available fields are: "task_name", "assigned_to_email", "list_name", "due_date", "board"
    new_value : str
        New value for the field. When field is "list_name", one of: "Backlog", "In Progress", "In Review", "Completed". When field is "board", one of: "Back end", "Front end", "Design".

    Returns
    -------
    message : str
        Message indicating the status of the update.

    Examples
    --------
    >>> project_management.update_task("00000000", "task_name", "New Task Name")
    "Task updated successfully."
    """
    state = get_state()

    if not task_id or not field or not new_value:
        return "Task ID, field, or new value not provided."

    if field == "assigned_to_email":
        new_value = normalize_email(new_value)

    if field == "board" and new_value not in VALID_BOARDS:
        return f"Board not valid. Please choose from: {', '.join(repr(v) for v in VALID_BOARDS)}."
    if field == "list_name" and new_value not in VALID_LISTS:
        return f"List not valid. Please choose from: {', '.join(repr(v) for v in VALID_LISTS)}."
    if field == "assigned_to_email" and new_value not in state.project_tasks["assigned_to_email"].str.lower().values:
        return "Assignee email not valid. Please choose from the list of team members."

    if task_id not in state.project_tasks["task_id"].values:
        return "Task not found."
    if field not in state.project_tasks.columns:
        return "Field not valid."
    state.project_tasks.loc[state.project_tasks["task_id"] == task_id, field] = new_value
    return "Task updated successfully."


# ---- upstream src/tools/calendar.py

@tool("calendar.get_event_information_by_id")
def get_event_information_by_id(event_id: str | None = None, field: str | None = None) -> str:
    """
    Returns the event for a given ID.

    Parameters
    ----------
    event_id : str, optional
        8-digit ID of the event.
    field : str, optional
        Field to return. Available fields are: "event_id", "event_name", "participant_email", "event_start", "duration"

    Returns
    -------
    event : dict
        Event information for the given ID and field.


    Examples
    --------
    >>> calendar.get_event_information_by_id("00000000", "event_name")
    {{"event_name": "Meeting with Sam"}}

    >>> calendar.get_event_information_by_id("00000000", "event_start")
    {{"event_start": "2021-06-01 13:00:00"}}

    >>> calendar.get_event_information_by_id("00000000", "duration")
    {{"duration": "60"}}

    """
    return get_record_field(get_state().calendar_events, "event_id", event_id, field, "Event")


@tool("calendar.search_events")
def search_events(query: str = "", time_min: str | None = None, time_max: str | None = None) -> str:
    """
    Returns the events for a given query.

    Parameters
    ----------
    query: str, optional
        Query to search for. Terms will be matched in the event_name and participant_email fields.
    time_min: str, optional
        Lower bound (inclusive) for an event's end time to filter by. Format: "YYYY-MM-DD HH:MM:SS"
    time_max: str, optional
        Upper bound (inclusive) for an event's start time to filter by. Format: "YYYY-MM-DD HH:MM:SS

    Returns
    -------
    events : list
        List of events matching the query. Returns at most 5 events.

    Examples
    --------
    >>> calendar.search_events("Sam")
    [{{"event_id": "00000000", "event_name": "Meeting with Sam", "participant_email: "sam@example.com", "event_start": "2021-06-01 13:00:00", "duration": "60"}},
    {{"event_id": "00000001", "event_name": "Lunch with Sam", "participant_email": "sam@example.com", "event_start": "2021-06-01 13:00:00", "duration": "30}}"
    ]
    """
    state = get_state()
    events = state.calendar_events[
        (state.calendar_events["event_name"].str.contains(query, case=False, regex=False))
        | (state.calendar_events["participant_email"].str.contains(query, case=False, regex=False))
    ].to_dict(orient="records")
    if time_min:
        events = [
            event
            for event in events
            if pd.Timestamp(event["event_start"]) + pd.Timedelta(minutes=int(event["duration"]))
            >= pd.Timestamp(time_min)
        ]
    if time_max:
        events = [event for event in events if pd.Timestamp(event["event_start"]) <= pd.Timestamp(time_max)]
    return json.dumps(events[:DEFAULT_SEARCH_RESULT_LIMIT])


@tool("calendar.create_event")
def create_event(
    event_name: str | None = None,
    participant_email: str | None = None,
    event_start: str | None = None,
    duration: str | None = None,
) -> str:
    """
    Creates a new event.

    Parameters
    ----------
    event_name: str, optional
        Name of the event.
    participant_email: str, optional
        Email of the participant.
    event_start: str, optional
        Start time of the event. Format: "YYYY-MM-DD HH:MM:SS"
    duration: str, optional
        Duration of the event in minutes.

    Returns
    -------
    event_id : str
        ID of the newly created event.

    Examples
    --------
    >>> calendar.create_event("Meeting with Sam", "sam@example.com", "2021-06-01 13:00:00", "60")
    "00000000"
    """
    state = get_state()

    if not event_name:
        return "Event name not provided."
    if not participant_email:
        return "Participant email not provided."
    if not event_start:
        return "Event start not provided."
    if not duration:
        return "Event duration not provided."

    participant_email = normalize_email(participant_email)

    event_id = generate_next_id(state.calendar_events, "event_id")
    new_event = pd.DataFrame(
        {
            "event_id": [event_id],
            "event_name": [event_name],
            "participant_email": [participant_email],
            "event_start": [event_start],
            "duration": [duration],
        }
    )
    state.calendar_events = pd.concat([state.calendar_events, new_event], ignore_index=True)
    return event_id


@tool("calendar.delete_event")
def delete_event(event_id: str | None = None) -> str:
    """
    Deletes an event.

    Parameters
    ----------
    event_id: str, optional
        8-digit ID of the event.

    Returns
    -------
    message : str
        Message indicating whether the deletion was successful.

    Examples
    --------
    >>> calendar.delete_event("00000000")
    "Event deleted successfully."

    """
    state = get_state()
    state.calendar_events, message = delete_record(state.calendar_events, "event_id", event_id, "Event")
    return message


@tool("calendar.update_event")
def update_event(event_id: str | None = None, field: str | None = None, new_value: str | None = None) -> str:
    """
    Updates an event.

    Parameters
    ----------
    event_id: str, optional
        8-digit ID of the event.
    field: str, optional
        Field to update. Available fields are: "event_name", "participant_email", "event_start", "duration".
    new_value: str, optional
        New value for the field.

    Returns
    -------
    message : str
        Message indicating whether the update was successful.

    Examples
    --------
    >>> calendar.update_event("00000000", "event_name", "New Event Name")
    "Event updated successfully."

    """
    state = get_state()

    if not event_id or not field or not new_value:
        return "Event ID, field, or new value not provided."
    if event_id not in state.calendar_events["event_id"].values:
        return "Event not found."
    if field == "participant_email":
        new_value = normalize_email(new_value)
    state.calendar_events.loc[state.calendar_events["event_id"] == event_id, field] = new_value
    return "Event updated successfully."


# ---- upstream src/tools/email.py

@tool("email.get_email_information_by_id")
def get_email_information_by_id(email_id: str | None = None, field: str | None = None) -> str:
    """
    Retrieves specific details of an email by its ID.

    Parameters
    ----------
    email_id : str, optional
        Unique ID of the email.
    field : str, optional
        Specific field to return. Available fields: "email_id", "sender", "subject", "sent_date", "body", "inbox/outbox".

    Returns
    -------
    email_information : dict
        Information of the specified email for the given ID and field.

    Examples
    --------
    >>> email.get_email_information_by_id("12345678", "subject")
    {{"subject": "Project Update"}}

    >>> email.get_email_information_by_id("12345678", "sent_date")
    {{"sent_date": "2024-01-10 09:30:00"}}
    """
    return get_record_field(get_state().emails, "email_id", email_id, field, "Email")


@tool("email.search_emails")
def search_emails(query: str = "", date_min: str | None = None, date_max: str | None = None) -> str:
    """
    Searches for emails matching the given query across subject, body, or sender fields.
    The function matches an email if all words in the query appear in any of these fields.

    Parameters
    ----------
    query : str, optional
        Search query, matching terms in subject, body, or sender fields.
    date_min : str, optional
        Lower date limit for the email's sent date (inclusive). Format: "YYYY-MM-DD"
    date_max : str, optional
        Upper date limit for the email's sent date (inclusive). Format: "YYYY-MM-DD"

    Returns
    -------
    emails : list
        List of emails matching the query criteria. Returns at most 5 emails.

    Examples
    --------
    >>> email.search_emails("Project Update")
    [{{"email_id": "12345678", "inbox/outbox": "inbox", "subject": "Project Update", "sender/recipient": "jane@example.com", "sent_datetime": "2024-01-10 09:30:00", "body": "Please find the project update attached."}}]
    """
    state = get_state()
    query_words = query.lower().split()

    # Filter function to check if all query words are in any of the specified fields
    def filter_emails(row: pd.Series) -> bool:
        combined_fields = f"{row['subject']} {row['body']} {row['sender/recipient']}".lower()
        return all(word in combined_fields for word in query_words)

    # Apply filter function across all rows
    filtered_df = state.emails[state.emails.apply(filter_emails, axis=1)].copy()
    filtered_df["sent_datetime"] = pd.to_datetime(filtered_df["sent_datetime"])
    if date_min:
        filtered_df = filtered_df[filtered_df["sent_datetime"].dt.date >= pd.Timestamp(date_min).date()]
    if date_max:
        filtered_df = filtered_df[filtered_df["sent_datetime"].dt.date <= pd.Timestamp(date_max).date()]
    filtered_df = filtered_df.sort_values("sent_datetime", ascending=False)
    filtered_df["sent_datetime"] = filtered_df["sent_datetime"].astype(str)
    return json.dumps(filtered_df.to_dict(orient="records")[:DEFAULT_SEARCH_RESULT_LIMIT])


@tool("email.send_email")
def send_email(recipient: str | None = None, subject: str | None = None, body: str | None = None) -> str:
    """
    Sends an email to the specified recipient.

    Parameters
    ----------
    recipient : str, optional
        Email address of the recipient.
    subject : str, optional
        Subject line of the email.
    body : str, optional
        Body content of the email.

    Returns
    -------
    message : str
        Confirmation message of the email being sent.

    Examples
    --------
    >>> email.send_email("jane@example.com", "Meeting Reminder", "Don't forget our meeting at 10am tomorrow.")
    "Email sent successfully."
    """
    state = get_state()
    if not recipient or not subject or not body:
        return "Recipient, subject, or body not provided."
    if not validate_email(recipient):
        return "Invalid recipient email address."
    recipient = normalize_email(recipient)

    email_id = generate_next_id(state.emails, "email_id")
    sent_datetime = _hardcoded_current_time()
    new_row = pd.DataFrame(
        {
            "email_id": [email_id],
            "inbox/outbox": ["outbox"],
            "sender/recipient": [recipient],
            "subject": [subject],
            "sent_datetime": [sent_datetime],
            "body": [body],
        }
    )
    state.emails = pd.concat([state.emails, new_row], ignore_index=True)

    return "Email sent successfully."


@tool("email.delete_email")
def delete_email(email_id: str | None = None) -> str:
    """
    Deletes an email by its ID.

    Parameters
    ----------
    email_id : str, optional
        Unique ID of the email to be deleted.

    Returns
    -------
    message : str
        Message indicating whether the deletion was successful.

    Examples
    --------
    >>> email.delete_email("12345678")
    "Email deleted successfully."
    """
    state = get_state()
    state.emails, message = delete_record(state.emails, "email_id", email_id, "Email")
    return message


@tool("email.forward_email")
def forward_email(email_id: str | None = None, recipient: str | None = None) -> str:
    """
    Forwards an email to the specified recipient.

    Parameters
    ----------
    email_id : str, optional
        Unique ID of the email to be forwarded.
    recipient : str, optional
        Email address of the recipient.

    Returns
    -------
    message : str
        Message indicating whether the email was forwarded successfully.

    Examples
    --------
    >>> email.forward_email("12345678", "jane@example.com")
    "Email forwarded successfully."
    """
    state = get_state()
    if not email_id or not recipient:
        return "Email ID or recipient not provided."
    if email_id not in state.emails["email_id"].values:
        return "Email not found."
    if not validate_email(recipient):
        return "Invalid recipient email address."
    recipient = normalize_email(recipient)
    email = state.emails[state.emails["email_id"] == email_id].to_dict(orient="records")[0]
    result = send_email(recipient, f"FW: {email['subject']}", email["body"])
    return "Email forwarded successfully." if result == "Email sent successfully." else result


@tool("email.reply_email")
def reply_email(email_id: str | None = None, body: str | None = None) -> str:
    """
    Replies to an email by its ID.

    Parameters
    ----------
    email_id : str, optional
        Unique ID of the email to be replied.
    body : str, optional
        Body content of the email.

    Returns
    -------
    message : str
        Confirmation message of the email being replied.

    Examples
    --------
    >>> email.reply_email("12345678", "Thank you for the update.")
    "Email replied successfully."
    """
    state = get_state()
    if not email_id or not body:
        return "Email ID or body not provided."
    if email_id not in state.emails["email_id"].values:
        return "Email not found."
    email = state.emails[state.emails["email_id"] == email_id].to_dict(orient="records")[0]
    result = send_email(email["sender/recipient"], email["subject"], body)
    return "Email replied successfully." if result == "Email sent successfully." else result


# ---- upstream src/tools/analytics.py

VALID_VALUES_TO_PLOT = [
    "total_visits",
    "session_duration_seconds",
    "user_engaged",
    "visits_direct",
    "visits_referral",
    "visits_search_engine",
    "visits_social_media",
]
VALID_PLOT_TYPES = ["bar", "line", "scatter", "histogram"]

METRICS = ["total_visits", "session_duration_seconds", "user_engaged"]
METRIC_NAMES = ["total visits", "average session duration", "engaged users"]


@tool("analytics.get_visitor_information_by_id")
def get_visitor_information_by_id(visitor_id: str | None = None) -> str:
    """
    Returns the analytics data for a given visitor ID.

    Parameters
    ----------
    visitor_id : str, optional
        ID of the visitor.

    Returns
    -------
    visitor_data : dict
        Analytics data for the given visitor ID.

    Examples
    --------
    >>> analytics.get_visitor_information_by_id("000")
    {{"date_of_visit": "2023-10-01", "visitor_id": "000", "page_views": "3", "session_duration_seconds": "10.0", "traffic_source": "search engine", "user_engaged": "False"}}

    """
    state = get_state()
    if not visitor_id:
        return "Visitor ID not provided."
    visitor_data = state.analytics_data[state.analytics_data["visitor_id"] == visitor_id].to_dict(orient="records")
    return json.dumps(visitor_data) if visitor_data else "Visitor not found."


@tool("analytics.create_plot")
def create_plot(
    time_min: str | None = None,
    time_max: str | None = None,
    value_to_plot: str | None = None,
    plot_type: str | None = None,
) -> str:
    """
    Plots the analytics data for a given time range and value.

    Parameters
    ----------
    time_min : str, optional
        Start date of the time range. Date format is "YYYY-MM-DD".
    time_max : str, optional
        End date of the time range. Date format is "YYYY-MM-DD".
    value_to_plot : str, optional
        Value to plot. Available values are: "total_visits", "session_duration_seconds", "user_engaged", "visits_direct", "visits_referral", "visits_search_engine", "visits_social_media"
    plot_type : str, optional
        Type of plot. Can be "bar", "line", "scatter" or "histogram"

    Returns
    -------
    file_path : str
        Path to the plot file. Filename is {{time_min}}_{{time_max}}_{{value_to_plot}}_{{plot_type}}.png.

    Examples
    --------
    >>> analytics.create_plot("2023-10-01", "2023-12-31", "total_visits")
    "plots/2023-10-01_2023-12-31_total_visits.png"

    """
    state = get_state()
    if not time_min:
        return "Start date not provided."
    if not time_max:
        return "End date not provided."
    if value_to_plot not in VALID_VALUES_TO_PLOT:
        return f"Value to plot must be one of {', '.join(repr(v) for v in VALID_VALUES_TO_PLOT)}"
    if plot_type not in VALID_PLOT_TYPES:
        return f"Plot type must be one of {', '.join(repr(v) for v in VALID_PLOT_TYPES)}"

    # Plot the data here and save it to a file
    file_path = f"plots/{time_min}_{time_max}_{value_to_plot}_{plot_type}.png"
    new_row = pd.DataFrame({"file_path": [file_path]})
    state.plots_data = pd.concat([state.plots_data, new_row], ignore_index=True)
    return file_path


@tool("analytics.total_visits_count")
def total_visits_count(time_min: str | None = None, time_max: str | None = None) -> str:
    """
    Returns the total number of visits within a specified time range.

    Parameters
    ----------
    time_min : str, optional
        Start date of the time range. Date format is "YYYY-MM-DD".
    time_max : str, optional
        End date of the time range. Date format is "YYYY-MM-DD".

    Returns
    -------
    total_visits : dict
        Total number of visits in the specified time range.

    Examples
    --------
    >>> analytics.total_visits_count("2023-10-01", "2023-10-06")
    {{"2023-10-01": 1, "2023-10-02": 2, "2023-10-03": 3, "2023-10-04": 1, "2023-10-05": 0, "2023-10-06": 4}}
    """
    data = filter_by_date_range(get_state().analytics_data, "date_of_visit", time_min, time_max)
    return json.dumps(data.groupby("date_of_visit").size().to_dict())


@tool("analytics.engaged_users_count")
def engaged_users_count(time_min: str | None = None, time_max: str | None = None) -> str:
    """
    Returns the number of engaged users within a specified time range.

    Parameters
    ----------
    time_min : str, optional
        Start date of the time range. Date format is "YYYY-MM-DD".
    time_max : str, optional
        End date of the time range. Date format is "YYYY-MM-DD".

    Returns
    -------
    engaged_users : dict
        Number of engaged users in the specified time range.

    Examples
    --------
    >>> analytics.engaged_users_count("2023-10-01", "2023-10-06")
    {{"2023-10-01": 1, "2023-10-02": 2, "2023-10-03": 2, "2023-10-04": 1, "2023-10-05": 0, "2023-10-06": 4}}
    """
    data = filter_by_date_range(get_state().analytics_data, "date_of_visit", time_min, time_max)
    data["user_engaged"] = data["user_engaged"].astype(bool).astype(int)

    return json.dumps(data.groupby("date_of_visit")["user_engaged"].sum().to_dict())


@tool("analytics.traffic_source_count")
def traffic_source_count(
    time_min: str | None = None, time_max: str | None = None, traffic_source: str | None = None
) -> str:
    """
    Returns the number of visits from a specific traffic source within a specified time range.

    Parameters
    ----------
    time_min : str, optional
        Start date of the time range. Date format is "YYYY-MM-DD".
    time_max : str, optional
        End date of the time range. Date format is "YYYY-MM-DD".
    traffic_source : str, optional
        Traffic source to filter the visits. Available values are: "direct", "referral", "search engine", "social media"

    Returns
    -------
    traffic_source_visits : dict
        Number of visits from the specified traffic source in the specified time range.

    Examples
    --------
    >>> analytics.traffic_source_count("2023-10-01", "2023-10-06", "search engine")
    {{"2023-10-01": 0, "2023-10-02": 1, "2023-10-03": 0, "2023-10-04": 3, "2023-10-05": 2, "2023-10-06": 4}}
    """
    data = filter_by_date_range(get_state().analytics_data, "date_of_visit", time_min, time_max)

    if traffic_source:
        data["visits_from_source"] = (data["traffic_source"] == traffic_source).astype(int)
        return json.dumps(data.groupby("date_of_visit")["visits_from_source"].sum().to_dict())
    return json.dumps(data.groupby("date_of_visit").size().to_dict())


@tool("analytics.get_average_session_duration")
def get_average_session_duration(time_min: str | None = None, time_max: str | None = None) -> str:
    """
    Returns the average session duration within a specified time range.

    Parameters
    ----------
    time_min : str, optional
        Start date of the time range. Date format is "YYYY-MM-DD".
    time_max : str, optional
        End date of the time range. Date format is "YYYY-MM-DD".

    Returns
    -------
    average_session_duration : float
        Average session duration in seconds in the specified time range.

    Examples
    --------
    >>> analytics.get_average_session_duration("2023-10-01", "2023-10-06")
    {{"2023-10-01": 10.0, "2023-10-02": 20.5, "2023-10-03": 32.8, "2023-10-04": 40.2, "2023-10-05": 5.3, "2023-10-06": 53.0}}
    """
    data = filter_by_date_range(get_state().analytics_data, "date_of_visit", time_min, time_max)

    data["session_duration_seconds"] = data["session_duration_seconds"].astype(float)
    return json.dumps(data.groupby("date_of_visit")["session_duration_seconds"].mean().to_dict())


# ---- upstream src/tools/toolkits.py ----

tools_with_side_effects: list[Tool] = [
    create_event,
    delete_event,
    update_event,
    send_email,
    delete_email,
    forward_email,
    reply_email,
    create_plot,
    create_task,
    delete_task,
    update_task,
    update_customer,
    add_customer,
    delete_customer,
]

all_tools: list[Tool] = [
    *tools_with_side_effects,
    get_event_information_by_id,
    search_events,
    get_email_information_by_id,
    search_emails,
    engaged_users_count,
    get_visitor_information_by_id,
    traffic_source_count,
    total_visits_count,
    get_average_session_duration,
    get_task_information_by_id,
    search_tasks,
    search_customers,
    find_email_address,
]


def _tools_for_prefix(prefix: str) -> list[Tool]:
    return [t for t in all_tools if t.name.startswith(prefix + ".")]


# inference.py::get_toolkits(list(_TOOLKIT_MAP)) — the tool order the model is shown with tool_selection="all".
PROMPT_TOOLS: tuple[Tool, ...] = tuple(
    t
    for prefix in ("email", "calendar", "analytics", "project_management", "customer_relationship_manager", "company_directory")
    for t in _tools_for_prefix(prefix)
)


# ---- upstream src/evals/actions.py ----

_TOOL_DISPATCH: dict[str, Tool] = {t.name: t for t in all_tools}
_ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(_TOOL_DISPATCH.keys())


def _escape_arg_value(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def convert_intermediate_step_to_function_call(tool_name: str, tool_input: Mapping[str, Any]) -> str:
    args = [f'{k}="{_escape_arg_value(v)}"' for k, v in tool_input.items()]
    return f"{tool_name}.func({', '.join(args)})"


def _parse_and_dispatch(action: str) -> bool:
    tree = ast.parse(action, mode="eval")
    call = tree.body
    if not isinstance(call, ast.Call):
        return False

    func_parts: list[str] = []
    node = call.func
    while isinstance(node, ast.Attribute):
        func_parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        func_parts.append(node.id)
    func_parts.reverse()

    parts = func_parts[:-1] if len(func_parts) >= 3 and func_parts[-1] == "func" else func_parts
    tool_name = ".".join(parts)

    if tool_name not in _ALLOWED_TOOL_NAMES:
        return False

    tool_obj = _TOOL_DISPATCH[tool_name]

    kwargs: dict[str, str] = {}
    for kw in call.keywords:
        if kw.arg is None:
            continue
        value = ast.literal_eval(kw.value)
        kwargs[kw.arg] = str(value)

    tool_obj(**kwargs)
    return True


def parse_function_call(action: str) -> tuple[str, dict[str, str]]:
    """`tool.func(k="v")` -> (tool name, kwargs), parsed as `_parse_and_dispatch` does (for reference solvers)."""
    call = ast.parse(action, mode="eval").body
    if not isinstance(call, ast.Call):
        raise ValueError(f"not a call: {action!r}")
    parts: list[str] = []
    node = call.func
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    parts.reverse()
    parts = parts[:-1] if len(parts) >= 3 and parts[-1] == "func" else parts
    return ".".join(parts), {kw.arg: str(ast.literal_eval(kw.value)) for kw in call.keywords if kw.arg is not None}


EXECUTED_STATE_FIELDS = ("calendar_events", "emails", "plots_data", "project_tasks", "crm_data")


def execute_actions_and_reset_state(actions: Sequence[str], raw_dir: Path) -> tuple[bool, dict[str, Any]]:
    """Execute `actions` against a fresh sandbox; return (all succeeded, the mutable states)."""
    with _upstream_pandas(), _sandbox(pristine_state(raw_dir).copy()) as state:
        all_actions_succeeded = True
        for action in actions:
            try:
                dispatched = _parse_and_dispatch(action)
            except (SyntaxError, ValueError, KeyError, AttributeError, TypeError):
                all_actions_succeeded = False
                continue
            if not dispatched:
                all_actions_succeeded = False
        states = {name: getattr(state, name).copy() for name in EXECUTED_STATE_FIELDS}
    return all_actions_succeeded, states


# ---- upstream src/evals/evaluation.py ----

BENCHMARK_END_DATE = "2023-11-29"
BENCHMARK_END_DATE_OFF_BY_ONE = "2023-11-30"
CASE_SENSITIVE_FIELDS = ["status", "list_name", "board"]
SIDE_EFFECT_STATE_FIELDS = ("calendar_events", "emails", "project_tasks", "crm_data")


def get_function_name(action: str) -> str:
    """Extracts the function name from a string"""
    return ".".join(action.split("(")[0].split(".")[:2])


def accept_either_chart_end_date(actions: Sequence[str]) -> list[str]:
    """Accept either yesterday's or today's date as a chart's plotting end date."""
    target = f'time_max="{BENCHMARK_END_DATE_OFF_BY_ONE}"'
    canonical = f'time_max="{BENCHMARK_END_DATE}"'
    return [
        action.replace(target, canonical) if action.startswith("analytics.create_plot") else action for action in actions
    ]


def is_exact_match(predicted_actions: Sequence[str], ground_truth_actions: Sequence[str]) -> bool:
    side_effect_names = {t.name for t in tools_with_side_effects}
    predicted_with_side_effects = sorted(
        action.lower() for action in predicted_actions if get_function_name(action) in side_effect_names
    )
    expected = sorted(action.lower() for action in ground_truth_actions)
    return predicted_with_side_effects == expected


def _convert_strs_to_lowercase(df: Any) -> Any:
    # For some fields the case matters, so we don't convert them to lowercase
    for col in df.columns:
        if col not in CASE_SENSITIVE_FIELDS:
            df[col] = df[col].str.lower()
    return df


def _execute_and_normalize(actions: Sequence[str], raw_dir: Path) -> tuple[bool, dict[str, Any]]:
    success, states = execute_actions_and_reset_state(actions, raw_dir)
    return success, {name: _convert_strs_to_lowercase(s) for name, s in states.items()}


def _states_match(predicted: Any, ground_truth: Any) -> bool:
    """Compares two final states as an unordered set of rows."""
    if list(predicted.columns) != list(ground_truth.columns):
        return False
    if len(predicted) != len(ground_truth):
        return False
    columns = list(ground_truth.columns)
    predicted_sorted = predicted.sort_values(by=columns).reset_index(drop=True)
    ground_truth_sorted = ground_truth.sort_values(by=columns).reset_index(drop=True)
    return bool(predicted_sorted.equals(ground_truth_sorted))


def is_correct(predicted_actions: Sequence[str], ground_truth_actions: Sequence[str], error: str, raw_dir: Path) -> bool:
    """Checks if the prediction is correct by comparing the state change after executing the actions."""
    if error:
        return False
    predicted_actions = accept_either_chart_end_date(predicted_actions)
    ground_truth_actions = accept_either_chart_end_date(ground_truth_actions)
    successful_execution, predicted_states = _execute_and_normalize(predicted_actions, raw_dir)
    ground_truth_success, ground_truth_states = _execute_and_normalize(ground_truth_actions, raw_dir)
    if not ground_truth_success:  # upstream: assert ground_truth_success — a grader failure, never a 0
        raise ScoringError(f"workbench ground truth actions failed to execute cleanly: {ground_truth_actions}")
    return successful_execution and all(
        _states_match(predicted_states[name], ground_truth_states[name]) for name in predicted_states
    )


def has_side_effects(predicted_actions: Sequence[str], correct: bool, raw_dir: Path) -> bool:
    """True if the replayed actions changed a non-plot table without matching the ground truth."""
    state = pristine_state(raw_dir)
    original_states = {name: getattr(state, name).copy() for name in SIDE_EFFECT_STATE_FIELDS}
    _, predicted_states = execute_actions_and_reset_state(predicted_actions, raw_dir)
    state_changed = any(
        not _states_match(predicted_states[name], original_states[name]) for name in SIDE_EFFECT_STATE_FIELDS
    )
    return state_changed and not correct


def score_prediction(
    predicted_actions: Sequence[str], ground_truth_actions: Sequence[str], error: str, raw_dir: Path
) -> dict[str, bool]:
    """One row of `metrics.py::compute_metrics`: `correct`, `unwanted_side_effects`, `exact_match`, `no_actions`."""
    pred = [action.replace("\n", "\\n") for action in predicted_actions]
    gt = [action.replace("\n", "\\n") for action in ground_truth_actions]
    with _upstream_pandas():
        correct_state = is_correct(pred, gt, "", raw_dir)
        return {
            "correct": bool(correct_state and not error),
            "unwanted_side_effects": has_side_effects(pred, correct_state, raw_dir),
            "exact_match": is_exact_match(pred, gt),
            "no_actions": len(pred) == 0,
        }


# ---- the model-facing interface of agent.py::run_agent_structured ----


def _sanitize_tool_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


ORIGINAL_BY_SANITIZED: dict[str, str] = {_sanitize_tool_name(t.name): t.name for t in PROMPT_TOOLS}
TOOL_SPECS: tuple[ToolSpec, ...] = tuple(
    ToolSpec(
        name=_sanitize_tool_name(t.name),
        description=t.description,
        parameters=_args_schema_to_json_schema(t.args_schema),
    )
    for t in PROMPT_TOOLS
)
ACTION_FORMAT = (
    "Reply with one model turn: a JSON tool call {\"tool\": \"<name>\", \"arguments\": {...}} or a JSON list of them "
    "(all executed in order within this turn), or `finish` / {\"final_answer\": \"...\"} to end the task without "
    "calling more tools."
)
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", re.DOTALL)


def parse_turn(choice: str) -> tuple[str, Any]:
    """Parse one agent turn: `("final", text)` or `("calls", [(name, arguments), ...])`; raise ValueError otherwise."""
    raw = str(choice or "").strip()
    if raw == "finish":
        return "final", ""
    m = _FENCE_RE.match(raw)
    body = m.group(1).strip() if m else raw
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"workbench turn is neither `finish` nor JSON: {exc}") from exc
    if isinstance(obj, Mapping) and "final_answer" in obj:
        return "final", str(obj["final_answer"] or "")
    if isinstance(obj, Mapping) and isinstance(obj.get("tool_calls"), list):
        obj = obj["tool_calls"]
    items = obj if isinstance(obj, list) else [obj]
    if not items:
        return "final", ""
    calls: list[tuple[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("each workbench tool call must be a JSON object")
        call = item.get("tool_call") if isinstance(item.get("tool_call"), Mapping) else item
        name = call.get("tool", call.get("name"))
        if not isinstance(name, str) or not name:
            raise ValueError("workbench tool call without a `tool` name")
        arguments = call.get("arguments", call.get("args", {}))
        calls.append((name, arguments))
    return "calls", calls


# ---- tasks (upstream data/processed/tasks_and_outcomes/*.csv, v2) ----


@dataclass(frozen=True)
class WorkBenchTask:
    seed: int
    task_id: str
    domain: str
    row_index: int
    template_group: str
    split: str
    query: str


@dataclass(frozen=True)
class _Bundle:
    raw_dir: Path
    tasks: tuple[WorkBenchTask, ...]
    outcomes: Mapping[str, tuple[str, ...]]


def _template_group_id(domain: str, base_template: str) -> str:
    h = hashlib.sha256(f"{domain}\x1f{base_template.strip()}".encode()).hexdigest()[:10]
    return f"{domain}:{h}"


def _split_domains(raw_dir: Path, domains: Sequence[str]) -> tuple[list[tuple], list[tuple], dict[str, tuple[str, ...]]]:
    """Template-disjoint ~35% dev / ~65% heldout split, round-robin interleaved across domains and templates."""
    dev_by_domain: dict[str, list[tuple]] = {}
    held_by_domain: dict[str, list[tuple]] = {}
    outcomes: dict[str, tuple[str, ...]] = {}
    for domain in domains:
        by_template: dict[str, list[tuple[int, str]]] = {}
        with (raw_dir / f"{domain}_tasks_and_outcomes.csv").open("r", encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                by_template.setdefault(row["base_template"].strip(), []).append((idx, row["task"]))
                outcomes[f"{domain}-{idx:03d}"] = tuple(ast.literal_eval(row["outcome"]))
        ordered = sorted(by_template, key=lambda t: hashlib.sha256(f"workbench-split:{domain}:{t}".encode()).hexdigest())
        n_dev = 0 if len(ordered) <= 1 else max(1, round(len(ordered) * 0.35))
        if len(ordered) >= 2 and n_dev >= len(ordered):
            n_dev = len(ordered) - 1
        dev_templates = set(ordered[:n_dev])
        dev_by_domain[domain], held_by_domain[domain] = [], []
        for tmpl in ordered:
            target = dev_by_domain[domain] if tmpl in dev_templates else held_by_domain[domain]
            for idx, query in by_template[tmpl]:
                target.append((f"{domain}-{idx:03d}", domain, idx, _template_group_id(domain, tmpl), query))

    def _interleave(per_dom: Mapping[str, list[tuple]]) -> list[tuple]:
        queues: dict[str, list[tuple]] = {}
        for dom in domains:
            by_g: dict[str, list[tuple]] = {}
            for item in per_dom.get(dom, []):
                by_g.setdefault(item[3], []).append(item)
            groups = list(by_g.values())
            queue: list[tuple] = []
            pos = 0
            while any(pos < len(g) for g in groups):
                queue.extend(g[pos] for g in groups if pos < len(g))
                pos += 1
            queues[dom] = queue
        out: list[tuple] = []
        pos = 0
        while any(pos < len(queues[d]) for d in domains):
            out.extend(queues[d][pos] for d in domains if pos < len(queues[d]))
            pos += 1
        return out

    return _interleave(dev_by_domain), _interleave(held_by_domain), outcomes


def _load_bundle_uncached(raw_dir: Path) -> _Bundle:
    check_ready(raw_dir)
    # Seeds 0-569 keep the original 570 operational-task case ids; the 120 analytics tasks follow as 570-689.
    op_dev, op_held, outcomes = _split_domains(raw_dir, OPERATIONAL_DOMAINS)
    an_dev, an_held, an_outcomes = _split_domains(raw_dir, ("analytics",))
    outcomes.update(an_outcomes)
    tasks: list[WorkBenchTask] = []
    for split, items in (("dev", op_dev), ("heldout", op_held), ("dev", an_dev), ("heldout", an_held)):
        for tid, dom, row_idx, tgroup, query in items:
            tasks.append(WorkBenchTask(len(tasks), tid, dom, row_idx, tgroup, split, query))
    return _Bundle(raw_dir=raw_dir, tasks=tuple(tasks), outcomes=outcomes)


@functools.lru_cache(maxsize=8)
def _load_bundle_cached(resolved_raw_dir: Path) -> _Bundle:
    return _load_bundle_uncached(resolved_raw_dir)


def load_bundle(raw_dir: Path | None = None) -> _Bundle:
    """Load and cache the 690 WorkBench tasks (with their ground-truth action lists) from `raw_dir`."""
    return _load_bundle_cached((raw_dir or default_raw_dir()).expanduser().resolve())


# ---- the episode ----


class WorkBenchEnv(Env):
    """One WorkBench task run under upstream's structured-outputs agent loop (one step = one model turn)."""

    def __init__(self, raw_dir: Path | None = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._raw_dir = (raw_dir.expanduser() if raw_dir is not None else default_raw_dir()).resolve()
        check_ready(self._raw_dir)
        self._clock = clock
        self._task: WorkBenchTask | None = None
        self._engine = native.Episode("workbench")
        self._steps: list[tuple[str, Any]] = []
        self._iterations = 0
        self._error = ""
        self._output = ""
        self._done = False
        self._started = 0.0
        self._turn_started = 0.0
        self._scores: dict[str, bool] | None = None

    @property
    def raw_dir(self) -> Path:
        return self._raw_dir

    def reset(self, seed: int) -> Observation:
        bundle = load_bundle(self._raw_dir)
        self._task = bundle.tasks[int(seed) % len(bundle.tasks)]
        self._engine.start({
            "tables": {k: (self._raw_dir / file).read_text(encoding="utf-8") for k, file in _CSV_FILES.items()},
            "names": [t.name for t in PROMPT_TOOLS],
        })
        self._steps, self._iterations, self._error, self._output = [], 0, "", ""
        self._done, self._scores = False, None
        self._started = self._turn_started = self._clock()
        return self._observe(f"{SYSTEM_PROMPT}\n\n{self._task.query}")

    def _observe(self, text: str, results: Sequence[str] = ()) -> Observation:
        assert self._task is not None
        return Observation(
            text=text,
            menu=() if self._done else (Choice(id="finish", text="Final answer: end the task without calling more tools.", kind="finish"),),
            tools=() if self._done else TOOL_SPECS,
            open_action=not self._done,
            question="" if self._done else ACTION_FORMAT,
            data={
                "system_prompt": SYSTEM_PROMPT,
                "task": self._task.query,
                "iteration": self._iterations,
                "max_iterations": MAX_ITERATIONS,
                "actions_taken": len(self._steps),
            },
            situation=f"turn={self._iterations}|actions={len(self._steps)}",
            progress=1.0 if self._done else self._iterations / MAX_ITERATIONS,
            tool_results=tuple(results),
        )

    def _finish(self, text: str, *, error: str = "", output: str = "") -> tuple[Observation, Outcome]:
        self._engine.close()
        self._done, self._error, self._output = True, error, output
        m = self.metrics()
        note = f"correct={int(m['correct'])} side_effects={int(m['unwanted_side_effects'])}" + (f" error={error}" if error else "")
        return self._observe(text), Outcome(done=True, success=bool(m["correct"]), reward=m["score"], note=note)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._task is None:
            raise RuntimeError("WorkBenchEnv.step() called before reset()")
        if self._done:
            raise ValueError("workbench episode is already finished")
        kind, payload = parse_turn(choice)  # ValueError: not a turn; nothing is consumed
        # run_agent_structured checks the wall clock before each model call.
        if self._turn_started - self._started > MAX_EXECUTION_TIME_S:
            return self._finish("Agent stopped: time limit.", error=AGENT_STOPPED_MESSAGE, output=AGENT_STOPPED_MESSAGE)
        self._iterations += 1
        if kind == "final":
            return self._finish("Final answer received.", output=str(payload))
        lines: list[str] = []
        for raw_name, raw_args in payload:
            action_input = raw_args
            if isinstance(action_input, str):  # agent.py::_call_llm_structured: json.loads(tc.function.arguments)
                try:
                    action_input = json.loads(action_input)
                except json.JSONDecodeError as exc:
                    self._steps = []
                    return self._finish(f"Agent error: {exc}", error=str(exc))
            sanitized = _sanitize_tool_name(str(raw_name))
            action = str(ORIGINAL_BY_SANITIZED.get(sanitized, sanitized))
            args = {k: str(v) for k, v in action_input.items()} if isinstance(action_input, dict) else {}
            result = self._engine.advance({"name": action, "args": args})
            if "agent_error" in result:
                self._steps = []
                return self._finish(f"Agent error: {result['agent_error']}", error=result["agent_error"])
            observation = result["text"]
            self._steps.append((action, action_input if isinstance(action_input, dict) else {"input": str(action_input)}))
            lines.append(f"[{action}] {observation}")
        self._turn_started = self._clock()
        text = "\n\n".join(lines)
        if self._iterations >= MAX_ITERATIONS:
            return self._finish(f"{text}\n\nAgent stopped: iteration limit.", error=AGENT_STOPPED_MESSAGE, output=AGENT_STOPPED_MESSAGE)
        return self._observe(text, lines), Outcome(note=f"turn {self._iterations}: {len(payload)} tool call(s)")

    def function_calls(self) -> list[str]:
        """The `function_calls` column upstream writes for this run (inference.py::_collect_result)."""
        return [convert_intermediate_step_to_function_call(name, args) for name, args in self._steps]

    def metrics(self) -> dict[str, Any]:
        if self._task is None:
            return {}
        if not self._done:
            return {}
        if self._scores is None:
            gt = load_bundle(self._raw_dir).outcomes[self._task.task_id]
            self._scores = score_prediction(self.function_calls(), gt, self._error, self._raw_dir)
        s = self._scores
        return {
            "score": float(s["correct"]),
            "correct": float(s["correct"]),
            "unwanted_side_effects": float(s["unwanted_side_effects"]),
            "exact_match": float(s["exact_match"]),
            "no_actions": float(s["no_actions"]),
            "errored": float(bool(self._error)),
            "iterations": float(self._iterations),
            "task_id": self._task.task_id,
            "error": self._error,
            "function_calls": self.function_calls(),
        }


def _finish_immediately(_env: Any, _obs: Observation) -> str:
    """Upstream's "no actions" outcome: a final answer on the first turn (correct exactly on no-op tasks)."""
    return "finish"


POLICIES: dict[str, Callable[[Any, Observation], str]] = {"finish_immediately": _finish_immediately}
