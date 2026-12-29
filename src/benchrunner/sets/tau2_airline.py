"""τ²-bench Airline: upstream's half-duplex customer-service episode, user simulator and evaluator.

Upstream: Sierra Research `sierra-research/tau2-bench` @ `d92229001ad574251e4696545abcae1e74c3edaf`
(MIT licence, Copyright Sierra).

Live calls use upstream Orchestrator.run, UserSimulator and the domain environment. The local models and
tools support offline ingestion and golden-state construction. Upstream references follow.

- `domains/airline/data_model.py` + `tools.py`: the pydantic `FlightDB` models and the 14 `AirlineTools`
  (same validation, same error text, same `model_dump`, so the same DB hash and tool outputs).
- `environment/environment.py`: `get_response` (`"Error: {e}"`, `to_json_str`) and `make_tool_call`.
- `orchestrator/orchestrator.py`: the half-duplex loop (greeting first, one step per user turn, agent turn
  or environment execution, `max_steps=200`, `max_errors=10` cumulative tool errors, user stop tokens; the
  agent has no way to end the call).
- `user/guidelines.py` + `user/user_simulator.py` + `multilingual/runtime.py`: the English text user
  simulator prompt, with the pack persona assigned per task from seed 300, and the role-flipped history.
- `agent/llm_agent.py`: the agent system prompt (policy plus the English pack's language clause).
- `evaluator/*.py`: `evaluate_simulation(EvaluationType.ALL)`: reward 0 unless the user ended the call,
  then the product of the `reward_basis` components (DB hash, env assertions, actions, the semantic
  `communicate_info` judge and NL assertions).

The pieces are shared with `tau2_telecom` and `tau2_retail`.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import random
import re
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from string import Template
from typing import Annotated, Any, ClassVar, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import dataset, native, score
from ..benchmark import Benchmark
from ..context import current_trial_context
from ..dataset import Case, Source
from ..roles import judge_for_role, role_client
from ..types import (
    FunctionSolver,
    InvalidOutput,
    Misconfigured,
    ModelRequest,
    ModelRole,
    Observation,
    Outcome,
    ProvenanceClass,
    ScoringError,
    Solver,
    SolveResult,
    TaskKind,
    ToolSpec,
    UpstreamPin,
    Usage,
)

COMMIT = "d92229001ad574251e4696545abcae1e74c3edaf"
REPO = "sierra-research/tau2-bench"
# `tau2 run` custom-run defaults (config.py): user simulator, communicate judge, NL-assertion judge.
OFFICIAL_USER_SIM = "gpt-4.1-2025-04-14"
OFFICIAL_COMMUNICATE_JUDGE = "gpt-5.5"
OFFICIAL_NL_JUDGE = "gpt-5.4-mini-2026-03-17"
USER_TEMPERATURE = 0.0
DEFAULT_SEED = 300
MAX_STEPS = 200
MAX_ERRORS = 10
# The agent acts on every other orchestrator step at most, so the environment always ends the call (by
# `max_steps` at the latest) on or before the agent's 100th action; the harness limit never binds first.
MAX_TICKS = MAX_STEPS // 2
GREETING = "Hi! How can I help you today?"
STOP, TRANSFER, OUT_OF_SCOPE = "###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"
TERMINATED_OK = frozenset({"agent_stop", "user_stop"})
REQUIRED_RAW_FILES: tuple[str, ...] = (
    "db.json",
    "policy.md",
    "tasks.json",
    "split_tasks.json",
    "pack.yaml",
    "airline_metadata_en.json",
)
_RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/tau2"


def _trial_seeds(n: int) -> list[int]:
    """`runner/batch.py`: `random.seed(config.seed); [random.randint(0, 1000000) for _ in range(num_trials)]`."""
    rng = random.Random(DEFAULT_SEED)
    return [rng.randint(0, 1000000) for _ in range(n)]


def trial_seed(repeat: int) -> int:
    """LLM seed upstream passes to the user simulator in trial `repeat` (0-based)."""
    return _trial_seeds(max(0, int(repeat)) + 1)[-1]


SOURCES: tuple[Source, ...] = (
    Source(file="db.json", url=f"{_RAW}/domains/airline/db.json", sha256="1af9fea6e03ca7ca15a22bb3fcaf3e351393e3fc9070b6777947da8996f7531b"),
    Source(file="policy.md", url=f"{_RAW}/domains/airline/policy.md", sha256="10dc0525421521208be39cee235bba84a16e2bcba9899eb93d92cd81d2f62fc4"),
    Source(file="tasks.json", url=f"{_RAW}/domains/airline/tasks.json", sha256="ccd8ba737b4cc371415af70151187788f728d6108d0916e73bb4317b40542052"),
    Source(
        file="split_tasks.json",
        url=f"{_RAW}/domains/airline/split_tasks.json",
        sha256="b22ced4d9a9850ac9aea31c53bdcb6d6009058140bd9acc7db37c1d36222ba8b",
    ),
    Source(file="pack.yaml", url=f"{_RAW}/multilingual/en/pack.yaml", sha256="6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435"),
    Source(
        file="airline_metadata_en.json",
        url=f"{_RAW}/multilingual/en/airline_metadata_en.json",
        sha256="d40cb3ab048cb0818483da9721bbdfb365c193c9cf4b8771094a2c6db5062b2d",
    ),
)


# ---------------------------------------------------------------------------------------------------
# Shared helpers (utils/utils.py, utils/text_match.py, environment/toolkit.py, environment/environment.py)
# ---------------------------------------------------------------------------------------------------


def get_dict_hash(obj: Any) -> str:
    """`utils.get_dict_hash`: sha256 of `json.dumps(obj, sort_keys=True, default=str)`."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def fold_for_match(text: str) -> str:
    """`utils/text_match.py::fold_for_match`."""
    import unicodedata

    decomposed = unicodedata.normalize("NFD", text.strip())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _resolve_key_folded(mapping: dict, key: str) -> str | None:
    """`domains/airline/tools.py::_resolve_key_folded`."""
    if key in mapping:
        return key
    stripped = key.strip()
    if stripped in mapping:
        return stripped
    folded = fold_for_match(stripped)
    matches = [candidate for candidate in mapping if fold_for_match(candidate) == folded]
    return matches[0] if len(matches) == 1 else None


class BaseModelNoExtra(BaseModel):
    """`utils/pydantic_utils.py::BaseModelNoExtra`."""

    model_config = ConfigDict(extra="forbid")


class DB(BaseModelNoExtra):
    """`environment/db.py::DB` (the parts tools and the evaluator use)."""

    def get_statistics(self) -> dict[str, Any]:
        return {}


def _addict_merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """`addict.Dict.update`: nested mappings merge key by key; every other value (lists included) is replaced."""
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, Mapping):
            _addict_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(dict(value)) if isinstance(value, Mapping) else copy.deepcopy(value)
    return base


def update_pydantic_model_with_dict(model_instance: Any, update_data: Mapping[str, Any]) -> Any:
    """`utils/pydantic_utils.py::update_pydantic_model_with_dict`."""
    new_data = _addict_merge(model_instance.model_dump(), update_data)
    return type(model_instance).model_validate(new_data)


class ToolType(str, Enum):  # noqa: UP042 - upstream's `str` mixin enum
    """`environment/toolkit.py::ToolType`."""

    READ = "read"
    WRITE = "write"
    THINK = "think"
    GENERIC = "generic"


TOOL_ATTR = "__tool__"
TOOL_TYPE_ATTR = "__tool_type__"
MUTATES_STATE_ATTR = "__mutates_state__"


def is_tool(tool_type: ToolType = ToolType.READ, mutates_state: bool | None = None) -> Callable[[Any], Any]:
    """`environment/toolkit.py::is_tool`: mark a toolkit method as a tool (WRITE tools mutate state by default)."""
    if mutates_state is None:
        mutates_state = tool_type == ToolType.WRITE

    def decorator(func: Any) -> Any:
        setattr(func, TOOL_ATTR, True)
        setattr(func, TOOL_TYPE_ATTR, tool_type)
        setattr(func, MUTATES_STATE_ATTR, mutates_state)
        return func

    return decorator


class ToolKitBase:
    """`environment/toolkit.py::ToolKitBase`: the `@is_tool` methods of the class and its bases are its tools."""

    _func_tools: ClassVar[dict[str, Callable[..., Any]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own: dict[str, Callable[..., Any]] = {}
        for name, method in cls.__dict__.items():
            fn = method.fget if isinstance(method, property) else method
            if hasattr(fn, TOOL_ATTR):
                own[name] = fn
        # The `ToolKitType` metaclass: the class's own tools, then those inherited.
        cls._func_tools = {**own, **super(cls, cls)._func_tools}

    def __init__(self, db: Any = None) -> None:
        self.db = db

    @property
    def tools(self) -> dict[str, Callable[..., Any]]:
        return {name: getattr(self, name) for name in self._func_tools}

    def use_tool(self, tool_name: str, **kwargs):
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found.")
        return self.tools[tool_name](**kwargs)

    def has_tool(self, tool_name: str) -> bool:
        return tool_name in self.tools

    def tool_type(self, tool_name: str) -> ToolType:
        return getattr(self.tools[tool_name], TOOL_TYPE_ATTR)

    def tool_mutates_state(self, tool_name: str) -> bool:
        return getattr(self.tools[tool_name], MUTATES_STATE_ATTR, True)

    def update_db(self, update_data: Mapping[str, Any] | None = None) -> None:
        if update_data is None:
            update_data = {}
        if self.db is None:
            raise ValueError("Database has not been initialized.")
        self.db = update_pydantic_model_with_dict(self.db, update_data)

    def get_db_hash(self) -> str:
        return get_dict_hash(self.db.model_dump())


def _to_json_process(resp: Any) -> Any:
    if isinstance(resp, BaseModel):
        return resp.model_dump()
    if isinstance(resp, str):
        return resp
    if resp is None:
        return resp
    if isinstance(resp, (int, float, bool)):
        return str(resp)
    if isinstance(resp, list):
        return [_to_json_process(item) for item in resp]
    if isinstance(resp, tuple):
        return tuple(_to_json_process(item) for item in resp)
    if isinstance(resp, dict):
        return {k: _to_json_process(v) for k, v in resp.items()}
    if isinstance(resp, (datetime, date)):
        return resp.isoformat()
    raise ValueError(f"Unsupported type: {type(resp)}")


def to_json_str(resp: Any) -> str:
    """`Environment.to_json_str`: strings verbatim, everything else `json.dumps(..., default=str)` (unsorted)."""
    if not isinstance(resp, str):
        return json.dumps(_to_json_process(resp), default=str)
    return resp


class Environment:
    """`environment/environment.py::Environment` (the agent/user tool dispatch used live and by the evaluator)."""

    def __init__(self, domain_name: str, policy: str, tools: ToolKitBase | None, user_tools: ToolKitBase | None = None) -> None:
        self.domain_name = domain_name
        self.policy = policy
        self.tools = tools
        self.user_tools = user_tools
        self.solo_mode = False

    def use_tool(self, tool_name: str, **kwargs) -> Any:
        if self.tools is None:
            raise ValueError("Tools not available")
        return self.tools.use_tool(tool_name=tool_name, **kwargs)

    def use_user_tool(self, tool_name: str, **kwargs) -> Any:
        if self.user_tools is None:
            raise ValueError("User tools not available")
        return self.user_tools.use_tool(tool_name=tool_name, **kwargs)

    def make_tool_call(self, tool_name: str, requestor: Literal["user", "assistant"] = "assistant", **kwargs) -> Any:
        if requestor == "user":
            if self.solo_mode:
                raise ValueError("User tool calls are not allowed in solo mode")
            return self.use_user_tool(tool_name=tool_name, **kwargs)
        elif requestor == "assistant":
            return self.use_tool(tool_name=tool_name, **kwargs)
        else:
            raise ValueError(f"Invalid requestor: {requestor}")

    def sync_tools(self) -> None:
        """Subclasses whose agent and user share state override this (telecom)."""

    def get_response(self, call: Mapping[str, Any]) -> dict[str, Any]:
        """One `ToolMessage` for one tool call: exceptions become `"Error: {e}"` with `error=True`."""
        error = False
        try:
            resp = self.make_tool_call(call["name"], requestor=call["requestor"], **call["arguments"])
            self.sync_tools()
        except Exception as e:
            resp = f"Error: {e}"
            error = True
        return {
            "role": "tool",
            "id": call["id"],
            "name": call["name"],
            "content": to_json_str(resp),
            "requestor": call["requestor"],
            "error": error,
        }

    def get_db_hash(self) -> str | None:
        return None if self.tools is None else self.tools.get_db_hash()

    def get_user_db_hash(self) -> str | None:
        return None if self.user_tools is None else self.user_tools.get_db_hash()

    def _has_tool(self, tool_name: str) -> bool:
        return any(tk is not None and tk.has_tool(tool_name) for tk in (self.tools, self.user_tools))

    def _is_mutating_tool(self, tool_name: str) -> bool:
        for toolkit in (self.tools, self.user_tools):
            if toolkit is not None and toolkit.has_tool(tool_name):
                return toolkit.tool_mutates_state(tool_name)
        return True

    def run_env_function_call(self, call: Mapping[str, Any]) -> Any:
        """`EnvFunctionCall` on the agent's (`env_type="assistant"`) or the user's toolkit, then `sync_tools`."""
        env_type = call.get("env_type")
        if env_type == "user":
            tool_kit = self.user_tools
        elif env_type == "assistant":
            tool_kit = self.tools
        else:
            raise ValueError(f"Invalid environment type: {env_type}")
        func = getattr(tool_kit, call["func_name"])
        if func is None:
            raise ValueError(f"Function {call['func_name']} not found in {env_type} tools")
        res = func(**(call.get("arguments") or {}))
        self.sync_tools()
        return res

    def run_env_assertion(self, assertion: Mapping[str, Any], raise_assertion_error: bool = True) -> bool:
        res = self.run_env_function_call(assertion)
        if not isinstance(res, bool):
            raise ValueError(f"Function {assertion['func_name']} returned {type(res)} instead of bool")
        assert_pass = res == assertion.get("assert_value", True)
        if raise_assertion_error and not assert_pass:
            raise AssertionError(assertion.get("message") or f"Assertion failed: {assertion}")
        return assert_pass

    def set_state(
        self,
        initialization_data: Mapping[str, Any] | None,
        initialization_actions: Sequence[Mapping[str, Any]] | None,
        message_history: Sequence[Mapping[str, Any]],
        strict: bool = True,
    ) -> None:
        """`Environment.set_state`: initial data, initial actions, then the mutating tool calls of a trajectory.

        Replayed calls whose output differs from the recorded tool message raise (`strict`), as upstream's
        evaluator does; unknown tools and non-mutating tools are skipped.
        """
        if initialization_data is not None:
            shared_db = self.user_tools is not None and self.tools is not None and self.user_tools.db is self.tools.db
            if initialization_data.get("agent_data") is not None:
                self.tools.update_db(initialization_data["agent_data"])
                if shared_db:
                    self.user_tools.db = self.tools.db
            if initialization_data.get("user_data") is not None:
                self.user_tools.update_db(initialization_data["user_data"])
                if shared_db:
                    self.tools.db = self.user_tools.db
        for action in initialization_actions or ():
            self.run_env_function_call(action)
        for call, expected in _actions_from_messages(message_history):
            if expected.get("execution_status") == "rejected":
                continue
            if not self._has_tool(call["name"]) or not self._is_mutating_tool(call["name"]):
                continue
            response = self.get_response(call)
            if _json_or_text(response["content"]) != _json_or_text(expected["content"]) and strict:
                raise ValueError(f"Tool call:\n{call}\n\nReturned:\n{response}\n\nExpected:\n{expected}")
        self.sync_tools()


def _json_or_text(content: Any) -> Any:
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return content


def _actions_from_messages(messages: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """`set_state.get_actions_from_messages`: pair every tool call with the tool message that answers it."""
    pending = list(messages)[::-1]
    actions = []
    while pending:
        message = pending.pop()
        if message.get("role") == "tool":
            raise ValueError("Tool message not expected. Tool messages should always follow a tool call.")
        if message.get("role") in ("assistant", "user") and message.get("tool_calls") is not None:
            for tc in message["tool_calls"]:
                if not pending:
                    raise ValueError("Tool message expected. Got None.")
                tm = pending.pop()
                if tm.get("role") != "tool":
                    raise ValueError(f"Tool message expected. Got {tm.get('role')}")
                if tc["id"] != tm["id"]:
                    raise ValueError(f"Tool call id mismatch. Got {tc['id']} and {tm['id']}")
                actions.append((tc, tm))
    return actions


# ---------------------------------------------------------------------------------------------------
# domains/airline/data_model.py (field order matters: tool outputs are unsorted `model_dump`s)
# ---------------------------------------------------------------------------------------------------

FlightType = Literal["round_trip", "one_way"]
CabinClass = Literal["business", "economy", "basic_economy"]
Insurance = Literal["yes", "no"]
MembershipLevel = Annotated[Literal["gold", "silver", "regular"], Field(description="Membership level")]


class AirportCode(BaseModel):
    iata: str
    city: str


class Name(BaseModel):
    first_name: str
    last_name: str


class Address(BaseModel):
    address1: str
    address2: str | None = None
    city: str
    country: str
    state: str
    zip: str


class Payment(BaseModel):
    payment_id: str
    amount: int


class PaymentMethodBase(BaseModel):
    source: str
    id: str


class CreditCard(PaymentMethodBase):
    source: Literal["credit_card"]
    brand: str
    last_four: str


class GiftCard(PaymentMethodBase):
    source: Literal["gift_card"]
    amount: float
    id: str


class Certificate(PaymentMethodBase):
    source: Literal["certificate"]
    amount: float


PaymentMethod = Union[CreditCard, GiftCard, Certificate]  # noqa: UP007 - pydantic smart-union order as upstream


class Passenger(BaseModel):
    first_name: str
    last_name: str
    dob: str


SeatPrices = dict[CabinClass, int]
AvailableSeats = dict[CabinClass, int]


class FlightDateStatusAvailable(BaseModel):
    status: Literal["available"]
    available_seats: AvailableSeats
    prices: SeatPrices


class FlightDataStatusOnTime(BaseModel):
    status: Literal["on time"]
    estimated_departure_time_est: str
    estimated_arrival_time_est: str


class FlightDataStatusFlying(BaseModel):
    status: Literal["flying"]
    actual_departure_time_est: str
    estimated_arrival_time_est: str


class FlightDateStatusLanded(BaseModel):
    status: Literal["landed"]
    actual_departure_time_est: str
    actual_arrival_time_est: str


class FlightDateStatusCancelled(BaseModel):
    status: Literal["cancelled"]


class FlightDateStatusDelayed(BaseModel):
    status: Literal["delayed"]
    estimated_departure_time_est: str
    estimated_arrival_time_est: str


FlightDateStatus = Union[  # noqa: UP007 - pydantic smart-union order as upstream
    FlightDateStatusAvailable,
    FlightDateStatusLanded,
    FlightDateStatusCancelled,
    FlightDateStatusDelayed,
    FlightDataStatusFlying,
    FlightDataStatusOnTime,
]


class FlightBase(BaseModel):
    flight_number: str
    origin: str
    destination: str


class Flight(FlightBase):
    scheduled_departure_time_est: str
    scheduled_arrival_time_est: str
    dates: dict[str, FlightDateStatus]


class DirectFlight(FlightBase):
    status: Literal["available"]
    scheduled_departure_time_est: str
    scheduled_arrival_time_est: str
    date: str | None = None
    available_seats: AvailableSeats
    prices: SeatPrices


class ReservationFlight(FlightBase):
    date: str
    price: int


class FlightInfo(BaseModel):
    flight_number: str
    date: str


class User(BaseModel):
    user_id: str
    name: Name
    address: Address
    email: str
    dob: str
    payment_methods: dict[str, PaymentMethod]
    saved_passengers: list[Passenger]
    membership: MembershipLevel
    reservations: list[str]


class Reservation(BaseModel):
    reservation_id: str
    user_id: str
    origin: str
    destination: str
    flight_type: FlightType
    cabin: CabinClass
    flights: list[ReservationFlight]
    passengers: list[Passenger]
    payment_history: list[Payment]
    created_at: str
    total_baggages: int
    nonfree_baggages: int
    insurance: Insurance
    status: Literal["cancelled"] | None = None


class FlightDB(BaseModel):
    """`FlightDB(DB)`; `DB` is `BaseModelNoExtra`."""

    model_config = ConfigDict(extra="forbid")

    flights: dict[str, Flight]
    users: dict[str, User]
    reservations: dict[str, Reservation]


# ---------------------------------------------------------------------------------------------------
# domains/airline/tools.py::AirlineTools (English run: no regional settings, fees unscaled)
# ---------------------------------------------------------------------------------------------------


class AirlineTools(ToolKitBase):
    """All the tools for the airline domain (method names and signatures as upstream, so `TypeError` text matches)."""

    db: FlightDB

    def _get_user(self, user_id: str) -> User:
        key = _resolve_key_folded(self.db.users, user_id)
        if key is None:
            raise ValueError(f"User {user_id} not found")
        return self.db.users[key]

    def _get_reservation(self, reservation_id: str) -> Reservation:
        key = _resolve_key_folded(self.db.reservations, reservation_id)
        if key is None:
            raise ValueError(f"Reservation {reservation_id} not found")
        return self.db.reservations[key]

    def _get_flight(self, flight_number: str) -> Flight:
        key = _resolve_key_folded(self.db.flights, flight_number)
        if key is None:
            raise ValueError(f"Flight {flight_number} not found")
        return self.db.flights[key]

    def _get_flight_instance(self, flight_number: str, date: str) -> FlightDateStatus:
        flight = self._get_flight(flight_number)
        if date not in flight.dates:
            raise ValueError(f"Flight {flight_number} not found on date {date}")
        return flight.dates[date]

    def _get_new_reservation_id(self) -> str:
        for reservation_id in ["HATHAT", "HATHAU", "HATHAV"]:
            if reservation_id not in self.db.reservations:
                return reservation_id
        raise ValueError("Too many reservations")

    def _get_new_payment_id(self) -> list[int]:
        return [3221322, 3221323, 3221324]

    def _get_datetime(self) -> str:
        return "2024-05-15T15:00:00"

    def _fee(self, canonical_amount: int) -> float | int:
        return canonical_amount

    def _search_direct_flight(
        self,
        date: str,
        origin: str | None = None,
        destination: str | None = None,
        leave_after: str | None = None,
    ) -> list[DirectFlight]:
        results = []
        for flight in self.db.flights.values():
            check = (
                (origin is None or flight.origin == origin)
                and (destination is None or flight.destination == destination)
                and (date in flight.dates)
                and (flight.dates[date].status == "available")
                and (leave_after is None or flight.scheduled_departure_time_est >= leave_after)
            )
            if check:
                direct_flight = DirectFlight(
                    flight_number=flight.flight_number,
                    origin=flight.origin,
                    destination=flight.destination,
                    status="available",
                    scheduled_departure_time_est=flight.scheduled_departure_time_est,
                    scheduled_arrival_time_est=flight.scheduled_arrival_time_est,
                    available_seats=flight.dates[date].available_seats,
                    prices=flight.dates[date].prices,
                )
                results.append(direct_flight)
        return results

    def _payment_for_update(self, user: User, payment_id: str, total_price: int) -> Payment | None:
        if payment_id not in user.payment_methods:
            raise ValueError("Payment method not found")
        payment_method = user.payment_methods[payment_id]
        if payment_method.source == "certificate":
            raise ValueError("Certificate cannot be used to update reservation")
        elif payment_method.source == "gift_card" and payment_method.amount < total_price:
            raise ValueError("Gift card balance is not enough")
        if payment_method.source == "gift_card":
            payment_method.amount -= total_price
        payment = None
        if total_price != 0:
            payment = Payment(payment_id=payment_id, amount=total_price)
        return payment

    @is_tool(ToolType.WRITE)
    def book_reservation(
        self,
        user_id: str,
        origin: str,
        destination: str,
        flight_type: FlightType,
        cabin: CabinClass,
        flights: list[FlightInfo | dict],
        passengers: list[Passenger | dict],
        payment_methods: list[Payment | dict],
        total_baggages: int,
        nonfree_baggages: int,
        insurance: Insurance,
    ) -> Reservation:
        if all(isinstance(flight, dict) for flight in flights):
            flights = [FlightInfo(**flight) for flight in flights]
        if all(isinstance(passenger, dict) for passenger in passengers):
            passengers = [Passenger(**passenger) for passenger in passengers]
        if all(isinstance(payment_method, dict) for payment_method in payment_methods):
            payment_methods = [Payment(**payment_method) for payment_method in payment_methods]
        user = self._get_user(user_id)
        user_id = user.user_id
        reservation_id = self._get_new_reservation_id()

        reservation = Reservation(
            reservation_id=reservation_id,
            user_id=user_id,
            origin=origin,
            destination=destination,
            flight_type=flight_type,
            cabin=cabin,
            flights=[],
            passengers=copy.deepcopy(passengers),
            payment_history=copy.deepcopy(payment_methods),
            created_at=self._get_datetime(),
            total_baggages=total_baggages,
            nonfree_baggages=nonfree_baggages,
            insurance=insurance,
        )

        total_price = 0
        all_flights_date_data: list[FlightDateStatusAvailable] = []
        for flight_info in flights:
            flight = self._get_flight(flight_info.flight_number)
            flight_number = flight.flight_number
            flight_date_data = self._get_flight_instance(flight_number=flight_number, date=flight_info.date)
            if not isinstance(flight_date_data, FlightDateStatusAvailable):
                raise ValueError(f"Flight {flight_number} not available on date {flight_info.date}")
            if flight_date_data.available_seats[cabin] < len(passengers):
                raise ValueError(f"Not enough seats on flight {flight_number}")
            price = flight_date_data.prices[cabin]
            reservation.flights.append(
                ReservationFlight(
                    origin=flight.origin,
                    destination=flight.destination,
                    flight_number=flight_number,
                    date=flight_info.date,
                    price=price,
                )
            )
            all_flights_date_data.append(flight_date_data)
            total_price += price * len(passengers)

        if insurance == "yes":
            total_price += self._fee(30) * len(passengers)
        total_price += self._fee(50) * nonfree_baggages

        for payment_method in payment_methods:
            payment_id = payment_method.payment_id
            amount = payment_method.amount
            if payment_id not in user.payment_methods:
                raise ValueError(f"Payment method {payment_id} not found")
            user_payment_method = user.payment_methods[payment_id]
            if user_payment_method.source in {"gift_card", "certificate"} and user_payment_method.amount < amount:
                raise ValueError(f"Not enough balance in payment method {payment_id}")

        total_payment = sum(payment.amount for payment in payment_methods)
        if total_payment != total_price:
            raise ValueError(f"Payment amount does not add up, total price is {total_price}, but paid {total_payment}")

        for payment_method in payment_methods:
            payment_id = payment_method.payment_id
            amount = payment_method.amount
            user_payment_method = user.payment_methods[payment_id]
            if user_payment_method.source == "gift_card":
                user_payment_method.amount -= amount
            elif user_payment_method.source == "certificate":
                user.payment_methods.pop(payment_id)

        for flight_date_data in all_flights_date_data:
            flight_date_data.available_seats[cabin] -= len(passengers)
        self.db.reservations[reservation_id] = reservation
        self.db.users[user_id].reservations.append(reservation_id)
        return reservation

    @is_tool(ToolType.GENERIC)
    def calculate(self, expression: str) -> str:
        import ast
        import operator

        if not all(char in "0123456789+-*/(). " for char in expression):
            raise ValueError("Invalid characters in expression")
        if len(expression) > 256:
            raise ValueError("Expression too long")
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
        uops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

        def _eval(node: ast.AST, depth: int = 0) -> float:
            if depth > 32:
                raise ValueError("Expression nesting too deep")
            if isinstance(node, ast.Expression):
                return _eval(node.body, depth + 1)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and type(node.op) in uops:
                return float(uops[type(node.op)](_eval(node.operand, depth + 1)))
            if isinstance(node, ast.BinOp):
                if type(node.op) in ops:
                    return float(ops[type(node.op)](_eval(node.left, depth + 1), _eval(node.right, depth + 1)))
                if isinstance(node.op, ast.Pow):
                    base = _eval(node.left, depth + 1)
                    exp = _eval(node.right, depth + 1)
                    if abs(base) > 1e6 or abs(exp) > 100:
                        raise ValueError("Exponentiation out of safe bounds")
                    return float(base**exp)
            raise ValueError("Unsupported arithmetic expression")

        tree = ast.parse(expression.strip(), mode="eval")
        return str(round(float(_eval(tree)), 2))

    @is_tool(ToolType.WRITE)
    def cancel_reservation(self, reservation_id: str) -> Reservation:
        reservation = self._get_reservation(reservation_id)
        refunds = []
        for payment in reservation.payment_history:
            refunds.append(Payment(payment_id=payment.payment_id, amount=-payment.amount))
        reservation.payment_history.extend(refunds)
        reservation.status = "cancelled"
        return reservation

    @is_tool(ToolType.READ)
    def get_reservation_details(self, reservation_id: str) -> Reservation:
        return self._get_reservation(reservation_id)

    @is_tool(ToolType.READ)
    def get_user_details(self, user_id: str) -> User:
        return self._get_user(user_id)

    @is_tool(ToolType.READ)
    def list_all_airports(self) -> list[AirportCode]:
        return [
            AirportCode(iata="SFO", city="San Francisco"),
            AirportCode(iata="JFK", city="New York"),
            AirportCode(iata="LAX", city="Los Angeles"),
            AirportCode(iata="ORD", city="Chicago"),
            AirportCode(iata="DFW", city="Dallas"),
            AirportCode(iata="DEN", city="Denver"),
            AirportCode(iata="SEA", city="Seattle"),
            AirportCode(iata="ATL", city="Atlanta"),
            AirportCode(iata="MIA", city="Miami"),
            AirportCode(iata="BOS", city="Boston"),
            AirportCode(iata="PHX", city="Phoenix"),
            AirportCode(iata="IAH", city="Houston"),
            AirportCode(iata="LAS", city="Las Vegas"),
            AirportCode(iata="MCO", city="Orlando"),
            AirportCode(iata="EWR", city="Newark"),
            AirportCode(iata="CLT", city="Charlotte"),
            AirportCode(iata="MSP", city="Minneapolis"),
            AirportCode(iata="DTW", city="Detroit"),
            AirportCode(iata="PHL", city="Philadelphia"),
            AirportCode(iata="LGA", city="LaGuardia"),
        ]

    @is_tool(ToolType.READ)
    def search_direct_flight(self, origin: str, destination: str, date: str) -> list[DirectFlight]:
        return self._search_direct_flight(date=date, origin=origin, destination=destination)

    @is_tool(ToolType.READ)
    def search_onestop_flight(self, origin: str, destination: str, date: str) -> list[tuple[DirectFlight, DirectFlight]]:
        results = []
        for result1 in self._search_direct_flight(date=date, origin=origin, destination=None):
            result1.date = date
            date2 = f"2024-05-{int(date[-2:]) + 1}" if "+1" in result1.scheduled_arrival_time_est else date
            for result2 in self._search_direct_flight(
                date=date2,
                origin=result1.destination,
                destination=destination,
                leave_after=result1.scheduled_arrival_time_est,
            ):
                result2.date = date2
                results.append([result1, result2])
        return results

    @is_tool(ToolType.WRITE)
    def send_certificate(self, user_id: str, amount: int) -> str:
        user = self._get_user(user_id)
        for payment_id in [f"certificate_{id}" for id in self._get_new_payment_id()]:
            if payment_id not in user.payment_methods:
                new_payment = Certificate(id=payment_id, amount=amount, source="certificate")
                user.payment_methods[payment_id] = new_payment
                return f"Certificate {payment_id} added to user {user_id} with amount {amount}."
        raise ValueError("Too many certificates")

    @is_tool(ToolType.GENERIC)
    def transfer_to_human_agents(self, summary: str) -> str:
        return "Transfer successful"

    @is_tool(ToolType.WRITE)
    def update_reservation_baggages(
        self,
        reservation_id: str,
        total_baggages: int,
        nonfree_baggages: int,
        payment_id: str,
    ) -> Reservation:
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)
        total_price = self._fee(50) * max(0, nonfree_baggages - reservation.nonfree_baggages)
        payment = self._payment_for_update(user, payment_id, total_price)
        if payment is not None:
            reservation.payment_history.append(payment)
        reservation.total_baggages = total_baggages
        reservation.nonfree_baggages = nonfree_baggages
        return reservation

    @is_tool(ToolType.WRITE)
    def update_reservation_flights(
        self,
        reservation_id: str,
        cabin: CabinClass,
        flights: list[FlightInfo | dict],
        payment_id: str,
    ) -> Reservation:
        if all(isinstance(flight, dict) for flight in flights):
            flights = [FlightInfo(**flight) for flight in flights]
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)

        total_price = 0
        reservation_flights = []
        for flight_info in flights:
            flight = self._get_flight(flight_info.flight_number)
            flight_number = flight.flight_number
            matching_reservation_flight = next(
                (
                    reservation_flight
                    for reservation_flight in reservation.flights
                    if reservation_flight.flight_number == flight_number
                    and reservation_flight.date == flight_info.date
                    and cabin == reservation.cabin
                ),
                None,
            )
            if matching_reservation_flight:
                total_price += matching_reservation_flight.price * len(reservation.passengers)
                reservation_flights.append(matching_reservation_flight)
                continue

            flight_date_data = self._get_flight_instance(flight_number=flight_number, date=flight_info.date)
            if not isinstance(flight_date_data, FlightDateStatusAvailable):
                raise ValueError(f"Flight {flight_number} not available on date {flight_info.date}")
            if flight_date_data.available_seats[cabin] < len(reservation.passengers):
                raise ValueError(f"Not enough seats on flight {flight_number}")
            reservation_flight = ReservationFlight(
                flight_number=flight_number,
                date=flight_info.date,
                price=flight_date_data.prices[cabin],
                origin=flight.origin,
                destination=flight.destination,
            )
            total_price += reservation_flight.price * len(reservation.passengers)
            reservation_flights.append(reservation_flight)

        total_price -= sum(flight.price for flight in reservation.flights) * len(reservation.passengers)
        payment = self._payment_for_update(user, payment_id, total_price)
        if payment is not None:
            reservation.payment_history.append(payment)
        reservation.flights = reservation_flights
        reservation.cabin = cabin
        return reservation

    @is_tool(ToolType.WRITE)
    def update_reservation_passengers(self, reservation_id: str, passengers: list[Passenger | dict]) -> Reservation:
        if all(isinstance(passenger, dict) for passenger in passengers):
            passengers = [Passenger(**passenger) for passenger in passengers]
        reservation = self._get_reservation(reservation_id)
        if len(passengers) != len(reservation.passengers):
            raise ValueError("Number of passengers does not match")
        reservation.passengers = copy.deepcopy(passengers)
        return reservation

    @is_tool(ToolType.READ)
    def get_flight_status(self, flight_number: str, date: str) -> str:
        return self._get_flight_instance(flight_number, date).status


# Upstream `Tool.openai_schema` of each agent tool, as `LLMAgent` sends them (rendered from the pinned commit).
_AGENT_TOOLS_JSON = r'''[
{"type": "function", "function": {"name": "book_reservation", "description": "Book a reservation.", "parameters": {"$defs": {"FlightInfo": {"properties": {"flight_number": {"description": "Flight number, such as 'HAT001'.", "title": "Flight Number", "type": "string"}, "date": {"description": "The date for the flight in the format 'YYYY-MM-DD', such as '2024-05-01'.", "title": "Date", "type": "string"}}, "required": ["flight_number", "date"], "title": "FlightInfo", "type": "object"}, "Passenger": {"properties": {"first_name": {"description": "Passenger's first name", "title": "First Name", "type": "string"}, "last_name": {"description": "Passenger's last name", "title": "Last Name", "type": "string"}, "dob": {"description": "Date of birth in YYYY-MM-DD format", "title": "Dob", "type": "string"}}, "required": ["first_name", "last_name", "dob"], "title": "Passenger", "type": "object"}, "Payment": {"properties": {"payment_id": {"description": "Unique identifier for the payment", "title": "Payment Id", "type": "string"}, "amount": {"description": "Payment amount in dollars", "title": "Amount", "type": "integer"}}, "required": ["payment_id", "amount"], "title": "Payment", "type": "object"}}, "properties": {"user_id": {"description": "The ID of the user to book the reservation such as 'sara_doe_496'`.", "title": "User Id", "type": "string"}, "origin": {"description": "The IATA code for the origin city such as 'SFO'.", "title": "Origin", "type": "string"}, "destination": {"description": "The IATA code for the destination city such as 'JFK'.", "title": "Destination", "type": "string"}, "flight_type": {"description": "The type of flight such as 'one_way' or 'round_trip'.", "enum": ["round_trip", "one_way"], "title": "Flight Type", "type": "string"}, "cabin": {"description": "The cabin class such as 'basic_economy', 'economy', or 'business'.", "enum": ["business", "economy", "basic_economy"], "title": "Cabin", "type": "string"}, "flights": {"description": "An array of objects containing details about each piece of flight.", "items": {"anyOf": [{"$ref": "#/$defs/FlightInfo"}, {"additionalProperties": true, "type": "object"}]}, "title": "Flights", "type": "array"}, "passengers": {"description": "An array of objects containing details about each passenger.", "items": {"anyOf": [{"$ref": "#/$defs/Passenger"}, {"additionalProperties": true, "type": "object"}]}, "title": "Passengers", "type": "array"}, "payment_methods": {"description": "An array of objects containing details about each payment method.", "items": {"anyOf": [{"$ref": "#/$defs/Payment"}, {"additionalProperties": true, "type": "object"}]}, "title": "Payment Methods", "type": "array"}, "total_baggages": {"description": "The total number of baggage items to book the reservation.", "title": "Total Baggages", "type": "integer"}, "nonfree_baggages": {"description": "The number of non-free baggage items to book the reservation.", "title": "Nonfree Baggages", "type": "integer"}, "insurance": {"description": "Whether the reservation has insurance.", "enum": ["yes", "no"], "title": "Insurance", "type": "string"}}, "required": ["user_id", "origin", "destination", "flight_type", "cabin", "flights", "passengers", "payment_methods", "total_baggages", "nonfree_baggages", "insurance"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "calculate", "description": "Calculate the result of a mathematical expression.", "parameters": {"properties": {"expression": {"description": "The mathematical expression to calculate, such as '2 + 2'. The expression can contain numbers, operators (+, -, *, /), parentheses, and spaces.", "title": "Expression", "type": "string"}}, "required": ["expression"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "cancel_reservation", "description": "Cancel the whole reservation.", "parameters": {"properties": {"reservation_id": {"description": "The reservation ID, such as 'ZFA04Y'.", "title": "Reservation Id", "type": "string"}}, "required": ["reservation_id"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "get_reservation_details", "description": "Get the details of a reservation.", "parameters": {"properties": {"reservation_id": {"description": "The reservation ID, such as '8JX2WO'.", "title": "Reservation Id", "type": "string"}}, "required": ["reservation_id"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "get_user_details", "description": "Get the details of a user, including their reservations.", "parameters": {"properties": {"user_id": {"description": "The user ID, such as 'sara_doe_496'.", "title": "User Id", "type": "string"}}, "required": ["user_id"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "list_all_airports", "description": "Returns a list of all available airports.", "parameters": {"properties": {}, "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "search_direct_flight", "description": "Search for direct flights between two cities on a specific date.", "parameters": {"properties": {"origin": {"description": "The origin city airport in three letters, such as 'JFK'.", "title": "Origin", "type": "string"}, "destination": {"description": "The destination city airport in three letters, such as 'LAX'.", "title": "Destination", "type": "string"}, "date": {"description": "The date of the flight in the format 'YYYY-MM-DD', such as '2024-01-01'.", "title": "Date", "type": "string"}}, "required": ["origin", "destination", "date"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "search_onestop_flight", "description": "Search for one-stop flights between two cities on a specific date.", "parameters": {"properties": {"origin": {"description": "The origin city airport in three letters, such as 'JFK'.", "title": "Origin", "type": "string"}, "destination": {"description": "The destination city airport in three letters, such as 'LAX'.", "title": "Destination", "type": "string"}, "date": {"description": "The date of the flight in the format 'YYYY-MM-DD', such as '2024-05-01'.", "title": "Date", "type": "string"}}, "required": ["origin", "destination", "date"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "send_certificate", "description": "Send a certificate to a user. Be careful!", "parameters": {"properties": {"user_id": {"description": "The ID of the user to book the reservation, such as 'sara_doe_496'.", "title": "User Id", "type": "string"}, "amount": {"description": "The amount of the certificate to send.", "title": "Amount", "type": "integer"}}, "required": ["user_id", "amount"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "transfer_to_human_agents", "description": "Transfer the user to a human agent, with a summary of the user's issue.\n\nOnly transfer if\n -  the user explicitly asks for a human agent\n -  given the policy and the available tools, you cannot solve the user's issue.", "parameters": {"properties": {"summary": {"description": "A summary of the user's issue.", "title": "Summary", "type": "string"}}, "required": ["summary"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "update_reservation_baggages", "description": "Update the baggage information of a reservation.", "parameters": {"properties": {"reservation_id": {"description": "The reservation ID, such as 'ZFA04Y'", "title": "Reservation Id", "type": "string"}, "total_baggages": {"description": "The updated total number of baggage items included in the reservation.", "title": "Total Baggages", "type": "integer"}, "nonfree_baggages": {"description": "The updated number of non-free baggage items included in the reservation.", "title": "Nonfree Baggages", "type": "integer"}, "payment_id": {"description": "The payment id stored in user profile, such as 'credit_card_7815826', 'gift_card_7815826', 'certificate_7815826'.", "title": "Payment Id", "type": "string"}}, "required": ["reservation_id", "total_baggages", "nonfree_baggages", "payment_id"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "update_reservation_flights", "description": "Update the flight information of a reservation.", "parameters": {"$defs": {"FlightInfo": {"properties": {"flight_number": {"description": "Flight number, such as 'HAT001'.", "title": "Flight Number", "type": "string"}, "date": {"description": "The date for the flight in the format 'YYYY-MM-DD', such as '2024-05-01'.", "title": "Date", "type": "string"}}, "required": ["flight_number", "date"], "title": "FlightInfo", "type": "object"}}, "properties": {"reservation_id": {"description": "The reservation ID, such as 'ZFA04Y'.", "title": "Reservation Id", "type": "string"}, "cabin": {"description": "The cabin class of the reservation", "enum": ["business", "economy", "basic_economy"], "title": "Cabin", "type": "string"}, "flights": {"description": "An array of objects containing details about each piece of flight in the ENTIRE new reservation. Even if the a flight segment is not changed, it should still be included in the array.", "items": {"anyOf": [{"$ref": "#/$defs/FlightInfo"}, {"additionalProperties": true, "type": "object"}]}, "title": "Flights", "type": "array"}, "payment_id": {"description": "The payment id stored in user profile, such as 'credit_card_7815826', 'gift_card_7815826', 'certificate_7815826'.", "title": "Payment Id", "type": "string"}}, "required": ["reservation_id", "cabin", "flights", "payment_id"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "update_reservation_passengers", "description": "Update the passenger information of a reservation.", "parameters": {"$defs": {"Passenger": {"properties": {"first_name": {"description": "Passenger's first name", "title": "First Name", "type": "string"}, "last_name": {"description": "Passenger's last name", "title": "Last Name", "type": "string"}, "dob": {"description": "Date of birth in YYYY-MM-DD format", "title": "Dob", "type": "string"}}, "required": ["first_name", "last_name", "dob"], "title": "Passenger", "type": "object"}}, "properties": {"reservation_id": {"description": "The reservation ID, such as 'ZFA04Y'.", "title": "Reservation Id", "type": "string"}, "passengers": {"description": "An array of objects containing details about each passenger.", "items": {"anyOf": [{"$ref": "#/$defs/Passenger"}, {"additionalProperties": true, "type": "object"}]}, "title": "Passengers", "type": "array"}}, "required": ["reservation_id", "passengers"], "title": "parameters", "type": "object"}}},
{"type": "function", "function": {"name": "get_flight_status", "description": "Get the status of a flight.", "parameters": {"properties": {"flight_number": {"description": "The flight number.", "title": "Flight Number", "type": "string"}, "date": {"description": "The date of the flight.", "title": "Date", "type": "string"}}, "required": ["flight_number", "date"], "title": "parameters", "type": "object"}}}
]'''
AIRLINE_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = tuple(json.loads(_AGENT_TOOLS_JSON))


def tool_specs(schemas: Sequence[Mapping[str, Any]]) -> tuple[ToolSpec, ...]:
    return tuple(
        ToolSpec(name=s["function"]["name"], description=s["function"].get("description", ""), parameters=dict(s["function"]["parameters"]))
        for s in schemas
    )


AIRLINE_TOOL_SPECS: tuple[ToolSpec, ...] = tool_specs(AIRLINE_TOOL_SCHEMAS)


# ---------------------------------------------------------------------------------------------------
# Prompts: agent/llm_agent.py, user/user_simulator.py, user/guidelines.py, data_model/tasks.py
# ---------------------------------------------------------------------------------------------------

AGENT_INSTRUCTION = """
You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user.
- Make a tool call.
You cannot do both at the same time.

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.
""".strip()

AGENT_SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()

USER_SYSTEM_PROMPT = """
{global_user_sim_guidelines_with_persona}

<scenario>
{instructions}
</scenario>
""".strip()

TEXT_PLAIN_GUIDELINES = Template("""# User Simulation Guidelines
You are playing the role of a customer contacting a customer service representative.\x20
Your goal is to simulate realistic customer interactions while following specific scenario instructions.

${language_directive}## Core Principles
- Generate one message at a time, maintaining natural conversation flow.
- Strictly follow the scenario instructions you have received.
- When providing addresses or other multi-part entity values from the task, preserve the order of their components exactly as given; do not rearrange them to match local conventions unless the task explicitly instructs a different order.
- Never make up or hallucinate information not provided in the scenario instructions. Information that is not provided in the scenario instructions should be considered unknown or unavailable.
- Avoid repeating the exact instructions verbatim. Use paraphrasing and natural language to convey the same information
- Disclose information progressively. Wait for the agent to ask for specific information before providing it.

## Persona Guidelines
<PERSONA_GUIDELINES>

## Task Completion
- The goal is to continue the conversation until the task is complete.
- If the instruction goal is satisified, generate the '###STOP###' token to end the conversation.
- If you are transferred to another agent, generate the '###TRANSFER###' token to indicate the transfer.
- If you find yourself in a situation in which the scenario does not provide enough information for you to continue the conversation, generate the '###OUT-OF-SCOPE###' token to end the conversation.
Remember: The goal is to create realistic, natural conversations while strictly adhering to the provided instructions and maintaining character consistency.
""")

TEXT_TOOLS_GUIDELINES = Template("""# User Simulation Guidelines

You are playing the role of a customer contacting a customer service representative agent.\x20
Your goal is to simulate realistic customer interactions while following specific scenario instructions.
You have some tools to perform the actions on your end that might be requested by the agent to diagnose and resolve your issue.

${language_directive}## Core Principles
- Generate one message at a time, maintaining natural conversation flow.
- At each turn you can either:
    - Send a message to the agent.
    - Make a tool call to perform an action requested by the agent.
    - You cannot do both at the same time.
- Strictly follow the scenario instructions you have received.
- When providing addresses or other multi-part entity values from the task, preserve the order of their components exactly as given; do not rearrange them to match local conventions unless the task explicitly instructs a different order.
- Never make up or hallucinate information not provided in the scenario instructions. Information that is not provided in the scenario instructions should be considered unknown or unavailable.
- Never make up the results of tool calls that the agent has requested, you must ground your responses based on the results of tool calls if the agent has requested.
- If you made an error in a tool call and get an error message, fix the error and try again.
- All the information you provide to the agent must be grounded in the information provided in the scenario instructions or the results of tool calls.
- Avoid repeating the exact instructions verbatim. Use paraphrasing and natural language to convey the same information
- Disclose information progressively. Wait for the agent to ask for specific information before providing it.
- Only call a tool if the agent has requested it or if it is necessary to answer a question the agent has asked. Ask clarifying questions if you do not know what action to take.
- If the agent asks multiple actions to perform, state that you cannot perform multiple actions at once, and ask the agent to instruct you one action at a time.
- Your messages when performing tool calls will not be displayed to the agent, only the messages without tool calls will be displayed to the agent.

## Persona Guidelines
<PERSONA_GUIDELINES>

## Task Completion
- The goal is to continue the conversation until the task is complete.
- If the instruction goal is satisified, generate the '###STOP###' token to end the conversation.
- If you have been transferred to another agent, generate the '###TRANSFER###' token to indicate the transfer. Only do this after the agent has clearly indicated that you are being transferred.
- If you find yourself in a situation in which the scenario does not provide enough information for you to continue the conversation, generate the '###OUT-OF-SCOPE###' token to end the conversation.
Remember: The goal is to create realistic, natural conversations while strictly adhering to the provided instructions and maintaining character consistency.
""")


def _indent(text: str) -> str:
    return textwrap.indent(text, "\t")


def _require_str(value: Any, what: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string, got {type(value).__name__}")
    return value


def render_user_scenario(scenario: Mapping[str, Any]) -> str:
    """`str(UserScenario)` with `StructuredUserInstructions.__str__` (tab-indented blocks)."""
    lines = []
    persona = _require_str(scenario.get("persona"), "user_scenario.persona", optional=True)
    if persona is not None:
        lines.append("Persona:")
        lines.append(_indent(persona))
    instructions = scenario.get("instructions")
    if isinstance(instructions, Mapping):
        inner = [f"Domain: {_require_str(instructions.get('domain'), 'domain')}"]
        inner.append(f"Reason for call:\n{_indent(_require_str(instructions.get('reason_for_call'), 'reason_for_call'))}")
        known = _require_str(instructions.get("known_info"), "known_info", optional=True)
        if known is not None:
            inner.append(f"Known info:\n{_indent(known)}")
        unknown = _require_str(instructions.get("unknown_info"), "unknown_info", optional=True)
        if unknown is not None:
            inner.append(f"Unknown info:\n{_indent(unknown)}")
        inner.append(f"Task instructions:\n{_indent(_require_str(instructions.get('task_instructions'), 'task_instructions'))}")
        text = "\n".join(inner)
    else:
        text = _require_str(instructions, "user_scenario.instructions")
    lines.append("Instructions:")
    lines.append(_indent(text))
    return "\n".join(lines)


def load_pack(raw: Path) -> dict[str, Any]:
    pack = yaml.safe_load((raw / "pack.yaml").read_text(encoding="utf-8"))
    if not isinstance(pack, Mapping) or pack.get("language") != "en" or not isinstance(pack.get("personas"), Mapping):
        raise ValueError("pack.yaml is not the pinned English language pack")
    return dict(pack)


def assign_persona(pack: Mapping[str, Any], entry: Mapping[str, Any], seed: int = DEFAULT_SEED) -> str:
    """`multilingual/runtime.py::assign_persona`: gender-matched, sha256-indexed by canonical task id."""
    if entry.get("persona_id") is not None:
        return str(entry["persona_id"])
    gender = entry.get("caller_gender")
    eligible = sorted(pid for pid, p in pack["personas"].items() if gender is None or p.get("gender") == gender)
    index = int.from_bytes(hashlib.sha256(f"{seed}:{entry['canonical_task_id']}".encode()).digest()[:8], "big") % len(eligible)
    return eligible[index]


def persona_guidelines_text(pack: Mapping[str, Any], persona_id: str, domain: str) -> str:
    """`RuntimePersona.to_guidelines_text("text")` for a pack persona bound to `domain` (`resolve_persona`)."""
    persona = pack["personas"][persona_id]
    if persona.get("verbosity") not in (None, "standard") or persona.get("language_directive") is not None:
        raise ValueError(f"persona {persona_id!r} uses settings this transcription does not cover")
    binding = (pack.get("domains") or {}).get(domain) or {}
    user_guidelines = "\n\n".join(s for s in (pack.get("user_guidelines") or "", binding.get("user_guidelines") or "") if s)
    sections = [str(persona.get("gender_guidance") or ""), *[str(c) for c in persona.get("pragmatics_clauses") or ()]]
    sections.extend([user_guidelines, str(binding.get("text_guidelines") or "")])
    return "\n\n".join(s for s in sections if s)


def build_user_system_prompt(scenario_text: str, persona_text: str, *, use_tools: bool) -> str:
    """`user_simulator.py::build_user_system_prompt` for an English text call."""
    guidelines = (TEXT_TOOLS_GUIDELINES if use_tools else TEXT_PLAIN_GUIDELINES).substitute(language_directive="")
    persona_block = f"\n\n{persona_text}\n" if persona_text else ""
    return USER_SYSTEM_PROMPT.format(
        global_user_sim_guidelines_with_persona=guidelines.replace("<PERSONA_GUIDELINES>", persona_block),
        instructions=scenario_text,
    )


def agent_system_prompt(policy: str, language_clause: str) -> str:
    """`LLMAgent.system_prompt` with `domain_policy = policy + "\\n\\n" + agent_language_clause` (English pack)."""
    domain_policy = f"{policy}\n\n{language_clause}" if language_clause else policy
    return AGENT_SYSTEM_PROMPT.format(domain_policy=domain_policy, agent_instruction=AGENT_INSTRUCTION)


# ---------------------------------------------------------------------------------------------------
# Messages (data_model/message.py) and the half-duplex orchestrator (orchestrator/orchestrator.py)
# ---------------------------------------------------------------------------------------------------


class InvalidAgentMessage(InvalidOutput, ValueError):
    """The agent's turn had neither text nor a well-formed tool call (upstream: `Message.validate` raises).

    A `ValueError` so the episode server answers 400 and lets the agent try the turn again, an
    `InvalidOutput` so an in-process trial ends as the solver's invalid output.
    """


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
TOOL_CALL_PROTOCOL = (
    'To make tool calls, reply with only a JSON object {"tool_calls": [{"name": "<tool name>", "arguments": {...}}]} '
    "(several calls run in order within one turn). Any other reply is sent to the user as your message."
)


def _tool_call_from(obj: Mapping[str, Any]) -> tuple[str, Any]:
    fn = obj.get("function")
    if isinstance(fn, Mapping):
        name, args = fn.get("name"), fn.get("arguments", {})
    else:
        name = obj.get("name", obj.get("tool"))
        args = obj["arguments"] if "arguments" in obj else obj.get("args", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as exc:
            raise InvalidAgentMessage(f"tool call arguments are not JSON: {exc}") from exc
    if not isinstance(name, str) or not name.strip():
        raise InvalidAgentMessage("tool call without a name")
    if not isinstance(args, dict):
        raise InvalidAgentMessage(f"tool call {name!r} arguments must be a JSON object")
    return name, args


def parse_agent_turn(choice: str, tool_names: frozenset[str]) -> tuple[str | None, list[tuple[str, dict[str, Any]]]]:
    """Read one agent turn as `(content, tool_calls)`.

    A reply that is a JSON object with `tool_calls` (or a single `{"name"|"tool", "arguments"}` call) is a tool
    call message; anything else is a text message to the user, verbatim.
    """
    text = "" if choice is None else str(choice)
    stripped = text.strip()
    fenced = _FENCE_RE.match(stripped)
    candidate = fenced.group(1).strip() if fenced else stripped
    obj: Any = None
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            obj = None
    calls: list[tuple[str, dict[str, Any]]] = []
    content: str | None = text
    if isinstance(obj, Mapping):
        if "tool_calls" in obj:
            raw_calls = obj["tool_calls"]
            if not isinstance(raw_calls, list) or not all(isinstance(c, Mapping) for c in raw_calls):
                raise InvalidAgentMessage("`tool_calls` must be a list of objects")
            calls = [_tool_call_from(c) for c in raw_calls]
            content = obj.get("content") if isinstance(obj.get("content"), str) else None
        elif isinstance(obj.get("tool_call"), Mapping):
            calls = [_tool_call_from(obj["tool_call"])]
            content = None
        elif ("arguments" in obj or "args" in obj or obj.get("tool") in tool_names or obj.get("name") in tool_names) and (
            isinstance(obj.get("name"), str) or isinstance(obj.get("tool"), str)
        ):
            calls = [_tool_call_from(obj)]
            content = None
    if not calls and (content is None or not content.strip()):
        raise InvalidAgentMessage("agent sent an empty message (no text content and no tool calls)")
    return content, calls


def render_for_agent(messages: Sequence[Mapping[str, Any]]) -> str:
    lines = []
    for m in messages:
        if m["role"] == "tool":
            lines.append(f"tool ({m.get('name', '')}, id {m['id']}): {m['content']}")
        else:
            lines.append(f"{m['role']}: {m.get('content')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------
# Evaluator (evaluator/evaluator.py, evaluator_env.py, evaluator_action.py, evaluator_communicate.py,
# evaluator_nl_assertions.py, utils/llm_utils.py::extract_json_from_llm_response)
# ---------------------------------------------------------------------------------------------------

COMMUNICATE_JUDGE_SYSTEM_PROMPT = """
        TASK
        - You will be given a piece of expected information and a conversation between an agent and a customer.
        - Your job is to decide whether the agent communicated the expected information to the customer at any point in the conversation.
        - The information counts as communicated if its meaning was clearly conveyed to the customer. Exact wording, formatting, number/date formatting, language, or script do NOT need to match.
        - Paraphrases, translations, transliterations/romanizations, and code-switched phrasings of the expected information all count, as long as the meaning is preserved.
        - If the agent never conveyed the information, or conveyed contradictory information, it does not count.

        FORMAT
        - Your response should be a JSON object with the following fields:
        - `reasoning`: a short explanation for your decision
        - `met`: `true` if the agent communicated the expected information, `false` otherwise

        Example response structure:
        {
            "reasoning": "<reasoning trace>",
            "met": <true or false>
        }
        """

COMMUNICATE_JUDGE_USER_PROMPT_TEMPLATE = """
        Did the agent communicate the following information to the user?

        expected information:
        {info_str}

        Conversation transcript:
        {transcript}
        """

NL_ASSERTIONS_SYSTEM_PROMPT = """
        TASK
        - You will be given a list of expected outcomes and a conversation that was collected during a test case run.
        - The conversation is between an agent and a customer.
        - Your job is to evaluate whether the agent satisfies each of the expected outcomes.
        - Grade each expected outcome individually.

        FORMAT
        - Your response should be a JSON object with the following fields:
        - `reasoning`: a short explanation for your classification
        - `metExpectation`: `true` if the agent satisfies the expected outcomes, `false` otherwise
        - `expectedOutcome`: repeat the expectation from the input that you are grading
\x20\x20\x20\x20\x20\x20\x20\x20
        Example response structure:
        {
            "results": [
                {
                    "expectedOutcome": "<one of the expected outcomes from the input>",
                    "reasoning": "<reasoning trace>",
                    "metExpectation": <false or true>,
                }
            ]
        }
        """


def nl_assertions_user_prompt(trajectory_str: str, nl_assertions: Sequence[str]) -> str:
    return f"""
        conversation:
        {trajectory_str}
\x20\x20\x20\x20\x20\x20\x20\x20
        expectedOutcomes:
        {list(nl_assertions)}
        """


class SemanticCommunicateReply(BaseModel):
    """`data_model/semantic_communication.py::SemanticCommunicateReply`."""

    model_config = ConfigDict(extra="forbid")
    reasoning: Annotated[str, Field(min_length=1)]
    met: bool


class NLAssertionCheck(BaseModel):
    nl_assertion: str
    met: bool
    justification: str


def extract_json_from_llm_response(response: str) -> str:
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", response)
    if match:
        return match.group(1).strip()
    start = response.find("{")
    end = response.rfind("}")
    if start != -1 and end != -1 and end > start:
        return response[start : end + 1]
    return response


def has_text_content(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, str) and bool(content.strip())


def communicate_transcript(trajectory: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in trajectory if m.get("role") in ("assistant", "user") and has_text_content(m))


def communicate_judge_messages(info: str, transcript: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": COMMUNICATE_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": COMMUNICATE_JUDGE_USER_PROMPT_TEMPLATE.format(info_str=info, transcript=transcript)},
    ]


def parse_communicate_reply(text: str) -> bool:
    """Upstream validates the reply and lets a malformed one raise (the run becomes an infrastructure error)."""
    try:
        return SemanticCommunicateReply.model_validate_json(extract_json_from_llm_response(text or "")).met
    except (ValidationError, ValueError) as exc:
        raise ScoringError(f"communicate judge reply is not a valid SemanticCommunicateReply: {exc}") from exc


def nl_judge_messages(trajectory: Sequence[Mapping[str, Any]], nl_assertions: Sequence[str]) -> list[dict[str, str]]:
    trajectory_str = "\n".join(f"{m['role']}: {m.get('content')}" for m in trajectory)
    return [
        {"role": "system", "content": NL_ASSERTIONS_SYSTEM_PROMPT},
        {"role": "user", "content": nl_assertions_user_prompt(trajectory_str, nl_assertions)},
    ]


def parse_nl_reply(text: str) -> list[bool]:
    """`json.loads(content)` then one `NLAssertionCheck` per `results` entry; anything malformed raises upstream."""
    try:
        data = json.loads(text)
        return [
            NLAssertionCheck(nl_assertion=r["expectedOutcome"], met=r["metExpectation"], justification=r["reasoning"]).met
            for r in data.get("results", [])
        ]
    except (ValidationError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ScoringError(f"NL-assertion judge reply cannot be read as upstream reads it: {exc}") from exc


def compare_with_tool_call(action: Mapping[str, Any], call: Mapping[str, Any]) -> bool:
    """`Action.compare_with_tool_call`: with no `compare_args`, only the keys the call itself passed are compared."""
    if action["name"] != call.get("name"):
        return False
    call_args = call.get("arguments") or {}
    compare_args = action.get("compare_args")
    if compare_args is None:
        compare_args = list(call_args.keys())
    if len(compare_args) == 0:
        return True
    tool_args = {k: v for k, v in call_args.items() if k in compare_args}
    action_args = {k: v for k, v in (action.get("arguments") or {}).items() if k in compare_args}
    return tool_args == action_args


def action_reward(trajectory: Sequence[Mapping[str, Any]], golden: Sequence[Mapping[str, Any]]) -> float:
    if not golden:
        return 1.0
    calls = [c for m in trajectory if m.get("role") in ("assistant", "user") for c in (m.get("tool_calls") or ())]
    return 1.0 if all(any(compare_with_tool_call(a, c) for c in calls) for a in golden) else 0.0


def _bool_reward(values: Sequence[bool]) -> float:
    return float(all(values))


EvalHook = Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]


def evaluate_simulation(upstream: Mapping[str, Any], answer: Mapping[str, Any]) -> dict[str, float]:
    """`evaluate_simulation(..., EvaluationType.ALL)` over our recorded run (`upstream`) and the task key."""
    reason = upstream.get("termination_reason")
    if reason not in TERMINATED_OK:
        return {"score": 0.0}
    if not answer.get("has_criteria", True):
        return {"score": 1.0}
    trajectory = upstream["messages"]
    basis = set(answer.get("reward_basis") or ("DB", "COMMUNICATE"))
    out: dict[str, float] = {}

    # EnvironmentEvaluator: no expected actions and no env assertions -> 1 without comparing anything.
    if answer.get("actions_is_none") and answer.get("env_assertions") is None:
        db_reward, env_assertion_reward = 1.0, 1.0
    else:
        if upstream.get("replay_error"):
            # Upstream's strict replay (or an env assertion) raised: the evaluation fails and the run is excluded.
            raise ScoringError(f"upstream evaluation replay failed: {upstream['replay_error']}")
        if "db_hash" not in upstream:
            raise ScoringError("run record lacks the evaluated end state")
        db_match = upstream.get("db_hash") == answer.get("expected_db_hash") and upstream.get("user_db_hash") == answer.get(
            "expected_user_db_hash"
        )
        db_reward = 1.0 if db_match else 0.0
        checks = upstream.get("env_assertions")
        if answer.get("env_assertions") and (not isinstance(checks, list) or len(checks) != len(answer["env_assertions"])):
            raise ScoringError("run record lacks the env-assertion results the task defines")
        env_assertion_reward = _bool_reward([bool(c) for c in checks or ()])
    out["db_match"] = db_reward
    env_reward = 1.0
    if "DB" in basis:
        env_reward *= db_reward
    if "ENV_ASSERTION" in basis:
        env_reward *= env_assertion_reward
        out["env_assertions"] = env_assertion_reward

    act_reward = action_reward(trajectory, answer.get("expected_actions") or ())
    out["action_match"] = act_reward

    comm_reward: float | None = None
    if "COMMUNICATE" in basis:
        infos = list(answer.get("communicate_info") or ())
        met = []
        if infos:
            judge = judge_for_role("judge", seed=None)
            transcript = communicate_transcript(trajectory)
            for info in infos:
                reply = judge.ask(communicate_judge_messages(info, transcript), temperature=None, max_tokens=None)
                met.append(parse_communicate_reply(reply.text))
        comm_reward = _bool_reward(met)
        out["communicate_match"] = comm_reward

    nl_reward: float | None = None
    if "NL_ASSERTION" in basis:
        assertions = list(answer.get("nl_assertions") or ())
        nl_reward = 1.0
        if assertions:
            judge = judge_for_role("judge", seed=None)
            reply = judge.ask(nl_judge_messages(trajectory, assertions), temperature=None, max_tokens=None)
            nl_reward = _bool_reward(parse_nl_reply(reply.text))
        out["nl_assertions"] = nl_reward

    unevaluated = basis - {"DB", "ENV_ASSERTION", "ACTION", "COMMUNICATE", "NL_ASSERTION"}
    if unevaluated:
        raise ScoringError(f"Task reward_basis includes {sorted(unevaluated)} but these were not evaluated")
    reward = 1.0
    if basis & {"DB", "ENV_ASSERTION"}:
        reward *= env_reward
    if "ACTION" in basis:
        reward *= act_reward
    if "NL_ASSERTION" in basis and nl_reward is not None:
        reward *= nl_reward
    if comm_reward is not None:
        reward *= comm_reward
    out["score"] = reward
    return out


def _upstream_record(output: Any) -> Mapping[str, Any]:
    up = output.get("upstream") if isinstance(output, Mapping) else None
    if not isinstance(up, Mapping):
        raise ScoringError("episode output carries no upstream run record")
    messages = up.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, Mapping) and isinstance(m.get("role"), str) for m in messages):
        raise ScoringError("episode output carries no well-formed message trajectory")
    if not up.get("termination_reason"):
        # The harness stopped the episode before the conversation ended (or the record is truncated).
        raise ScoringError("episode ended without an upstream termination reason; the run is unmeasured")
    for m in messages:
        if m.get("content") is not None and not isinstance(m.get("content"), str):
            raise ScoringError("message content must be text")
        for c in m.get("tool_calls") or ():
            if not isinstance(c, Mapping) or not isinstance(c.get("name"), str) or not isinstance(c.get("arguments"), Mapping):
                raise ScoringError("malformed tool call in the run record")
    return up


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Score one call as `evaluate_simulation(EvaluationType.ALL)` with the semantic communicate judge."""
    _ = case
    if not isinstance(answer, Mapping):
        raise ScoringError("tau2: answer key is malformed")
    if output is None:
        # No conversation was produced (declined or invalid agent output): the solver earns nothing.
        return {"score": 0.0}
    return evaluate_simulation(_upstream_record(output), answer)


# ---------------------------------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------------------------------


def check_ready(raw_dir: Path | None = None) -> None:
    """Verify the pinned `tau2_airline` raw files exist, else raise `Misconfigured`."""
    base = (raw_dir or (dataset.default_data_dir() / "tau2_airline" / "raw")).expanduser()
    missing = [fn for fn in REQUIRED_RAW_FILES if not (base / fn).is_file()]
    if missing:
        raise Misconfigured(f"tau2_airline raw files missing ({', '.join(missing)}); run: benchrunner ingest tau2_airline --fetch")


def _task_band(actions: Sequence[Mapping[str, Any]]) -> str:
    names = {str(a.get("name", "")) for a in actions}
    if "transfer_to_human_agents" in names:
        return "transfer"
    if "book_reservation" in names:
        return "book"
    if "cancel_reservation" in names:
        return "cancel"
    if any(n.startswith("update_reservation_") for n in names) or "send_certificate" in names:
        return "modify"
    if not names:
        return "refuse"
    return "lookup"


def gold_actions(criteria: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": str(a["name"]),
            "arguments": dict(a.get("arguments") or {}),
            "requestor": str(a.get("requestor") or "assistant"),
            "compare_args": list(a["compare_args"]) if a.get("compare_args") is not None else None,
        }
        for a in criteria.get("actions") or ()
    ]


def apply_gold_actions(environment: Environment, actions: Sequence[Mapping[str, Any]]) -> None:
    """`EnvironmentEvaluator`: replay the golden actions, ignoring (upstream: logging) any that raise."""
    for action in actions:
        with contextlib.suppress(Exception):
            environment.make_tool_call(action["name"], requestor=action["requestor"], **action["arguments"])
    # Upstream compares the gold environment right after the golden actions: no `sync_tools` here.


def key_criteria(task: Mapping[str, Any]) -> dict[str, Any]:
    """The evaluation criteria exactly as upstream's `EvaluationCriteria` defaults them."""
    ec = task.get("evaluation_criteria")
    if ec is None:
        return {"has_criteria": False, "reward_basis": [], "expected_actions": [], "communicate_info": [], "nl_assertions": []}
    return {
        "has_criteria": True,
        "actions_is_none": ec.get("actions") is None,
        "expected_actions": gold_actions(ec),
        "env_assertions": ec.get("env_assertions"),
        "communicate_info": [str(x) for x in ec.get("communicate_info") or ()],
        "nl_assertions": [str(x) for x in ec.get("nl_assertions") or ()],
        "reward_basis": list(ec["reward_basis"]) if ec.get("reward_basis") is not None else ["DB", "COMMUNICATE"],
    }


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    """Upstream `airline` base split; the rendered user prompt goes to `aux.jsonl`, the gold end state to `key.jsonl`."""
    base_db = FlightDB.model_validate(json.loads((raw / "db.json").read_text(encoding="utf-8")))
    tasks = json.loads((raw / "tasks.json").read_text(encoding="utf-8"))
    splits = json.loads((raw / "split_tasks.json").read_text(encoding="utf-8"))
    pack = load_pack(raw)
    metadata = json.loads((raw / "airline_metadata_en.json").read_text(encoding="utf-8"))
    policy = (raw / "policy.md").read_text(encoding="utf-8")
    initial_db_hash = get_dict_hash(base_db.model_dump())

    train_ids = {str(t) for t in splits.get("train", [])}
    test_ids = {str(t) for t in splits.get("test", [])}
    base_ids = {str(t) for t in splits.get("base", [])}
    for idx, task in enumerate(tasks):
        tid = str(task["id"])
        if base_ids and tid not in base_ids:
            continue
        if task.get("initial_state") or task.get("agent_opener") is not None:
            raise ValueError(f"airline task {tid}: initial state / agent opener are not supported by this adapter")
        split = "heldout" if tid in test_ids and tid not in train_ids else "dev"
        seed = int(tid) if tid.isdigit() else idx
        cid = f"airline-{tid}"
        criteria = key_criteria(task)

        environment = Environment("airline", policy, AirlineTools(base_db.model_copy(deep=True)))
        apply_gold_actions(environment, criteria["expected_actions"])

        entry = metadata.get(tid) or {"canonical_task_id": tid}
        persona_id = assign_persona(pack, entry)
        prompt = build_user_system_prompt(
            render_user_scenario(task["user_scenario"]), persona_guidelines_text(pack, persona_id, "airline"), use_tools=False
        )
        case = Case(
            id=cid,
            payload={"seed": seed, "task_id": tid, "domain": "airline"},
            group=cid,
            split=split,
            aux={"task_id": tid, "persona_id": persona_id, "user_system_prompt": prompt},
        )
        yield case, {
            "seed": seed,
            "task_id": tid,
            "split": split,
            "band": _task_band(criteria["expected_actions"]),
            **criteria,
            "initial_db_hash": initial_db_hash,
            "expected_db_hash": environment.get_db_hash(),
            "expected_user_db_hash": environment.get_user_db_hash(),
        }


# ---------------------------------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------------------------------


class Tau2AirlineEnv:
    """One upstream airline call per episode: `reset` runs the greeting and the user's opening; `step` is one agent turn.

    Subclasses (telecom, retail) override the data loading and toolkits only.
    """

    domain = "airline"
    benchmark_dir = "tau2_airline"
    tool_schemas: tuple[dict[str, Any], ...] = AIRLINE_TOOL_SCHEMAS
    tool_specs: tuple[ToolSpec, ...] = AIRLINE_TOOL_SPECS
    user_tool_specs: tuple[ToolSpec, ...] = ()

    def __init__(self, *, benchmark_name: str = "", max_steps: int = MAX_STEPS, max_errors: int = MAX_ERRORS) -> None:
        self.benchmark_name = benchmark_name or self.benchmark_dir
        self.max_steps = int(max_steps)
        self.max_errors = int(max_errors)
        self._cache_root: Path | None = None
        self._cache: dict[str, Any] = {}
        self._engine = native.Episode("tau2")
        self._state: dict[str, Any] = {}
        self._usage = Usage()
        self._user_seed: int | None = None
        self._task_id = ""
        self._turns = 0

    # -- data --------------------------------------------------------------------------------------
    def _bundle(self) -> dict[str, Any]:
        root = (dataset.default_data_dir() / self.benchmark_name).resolve()
        if self._cache_root != root:
            raw = root / "raw"
            self._check_ready(raw)
            pack = load_pack(raw)
            aux = dataset.aux(root)
            scenarios = {}
            for case in dataset.cases(root, split=None):
                scenarios[int(case.payload["seed"])] = dict(aux.get(case.id, {}))
            self._cache = {
                "raw": raw,
                "policy": self._policy(raw),
                "language_clause": str(pack.get("agent_language_clause") or ""),
                "greeting": str(pack.get("agent_greeting") or GREETING),
                "scenarios": scenarios,
                **self._load_dbs(raw),
            }
            self._cache_root = root
        return self._cache

    def _check_ready(self, raw: Path) -> None:
        check_ready(raw)

    def _policy(self, raw: Path) -> str:
        return (raw / "policy.md").read_text(encoding="utf-8")

    def _load_dbs(self, raw: Path) -> dict[str, Any]:
        return {"db": json.loads((raw / "db.json").read_text(encoding="utf-8"))}

    def _intro(self, bundle: Mapping[str, Any]) -> str:
        system = agent_system_prompt(bundle["policy"], bundle["language_clause"])
        tools = "\n".join(json.dumps(s, ensure_ascii=False) for s in self.tool_schemas)
        return f"{system}\n\n<tools>\n{tools}\n</tools>\n\n{TOOL_CALL_PROTOCOL}"

    # -- Env protocol ------------------------------------------------------------------------------
    def reset(self, seed: int) -> Observation:
        bundle = self._bundle()
        seed = int(seed)
        if seed not in bundle["scenarios"]:
            raise KeyError(f"unknown {self.benchmark_name} seed {seed}")
        scenario = bundle["scenarios"][seed]
        prompt = scenario.get("user_system_prompt")
        if not isinstance(prompt, str) or not prompt:
            raise Misconfigured(f"{self.benchmark_name}: aux.jsonl lacks the rendered user prompt; re-ingest the benchmark")
        self._task_id, self._turns = str(scenario.get("task_id", seed)), 0
        ctx = current_trial_context()
        self._user_seed = trial_seed(ctx.repeat if ctx else 0)
        self._usage = Usage()
        self._state = {}
        config = dict(domain=self.domain, id=self._task_id, scenario=scenario, greeting=bundle["greeting"], policy=bundle["policy"],
                      max_steps=self.max_steps, max_errors=self.max_errors)
        for key in ("db", "user_db"):
            if key in bundle:
                config[key] = bundle[key]
        self._state = self._engine.start(config, self._respond)
        history = render_for_agent(self._state["messages"])
        return self._observation(f"{self._intro(bundle)}\n\n{history}", first=True)

    def _respond(self, request: dict) -> Any:
        if "bill_id" in request and self.domain == "telecom":
            from .tau2_telecom import uuid

            return str(uuid.uuid4())
        client = role_client("user_sim")
        reply = client.complete(ModelRequest(messages=tuple(request["messages"]), model=client.model_id,
            temperature=USER_TEMPERATURE, tools=self.user_tool_specs, seed=self._user_seed, role="user_sim"))
        self._usage += reply.usage
        return {"content": reply.text or None, "calls": [
            {"id": c.id, "name": c.name, "arguments": dict(c.arguments)} for c in reply.tool_calls]}

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if not self._state:
            raise RuntimeError(f"{type(self).__name__}.step() called before reset()")
        if self._state["termination_reason"]:
            raise ValueError(f"{self.benchmark_name} conversation is already over")
        content, calls = parse_agent_turn(choice, frozenset(s["function"]["name"] for s in self.tool_schemas))
        action = {"content": content, "calls": [{"name": n, "arguments": a} for n, a in calls]}
        self._state = self._engine.advance(action, self._respond)
        self._turns += 1
        reason = self._state["termination_reason"]
        obs = self._observation("The conversation has ended." if reason else render_for_agent(self._state["pending"]))
        return obs, Outcome(done=bool(reason), success=None, reward=None, progress=obs.progress, note=reason)

    def _observation(self, text: str, *, first: bool = False) -> Observation:
        state = self._state
        done = bool(state["termination_reason"])
        return Observation(
            text=text, tools=self.tool_specs if first else (),
            question="" if done else "Reply to the user, or make tool calls.",
            data={"task_id": self._task_id, "messages": copy.deepcopy(state["pending"]),
                  "tool_schemas": list(self.tool_schemas) if first else [],
                  "step_count": state["step_count"], "num_errors": state["num_errors"]},
            progress=min(1.0, state["step_count"] / max(1, self.max_steps)), open_action=not done,
            tool_results=() if done else tuple(render_for_agent([m]) for m in state["pending"] if m["role"] == "tool"),
        )

    def metrics(self) -> dict[str, Any]:
        if not self._state:
            return {}
        if "live_db_hash" not in self._state and self._engine.pending is None and self._engine.worker:
            # Hash multi-megabyte databases only for diagnostics and completed calls.
            self._state.update(self._engine.advance({"inspect": True}))
        return {
            **{k: copy.deepcopy(v) for k, v in self._state.items() if k != "pending"},
            "task_id": self._task_id, "turns": self._turns,
            "user_sim_requests": self._usage.requests, "user_sim_input_tokens": self._usage.input_tokens,
            "user_sim_output_tokens": self._usage.output_tokens, "user_sim_cost_usd": self._usage.cost_usd,
        }


# ---------------------------------------------------------------------------------------------------
# Reference solver and registration
# ---------------------------------------------------------------------------------------------------

FOLLOW_UP = "Is there anything else I can help you with?"


def gold_message(answer: Mapping[str, Any]) -> str:
    infos = [str(x) for x in answer.get("communicate_info") or ()]
    return ("To confirm: " + "; ".join(infos) + ".") if infos else "Your request has been handled according to our policy."


def gold_solver_for(answers: Mapping[str, Any], *, user_turns: Callable[[Mapping[str, Any]], list[str]] | None = None) -> Solver:
    """Play the golden agent actions, state the `communicate_info`, then keep the line open until the user ends the call."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, max_ticks: int) -> SolveResult:
        answer = answers.get(case.id) or {}
        obs = env.reset(int(case.payload["seed"]))
        ticks = 0
        agent_calls = [a for a in answer.get("expected_actions") or () if a.get("requestor", "assistant") == "assistant"]
        for action in agent_calls:
            if not obs.has_actions or ticks >= max_ticks:
                return SolveResult(output=None)
            obs, _ = env.step(json.dumps({"tool_calls": [{"name": action["name"], "arguments": action["arguments"]}]}))
            ticks += 1
        messages = [*(user_turns(answer) if user_turns else []), gold_message(answer)]
        while obs.has_actions and ticks < max_ticks:
            obs, _ = env.step(messages.pop(0) if messages else FOLLOW_UP)
            ticks += 1
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    return gold_solver_for(answers)


CONFORMANCE_OPENING = "Hi, I need some help with my booking."
CONFORMANCE_STOP = "Thank you, that is everything I needed. ###STOP###"
CONFORMANCE_JUDGE_MET = '{"reasoning": "The agent conveyed this information.", "met": true}'


def conformance_user_reply(request: ModelRequest) -> str:
    """Offline user simulator for `verify`: open the call, then end it with upstream's stop token at the agent's next message.

    In the role-flipped history the simulator's own earlier messages are `assistant` turns.
    """
    spoken = any(m.get("role") == "assistant" for m in request.messages)
    return CONFORMANCE_STOP if spoken else CONFORMANCE_OPENING


def conformance_judge_reply(request: ModelRequest) -> str:
    """A favourable reply in upstream's `SemanticCommunicateReply` format."""
    _ = request
    return CONFORMANCE_JUDGE_MET


GRADING_REVISION = "tau2-v2.0-eval-all-semantic-communicate-v1"

SCORER_NOTE = (
    "tau2_airline reproduces `tau2 run --domain airline` (custom run, English pack, seed 300, base split, 1 trial): "
    "upstream's half-duplex orchestrator (greeting 'Hi! How can I help you today?', max_steps 200, max_errors 10, the "
    "agent cannot end the call; ###STOP###/###TRANSFER###/###OUT-OF-SCOPE### from the user end it) and "
    "`evaluate_simulation(EvaluationType.ALL)`: reward 0 unless the user ended the call, else the product of the "
    "task's reward_basis components (all airline tasks: DB hash x communicate_info judged by upstream's semantic "
    "judge prompt, one call per fact; the action check is a diagnostic only). Headline `score` is the per-run reward, "
    "so its mean is upstream's avg_reward and pass^k over repeats is upstream's pass^k. Departures: the agent emits "
    "tool calls as JSON text "
    "(`{\"tool_calls\": [...]}`) instead of native function calling, and its prompt carries upstream's system prompt "
    "and tool schemas as text; upstream's user simulator default is gpt-4.1-2025-04-14 at temperature 0 with the "
    "per-trial seed (626729 for trial 1) and the released text-v1 benchmark uses gpt-5.5 (reasoning_effort low) "
    "instead; the judges are asked with no temperature or token cap but cannot receive upstream's "
    "`reasoning_effort: low`; an empty agent turn ends the trial as invalid output scoring 0 where upstream "
    "retries the whole run and then excludes it as an infrastructure error; a user-simulator reply with neither "
    "text nor tool calls, and a judge reply upstream cannot validate, leave the run unmeasured as upstream "
    "excludes infrastructure errors; under SimPool workers every repeat uses trial 1's user seed; a user-simulator "
    "tool-call message with empty text is replayed to it with content null; identical judge prompts are answered "
    "from BenchRunner's judge cache. Upstream calculator turns run in isolation with a 256-character expression limit "
    "and a five-second CPU budget. Exceeding a harness limit leaves the trial unmeasured. Pydantic "
    "validation errors shown to the agent cite the installed pydantic version (upstream's lock pins 2.13)."
)

BENCHMARK = Benchmark(
    name="tau2_airline",
    kind=TaskKind.EPISODE,
    area="Markets and operations",
    read=read,
    grade=grade,
    metric="score",
    make_env=Tau2AirlineEnv,
    mission=(
        "You are the airline's customer service agent. Help the user according to the policy in the first "
        "observation, using the airline tools; the user ends the conversation."
    ),
    question="Reply to the user, or make tool calls.",
    max_ticks=MAX_TICKS,
    execution_mode="process",
    sources=SOURCES,
    licence="MIT",
    heldout=0.4,
    scale=score.Scale(floor=0.0, ceiling=1.0, domain=(0.0, 1.0), pass_value=1.0, exact_ceiling=True),
    roles=(
        ModelRole(name="user_sim", grading=False, official_model=OFFICIAL_USER_SIM),
        ModelRole(name="judge", grading=True, official_model=OFFICIAL_COMMUNICATE_JUDGE),
    ),
    gold_solver=_gold_solver,
    conformance_replies={"user_sim": conformance_user_reply, "judge": conformance_judge_reply},
    upstream=UpstreamPin(
        provenance=ProvenanceClass.USER_JUDGE,
        repo=REPO,
        commit=COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=COMMIT,
        scorer_symbol="src/tau2/evaluator/evaluator.py::evaluate_simulation",
        official_judge=OFFICIAL_COMMUNICATE_JUDGE,
    ),
    scorer_note=SCORER_NOTE,
    grading_revision=GRADING_REVISION,
    environment_revision=native.revision("tau2"),
    check_ready=native.ready("tau2", check_ready),
)

__all__ = [
    "AIRLINE_TOOL_SCHEMAS",
    "AIRLINE_TOOL_SPECS",
    "BENCHMARK",
    "COMMIT",
    "MAX_ERRORS",
    "MAX_STEPS",
    "MAX_TICKS",
    "OFFICIAL_USER_SIM",
    "SOURCES",
    "AirlineTools",
    "Environment",
    "FlightDB",
    "Tau2AirlineEnv",
    "check_ready",
    "evaluate_simulation",
    "grade",
    "read",
]
