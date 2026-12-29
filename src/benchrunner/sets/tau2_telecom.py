"""τ²-bench Telecom: upstream's dual-control telecom domain, half-duplex episode and evaluator.

Upstream: Sierra Research `sierra-research/tau2-bench` @ `d92229001ad574251e4696545abcae1e74c3edaf`
(MIT licence, Copyright Sierra).

Live calls use upstream Orchestrator.run, UserSimulator and the domain environment. The local models and
tool implementations below support offline ingestion and golden-state construction.

The domain below (`domains/telecom/data_model.py`, `user_data_model.py`, `tools.py`, `user_tools.py`) is
transcribed mechanically from upstream for an English, non-regional run: imports, logging and the
regional-settings branches (inactive without a regional pack) are removed, everything else is upstream's
code. `TelecomEnvironment.sync_tools` is `domains/telecom/environment.py`. The episode loop, user simulator,
prompts and `evaluate_simulation` are shared with `tau2_airline`.
"""

# ruff: noqa: F541, RUF059, SIM102, SIM103, SIM114, UP006, UP007, UP034, UP035, UP042, UP045

import datetime
import json
import re
import tomllib
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import pydantic
from pydantic import Field

from .. import dataset, native, score
from ..benchmark import Benchmark
from ..dataset import Case, Source
from ..types import Misconfigured, ModelCompletion, ModelRequest, ModelRole, ProvenanceClass, Solver, TaskKind, ToolCall, UpstreamPin
from .tau2_airline import (
    COMMIT,
    DB,
    MAX_TICKS,
    REPO,
    BaseModelNoExtra,
    Environment,
    Tau2AirlineEnv,
    ToolKitBase,
    ToolType,
    apply_gold_actions,
    assign_persona,
    build_user_system_prompt,
    evaluate_simulation,
    fold_for_match,
    gold_solver_for,
    grade,
    is_tool,
    key_criteria,
    load_pack,
    persona_guidelines_text,
    render_user_scenario,
    tool_specs,
    update_pydantic_model_with_dict,
)

OFFICIAL_USER_SIM = "gpt-4.1-2025-04-14"
REQUIRED_RAW_FILES: tuple[str, ...] = (
    "db.toml",
    "user_db.toml",
    "main_policy.md",
    "tech_support_manual.md",
    "tasks.json",
    "split_tasks.json",
    "pack.yaml",
    "telecom_tasks_en.json",
    "telecom_metadata_en.json",
)
_RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/tau2"


def get_today() -> date:
    """`domains/telecom/utils.py::get_today`: the scenario's fixed date."""
    return date(2025, 2, 25)


# ---- transcribed from src/tau2/domains/telecom/data_model.py ----

DEFAULT_START_DATE = datetime.date(2025, 1, 1)

class Address(BaseModelNoExtra):
    street: str = Field(description='Street address including house/apartment number')
    city: str = Field(description='City name')
    state: str = Field(description='State or province code (e.g., CA, NY)')
    zip_code: str = Field(description='Postal/ZIP code')

class Plan(BaseModelNoExtra):
    plan_id: str = Field(description='Unique identifier for the plan')
    name: str = Field(description='Display name of the plan')
    data_limit_gb: float = Field(description='Monthly data allowance in gigabytes (GB)')
    price_per_month: float = Field(description='Monthly price of the plan in USD')
    data_refueling_price_per_gb: float = Field(description='Price per gigabyte for data refueling')

class DeviceType(str, Enum):
    PHONE = 'phone'
    ROUTER = 'router'
    TABLET = 'tablet'
    WATCH = 'watch'
    OTHER = 'other'

class Device(BaseModelNoExtra):
    device_id: str = Field(description='Unique identifier for the device')
    device_type: DeviceType = Field(description='Type/category of the device')
    model: str = Field(description='Model name/number of the device')
    imei: Optional[str] = Field(None, description='International Mobile Equipment Identity number')
    is_esim_capable: bool = Field(description='Whether the device supports eSIM technology')
    activated: bool = Field(False, description='Whether the device has been activated on the network')
    activation_date: Optional[datetime.datetime] = Field(None, description='Date and time when the device was activated (format: YYYY-MM-DDTHH:MM:SS, timezone: EST)')
    last_esim_transfer_date: Optional[datetime.datetime] = Field(None, description='Last date an eSIM profile was transferred to this device (format: YYYY-MM-DDTHH:MM:SS, timezone: EST)')

class LineStatus(str, Enum):
    ACTIVE = 'Active'
    SUSPENDED = 'Suspended'
    PENDING_ACTIVATION = 'Pending Activation'
    CLOSED = 'Closed'

class Line(BaseModelNoExtra):
    line_id: str = Field(description='Unique identifier for the line')
    phone_number: str = Field(description='Phone number associated with the line')
    status: LineStatus = Field(LineStatus.PENDING_ACTIVATION, description='Current status of the line')
    plan_id: str = Field(description='Plan associated with this line')
    device_id: Optional[str] = Field(None, description='Device associated with this line')
    data_used_gb: float = Field(0.0, description='Data used in the current billing cycle in gigabytes (GB)')
    data_refueling_gb: float = Field(0.0, description='Data refueled in the current billing cycle in gigabytes (GB)')
    roaming_enabled: bool = Field(False, description='Whether international roaming is enabled for this line')
    contract_end_date: Optional[datetime.date] = Field(None, description='End date of the current contract, if applicable (format: YYYY-MM-DD, timezone: EST)')
    last_plan_change_date: Optional[datetime.date] = Field(None, description='Date of the most recent plan change (format: YYYY-MM-DD, timezone: EST)')
    last_sim_replacement_date: Optional[datetime.date] = Field(None, description='Date of the most recent SIM card replacement (format: YYYY-MM-DD, timezone: EST)')
    suspension_start_date: Optional[datetime.date] = Field(None, description='Start date of the current suspension period, if applicable (format: YYYY-MM-DD, timezone: EST)')

class LineItem(BaseModelNoExtra):
    description: str = Field(description='Descriptive text for the line item')
    amount: float = Field(description='Monetary amount in USD (positive for charges, negative for credits)')
    date: datetime.date = Field(description='Date the line item was applied (format: YYYY-MM-DD, timezone: EST)')
    item_type: str = Field(description='Category of the line item (e.g., Plan Charge, Overage, Fee, Credit, Payment)')

class BillStatus(str, Enum):
    DRAFT = 'Draft'
    ISSUED = 'Issued'
    AWAITING_PAYMENT = 'Awaiting Payment'
    PAID = 'Paid'
    OVERDUE = 'Overdue'
    DISPUTED = 'Disputed'

class Bill(BaseModelNoExtra):
    bill_id: str = Field(description='Unique identifier for the bill')
    customer_id: str = Field(description='ID of the customer this bill belongs to')
    period_start: datetime.date = Field(description='Start date of the billing period (format: YYYY-MM-DD, timezone: EST)')
    period_end: datetime.date = Field(description='End date of the billing period (format: YYYY-MM-DD, timezone: EST)')
    issue_date: datetime.date = Field(description='Date the bill was issued/generated (format: YYYY-MM-DD, timezone: EST)')
    total_due: float = Field(description='Total amount due in USD')
    due_date: datetime.date = Field(description='Date by which payment is due (format: YYYY-MM-DD, timezone: EST)')
    line_items: List[LineItem] = Field(default_factory=list, description='Individual charges, credits, and payments on this bill')
    status: BillStatus = Field(BillStatus.DRAFT, description='Current status of the bill')

class AccountStatus(str, Enum):
    ACTIVE = 'Active'
    SUSPENDED = 'Suspended'
    PENDING_VERIFICATION = 'Pending Verification'
    CLOSED = 'Closed'

class PaymentMethodType(str, Enum):
    CREDIT_CARD = 'Credit Card'
    DEBIT_CARD = 'Debit Card'
    PAYPAL = 'PayPal'

class PaymentMethod(BaseModelNoExtra):
    method_type: PaymentMethodType = Field(description='Type of payment method')
    account_number_last_4: str = Field(description='Last 4 digits of the account number')
    expiration_date: str = Field(description='The expiration date of the payment method in the format MM/YYYY')

class Customer(BaseModelNoExtra):
    customer_id: str = Field(description='Unique identifier for the customer')
    full_name: str = Field(description="Customer's full name")
    date_of_birth: str = Field(description="Customer's date of birth for identity verification (format: YYYY-MM-DD)")
    email: str = Field(description="Customer's email address")
    phone_number: str = Field(description="Customer's primary contact phone number")
    address: Address = Field(description="Customer's billing address")
    account_status: AccountStatus = Field(AccountStatus.PENDING_VERIFICATION, description='Current status of the customer account')
    payment_methods: List[PaymentMethod] = Field(default_factory=list, description='Stored payment methods for this customer')
    line_ids: List[str] = Field(default_factory=list, description='Phone/data lines owned by this customer')
    bill_ids: List[str] = Field(default_factory=list, description='Bills associated with this customer')
    created_at: datetime.datetime = Field(DEFAULT_START_DATE, description='Date and time when the customer account was created (format: YYYY-MM-DDTHH:MM:SS, timezone: EST)')
    last_extension_date: Optional[datetime.date] = Field(None, description='Date of the most recent payment extension (used for quarterly limit check) (format: YYYY-MM-DD, timezone: EST)')
    goodwill_credit_used_this_year: float = Field(0.0, description='Amount of goodwill credit used in the current calendar year')

class TelecomDB(DB):
    """Database interface for telecom domain."""
    plans: List[Plan] = Field(default_factory=list, description='Available service plans')
    customers: List[Customer] = Field(default_factory=list, description='All customers in the system')
    lines: List[Line] = Field(default_factory=list, description='All lines in the system')
    bills: List[Bill] = Field(default_factory=list, description='All bills in the system')
    devices: List[Device] = Field(default_factory=list, description='All devices in the system')

    def get_statistics(self) -> Dict[str, Any]:
        """Get the statistics of the database."""
        num_plans = len(self.plans)
        num_customers = len(self.customers)
        num_lines = len(self.lines)
        num_bills = len(self.bills)
        num_devices = len(self.devices)
        num_payment_methods = sum((len(customer.payment_methods) for customer in self.customers))
        return {'num_plans': num_plans, 'num_customers': num_customers, 'num_lines': num_lines, 'num_bills': num_bills, 'num_devices': num_devices, 'num_payment_methods': num_payment_methods}


# ---- transcribed from src/tau2/domains/telecom/user_data_model.py ----

class SimStatus(str, Enum):
    ACTIVE = 'active'
    MISSING = 'missing'
    LOCKED_PIN = 'locked_pin'
    LOCKED_PUK = 'locked_puk'

class NetworkTechnology(str, Enum):
    NONE = 'none'
    TWO_G = '2G'
    THREE_G = '3G'
    FOUR_G = '4G'
    FIVE_G = '5G'

class NetworkModePreference(str, Enum):
    FOUR_G_5G_PREFERRED = '4g_5g_preferred'
    FOUR_G_ONLY = '4g_only'
    THREE_G_ONLY = '3g_only'
    TWO_G_ONLY = '2g_only'

class SignalStrength(str, Enum):
    NONE = 'none'
    POOR = 'poor'
    FAIR = 'fair'
    GOOD = 'good'
    EXCELLENT = 'excellent'

class PerformanceLevel(str, Enum):
    UNKNOWN = 'unknown'
    POOR = 'poor'
    FAIR = 'fair'
    GOOD = 'good'
    EXCELLENT = 'excellent'

class NetworkStatus(str, Enum):
    CONNECTED = 'connected'
    SEARCHING = 'searching'
    NO_SERVICE = 'no_service'
    EMERGENCY_ONLY = 'emergency_only'

class APNNames(str, Enum):
    INTERNET = 'internet'
    BROKEN = 'broken'

class APNSettings(BaseModelNoExtra):
    """Represents the configuration for a single Access Point Name (APN)."""
    apn_name: APNNames = Field(APNNames.INTERNET, description='The name identifier for the APN connection.')
    reset_at_reboot: bool = Field(False, description='Whether the APN settings will be reset at the next reboot.')
    mms_apn: Optional[str] = Field('mms', description='Specific APN name used for MMS traffic, if different from general data.')
    mmsc_url: Optional[str] = Field('http://mms.carrier.com/mms/wapenc', description='The URL of the Multimedia Messaging Service Center (MMSC). Crucial for MMS.')
    mms_proxy: Optional[str] = Field(None, description='The proxy server address required for MMS traffic on some networks.')
    mms_port: Optional[int] = Field(None, description='The proxy server port required for MMS traffic on some networks.')

    def is_mms_basic_configured(self) -> bool:
        """Checks if the essential MMSC URL is set."""
        return bool(self.mmsc_url)

class VpnDetails(BaseModelNoExtra):
    """Holds details about the VPN connection if active."""
    server_address: Optional[str] = Field(None, description='Address of the connected VPN server.')
    protocol: Optional[str] = Field(None, description='VPN protocol being used (e.g., WireGuard, OpenVPN).')
    server_performance: PerformanceLevel = Field(default=PerformanceLevel.UNKNOWN, validate_default=True, description='Estimated performance/latency of the VPN connection.')

class AppPermissions(BaseModelNoExtra):
    """Represents the permissions relevant to an application."""
    sms: bool = Field(False, description='Permission to send/read SMS/MMS.')
    storage: bool = Field(False, description='Permission to access device storage.')
    phone: bool = Field(False, description='Permission to make/manage phone calls.')
    network: bool = Field(False, description='Permission to access network state/internet.')

class AppStatus(BaseModelNoExtra):
    """Represents the status of a specific application relevant to issues."""
    app_name: str
    permissions: AppPermissions = Field(default_factory=AppPermissions, description='Structured permissions relevant to the application.')

class StatusBar(BaseModelNoExtra):
    """Represents the information displayed in the phone's status bar."""
    signal_strength: SignalStrength = Field(default=SignalStrength.NONE, validate_default=True, description='The cellular signal strength shown in the status bar.')
    network_type: NetworkTechnology = Field(default=NetworkTechnology.NONE, validate_default=True, description='The network technology (2G, 3G, 4G, etc.) shown in the status bar.')
    wifi_connected: bool = Field(False, description='Whether WiFi is connected and shown in the status bar.')
    airplane_mode: bool = Field(False, description='Whether airplane mode is on and shown in the status bar.')
    vpn_active: bool = Field(False, description='Whether a VPN is active and shown in the status bar.')
    data_saver_active: bool = Field(False, description='Whether data saver mode is active and shown in the status bar.')
    battery_level: int = Field(100, description='The battery level (0-100) shown in the status bar.')

class MockPhoneAttributes(BaseModelNoExtra):
    """Data model representing the state attributes of a mock phone device."""
    sim_card_status: SimStatus = Field(default=SimStatus.ACTIVE, validate_default=True, description='Current status of the physical or eSIM card.')
    sim_card_missing: bool = Field(False, description='Whether the SIM card is missing.')
    airplane_mode: bool = Field(False, description='Whether Airplane Mode, which disables all radios, is currently enabled.')
    network_signal_strength: SignalStrength = Field(default=SignalStrength.GOOD, validate_default=True, description='Current strength of the cellular network signal.')
    network_technology_connected: NetworkTechnology = Field(default=NetworkTechnology.FIVE_G, validate_default=True, description='The type of cellular network technology currently connected (e.g., 5G, 4G).')
    network_connection_status: NetworkStatus = Field(default=NetworkStatus.CONNECTED, validate_default=True, description="High-level network status description (e.g., 'Connected', 'Searching', 'Emergency Calls Only', 'No Service').")
    battery_level: int = Field(80, description='The current battery level, from 0 to 100 percent.')
    data_enabled: bool = Field(True, description='Whether the master switch for Mobile/Cellular Data usage is enabled.')
    roaming_enabled: bool = Field(False, description='Whether the user setting to allow data usage while roaming is enabled.')
    network_mode_preference: NetworkModePreference = Field(default=NetworkModePreference.FOUR_G_5G_PREFERRED, validate_default=True, description="User's preferred network type (e.g., prefer 4G/5G, use 3G only).")
    active_apn_settings: APNSettings = Field(default_factory=APNSettings, description='The currently active Access Point Name configuration.')
    wifi_enabled: bool = Field(False, description='Whether the Wi-Fi radio is enabled.')
    wifi_connected: bool = Field(False, description='Whether the device is currently connected to a Wi-Fi network.')
    wifi_ssid: Optional[str] = Field(None, description='The name (SSID) of the connected Wi-Fi network, if any.')
    wifi_signal_strength: SignalStrength = Field(default=SignalStrength.NONE, validate_default=True, description='Strength of the connected Wi-Fi signal.')
    wifi_calling_enabled: bool = Field(False, description='Whether the Wi-Fi Calling feature is enabled.')
    wifi_calling_mms_over_wifi: bool = Field(False, description='Preference/capability to send/receive MMS over Wi-Fi (depends on carrier and device support).')
    data_saver_mode: bool = Field(False, description='Whether the system-wide Data Saver mode is enabled to reduce data consumption.')
    vpn_enabled_setting: bool = Field(False, description="Whether a VPN profile is configured and potentially set to be 'always on' or manually enabled in settings.")
    vpn_connected: bool = Field(False, description='Whether there currently is an active VPN connection tunnel.')
    vpn_details: Optional[VpnDetails] = Field(None, description='Details about the active VPN connection, if connected.')
    app_statuses: Dict[str, AppStatus] = Field(default_factory=lambda: {'messaging': AppStatus(app_name='messaging', permissions=AppPermissions(sms=True, storage=True, phone=True)), 'browser': AppStatus(app_name='browser', permissions=AppPermissions(network=True, storage=True))}, description='Status of specific applications relevant to troubleshooting (e.g., messaging app, browser).')

def get_device(initial_state: Optional[Union[MockPhoneAttributes, Dict[str, Any]]]=None):
    """
    Initializes the action handler with a device state.

    Args:
        initial_state: An optional instance of MockPhoneAttributes.
                        If None, a default state is created.
    """
    if initial_state is None:
        return MockPhoneAttributes()
    if isinstance(initial_state, MockPhoneAttributes):
        return initial_state
    device = MockPhoneAttributes()
    try:
        device = update_pydantic_model_with_dict(device, initial_state)
    except pydantic.ValidationError as e:
        import logging

        logging.getLogger(__name__).warning("Error validating initial state: %s; initializing with default state.", e)
    return device

class PaymentRequest(BaseModelNoExtra):
    """Represents a payment made by the user."""
    bill_id: str = Field(description='The ID of the bill.')
    amount_due: float = Field(description='The amount of the payment in USD.')
    paid: bool = Field(description='Whether the payment has been made.', default=False)

class UserSurroundings(BaseModelNoExtra):
    """Represents the physical surroundings of the user."""
    name: Optional[str] = Field(None, description='The name of the user.')
    phone_number: Optional[str] = Field(None, description='The phone number of the user.')
    is_abroad: bool = Field(False, description='Whether the user is currently abroad.')
    roaming_allowed: bool = Field(False, description='Whether the user is allowed to roam.')
    signal_strength: dict[NetworkTechnology, SignalStrength] = Field(default_factory=lambda: {NetworkTechnology.TWO_G: SignalStrength.POOR, NetworkTechnology.THREE_G: SignalStrength.FAIR, NetworkTechnology.FOUR_G: SignalStrength.GOOD, NetworkTechnology.FIVE_G: SignalStrength.EXCELLENT}, description='Signal strength for each network technology where the user is located.')
    mobile_data_usage_exceeded: bool = Field(False, description='Whether the user has exceeded their data usage limit.')
    line_active: bool = Field(True, description='Whether the user has an active line.')
    payment_request: Optional[PaymentRequest] = Field(None, description='The payment that the agent has requested.')

class TelecomUserDB(DB):
    """Database interface for telecom domain."""
    device: MockPhoneAttributes = Field(default_factory=MockPhoneAttributes, description='Mock phone device')
    surroundings: UserSurroundings = Field(default_factory=UserSurroundings, description="User's physical surroundings")

    def update_device(self, update_data: Dict[str, Any]) -> None:
        """Update the mock device state."""
        self.device = update_pydantic_model_with_dict(self.device, update_data)


# ---- transcribed from src/tau2/domains/telecom/tools.py ----

def _phone_digits(phone_number: str) -> str:
    """Ignore formatting punctuation when matching a spoken phone number."""
    return ''.join((ch for ch in phone_number if ch.isdigit()))

class IDGenerator:

    def __init__(self) -> None:
        self.id_counter = defaultdict(int)

    def get_id(self, id_type: str, id_name: Optional[str]=None) -> str:
        self.id_counter[id_type] += 1
        id_name = id_name or id_type
        return f'{id_name}_{self.id_counter[id_type]}'

class TelecomTools(ToolKitBase):
    """Tools for the telecom domain implementing the functions described in the PRD."""
    db: TelecomDB

    def __init__(self, db: TelecomDB, regional_settings: Any | None=None) -> None:
        """Initialize the telecom tools with a database instance."""
        super().__init__(db)
        self.id_generator = IDGenerator()
        self.regional_settings = None

    def _get_today(self) -> date:
        """Keep every billing and initialization action on the same scenario clock."""
        return get_today()

    @is_tool(ToolType.READ)
    def get_customer_by_phone(self, phone_number: str) -> Customer:
        """
        Finds a customer by their primary contact or line phone number.

        Args:
            phone_number: The phone number to search for.

        Returns:
            Customer object if found, None otherwise.
        """
        wanted = _phone_digits(phone_number)
        matches = []
        for customer in self.db.customers:
            numbers = [customer.phone_number]
            for line_id in customer.line_ids:
                line = self._get_line_by_id(line_id)
                if line is not None:
                    numbers.append(line.phone_number)
            if wanted and any((_phone_digits(number) == wanted for number in numbers)):
                matches.append(customer)
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f'Customer with phone number {phone_number} not found or ambiguous')

    @is_tool(ToolType.READ)
    def get_customer_by_id(self, customer_id: str) -> Customer:
        """
        Retrieves a customer directly by their unique ID.

        Args:
            customer_id: The unique identifier of the customer.

        Returns:
            Customer object if found, None otherwise.
        """
        for customer in self.db.customers:
            if customer.customer_id == customer_id:
                return customer
        raise ValueError(f'Customer with ID {customer_id} not found')

    @is_tool(ToolType.READ)
    def get_customer_by_name(self, full_name: str, dob: str) -> List[Customer]:
        """
        Searches for customers by name and DOB. May return multiple matches if names are similar,
        DOB helps disambiguate.

        Args:
            full_name: The full name of the customer.
            dob: Date of birth for verification, in the format YYYY-MM-DD.

        Returns:
            List of matching Customer objects.
        """
        wanted_name = fold_for_match(full_name)
        matching_customers = []
        for customer in self.db.customers:
            if fold_for_match(customer.full_name) == wanted_name and customer.date_of_birth == dob:
                matching_customers.append(customer)
        return matching_customers

    def _get_line_by_phone(self, phone_number: str) -> Line:
        """
        Retrieves a line directly by its phone number.

        Args:
            phone_number: The phone number to search for.

        Returns:
            Line object if found.

        Raises:
            ValueError: If the line with the specified phone number is not found.
        """
        wanted = _phone_digits(phone_number)
        matches = [line for line in self.db.lines if wanted and _phone_digits(line.phone_number) == wanted]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f'Line with phone number {phone_number} not found or ambiguous')

    def _get_line_by_id(self, line_id: str) -> Line:
        """
        Retrieves a line directly by its unique ID.

        Args:
            line_id: The unique identifier of the line.

        Returns:
            Line object if found.

        Raises:
            ValueError: If the line with the specified ID is not found.
        """
        for line in self.db.lines:
            if line.line_id == line_id:
                return line
        raise ValueError(f'Line with ID {line_id} not found')

    def _get_plan_by_id(self, plan_id: str) -> Plan:
        """
        Retrieves a plan directly by its unique ID.

        Args:
            plan_id: The unique identifier of the plan.

        Returns:
            Plan object if found.

        Raises:
            ValueError: If the plan with the specified ID is not found.
        """
        for plan in self.db.plans:
            if plan.plan_id == plan_id:
                return plan
        raise ValueError(f'Plan with ID {plan_id} not found')

    def _get_device_by_id(self, device_id: str) -> Device:
        """
        Retrieves a device directly by its unique ID.

        Args:
            device_id: The unique identifier of the device.

        Returns:
            Device object if found.

        Raises:
            ValueError: If the device with the specified ID is not found.
        """
        for device in self.db.devices:
            if device.device_id == device_id:
                return device
        raise ValueError(f'Device with ID {device_id} not found')

    def _get_bill_by_id(self, bill_id: str) -> Bill:
        """
        Retrieves a bill directly by its unique ID.

        Args:
            bill_id: The unique identifier of the bill.

        Returns:
            Bill object if found.

        Raises:
            ValueError: If the bill with the specified ID is not found.
        """
        for bill in self.db.bills:
            if bill.bill_id == bill_id:
                return bill
        raise ValueError(f'Bill with ID {bill_id} not found')

    def _get_target_line(self, customer_id: str, line_id: str) -> Line:
        """
        Retrieves a line using the customer ID and line ID.

        Args:
            customer_id: The unique identifier of the customer.
            line_id: The unique identifier of the line.

        Returns:
            Line object if found.

        Raises:
            ValueError: If the line with the specified ID is not found.
        """
        customer = self.get_customer_by_id(customer_id)
        if line_id not in customer.line_ids:
            raise ValueError(f'Line {line_id} not found for customer {customer_id}')
        return self._get_line_by_id(line_id)

    def get_available_plan_ids(self) -> List[str]:
        """
        Returns all the plans that are available to the user.
        """
        return [plan.plan_id for plan in self.db.plans]

    @is_tool(ToolType.READ)
    def get_details_by_id(self, id: str) -> Dict[str, Any]:
        """
        Retrieves the details for a given ID.
        The ID must be a valid ID for a Customer, Line, Device, Bill, or Plan.

        Args:
            id: The ID of the object to retrieve.

        Returns:
            The object corresponding to the ID.

        Raises:
            ValueError: If the ID is not found or if the ID format is invalid.
        """
        if any((customer.customer_id == id for customer in self.db.customers)):
            return self.get_customer_by_id(id)
        if id.startswith('L'):
            return self._get_line_by_id(id)
        elif id.startswith('D'):
            return self._get_device_by_id(id)
        elif id.startswith('B'):
            return self._get_bill_by_id(id)
        elif id.startswith('C'):
            return self.get_customer_by_id(id)
        elif id.startswith('P'):
            return self._get_plan_by_id(id)
        else:
            raise ValueError(f'Unknown ID format or type: {id}')

    @is_tool(ToolType.WRITE)
    def suspend_line(self, customer_id: str, line_id: str, reason: str) -> Dict[str, Any]:
        """
        Suspends a specific line (max 6 months).
        Checks: Line status must be Active.
        Logic: Sets line status to Suspended, records suspension_start_date.

        Args:
            customer_id: ID of the customer who owns the line.
            line_id: ID of the line to suspend.
            reason: Reason for suspension.

        Returns:
            Dictionary with success status, message, and updated line if applicable.

        Raises:
            ValueError: If customer or line not found, or if line is not active.
        """
        target_line = self._get_target_line(customer_id, line_id)
        if target_line.status != LineStatus.ACTIVE:
            raise ValueError('Line must be active to suspend')
        target_line.status = LineStatus.SUSPENDED
        target_line.suspension_start_date = self._get_today()
        return {'message': 'Line suspended successfully. ' + '$5' + '/month holding fee will apply.', 'line': target_line}

    @is_tool(ToolType.WRITE)
    def resume_line(self, customer_id: str, line_id: str) -> Dict[str, Any]:
        """
        Resumes a suspended line.
        Checks: Line status must be Suspended or Pending Activation.
        Logic: Sets line status to Active, clears suspension_start_date.

        Args:
            customer_id: ID of the customer who owns the line.
            line_id: ID of the line to resume.

        Returns:
            Dictionary with success status, message, and updated line if applicable.

        Raises:
            ValueError: If customer or line not found, or if line is not suspended or pending activation.
        """
        target_line = self._get_target_line(customer_id, line_id)
        if target_line.status not in [LineStatus.SUSPENDED, LineStatus.PENDING_ACTIVATION]:
            raise ValueError('Line must be suspended to resume')
        target_line.status = LineStatus.ACTIVE
        target_line.suspension_start_date = None
        return {'message': 'Line resumed successfully', 'line': target_line}

    @is_tool(ToolType.READ)
    def get_bills_for_customer(self, customer_id: str, limit: int=12) -> List[Bill]:
        """
        Retrieves a list of the customer's bills, most recent first.

        Args:
            customer_id: ID of the customer.
            limit: Maximum number of bills to return.

        Returns:
            List of Bill objects, ordered by issue date (newest first).

        Raises:
            ValueError: If the customer is not found.
        """
        customer = self.get_customer_by_id(customer_id)
        bills = [self._get_bill_by_id(bill_id) for bill_id in customer.bill_ids]
        sorted_bills = sorted(bills, key=lambda bill: bill.issue_date, reverse=True)
        return sorted_bills[:limit]

    @is_tool(ToolType.WRITE)
    def send_payment_request(self, customer_id: str, bill_id: str) -> str:
        """
        Sends a payment request to the customer for a specific bill.
        Checks:
            - Customer exists
            - Bill exists and belongs to the customer
            - No other bills are already awaiting payment for this customer
        Logic: Sets bill status to AWAITING_PAYMENT and notifies customer.
        Warning: This method does not check if the bill is already PAID.
        Always check the bill status before calling this method.

        Args:
            customer_id: ID of the customer who owns the bill.
            bill_id: ID of the bill to send payment request for.

        Returns:
            Message indicating the payment request has been sent.

        Raises:
            ValueError: If customer not found, bill not found, or if another bill is already awaiting payment.
        """
        customer = self.get_customer_by_id(customer_id)
        if not customer:
            raise ValueError(f'Customer {customer_id} not found')
        bills = self._get_bills_awaiting_payment(customer)
        if len(bills) != 0:
            raise ValueError('A bill is already awaiting payment for this customer')
        if bill_id not in customer.bill_ids:
            raise ValueError(f'Bill {bill_id} not found for customer {customer_id}')
        bill = self._get_bill_by_id(bill_id)
        bill.status = BillStatus.AWAITING_PAYMENT
        return f'Payment request sent to the customer for bill {bill.bill_id}'

    def _get_bills_awaiting_payment(self, customer: Customer) -> List[Bill]:
        """
        Returns the bills in the customer's bill_ids list that are in the AWAITING_PAYMENT status.
        """
        bills = []
        for bill_id in customer.bill_ids:
            bill = self._get_bill_by_id(bill_id)
            if bill and bill.status == BillStatus.AWAITING_PAYMENT:
                bills.append(bill)
        return bills

    def _set_bill_to_paid(self, bill_id: str) -> None:
        """
        Sets the bill to paid.
        """
        bill = self._get_bill_by_id(bill_id)
        bill.status = BillStatus.PAID
        return f'Bill {bill_id} set to paid'

    def _apply_one_time_charge(self, customer_id: str, amount: float, description: str) -> None:
        """
        Internal function to add a specific charge LineItem to the customer's next bill.
        Creates a pending bill if none exists.

        Args:
            customer_id: ID of the customer.
            amount: Amount to charge (positive) or credit (negative).
            description: Description of the charge.

        Returns:
            Success status.

        Raises:
            ValueError: If customer is not found (propagated from get_customer_by_id).
        """
        customer = self.get_customer_by_id(customer_id)
        draft_bill = None
        for bill_id in customer.bill_ids:
            bill = self._get_bill_by_id(bill_id)
            if bill and bill.status == BillStatus.DRAFT:
                draft_bill = bill
                break
        if not draft_bill:
            today = self._get_today()
            next_month = today.replace(day=1) + timedelta(days=32)
            next_month = next_month.replace(day=1)
            new_bill_id = f'B{uuid.uuid4().hex[:8]}'
            draft_bill = Bill(bill_id=new_bill_id, customer_id=customer_id, period_start=next_month, period_end=next_month.replace(month=next_month.month + 1 if next_month.month < 12 else 1, year=next_month.year if next_month.month < 12 else next_month.year + 1) - timedelta(days=1), issue_date=next_month, total_due=0, due_date=next_month + timedelta(days=14), status=BillStatus.DRAFT)
            self.db.bills.append(draft_bill)
            customer.bill_ids.append(new_bill_id)
        line_item = LineItem(description=description, amount=amount, date=self._get_today(), item_type='Credit' if amount < 0 else 'Charge')
        draft_bill.line_items.append(line_item)
        draft_bill.total_due += amount

    @is_tool(ToolType.READ)
    def get_data_usage(self, customer_id: str, line_id: str) -> Dict[str, Any]:
        """
        Retrieves current billing cycle data usage for a line, including data
        refueling amount, data limit, and cycle end date.

        Args:
            customer_id: ID of the customer who owns the line.
            line_id: ID of the line to check usage for.

        Returns:
            Dictionary with usage information.

        Raises:
            ValueError: If customer, line, or plan not found.
        """
        target_line = self._get_target_line(customer_id, line_id)
        plan = self._get_plan_by_id(target_line.plan_id)
        today = self._get_today()
        cycle_end_date = date(today.year, today.month + 1 if today.month < 12 else 1, 1) - timedelta(days=1)
        return {'line_id': line_id, 'data_used_gb': target_line.data_used_gb, 'data_limit_gb': plan.data_limit_gb, 'data_refueling_gb': target_line.data_refueling_gb, 'cycle_end_date': cycle_end_date}

    def set_data_usage(self, customer_id: str, line_id: str, data_used_gb: float) -> str:
        """
        Sets the data usage for a line.
        Note: This method is not decorated as a tool but follows similar error handling.

        Args:
            customer_id: ID of the customer.
            line_id: ID of the line.
            data_used_gb: Amount of data used in GB.

        Returns:
            Message indicating the data usage has been set.

        Raises:
            ValueError: If customer or line not found.
        """
        target_line = self._get_target_line(customer_id, line_id)
        target_line.data_used_gb = data_used_gb
        return f'Data usage set to {data_used_gb} GB for line {line_id}'

    @is_tool(ToolType.WRITE)
    def enable_roaming(self, customer_id: str, line_id: str) -> Dict[str, Any]:
        """
        Enables international roaming on a line.

        Args:
            customer_id: ID of the customer who owns the line.
            line_id: ID of the line to enable roaming for.

        Returns:
            Message indicating the roaming has been enabled.

        Raises:
            ValueError: If customer or line not found.
        """
        target_line = self._get_target_line(customer_id, line_id)
        if target_line.roaming_enabled:
            return 'Roaming was already enabled'
        target_line.roaming_enabled = True
        return 'Roaming enabled successfully'

    @is_tool(ToolType.WRITE)
    def disable_roaming(self, customer_id: str, line_id: str) -> str:
        """
        Disables international roaming on a line.

        Args:
            customer_id: ID of the customer who owns the line.
            line_id: ID of the line to disable roaming for.

        Returns:
            Message indicating the roaming has been enabled.

        Raises:
            ValueError: If customer or line not found.
        """
        target_line = self._get_target_line(customer_id, line_id)
        if not target_line.roaming_enabled:
            return 'Roaming was already disabled'
        target_line.roaming_enabled = False
        return 'Roaming disabled successfully'

    @is_tool(ToolType.GENERIC)
    def transfer_to_human_agents(self, summary: str) -> str:
        """
        Transfer the user to a human agent, with a summary of the user's issue.
        Only transfer if
         -  the user explicitly asks for a human agent
         -  given the policy and the available tools, you cannot solve the user's issue.

        Args:
            summary: A summary of the user's issue.

        Returns:
            A message indicating the user has been transferred to a human agent.
        """
        return 'Transfer successful'

    @is_tool(ToolType.WRITE)
    def refuel_data(self, customer_id: str, line_id: str, gb_amount: float) -> Dict[str, Any]:
        """
        Refuels data for a specific line, adding to the customer's bill.
        Checks: Line status must be Active, Customer owns the line.
        Logic: Adds data to the line and charges customer based on the plan's refueling rate.

        Args:
            customer_id: ID of the customer who owns the line.
            line_id: ID of the line to refuel data for.
            gb_amount: Amount of data to add in gigabytes.

        Returns:
            Dictionary with success status, message, charge amount, and updated line if applicable.

        Raises:
            ValueError: If customer, line, or plan not found, or if checks fail.
        """
        target_line = self._get_target_line(customer_id, line_id)
        if gb_amount <= 0:
            raise ValueError('Refuel amount must be positive')
        plan = self._get_plan_by_id(target_line.plan_id)
        if not plan:
            raise ValueError('Plan not found for this line')
        charge_amount = gb_amount * plan.data_refueling_price_per_gb
        rate_text = f'${plan.data_refueling_price_per_gb}'
        charge_text = f'${charge_amount:.2f}'
        target_line.data_refueling_gb += gb_amount
        self._apply_one_time_charge(customer_id, charge_amount, f'Data refueling: {gb_amount} GB at {rate_text}/GB')
        return {'message': f'Successfully added {gb_amount} GB of data for line {line_id} for {charge_text}', 'new_data_refueling_gb': target_line.data_refueling_gb, 'charge': charge_amount}

    def suspend_line_for_overdue_bill(self, customer_id: str, line_id: str, new_bill_id: str, contract_ended: bool) -> str:
        """
        Suspends a line for an unpaid bill.
        """
        line = self._get_line_by_id(line_id)
        if line.status != LineStatus.ACTIVE:
            raise ValueError('Line must be active to suspend for unpaid bill')
        plan = self._get_plan_by_id(line.plan_id)
        amount = plan.price_per_month
        description = f'Charge for line {line.line_id}'
        if amount <= 0:
            raise ValueError('Amount must be positive for overdue bill')
        customer = self.get_customer_by_id(customer_id)
        if not customer:
            raise ValueError(f'Customer {customer_id} not found')
        overdue_bill_ids = []
        for bill_id in customer.bill_ids:
            bill = self._get_bill_by_id(bill_id)
            if bill.status == BillStatus.OVERDUE:
                overdue_bill_ids.append(bill_id)
        if len(overdue_bill_ids) > 0:
            raise ValueError('Customer already has an overdue bill')
        today = self._get_today()
        first_day_of_last_month = today.replace(day=1) - timedelta(days=1)
        first_day_of_last_month = first_day_of_last_month.replace(day=1)
        last_day_of_last_month = today.replace(day=1) - timedelta(days=1)
        overdue_bill = Bill(bill_id=new_bill_id, customer_id=customer_id, period_start=first_day_of_last_month, period_end=last_day_of_last_month, issue_date=first_day_of_last_month, total_due=0, due_date=first_day_of_last_month + timedelta(days=14), status=BillStatus.OVERDUE)
        line_item = LineItem(description=description, amount=amount, date=self._get_today(), item_type='Charge' if amount > 0 else 'Credit')
        overdue_bill.line_items.append(line_item)
        overdue_bill.total_due += amount
        self.db.bills.append(overdue_bill)
        customer.bill_ids.append(new_bill_id)
        line.status = LineStatus.SUSPENDED
        line.suspension_start_date = self._get_today()
        if contract_ended:
            line.contract_end_date = last_day_of_last_month
        return f'Line {line_id} suspended for unpaid bill {new_bill_id}. Contract ended: {contract_ended}'

    def assert_data_refueling_amount(self, customer_id: str, line_id: str, expected_amount: float) -> bool:
        """
        Assert that the data refueling amount is as expected.
        """
        target_line = self._get_target_line(customer_id, line_id)
        return abs(target_line.data_refueling_gb - expected_amount) < 1e-06

    def assert_line_status(self, customer_id: str, line_id: str, expected_status: LineStatus) -> bool:
        """
        Assert that the line status is as expected.
        """
        target_line = self._get_target_line(customer_id, line_id)
        return target_line.status == expected_status

    def assert_overdue_bill_exists(self, customer_id: str, overdue_bill_id: str) -> bool:
        """
        Assert that the overdue bill exists.
        """
        customer = self.get_customer_by_id(customer_id)
        if not customer:
            raise ValueError(f'Customer {customer_id} not found')
        if overdue_bill_id not in customer.bill_ids:
            raise ValueError(f'Overdue bill {overdue_bill_id} not found')
        bill = self._get_bill_by_id(overdue_bill_id)
        if bill.status != BillStatus.OVERDUE:
            raise ValueError(f'Overdue bill {overdue_bill_id} is not overdue')
        return True

    def assert_no_overdue_bill(self, overdue_bill_id: str) -> bool:
        """
        Assert that either:
        - the overdue bill is not in the database
        - the overdue bill is paid
        """
        try:
            bill = self._get_bill_by_id(overdue_bill_id)
            if bill.status == BillStatus.PAID:
                return True
        except ValueError:
            return True
        return False


# ---- transcribed from src/tau2/domains/telecom/user_tools.py ----

class TelecomUserTools(ToolKitBase):
    """
    Provides methods to simulate user actions and agent instructions
    on a MockPhoneAttributes instance.
    """
    db: TelecomUserDB
    network_mode_preference: NetworkModePreference = NetworkModePreference.FOUR_G_5G_PREFERRED
    default_vpn_details: VpnDetails = VpnDetails(server_address='192.168.1.1', protocol='OpenVPN', server_performance=PerformanceLevel.EXCELLENT)

    def __init__(self, db: TelecomUserDB, regional_settings: Any | None=None):
        """
        Initializes
        """
        super().__init__(db)
        self.regional_settings = None

    @property
    def device(self) -> MockPhoneAttributes:
        """Returns the full current state of the device attributes."""
        return self.db.device

    @property
    def surroundings(self) -> UserSurroundings:
        """Returns the full current state of the surroundings attributes."""
        return self.db.surroundings

    def set_user_info(self, name: str, phone_number: str):
        """
        Sets the user's name and phone number.
        """
        self.db.surroundings.name = name
        self.db.surroundings.phone_number = phone_number

    def set_user_location(self, abroad: bool):
        """
        Sets the user's location to abroad or not.
        """
        self.db.surroundings.is_abroad = abroad

    @is_tool(ToolType.READ)
    def check_status_bar(self) -> str:
        """Shows what icons are currently visible in your phone's status bar (the area at the top of the screen). Displays network signal strength, mobile data status (enabled, disabled, data saver), Wi-Fi status, and battery level."""
        return f'Status Bar: {self._check_status_bar()}'

    def _check_status_bar(self) -> str:
        """
        Returns a string representation of the phone's status bar with basic indicators.
        Shows network signal, data connection type, wifi status, airplane mode, and battery level.
        """
        device = self.device
        indicators = []
        if device.airplane_mode:
            indicators.append('✈️ Airplane Mode')
        else:
            signal_map = {SignalStrength.NONE: '📵 No Signal', SignalStrength.POOR: '📶¹ Poor', SignalStrength.FAIR: '📶² Fair', SignalStrength.GOOD: '📶³ Good', SignalStrength.EXCELLENT: '📶⁴ Excellent'}
            indicators.append(signal_map.get(device.network_signal_strength, '📵 No Signal'))
            if device.network_technology_connected != NetworkTechnology.NONE:
                indicators.append(device.network_technology_connected.value)
            if device.data_enabled and device.network_technology_connected != NetworkTechnology.NONE:
                indicators.append('📱 Data Enabled')
                if device.data_saver_mode:
                    indicators.append('🔽 Data Saver')
            else:
                indicators.append('📵 Data Disabled')
        if device.wifi_enabled and device.wifi_connected:
            if device.wifi_ssid:
                indicators.append(f'📡 Connected to {device.wifi_ssid}')
            else:
                indicators.append('📡 Enabled')
        if device.vpn_connected:
            indicators.append('🔒 VPN Connected')
        battery_level = device.battery_level
        indicators.append(f'🔋 {battery_level}%')
        return ' | '.join(indicators)

    @is_tool(ToolType.READ)
    def check_network_status(self) -> str:
        """Checks your phone's connection status to cellular networks and Wi-Fi. Shows airplane mode status, signal strength, network type, whether mobile data is enabled, and whether data roaming is enabled."""
        status = self._check_network_status()
        lines = [f'Airplane Mode: {('ON' if status['airplane_mode'] else 'OFF')}', f'SIM Card Status: {status['sim_status'].value}', f'Cellular Connection: {status['connection_status'].value}', f'Cellular Signal: {status['signal_strength'].value}', f'Cellular Network Type: {status['network_technology'].value}', f'Mobile Data Enabled: {('Yes' if status['mobile_data_enabled'] else 'No')}', f'Data Roaming Enabled: {('Yes' if status['data_roaming_enabled'] else 'No')}', f'Wi-Fi Radio: {('ON' if status['wifi_enabled'] else 'OFF')}', f'Wi-Fi Connected: {('Yes' if status['wifi_connected'] else 'No')}']
        if status['wifi_connected']:
            lines.append(f'Connected Wi-Fi Network: {status['wifi_ssid']}')
        return '\n'.join(lines)

    def _check_network_status(self) -> Dict[str, Any]:
        """
        Returns a dictionary summarizing key network-related statuses.
        Useful for quick diagnosis by an agent.
        """
        return {'airplane_mode': self.device.airplane_mode, 'sim_status': self._check_sim_status(), 'connection_status': self.device.network_connection_status, 'signal_strength': self.device.network_signal_strength, 'network_technology': self.device.network_technology_connected, 'mobile_data_enabled': self.device.data_enabled, 'data_roaming_enabled': self.device.roaming_enabled, 'wifi_enabled': self.device.wifi_enabled, 'wifi_connected': self.device.wifi_connected, 'wifi_ssid': self.device.wifi_ssid}

    @is_tool(ToolType.READ)
    def check_network_mode_preference(self) -> str:
        """Shows the current network mode preference."""
        return f'Network Mode Preference: {self._check_network_mode_preference().value}'

    def _check_network_mode_preference(self) -> NetworkModePreference:
        """Returns the current network mode preference."""
        return self.device.network_mode_preference

    @is_tool(ToolType.WRITE)
    def set_network_mode_preference(self, mode: Union[NetworkModePreference, str]) -> str:
        """Changes the type of cellular network your phone prefers to connect to (e.g., 5G, LTE/4G, 3G). Higher-speed networks (LTE/5G) provide faster data but may use more battery."""
        valid_mode = self._set_network_mode_preference(mode)
        if valid_mode is None:
            return f"Failed to set network mode: '{mode}' is not a valid option. Please use one of: {', '.join([m.value for m in NetworkModePreference])}\nStatus Bar: {self._check_status_bar()}"
        status_update = f'Preferred Network Mode set to: {valid_mode.value}'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _set_network_mode_preference(self, mode: Union[NetworkModePreference, str]) -> Optional[NetworkModePreference]:
        """Sets the preferred network mode.
        This will trigger a network search.
        """
        try:
            if isinstance(mode, str):
                mode = NetworkModePreference(mode)
            self.device.network_mode_preference = mode
            self.simulate_network_search()
            return mode
        except ValueError:
            return None

    def _get_mobile_data_working(self) -> bool:
        """Returns True if mobile data is working, False otherwise.

        The mobile data not working when any of the following are true:
        - Airplane mode is on
        - No signal
        - No service
        - Data Roaming is not allowed and the user is abroad
        - Data is not enabled
        - Data usage is exceeded
        """
        if self.device.airplane_mode or self.device.network_signal_strength == SignalStrength.NONE:
            return False
        if self.device.network_connection_status == NetworkStatus.NO_SERVICE:
            return False
        if self.surroundings.is_abroad:
            if not self.device.roaming_enabled or not self.surroundings.roaming_allowed:
                return False
        if not self.device.data_enabled:
            return False
        if self.surroundings.mobile_data_usage_exceeded:
            return False
        return True

    @is_tool(ToolType.READ)
    def run_speed_test(self) -> str:
        """Measures your current internet connection speed (download speed). Provides information about connection quality and what activities it can support."""
        speed_mbps, description = self._run_speed_test()
        if speed_mbps is None:
            return f'Speed test failed: {description or 'Could not determine speed'}.'
        if description == 'Very Poor':
            advice = 'Connection is very slow. Basic web browsing might be difficult.'
        elif description == 'Poor':
            advice = 'Connection is slow. Web browsing may be sluggish, streaming difficult.'
        elif description == 'Fair':
            advice = 'Connection is okay for web browsing and some standard definition streaming.'
        elif description == 'Good':
            advice = 'Connection is good for most activities, including HD streaming.'
        elif description == 'Excellent':
            advice = 'Connection is very fast.'
        else:
            advice = ''
        return f'Speed Test Result: {speed_mbps:.2f} Mbps ({description}). {advice}'

    def _run_speed_test(self) -> Tuple[Optional[float], Optional[str]]:
        """
        Simulates running a speed test for mobile data based on current network conditions.
        Returns a tuple: (speed_mbps, description).

        The speed calculation takes into account multiple factors:
        1. Base Conditions:
           - Returns None if mobile data is not working
           - Reduces speed by 90% if VPN is connected with poor performance
           - Reduces speed by 50% if data saver mode is enabled

        2. Network Technology:
           - 2G: 0.1-0.4 Mbps
           - 3G: 1.0-5.0 Mbps
           - 4G: 10.0-50.0 Mbps
           - LTE: 15.0-100.0 Mbps
           - 5G: 50.0-500.0 Mbps

        3. Signal Strength Multipliers:
           - Poor: 20% of potential speed
           - Fair: 50% of potential speed
           - Good: 80% of potential speed
           - Excellent: 100% of potential speed

        The final speed is calculated as:
        (min_speed + max_speed)/2 * signal_factor * base_speed_factor

        Speed descriptions are categorized as:
        - < 1 Mbps: Very Poor
        - 1-5 Mbps: Poor
        - 5-25 Mbps: Fair
        - 25-100 Mbps: Good
        - > 100 Mbps: Excellent
        """
        if not self._get_mobile_data_working():
            return (None, 'No Connection')
        if self.device.vpn_connected and self.device.vpn_details and (self.device.vpn_details.server_performance == PerformanceLevel.POOR):
            base_speed_factor = 0.1
        else:
            base_speed_factor = 1.0
        if self.device.data_saver_mode:
            base_speed_factor *= 0.2
        tech_speed_map = {NetworkTechnology.TWO_G: (0.1, 0.4), NetworkTechnology.THREE_G: (1.0, 5.0), NetworkTechnology.FOUR_G: (10.0, 100.0), NetworkTechnology.FIVE_G: (50.0, 500.0), NetworkTechnology.NONE: (0.0, 0.0)}
        min_speed, max_speed = tech_speed_map.get(self.device.network_technology_connected, (0.0, 0.0))
        signal_factor_map = {SignalStrength.POOR: 0.2, SignalStrength.FAIR: 0.5, SignalStrength.GOOD: 0.8, SignalStrength.EXCELLENT: 1.0, SignalStrength.NONE: 0.0}
        signal_factor = signal_factor_map.get(self.device.network_signal_strength, 0.0)
        simulated_speed = (min_speed + max_speed) / 2.0 * signal_factor * base_speed_factor
        simulated_speed = round(simulated_speed, 2)
        desc = 'Unknown'
        if simulated_speed < 1:
            desc = 'Very Poor'
        elif simulated_speed < 5:
            desc = 'Poor'
        elif simulated_speed < 25:
            desc = 'Fair'
        elif simulated_speed < 100:
            desc = 'Good'
        else:
            desc = 'Excellent'
        return (simulated_speed, desc)

    @is_tool(ToolType.WRITE)
    def toggle_airplane_mode(self) -> str:
        """Toggles Airplane Mode ON or OFF. When ON, it disconnects all wireless communications including cellular, Wi-Fi, and Bluetooth.
        Returns the new state of airplane_mode.
        """
        new_state = self._toggle_airplane_mode()
        status_update = f'Airplane Mode is now {('ON' if new_state else 'OFF')}.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _toggle_airplane_mode(self) -> bool:
        """
        Toggles Airplane Mode ON or OFF. If turning OFF, simulates a network search.
        Returns the new state of airplane_mode.
        """
        current_airplane_mode_on = self.device.airplane_mode
        self.device.airplane_mode = not current_airplane_mode_on
        if current_airplane_mode_on:
            self.device.network_connection_status = NetworkStatus.SEARCHING
            if self.device.wifi_enabled:
                self.device.wifi_connected = False
                self.device.wifi_ssid = None
                self.device.wifi_signal_strength = SignalStrength.NONE
        elif not current_airplane_mode_on:
            self.device.wifi_connected = False
            self.device.wifi_ssid = None
            self.device.wifi_signal_strength = SignalStrength.NONE
            if self.device.vpn_connected:
                self._disconnect_vpn()
        self.simulate_network_search()
        return self.device.airplane_mode

    def turn_airplane_mode_on(self) -> str:
        """Turns Airplane Mode ON."""
        new_state = self._toggle_airplane_mode()
        if not new_state:
            new_state = self._toggle_airplane_mode()
        return 'Airplane Mode is now ON.'

    def turn_airplane_mode_off(self) -> str:
        """Turns Airplane Mode OFF."""
        new_state = self._toggle_airplane_mode()
        if new_state:
            new_state = self._toggle_airplane_mode()
        return 'Airplane Mode is now OFF.'

    @is_tool(ToolType.READ)
    def check_sim_status(self) -> str:
        """Checks if your SIM card is working correctly and displays its current status. Shows if the SIM is active, missing, or locked with a PIN or PUK code."""
        status = self._check_sim_status()
        status_map = {SimStatus.ACTIVE: 'Your SIM card is active and working.', SimStatus.MISSING: 'No SIM card detected in the phone.', SimStatus.LOCKED_PIN: 'The SIM card is locked with a PIN code.', SimStatus.LOCKED_PUK: 'The SIM card is locked with a PUK code.'}
        return status_map.get(status, f'Unknown SIM status: {status.value}')

    def _check_sim_status(self) -> SimStatus:
        """Returns the current status of the SIM card."""
        if self.device.sim_card_missing:
            return SimStatus.MISSING
        return self.device.sim_card_status

    @is_tool(ToolType.WRITE)
    def reseat_sim_card(self) -> str:
        """Simulates removing and reinserting your SIM card. This can help resolve recognition issues."""
        status_update = self._reseat_sim_card()
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _reseat_sim_card(self) -> str:
        """Re-seats the SIM card by removing and re-inserting it."""
        self.device.sim_card_missing = False
        self.simulate_network_search()
        assert not self.device.sim_card_missing
        assert self._check_sim_status() != SimStatus.MISSING
        return 'SIM card re-seated successfully.'

    def unseat_sim_card(self) -> str:
        """Un-seats the SIM card by removing it. This is fixed by calling reseat_sim_card()."""
        self.device.sim_card_missing = True
        self.simulate_network_search()
        assert self.device.sim_card_missing
        assert self._check_sim_status() == SimStatus.MISSING
        return 'SIM card un-seated successfully.'

    def lock_sim_card(self, mode: Literal['pin', 'puk']) -> str:
        """Locks the SIM card by setting the PIN. This cannot be fixed by calling a tool."""
        if mode == 'pin':
            self.device.sim_card_status = SimStatus.LOCKED_PIN
        elif mode == 'puk':
            self.device.sim_card_status = SimStatus.LOCKED_PUK
        self.simulate_network_search()
        if mode == 'pin':
            assert self.device.sim_card_status == SimStatus.LOCKED_PIN
        elif mode == 'puk':
            assert self.device.sim_card_status == SimStatus.LOCKED_PUK
        return f'SIM card locked successfully in {mode} mode.'

    @is_tool(ToolType.WRITE)
    def toggle_data(self) -> str:
        """Toggles your phone's mobile data connection ON or OFF. Controls whether your phone can use cellular data for internet access when Wi-Fi is unavailable.
        Returns the new data connection status.
        """
        new_state = self._toggle_data()
        status_update = f'Mobile Data is now {('ON' if new_state else 'OFF')}.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _toggle_data(self) -> bool:
        """Toggles the master Mobile Data switch. Returns the new state."""
        new_state = not self.device.data_enabled
        self.device.data_enabled = new_state
        self.simulate_network_search()
        return new_state

    def turn_data_on(self) -> str:
        """Turns Data ON."""
        self.device.data_enabled = True
        return 'Data connection restored.'

    def turn_data_off(self) -> str:
        """Turns Data OFF."""
        new_state = self._toggle_data()
        if new_state:
            new_state = self._toggle_data()
        return 'Data connection broken.'

    @is_tool(ToolType.WRITE)
    def toggle_roaming(self) -> str:
        """Toggles Data Roaming ON or OFF. When ON, your phone can use data networks in areas outside your carrier's coverage.
        Returns the new data roaming status.
        """
        new_state = self._toggle_roaming()
        status_update = f'Data Roaming is now {('ON' if new_state else 'OFF')}.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _toggle_roaming(self) -> bool:
        """Toggles the Data Roaming setting. Returns the new state."""
        new_state = not self.device.roaming_enabled
        self.device.roaming_enabled = new_state
        self.simulate_network_search()
        return new_state

    def turn_roaming_on(self) -> str:
        """Turns Data Roaming ON."""
        new_state = self._toggle_roaming()
        if not new_state:
            new_state = self._toggle_roaming()
        return 'Data Roaming is now ON.'

    def turn_roaming_off(self) -> str:
        """Turns Data Roaming OFF."""
        new_state = self._toggle_roaming()
        if new_state:
            new_state = self._toggle_roaming()
        return 'Data Roaming is now OFF.'

    @is_tool(ToolType.READ)
    def check_data_restriction_status(self) -> str:
        """Checks if your phone has any data-limiting features active. Shows if Data Saver mode is on."""
        status = self._check_data_restriction_status()
        lines = []
        if status['data_saver_mode']:
            lines.append('Data Saver mode is ON (limits data usage).')
        else:
            lines.append('Data Saver mode is OFF.')
        return '\n'.join(lines)

    def _check_data_restriction_status(self) -> Dict[str, bool]:
        """Checks global data saving/restriction settings."""
        return {'data_saver_mode': self.device.data_saver_mode}

    @is_tool(ToolType.WRITE)
    def toggle_data_saver_mode(self) -> str:
        """Toggles Data Saver mode ON or OFF. When ON, it reduces data usage, which may affect data speed.
        Returns the new data saver mode status.
        """
        new_state = self._toggle_data_saver_mode()
        status_update = f'Data Saver Mode is now {('ON' if new_state else 'OFF')}.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _toggle_data_saver_mode(self) -> bool:
        """Toggles Data Saver mode. Returns the new state."""
        new_state = not self.device.data_saver_mode
        self.device.data_saver_mode = new_state
        return new_state

    def turn_data_saver_mode_on(self) -> str:
        """Turns Data Saver mode ON."""
        new_state = self._toggle_data_saver_mode()
        if not new_state:
            new_state = self._toggle_data_saver_mode()
        return 'Data Saver Mode is now ON.'

    def turn_data_saver_mode_off(self) -> str:
        """Turns Data Saver mode OFF."""
        new_state = self._toggle_data_saver_mode()
        if new_state:
            new_state = self._toggle_data_saver_mode()
        return 'Data Saver Mode is now OFF.'

    @is_tool(ToolType.READ)
    def check_apn_settings(self) -> str:
        """Checks the technical APN settings your phone uses to connect to your carrier's mobile data network. Shows current APN name and MMSC URL for picture messaging."""
        settings = self._check_apn_settings()
        apn_name = settings.apn_name.value or 'Not Set'
        mmsc_url = settings.mmsc_url or 'Not Set'
        return f'Current APN Name: {apn_name}\nMMSC URL (for picture messages): {mmsc_url}\n(These are technical settings, usually best left unchanged.)'

    def _check_apn_settings(self) -> APNSettings:
        """Returns the currently active APN settings."""
        return self.device.active_apn_settings.model_copy(deep=True)

    @is_tool(ToolType.WRITE)
    def set_apn_settings(self, apn_settings: Union[APNSettings, dict]) -> str:
        """Sets the APN settings for the phone."""
        if isinstance(apn_settings, dict):
            apn_settings = APNSettings(**apn_settings)
        status_update = self._set_apn_settings(apn_settings)
        self.simulate_network_search()
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _set_apn_settings(self, apn_settings: APNSettings) -> str:
        """Sets the APN settings for the phone."""
        self.device.active_apn_settings = apn_settings
        return f'APN settings set to: {apn_settings.apn_name.value}'

    @is_tool(ToolType.WRITE)
    def reset_apn_settings(self) -> str:
        """Resets your APN settings to the default settings."""
        apn_status = self._reset_apn_settings()
        self.simulate_network_search()
        return f'{apn_status}\nStatus Bar: {self._check_status_bar()}'

    def _reset_apn_settings(self):
        """Resets your APN settings to the default settings. This will be applied at the next reboot."""
        self.device.active_apn_settings.reset_at_reboot = True
        return f'APN settings will reset at reboot.'

    def break_apn_settings(self) -> str:
        """Breaks the APN settings. This is fixed by calling reset_apn_settings()."""
        self.device.active_apn_settings.apn_name = APNNames.BROKEN
        self.simulate_network_search()
        assert self.device.network_connection_status == NetworkStatus.NO_SERVICE
        return 'APN settings broken. Please call reset_apn_settings() to fix.'

    def break_apn_mms_setting(self) -> str:
        """Breaks the APN MMS setting. This is fixed by calling reset_apn_settings()."""
        self.device.active_apn_settings.mmsc_url = None
        assert not self._can_send_mms()
        return 'APN MMS setting broken. Please call reset_apn_settings() to fix.'

    @is_tool(ToolType.READ)
    def check_wifi_status(self) -> str:
        """Checks your Wi-Fi connection status. Shows if Wi-Fi is turned on, which network you're connected to (if any), and the signal strength."""
        status = self._check_wifi_status()
        if not status['enabled']:
            return 'Wi-Fi is turned OFF.'
        if status['connected']:
            return f"Wi-Fi is ON and connected to '{status['ssid']}'. Signal strength: {status['signal_strength'].value}."
        else:
            return 'Wi-Fi is ON but not connected to any network.'

    def _check_wifi_status(self) -> Dict[str, Any]:
        """Returns the current Wi-Fi status details."""
        return {'enabled': self.device.wifi_enabled, 'connected': self.device.wifi_connected, 'ssid': self.device.wifi_ssid, 'signal_strength': self.device.wifi_signal_strength}

    @is_tool(ToolType.WRITE)
    def toggle_wifi(self) -> str:
        """Toggles your phone's Wi-Fi radio ON or OFF. Controls whether your phone can discover and connect to wireless networks for internet access.
        Returns the new Wi-Fi status.
        """
        new_state = self._toggle_wifi()
        if new_state is None:
            return f'Cannot change Wi-Fi settings while Airplane Mode is ON.\nStatus Bar: {self._check_status_bar()}'
        status_update = f'Wi-Fi is now {('ON' if new_state else 'OFF')}.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _toggle_wifi(self) -> Optional[bool]:
        """Toggles the Wi-Fi radio. Returns the new state."""
        if self.device.airplane_mode:
            return None
        new_state = not self.device.wifi_enabled
        self.device.wifi_enabled = new_state
        if not new_state:
            self.device.wifi_connected = False
            self.device.wifi_ssid = None
            self.device.wifi_signal_strength = SignalStrength.NONE
        return new_state

    @is_tool(ToolType.READ)
    def check_wifi_calling_status(self) -> str:
        """Checks if Wi-Fi Calling is enabled on your device. This feature allows you to make and receive calls over a Wi-Fi network instead of using the cellular network."""
        status = self._check_wifi_calling_status()
        enabled_str = 'ON' if status['enabled'] else 'OFF'
        return f'Wi-Fi Calling is currently turned {enabled_str}.'

    def _check_wifi_calling_status(self) -> Dict[str, bool]:
        """Returns the status of Wi-Fi Calling settings."""
        return {'enabled': self.device.wifi_calling_enabled, 'mms_enabled': self.device.wifi_calling_mms_over_wifi}

    @is_tool(ToolType.WRITE)
    def toggle_wifi_calling(self) -> str:
        """Toggles Wi-Fi Calling ON or OFF. This feature allows you to make and receive calls over Wi-Fi instead of the cellular network, which can help in areas with weak cellular signal.
        Returns the new Wi-Fi Calling status.
        """
        new_state = self._toggle_wifi_calling()
        status_update = f'Wi-Fi Calling is now {('ON' if new_state else 'OFF')}.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _toggle_wifi_calling(self) -> bool:
        """Toggles the Wi-Fi Calling setting. Returns the new state."""
        new_state = not self.device.wifi_calling_enabled
        self.device.wifi_calling_enabled = new_state
        return new_state

    def set_wifi_calling(self, enabled: bool, mms_over_wifi: Optional[bool]=None) -> str:
        """Set the Wi-Fi Calling setting. Set MMS over WIFI accordingly if provided."""
        if self.device.wifi_calling_enabled != enabled:
            self._toggle_wifi_calling()
        msg = f'Wi-Fi Calling is now {('ON' if enabled else 'OFF')}.'
        if mms_over_wifi is not None:
            self.device.wifi_calling_mms_over_wifi = mms_over_wifi
            msg += f'\nMMS over Wi-Fi is now {('ON' if mms_over_wifi else 'OFF')}.'
        return msg

    @is_tool(ToolType.READ)
    def check_vpn_status(self) -> str:
        """Checks if you're using a VPN (Virtual Private Network) connection. Shows if a VPN is active, connected, and displays any available connection details."""
        status = self._check_vpn_status()
        if status['connected']:
            details = status['details']
            if details:
                return f'VPN is ON and connected. Details: {details}'
            else:
                return 'VPN is ON and connected (no specific details available).'
        elif status['enabled_setting']:
            return 'VPN is turned ON in settings, but currently not connected.'
        else:
            return 'VPN is turned OFF.'

    def _check_vpn_status(self) -> Dict[str, Any]:
        """Returns the current VPN status and details if connected."""
        return {'enabled_setting': self.device.vpn_enabled_setting, 'connected': self.device.vpn_connected, 'details': self.device.vpn_details.model_dump() if self.device.vpn_details and self.device.vpn_connected else None}

    @is_tool(ToolType.WRITE)
    def connect_vpn(self) -> str:
        """Connects to your VPN (Virtual Private Network)."""
        connected = self._connect_vpn()
        if connected is None:
            return 'VPN already connected.'
        status_update = 'VPN connected successfully.' if connected else 'No VPN connection to connect.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _connect_vpn(self) -> Optional[bool]:
        """Connects to a VPN (Virtual Private Network).
        This will set the VPN connection to the default details.
        """
        if self.device.vpn_connected:
            return None
        self.device.vpn_connected = True
        self.device.vpn_details = self.default_vpn_details
        return True

    @is_tool(ToolType.WRITE)
    def disconnect_vpn(self) -> str:
        """Disconnects any active VPN (Virtual Private Network) connection. Stops routing your internet traffic through a VPN server, which might affect connection speed or access to content."""
        disconnected = self._disconnect_vpn()
        status_update = 'VPN disconnected successfully.' if disconnected else 'No active VPN connection to disconnect.'
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _disconnect_vpn(self) -> bool:
        """Disconnects any active VPN connection."""
        if not self.device.vpn_connected:
            return False
        self.device.vpn_connected = False
        self.device.vpn_details = None
        return True

    def break_vpn(self) -> str:
        """Breaks the VPN connection. Results in a slow mobile data."""
        self.connect_vpn()
        self.device.vpn_details.server_performance = PerformanceLevel.POOR
        return 'VPN connection broken.'

    @is_tool(ToolType.READ)
    def check_installed_apps(self) -> str:
        """Returns the name of all installed apps on the phone."""
        app_names = ', '.join(self._check_installed_apps())
        return f'The following apps are installed on the phone: {app_names}'

    def _check_installed_apps(self) -> list[str]:
        """Returns a list of all app names installed on the phone."""
        return list(self.device.app_statuses.keys())

    @is_tool(ToolType.READ)
    def check_app_status(self, app_name: str) -> str:
        """Checks detailed information about a specific app. Shows its permissions and background data usage settings."""
        app_status = self._check_app_status(app_name)
        if app_status is None:
            return f"App '{app_name}' not found on this phone."
        lines = [f'Status for App: {app_name}']
        allowed_perms = [name.replace('_', ' ').lower() for name, allowed in app_status.permissions.model_dump().items() if allowed]
        if not allowed_perms:
            lines.append(' - Permissions: None granted.')
        else:
            lines.append(' - Permissions Granted:')
            for perm in allowed_perms:
                lines.append(f'   - {perm}')
        return '\n'.join(lines)

    def _check_app_status(self, app_name: str) -> Optional[AppStatus]:
        """Gets the full status object for a specific app."""
        app_status = self.device.app_statuses.get(app_name)
        if app_status:
            return app_status.model_copy(deep=True)
        return None

    @is_tool(ToolType.READ)
    def check_app_permissions(self, app_name: str) -> str:
        """Checks what permissions a specific app currently has. Shows if the app has access to features like storage, camera, location, etc."""
        permissions = self._check_app_permissions(app_name)
        if permissions is None:
            return f"App '{app_name}' not found on this phone."
        allowed_perms = [name.replace('_', ' ').lower() for name, allowed in permissions.model_dump().items() if allowed]
        if not allowed_perms:
            return f"App '{app_name}' currently has no permissions granted."
        else:
            return f"App '{app_name}' has permission for: {', '.join(allowed_perms)}."

    def _check_app_permissions(self, app_name: str) -> Optional[AppPermissions]:
        """Gets the permissions status for a specific app."""
        app_status = self.device.app_statuses.get(app_name)
        if app_status:
            return app_status.permissions
        return None

    @is_tool(ToolType.WRITE)
    def grant_app_permission(self, app_name: str, permission: str) -> str:
        """Gives a specific permission to an app (like access to storage, camera, or location). Required for some app functions to work properly.

        Args:
            app_name: The name of the app to grant the permission to.
            permission: The permission to grant, should be lowercase.
        """
        success, message = self._grant_app_permission(app_name, permission)
        result = 'Success. ' if success else 'Error. '
        return f'{result}{message}\nStatus Bar: {self._check_status_bar()}'

    def _grant_app_permission(self, app_name: str, permission: str) -> Tuple[bool, str]:
        """Grants a specific permission to an app."""
        app_status = self.device.app_statuses.get(app_name)
        permission = permission.lower()
        if app_status:
            available_permissions = list(app_status.permissions.model_dump().keys())
            if permission not in available_permissions:
                return (False, f"Permission '{permission}' not tracked for app '{app_name}', available permissions: {available_permissions}")
            setattr(app_status.permissions, permission, True)
            return (True, f"Permission '{permission}' granted to app '{app_name}'.")
        else:
            return (False, f"App '{app_name}' not found. Cannot grant permission.")

    def remove_app_permission(self, app_name: str, permission: str) -> Tuple[bool, str]:
        """Removes a specific permission from an app."""
        app_status = self.device.app_statuses.get(app_name)
        permission = permission.lower()
        if app_status:
            if not hasattr(app_status.permissions, permission):
                return (False, f"Permission '{permission}' not tracked for app '{app_name}'.")
            setattr(app_status.permissions, permission, False)
            return (True, f"Permission '{permission}' removed from app '{app_name}'.")
        else:
            return (False, f"App '{app_name}' not found. Cannot remove permission.")

    @is_tool(ToolType.READ)
    def can_send_mms(self) -> str:
        """Checks if the default messaging app can send MMS messages."""
        result = self._can_send_mms()
        if result:
            return 'Your messaging app can send MMS messages.'
        else:
            return 'Your messaging app cannot send MMS messages.'

    def _can_send_mms(self) -> bool:
        """Checks if the default messaging app can send MMS messages."""
        if not self._get_mobile_data_working():
            return False
        if self.device.network_technology_connected == NetworkTechnology.TWO_G:
            return False
        if self.device.wifi_calling_enabled and self.device.wifi_calling_mms_over_wifi:
            return False
        if self.device.active_apn_settings.mmsc_url is None:
            return False
        msg_app = self.device.app_statuses.get('messaging')
        if msg_app is None:
            return False
        permission_ok = msg_app.permissions.storage and msg_app.permissions.sms
        return permission_ok

    @is_tool(ToolType.WRITE)
    def reboot_device(self) -> str:
        """Restarts your phone completely. This can help resolve many temporary software glitches by refreshing all running services and connections."""
        status_update = self._reboot_device()
        return f'{status_update}\nStatus Bar: {self._check_status_bar()}'

    def _reboot_device(self) -> str:
        """
        Simulates rebooting the device by:
        0. Resetting APN settings if required
        1. Resetting network connection status to SEARCHING and triggering a network search
        """
        lines = []
        if self.device.active_apn_settings.reset_at_reboot:
            lines.append('Resetting APN settings...')
            self.device.active_apn_settings = APNSettings()
        lines.append('Restarting network services...')
        self.device.network_connection_status = NetworkStatus.SEARCHING
        self.simulate_network_search()
        return '\n'.join(lines)

    def simulate_network_search(self):
        """
        Simulates the outcome of a cellular network search based on SIM status.
        This function can be used to update the network_connection_status, technology, and signal strength.
        """
        sim_status = self._check_sim_status()
        if sim_status == SimStatus.ACTIVE:
            self.device.network_connection_status = NetworkStatus.CONNECTED
            pref = self.device.network_mode_preference
            if pref == NetworkModePreference.FOUR_G_5G_PREFERRED:
                five_g_signal = self.surroundings.signal_strength.get(NetworkTechnology.FIVE_G, SignalStrength.NONE)
                if five_g_signal == SignalStrength.NONE:
                    self.device.network_technology_connected = NetworkTechnology.FOUR_G
                    self.device.network_signal_strength = self.surroundings.signal_strength.get(NetworkTechnology.FOUR_G, SignalStrength.NONE)
                else:
                    self.device.network_technology_connected = NetworkTechnology.FIVE_G
                    self.device.network_signal_strength = five_g_signal
            elif pref == NetworkModePreference.FOUR_G_ONLY:
                self.device.network_technology_connected = NetworkTechnology.FOUR_G
                self.device.network_signal_strength = self.surroundings.signal_strength.get(NetworkTechnology.FOUR_G, SignalStrength.NONE)
            elif pref == NetworkModePreference.THREE_G_ONLY:
                self.device.network_technology_connected = NetworkTechnology.THREE_G
                self.device.network_signal_strength = self.surroundings.signal_strength.get(NetworkTechnology.THREE_G, SignalStrength.NONE)
            elif pref == NetworkModePreference.TWO_G_ONLY:
                self.device.network_technology_connected = NetworkTechnology.TWO_G
                self.device.network_signal_strength = self.surroundings.signal_strength.get(NetworkTechnology.TWO_G, SignalStrength.NONE)
            else:
                self.device.network_technology_connected = NetworkTechnology.FOUR_G
                self.device.network_signal_strength = self.surroundings.signal_strength.get(NetworkTechnology.FOUR_G, SignalStrength.NONE)
        elif sim_status in [SimStatus.MISSING]:
            self.device.network_connection_status = NetworkStatus.NO_SERVICE
            self.device.network_technology_connected = NetworkTechnology.NONE
            self.device.network_signal_strength = SignalStrength.NONE
        elif sim_status in [SimStatus.LOCKED_PIN, SimStatus.LOCKED_PUK]:
            self.device.network_connection_status = NetworkStatus.NO_SERVICE
            self.device.network_technology_connected = NetworkTechnology.NONE
            self.device.network_signal_strength = SignalStrength.NONE
        else:
            self.device.network_connection_status = NetworkStatus.NO_SERVICE
            self.device.network_technology_connected = NetworkTechnology.NONE
            self.device.network_signal_strength = SignalStrength.NONE
        if self.device.airplane_mode:
            self.device.network_connection_status = NetworkStatus.NO_SERVICE
            self.device.network_technology_connected = NetworkTechnology.NONE
            self.device.network_signal_strength = SignalStrength.NONE
        if self.device.active_apn_settings.apn_name == APNNames.BROKEN:
            self.device.network_connection_status = NetworkStatus.NO_SERVICE
            self.device.network_technology_connected = NetworkTechnology.NONE
            self.device.network_signal_strength = SignalStrength.NONE
        if not self.surroundings.line_active:
            self.device.network_connection_status = NetworkStatus.NO_SERVICE
            self.device.network_technology_connected = NetworkTechnology.NONE
            self.device.network_signal_strength = SignalStrength.NONE

    @is_tool(ToolType.READ)
    def check_payment_request(self) -> str:
        """
        Checks if the agent has sent you a payment request.
        """
        payment_request = self._check_payment_request()
        if payment_request is None:
            return 'No payment request has been made.'
        currency = 'USD'
        return f'You have a payment request for bill {payment_request.bill_id} of {payment_request.amount_due} {currency}.'

    def _check_payment_request(self) -> Optional[PaymentRequest]:
        """
        Checks if a payment request has been made.
        """
        if self.surroundings.payment_request is None:
            return None
        return self.surroundings.payment_request

    @is_tool(ToolType.WRITE)
    def make_payment(self) -> str:
        """
        Makes a payment for the bill that the agent has sent you.
        """
        msg = self._make_payment()
        if msg is None:
            return 'You do not have a payment request.'
        return msg

    def _make_payment(self) -> Optional[str]:
        """
        Makes a payment for a specific bill.
        """
        payment_request = self._check_payment_request()
        if payment_request is None:
            return None
        payment_request.paid = True
        currency = 'USD'
        return f'Payment of {payment_request.amount_due} {currency} has been made for bill {payment_request.bill_id}.'

    def assert_airplane_mode_status(self, expected_status: bool) -> bool:
        """
        Assert that the airplane mode status is as expected.
        """
        return self.device.airplane_mode == expected_status

    def assert_service_status(self, expected_status: str) -> bool:
        """
        Assert that the network connection status is as expected.
        """
        return self.device.network_connection_status == NetworkStatus(expected_status)

    def assert_mobile_data_status(self, expected_status: bool) -> bool:
        """
        Assert that the mobile data status is as expected.
        """
        return self._get_mobile_data_working() == expected_status

    def assert_mobile_roaming_status(self, expected_status: bool) -> bool:
        """
        Assert that the roaming status is as expected.
        """
        return self.device.roaming_enabled == expected_status

    def assert_mobile_data_saver_mode_status(self, expected_status: bool) -> bool:
        """
        Assert that the data saver mode status is as expected.
        """
        return self.device.data_saver_mode == expected_status

    def assert_internet_speed(self, expected_speed: float, expected_desc: Optional[str]=None) -> bool:
        """
        Assert that the internet speed is as expected.
        """
        speed, desc = self._run_speed_test()
        speed = speed or 0.0
        if expected_desc is None:
            return speed >= expected_speed
        else:
            return speed >= expected_speed and desc.lower() == expected_desc.lower()

    def assert_internet_not_excellent(self) -> bool:
        """
        Assert that the internet speed is not excellent.
        """
        speed, desc = self._run_speed_test()
        return desc.lower() != 'excellent'

    def assert_can_send_mms(self, expected_status: bool) -> bool:
        """
        Assert that the default messaging app can send MMS messages.
        """
        return self._can_send_mms() == expected_status

    def assert_mobile_data_usage_exceeded(self, expected_status: bool) -> bool:
        """
        Assert that the mobile data usage exceeded status is as expected.
        """
        return self.surroundings.mobile_data_usage_exceeded == expected_status


# ---- transcribed from src/tau2/domains/telecom/environment.py ----


class TelecomEnvironment(Environment):
    tools: TelecomTools
    user_tools: TelecomUserTools

    def sync_tools(self):
        """
        Sync the tools with the user's surroundings.
        If the line is roaming enabled, then the user is allowed to roam.
        """
        if self.user_tools.db.surroundings.phone_number is None:
            return
        phone_number = self.user_tools.db.surroundings.phone_number
        line = self.tools._get_line_by_phone(phone_number)
        if line is None:
            raise ValueError(f"Wrong scenario, line not found for phone number: {phone_number}")
        if line.status == LineStatus.ACTIVE:
            self.user_tools.db.surroundings.line_active = True
        else:
            self.user_tools.db.surroundings.line_active = False
        if line.roaming_enabled:
            self.user_tools.db.surroundings.roaming_allowed = True
        else:
            self.user_tools.db.surroundings.roaming_allowed = False
        plan = self.tools._get_plan_by_id(line.plan_id)
        if plan is None:
            raise ValueError(f"Wrong scenario, invalid plan id ({line.plan_id}) for the phone number {phone_number}")
        if line.data_used_gb >= plan.data_limit_gb + line.data_refueling_gb:
            self.user_tools.db.surroundings.mobile_data_usage_exceeded = True
        else:
            self.user_tools.db.surroundings.mobile_data_usage_exceeded = False
        current_payment_request = self.user_tools.db.surroundings.payment_request
        if current_payment_request is not None:
            if current_payment_request.paid:
                self.tools._set_bill_to_paid(current_payment_request.bill_id)
                self.user_tools.db.surroundings.payment_request = None
        current_payment_request = self.user_tools.db.surroundings.payment_request
        if current_payment_request is None:
            customer = self.tools.get_customer_by_phone(phone_number)
            bills = self.tools._get_bills_awaiting_payment(customer)
            if len(bills) != 0:
                bill = bills[0]
                self.user_tools.db.surroundings.payment_request = PaymentRequest(bill_id=bill.bill_id, amount_due=bill.total_due)


def telecom_policy(raw: Path) -> str:
    """`get_environment(policy_type="manual")`: main policy and tech-support manual in their tags."""
    main_policy = (raw / "main_policy.md").read_text(encoding="utf-8")
    tech_support_policy = (raw / "tech_support_manual.md").read_text(encoding="utf-8")
    return (
        "<main_policy>\n"
        + main_policy
        + "\n</main_policy>\n"
        + "<tech_support_policy>\n"
        + tech_support_policy
        + "\n</tech_support_policy>"
    )


def load_dbs(raw: Path) -> tuple[TelecomDB, TelecomUserDB]:
    db = TelecomDB.model_validate(tomllib.loads((raw / "db.toml").read_text(encoding="utf-8")))
    user_db = TelecomUserDB.model_validate(tomllib.loads((raw / "user_db.toml").read_text(encoding="utf-8")))
    return db, user_db


def fresh_environment(policy: str, db: TelecomDB, user_db: TelecomUserDB) -> TelecomEnvironment:
    """`get_environment()`: copies of the pinned agent and user databases."""
    return TelecomEnvironment("telecom", policy, TelecomTools(db.model_copy(deep=True)), TelecomUserTools(user_db.model_copy(deep=True)))


# Upstream `Tool.openai_schema` of the agent's and the user's tools (rendered from the pinned commit).
_AGENT_TOOLS_JSON = r'''[
{
"type": "function",
"function": {
"name": "get_customer_by_phone",
"description": "Finds a customer by their primary contact or line phone number.",
"parameters": {
"properties": {
"phone_number": {
"description": "The phone number to search for.",
"title": "Phone Number",
"type": "string"
}
},
"required": [
"phone_number"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_customer_by_id",
"description": "Retrieves a customer directly by their unique ID.",
"parameters": {
"properties": {
"customer_id": {
"description": "The unique identifier of the customer.",
"title": "Customer Id",
"type": "string"
}
},
"required": [
"customer_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_customer_by_name",
"description": "Searches for customers by name and DOB. May return multiple matches if names are similar,\n\nDOB helps disambiguate.",
"parameters": {
"properties": {
"full_name": {
"description": "The full name of the customer.",
"title": "Full Name",
"type": "string"
},
"dob": {
"description": "Date of birth for verification, in the format YYYY-MM-DD.",
"title": "Dob",
"type": "string"
}
},
"required": [
"full_name",
"dob"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_details_by_id",
"description": "Retrieves the details for a given ID.\n\nThe ID must be a valid ID for a Customer, Line, Device, Bill, or Plan.",
"parameters": {
"properties": {
"id": {
"description": "The ID of the object to retrieve.",
"title": "Id",
"type": "string"
}
},
"required": [
"id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "suspend_line",
"description": "Suspends a specific line (max 6 months).\n\nChecks: Line status must be Active.\nLogic: Sets line status to Suspended, records suspension_start_date.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the line.",
"title": "Customer Id",
"type": "string"
},
"line_id": {
"description": "ID of the line to suspend.",
"title": "Line Id",
"type": "string"
},
"reason": {
"description": "Reason for suspension.",
"title": "Reason",
"type": "string"
}
},
"required": [
"customer_id",
"line_id",
"reason"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "resume_line",
"description": "Resumes a suspended line.\n\nChecks: Line status must be Suspended or Pending Activation.\nLogic: Sets line status to Active, clears suspension_start_date.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the line.",
"title": "Customer Id",
"type": "string"
},
"line_id": {
"description": "ID of the line to resume.",
"title": "Line Id",
"type": "string"
}
},
"required": [
"customer_id",
"line_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_bills_for_customer",
"description": "Retrieves a list of the customer's bills, most recent first.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer.",
"title": "Customer Id",
"type": "string"
},
"limit": {
"default": 12,
"description": "Maximum number of bills to return.",
"title": "Limit",
"type": "integer"
}
},
"required": [
"customer_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "send_payment_request",
"description": "Sends a payment request to the customer for a specific bill.\n\nChecks:\n    - Customer exists\n    - Bill exists and belongs to the customer\n    - No other bills are already awaiting payment for this customer\nLogic: Sets bill status to AWAITING_PAYMENT and notifies customer.\nWarning: This method does not check if the bill is already PAID.\nAlways check the bill status before calling this method.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the bill.",
"title": "Customer Id",
"type": "string"
},
"bill_id": {
"description": "ID of the bill to send payment request for.",
"title": "Bill Id",
"type": "string"
}
},
"required": [
"customer_id",
"bill_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_data_usage",
"description": "Retrieves current billing cycle data usage for a line, including data\n\nrefueling amount, data limit, and cycle end date.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the line.",
"title": "Customer Id",
"type": "string"
},
"line_id": {
"description": "ID of the line to check usage for.",
"title": "Line Id",
"type": "string"
}
},
"required": [
"customer_id",
"line_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "enable_roaming",
"description": "Enables international roaming on a line.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the line.",
"title": "Customer Id",
"type": "string"
},
"line_id": {
"description": "ID of the line to enable roaming for.",
"title": "Line Id",
"type": "string"
}
},
"required": [
"customer_id",
"line_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "disable_roaming",
"description": "Disables international roaming on a line.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the line.",
"title": "Customer Id",
"type": "string"
},
"line_id": {
"description": "ID of the line to disable roaming for.",
"title": "Line Id",
"type": "string"
}
},
"required": [
"customer_id",
"line_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "transfer_to_human_agents",
"description": "Transfer the user to a human agent, with a summary of the user's issue.\n\nOnly transfer if\n -  the user explicitly asks for a human agent\n -  given the policy and the available tools, you cannot solve the user's issue.",
"parameters": {
"properties": {
"summary": {
"description": "A summary of the user's issue.",
"title": "Summary",
"type": "string"
}
},
"required": [
"summary"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "refuel_data",
"description": "Refuels data for a specific line, adding to the customer's bill.\n\nChecks: Line status must be Active, Customer owns the line.\nLogic: Adds data to the line and charges customer based on the plan's refueling rate.",
"parameters": {
"properties": {
"customer_id": {
"description": "ID of the customer who owns the line.",
"title": "Customer Id",
"type": "string"
},
"line_id": {
"description": "ID of the line to refuel data for.",
"title": "Line Id",
"type": "string"
},
"gb_amount": {
"description": "Amount of data to add in gigabytes.",
"title": "Gb Amount",
"type": "number"
}
},
"required": [
"customer_id",
"line_id",
"gb_amount"
],
"title": "parameters",
"type": "object"
}
}
}
]'''
_USER_TOOLS_JSON = r'''[
{
"type": "function",
"function": {
"name": "check_status_bar",
"description": "Shows what icons are currently visible in your phone's status bar (the area at the top of the screen). Displays network signal strength, mobile data status (enabled, disabled, data saver), Wi-Fi status, and battery level.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_network_status",
"description": "Checks your phone's connection status to cellular networks and Wi-Fi. Shows airplane mode status, signal strength, network type, whether mobile data is enabled, and whether data roaming is enabled.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_network_mode_preference",
"description": "Shows the current network mode preference.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "set_network_mode_preference",
"description": "Changes the type of cellular network your phone prefers to connect to (e.g., 5G, LTE/4G, 3G). Higher-speed networks (LTE/5G) provide faster data but may use more battery.",
"parameters": {
"$defs": {
"NetworkModePreference": {
"enum": [
"4g_5g_preferred",
"4g_only",
"3g_only",
"2g_only"
],
"title": "NetworkModePreference",
"type": "string"
}
},
"properties": {
"mode": {
"anyOf": [
{
"$ref": "#/$defs/NetworkModePreference"
},
{
"type": "string"
}
],
"title": "Mode"
}
},
"required": [
"mode"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "run_speed_test",
"description": "Measures your current internet connection speed (download speed). Provides information about connection quality and what activities it can support.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "toggle_airplane_mode",
"description": "Toggles Airplane Mode ON or OFF. When ON, it disconnects all wireless communications including cellular, Wi-Fi, and Bluetooth.\n\nReturns the new state of airplane_mode.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_sim_status",
"description": "Checks if your SIM card is working correctly and displays its current status. Shows if the SIM is active, missing, or locked with a PIN or PUK code.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "reseat_sim_card",
"description": "Simulates removing and reinserting your SIM card. This can help resolve recognition issues.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "toggle_data",
"description": "Toggles your phone's mobile data connection ON or OFF. Controls whether your phone can use cellular data for internet access when Wi-Fi is unavailable.\n\nReturns the new data connection status.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "toggle_roaming",
"description": "Toggles Data Roaming ON or OFF. When ON, your phone can use data networks in areas outside your carrier's coverage.\n\nReturns the new data roaming status.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_data_restriction_status",
"description": "Checks if your phone has any data-limiting features active. Shows if Data Saver mode is on.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "toggle_data_saver_mode",
"description": "Toggles Data Saver mode ON or OFF. When ON, it reduces data usage, which may affect data speed.\n\nReturns the new data saver mode status.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_apn_settings",
"description": "Checks the technical APN settings your phone uses to connect to your carrier's mobile data network. Shows current APN name and MMSC URL for picture messaging.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "set_apn_settings",
"description": "Sets the APN settings for the phone.",
"parameters": {
"$defs": {
"APNNames": {
"enum": [
"internet",
"broken"
],
"title": "APNNames",
"type": "string"
},
"APNSettings": {
"additionalProperties": false,
"description": "Represents the configuration for a single Access Point Name (APN).",
"properties": {
"apn_name": {
"$ref": "#/$defs/APNNames",
"default": "internet",
"description": "The name identifier for the APN connection."
},
"reset_at_reboot": {
"default": false,
"description": "Whether the APN settings will be reset at the next reboot.",
"title": "Reset At Reboot",
"type": "boolean"
},
"mms_apn": {
"anyOf": [
{
"type": "string"
},
{
"type": "null"
}
],
"default": "mms",
"description": "Specific APN name used for MMS traffic, if different from general data.",
"title": "Mms Apn"
},
"mmsc_url": {
"anyOf": [
{
"type": "string"
},
{
"type": "null"
}
],
"default": "http://mms.carrier.com/mms/wapenc",
"description": "The URL of the Multimedia Messaging Service Center (MMSC). Crucial for MMS.",
"title": "Mmsc Url"
},
"mms_proxy": {
"anyOf": [
{
"type": "string"
},
{
"type": "null"
}
],
"default": null,
"description": "The proxy server address required for MMS traffic on some networks.",
"title": "Mms Proxy"
},
"mms_port": {
"anyOf": [
{
"type": "integer"
},
{
"type": "null"
}
],
"default": null,
"description": "The proxy server port required for MMS traffic on some networks.",
"title": "Mms Port"
}
},
"title": "APNSettings",
"type": "object"
}
},
"properties": {
"apn_settings": {
"anyOf": [
{
"$ref": "#/$defs/APNSettings"
},
{
"additionalProperties": true,
"type": "object"
}
],
"title": "Apn Settings"
}
},
"required": [
"apn_settings"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "reset_apn_settings",
"description": "Resets your APN settings to the default settings.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_wifi_status",
"description": "Checks your Wi-Fi connection status. Shows if Wi-Fi is turned on, which network you're connected to (if any), and the signal strength.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "toggle_wifi",
"description": "Toggles your phone's Wi-Fi radio ON or OFF. Controls whether your phone can discover and connect to wireless networks for internet access.\n\nReturns the new Wi-Fi status.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_wifi_calling_status",
"description": "Checks if Wi-Fi Calling is enabled on your device. This feature allows you to make and receive calls over a Wi-Fi network instead of using the cellular network.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "toggle_wifi_calling",
"description": "Toggles Wi-Fi Calling ON or OFF. This feature allows you to make and receive calls over Wi-Fi instead of the cellular network, which can help in areas with weak cellular signal.\n\nReturns the new Wi-Fi Calling status.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_vpn_status",
"description": "Checks if you're using a VPN (Virtual Private Network) connection. Shows if a VPN is active, connected, and displays any available connection details.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "connect_vpn",
"description": "Connects to your VPN (Virtual Private Network).",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "disconnect_vpn",
"description": "Disconnects any active VPN (Virtual Private Network) connection. Stops routing your internet traffic through a VPN server, which might affect connection speed or access to content.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_installed_apps",
"description": "Returns the name of all installed apps on the phone.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_app_status",
"description": "Checks detailed information about a specific app. Shows its permissions and background data usage settings.",
"parameters": {
"properties": {
"app_name": {
"title": "App Name",
"type": "string"
}
},
"required": [
"app_name"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_app_permissions",
"description": "Checks what permissions a specific app currently has. Shows if the app has access to features like storage, camera, location, etc.",
"parameters": {
"properties": {
"app_name": {
"title": "App Name",
"type": "string"
}
},
"required": [
"app_name"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "grant_app_permission",
"description": "Gives a specific permission to an app (like access to storage, camera, or location). Required for some app functions to work properly.",
"parameters": {
"properties": {
"app_name": {
"description": "The name of the app to grant the permission to.",
"title": "App Name",
"type": "string"
},
"permission": {
"description": "The permission to grant, should be lowercase.",
"title": "Permission",
"type": "string"
}
},
"required": [
"app_name",
"permission"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "can_send_mms",
"description": "Checks if the default messaging app can send MMS messages.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "reboot_device",
"description": "Restarts your phone completely. This can help resolve many temporary software glitches by refreshing all running services and connections.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "check_payment_request",
"description": "Checks if the agent has sent you a payment request.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "make_payment",
"description": "Makes a payment for the bill that the agent has sent you.",
"parameters": {
"properties": {},
"title": "parameters",
"type": "object"
}
}
}
]'''
TELECOM_AGENT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = tuple(json.loads(_AGENT_TOOLS_JSON))
TELECOM_USER_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = tuple(json.loads(_USER_TOOLS_JSON))
TELECOM_AGENT_TOOL_SPECS = tool_specs(TELECOM_AGENT_TOOL_SCHEMAS)
TELECOM_USER_TOOL_SPECS = tool_specs(TELECOM_USER_TOOL_SCHEMAS)


SOURCES: tuple[Source, ...] = (
    Source(file="db.toml", url=f"{_RAW}/domains/telecom/db.toml", sha256="562d647ef9d7df8df91eafd8ee76036e707c8f9e32aaedc4a7fde06975aea2c0"),
    Source(file="user_db.toml", url=f"{_RAW}/domains/telecom/user_db.toml", sha256="4886107ea0c16f8e16d74bef91cfb557de61822afe9361f5a9b241806aea2e4c"),
    Source(file="main_policy.md", url=f"{_RAW}/domains/telecom/main_policy.md", sha256="95943844a0cf11fdf0e2842b483b81d9f9338aa53235712ed131db075d086ed7"),
    Source(file="tech_support_manual.md", url=f"{_RAW}/domains/telecom/tech_support_manual.md", sha256="015a3ee49ec8c199c5e1a059c922081937b92cf3a5ea74fedbc4357816f389ba"),
    Source(file="tasks.json", url=f"{_RAW}/domains/telecom/tasks.json", sha256="37e562e1ae3242577407e1303b1548bc64e7ea68e37d36173e6747990ceaf8a4"),
    Source(file="split_tasks.json", url=f"{_RAW}/domains/telecom/split_tasks.json", sha256="605b488bb9a6acb3c7f4505240a855fdc8681d09aadb16a8f38b2efcfc5c3aec"),
    Source(file="pack.yaml", url=f"{_RAW}/multilingual/en/pack.yaml", sha256="6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435"),
    Source(file="telecom_tasks_en.json", url=f"{_RAW}/multilingual/en/telecom_tasks_en.json", sha256="e0e83ebc389bf561901f38b4e60522a16ebace8428d1f2b0dbae50921a249875"),
    Source(file="telecom_metadata_en.json", url=f"{_RAW}/multilingual/en/telecom_metadata_en.json", sha256="ec0130b2285e582ea75d824f1735f872e7900b0623a30f76f8c3735112ccfd8b"),
)


def check_ready(raw_dir: Path | None = None) -> None:
    """Verify the pinned `tau2_telecom` raw files exist, else raise `Misconfigured`."""
    base = (raw_dir or (dataset.default_data_dir() / "tau2_telecom" / "raw")).expanduser()
    missing = [fn for fn in REQUIRED_RAW_FILES if not (base / fn).is_file()]
    if missing:
        raise Misconfigured(f"tau2_telecom raw files missing ({', '.join(missing)}); run: benchrunner ingest tau2_telecom --fetch")


def _issue_category(task_id: str) -> str:
    return task_id.split("]", 1)[0].lstrip("[") if task_id.startswith("[") else "other"


def run_tasks(raw: Path) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    """The English text run's population: the registry `base` split with the pack's reviewed same-id replacements.

    Returns `(task_id, split, task, metadata)` in BenchRunner's case order (upstream `train` then `test`).
    """
    tasks = {str(t["id"]): t for t in json.loads((raw / "tasks.json").read_text(encoding="utf-8"))}
    splits = json.loads((raw / "split_tasks.json").read_text(encoding="utf-8"))
    replacements = {str(t["id"]): t for t in json.loads((raw / "telecom_tasks_en.json").read_text(encoding="utf-8"))}
    metadata = json.loads((raw / "telecom_metadata_en.json").read_text(encoding="utf-8"))
    if set(replacements) != set(metadata) or any(str(m.get("canonical_task_id")) != tid for tid, m in metadata.items()):
        raise ValueError("telecom language pack: metadata must cover exactly the replacement tasks, keeping their ids")
    base = [str(t) for t in splits["base"]]
    if not set(replacements) <= set(base):
        raise ValueError("telecom language pack replaces tasks outside the base split")
    ordered = [(str(t), "dev") for t in splits["train"]] + [(str(t), "heldout") for t in splits["test"]]
    if sorted(t for t, _ in ordered) != sorted(base):
        raise ValueError("telecom train/test splits do not partition the base split")
    return [(tid, split, replacements.get(tid, tasks[tid]), metadata.get(tid) or {"canonical_task_id": tid}) for tid, split in ordered]


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    """Upstream `telecom` base split (114 tasks, 50 replaced by the English pack's reviewed versions).

    The task id names the device faults, so it stays out of `items.jsonl`; the rendered user prompt, initial
    state and env assertions go to `aux.jsonl` (environment-private), the gold end state to `key.jsonl`.
    """
    db, user_db = load_dbs(raw)
    policy = telecom_policy(raw)
    pack = load_pack(raw)
    for seed, (tid, split, task, entry) in enumerate(run_tasks(raw)):
        cid = f"telecom-{seed:03d}"
        initial = task.get("initial_state") or {}
        if initial.get("message_history") or task.get("agent_opener") is not None:
            raise ValueError(f"telecom task {tid}: message history / agent opener are not supported by this adapter")
        criteria = key_criteria(task)
        environment = fresh_environment(policy, db, user_db)
        environment.set_state(initial.get("initialization_data"), initial.get("initialization_actions"), [])
        apply_gold_actions(environment, criteria["expected_actions"])
        persona_id = assign_persona(pack, entry)
        prompt = build_user_system_prompt(
            render_user_scenario(task["user_scenario"]), persona_guidelines_text(pack, persona_id, "telecom"), use_tools=True
        )
        case = Case(
            id=cid,
            payload={"seed": seed, "domain": "telecom"},
            group=cid,
            split=split,
            aux={
                "task_id": tid,
                "persona_id": persona_id,
                "user_system_prompt": prompt,
                "initialization_data": initial.get("initialization_data"),
                "initialization_actions": initial.get("initialization_actions"),
                "env_assertions": criteria.get("env_assertions"),
            },
        )
        yield case, {
            "seed": seed,
            "task_id": tid,
            "split": split,
            "band": _issue_category(tid),
            **criteria,
            "expected_db_hash": environment.get_db_hash(),
            "expected_user_db_hash": environment.get_user_db_hash(),
        }


class Tau2TelecomEnv(Tau2AirlineEnv):
    """One upstream telecom call: the agent's carrier tools, the user simulator's phone tools."""

    domain = "telecom"
    benchmark_dir = "tau2_telecom"
    tool_schemas = TELECOM_AGENT_TOOL_SCHEMAS
    tool_specs = TELECOM_AGENT_TOOL_SPECS
    user_tool_specs = TELECOM_USER_TOOL_SPECS

    def _check_ready(self, raw: Path) -> None:
        check_ready(raw)

    def _policy(self, raw: Path) -> str:
        return telecom_policy(raw)

    def _load_dbs(self, raw: Path) -> dict[str, Any]:
        return {name: tomllib.loads((raw / f"{name}.toml").read_text(encoding="utf-8")) for name in ("db", "user_db")}



def _user_instructions(answer: Mapping[str, Any]) -> list[str]:
    """Ask the user, in order, for each device action the golden trajectory has the user perform."""
    return [
        f"Please do this on your phone now: {a['name']} with arguments {json.dumps(a['arguments'], sort_keys=True)}."
        for a in answer.get("expected_actions") or ()
        if a.get("requestor") == "user"
    ]


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    return gold_solver_for(answers, user_turns=_user_instructions)


CONFORMANCE_OPENING = "Hi, my phone's mobile service is not working properly."
CONFORMANCE_STOP = "Thank you, that is everything I needed. ###STOP###"


_DEVICE_REQUEST = re.compile(r"Please do this on your phone now: (\w+) with arguments (\{.*\})\.\Z", re.DOTALL)


def conformance_user_reply(request: ModelRequest) -> str | ModelCompletion:
    """Offline user simulator for `verify`: open the call, perform each device action the agent asks for with a native
    tool call (the gold solver asks in `_user_instructions`' words), then end the call with upstream's stop token.

    In the role-flipped history the agent's turns are `user` messages and the phone's results are `tool` messages.
    """
    if not any(m.get("role") == "assistant" for m in request.messages):
        return CONFORMANCE_OPENING
    last = request.messages[-1]
    if last.get("role") == "tool":
        return "Done, I did that on my phone."
    match = _DEVICE_REQUEST.match(str(last.get("content") or ""))
    if match:
        try:
            arguments = json.loads(match.group(2))
        except ValueError:
            arguments = None
        if isinstance(arguments, dict):
            call_id = f"conformance_{sum(1 for m in request.messages if m.get('role') == 'tool')}"
            return ModelCompletion(tool_calls=(ToolCall(id=call_id, name=match.group(1), arguments=arguments),))
    return CONFORMANCE_STOP


GRADING_REVISION = "tau2-v2.0-telecom-eval-all-replay-v1"

SCORER_NOTE = (
    "tau2_telecom reproduces `tau2 run --domain telecom` (custom run, English pack, seed 300, base split of 114 tasks "
    "with the pack's 50 reviewed replacements): the pinned telecom domain (agent carrier "
    "tools, the user's simulated phone, `sync_tools`), the half-duplex orchestrator shared with tau2_airline "
    "(max_steps 200, max_errors 10 counting the user's tool errors too, only the user's stop tokens end the call) "
    "and `evaluate_simulation(EvaluationType.ALL)`: reward 0 unless the user ended the call, else the env assertions "
    "run on a fresh environment replaying the run's mutating tool calls, times the action check for the tasks whose "
    "reward_basis includes ACTION. The user simulator gets upstream's tool-using guidelines, its persona, its phone "
    "tools and its own tool calls and results in its history. Departures: as tau2_airline (agent tool calls as JSON "
    "text, SimPool repeats reuse trial 1's user seed, empty agent turns end the trial as invalid output); a user tool "
    "call whose arguments are not JSON reaches the phone as `{\"_raw\": ...}` where upstream's parser raises; "
    "each call starts with a fresh VPN default so earlier device actions cannot change a later trial. "
    "New draft bills get random ids as upstream (`uuid4`), so the diagnostic `db_match` is "
    "not reproducible after a data refuel (DB is in no telecom reward_basis)."
)

BENCHMARK = Benchmark(
    name="tau2_telecom",
    kind=TaskKind.EPISODE,
    area="Markets and operations",
    read=read,
    grade=grade,
    metric="score",
    make_env=Tau2TelecomEnv,
    mission=(
        "You are the telecom carrier's customer service agent. Help the user according to the policy in the first "
        "observation, using the carrier tools and guiding the user through actions on their phone; the user ends "
        "the conversation."
    ),
    question="Reply to the user, or make tool calls.",
    max_ticks=MAX_TICKS,
    execution_mode="process",
    sources=SOURCES,
    licence="MIT",
    heldout=40 / 114,
    scale=score.Scale(floor=0.0, ceiling=1.0, domain=(0.0, 1.0), pass_value=1.0, exact_ceiling=False),
    roles=(ModelRole(name="user_sim", grading=False, official_model=OFFICIAL_USER_SIM),),
    gold_solver=_gold_solver,
    conformance_replies={"user_sim": conformance_user_reply},
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo=REPO,
        commit=COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=COMMIT,
        scorer_symbol="src/tau2/evaluator/evaluator.py::evaluate_simulation",
    ),
    scorer_note=SCORER_NOTE,
    grading_revision=GRADING_REVISION,
    environment_revision=native.revision("tau2"),
    check_ready=native.ready("tau2", check_ready),
)

__all__ = [
    "BENCHMARK",
    "SOURCES",
    "TELECOM_AGENT_TOOL_SCHEMAS",
    "TELECOM_AGENT_TOOL_SPECS",
    "TELECOM_USER_TOOL_SCHEMAS",
    "TELECOM_USER_TOOL_SPECS",
    "Tau2TelecomEnv",
    "TelecomDB",
    "TelecomEnvironment",
    "TelecomTools",
    "TelecomUserDB",
    "TelecomUserTools",
    "check_ready",
    "evaluate_simulation",
    "grade",
    "read",
]
