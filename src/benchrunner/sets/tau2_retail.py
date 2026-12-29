"""τ²-bench Retail: upstream's retail domain, half-duplex episode and evaluator.

Upstream: Sierra Research `sierra-research/tau2-bench` @ `d92229001ad574251e4696545abcae1e74c3edaf`
(MIT licence, Copyright Sierra).

Live calls use upstream Orchestrator.run, UserSimulator and the domain environment. The local models and
tool implementations below support offline ingestion and golden-state construction.

The domain below (`domains/retail/data_model.py`, `tools.py`) is transcribed mechanically from upstream for an
English, non-regional run: imports and the regional-settings branches (inactive without a regional pack) are
removed, everything else is upstream's code. The episode loop, user simulator, prompts and
`evaluate_simulation` are shared with `tau2_airline`.
"""

# ruff: noqa: B905, UP006, UP007, UP034, UP035, UP045

import ast
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from .. import dataset, native, score
from ..benchmark import Benchmark
from ..dataset import Case, Source
from ..types import Misconfigured, ModelRequest, ModelRole, ProvenanceClass, Solver, TaskKind, UpstreamPin
from .tau2_airline import (
    COMMIT,
    DB,
    MAX_TICKS,
    OFFICIAL_NL_JUDGE,
    OFFICIAL_USER_SIM,
    REPO,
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
)

REQUIRED_RAW_FILES: tuple[str, ...] = (
    "db.json",
    "policy.md",
    "tasks.json",
    "split_tasks.json",
    "pack.yaml",
    "retail_tasks_en.json",
    "retail_metadata_en.json",
)
_RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/tau2"


# ---- transcribed from src/tau2/domains/retail/data_model.py ----

class Variant(BaseModel):
    """Represents a specific variant of a product with its options, availability and price"""
    item_id: str = Field(description='Unique identifier for the variant')
    options: Dict[str, str] = Field(description="Dictionary of option names to values (e.g. {'color': 'blue', 'size': 'large'})")
    available: bool = Field(description='Whether this variant is currently in stock')
    price: float = Field(description='Price of this variant')

class Product(BaseModel):
    """Represents a product with its variants"""
    name: str = Field(description='Name of the product')
    product_id: str = Field(description='Unique identifier for the product')
    variants: Dict[str, Variant] = Field(description='Dictionary of variants indexed by variant ID')

class UserName(BaseModel):
    """Represents a user's full name"""
    first_name: str = Field(description="User's first name")
    last_name: str = Field(description="User's last name")

class UserAddress(BaseModel):
    """Represents a physical address"""
    address1: str = Field(description='Primary address line')
    address2: str = Field(description='Secondary address line')
    city: str = Field(description='City name')
    country: str = Field(description='Country name')
    state: str = Field(description='State or province name')
    zip: str = Field(description='Postal code')

class PaymentMethodBase(BaseModel):
    source: str = Field(description='Type of payment method')
    id: str = Field(description='Unique identifier for the payment method')

class CreditCard(PaymentMethodBase):
    source: Literal['credit_card'] = Field(description='Indicates this is a credit card payment method')
    brand: str = Field(description='Credit card brand (e.g., visa, mastercard)')
    last_four: str = Field(description='Last four digits of the credit card')

class Paypal(PaymentMethodBase):
    source: Literal['paypal'] = Field(description='Indicates this is a paypal payment method')

class GiftCard(PaymentMethodBase):
    source: Literal['gift_card'] = Field(description='Indicates this is a gift card payment method')
    balance: float = Field(description='Gift card value amount')
    id: str = Field(description='Unique identifier for the gift card')
PaymentMethod = Union[CreditCard, GiftCard, Paypal]

class User(BaseModel):
    """Represents a user with their personal information, payment methods and order history"""
    user_id: str = Field(description='Unique identifier for the user')
    name: UserName = Field(description="User's full name")
    address: UserAddress = Field(description="User's primary address")
    email: str = Field(description="User's email address")
    payment_methods: Dict[str, PaymentMethod] = Field(description='Dictionary of payment methods indexed by payment method ID')
    orders: List[str] = Field(description='List of order IDs associated with this user')

class OrderFullfilment(BaseModel):
    """Represents the fulfillment details for items in an order"""
    tracking_id: list[str] = Field(description='List of tracking IDs for shipments')
    item_ids: list[str] = Field(description='List of item IDs included in this fulfillment')

class OrderItem(BaseModel):
    """Represents an item in an order"""
    name: str = Field(description='Name of the product')
    product_id: str = Field(description='ID of the product')
    item_id: str = Field(description='ID of the specific variant')
    price: float = Field(description='Price of the item at time of purchase')
    options: Dict[str, str] = Field(description='Options selected for this item')
OrderPaymentType = Literal['payment', 'refund']

class OrderPayment(BaseModel):
    """Represents a payment or refund transaction for an order"""
    transaction_type: OrderPaymentType = Field(description='Type of transaction (payment or refund)')
    amount: float = Field(description='Amount of the transaction')
    payment_method_id: str = Field(description='ID of the payment method used')
OrderStatus = Literal['processed', 'pending', 'pending (item modified)', 'delivered', 'cancelled', 'exchange requested', 'return requested']
CancelReason = Literal['no longer needed', 'ordered by mistake']

class BaseOrder(BaseModel):
    """Represents an order with its items, status, fulfillment and payment details"""
    order_id: str = Field(description='Unique identifier for the order')
    user_id: str = Field(description='Unique identifier for the user')
    address: UserAddress = Field(description='Address of the user')
    items: List[OrderItem] = Field(description='Items in the order')
    status: OrderStatus = Field(description='Status of the order')
    fulfillments: List[OrderFullfilment] = Field(description='Fulfillments of the order')
    payment_history: List[OrderPayment] = Field(description='Payments of the order')
    cancel_reason: Optional[CancelReason] = Field(description="Reason for cancelling the order. Can'no longer needed' or 'ordered by mistake'", default=None)
    exchange_items: Optional[List[str]] = Field(description='Items to be exchanged', default=None)
    exchange_new_items: Optional[List[str]] = Field(description='Items exchanged for', default=None)
    exchange_payment_method_id: Optional[str] = Field(description='Payment method ID for the exchange', default=None)
    exchange_price_difference: Optional[float] = Field(description='Price difference for the exchange', default=None)
    return_items: Optional[List[str]] = Field(description='Items to be returned', default=None)
    return_payment_method_id: Optional[str] = Field(description='Payment method ID for the return', default=None)

class Order(BaseModel):
    """Represents an order with its items, status, fulfillment and payment details"""
    order_id: str = Field(description='Unique identifier for the order')
    user_id: str = Field(description='Unique identifier for the user')
    address: UserAddress = Field(description='Address of the user')
    items: List[OrderItem] = Field(description='Items in the order')
    status: OrderStatus = Field(description='Status of the order')
    fulfillments: List[OrderFullfilment] = Field(description='Fulfillments of the order')
    payment_history: List[OrderPayment] = Field(description='Payments of the order')
    cancel_reason: Optional[CancelReason] = Field(description="Reason for cancelling the order. Should be 'no longer needed' or 'ordered by mistake'", default=None)
    exchange_items: Optional[List[str]] = Field(description='Items to be exchanged', default=None)
    exchange_new_items: Optional[List[str]] = Field(description='Items exchanged for', default=None)
    exchange_payment_method_id: Optional[str] = Field(description='Payment method ID for the exchange', default=None)
    exchange_price_difference: Optional[float] = Field(description='Price difference for the exchange', default=None)
    return_items: Optional[List[str]] = Field(description='Items to be returned', default=None)
    return_payment_method_id: Optional[str] = Field(description='Payment method ID for the return', default=None)

class RetailDB(DB):
    """Database containing all retail-related data including products, users and orders"""
    products: Dict[str, Product] = Field(description='Dictionary of all products indexed by product ID')
    users: Dict[str, User] = Field(description='Dictionary of all users indexed by user ID')
    orders: Dict[str, Order] = Field(description='Dictionary of all orders indexed by order ID')

    def get_statistics(self) -> dict[str, Any]:
        """Get the statistics of the database."""
        num_products = len(self.products)
        num_users = len(self.users)
        num_orders = len(self.orders)
        total_num_items = sum((len(product.variants) for product in self.products.values()))
        return {'num_products': num_products, 'num_users': num_users, 'num_orders': num_orders, 'total_num_items': total_num_items}


# ---- transcribed from src/tau2/domains/retail/tools.py ----

class RetailTools(ToolKitBase):
    """All the tools for the retail domain."""
    db: RetailDB

    def __init__(self, db: RetailDB, regional_settings: Any | None=None) -> None:
        super().__init__(db)
        self.regional_settings = None

    def _get_order(self, order_id: str) -> Order:
        """Get the order from the database.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.

        Returns:
            The order.

        Raises:
            ValueError: If the order is not found.
        """
        if order_id not in self.db.orders:
            raise ValueError('Order not found')
        return self.db.orders[order_id]

    def _get_user(self, user_id: str) -> User:
        """Get the user from the database.

        Args:
            user_id: The user id, such as 'sara_doe_496'.

        Returns:
            The user.

        Raises:
            ValueError: If the user is not found.
        """
        if user_id not in self.db.users:
            raise ValueError('User not found')
        return self.db.users[user_id]

    def _get_product(self, product_id: str) -> Product:
        """Get the product from the database.

        Args:
            product_id: The product id, such as '6086499569'. Be careful the product id is different from the item id.

        Returns:
            The product.

        Raises:
            ValueError: If the product is not found.
        """
        if product_id not in self.db.products:
            raise ValueError('Product not found')
        return self.db.products[product_id]

    def _get_item(self, item_id: str) -> Variant:
        """Get the item from the database.

        Args:
            item_id: The item id, such as '6086499569'. Be careful the item id is different from the product id.

        Returns:
            The item.

        Raises:
            ValueError: If the item is not found.
        """
        for _, product in self.db.products.items():
            if item_id in product.variants:
                return product.variants[item_id]
        raise ValueError('Item not found')

    def _get_variant(self, product_id: str, variant_id: str) -> Variant:
        """Get the variant from the database.

        Args:
            product_id: The product id, such as '6086499569'. Be careful the product id is different from the item id.
            variant_id: The variant id, such as '1008292230'.

        Returns:
            The variant.

        Raises:
            ValueError: If the variant is not found.
        """
        product = self._get_product(product_id)
        if variant_id not in product.variants:
            raise ValueError('Variant not found')
        return product.variants[variant_id]

    def _get_payment_method(self, user_id: str, payment_method_id: str) -> PaymentMethod:
        """Get the payment method from the database.

        Args:
            payment_method_id: The payment method id, such as 'gift_card_0000000' or 'credit_card_0000000'.

        Returns:
            The payment method.

        Raises:
            ValueError: If the payment method is not found.
        """
        user = self._get_user(user_id)
        if payment_method_id not in user.payment_methods:
            raise ValueError('Payment method not found')
        return user.payment_methods[payment_method_id]

    def _is_pending_order(self, order: Order) -> bool:
        """Check if the order is pending. This is not a strict check, and not meant to be used for modify_items in pending orders.

        Args:
            order: The order.
        """
        return 'pending' in order.status

    @is_tool(ToolType.GENERIC)
    def calculate(self, expression: str) -> str:
        """
        Calculate the result of a mathematical expression.

        Args:
            expression: The mathematical expression to calculate, such as '2 + 2'. The expression can contain numbers, operators (+, -, *, /), parentheses, and spaces.

        Returns:
            The result of the mathematical expression.

        Raises:
            ValueError: If the expression is invalid.
        """
        import ast
        import operator

        if not all((char in '0123456789+-*/(). ' for char in expression)):
            raise ValueError('Invalid characters in expression')
        if len(expression) > 256:
            raise ValueError('Expression too long')
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
        uops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

        def _eval(node: ast.AST, depth: int = 0) -> float:
            if depth > 32:
                raise ValueError('Expression nesting too deep')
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
                        raise ValueError('Exponentiation out of safe bounds')
                    return float(base**exp)
            raise ValueError('Unsupported arithmetic expression')

        tree = ast.parse(expression.strip(), mode='eval')
        return str(round(float(_eval(tree)), 2))

    @is_tool(ToolType.WRITE)
    def cancel_pending_order(self, order_id: str, reason: str) -> Order:
        """Cancel a pending order. If the order is already processed or delivered,
        it cannot be cancelled. The agent needs to explain the cancellation detail
        and ask for explicit user confirmation (yes/no) to proceed. If the user confirms,
        the order status will be changed to 'cancelled' and the payment will be refunded.
        The refund will be added to the user's gift card balance immediately if the payment
        was made using a gift card, otherwise the refund would take 5-7 business days to process.
        The function returns the order details after the cancellation.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            reason: The reason for cancellation, which should be either 'no longer needed' or 'ordered by mistake'.

        Returns:
            Order: The order details after the cancellation.
        """
        order = self._get_order(order_id)
        if order.status != 'pending':
            raise ValueError('Non-pending order cannot be cancelled')
        if reason not in {'no longer needed', 'ordered by mistake'}:
            raise ValueError('Invalid reason')
        refunds = []
        for payment in order.payment_history:
            payment_id = payment.payment_method_id
            refund = OrderPayment(transaction_type='refund', amount=payment.amount, payment_method_id=payment_id)
            refunds.append(refund)
            user = self._get_user(order.user_id)
            payment_method = self._get_payment_method(user.user_id, payment_id)
            if isinstance(payment_method, GiftCard):
                payment_method.balance += payment.amount
                payment_method.balance = round(payment_method.balance, 2)
        order.status = 'cancelled'
        order.cancel_reason = reason
        order.payment_history.extend(refunds)
        return order

    @is_tool(ToolType.WRITE)
    def exchange_delivered_order_items(self, order_id: str, item_ids: List[str], new_item_ids: List[str], payment_method_id: str) -> Order:
        """Exchange items in a delivered order to new items of the same product type.
        For a delivered order, return or exchange can be only done once by the agent.
        The agent needs to explain the exchange detail and ask for explicit user confirmation (yes/no) to proceed.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            item_ids: The item ids to be exchanged, each such as '1008292230'. There could be duplicate items in the list.
            new_item_ids: The item ids to be exchanged for, each such as '1008292230'.
                         There could be duplicate items in the list. Each new item id should match the item id
                         in the same position and be of the same product.
            payment_method_id: The payment method id to pay or receive refund for the item price difference,
                             such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up
                             from the user or order details.

        Returns:
            Order: The order details after the exchange.

        Raises:
            ValueError: If the order is not delivered.
            ValueError: If the items to be exchanged do not exist.
            ValueError: If the new items do not exist or do not match the old items.
            ValueError: If the number of items to be exchanged does not match.
        """
        order = self._get_order(order_id)
        if order.status != 'delivered':
            raise ValueError('Non-delivered order cannot be exchanged')
        all_item_ids = [item.item_id for item in order.items]
        for item_id in item_ids:
            if item_ids.count(item_id) > all_item_ids.count(item_id):
                raise ValueError(f'Number of {item_id} not found.')
        if len(item_ids) != len(new_item_ids):
            raise ValueError('The number of items to be exchanged should match.')
        diff_price = 0
        for item_id, new_item_id in zip(item_ids, new_item_ids):
            item = next((item for item in order.items if item.item_id == item_id), None)
            if item is None:
                raise ValueError(f'Item {item_id} not found')
            product_id = item.product_id
            variant = self._get_variant(product_id, new_item_id)
            if not variant.available:
                raise ValueError(f'New item {new_item_id} not found or available')
            old_price = item.price
            new_price = variant.price
            diff_price += new_price - old_price
        diff_price = round(diff_price, 2)
        payment_method = self._get_payment_method(order.user_id, payment_method_id)
        if isinstance(payment_method, GiftCard) and payment_method.balance < diff_price:
            raise ValueError('Insufficient gift card balance to pay for the price difference')
        order.status = 'exchange requested'
        order.exchange_items = sorted(item_ids)
        order.exchange_new_items = sorted(new_item_ids)
        order.exchange_payment_method_id = payment_method_id
        order.exchange_price_difference = diff_price
        return order

    @is_tool(ToolType.READ)
    def find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str) -> str:
        """Find user id by first name, last name, and zip code. If the user is not found, the function
        will return an error message. By default, find user id by email, and only call this function
        if the user is not found by email or cannot remember email.

        Args:
            first_name: The first name of the customer, such as 'John'.
            last_name: The last name of the customer, such as 'Doe'.
            zip: The zip code of the customer, such as '12345'.

        Returns:
            str: The user id if found, otherwise an error message.

        Raises:
            ValueError: If the user is not found.
        """
        wanted_first = fold_for_match(first_name)
        wanted_last = fold_for_match(last_name)
        matches = []
        for user_id, user in self.db.users.items():
            if fold_for_match(user.name.first_name) == wanted_first and fold_for_match(user.name.last_name) == wanted_last and (user.address.zip == zip):
                matches.append(user_id)
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError('User lookup is ambiguous')
        raise ValueError('User not found')

    @is_tool(ToolType.READ)
    def find_user_id_by_email(self, email: str) -> str:
        """Find user id by email. If the user is not found, the function will return an error message.

        Args:
            email: The email of the user, such as 'something@example.com'.

        Returns:
            str: The user id if found, otherwise an error message.

        Raises:
            ValueError: If the user is not found.
        """
        wanted = fold_for_match(email)
        matches = []
        for user_id, user in self.db.users.items():
            if fold_for_match(user.email) == wanted:
                matches.append(user_id)
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError('User lookup is ambiguous')
        raise ValueError('User not found')

    @is_tool(ToolType.READ)
    def get_order_details(self, order_id: str) -> Order:
        """Get the status and details of an order.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.

        Returns:
            Order: The order details.

        Raises:
            ValueError: If the order is not found.
        """
        order = self._get_order(order_id)
        return order

    @is_tool(ToolType.READ)
    def get_product_details(self, product_id: str) -> Product:
        """Get the inventory details of a product.

        Args:
            product_id: The product id, such as '6086499569'. Be careful the product id is different from the item id.

        Returns:
            Product: The product details.

        Raises:
            ValueError: If the product is not found.
        """
        product = self._get_product(product_id)
        return product

    @is_tool(ToolType.READ)
    def get_item_details(self, item_id: str) -> Variant:
        """Get the inventory details of an item.

        Args:
            item_id: The item id, such as '6086499569'. Be careful the item id is different from the product id.

        Returns:
            Variant: The item details.

        Raises:
            ValueError: If the item is not found.
        """
        item = self._get_item(item_id)
        return item

    @is_tool(ToolType.READ)
    def get_user_details(self, user_id: str) -> User:
        """Get the details of a user, including their orders.

        Args:
            user_id: The user id, such as 'sara_doe_496'.

        Returns:
            User: The user details.

        Raises:
            ValueError: If the user is not found.
        """
        user = self._get_user(user_id)
        return user

    @is_tool(ToolType.READ)
    def list_all_product_types(self) -> str:
        """List the name and product id of all product types.
        Each product type has a variety of different items with unique item ids and options.
        There are only 50 product types in the store.

        Returns:
            str: A JSON string mapping product names to their product IDs, sorted alphabetically by name.
        """
        product_dict = {product.name: product.product_id for product in self.db.products.values()}
        return json.dumps(product_dict, sort_keys=True)

    @is_tool(ToolType.WRITE)
    def modify_pending_order_address(self, order_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str) -> Order:
        """Modify the shipping address of a pending order. The agent needs to explain the modification detail and ask for explicit user confirmation (yes/no) to proceed.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            address1: The first line of the address, such as '123 Main St'.
            address2: The second line of the address, such as 'Apt 1' or ''.
            city: The city, such as 'San Francisco'.
            state: The state, such as 'CA'.
            country: The country, such as 'USA'.
            zip: The zip code, such as '12345'.

        Returns:
            Order: The order details after the modification.

        Raises:
            ValueError: If the order is not pending.
        """
        order = self._get_order(order_id)
        if not self._is_pending_order(order):
            raise ValueError('Non-pending order cannot be modified')
        order.address = UserAddress(address1=address1, address2=address2, city=city, state=state, country=country, zip=zip)
        return order

    @is_tool(ToolType.WRITE)
    def modify_pending_order_items(self, order_id: str, item_ids: List[str], new_item_ids: List[str], payment_method_id: str) -> Order:
        """Modify items in a pending order to new items of the same product type. For a pending order, this function can only be called once. The agent needs to explain the exchange detail and ask for explicit user confirmation (yes/no) to proceed.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            item_ids: The item ids to be modified, each such as '1008292230'. There could be duplicate items in the list.
            new_item_ids: The item ids to be modified for, each such as '1008292230'. There could be duplicate items in the list. Each new item id should match the item id in the same position and be of the same product.
            payment_method_id: The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up from the user or order details.

        Returns:
            Order: The order details after the modification.

        Raises:
            ValueError: If the order is not pending.
            ValueError: If the items to be modified do not exist.
            ValueError: If the new items do not exist or do not match the old items.
            ValueError: If the number of items to be modified does not match.
        """
        order = self._get_order(order_id)
        if order.status != 'pending':
            raise ValueError('Non-pending order cannot be modified')
        all_item_ids = [item.item_id for item in order.items]
        for item_id in item_ids:
            if item_ids.count(item_id) > all_item_ids.count(item_id):
                raise ValueError(f'{item_id} not found')
        if len(item_ids) != len(new_item_ids):
            raise ValueError('The number of items to be exchanged should match')
        diff_price = 0
        for item_id, new_item_id in zip(item_ids, new_item_ids):
            if item_id == new_item_id:
                raise ValueError('The new item id should be different from the old item id')
            item = next((item for item in order.items if item.item_id == item_id), None)
            if item is None:
                raise ValueError(f'Item {item_id} not found')
            product_id = item.product_id
            variant = self._get_variant(product_id, new_item_id)
            if not variant.available:
                raise ValueError(f'New item {new_item_id} not found or available')
            old_price = item.price
            new_price = variant.price
            diff_price += new_price - old_price
        payment_method = self._get_payment_method(order.user_id, payment_method_id)
        if isinstance(payment_method, GiftCard) and payment_method.balance < diff_price:
            raise ValueError('Insufficient gift card balance to pay for the new item')
        order.payment_history.append(OrderPayment(transaction_type='payment' if diff_price > 0 else 'refund', amount=abs(diff_price), payment_method_id=payment_method_id))
        if isinstance(payment_method, GiftCard):
            payment_method.balance -= diff_price
            payment_method.balance = round(payment_method.balance, 2)
        for item_id, new_item_id in zip(item_ids, new_item_ids):
            item = next((item for item in order.items if item.item_id == item_id), None)
            if item is None:
                raise ValueError(f'Item {item_id} not found')
            item.item_id = new_item_id
            item.price = variant.price
            item.options = variant.options
        order.status = 'pending (item modified)'
        return order

    @is_tool(ToolType.WRITE)
    def modify_pending_order_payment(self, order_id: str, payment_method_id: str) -> Order:
        """Modify the payment method of a pending order. The agent needs to explain the modification detail and ask for explicit user confirmation (yes/no) to proceed.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            payment_method_id: The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up from the user or order details.

        Returns:
            Order: The order details after the modification.

        Raises:
            ValueError: If the order is not pending.
            ValueError: If the payment method does not exist.
            ValueError: If the payment history has more than one payment.
            ValueError: If the new payment method is the same as the current one.
        """
        order = self._get_order(order_id)
        if not self._is_pending_order(order):
            raise ValueError('Non-pending order cannot be modified')
        payment_method = self._get_payment_method(order.user_id, payment_method_id)
        if len(order.payment_history) != 1 or order.payment_history[0].transaction_type != 'payment':
            raise ValueError('There should be exactly one payment for a pending order')
        if order.payment_history[0].payment_method_id == payment_method_id:
            raise ValueError('The new payment method should be different from the current one')
        amount = order.payment_history[0].amount
        if isinstance(payment_method, GiftCard) and payment_method.balance < amount:
            raise ValueError('Insufficient gift card balance to pay for the order')
        order.payment_history.extend([OrderPayment(transaction_type='payment', amount=amount, payment_method_id=payment_method_id), OrderPayment(transaction_type='refund', amount=amount, payment_method_id=order.payment_history[0].payment_method_id)])
        if isinstance(payment_method, GiftCard):
            payment_method.balance -= amount
            payment_method.balance = round(payment_method.balance, 2)
        old_payment_method = self._get_payment_method(order.user_id, order.payment_history[0].payment_method_id)
        if isinstance(old_payment_method, GiftCard):
            old_payment_method.balance += amount
            old_payment_method.balance = round(old_payment_method.balance, 2)
        return order

    @is_tool(ToolType.WRITE)
    def modify_user_address(self, user_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str) -> User:
        """Modify the default address of a user. The agent needs to explain the modification detail and ask for explicit user confirmation (yes/no) to proceed.

        Args:
            user_id: The user id, such as 'sara_doe_496'.
            address1: The first line of the address, such as '123 Main St'.
            address2: The second line of the address, such as 'Apt 1' or ''.
            city: The city, such as 'San Francisco'.
            state: The state, such as 'CA'.
            country: The country, such as 'USA'.
            zip: The zip code, such as '12345'.

        Returns:
            User: The user details after the modification.

        Raises:
            ValueError: If the user is not found.
        """
        user = self._get_user(user_id)
        user.address = UserAddress(address1=address1, address2=address2, city=city, state=state, country=country, zip=zip)
        return user

    @is_tool(ToolType.WRITE)
    def return_delivered_order_items(self, order_id: str, item_ids: List[str], payment_method_id: str) -> Order:
        """Return some items of a delivered order.
        The order status will be changed to 'return requested'.
        The agent needs to explain the return detail and ask for explicit user confirmation (yes/no) to proceed.
        The user will receive follow-up email for how and where to return the item.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            item_ids: The item ids to be returned, each such as '1008292230'. There could be duplicate items in the list.
            payment_method_id: The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'.
                             These can be looked up from the user or order details.

        Returns:
            Order: The order details after requesting the return.

        Raises:
            ValueError: If the order is not delivered.
            ValueError: If the payment method is not the original payment method or a gift card.
            ValueError: If the items to be returned do not exist.
        """
        order = self._get_order(order_id)
        if order.status != 'delivered':
            raise ValueError('Non-delivered order cannot be returned')
        user = self._get_user(order.user_id)
        payment_method = self._get_payment_method(user.user_id, payment_method_id)
        if not isinstance(payment_method, GiftCard) and payment_method_id != order.payment_history[0].payment_method_id:
            raise ValueError('Payment method should be the original payment method')
        all_item_ids = [item.item_id for item in order.items]
        for item_id in item_ids:
            if item_ids.count(item_id) > all_item_ids.count(item_id):
                raise ValueError('Some item not found')
        order.status = 'return requested'
        order.return_items = sorted(item_ids)
        order.return_payment_method_id = payment_method_id
        return order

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


# ---------------------------------------------------------------------------------------------------
# Adapter glue
# ---------------------------------------------------------------------------------------------------


def load_db(raw: Path) -> RetailDB:
    """`RetailDB.load(RETAIL_DB_PATH)`."""
    return RetailDB.model_validate(json.loads((raw / "db.json").read_text(encoding="utf-8")))


def fresh_environment(policy: str, db: RetailDB) -> Environment:
    """`domains/retail/environment.py::get_environment`: a copy of the pinned database, no user tools."""
    return Environment("retail", policy, RetailTools(db.model_copy(deep=True)))


# Upstream `Tool.openai_schema` of each agent tool (rendered from the pinned commit).
_AGENT_TOOLS_JSON = r'''[
{
"type": "function",
"function": {
"name": "calculate",
"description": "Calculate the result of a mathematical expression.",
"parameters": {
"properties": {
"expression": {
"description": "The mathematical expression to calculate, such as '2 + 2'. The expression can contain numbers, operators (+, -, *, /), parentheses, and spaces.",
"title": "Expression",
"type": "string"
}
},
"required": [
"expression"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "cancel_pending_order",
"description": "Cancel a pending order. If the order is already processed or delivered,\n\nit cannot be cancelled. The agent needs to explain the cancellation detail\nand ask for explicit user confirmation (yes/no) to proceed. If the user confirms,\nthe order status will be changed to 'cancelled' and the payment will be refunded.\nThe refund will be added to the user's gift card balance immediately if the payment\nwas made using a gift card, otherwise the refund would take 5-7 business days to process.\nThe function returns the order details after the cancellation.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
},
"reason": {
"description": "The reason for cancellation, which should be either 'no longer needed' or 'ordered by mistake'.",
"title": "Reason",
"type": "string"
}
},
"required": [
"order_id",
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
"name": "exchange_delivered_order_items",
"description": "Exchange items in a delivered order to new items of the same product type.\n\nFor a delivered order, return or exchange can be only done once by the agent.\nThe agent needs to explain the exchange detail and ask for explicit user confirmation (yes/no) to proceed.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
},
"item_ids": {
"description": "The item ids to be exchanged, each such as '1008292230'. There could be duplicate items in the list.",
"items": {
"type": "string"
},
"title": "Item Ids",
"type": "array"
},
"new_item_ids": {
"description": "The item ids to be exchanged for, each such as '1008292230'.\nThere could be duplicate items in the list. Each new item id should match the item id\nin the same position and be of the same product.",
"items": {
"type": "string"
},
"title": "New Item Ids",
"type": "array"
},
"payment_method_id": {
"description": "The payment method id to pay or receive refund for the item price difference,\nsuch as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up\nfrom the user or order details.",
"title": "Payment Method Id",
"type": "string"
}
},
"required": [
"order_id",
"item_ids",
"new_item_ids",
"payment_method_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "find_user_id_by_name_zip",
"description": "Find user id by first name, last name, and zip code. If the user is not found, the function\n\nwill return an error message. By default, find user id by email, and only call this function\nif the user is not found by email or cannot remember email.",
"parameters": {
"properties": {
"first_name": {
"description": "The first name of the customer, such as 'John'.",
"title": "First Name",
"type": "string"
},
"last_name": {
"description": "The last name of the customer, such as 'Doe'.",
"title": "Last Name",
"type": "string"
},
"zip": {
"description": "The zip code of the customer, such as '12345'.",
"title": "Zip",
"type": "string"
}
},
"required": [
"first_name",
"last_name",
"zip"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "find_user_id_by_email",
"description": "Find user id by email. If the user is not found, the function will return an error message.",
"parameters": {
"properties": {
"email": {
"description": "The email of the user, such as 'something@example.com'.",
"title": "Email",
"type": "string"
}
},
"required": [
"email"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_order_details",
"description": "Get the status and details of an order.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
}
},
"required": [
"order_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_product_details",
"description": "Get the inventory details of a product.",
"parameters": {
"properties": {
"product_id": {
"description": "The product id, such as '6086499569'. Be careful the product id is different from the item id.",
"title": "Product Id",
"type": "string"
}
},
"required": [
"product_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_item_details",
"description": "Get the inventory details of an item.",
"parameters": {
"properties": {
"item_id": {
"description": "The item id, such as '6086499569'. Be careful the item id is different from the product id.",
"title": "Item Id",
"type": "string"
}
},
"required": [
"item_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "get_user_details",
"description": "Get the details of a user, including their orders.",
"parameters": {
"properties": {
"user_id": {
"description": "The user id, such as 'sara_doe_496'.",
"title": "User Id",
"type": "string"
}
},
"required": [
"user_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "list_all_product_types",
"description": "List the name and product id of all product types.\n\nEach product type has a variety of different items with unique item ids and options.\nThere are only 50 product types in the store.",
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
"name": "modify_pending_order_address",
"description": "Modify the shipping address of a pending order. The agent needs to explain the modification detail and ask for explicit user confirmation (yes/no) to proceed.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
},
"address1": {
"description": "The first line of the address, such as '123 Main St'.",
"title": "Address1",
"type": "string"
},
"address2": {
"description": "The second line of the address, such as 'Apt 1' or ''.",
"title": "Address2",
"type": "string"
},
"city": {
"description": "The city, such as 'San Francisco'.",
"title": "City",
"type": "string"
},
"state": {
"description": "The state, such as 'CA'.",
"title": "State",
"type": "string"
},
"country": {
"description": "The country, such as 'USA'.",
"title": "Country",
"type": "string"
},
"zip": {
"description": "The zip code, such as '12345'.",
"title": "Zip",
"type": "string"
}
},
"required": [
"order_id",
"address1",
"address2",
"city",
"state",
"country",
"zip"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "modify_pending_order_items",
"description": "Modify items in a pending order to new items of the same product type. For a pending order, this function can only be called once. The agent needs to explain the exchange detail and ask for explicit user confirmation (yes/no) to proceed.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
},
"item_ids": {
"description": "The item ids to be modified, each such as '1008292230'. There could be duplicate items in the list.",
"items": {
"type": "string"
},
"title": "Item Ids",
"type": "array"
},
"new_item_ids": {
"description": "The item ids to be modified for, each such as '1008292230'. There could be duplicate items in the list. Each new item id should match the item id in the same position and be of the same product.",
"items": {
"type": "string"
},
"title": "New Item Ids",
"type": "array"
},
"payment_method_id": {
"description": "The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up from the user or order details.",
"title": "Payment Method Id",
"type": "string"
}
},
"required": [
"order_id",
"item_ids",
"new_item_ids",
"payment_method_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "modify_pending_order_payment",
"description": "Modify the payment method of a pending order. The agent needs to explain the modification detail and ask for explicit user confirmation (yes/no) to proceed.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
},
"payment_method_id": {
"description": "The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up from the user or order details.",
"title": "Payment Method Id",
"type": "string"
}
},
"required": [
"order_id",
"payment_method_id"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "modify_user_address",
"description": "Modify the default address of a user. The agent needs to explain the modification detail and ask for explicit user confirmation (yes/no) to proceed.",
"parameters": {
"properties": {
"user_id": {
"description": "The user id, such as 'sara_doe_496'.",
"title": "User Id",
"type": "string"
},
"address1": {
"description": "The first line of the address, such as '123 Main St'.",
"title": "Address1",
"type": "string"
},
"address2": {
"description": "The second line of the address, such as 'Apt 1' or ''.",
"title": "Address2",
"type": "string"
},
"city": {
"description": "The city, such as 'San Francisco'.",
"title": "City",
"type": "string"
},
"state": {
"description": "The state, such as 'CA'.",
"title": "State",
"type": "string"
},
"country": {
"description": "The country, such as 'USA'.",
"title": "Country",
"type": "string"
},
"zip": {
"description": "The zip code, such as '12345'.",
"title": "Zip",
"type": "string"
}
},
"required": [
"user_id",
"address1",
"address2",
"city",
"state",
"country",
"zip"
],
"title": "parameters",
"type": "object"
}
}
},
{
"type": "function",
"function": {
"name": "return_delivered_order_items",
"description": "Return some items of a delivered order.\n\nThe order status will be changed to 'return requested'.\nThe agent needs to explain the return detail and ask for explicit user confirmation (yes/no) to proceed.\nThe user will receive follow-up email for how and where to return the item.",
"parameters": {
"properties": {
"order_id": {
"description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.",
"title": "Order Id",
"type": "string"
},
"item_ids": {
"description": "The item ids to be returned, each such as '1008292230'. There could be duplicate items in the list.",
"items": {
"type": "string"
},
"title": "Item Ids",
"type": "array"
},
"payment_method_id": {
"description": "The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'.\nThese can be looked up from the user or order details.",
"title": "Payment Method Id",
"type": "string"
}
},
"required": [
"order_id",
"item_ids",
"payment_method_id"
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
}
]'''
RETAIL_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = tuple(json.loads(_AGENT_TOOLS_JSON))
RETAIL_TOOL_SPECS = tool_specs(RETAIL_TOOL_SCHEMAS)


SOURCES: tuple[Source, ...] = (
    Source(file="db.json", url=f"{_RAW}/domains/retail/db.json", sha256="413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765"),
    Source(file="policy.md", url=f"{_RAW}/domains/retail/policy.md", sha256="2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467"),
    Source(file="tasks.json", url=f"{_RAW}/domains/retail/tasks.json", sha256="8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8"),
    Source(file="split_tasks.json", url=f"{_RAW}/domains/retail/split_tasks.json", sha256="ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20"),
    Source(file="pack.yaml", url=f"{_RAW}/multilingual/en/pack.yaml", sha256="6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435"),
    Source(file="retail_tasks_en.json", url=f"{_RAW}/multilingual/en/retail_tasks_en.json", sha256="431d7c1ba3554bfcf687509b0bd0c6fab9b7c04edc745dae94d509658f7b5753"),
    Source(file="retail_metadata_en.json", url=f"{_RAW}/multilingual/en/retail_metadata_en.json", sha256="357c5ad5768b30a0bdf05a126d5588238034ad206ccb39c688b439e368ce2ac9"),
)


def check_ready(raw_dir: Path | None = None) -> None:
    """Verify the pinned `tau2_retail` raw files exist, else raise `Misconfigured`."""
    base = (raw_dir or (dataset.default_data_dir() / "tau2_retail" / "raw")).expanduser()
    missing = [fn for fn in REQUIRED_RAW_FILES if not (base / fn).is_file()]
    if missing:
        raise Misconfigured(f"tau2_retail raw files missing ({', '.join(missing)}); run: benchrunner ingest tau2_retail --fetch")


def run_tasks(raw: Path) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    """The English text run's population: the registry `base` split with the pack's reviewed same-id replacements.

    Returns `(task_id, split, task, metadata)` in `tasks.json` order.
    """
    tasks = json.loads((raw / "tasks.json").read_text(encoding="utf-8"))
    splits = json.loads((raw / "split_tasks.json").read_text(encoding="utf-8"))
    replacements = {str(t["id"]): t for t in json.loads((raw / "retail_tasks_en.json").read_text(encoding="utf-8"))}
    metadata = json.loads((raw / "retail_metadata_en.json").read_text(encoding="utf-8"))
    if set(replacements) != set(metadata) or any(str(m.get("canonical_task_id")) != tid for tid, m in metadata.items()):
        raise ValueError("retail language pack: metadata must cover exactly the replacement tasks, keeping their ids")
    base = {str(t) for t in splits["base"]}
    test = {str(t) for t in splits["test"]}
    if not set(replacements) <= base:
        raise ValueError("retail language pack replaces tasks outside the base split")
    out = []
    for task in tasks:
        tid = str(task["id"])
        if tid in base:
            out.append((tid, "heldout" if tid in test else "dev", replacements.get(tid, task), metadata.get(tid) or {"canonical_task_id": tid}))
    return out


def _band(actions: list[dict[str, Any]]) -> str:
    names = {str(a.get("name", "")) for a in actions}
    for band, tool in (
        ("transfer", "transfer_to_human_agents"),
        ("exchange", "exchange_delivered_order_items"),
        ("return", "return_delivered_order_items"),
        ("cancel", "cancel_pending_order"),
    ):
        if tool in names:
            return band
    if any(n.startswith("modify_") for n in names):
        return "modify"
    return "lookup" if names else "refuse"


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    """Upstream `retail` base split (114 tasks, 50 replaced by the English pack's reviewed versions).

    The rendered user prompt goes to `aux.jsonl` (environment-private), the gold end state to `key.jsonl`.
    """
    db = load_db(raw)
    policy = (raw / "policy.md").read_text(encoding="utf-8")
    pack = load_pack(raw)
    for tid, split, task, entry in run_tasks(raw):
        if task.get("initial_state") or task.get("agent_opener") is not None:
            raise ValueError(f"retail task {tid}: initial state / agent opener are not supported by this adapter")
        cid = f"retail-{tid}"
        criteria = key_criteria(task)
        environment = fresh_environment(policy, db)
        apply_gold_actions(environment, criteria["expected_actions"])
        persona_id = assign_persona(pack, entry)
        prompt = build_user_system_prompt(
            render_user_scenario(task["user_scenario"]), persona_guidelines_text(pack, persona_id, "retail"), use_tools=False
        )
        case = Case(
            id=cid,
            payload={"seed": int(tid), "task_id": tid, "domain": "retail"},
            group=cid,
            split=split,
            aux={"task_id": tid, "persona_id": persona_id, "user_system_prompt": prompt},
        )
        yield case, {
            "seed": int(tid),
            "task_id": tid,
            "split": split,
            "band": _band(criteria["expected_actions"]),
            **criteria,
            "expected_db_hash": environment.get_db_hash(),
            "expected_user_db_hash": environment.get_user_db_hash(),
        }


class Tau2RetailEnv(Tau2AirlineEnv):
    """One upstream retail call: the agent's store tools; the user simulator has none."""

    domain = "retail"
    benchmark_dir = "tau2_retail"
    tool_schemas = RETAIL_TOOL_SCHEMAS
    tool_specs = RETAIL_TOOL_SPECS

    def _check_ready(self, raw: Path) -> None:
        check_ready(raw)


def _gold_solver(answers: Mapping[str, Any]) -> Solver:
    return gold_solver_for(answers)


CONFORMANCE_OPENING = "Hi, I need some help with my order."
CONFORMANCE_STOP = "Thank you, that is everything I needed. ###STOP###"


def conformance_user_reply(request: ModelRequest) -> str:
    """Offline user simulator for `verify`: open the call, then end it with upstream's stop token."""
    spoken = any(m.get("role") == "assistant" for m in request.messages)
    return CONFORMANCE_STOP if spoken else CONFORMANCE_OPENING


def conformance_judge_reply(request: ModelRequest) -> str:
    """A favourable reply in upstream's NL-assertion format: every expected outcome met."""
    prompt = str(request.messages[-1].get("content", "")) if request.messages else ""
    _, _, tail = prompt.rpartition("expectedOutcomes:")
    try:
        outcomes = ast.literal_eval(tail.strip())
    except (ValueError, SyntaxError):
        outcomes = []
    results = [{"expectedOutcome": str(o), "reasoning": "The agent did this.", "metExpectation": True} for o in outcomes]
    return json.dumps({"results": results})


GRADING_REVISION = "tau2-v2.0-retail-eval-all-nl-v1"

SCORER_NOTE = (
    "tau2_retail reproduces `tau2 run --domain retail` (custom run, English pack, seed 300, base split of 114 tasks "
    "with the pack's 50 reviewed replacements): the pinned retail domain and half-duplex "
    "orchestrator shared with tau2_airline (max_steps 200, max_errors 10, only the user's stop tokens end the call) "
    "and `evaluate_simulation(EvaluationType.ALL)`: reward 0 unless the user ended the call, else the DB hash match "
    "(a fresh database replaying the run's mutating calls against one replaying the golden actions) times, for the "
    "112 tasks whose reward_basis includes NL_ASSERTION, upstream's NL-assertion judge (one call over the whole "
    "transcript; tasks without assertions score 1 on it, as does a judge reply with an empty `results` list); "
    "communicate_info is not scored (no retail reward_basis includes it). Upstream's NL judge is "
    "gpt-5.4-mini-2026-03-17 with reasoning_effort low, which the bound judge cannot receive. Departures: as "
    "tau2_airline (agent tool calls as JSON text, SimPool repeats reuse trial 1's user seed, empty agent turns end "
    "the trial as invalid output, identical judge prompts answered from BenchRunner's judge cache). Upstream calculator "
    "turns run in isolation with a 256-character expression limit and a five-second CPU budget. Exceeding a harness "
    "limit leaves the trial unmeasured."
)

BENCHMARK = Benchmark(
    name="tau2_retail",
    kind=TaskKind.EPISODE,
    area="Markets and operations",
    read=read,
    grade=grade,
    metric="score",
    make_env=Tau2RetailEnv,
    mission=(
        "You are the online retail store's customer service agent. Help the user according to the policy in the "
        "first observation, using the store tools; the user ends the conversation."
    ),
    question="Reply to the user, or make tool calls.",
    max_ticks=MAX_TICKS,
    execution_mode="process",
    sources=SOURCES,
    licence="MIT",
    heldout=40 / 114,
    scale=score.Scale(floor=0.0, ceiling=1.0, domain=(0.0, 1.0), pass_value=1.0, exact_ceiling=True),
    roles=(
        ModelRole(name="user_sim", grading=False, official_model=OFFICIAL_USER_SIM),
        ModelRole(name="judge", grading=True, official_model=OFFICIAL_NL_JUDGE),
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
        official_judge=OFFICIAL_NL_JUDGE,
    ),
    scorer_note=SCORER_NOTE,
    grading_revision=GRADING_REVISION,
    environment_revision=native.revision("tau2"),
    check_ready=native.ready("tau2", check_ready),
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "REQUIRED_RAW_FILES",
    "RETAIL_TOOL_SCHEMAS",
    "RETAIL_TOOL_SPECS",
    "SOURCES",
    "RetailDB",
    "RetailTools",
    "Tau2RetailEnv",
    "check_ready",
    "evaluate_simulation",
    "grade",
    "read",
]
