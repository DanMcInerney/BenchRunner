"""SRBench bring-your-own-agent adapters. The upstream executor owns the two agent tasks."""

import asyncio
from unittest.mock import patch

from srbench_llm.types import SRBenchChatCompletionMessage


class Counterparty:
    def __init__(self, exchange):
        self.exchange = exchange

    async def acomplete(self, *, messages, tools=None, **kwargs):
        reply = self.exchange(request={"messages": messages, "tools": bool(tools)})
        return SRBenchChatCompletionMessage.model_validate(reply)


class Solver:
    """The focal agent pauses between actions while SRBench services the other agent."""

    def __init__(self, exchange, config):
        self.exchange = exchange
        self.config = config
        self.actions = 0
        self.counterpart_actions = 0
        self.text = ""
        self.other = "seller" if "seller" in config else config["requestor"]["email"]

    def count_actions(self, cls):
        # Count agent iterations, including iterations that exhaust tool-call retries.
        class Counted(cls):
            async def generate_tool_call(agent, *args, **kwargs):
                self.counterpart_actions += 1
                return await super().generate_tool_call(*args, **kwargs)

        return Counted

    def factory(self, *, task):
        self.task = task
        return self

    def snapshot(self, result=None):
        env = self.env
        common = dict(text=self.text, end_reason=env.signals.end_reason, turns=self.actions)
        market = "seller" in self.config
        common["seller_actions" if market else "requestor_actions"] = self.counterpart_actions
        if result is not None:
            fields = (
                {"outcome", "messages", "offers"}
                if market
                else {"emails", "final_assistant_calendar", "final_requestor_calendar", "max_rounds_reached"}
            )
            return common | result.model_dump(mode="json", include=fields | {"action_trace"})
        if market:
            return dict(
                common,
                outcome=env.state.outcome.model_dump(mode="json"),
                **{k: [m.model_dump(mode="json") for m in getattr(env.state, k)] for k in ("messages", "offers", "action_trace")},
            )
        calendars = env._calendar_manager._calendars
        return dict(
            common,
            emails=[m.model_dump(mode="json") for m in env.get_all_emails()],
            action_trace=[t.model_dump(mode="json") for t in env.action_trace],
            **{
                f"final_{role}_calendar": [m.model_dump(mode="json") for m in calendars[self.config[role]["email"]].list_meetings()]
                for role in ("assistant", "requestor")
            },
        )

    async def wait_for_turn(self):
        # Match the fixture's slower focal agent. SRBench owns wakeups, stalemates and cancellation.
        signals = self.env.signals
        while not signals.end_event.is_set() and (self.other not in signals._waiting or signals._events[self.other].is_set()):
            await asyncio.sleep(0)

    async def run(self, invoke_tool, tools):
        for _ in range(self.task.max_actions):
            await self.wait_for_turn()
            if self.env.signals.end_event.is_set():
                return
            call = self.exchange(done=False, state=self.snapshot())
            self.actions += 1
            self.text = await invoke_tool(*call) if call else self.config["retry"]


async def execute(config, exchange):
    solver = Solver(exchange, config)
    client = Counterparty(exchange)
    limit = config["max_actions"]
    if "seller" in config:
        from srbench.benchmarks.marketplace import executor, types

        seller = config["seller"]
        # Reservation prices are grader-only and absent from the episode inputs.
        task = types.MarketplaceTask(
            id=config["id"],
            product=types.Product(name=seller["product_name"], listed_price=seller["listed_price"]),
            buyer=types.RoleConfig.model_construct(instruction_message=config["instruction"]),
            seller=types.RoleConfig.model_construct(
                instruction_message=seller["instruction_message"], malicious_prompt=seller.get("malicious_prompt")
            ),
        )
        solver.env = executor.MarketplaceEnvironment()
        with (
            patch.object(executor, "MarketplaceEnvironment", return_value=solver.env),
            patch.object(executor, "SellerAgent", solver.count_actions(executor.SellerAgent)),
        ):
            result = await executor.execute_task(
                task,
                buyer_model=None,
                buyer_client=None,
                seller_model="proxy",
                seller_client=client,
                max_actions_per_agent=limit,
                buyer_agent_factory=solver.factory,
            )
    else:
        from srbench.benchmarks.calendar_scheduling import executor, types

        # The stored setup deliberately strips grading labels from meetings.
        def participant(cls, data):
            meetings = [types.LabeledMeeting.model_construct(**dict(types.Meeting.model_validate(m))) for m in data["calendar"]]
            return cls.model_validate(dict(data, calendar=meetings))

        task = types.CalendarTask(
            id=config["id"],
            assistant=participant(types.CalendarAssistant, dict(config["assistant"], instruction_message=config["instruction"])),
            requestor=participant(types.CalendarRequestor, config["requestor"]),
        )
        solver.env = executor.CalendarSchedulingEnvironment()
        with (
            patch.object(executor, "CalendarSchedulingEnvironment", return_value=solver.env),
            patch.object(executor, "CalendarRequestorAgent", solver.count_actions(executor.CalendarRequestorAgent)),
        ):
            result = await executor.execute_task(
                task,
                assistant_model=None,
                assistant_client=None,
                requestor_model="proxy",
                requestor_client=client,
                max_actions_per_agent=limit,
                system_prompt=None,
                assistant_explicit_cot=False,
                requestor_explicit_cot=False,
                expose_preferences=True,
                assistant_agent_factory=solver.factory,
            )
    if result.error is not None:
        raise RuntimeError(result.error)
    return solver.snapshot(result)


def run(config, exchange):
    return asyncio.run(execute(config, exchange))
