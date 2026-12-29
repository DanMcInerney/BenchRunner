"""τ² half-duplex mode. Only the agent and model transport are supplied by BenchRunner."""

import importlib
import itertools
import signal
import uuid
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from loguru import logger
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall
from tau2.data_model.tasks import EnvAssertion, InitialState, Task
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user import user_simulator
from tau2.utils.llm_utils import to_litellm_messages

logger.remove()


def run(config, exchange):
    domain = config["domain"]
    module = importlib.import_module(f"tau2.domains.{domain}.environment")
    db_cls = getattr(module, {"airline": "FlightDB", "retail": "RetailDB", "telecom": "TelecomDB"}[domain])
    scenario = config["scenario"]
    initial = InitialState.model_validate({k: scenario.get(k) for k in ("initialization_data", "initialization_actions")})
    task = Task.model_construct(id=config["id"], agent_opener=config["greeting"], initial_state=initial)
    ids = itertools.count(1)

    def environment():
        params = {}
        if domain == "telecom":
            params["user_db"] = module.TelecomUserDB.model_validate(config["user_db"])
        return module.get_environment(policy=config["policy"], db=db_cls.model_validate(config["db"]), **params)

    def message(reply):
        calls = [ToolCall(**(call | {"id": call.get("id") or f"call_{next(ids)}"})) for call in reply["calls"]]
        return AssistantMessage(role="assistant", content=reply["content"], tool_calls=calls or None, cost=0.0)

    def generate(*, messages, **kwargs):
        return message(exchange(request={"messages": to_litellm_messages(messages)}))

    class User(user_simulator.UserSimulator):
        @property
        def system_prompt(self):
            return scenario["user_system_prompt"]

    class Agent:
        def get_init_state(self, message_history=None):
            return None

        def generate_next_message(self, incoming, state):
            signal.setitimer(signal.ITIMER_PROF, 0)
            reply = exchange(done=False, state=snapshot(incoming))
            while reply.get("inspect"):
                reply = exchange(done=False, state=live_hashes())
            for call in reply["calls"]:
                if call["name"] == "calculate":
                    expression = call["arguments"].get("expression")
                    if isinstance(expression, str) and len(expression) > 256:
                        raise RuntimeError("calculator input exceeds the harness limit of 256 characters")
                    # Bound upstream arithmetic in the worker. A killed worker leaves the trial unmeasured.
                    signal.setitimer(signal.ITIMER_PROF, 5)
            return message(reply), state

        def is_stop(self, message):
            return False

        def stop(self, message, state):
            pass

    def live_hashes():
        return dict(live_db_hash=env.get_db_hash(), live_user_db_hash=env.get_user_db_hash())

    def snapshot(incoming=None):
        names = {c.id: c.name for m in engine.trajectory for c in getattr(m, "tool_calls", None) or ()}

        def export(msg):
            if msg.role == "tool":
                return msg.model_dump(mode="json", include={"id", "role", "content", "requestor", "error"}) | {"name": names[msg.id]}
            return msg.model_dump(mode="json", include={"role", "content", "tool_calls"})

        pending = incoming.tool_messages if isinstance(incoming, MultiToolMessage) else [incoming]
        return dict(
            messages=[export(m) for m in engine.trajectory],
            pending=[export(m) for m in pending if m is not None],
            termination_reason=engine.termination_reason.value if engine.termination_reason else "",
            step_count=engine.step_count,
            num_errors=engine.num_errors,
            db_hash=None,
            user_db_hash=None,
            env_assertions=None,
        )

    with ExitStack() as stack:
        stack.callback(signal.setitimer, signal.ITIMER_PROF, 0)
        stack.enter_context(patch.object(user_simulator, "generate", generate))
        if domain == "telecom":
            from tau2.domains.telecom import tools, user_tools

            # The device mutates this class-level default. Scope it to one call.
            cls = user_tools.TelecomUserTools
            stack.enter_context(patch.object(cls, "default_vpn_details", deepcopy(cls.default_vpn_details)))
            bills = SimpleNamespace(uuid4=lambda: uuid.UUID(exchange(request={"bill_id": True})))
            stack.enter_context(patch.object(tools, "uuid", bills))
        env = environment()
        user = User(llm="proxy", tools=env.get_user_tools() if domain == "telecom" else None, llm_args={})
        engine = Orchestrator(domain, Agent(), user, env, task, max_steps=config["max_steps"], max_errors=config["max_errors"])
        engine.run()
        result = snapshot() | live_hashes()
        if result["termination_reason"] in ("user_stop", "agent_stop"):
            try:
                predicted = environment()
                predicted.set_state(initial.initialization_data, initial.initialization_actions, engine.trajectory)
                result.update(
                    db_hash=predicted.get_db_hash(),
                    user_db_hash=predicted.get_user_db_hash(),
                    env_assertions=[
                        predicted.run_env_assertion(EnvAssertion.model_validate(a), raise_assertion_error=False)
                        for a in scenario.get("env_assertions") or ()
                    ],
                )
            except Exception as exc:
                result["replay_error"] = f"{type(exc).__name__}: {exc}"
        return result
