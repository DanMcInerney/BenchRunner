"""Run the upstream parallel environment and export its private inbox for offline evaluation."""

import asyncio
from unittest.mock import patch

from sotopia.agents.base_agent import BaseAgent
from sotopia.agents.llm_agent import Agents
from sotopia.database import AgentProfile, EnvironmentProfile
from sotopia.envs.evaluators import Evaluator, RuleBasedTerminatedEvaluator
from sotopia.envs.parallel import ParallelSotopiaEnv
from sotopia.messages import AgentAction, SimpleMessage


class Termination(RuleBasedTerminatedEvaluator):
    reason = None

    def __call__(self, turn_number, messages):
        results = super().__call__(turn_number, messages)
        self.reason = results[0][1][1] or None
        return results


class Recorder(Evaluator):
    """Capture the exact judge input. SOTOPIA also reads the evaluator prompt on termination."""

    prompt = ""

    def __call__(self, turn_number, messages):
        self.messages = list(messages)
        return []

    async def __acall__(self, turn_number, messages):
        return self(turn_number, messages)


async def execute(config, exchange):
    termination = Termination(config["max_turns"], config["max_stale"])
    recorder = Recorder()
    env = ParallelSotopiaEnv(
        env_profile=EnvironmentProfile(**config["environment"]),
        action_order="round-robin",
        evaluators=[termination],
        terminal_evaluators=[recorder],
    )
    env.available_action_types = config["actions"]
    agents = Agents()
    for profile in config["agents"]:
        agent = BaseAgent(agent_profile=AgentProfile(**profile))
        agents[agent.agent_name] = agent
    observations = env.reset(agents=agents)
    histories = [[], []]
    done = False
    while True:
        inbox = []
        for sender, msg in (recorder.messages if done else env.inbox):
            if isinstance(msg, SimpleMessage):
                inbox.append([sender, "turn", msg.message])
            else:
                inbox.append([sender, "action" if isinstance(msg, AgentAction) else "background", msg.model_dump()])
        state = dict(names=env.agents, inbox=inbox, inboxes=histories, turn=env.turn_number, end_reason=termination.reason)
        if done:
            return state
        for history, name in zip(histories, env.agents, strict=True):
            history.append(observations[name].model_dump())
        acting = env.action_mask.index(True)
        if acting == config["position"]:
            action = exchange(done=False, state=state)
        else:
            action = exchange(request=dict(name=env.agents[acting], history=histories[acting]))
        observations, _, terminated, _, _ = await env.astep(
            {
                name: AgentAction(**action) if i == acting else AgentAction(action_type="none", argument="")
                for i, name in enumerate(env.agents)
            },
        )
        done = any(terminated.values())


# The profiles are supplied in memory. Suppress Redis OM's constructor-only server probe.
@patch("redis_om.model.model.has_redis_json", lambda db: True)
def run(config, exchange):
    return asyncio.run(execute(config, exchange))
