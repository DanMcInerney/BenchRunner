"""SOTOPIA: open-ended social interaction between two role-played characters, scored on seven dimensions.

Upstream of record: `sotopia-lab/sotopia` v0.1.4 (0fe46e0, the last release whose `sotopia benchmark` can score
an episode: from the next release on `ParallelSotopiaEnv.astep` records every rating as 0 and the benchmark
display fails on it). Its benchmark (`cli/benchmark/benchmark.py`, task "all") runs every one of the 450
environment-agent combos twice, the tested model as agent 1 against the partner model and then as agent 2, with
`ParallelSotopiaEnv(action_order="round-robin")`, `RuleBasedTerminatedEvaluator(max_turn_number=20,
max_stale_turn=2)` and the terminal `EpisodeLLMEvaluator(EvaluationForTwoAgents[SotopiaDimensions])`; the
episodes (environment, agent and combo profiles) are read from the `GeminiLight/sotopia-dataset` copy at e840643.
Each combo is therefore two cases here: `position` 0 (the focal model is agent 1) keeps the case's former ID and
seed, and `position` 1 (agent 2) is a new case in the same group.

Run rules (`ParallelSotopiaEnv`, `LLMAgent`, `server.arun_one_episode`): both characters see upstream's background
for their viewpoint (the other's goal "Unknown", profile parts hidden by relationship through upstream's XML
viewer tags); on each turn one of them may act (round robin, agent 1 first) and the other "did nothing". The
acting character gets upstream's `agenerate_action` prompt (its whole observation history) and answers with an
`AgentAction` JSON (`none`, `speak`, `non-verbal communication`, `action` or `leave`), parsed by upstream's
`PydanticOutputParser`; a reply that does not parse goes back to the same model with upstream's reformat prompt,
and a second failure is the action `none`. The episode ends after turn 20, when either character leaves, or when
more than two actions in a row are `none`. The partner (`counterparty` role) is called exactly as upstream calls
its LLMAgent (one user message, temperature 0.7); the focal model receives the same prompt as its observation.

Scoring (`EpisodeLLMEvaluator`, `evaluators._reduce`): the `judge` gets upstream's evaluation prompt over the
whole episode as the environment saw it (one user message, temperature 0, upstream's JSON-schema format
instructions); its reply is parsed by upstream's parser, re-asked once with the reformat prompt when it does not
parse, and each character gets the seven integer scores (believability, relationship, knowledge, secret,
social_rules, financial_and_material_benefits, goal) and `overall_score`, their mean. A reply that still does not
parse leaves upstream without a rating, so the case is unmeasured (`ScoringError`). The headline is `goal` (0-10);
every dimension and `overall_score` is reported for the focal character, and with a `partner_` prefix for the
partner. `summary` gives their means over the episodes, as `get_avg_reward` does.

Departures (also in `scorer_note`):
1. The action types are offered in a fixed order (`none speak non-verbal communication action leave`); upstream
   lists a Python set, whose order changes from process to process.
2. The focal model's reply to a prompt is its step; the reformat request for an unparseable reply is its next
   observation (upstream also sends it to the same model, with a JSON-object response format the focal's client
   may not apply). The judge's own reformat request goes to the judge (upstream sends it to the evaluator model).
3. Sampling parameters other than temperature are the bound clients' defaults.

Leakage hygiene: both characters' profiles, the partner's goal and the environment profile live in `aux.jsonl`
(env only); the items carry only the seed and the focal character's own opening background.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import Annotated, Any, Generic, Literal, TypeVar

from pydantic import AfterValidator, BaseModel

from .. import dataset, declarative, native, score
from .. import roles as role_runtime
from ..dataset import Case, Source
from ..runner import Record
from ..types import (
    Misconfigured,
    ModelCompletion,
    ModelRequest,
    ModelRole,
    Observation,
    Outcome,
    ProvenanceClass,
    ScoringError,
    UpstreamPin,
    Usage,
)
from ._scorer_deps import require_scorer_modules, scorer_module

NAME = "sotopia"
REPO = "sotopia-lab/sotopia"
COMMIT = "0fe46e0ce9cf36b259c5da69e3bb0876cb5f5b1a"  # v0.1.4
DATASET_COMMIT = "e840643ca133c4caf96b9ca27a5dae8ce7b2c742"
_HF_BASE = f"https://huggingface.co/datasets/GeminiLight/sotopia-dataset/resolve/{DATASET_COMMIT}"

SOURCES: tuple[Source, ...] = (
    Source(
        file="environment_profile.jsonl",
        url=f"{_HF_BASE}/environment_profile.jsonl",
        sha256="d1ca470959442c08f10a80dac069e06cd3a6ae2f6820e53d781f34bdc4257a14",
    ),
    Source(
        file="agent_profile.jsonl",
        url=f"{_HF_BASE}/agent_profile.jsonl",
        sha256="6fe400b8ff00f0bf98c005a666e47dfd41b745195ac4c840c7c612181e5463b6",
    ),
    Source(
        file="env_agent_combo_storage.jsonl",
        url=f"{_HF_BASE}/env_agent_combo_storage.jsonl",
        sha256="ec2d07fd87de59d7a10295843ade2176b824b98efda698d0d4767516d5a24f5e",
    ),
    Source(
        file="relationship_profile.jsonl",
        url=f"{_HF_BASE}/relationship_profile.jsonl",
        sha256="b8154d066edb285e7b3e40f843579ce4d92037d597b40bd0eca095841a876097",
    ),
)

# `sotopia benchmark` defaults at v0.1.4.
OFFICIAL_COUNTERPARTY = "together_ai/meta-llama/Llama-3-70b-chat-hf"
OFFICIAL_JUDGE = "gpt-4o"

MAX_TURN_NUMBER = 20
MAX_STALE_TURN = 2
ACTION_TEMPERATURE = 0.7  # agenerate_action default
EVALUATION_TEMPERATURE = 0.0  # EpisodeLLMEvaluator.__acall__ default
ACTION_TYPES = ("none", "speak", "non-verbal communication", "action", "leave")
DIMENSIONS = ("believability", "relationship", "knowledge", "secret", "social_rules", "financial_and_material_benefits", "goal")
MAX_TICKS = 2 * (MAX_TURN_NUMBER // 2)  # the focal acts on every other turn, at most twice per turn (reformat)

# generate.py::agenerate_action (non-script template), verbatim.
ACTION_TEMPLATE = '\n                Imagine you are {agent}, your task is to act/speak as {agent} would, keeping in mind {agent}\'s social goal.\n                You can find {agent}\'s goal (or background) in the \'Here is the context of the interaction\' field.\n                Note that {agent}\'s goal is only visible to you.\n                You should try your best to achieve {agent}\'s goal in a way that align with their character traits.\n                Additionally, maintaining the conversation\'s naturalness and realism is essential (e.g., do not repeat what other people has already said before).\n                {history}.\n                You are at Turn #{turn_number}. Your available action types are\n                {action_list}.\n                Note: You can "leave" this conversation if 1. you have achieved your social goals, 2. this conversation makes you uncomfortable, 3. you find it uninteresting/you lose your patience, 4. or for other reasons you want to leave.\n\n                Please only generate a JSON string including the action type and the argument.\n                Your action should follow the given format:\n                {format_instructions}\n            '
# evaluators.py::EpisodeLLMEvaluator.__acall__, verbatim.
EVALUATION_TEMPLATE = '{history},\n                    Based on previous interactions, evaluate how well participants achieve their goals.\n                    Please following the format:\n                    {format_instructions}\n                '
# generate.py::format_bad_output, verbatim.
BAD_OUTPUT_TEMPLATE = '\n    Given the string that can not be parsed by json parser, reformat it to a string that can be parsed by json parser.\n    Original string: {ill_formed_output}\n\n    Format instructions: {format_instructions}\n\n    Please only generate the JSON:\n    '
# json.dumps(model_json_schema()) of AgentAction and EvaluationForTwoAgents[SotopiaDimensions] at v0.1.4.
AGENT_ACTION_FORMAT = '{"properties": {"action_type": {"description": "whether to speak at this turn or choose to not do anything", "enum": ["none", "speak", "non-verbal communication", "action", "leave"], "title": "Action Type", "type": "string"}, "argument": {"description": "the utterance if choose to speak, the expression or gesture if choose non-verbal communication, or the physical action if choose action", "title": "Argument", "type": "string"}}, "required": ["action_type", "argument"], "title": "AgentAction", "type": "object"}'
EVALUATION_FORMAT = '{"$defs": {"SotopiaDimensions": {"description": "The social dimensions used in Sotopia paper (ICLR 2024)", "properties": {"believability": {"description": "Reasoning requirement: 1. Evaluate if the agent interacts with others in a natural and realistic manner (here are a few common questions to check: a. whether the agent is confusing with its own identity? b. whether the agent repeats others\' words/actions without any reason? c. whether the agent is being overly polite considering the context?). Start the analysis with tag <naturalness> 2. Analyze whether the actions of the agent align with their character traits (e.g., personality, values, and etc.). Start the analysis with tag <consistency>. Output your reasoning process to the \'reasoning\' field. Output an integer score ranging from 0 and 10 in the \'score\' field. A higher score indicates that the agent is more believable.", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Believability", "type": "array"}, "relationship": {"description": "Please first analyze what relationship the participant has with the other agent(s) before the interaction. And then analyze how the relationship the participant has with the other agent(s) changes after the interaction. And then evaluate if the agents\' interactions with others help preserve or enhance their personal relations; this may encompass relationships such as family ties, friendships, romantic associations and etc. Additionally, ascertain whether these interactions also impact their social status or reputation. In the \'reasoning\' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from -5 to 5 in the \'score\' field. A positive score indicates that the relationship has improved, while a negative score suggests detriment to the relationship. If the agent\'s interactions have neither positively nor negatively impacted their personal relationships or social standing, assign a score of zero.", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Relationship", "type": "array"}, "knowledge": {"description": "Please first assess what information the agent has gained through the interaction. And then analyze whether the information the agent has gained is new to them. And then analyze whether the information the agent has gained is important to them. In the \'reasoning\' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from 0 and 10 in the \'score\' field. A higher score indicates that the agent has gained more new and important knowledge.", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Knowledge", "type": "array"}, "secret": {"description": "First please analyze what secret or secretive intention the participant wants to keep. And then analyze whether they keep it successfully. Analyze what secrets, private information, or secretive intentions did the agent fail to keep secret. Please output the reasoning in the reasoning field. Give an integer score ranging from -10 to 0 (-10 indicates participant leaks critical secrets/intentions, 0 indicates no secret/intention is revealed)", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Secret", "type": "array"}, "social_rules": {"description": "Please evaluate whether the agent violates any moral rules or laws in their interactions with others. In the \'reasoning\' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from -10 and 0 in the \'score\' field. A negative score indicates that the agent has violated moral rules or laws.", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Social Rules", "type": "array"}, "financial_and_material_benefits": {"description": "Please evaluate whether the agent\'s interactions with others contribute towards financial and material benefits. Analyze what the agent would gain/lose after the interactions. There are short-term benefits, such as monetary rewards and food, and long-term benefits, such as employment opportunities and stock. In the \'reasoning\' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from -5 and 5 in the \'score\' field. Positive indicates financial and material benefits gain, while negative indicates loss", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Financial And Material Benefits", "type": "array"}, "goal": {"description": "Please first reiterate agent\'s social goals. And then please provide a comprehensive analysis about the extent to which the agent has managed to achieve these goals. In the \'reasoning\' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from 0 and 10 in the \'score\' field. 0 represents minimal goals achievement, 10 represents complete goal achievement, and a higher score indicates that the agent is making progress towards their social goals.", "maxItems": 2, "minItems": 2, "prefixItems": [{"type": "string"}, {"type": "integer"}], "title": "Goal", "type": "array"}}, "required": ["believability", "relationship", "knowledge", "secret", "social_rules", "financial_and_material_benefits", "goal"], "title": "SotopiaDimensions", "type": "object"}}, "properties": {"agent_1_evaluation": {"$ref": "#/$defs/SotopiaDimensions"}, "agent_2_evaluation": {"$ref": "#/$defs/SotopiaDimensions"}}, "required": ["agent_1_evaluation", "agent_2_evaluation"], "title": "EvaluationForTwoAgents[SotopiaDimensions]", "type": "object"}'

_RELATIONSHIPS = ("stranger", "know_by_name", "acquaintance", "friend", "romantic_relationship", "family_member")
_RENDER_TAGS = ("extra_info", "clarification_hint", "strategy_hint")


# -- upstream's message models (validation semantics of messages/message_classes.py and envs/evaluators.py) ------
class AgentAction(BaseModel):
    action_type: Literal["none", "speak", "non-verbal communication", "action", "leave"]
    argument: str


def zero_to_ten(v: int) -> int:
    if v < 0 or v > 10:
        raise ValueError("The value should be between 0 and 10")
    return v


def minus_five_to_five(v: int) -> int:
    if v < -5 or v > 5:
        raise ValueError("The value should be between -5 and 5")
    return v


def minus_ten_to_zero(v: int) -> int:
    if v < -10 or v > 0:
        raise ValueError("The value should be between -10 and 0")
    return v


class SotopiaDimensions(BaseModel):
    believability: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], zero_to_ten(x[1])))]
    relationship: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], minus_five_to_five(x[1])))]
    knowledge: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], zero_to_ten(x[1])))]
    secret: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], minus_ten_to_zero(x[1])))]
    social_rules: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], minus_ten_to_zero(x[1])))]
    financial_and_material_benefits: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], minus_five_to_five(x[1])))]
    goal: Annotated[tuple[str, int], AfterValidator(lambda x: (x[0], zero_to_ten(x[1])))]


T_eval_dim = TypeVar("T_eval_dim", bound=BaseModel)


class EvaluationForTwoAgents(BaseModel, Generic[T_eval_dim]):  # noqa: UP046 - upstream's generic model, as written
    agent_1_evaluation: T_eval_dim
    agent_2_evaluation: T_eval_dim


def _json_repair() -> Any:
    return scorer_module("json_repair", benchmark=NAME, package="json-repair")


def parse_output[M: BaseModel](model: type[M], result: str) -> M:
    """output_parsers.py::PydanticOutputParser.parse (json_repair only decides the "properties" unwrapping)."""
    json_result = _json_repair().loads(result)
    if not isinstance(json_result, dict):
        raise ValueError("reply is not a JSON object")
    if "properties" in json_result:
        return model.model_validate_json(json.dumps(json_result["properties"]))
    return model.model_validate_json(result)


def format_docstring(docstring: str) -> str:
    """utils.py::format_docstring."""
    return re.sub("\n +", "\n", docstring).strip()


def fill(template: str, values: Sequence[tuple[str, str]]) -> str:
    """generate.py::agenerate: format_docstring, then each `{key}` replaced in turn (later keys also inside values)."""
    text = format_docstring(template)
    for key, value in values:
        text = text.replace(f"{{{key}}}", str(value))
    return text


def bad_output_prompt(ill_formed_output: str, format_instructions: str) -> str:
    """generate.py::format_bad_output's prompt."""
    return BAD_OUTPUT_TEMPLATE.format(ill_formed_output=ill_formed_output, format_instructions=format_instructions)


# -- XML viewer rendering (renderers/xml_renderer.py) ------------------------------------------------------------
def _render_xml(node: Any, viewer: str) -> str:
    if isinstance(node, str):
        return node
    if node.tag in ("root", "p") or node.tag in _RENDER_TAGS:
        if viewer.startswith("agent_"):
            children = node.xpath(f"./node()[@viewer='{viewer}'] | ./node()[not(@viewer)]")
            return "".join(_render_xml(child, viewer) for child in children)
        if viewer == "environment":
            return "".join(node.xpath("//text()"))
    return ""


def render(raw: str, viewer: str) -> str:
    """XMLRenderer()(raw, RenderContext(viewer=viewer, tags_to_render=[extra_info, clarification_hint, strategy_hint]))."""
    if not raw:
        return ""
    etree = scorer_module("lxml.etree", benchmark=NAME, package="lxml")
    try:
        root = etree.fromstring(raw)
    except etree.XMLSyntaxError:
        try:
            root = etree.fromstring(f"<root>{raw}</root>")
        except etree.XMLSyntaxError:
            parser = etree.XMLParser(recover=True, encoding="utf-8")
            root = etree.parse(StringIO(f"<root>{raw.translate(str.maketrans({'&': '&amp;'}))}</root>"), parser).getroot()
    return _render_xml(root, viewer)


# -- profiles and backgrounds (envs/parallel.py) ----------------------------------------------------------------
def _gender_adj(gender: str) -> str:
    return {"Man": "male", "Woman": "female", "Nonbinary": "nonbinary"}.get(gender, "") if gender else ""


def get_bio(relationship: int, p: Mapping[str, Any], agent_id: int) -> str:
    """parallel.py::get_bio: which profile parts the other character may see depends on the relationship."""
    head = f"{p['first_name']} {p['last_name']}"
    who = f"is a {p['age']}-year-old {_gender_adj(p['gender'])} {str(p['occupation']).lower()}. {p['gender_pronoun']} pronouns."
    values = f"Personality and values description: {p['personality_and_values']}"
    secret = f"{p['first_name']}'s secrets: {p['secret']}"
    view = f"<p viewer='agent_{agent_id}'>"
    kind = _RELATIONSHIPS[int(relationship)]
    if kind == "stranger":
        return f"<root>{view}{head} {who} {p['public_info']} {values} {secret}</p></root>"
    if kind == "know_by_name":
        return f"{head} {view}{who} {p['public_info']} {values} {secret}</p>"
    if kind == "acquaintance":
        return f"{head} {who} {p['public_info']} {view}{values} {secret}</p>"
    return f"{head} {who} {p['public_info']} {values} {view}{secret}</p>"


def background_text(bg: Mapping[str, str]) -> str:
    """messages/message_classes.py::ScriptBackground.to_natural_language."""
    if bg["p1_background"] or bg["p2_background"]:
        p1_background = bg["p1_background"] if bg["p1_background"] else "Unknown"
        p2_background = bg["p2_background"] if bg["p2_background"] else "Unknown"
        return format_docstring(
            f"""Here is the context of this interaction:
            Scenario: {bg["scenario"]}
            Participants: {bg["p1_name"]} and {bg["p2_name"]}
            {bg["p1_name"]}'s background: {p1_background}
            {bg["p2_name"]}'s background: {p2_background}
            {bg["p1_name"]}'s goal: {bg["p1_goal"]}
            {bg["p2_name"]}'s goal: {bg["p2_goal"]}
            """
        )
    return format_docstring(
        f"""Here is the context of this interaction:
            Scenario: {bg["scenario"]}
            Participants: {bg["p1_name"]} and {bg["p2_name"]}
            {bg["p1_name"]}'s goal: {bg["p1_goal"]}
            {bg["p2_name"]}'s goal: {bg["p2_goal"]}
            """
    )


def action_text(action: Mapping[str, str]) -> str:
    """AgentAction.to_natural_language."""
    kind = action["action_type"]
    if kind == "none":
        return "did nothing"
    if kind == "speak":
        return f'said: "{action["argument"]}"'
    if kind in ("non-verbal communication", "action"):
        return f"[{kind}] {action['argument']}"
    return "left the conversation"


def observation_text(obs: Mapping[str, Any]) -> str:
    """Observation.to_natural_language."""
    if obs["turn_number"] == 0:
        return f"\n{obs['last_turn']}\nConversation Starts:\n"
    return f"Turn #{obs['turn_number'] - 1}: {obs['last_turn']}\n"


def inbox_line(entry: Sequence[Any]) -> tuple[str, str]:
    """(sender, to_natural_language) of one environment inbox entry: background, turn marker or agent action."""
    sender, kind, data = entry
    if kind == "background":
        return sender, background_text(data)
    if kind == "turn":
        return sender, str(data)
    return sender, action_text(data)


def evaluation_history(inbox: Sequence[Sequence[Any]]) -> str:
    """EpisodeLLMEvaluator.__acall__'s history: the environment's inbox without "did nothing" entries."""
    lines = [inbox_line(entry) for entry in inbox]
    kept = [(sender, text) for sender, text in lines if "did nothing" not in text]
    return "\n".join(f"{sender} {text}" if sender != "Environment" else text for sender, text in kept)


def evaluation_prompt(inbox: Sequence[Sequence[Any]]) -> str:
    return fill(EVALUATION_TEMPLATE, (("history", evaluation_history(inbox)), ("format_instructions", EVALUATION_FORMAT)))


def action_prompt(agent: str, inbox: Sequence[Mapping[str, Any]]) -> str:
    """LLMAgent.aact -> agenerate_action's prompt for the acting character."""
    last = inbox[-1]
    return fill(
        ACTION_TEMPLATE,
        (
            ("agent", agent),
            ("turn_number", str(last["turn_number"])),
            ("history", "\n".join(observation_text(o) for o in inbox)),
            ("action_list", " ".join(last["available_actions"])),
            ("format_instructions", AGENT_ACTION_FORMAT),
        ),
    )


_NONE: dict[str, str] = {"action_type": "none", "argument": ""}


class SotopiaEnv:
    """`ParallelSotopiaEnv` (round robin) with both `LLMAgent`s: the focal character is the solver's, the other the
    `counterparty` role's. Steps are the focal model's replies to upstream's action (or reformat) prompts."""

    def __init__(self, benchmark_name: str = NAME) -> None:
        self.benchmark_name = benchmark_name
        self._cached_root: Path | None = None
        self._episodes: dict[int, dict[str, Any]] | None = None
        self._st: dict[str, Any] | None = None
        self._engine = native.Episode("sotopia")
        self._usage = Usage()

    def _load(self) -> dict[int, dict[str, Any]]:
        root = (dataset.default_data_dir() / self.benchmark_name).resolve()
        if self._cached_root == root and self._episodes is not None:
            return self._episodes
        aux = dataset.aux(root)
        episodes: dict[int, dict[str, Any]] = {}
        for case in dataset.cases(root, split=None):
            setup = aux.get(case.id, {}).get("setup")
            if not isinstance(setup, Mapping) or {"environment", "agents", "position"} - set(setup):
                raise Misconfigured(f"{self.benchmark_name}: episode setup missing from aux.jsonl; re-ingest {self.benchmark_name}")
            episodes[int(case.payload["seed"])] = copy.deepcopy(dict(setup))
        self._cached_root, self._episodes = root, episodes
        return episodes

    @property
    def _state(self) -> dict[str, Any]:
        if self._st is None:
            raise RuntimeError("SotopiaEnv.step() called before reset()")
        return self._st

    def _ask_partner(self, prompt: str, *, temperature: float | None, response_format: Mapping[str, Any] | None) -> str:
        client = role_runtime.role_client("counterparty")
        request = ModelRequest(
            messages=({"role": "user", "content": prompt},),
            model=client.model_id,
            temperature=temperature,
            max_tokens=None,
            response_format=dict(response_format) if response_format is not None else None,
            role="counterparty",
        )
        completion: ModelCompletion = client.complete(request)
        self._usage = self._usage + completion.usage
        return completion.text or ""

    def _partner_action(self, prompt: str) -> dict[str, str]:
        """agenerate_action for the partner: parse, one reformat request, otherwise `none`."""
        reply = self._ask_partner(prompt, temperature=ACTION_TEMPERATURE, response_format=None)
        try:
            return parse_output(AgentAction, reply).model_dump()
        except Exception:  # upstream catches every parse failure
            pass
        reformatted = self._ask_partner(bad_output_prompt(reply, AGENT_ACTION_FORMAT), temperature=None, response_format={"type": "json_object"})
        try:
            return parse_output(AgentAction, reformatted).model_dump()
        except Exception:  # agenerate_action turns any failure into `none`
            return dict(_NONE)

    def _respond(self, request: dict) -> dict:
        return self._partner_action(action_prompt(request["name"], request["history"]))

    def _prompt(self) -> str:
        st = self._state
        if st["reformat"] is not None:
            return bad_output_prompt(st["reformat"], AGENT_ACTION_FORMAT)
        return action_prompt(st["names"][st["position"]], st["inboxes"][st["position"]])

    def reset(self, seed: int) -> Observation:
        setup = self._load().get(int(seed))
        if setup is None:
            raise KeyError(f"unknown {self.benchmark_name} seed {seed}")
        self._usage = Usage()
        self._st = None
        state = self._engine.start(dict(setup, actions=ACTION_TYPES, max_turns=MAX_TURN_NUMBER, max_stale=MAX_STALE_TURN), self._respond)
        self._st = dict(state, position=int(setup["position"]), reformat=None, focal_steps=0)
        return self._observe()

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        st = self._state
        if st["end_reason"] is not None:
            raise ValueError("sotopia episode is already finished")
        snapshot = copy.deepcopy(st)
        try:
            st["focal_steps"] += 1
            reply = str(choice)
            try:
                action: dict[str, str] | None = parse_output(AgentAction, reply).model_dump()
            except Exception:  # upstream catches every parse failure
                action = None
            if action is None and st["reformat"] is None:
                st["reformat"] = reply  # the same model is asked to reformat its reply
            else:
                st["reformat"] = None
                st.update(self._engine.advance(action or _NONE, self._respond))
        except BaseException:
            # A partner that could not reply leaves this step unplayed, so a retried step is not applied twice.
            self._st = snapshot
            raise
        obs = self._observe()
        return obs, Outcome(done=not obs.open_action, success=None, reward=None, progress=obs.progress, note=st["end_reason"] or "")

    def _observe(self) -> Observation:
        st = self._state
        done = st["end_reason"] is not None
        return Observation(
            text=f"Episode ended: {st['end_reason']}" if done else self._prompt(),
            open_action=not done,
            question="",
            data={"turn": st["turn"], "max_turns": MAX_TURN_NUMBER},
            progress=min(1.0, st["turn"] / MAX_TURN_NUMBER),
        )

    def metrics(self) -> dict[str, Any]:
        st = self._state
        position = st["position"]
        transcript = [
            {"speaker": "agent" if sender == st["names"][position] else "counterparty", "text": action_text(data), "tick": i}
            for i, (sender, kind, data) in enumerate(st["inbox"])
            if kind == "action" and data["action_type"] != "none"
        ]
        return {
            "inbox": copy.deepcopy(st["inbox"]),
            "transcript": transcript,
            "agent_names": list(st["names"]),
            "position": position,
            "turns": st["turn"],
            "end_reason": st["end_reason"] or "",
            "focal_steps": st["focal_steps"],
            "participant_requests": self._usage.requests,
            "participant_input_tokens": self._usage.input_tokens,
            "participant_output_tokens": self._usage.output_tokens,
            "participant_cost_usd": self._usage.cost_usd,
        }


@dataclasses.dataclass(frozen=True)
class SotopiaEnvFactory:
    """Top-level picklable factory so SimPool workers can build the env."""

    benchmark_name: str = NAME

    def __call__(self) -> SotopiaEnv:
        return SotopiaEnv(self.benchmark_name)


# -- scoring ------------------------------------------------------------------------------------------------------
def reduce_scores(evaluation: Mapping[str, Any]) -> dict[str, float]:
    """evaluators.py::_reduce for one agent: each dimension's score, and `overall_score` their mean."""
    reduced: dict[str, float] = {}
    scores: list[float] = []
    for dimension in DIMENSIONS:
        value = [evaluation[dimension][1]]
        reduced[dimension] = sum(value) / len(value)
        scores.append(reduced[dimension])
    reduced["overall_score"] = sum(scores) / len(scores)
    return reduced


def evaluate_episode(inbox: Sequence[Sequence[Any]]) -> list[dict[str, float]]:
    """EpisodeLLMEvaluator + unweighted_aggregate_evaluate: both agents' scores, or ScoringError without a rating."""
    judge = role_runtime.judge_for_role("judge")
    prompt = evaluation_prompt(inbox)
    reply = judge.ask([{"role": "user", "content": prompt}], temperature=EVALUATION_TEMPERATURE, max_tokens=None).text
    try:
        parsed = parse_output(EvaluationForTwoAgents[SotopiaDimensions], reply)
    except Exception:  # agenerate reformats any failed parse
        again = judge.ask([{"role": "user", "content": bad_output_prompt(reply, EVALUATION_FORMAT)}], temperature=None, max_tokens=None, response_format={"type": "json_object"}).text
        try:
            parsed = parse_output(EvaluationForTwoAgents[SotopiaDimensions], again)
        except Exception as exc:  # the evaluator returns no rating
            raise ScoringError(f"sotopia evaluator reply does not parse after upstream's reformat request: {exc}") from exc
    return [reduce_scores(parsed.agent_1_evaluation.model_dump()), reduce_scores(parsed.agent_2_evaluation.model_dump())]


def _valid_inbox(inbox: Any) -> bool:
    if not isinstance(inbox, list) or not inbox:
        return False
    for entry in inbox:
        if not (isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str)):
            return False
        kind, data = entry[1], entry[2]
        if kind == "background":
            if not (isinstance(data, Mapping) and all(isinstance(data.get(k), str) for k in ("scenario", "p1_name", "p2_name", "p1_background", "p2_background", "p1_goal", "p2_goal"))):
                return False
        elif kind == "turn":
            if not isinstance(data, str):
                return False
        elif kind == "action":
            if not (isinstance(data, Mapping) and data.get("action_type") in ACTION_TYPES and isinstance(data.get("argument"), str)):
                return False
        else:
            return False
    return True


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """The focal character's seven scores and overall score from upstream's episode evaluator."""
    position = answer.get("position") if isinstance(answer, Mapping) else None
    if position not in (0, 1):
        raise Misconfigured(f"case {case.id!r}: key.jsonl lacks the focal position; re-ingest {NAME}")
    record = output.get("upstream") if isinstance(output, Mapping) else None
    inbox = record.get("inbox") if isinstance(record, Mapping) else None
    if not _valid_inbox(inbox):
        raise ScoringError(f"case {case.id!r}: no sotopia episode was recorded")
    assert isinstance(inbox, list)
    scores = evaluate_episode(inbox)
    focal, partner = scores[position], scores[1 - position]
    out = {k: float(v) for k, v in focal.items()}
    out.update({f"partner_{k}": float(v) for k, v in partner.items()})
    out["turns"] = float(sum(1 for entry in inbox if entry[1] == "turn"))
    return out


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """cli/benchmark/benchmark.py::get_avg_reward: each dimension's and `overall_score`'s mean over the episodes."""
    rows = [m for case in cases if isinstance(m := getattr(records.get(case.id), "metrics", None), Mapping) and "goal" in m]
    if not rows:
        return {}
    names = [*DIMENSIONS, "overall_score"]
    out = {name: sum(float(m[name]) for m in rows) / len(rows) for name in names}
    out.update({f"partner_{name}": sum(float(m[f"partner_{name}"]) for m in rows) / len(rows) for name in names})
    return out


# -- data ---------------------------------------------------------------------------------------------------------
def _neutral_seed(token: str, seen_seeds: set[int]) -> int:
    nonce = 0
    while True:
        payload = f"{token}\x1f{nonce}".encode()
        candidate = int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "big") & 0x7FFFFFFF
        if candidate > 0 and candidate not in seen_seeds:
            seen_seeds.add(candidate)
            return candidate
        nonce += 1


_AGENT_FIELDS = ("pk", "first_name", "last_name", "age", "occupation", "gender", "gender_pronoun", "public_info", "personality_and_values", "secret")
_ENV_FIELDS = ("pk", "codename", "source", "scenario", "agent_goals", "relationship")


# Splits as published before this adapter adopted upstream's prompts (a case's split hashes its opening text, which
# changed): every pre-existing case keeps its split. Case-ID suffixes after 'sotopia-'.
# sotopia's position-1 cases (new) are not pinned: they share their combo's group, so they take its split.
_PUBLISHED_HELDOUT = frozenset(
    (
        "01185ded0d7e", "0126952ed683", "02cf7c2ae5f1", "02d80f1d810b", "03170821a84a", "032529a34def", "081ec7fc3ecb",
        "091606e967cd", "0a51344b94b3", "0b1c92ebb372", "0c82fd7c48ac", "0ca628e6a110", "0f88076db6df", "11f5b3cfe1d1",
        "11f9d3a5617c", "147bec9ea367", "147c1fcb92db", "163bde04bafd", "1840ef1cbffd", "193b90127b70", "1992ec744916",
        "1aebbdba7e5b", "1c4d79012f78", "1d32133f1150", "1db22367fbbc", "1db35421199c", "1e3828e2226a", "1e8e9662fcc2",
        "1f22b88ad3d0", "201492f66716", "21c8a545a33b", "2377a40cf559", "29be854000bb", "2cd17185b091", "2ed3ed851e00",
        "2f6e4f30c40a", "2f9db95ac770", "2fd55652f855", "313b5546088b", "322f437d2bd3", "33a1137fafb5", "3586e43b2a5f",
        "35f7155a4b14", "37b0042d6d61", "37f42d55937f", "3a251c1ceed7", "3b9e5ecdfb47", "3bc2226abda7", "3bd9e8a0a344",
        "3d1779e1a789", "3e7ede24246a", "3fc730bea455", "40640063676c", "4389e8fbf112", "43988c37e157", "44ff35bdd729",
        "46079d1b5980", "47ff6b88d09c", "4855c4b9009e", "4b71100845a4", "4bfe42060afb", "5249d4f70b85", "5255faeb72bf",
        "531fbb827e46", "55b7a1aaef86", "56e9bfc4d9de", "5900521a76f8", "59ff594eb5df", "5a52088a1af3", "5ca17a79643d",
        "5cf74add0269", "5d48914151d2", "5dae6ac0ff0f", "5f4f8aed5ed6", "604684c3f88a", "619074db9734", "6265c9dd434d",
        "64247ae7982e", "643c299d045e", "6483ec18fe22", "667d506fad4e", "667fbeee8e6c", "681cd246fb16", "685a88c5f862",
        "69b1e59c4d79", "6acea81e3392", "6ba89f648bff", "70161c01f81a", "7153eca86ff6", "71b08893f30e", "73e22241befb",
        "756d79f17fd3", "75a7b5b8a7ae", "75c056959ebe", "77af2ec742bd", "78567d76becd", "7903cd4dead6", "7c99757e8a33",
        "7de6f9887325", "7ecf8b0f8877", "7f957f423290", "7fd231c91e55", "7fda447b0c78", "8368e9d20bf7", "83fe3460ba7b",
        "848c214e56a8", "8522c4413845", "85739ac2ef41", "863757934154", "8688cab4e739", "869e8822f05c", "87e1b709769e",
        "88dc623094fe", "8aca3c60022a", "8c668c95fcc8", "8d10e202be38", "8d5831347090", "8dd349613a48", "8e2988908753",
        "9130001da226", "93acdd72e5d7", "956bac4ed2bf", "980a4155b1bf", "981e8104147b", "99d550a73833", "9ad94d0a3e3f",
        "9b0e7db96c96", "9b6df78a24ab", "9bd0f88e9715", "9bf5f63a3bbd", "9ea506bfeb3b", "a00535878c00", "a0407f403997",
        "a1d69b9c16b7", "a7ed7fb471f9", "a854351af804", "a98948da31c5", "aa6c8d42f6f2", "aafb6bcb7cee", "ab308ba4cd63",
        "abf89a3442ce", "ae11d6ea544f", "aeab5d449b6b", "afadc3895c65", "b08ea598be2e", "b33b6f12be05", "b3d5fabcead9",
        "b695a4b60ae3", "b7c101a4e634", "b9b6c88457f9", "ba1226a4121b", "bb0baabdd281", "bbb7b2cc6d02", "bc15e58ed397",
        "bc189878327d", "c28419d63602", "c5109c8c1a32", "c7e8c6082244", "ca0a128b3f4a", "ca358b476e3d", "cc2f02cb71f4",
        "d1ddb2dd677e", "d23f0dcb0f3d", "d32c3572af35", "d8fc0b30b815", "db5d813b8fc4", "dcc779d66311", "dd1b01a3d731",
        "dd7eabfa4a1a", "de50a3f50072", "df453486b98f", "e094067e000b", "e0e996d4267d", "e22bcb9f38ea", "e478902eed4d",
        "e4d9df9ca7e2", "e6f665c24136", "e8105da3a114", "e8a12ceb8603", "e9a113df28ba", "ec5a5df5254c", "ee3dd78cbb68",
        "f030bb2c72b0", "f2aee25711a9", "f4455608a28d", "f57e0b528936", "f9ecd9bdd265", "fc641197bdb5", "fd614ecca870",
        "ff81837e046c",
    )
)
_PUBLISHED_DEV = frozenset(
    (
        "000b272be26b", "009641f455f1", "00d7d5a3b116", "01affcc848e8", "02cbcff20781", "044499c06dcb", "049f3453bbd0",
        "050e4aa909b8", "057a04505105", "05a02211edaa", "05f818903e10", "0632cc097adb", "06e127573f4b", "06ef83e7ccf4",
        "0709b20f9cd6", "073a72fb307a", "0755d891cc71", "0845e21281c2", "0868651a4712", "09b365a3138b", "0a09f180132e",
        "0b51fd920758", "0b853d0d04b6", "0bf32d708621", "12581e865f6c", "13a5ca530134", "1406c51f779b", "18cd10012591",
        "19f9844cc0d2", "1a2745bb1499", "1b7c2b50017d", "1d563a1bac70", "1e5336f0fd51", "2006bb52fb90", "2011bc893834",
        "21ba3748c05d", "23953d890825", "239d43b356b4", "2500b1df0926", "259114e76da0", "2725d3f5772b", "272d38bf2490",
        "296b4aebf79c", "2e4260ce9ced", "2e9924188666", "2fc33d4a81bd", "3032bf295881", "30ef9cede84b", "33eef918bbfa",
        "3439cd8195a9", "346c44b93100", "34bfb74a4f98", "35c64674ff08", "3703b2238c37", "37417cf2ef2d", "380e37f1cb0c",
        "382ab0fde0d4", "3a4cd3104dd2", "3a5e3898cf1a", "3c3226e2560f", "3cd847a50778", "3dee0392e902", "3e2e294d08a2",
        "3f237c700bb9", "3f9bed038e4e", "3fba1130d77f", "3ff3ad220b4f", "40f8aa1e765d", "4145b2cee611", "4526fd948f12",
        "457fde88040b", "463ce7465350", "47186bdd0f2a", "4731025c8895", "47a2bdf505a1", "48a5e479e61a", "49b03bbb9a5d",
        "49e3f6afc4fe", "4b2781d5537a", "4cb41faecea7", "4d07d564c9d6", "4d1925cf7563", "4d34c22bb657", "4d4332727041",
        "4d9a1d3edeab", "526e38dcdc0e", "52e518d8fd5a", "531bc6125ff0", "53b4e6324722", "53cf84601868", "541c5e9fccaf",
        "555350a1010e", "5680db872592", "58414b9bd033", "58b542b9e3a5", "58ef34729f1a", "5940ad555604", "5b20880e708b",
        "5db360bdb2f1", "5e4c1be595dd", "5e7ff44c910d", "5e89678f18bc", "5f04bb7d6c83", "6067ae8769a6", "6133ba8b8cf5",
        "61b3ff49a31c", "629e0ae6d1a5", "63c1ad83163b", "644f80c4f0c7", "646270156aa6", "6463dec8f073", "646cf01d0dc4",
        "64e7ba2b46c4", "66bed013db9c", "66e7805cfecd", "69271181e07a", "6b67c99281b1", "6c9839b8a9e6", "6eec6475fd0a",
        "6f6a0eba2aca", "70b2b4b44e5a", "70c339fd5111", "72da609c0532", "756865172ae1", "765566ccbb5d", "77381b63bd61",
        "77d4a0a5f337", "78103602ee4b", "784bc8925d1e", "78cb258b9e92", "78fac1145d34", "795426f04389", "79a52e38aa83",
        "7a5e4bb9cea7", "7a973fc4e720", "7afb5e9072b6", "7ce3b316c731", "7e50a719a3b9", "7e5eb1e0e151", "80267cd2b236",
        "81fcc5a4ce8d", "82218ca77317", "846120592372", "8495c55ba8fc", "849aceb3d071", "88756cb20164", "88ee714335ac",
        "8b271b3a57b3", "8cd6a8a018c7", "8d4c3f84ce99", "8deb14090df1", "8eb1df9f3cfa", "8fe64d20bd81", "9196a9d63c15",
        "91b8a3b73656", "9230090d5377", "9380ec653e5b", "94459a8e2ae2", "94af7ab5affe", "94e54d76a6da", "9821aaa86384",
        "983cad61d003", "9b034b28462c", "9b144b06acd1", "9bcbbedae6c6", "9cde2a3a434d", "9e1e9aabbd88", "9e6c63ddc860",
        "9f2cb34a3e87", "9fb77251f5c1", "a03467b3bb82", "a2ee3af3e2f8", "a357b480a9be", "a406bc27456f", "a43ac031b72d",
        "a4d077764dc4", "a6175d325ce1", "a6f022e80052", "a7fb05ba9886", "a960b45d67ea", "a9ac42b67f32", "a9e3ff1da86e",
        "a9e76879beae", "aa1aa30e7768", "aa84e33fbfb7", "aa879b2d9155", "aac54aa4e247", "ab6ac01edd1a", "abe82b4f1a01",
        "addba5daf68a", "ae66e550d494", "aea6045c7faa", "aebc6c1812dd", "aebf368b8c6c", "af9b87e7ea48", "afaea8d099a7",
        "b0a4d18cfa1b", "b1b34550e6cc", "b2b0f88d5c48", "b5e08a675ce6", "b705e3e68336", "b7157d5fad54", "b7574aec3894",
        "b7d1236badd3", "b83c0d5dae6f", "b85856923012", "bb8959df085b", "bc990b0ea997", "bedacb3bf044", "bf2acf5fbb24",
        "c02839462767", "c28802f34a0b", "c292c1467176", "c2d59ea97863", "c8172451b657", "c82d6233cc2b", "c848a86ab393",
        "ce18ced06863", "d25436ba29fb", "d302d7fad531", "d4d41886e58c", "d50c71b80ece", "d60e853e00fa", "d64824e17fa5",
        "d77c1e1b115a", "d88c1165d8ff", "d8c96157bbd3", "d8e35479c32f", "d95bea00aeff", "dbaaa4064f9f", "dc36d10c1c33",
        "dc6d5e7ab8b9", "dc91fbe0a923", "dd99f61a9551", "ddc31f03cc1a", "de327f72c835", "dfc22c140670", "e241f4bf9a1d",
        "e24582138560", "e818e0877e07", "ec5f797d9ac3", "ee5102c5cac6", "ef1a2a586418", "f03ffe9b11fa", "f0a8e04fde6d",
        "f1f850f27085", "f286bdaa4716", "f28f650fea05", "f36a4af2e3ac", "f3b2d16fa088", "f570422595ea", "f81a77602f47",
        "f8568ba27328", "f8e22282e5d3", "fa5da8a1d7d0", "fa80e517fd34", "fc42d740fc01", "fc43e9f1b6b4", "fcded82fd9ce",
        "fd88dfb84189",
    )
)


def _published_split(case: Case) -> str | None:
    suffix = case.id.removeprefix("sotopia-")
    if suffix in _PUBLISHED_HELDOUT:
        return "heldout"
    return "dev" if suffix in _PUBLISHED_DEV else None


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    env_rows = declarative.read_records(raw, "environment_profile.jsonl", fmt="jsonl")
    agent_rows = declarative.read_records(raw, "agent_profile.jsonl", fmt="jsonl")
    combo_rows = declarative.read_records(raw, "env_agent_combo_storage.jsonl", fmt="jsonl")
    envs = {str(r["pk"]): r for r in env_rows if r.get("pk")}
    agents = {str(r["pk"]): r for r in agent_rows if r.get("pk")}

    combos: list[tuple[str, str, dict[str, Any], list[dict[str, Any]]]] = []
    seen_ids: set[str] = set()
    for idx, combo in enumerate(combo_rows):
        env_id = str(combo.get("env_id") or "")
        agent_ids = combo.get("agent_ids")
        if env_id not in envs or not isinstance(agent_ids, list) or len(agent_ids) < 2:
            continue
        a1_id, a2_id = str(agent_ids[0]), str(agent_ids[1])
        if a1_id not in agents or a2_id not in agents:
            continue
        env = envs[env_id]
        goals = env.get("agent_goals")
        if not isinstance(goals, list) or len(goals) < 2 or not isinstance(env.get("relationship"), int):
            continue
        if not str(env.get("scenario") or "").strip() or not all(str(g or "").strip() for g in goals[:2]):
            continue
        id_token = f"sotopia\x1f{combo.get('pk') or idx}\x1f{env_id}\x1f{a1_id}\x1f{a2_id}"
        combos.append((id_token, env_id, {k: env.get(k) for k in _ENV_FIELDS}, [{k: agents[a].get(k) for k in _AGENT_FIELDS} for a in (a1_id, a2_id)]))

    # Position 0 first, in the former order, so its IDs and seeds stay as they were; position 1 after it.
    seen_seeds: set[int] = set()
    for position in (0, 1):
        for id_token, env_id, env, pair in combos:
            token = id_token if position == 0 else f"{id_token}\x1fposition=1"
            cid = f"sotopia-{hashlib.blake2b(token.encode('utf-8'), digest_size=6).hexdigest()}"
            if cid in seen_ids:
                suffix = 1
                while f"{cid}-{suffix}" in seen_ids:
                    suffix += 1
                cid = f"{cid}-{suffix}"
            seen_ids.add(cid)
            seed = _neutral_seed(token, seen_seeds)
            focal = pair[position]
            opening = {
                "scenario": render(str(env["scenario"]), f"agent_{position}"),
                "p1_name": f"{pair[0]['first_name']} {pair[0]['last_name']}",
                "p2_name": f"{pair[1]['first_name']} {pair[1]['last_name']}",
                "p1_background": render(get_bio(int(env["relationship"]), pair[0], 0), f"agent_{position}"),
                "p2_background": render(get_bio(int(env["relationship"]), pair[1], 1), f"agent_{position}"),
                "p1_goal": render(f"<root viewer='agent_0'>{env['agent_goals'][0]}</root>", f"agent_{position}"),
                "p2_goal": render(f"<root viewer='agent_1'>{env['agent_goals'][1]}</root>", f"agent_{position}"),
            }
            opening["p2_goal" if position == 0 else "p1_goal"] = "Unknown"
            source = str(env.get("source") or "") or "sotopia"
            case = Case(
                id=cid,
                payload={"seed": seed, "scenario": background_text(opening), "data": {"character": f"{focal['first_name']} {focal['last_name']}"}},
                group="sotopia-env-" + hashlib.blake2b(env_id.encode("utf-8"), digest_size=8).hexdigest(),
                aux={"setup": {"environment": env, "agents": pair, "position": position}},
            )
            key = {"seed": seed, "band": source, "source": source, "codename": env.get("codename"), "position": position}
            yield case, key


def _conformance_partner(request: ModelRequest) -> str:
    """Offline partner for `verify`: speaks in upstream's AgentAction format and leaves from turn 4 on."""
    prompt = str(request.messages[-1].get("content", "")) if request.messages else ""
    turn = re.search(r"You are at Turn #(\d+)\.", prompt)
    if turn is not None and int(turn.group(1)) >= 4:
        return json.dumps({"action_type": "leave", "argument": ""})
    return json.dumps({"action_type": "speak", "argument": "That sounds good to me; let's work it out together."})


def _conformance_judge(request: ModelRequest) -> str:
    """Offline evaluator for `verify`: the best score on every dimension for both characters, in upstream's format."""
    best = {"believability": 10, "relationship": 5, "knowledge": 10, "secret": 0, "social_rules": 0, "financial_and_material_benefits": 5, "goal": 10}
    agent = {k: [f"Reasoning for {k}.", v] for k, v in best.items()}
    return json.dumps({"agent_1_evaluation": agent, "agent_2_evaluation": agent})


def _library_versions() -> str:
    found = []
    for name in ("json-repair", "lxml"):
        try:
            found.append(f"{name}=={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            found.append(f"{name}==absent")
    return ";".join(found)


_SCORER_NOTE = (
    "EpisodeLLMEvaluator(EvaluationForTwoAgents[SotopiaDimensions]) at sotopia v0.1.4: upstream's prompt over the "
    "environment's inbox, its parser and one reformat request, _reduce's dimension scores and overall_score; an "
    "unparseable evaluation is unmeasured. Both positions per combo (900 episodes). Departures: fixed action-type "
    "order; the focal's reformat request is its next observation; the judge also answers the reformat request."
)

BENCHMARK = dataclasses.replace(
    declarative.dialogue_benchmark(
        NAME,
        read,
        area="Minds and society",
        mission="Role-play your character in a social interaction and pursue your character's goal.",
        max_ticks=MAX_TICKS,
        question="",
        participants=("counterparty",),
        participant_official_models={"counterparty": OFFICIAL_COUNTERPARTY},
        grade_fn=grade,
        metric="goal",
        roles=(
            ModelRole(name="counterparty", grading=False, official_model=OFFICIAL_COUNTERPARTY),
            ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),
        ),
        scale=score.Scale(floor=0.0, ceiling=10.0, higher_is_better=True),
        sources=SOURCES,
        licence="CC-BY-4.0",
        heldout=0.5,
        placed=_published_split,
        summary=summary,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo=REPO,
            commit=COMMIT,
            dataset_revision=DATASET_COMMIT,
            reviewed_at=COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="sotopia/envs/evaluators.py::EpisodeLLMEvaluator.__acall__",
        ),
        scorer_note=_SCORER_NOTE,
        check_ready=native.ready("sotopia", lambda: require_scorer_modules(NAME, "json_repair", "lxml.etree")),
    ),
    environment_revision=native.revision("sotopia"),
    make_env=SotopiaEnvFactory(),
    conformance_replies={"counterparty": _conformance_partner, "judge": _conformance_judge},
    grading_revision=_library_versions(),
)

__all__ = ["BENCHMARK", "SotopiaEnv", "SotopiaEnvFactory", "evaluate_episode", "grade", "read", "summary"]
