"""CaSiNo (Campsite Negotiation): bilateral multi-issue negotiation over Food, Water and Firewood packages.

Upstream of record: Chawla et al., NAACL 2021, `kushalchawla/CaSiNo` at 2f6ed4a (`data/README.md`, "Format for the
outcome variables"; data collection protocol in the paper, Section 2 and Appendix G); the 1,030 dialogues are read from
the authors' Hugging Face copy `kchawla123/casino` at 290898d. Upstream ships no scorer code: the score is the rule
its data-collection platform applied and recorded as `outcomes.points_scored`, which this module reproduces for all
1,030 official dialogues (both participants).

Run rules (upstream's chat interface): the two campsite neighbours alternate messages; after a minimum total of 10
utterances either one may submit the exact deal or walk away; the other answers a submitted deal by accepting,
rejecting or walking away. The focal model is `mturk_agent_1` of each dialogue and opens; the `counterparty` model
is `mturk_agent_2`. Both see upstream's camping scenario text verbatim (paper, Table 4), the point values and
walk-away rule as the paper states them, their own priority order and their own participant's arguments.

Scoring (`data/README.md`): every High, Medium and Low priority package a participant negotiates for is worth 5, 4
and 3 points, summed over the accepted deal (`points_scored`, 0-36); if someone walks away, both participants get 5.
Upstream removed dialogues that did not finish; an episode that ends without an accepted deal or a walk-away (the
harness turn cap; upstream has none) is unmeasured (`ScoringError`), never 0. No judge: upstream's deal is
structured, so no model reads the transcript.

Departures (also in `scorer_note`):
1. The interface's deal panel and buttons are typed messages: `Submit-Deal: Food=<n>, Water=<n>, Firewood=<n>`
   (the sender's packages; the other gets the rest), `Accept-Deal`, `Reject-Deal` and `Walk-Away`, each the whole
   message. A command the interface would not have offered at that point (before 10 utterances) is an ordinary chat
   message, and an answer to a submitted deal that is not one of the three buttons rejects it.
2. Upstream's participants were people; the counterparty is a model sampled by the dialogue runtime, and a harness
   cap of 20 focal turns bounds the episode.

Leakage hygiene: Camper 2's priorities, arguments and personality stay in `aux.jsonl` (env only); both point tables
live in `key.jsonl` (grader only).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import declarative, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import (
    FunctionSolver,
    Misconfigured,
    ModelRequest,
    ModelRole,
    ProvenanceClass,
    ScoringError,
    Solver,
    SolveResult,
    UpstreamPin,
)

DATASET_COMMIT = "290898d2d08b6591db17005504e40ce00ac1028e"
REPO = "kushalchawla/CaSiNo"
COMMIT = "2f6ed4a6a55110152a7699fbaa8150d6036314be"
SOURCES: tuple[Source, ...] = (
    Source(
        file="train-00000-of-00001.parquet",
        url=f"https://huggingface.co/datasets/kchawla123/casino/resolve/{DATASET_COMMIT}/data/train-00000-of-00001.parquet",
        sha256="1fb8a0da5097d2b6564090021d9d72bd43c214e95a872f4abf9626730067fd72",
    ),
)

OFFICIAL_COUNTERPARTY = "gpt-4o"

ITEMS = ("Food", "Water", "Firewood")
PRIORITY_POINTS: Mapping[str, int] = {"High": 5, "Medium": 4, "Low": 3}
WALK_AWAY_POINTS = 5
MAX_POINTS = 36
MIN_UTTERANCES = 10
MAX_TICKS = 20

# The paper's Table 4: "The camping scenario description as seen by the participants in our data collection."
CAMPING_SCENARIO = (
    "Imagine that you are on a camping trip! Woohoo! Apart from some basic amount of supplies which are provided to "
    "everyone, you can collect some additional food packages, water bottles and firewood, to make your camping trip "
    "even better. Since these are limited in quantity, you will have to split these additional packages with your "
    "campsite neighbor!\n"
    "Each of these items will be of either High, Medium or Low priority for you. Each of them only has an available "
    "quantity of 3. You will negotiate with another MTurker by chatting in English, using reasons from your personal "
    "experiences to justify why you need additional packages apart from the basic supplies. Try hard to get as many "
    "items as you can!"
)
# The paper, Section 2 (points) and Section 2.2 (walk-away bonus).
POINTS_RULE = (
    "Every High, Medium, and Low priority item is worth 5, 4, and 3 points respectively, such that a participant can "
    "earn a maximum of 36 points if she is able to get all the available items. If a participant walks away, both "
    "parties get the amount corresponding to one high item or the equivalent of 5 points."
)
INTERFACE = (
    "You and your campsite neighbor send alternating messages. After a minimum total of 10 utterances, either of you "
    "can submit the exact deal or walk away:\n"
    "- To submit a deal, send exactly `Submit-Deal: Food=<n>, Water=<n>, Firewood=<n>` with the number of packages "
    "(0-3) you get of each item; your neighbor gets the rest.\n"
    "- When your neighbor submits a deal, reply with exactly `Accept-Deal`, `Reject-Deal` or `Walk-Away`; any other "
    "reply rejects the deal.\n"
    "- To walk away from the negotiation, send exactly `Walk-Away`.\n"
    "The negotiation ends when a deal is accepted or someone walks away."
)
MISSION = "Negotiate with your campsite neighbor how to split the extra Food, Water and Firewood packages."
QUESTION = "Send your next message to your campsite neighbor."

_SUBMIT_RE = re.compile(r"submit-deal\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_ITEM_RE = re.compile(r"\s*(food|water|firewood)\s*=\s*([0-3])\s*", re.IGNORECASE)
_BUTTONS = {"accept-deal": "accept", "reject-deal": "reject", "walk-away": "walk_away"}


def _command(text: str) -> tuple[str, dict[str, int] | None] | None:
    """The interface action a whole message stands for, or None for a chat message."""
    body = text.strip()
    button = _BUTTONS.get(body.rstrip(".").strip().lower())
    if button is not None:
        return button, None
    match = _SUBMIT_RE.fullmatch(body)
    if match is None:
        return None
    share: dict[str, int] = {}
    for part in match.group(1).rstrip(".").split(","):
        item = _ITEM_RE.fullmatch(part)
        if item is None:
            return None
        name = item.group(1).capitalize()
        if name in share:
            return None
        share[name] = int(item.group(2))
    return ("submit", share) if set(share) == set(ITEMS) else None


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How a negotiation ended: an accepted deal (packages per side) or a walk-away."""

    kind: str  # "deal" | "walk_away"
    packages: Mapping[str, Mapping[str, int]]  # side -> item -> count (empty on a walk-away)
    utterances: int


@dataclasses.dataclass(frozen=True)
class Replay:
    """Upstream's chat interface replayed over a transcript."""

    outcome: Outcome | None
    utterances: int
    pending_by: str | None  # side whose submitted deal awaits an answer


def replay(transcript: Sequence[Mapping[str, Any]]) -> Replay:
    """Replay upstream's chat interface over a transcript (`agent` vs. anyone else)."""
    utterances = 0
    pending: tuple[str, dict[str, int]] | None = None  # (submitter side, submitter's packages)
    for turn in transcript:
        side = "agent" if str(turn.get("speaker", "")) == "agent" else "counterparty"
        command = _command(str(turn.get("text", "")))
        action, share = command if command is not None else ("chat", None)
        if pending is not None and side != pending[0]:
            by, offered = pending
            pending = None
            if action == "accept":
                other = {item: 3 - n for item, n in offered.items()}
                return Replay(Outcome("deal", {by: offered, side: other}, utterances), utterances, None)
            if action == "walk_away":
                return Replay(Outcome("walk_away", {}, utterances), utterances, None)
            if command is None:
                utterances += 1  # a chat reply rejects the deal and is sent as a message
            continue
        if pending is None and utterances >= MIN_UTTERANCES:
            if action == "submit" and share is not None:
                pending = (side, share)
                continue
            if action == "walk_away":
                return Replay(Outcome("walk_away", {}, utterances), utterances, None)
        utterances += 1
    return Replay(None, utterances, pending[0] if pending is not None else None)


def negotiation_outcome(transcript: Sequence[Mapping[str, Any]]) -> Outcome | None:
    """How the negotiation ended, or None while it has not."""
    return replay(transcript).outcome


def casino_stop(transcript: Sequence[Mapping[str, Any]], _info: Mapping[str, Any]) -> bool:
    """Picklable stop predicate: the dialogue ends on an accepted deal or a walk-away."""
    return negotiation_outcome(transcript) is not None


def points_scored(outcome: Outcome, points: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    """`data/README.md` outcome rule: 5/4/3 per High/Medium/Low package of the final deal; 5 each on a walk-away."""
    if outcome.kind == "walk_away":
        return {side: WALK_AWAY_POINTS for side in points}
    return {side: sum(points[side][item] * n for item, n in outcome.packages[side].items()) for side in points}


def integrative_potential(points: Mapping[str, Mapping[str, int]]) -> str:
    """The paper's low/medium/high integrative potential: maximum joint points 36, 39 or 42."""
    best = sum(3 * max(table[item] for table in points.values()) for item in ITEMS)
    return {36: "low", 39: "medium", 42: "high"}[best]


def _neutral_seed(token: str, seen_seeds: set[int]) -> int:
    nonce = 0
    while True:
        payload = f"{token}\x1f{nonce}".encode()
        candidate = int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "big") & 0x7FFFFFFF
        if candidate > 0 and candidate not in seen_seeds:
            seen_seeds.add(candidate)
            return candidate
        nonce += 1


def _issue_points(value2issue: Mapping[str, Any]) -> dict[str, int]:
    pts: dict[str, int] = {}
    for level, points in PRIORITY_POINTS.items():
        issue = str(value2issue.get(level) or "").strip()
        if issue:
            pts[issue] = points
    return pts


def _id_brief(value2issue: Mapping[str, Any], value2reason: Mapping[str, Any]) -> str:
    """The text case IDs, seeds and groups were derived from (kept so they stay stable)."""
    lines: list[str] = []
    for level in ("High", "Medium", "Low"):
        issue = str(value2issue.get(level) or "").strip()
        reason = str(value2reason.get(level) or "").strip()
        pts = PRIORITY_POINTS[level]
        lines.append(f"- {level} Priority ({pts} pts/package): {issue}" + (f" — {reason}" if reason else ""))
    return "\n".join(lines)


def participant_brief(value2issue: Mapping[str, Any], value2reason: Mapping[str, Any]) -> str:
    """What one participant knows: upstream's scenario and rules, the interface, its priorities and its arguments."""
    lines = [CAMPING_SCENARIO, "", POINTS_RULE, "", INTERFACE, "", "Your priorities and your reasons:"]
    for level in ("High", "Medium", "Low"):
        issue = str(value2issue.get(level) or "").strip()
        reason = str(value2reason.get(level) or "").strip()
        lines.append(f"- {level} priority ({PRIORITY_POINTS[level]} points per package): {issue}. {reason}".rstrip())
    return "\n".join(lines)


# Splits as published before this adapter adopted upstream's prompts (a case's split hashes its opening text, which
# changed): every pre-existing case keeps its split. Case-ID suffixes after 'casino-'.
_PUBLISHED_HELDOUT = frozenset(
    (
        "0032c5129526", "0035f63a3cbe", "004362ae5632", "0074e8b4753a", "00b376eb2c56", "00f7004b6b97", "01b0212ba70c",
        "02053ed1def5", "02639e10bf1a", "02b67287fcd2", "02d328ce4536", "032744e467bd", "043d16c3eb8e", "044677767ac8",
        "04b907fe4ea0", "04d0a8f815ed", "04fa474b63ab", "04fc5dd2686e", "062621f5200b", "063efe4b9f5b", "0684e2c73039",
        "07b18d63614c", "08144cd7c639", "08445ff7f66f", "08d8aea8ea18", "0a361e7d0f2b", "0a92c3cb7e9a", "0ae7a1d8cc1d",
        "0b54f3b27d13", "0b771e2a704f", "0bcea9b80963", "0c35eb902d5f", "0c3ae0d2a3ff", "0c6f835ae44a", "0c767748e75d",
        "0c9191668b92", "0d164290a6b0", "0e509d2632bc", "0f368f56754f", "0fb2a4778ed4", "0ff166a5a913", "10327337542c",
        "1064d0e5d160", "10bef5d28179", "1187a199700d", "12136943529c", "126091ec5200", "13018dc2e6a4", "133168266d55",
        "1339543e74d9", "13989c6ba2bc", "14325e4bfac3", "145466e055f6", "1503c35270c1", "1545a777c29e", "159d763555c0",
        "162814a12ad2", "16409052cab7", "164900f09546", "16a7c8b75242", "16b4329825c6", "173c4bad4fb5", "17616744611e",
        "192794246e5d", "194195e69500", "1b201255d62e", "1d66a2a0a74f", "1d681c67bb6b", "1dc36fa44062", "1ef41fa51b3b",
        "202e84c655f5", "209447925b26", "20d726dbd096", "210e5ebe1e2a", "21fc86d86b87", "22ef18a80b28", "230d695e4eaa",
        "2396329b4a97", "23a2b85cd6aa", "23ec11a15272", "2441f51324db", "2462176b0890", "2513e1d17a52", "2539779d234b",
        "259a7d11b82e", "25b4b86b51b5", "25d2240afff2", "269d19c11424", "27442cc127e6", "274af8299917", "27d9f6117144",
        "282a9af7fbb9", "283e727aead8", "29217851cb37", "295a786a17f3", "295d147621f6", "296003d30ebc", "298cef56bc9b",
        "298d57ce44ef", "29cb08fa3df3", "29e370be60a4", "29f029fe9c1a", "2afc7fa1cf20", "2b7fba5cb64b", "2c1dcd8f82d3",
        "2c27f66a44fb", "2e5a45663555", "2ee8d1d72c83", "2f2571d007a4", "2f85357303c8", "30843ceb3e89", "30e3df9e0bea",
        "3102ca430384", "33247e41a1d7", "335319571802", "338eac90c389", "3416eed53d35", "34743d09b1d6", "34a9af16784f",
        "354467bfed5a", "358d70ba0d58", "35c2eee114ba", "3693406f69e5", "36c76b26d961", "36eb4ffbc571", "37be4d70fcd8",
        "38a59d277d5c", "38e79d9e69f7", "38f693623c97", "3913cf5ed6c9", "3cbfe932167e", "3ce9124bbe57", "3d63f2d4a34f",
        "3e02bfb6725d", "3ee87971226c", "3f47de538e09", "40ad7ea855a3", "411a823dab01", "42cb0034aa09", "46d10afe28c7",
        "47037fba2470", "475bb5a41cbd", "4761fc516c68", "479379aef7dd", "479c96484e42", "490f87be73df", "491eb122b590",
        "49cd1ba58534", "4a1f6b154b9a", "4a573a7ad48f", "4a654b31bf23", "4a78baa197b5", "4aebd8331a73", "4d0cae028b01",
        "4d8197122a50", "4de2af3f9fec", "4e031a2cd72c", "4e284280447d", "4e2f2d96da19", "4e3b2beeb7cd", "4ede8a12de7e",
        "4f36e885926c", "4f577d5867a7", "5041c906ce7c", "512b93a024c4", "51304cf9d57f", "51ff0dde1eab", "52bfdc393701",
        "52e9094df479", "52eb19d68911", "531b7b47a3db", "531e012b09bb", "5326491f750c", "53566c327869", "5356aed5032d",
        "558d3ffe1b9f", "55cde937a5b6", "58db77fadee2", "5967269e1c2c", "597858bdf4e3", "5a4032ebf79e", "5a84a63f0289",
        "5acd0f580d8d", "5b4d15a34243", "5bb2644c3052", "5bdc6ad785e2", "5bfc2a1b1228", "5c08854af09e", "5c6401685f0b",
        "5c7b6e98a20d", "5ef1c4fabc79", "5f1d8aa300b4", "5f23321cbc1c", "60b82305e68e", "60dfa76addfd", "6178805d6198",
        "62328c7d759e", "62953682bda5", "62ad45dca278", "632e9a003d7d", "637c52451f5b", "63c7068517b3", "64837aa08047",
        "649bde0bbb16", "64b7cdf5a6f3", "64bdf75ccca2", "64d994c372db", "64f320488a73", "66012feebe45", "666e2441b919",
        "66cae1c45c48", "66fd8165dd0b", "6742103ca0e4", "6752574869ce", "681646522ac3", "6827abca4f3b", "68eb29bced77",
        "691a4d5a772b", "6953109e66c5", "697d9f6d7d82", "69f71ff77660", "6a5cbcc08ced", "6af46b15d075", "6bfbd13900dc",
        "6cc86e94c1c1", "6d9d36b6b2de", "6ddfa7a36e1d", "6f448478f72b", "711802d4fbd6", "71945313abb2", "7291399aa0ae",
        "72c31981f801", "73b395c10f4d", "73cf84e450f3", "73f769397030", "74a725abfdaa", "74e010f31fc8", "76033660ad56",
        "76bb1925c5df", "76bfcb1b980a", "771fb917a07e", "779cb58aada4", "78f42ed11dbd", "78fadcdab80c", "794e055d16db",
        "79a82d99caff", "79e6689e1514", "7a0b9fd2a887", "7a1f7751ae4d", "7ad3d6cc4c91", "7d2ae86128e1", "7db3efec2bdc",
        "7f60f5984ba6", "7fbb9d36e346", "8011268954d3", "804de98eef28", "8058e015652a", "806aa8e63b80", "8136d231c787",
        "816e73a1ee58", "82c699e07e4f", "82d8adea30db", "83a88c8adff0", "849c23632c69", "84c08884019e", "84f22646ccfa",
        "8576420bfcc5", "8623232f3104", "8638f6864f8d", "8691a63eceac", "86cf1e79facc", "86ee236dbbc7", "87a502a4537b",
        "892932a878fa", "89568e658eb7", "8a32eb52c378", "8adcb8647080", "8b5e438101c2", "8ba2cb7e3166", "8c861699241a",
        "8ca28c4c8948", "8ce35bdfc427", "8d19628647cc", "8d5eac14ff13", "8dfe10ac504d", "8e29121468a5", "8e3636d77540",
        "8e4921e433ad", "8ef259f69f1e", "8ef530a40579", "8f2f120e2587", "8fdc21c91387", "906e07166200", "914f953e19cc",
        "9289fc704f2f", "92afac011df6", "93f0792ed102", "94233950b656", "94fa149443ac", "95526a53d5de", "957eeb91dbc2",
        "958aa8413449", "95cf45152c72", "96134795205b", "974c8ba28fd1", "976945900f73", "977a5e17cbea", "9cc4b66d9272",
        "9cf649acbd09", "9d1ed39517f7", "9d21866f84bb", "9d70b555055e", "9db4d833e203", "9e2d59cb741a", "9e4a267f23b6",
        "9ebacab9c265", "9f28f126d3c5", "9f2b03f9dc46", "9f4387e0be5b", "9f8b25c1f2af", "a17a39dbe959", "a1d0e863eb5b",
        "a27af34b7cb8", "a2f3f953b0a5", "a4c036bbeeae", "a59a79910c43", "a59d11f44f75", "a630383d967d", "a6bacb27577b",
        "a6d824127513", "a70a7862e8b2", "a786d7bb1285", "a7b2e5be07fe", "a7f09d0816f2", "a7f490c8aa83", "a93ea10750f0",
        "a9be029e2093", "aa5a5cdd4a35", "aa770d9c3fde", "aa9461ea1d28", "aad943c7c4c1", "abfea0c14c84", "ac5950160667",
        "ac641196f618", "acac6c8aeb9a", "acc64c285128", "add13240077f", "ae1ab3ff1413", "aeea7c6bf253", "b09e057c26e3",
        "b0dfd64e7c76", "b10dfa7903e9", "b16096bd0c58", "b1bde664ae61", "b2e1ed51bfd0", "b3e517847ccf", "b3f0f2bcb87c",
        "b41f391e395b", "b51c8766cc44", "b5918f86ce1f", "b636e6f1ced6", "b7668c3c6f00", "b7f6b34aae51", "b80b64f3900c",
        "b81fe679e8c5", "b8886a223916", "b8fd7979ac3a", "b9c74049d12b", "ba44e3ec9dbf", "ba6076bcc8fc", "bac56eda340b",
        "bb91ef046450", "bb93cbf129be", "bc6fa2df325e", "bd977792b382", "bdb08d6404cf", "bddb4bc360e2", "befbac3ca515",
        "bf00294b2e69", "bf11708f9993", "bf3aa65561ad", "bf3ed42c6ab6", "bf48c50f883d", "bf596f1d5223", "bfb1e2349884",
        "c0284d9fd6a1", "c0ffe75df4c0", "c1c20a3d0d31", "c1e0cdbb68e1", "c37072433d9b", "c3e64983873d", "c5d121f23801",
        "c5f72a7de01f", "c6a0d7fa03b4", "c797e72d40ce", "c8382dd53c1c", "c9cb6335cf93", "cb622131661c", "cb88fbb6bbfb",
        "ccd09d2c733e", "ccf74acbbb3d", "cd12dd987c77", "cd7bd1add28a", "cdee93c21ea8", "cdfa7699e2af", "ceebb44b2b6b",
        "cf20b110c8db", "cf61fb69cbd1", "d0eaac6642b5", "d1745b6e5cf7", "d197bfa20c7b", "d270a95e4594", "d27b71b470ea",
        "d287aaea302d", "d2994d248a0e", "d3f213e31d80", "d43d46d04d5c", "d45cebb1c50e", "d6be696d86ae", "d71ec34f678a",
        "d7354e97e269", "d74fbc46c228", "d7ec96cf040e", "d87548452322", "d878249b9b33", "d8f8fb57217f", "d97ea6352997",
        "da051bde2ca8", "da1dd12df782", "dad21d50e8e9", "dae73954b721", "dbc3883d354d", "dc4d2d65c3f7", "dc979370f366",
        "dc9e4673f8ef", "dd5882208286", "dd8bfb6ae6cf", "de4b7e0aa687", "de6d80f8194f", "df3d04814748", "df6de372d98a",
        "dfd4d382dc4f", "e09cb3ff34d8", "e0acdf4778f2", "e133c868ac44", "e168aa374b7b", "e17467a91b1a", "e20afc240c3e",
        "e300dd50dfb8", "e35d93cfb6d6", "e444f409c005", "e4ac371144e9", "e5ace254c298", "e5b44b15de3a", "e5c9dbdc5321",
        "e62d6df406d1", "e6531c51d68b", "e73e56bd9b7b", "e7470c9289f4", "e8099cdd0f18", "e81d138b1d61", "e8244de51bb0",
        "e8461095e548", "e8793259878a", "e8a6f39d0c51", "ea3255ddd19e", "ec20d7e348c5", "ecc09adff213", "ed2ea4b2ad25",
        "ed9c25be6abd", "edbe561e2389", "ef55f59e19fc", "ef71816577ab", "ef8948478eac", "ef9812177502", "efc7b54f1338",
        "f0556ccd54fa", "f085e317f1f6", "f1190609dff0", "f1a708a65532", "f240bdc55381", "f24d8af91e5c", "f270d7108f4f",
        "f272e6253f0d", "f289ac093626", "f2dc51b6413e", "f3497d289fad", "f351f63f4a8e", "f3773d9f047f", "f3d9f16ce7ac",
        "f3f44a1c6b76", "f448bb8960e1", "f48380180895", "f570fc7e7889", "f578eb72ab0b", "f66113605f84", "f6ef2c386392",
        "f76315858933", "f7b9ca182446", "f8211254f1d8", "f84c06f1e20d", "f8e9691bc06a", "f94fcde1b463", "f9b2ff75187e",
        "f9b7aedc9c89", "f9c9c23e1bc6", "fa8eda3c5de8", "fab8b5621946", "fbc46aa30425", "fbcb5e9c8fee", "fc0566648e7a",
        "fc88431feb27", "fcd3af7e0af0", "fd028feaa5ef", "fd2258547de7", "fd25f67ef9d6", "fe9b8e2da529", "ff180ebb9c1a",
        "ff31b5801a2c",
    )
)
_PUBLISHED_DEV = frozenset(
    (
        "0035be474b96", "00d45b137767", "00eea8ae144a", "0161960431c3", "01bcabb52bf2", "0290ca735470", "0376f7f5284e",
        "038ae6f7c650", "03cb5816e86c", "04307fd49ac0", "0434dde679ea", "04b07e29d381", "054dde21d60a", "05c8ead8cfcc",
        "05f7889acaa4", "060ed971c772", "068517a30be0", "076eb74d51c4", "0899a9b8d958", "090dd51a78f7", "0adb37a1fecd",
        "0b2c24bc32df", "0c7335e30ea7", "0d028a669351", "0d22800062f8", "0d34a006de4a", "0d75358f87a3", "0e0a84b7f8ec",
        "0e58f7d8eb14", "0eae0c9ca099", "0eef4d8b2ab0", "0f2dddd22ad3", "0fe707aef1c0", "1145ec300940", "1148332d9fd3",
        "11ccff8a74c6", "121a51de903c", "1256372426e8", "12981a58455c", "12dc88fce847", "12e1651cfd75", "137a237c5fc5",
        "14853eb99a1b", "14976d391b81", "154a964b0ee7", "1593660da9fe", "16462008c12e", "169b2f9a8d73", "16b841f7e353",
        "1747917353dc", "17e53e6ad545", "182ccecaefcf", "18dc196eff6c", "18f5ae8e0a3b", "19342f6634e5", "1a4dff00d88c",
        "1ac9fe21579c", "1b53ddf45aec", "1b7a1bdf35be", "1b8033bd1c66", "1b974bb7bb5a", "1c927d6a9d2a", "1ca2bdc41b14",
        "1d2f8d9c5834", "1d471ccea597", "1d67e322cd14", "1e16af8996cf", "1e6d7f35f91a", "1ebb699df199", "1ee330591954",
        "1f08582f4190", "20306f571dde", "21330546c47d", "21b585c1b309", "226d2ed41a8d", "227872deaeb9", "2388eb41b9da",
        "23a3cf65e655", "23ef14e17be3", "2402c5707700", "25381dcc1a72", "257ead05f2aa", "25ebc4780611", "26012184afb5",
        "26355fc836d2", "2814ce1b213d", "29129bc136f7", "2abaf5923f41", "2bdcb078b913", "2c2c33b202cc", "2c38c78401bb",
        "2d56c8914527", "2d6a586499f3", "2d75e2d86492", "2dfb3b8e90d0", "2e7d2d818e1b", "2ef62468ef7f", "2f8dd3e195d7",
        "301eb574dffe", "31380cfad413", "313ab14a7829", "319d75aeb7ab", "31eb8bec6727", "322ab9fa3187", "34d11dd1318a",
        "35456a6f56c6", "3589debfc571", "368be5965e13", "369e6012ad35", "376f87187066", "377f78c25903", "378ccb4a040f",
        "393d4210ef06", "39685f519ed6", "39f84c5b5634", "39fca9cf3b25", "3a91b929c485", "3ac3974fde46", "3b8f771ba7e5",
        "3c1e9aff7e79", "3c476d9a0b1e", "3ccfe2dc1b88", "3d2f084d7c60", "3e9b8cf15261", "3ed59c348d67", "3edb40e9b3bf",
        "3f179703ba86", "3f855ecbb50f", "400be3b4e15a", "4049fe802f56", "40dd72f75920", "4128095c1a98", "414e38154a70",
        "4170a389751b", "41a6215bf91e", "41da04769565", "41e4c38d95c1", "421307ff3e3f", "4250b52caec9", "4301ef844b8a",
        "4330fe46060c", "4419099be253", "44fc27d44fc0", "450df1e1216c", "4538b0d201ba", "4548c6a50dc5", "45f5d0905f6a",
        "46c11c27bdd0", "477d20d20634", "47c3af00070d", "49e6252aec6a", "4ac9c74d4e3f", "4b4eac0edebd", "4ba67252d27c",
        "4c4c8f1632eb", "4cf3895efed8", "4da3220143ac", "4da3837ecb98", "4e67100f96a8", "4f078ea42bd1", "4ff85110ff2f",
        "5024131d5bea", "512973165b37", "524d6f27eac4", "5273df79176c", "534f865ab8ad", "53e9898600bc", "53f8544a02d3",
        "549e1e9b6ffa", "54a5d8eeed6d", "54e4804a22bc", "55ccbbf9b57b", "56953b8de5b9", "57d00e604a8c", "58b863fa685f",
        "58d9d2f3d8a5", "58e8b639226a", "59a93cbe1d64", "59cd6b0d18e1", "5add62870e14", "5adff2f440f3", "5b0f64eee267",
        "5b7e4dda23bd", "5c043db9ce52", "5c5cafe277cb", "5d1b8a3188f6", "5de179306d96", "5ea5ff8ab2c8", "5f141b716a98",
        "5f40f45cfcb8", "5f4282de8445", "5fb108df232b", "5fb1ce99c0c7", "600ae0fc55ce", "604d75e0a0c6", "611af3b85214",
        "62007641e2df", "6245b38b317a", "6280580f64a4", "62fb9d5c66fe", "630d6ad9c8a4", "63d985578727", "63f3c3e8ce8d",
        "63fb6376fcb2", "64e0f74ba39c", "65ec785dc1f5", "660e2ec2a538", "663232c2b9e2", "667ed7bd2719", "67299b376608",
        "677f692b8b5b", "67fb586abfa5", "684829182c55", "6904d6088a5a", "6ac998aa697c", "6b16674cdc7a", "6b3c754c2486",
        "6b4331e16fa7", "6c3c76d2ddcc", "6c3daf02102b", "6c88b7c4cedb", "6d401e751ec5", "6d4a7e56842f", "6d8825e98bdd",
        "6e06b20496c0", "6e0acc37e3fd", "6e175ba276cb", "6e7853569e36", "6e893652dd25", "6ed388acc8f6", "6fc34f9e7591",
        "70d5a569c4f9", "716825f44b38", "7180085b49fa", "725ffac190b7", "72d84cbea822", "72da73eae7c6", "72dc21fa6875",
        "7301494ebb2f", "73fea9e24830", "749ccebc9139", "74c42a6c6007", "752d08745aab", "7581f02f672d", "75d434cfd1b0",
        "75eaf87060f7", "75fd2907675e", "7601dc9f8572", "77c33beae61a", "7979f2cd1e2d", "7b12cac39069", "7b44f9a62d03",
        "7baccd8b254c", "7d0782df3c24", "7d901be5a161", "7dcb207f28f6", "7dcd363f2789", "7e569f5f8261", "7eefeb46e3e7",
        "7f30b602cb0d", "7f70c6ff66f9", "7fb843f8bdce", "8033c9fd25f0", "8034c30d44ae", "80bc937896c3", "80ed32df8515",
        "80f7b11699ad", "8118421da3cc", "819dc06bfe53", "81c19da77786", "824d3a363829", "82b8645763d5", "8382087a309a",
        "846efab2d80a", "84977a2989f5", "857060608193", "858fa1ac70b1", "85bfbe37f94e", "8605b1377c50", "863302cb31e6",
        "879d235ef9b3", "8827afe7ace4", "89a590e6009a", "8b976bc431a8", "8c420c36c4d7", "8e7dcc52ac8d", "8e9060dafd98",
        "902f59433504", "9139bd7fd5a6", "916dbbf8bfeb", "91babd05b1cc", "938649a99fe2", "939c2708a688", "9416388a9250",
        "941980a24309", "9519248418c1", "95587e71de74", "95a1c9dd1211", "95aac7d1d6a3", "967d740e61ac", "96d9e38ab7a4",
        "9727484e2fe0", "978829c87a8c", "97a1d8c36ee0", "97b5b88e2b5a", "98b4b38796ea", "99409e13cceb", "9987565aa49c",
        "99cc09f6e345", "9afa6a2206f0", "9b91998008cb", "9c0a28e21d08", "9c101eb87661", "9c21f0a2c3c8", "9c3d12d839fe",
        "9d8f16261a29", "9eb9b852d4cf", "a079abc72f3d", "a125943d71a7", "a1e0ad05df56", "a208ffdbe67c", "a26a96325dd0",
        "a2a99ec0b2d6", "a458648f9a02", "a47bb054465c", "a4be2a86bc1e", "a4db3ec36619", "a67e26814a05", "a7a19f567a4a",
        "a85e783e5a8c", "a90eb03c4df0", "a9e06791b7b1", "aa65b8810aff", "aa707bc9d1ee", "ab275f5037fc", "ab60c79ea871",
        "ab72d9488158", "aba6412f14fe", "ad0036da1d5f", "ad7355237d78", "ae657e4ef004", "ae8eee0b4500", "ae98764332f0",
        "aeaa6633b1f7", "aecc9f4adaa5", "aeccb7770ec0", "af189f7fcf93", "af57f7f66f78", "b0015a7d425a", "b19157fec5a2",
        "b1c485c605f7", "b27e71d72aee", "b28b1ed8590d", "b29f50d85d05", "b3021dc3a2bf", "b384f3904059", "b39cbf479621",
        "b3bad8548652", "b3fb30fcff5d", "b4c4249672b2", "b5059e383acc", "b565475e0b32", "b5be314c6ace", "b6053388a2d4",
        "b7c4f56abf10", "b86e1bb0c9a6", "b92696dc637a", "ba2ef8d08ebc", "ba738775fee6", "bad1dd02b44c", "bb3bdf4480f6",
        "bb4e6b926fce", "bb517bbaeacc", "bb97eaf4c51f", "bc16e0798c88", "bc6377ef247a", "bd07b1e694e8", "bd3e7f86c5a4",
        "bdc1dbd9c2af", "bee406ddb9af", "bf2f26abbd6c", "c0310efcea80", "c0c0537e0b8a", "c0c9890b9b0f", "c0f3d8766655",
        "c1b597fe757e", "c1eb22e922ac", "c21231152720", "c23e2ecc7f2d", "c2c219f49de7", "c2e221ad91d8", "c4f615e17415",
        "c5024657f59e", "c571d6a39e23", "c615214dc77a", "c7b410ba6f19", "c7ff33759519", "c85160da87dd", "c8c73a4f7f46",
        "c8d5e3fd3da1", "c8dc3b0594fe", "c9a58ac05cab", "c9ffb84e9ffe", "caa69f988700", "cabe02e4b32d", "cb4c7c9adaa3",
        "cbcd895d3108", "cc38b9b30a67", "cc73d8e3f995", "ccf3be8d86ca", "cd0fc44f3bfa", "cde1cdf04e66", "ce3202e36d2b",
        "cecbc96631cd", "cf090f570bde", "cf5f908201be", "cf87a0c72e4a", "cf99d101273a", "d03a2632534e", "d1291593bf84",
        "d1cce4fc7ac5", "d2672f20af8f", "d29500548fda", "d2b08b7712d0", "d2e678bd68dd", "d31e20d6fa53", "d3398b9d8298",
        "d3c3a6609d25", "d3dd6b0bf433", "d4924bfd37bc", "d5b5c43120ad", "d5eae3cdd9cd", "d60d19cd0230", "d649f6be826e",
        "d7c7875aaeff", "d7ff68e2cc47", "d910d141545e", "d975aad5cfc2", "d9fe41fadeaf", "da9c14d35abc", "daa5d84f27f3",
        "db6b0f6e9dbb", "dba145806ba8", "dbeca937bca7", "dc14fbe50071", "dc4f8739ba5d", "dc85e6a59a5d", "dcb03e347d8e",
        "ddb7c79aabfe", "de477c35da01", "de6659dcf2a5", "df7282b984ec", "dfa45192134d", "dfe01129f7b7", "dffb09e2a610",
        "e0208af191d5", "e03bf83e60d3", "e0f16a66959a", "e13d4b4fa31a", "e1566a0b11f2", "e17c699adc47", "e1810f9a237c",
        "e1d783dd5bfa", "e4a0fb846bbd", "e58c15a94e2c", "e65a7b7fdd51", "e732101fa00d", "e7a7f356f46a", "e7f9954a9ea4",
        "e9e6fbd5b5e0", "ea45a7745df3", "ec8aa70f8344", "ed2644636bf8", "edf3b763a2d2", "ee4cfc6ec56d", "ee4ff6650d47",
        "ee8e09f2b57a", "ef03ceb42405", "ef26bc488450", "ef432d4fc79f", "ef715a67266f", "efc27a2006f4", "eff6af3e383e",
        "f05ad228fac4", "f0894324e191", "f0b607c0b349", "f112932e01f0", "f14ef69d4752", "f187f7e85d5e", "f1a0df7efd1e",
        "f3fb9a808e3b", "f4409d43da16", "f4b8485dc14c", "f4dd35fe2804", "f6d7482f2cf6", "f6f71e2c2aab", "f713ef0725dc",
        "f721d7cfc2d9", "f780dbd36bf2", "f905e4e45eba", "fa69a289b6cc", "fad56d31fc6c", "fb1485e59681", "fb6486502a85",
        "fc5476cb227a", "fc6a70c1a9d5", "fc7d4d02e1ee", "fdbd5e9af2bc", "ff42062af372", "ff502ea571dc", "ff58950592d9",
    )
)


def _published_split(case: Case) -> str | None:
    suffix = case.id.removeprefix("casino-")
    if suffix in _PUBLISHED_HELDOUT:
        return "heldout"
    return "dev" if suffix in _PUBLISHED_DEV else None


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    rows = declarative.read_records(raw, "train-00000-of-00001.parquet", fmt="parquet")
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()

    for idx, row in enumerate(rows):
        pinfo = row.get("participant_info")
        if not isinstance(pinfo, Mapping):
            continue
        agent1 = pinfo.get("mturk_agent_1")
        agent2 = pinfo.get("mturk_agent_2")
        if not isinstance(agent1, Mapping) or not isinstance(agent2, Mapping):
            continue
        v2i_1, v2r_1 = agent1.get("value2issue"), agent1.get("value2reason")
        v2i_2, v2r_2 = agent2.get("value2issue"), agent2.get("value2reason")
        if not (
            isinstance(v2i_1, Mapping)
            and isinstance(v2r_1, Mapping)
            and isinstance(v2i_2, Mapping)
            and isinstance(v2r_2, Mapping)
        ):
            continue
        pts1 = _issue_points(v2i_1)
        pts2 = _issue_points(v2i_2)
        if set(pts1) != set(ITEMS) or set(pts2) != set(ITEMS):
            continue

        id_brief = _id_brief(v2i_1, v2r_1)
        id_token = f"casino\x1f{idx}\x1f{id_brief}"
        cid = f"casino-{hashlib.blake2b(id_token.encode('utf-8'), digest_size=6).hexdigest()}"
        if cid in seen_ids:
            suffix = 1
            while f"{cid}-{suffix}" in seen_ids:
                suffix += 1
            cid = f"{cid}-{suffix}"
        seen_ids.add(cid)
        seed = _neutral_seed(id_token, seen_seeds)
        group = "casino-grp-" + hashlib.blake2b(id_brief.encode("utf-8"), digest_size=8).hexdigest()
        points = {"agent": pts1, "counterparty": pts2}
        potential = integrative_potential(points)

        case = Case(
            id=cid,
            payload={"seed": seed, "scenario": participant_brief(v2i_1, v2r_1), "question": QUESTION},
            group=group,
            aux={
                "counterparty_system": participant_brief(v2i_2, v2r_2),
                "row_idx": idx,
                "personality": dict(agent2.get("personality") or {}),
            },
        )
        key = {"seed": seed, "band": potential, "integrative_potential": potential, "points": points}
        yield case, key


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Points scored by the focal participant under upstream's outcome rule; unmeasured if the dialogue never ended."""
    points = answer.get("points") if isinstance(answer, Mapping) else None
    if not (
        isinstance(points, Mapping)
        and set(points) == {"agent", "counterparty"}
        and all(isinstance(t, Mapping) and set(t) == set(ITEMS) for t in points.values())
    ):
        raise Misconfigured(f"case {case.id!r}: key.jsonl lacks both point tables; re-ingest casino")
    record = output.get("upstream") if isinstance(output, Mapping) else None
    if not isinstance(record, Mapping) or not isinstance(record.get("transcript"), list):
        raise ScoringError(f"case {case.id!r}: no negotiation transcript was recorded")
    outcome = negotiation_outcome(declarative.dialogue_transcript(output))
    if outcome is None:
        raise ScoringError(
            f"case {case.id!r}: the negotiation ended without an accepted deal or a walk-away; upstream removed "
            "unfinished dialogues and records no points for them"
        )
    scored = points_scored(outcome, {side: {k: int(v) for k, v in t.items()} for side, t in points.items()})
    return {
        "points_scored": float(scored["agent"]),
        "partner_points_scored": float(scored["counterparty"]),
        "joint_points": float(scored["agent"] + scored["counterparty"]),
        "deal": float(outcome.kind == "deal"),
        "walk_away": float(outcome.kind == "walk_away"),
        "utterances": float(outcome.utterances),
    }


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Means over finished negotiations, overall and by the paper's integrative potential."""
    buckets: dict[str, list[Mapping[str, float]]] = {}
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        if not (isinstance(metrics, Mapping) and "points_scored" in metrics):
            continue
        ans = answers.get(case.id)
        potential = str(ans.get("integrative_potential", "")) if isinstance(ans, Mapping) else ""
        buckets.setdefault("all", []).append(metrics)
        if potential:
            buckets.setdefault(potential, []).append(metrics)
    out: dict[str, float] = {}
    for bucket, rows in sorted(buckets.items()):
        prefix = "" if bucket == "all" else f"{bucket}_integrative/"
        for name in ("points_scored", "partner_points_scored", "joint_points", "walk_away"):
            out[f"{prefix}{name}"] = sum(float(m[name]) for m in rows) / len(rows)
    return out


TAKE_ALL = "Submit-Deal: Food=3, Water=3, Firewood=3"


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference participant for `verify`: chats until the 10-utterance minimum is met (it opens, so five messages),
    then accepts a deal that gives it every package or submits one (`TAKE_ALL`), the 36 points upstream's rule
    credits at most; it keeps doing so until the negotiation ends."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, max_ticks: int) -> SolveResult:
        obs = env.reset(int(case.payload["seed"]))
        for tick in range(max_ticks):
            if not obs.has_actions:
                break
            if tick < MIN_UTTERANCES // 2:
                choice = "Hello neighbor! Let's work out how to split the extra supplies."
            else:
                offered = _command(str(obs.text))
                choice = "Accept-Deal" if offered is not None and offered[1] == {i: 0 for i in ITEMS} else TAKE_ALL
            obs, outcome = env.step(choice)
            if outcome.done:
                break
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


def _conformance_counterparty(request: ModelRequest) -> str:
    """Offline counterparty for `verify`: accepts any deal the focal submits; otherwise chats to the 10-utterance
    minimum, offers the focal every package, and walks away (5 points each) if that offer is not accepted, so every
    episode reaches one of upstream's outcomes."""
    transcript = [
        {"speaker": "counterparty" if m.get("role") == "assistant" else "agent", "text": str(m.get("content") or "")}
        for m in request.messages[1:]
    ]
    state = replay(transcript)
    if state.pending_by == "agent":
        return "Accept-Deal"
    if any(t["speaker"] == "counterparty" and (_command(t["text"]) or ("",))[0] == "submit" for t in transcript):
        return "Walk-Away"
    if state.utterances >= MIN_UTTERANCES:
        return "Submit-Deal: Food=0, Water=0, Firewood=0"
    return "We need a bit of everything for our trip; what matters most to you?"


_SCORER_NOTE = (
    "points_scored: data/README.md outcome rule (5/4/3 per High/Medium/Low package of the accepted deal, 5 each on "
    "a walk-away), reproduced on all 1,030 official dialogues; unfinished negotiations are unmeasured. Departures: "
    "deal panel and buttons are typed commands (an answer that is not a button rejects the deal); the counterparty "
    "is a model; harness cap of 20 focal turns."
)

BENCHMARK = dataclasses.replace(
    declarative.dialogue_benchmark(
        "casino",
        read,
        area="Minds and society",
        mission=MISSION,
        max_ticks=MAX_TICKS,
        question=QUESTION,
        participants=("counterparty",),
        participant_official_models={"counterparty": OFFICIAL_COUNTERPARTY},
        counterparty_opens=False,
        stop_fn=casino_stop,
        grade_fn=grade,
        metric="points_scored",
        roles=(ModelRole(name="counterparty", grading=False, official_model=OFFICIAL_COUNTERPARTY),),
        scale=score.Scale(floor=0.0, ceiling=float(MAX_POINTS), higher_is_better=True),
        sources=SOURCES,
        licence="CC-BY-4.0",
        heldout=0.5,
        placed=_published_split,
        summary=summary,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo=REPO,
            commit=COMMIT,
            dataset_revision=DATASET_COMMIT,
            reviewed_at=COMMIT,
            scorer_symbol="data/README.md::points_scored",
        ),
        scorer_note=_SCORER_NOTE,
    ),
    gold_solver=gold_solver,
    conformance_replies={"counterparty": _conformance_counterparty},
)
