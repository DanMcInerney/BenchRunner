"""Two-player cooperative Hanabi via OpenSpiel with strict partial observability.

Upstream: google-deepmind/open_spiel v2.0.2 (`d7c4fc2`, Apache-2.0), which wraps the Hanabi
Learning Environment (google-deepmind/hanabi-learning-environment `54e7959`, Apache-2.0; Bard
et al. 2020, *The Hanabi Challenge*). The game is OpenSpiel's `hanabi` with `players=2` and
every other parameter at its default (5 colours x 5 ranks, hand size 5, 8 information tokens,
3 life tokens): the standard full game.

The score is upstream's own: `OpenSpielHanabiState::Returns()` (`open_spiel/games/hanabi/hanabi.cc`)
returns HLE `HanabiState::Score()` (`hanabi_lib/hanabi_state.cc`), the sum of the fireworks, or 0
once the last life token is lost ("bombing out"). `metrics()["hle_score"]` is that value and
`metrics()["score"]` is it divided by 25; `metrics()["fireworks"]` is the fireworks sum before
the bomb-out rule.

The focal agent controls Seat 0 only; Seat 1 is a deterministic, strictly partial-observability
rule-based partner that never inspects Seat 0's hand outside legal Hanabi observations or leaks
hidden cards outside legal hint actions. Deals are drawn from OpenSpiel's chance outcomes with a
NumPy generator seeded by the case seed.
"""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..types import Choice, Misconfigured, Observation, Outcome

COLORS = ("R", "Y", "G", "W", "B")
COLOR_NAMES = {"R": "red", "Y": "yellow", "G": "green", "W": "white", "B": "blue"}
RANKS = (1, 2, 3, 4, 5)
RANK_COUNTS = {1: 3, 2: 2, 3: 2, 4: 2, 5: 1}
MAX_INFO_TOKENS = 8
MAX_LIFE_TOKENS = 3
MAX_SCORE = 25

_PLAY_RE = re.compile(r"^\(Play (\d+)\)$")
_DISCARD_RE = re.compile(r"^\(Discard (\d+)\)$")
_REVEAL_COLOR_RE = re.compile(r"^\(Reveal player \+\d+ color ([RYGWB])\)$")
_REVEAL_RANK_RE = re.compile(r"^\(Reveal player \+\d+ rank ([1-5])\)$")


def check_ready() -> None:
    """Verify the optional `open-spiel` dependency (`pyspiel`) is installed."""
    if importlib.util.find_spec("pyspiel") is None:
        raise Misconfigured("hanabi requires optional extra 'games' (install with: uv sync --extra games)")


@dataclass(frozen=True)
class _CardKnowledge:
    """One slot parsed strictly from `state.observation_string(player)`."""

    card: str  # "XX" for own hand; e.g. "B1" for partner hand
    known: str  # e.g. "XX", "RX", "X1", "B1"
    known_color: str | None
    known_rank: int | None
    plausible_colors: str
    plausible_ranks: str


@dataclass(frozen=True)
class _ParsedObs:
    """Structured view parsed solely from `state.observation_string(player)`."""

    life_tokens: int
    info_tokens: int
    fireworks: dict[str, int]
    own_hand: tuple[_CardKnowledge, ...]
    partner_hand: tuple[_CardKnowledge, ...]
    deck_size: int
    discards: tuple[str, ...]


def _parse_card_line(line: str) -> _CardKnowledge:
    card_part, info_part = line.split("||", 1)
    card = card_part.strip()
    known_str, plausible_str = info_part.strip().split("|", 1)
    known = known_str.strip()
    known_color = known[0] if len(known) >= 1 and known[0] in COLORS else None
    known_rank = int(known[1]) if len(known) >= 2 and known[1] in "12345" else None
    plausible_colors = "".join(ch for ch in plausible_str if ch in COLORS)
    plausible_ranks = "".join(ch for ch in plausible_str if ch in "12345")
    return _CardKnowledge(
        card=card,
        known=known,
        known_color=known_color,
        known_rank=known_rank,
        plausible_colors=plausible_colors,
        plausible_ranks=plausible_ranks,
    )


def _parse_observation_string(obs_str: str) -> _ParsedObs:
    """Parse OpenSpiel's `state.observation_string(player)` without touching full state."""
    life_tokens = 0
    info_tokens = 0
    fireworks: dict[str, int] = {c: 0 for c in COLORS}
    own_hand: list[_CardKnowledge] = []
    partner_hand: list[_CardKnowledge] = []
    deck_size = 0
    discards: tuple[str, ...] = ()

    section = "header"
    for raw in obs_str.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Life tokens:"):
            life_tokens = int(line.split(":", 1)[1].strip())
        elif line.startswith("Info tokens:"):
            info_tokens = int(line.split(":", 1)[1].strip())
        elif line.startswith("Fireworks:"):
            for tok in line.split(":", 1)[1].split():
                if len(tok) == 2 and tok[0] in COLORS and tok[1].isdigit():
                    fireworks[tok[0]] = int(tok[1])
        elif line == "Hands:":
            section = "own"
        elif line == "-----":
            section = "partner"
        elif line == "Cur player":
            continue
        elif line.startswith("Deck size:"):
            deck_size = int(line.split(":", 1)[1].strip())
            section = "footer"
        elif line.startswith("Discards:"):
            rest = line.split(":", 1)[1].strip()
            discards = tuple(rest.split()) if rest else ()
            section = "footer"
        elif "||" in line:
            parsed = _parse_card_line(line)
            if section == "own":
                own_hand.append(parsed)
            elif section == "partner":
                partner_hand.append(parsed)

    return _ParsedObs(
        life_tokens=life_tokens,
        info_tokens=info_tokens,
        fireworks=fireworks,
        own_hand=tuple(own_hand),
        partner_hand=tuple(partner_hand),
        deck_size=deck_size,
        discards=discards,
    )


def _max_achievable_rank(color: str, fireworks: dict[str, int], discards: tuple[str, ...]) -> int:
    """Highest rank still achievable for `color` given public fireworks and discards."""
    cur = fireworks[color]
    discard_counts: dict[int, int] = {}
    for card in discards:
        if len(card) == 2 and card[0] == color and card[1].isdigit():
            r = int(card[1])
            discard_counts[r] = discard_counts.get(r, 0) + 1
    for r in range(cur + 1, 6):
        if discard_counts.get(r, 0) >= RANK_COUNTS[r]:
            return r - 1
    return 5


def _is_guaranteed_playable(plausible_colors: str, plausible_ranks: str, fireworks: dict[str, int]) -> bool:
    """True iff every plausible `(color, rank)` combination is currently playable on fireworks."""
    if not plausible_colors or not plausible_ranks:
        return False
    return all(fireworks[c] + 1 == int(r) for c in plausible_colors for r in plausible_ranks)


def _is_guaranteed_dead(
    plausible_colors: str,
    plausible_ranks: str,
    fireworks: dict[str, int],
    discards: tuple[str, ...],
) -> bool:
    """True iff every plausible `(color, rank)` is already played or permanently blocked."""
    if not plausible_colors or not plausible_ranks:
        return False
    max_ach = {c: _max_achievable_rank(c, fireworks, discards) for c in plausible_colors}
    return all(int(r) <= fireworks[c] or int(r) > max_ach[c] for c in plausible_colors for r in plausible_ranks)


def _action_to_id(action_str: str) -> str:
    if m := _PLAY_RE.match(action_str):
        return f"play_{m.group(1)}"
    if m := _DISCARD_RE.match(action_str):
        return f"discard_{m.group(1)}"
    if m := _REVEAL_COLOR_RE.match(action_str):
        return f"hint_color_{m.group(1)}"
    if m := _REVEAL_RANK_RE.match(action_str):
        return f"hint_rank_{m.group(1)}"
    return re.sub(r"[^a-z0-9]+", "_", action_str.lower()).strip("_")


def _action_to_text(action_str: str, partner_hand: tuple[_CardKnowledge, ...]) -> str:
    if m := _PLAY_RE.match(action_str):
        return f"Play card from your own hand slot {m.group(1)}"
    if m := _DISCARD_RE.match(action_str):
        return f"Discard card from your own hand slot {m.group(1)} (+1 info token)"
    if m := _REVEAL_COLOR_RE.match(action_str):
        color = m.group(1)
        slots = [i for i, c in enumerate(partner_hand) if len(c.card) == 2 and c.card[0] == color]
        return f"Hint partner color {color} ({COLOR_NAMES[color]}); matches partner slot(s) {slots}"
    if m := _REVEAL_RANK_RE.match(action_str):
        rank = int(m.group(1))
        slots = [i for i, c in enumerate(partner_hand) if len(c.card) == 2 and int(c.card[1]) == rank]
        return f"Hint partner rank {rank}; matches partner slot(s) {slots}"
    return action_str


def _resolve_chance(state: Any, rng: np.random.Generator) -> None:
    """Resolve OpenSpiel chance nodes deterministically with `rng`."""
    while state.is_chance_node():
        outcomes = state.chance_outcomes()
        actions = [int(a) for a, _ in outcomes]
        probs = np.asarray([float(p) for _, p in outcomes], dtype=np.float64)
        probs /= probs.sum()
        chosen = int(rng.choice(actions, p=probs))
        state.apply_action(chosen)


def _partner_action(state: Any) -> int:
    """Deterministic partial-observability Seat 1 partner reading ONLY `observation_string(1)`.

    Rules (lowest slot index tie-break throughout):
    1. Play any own card whose hint-revealed plausibility guarantees playability.
    2. Else if info tokens > 0 and Seat 0 has a playable card not yet guaranteed playable
       (lacking full hint info), hint that card (rank if rank unknown, else color).
    3. Else if info tokens < 8 and Seat 1 has a card known dead/already-played, discard it.
    4. Else if info tokens > 0 and Seat 0 has an unhinted card, hint Seat 0's lowest-index
       unhinted card (rank if legal, else color).
    5. Else if info tokens < 8, discard Seat 1's oldest/lowest-slot unhinted card
       (or lowest-index legal discard).
    6. Else pick first legal action deterministically.
    """
    obs = _parse_observation_string(state.observation_string(1))
    legal = list(state.legal_actions(1))
    id_to_action: dict[str, int] = {_action_to_id(state.action_to_string(1, a)): a for a in legal}

    # 1. Play any Seat 1 card guaranteed playable by hint knowledge (lowest slot tie-break).
    for slot, card in enumerate(obs.own_hand):
        cid = f"play_{slot}"
        if cid in id_to_action and _is_guaranteed_playable(card.plausible_colors, card.plausible_ranks, obs.fireworks):
            return id_to_action[cid]

    # 2. If info > 0 and Seat 0 has a playable card lacking full hint info, hint it.
    if obs.info_tokens > 0:
        for card in obs.partner_hand:
            if len(card.card) != 2:
                continue
            color, rank = card.card[0], int(card.card[1])
            if obs.fireworks[color] + 1 != rank:
                continue
            if _is_guaranteed_playable(card.plausible_colors, card.plausible_ranks, obs.fireworks):
                continue
            if card.known_rank is None and f"hint_rank_{rank}" in id_to_action:
                return id_to_action[f"hint_rank_{rank}"]
            if card.known_color is None and f"hint_color_{color}" in id_to_action:
                return id_to_action[f"hint_color_{color}"]

    # 3. If info < 8 and Seat 1 has a known dead/already-played card, discard it.
    if obs.info_tokens < MAX_INFO_TOKENS:
        for slot, card in enumerate(obs.own_hand):
            cid = f"discard_{slot}"
            if cid in id_to_action and _is_guaranteed_dead(card.plausible_colors, card.plausible_ranks, obs.fireworks, obs.discards):
                return id_to_action[cid]

    # 4. If info > 0 and Seat 0 has an unhinted card, hint Seat 0's lowest-index unhinted card.
    if obs.info_tokens > 0:
        for card in obs.partner_hand:
            if len(card.card) != 2:
                continue
            if card.known_color is None and card.known_rank is None:
                color, rank = card.card[0], int(card.card[1])
                if f"hint_rank_{rank}" in id_to_action:
                    return id_to_action[f"hint_rank_{rank}"]
                if f"hint_color_{color}" in id_to_action:
                    return id_to_action[f"hint_color_{color}"]

    # 5. If info < 8, discard Seat 1's oldest/lowest-slot unhinted card (or lowest-index legal discard).
    if obs.info_tokens < MAX_INFO_TOKENS:
        for slot, card in enumerate(obs.own_hand):
            cid = f"discard_{slot}"
            if cid in id_to_action and card.known_color is None and card.known_rank is None:
                return id_to_action[cid]
        for slot in range(len(obs.own_hand)):
            cid = f"discard_{slot}"
            if cid in id_to_action:
                return id_to_action[cid]

    # 6. Deterministic fallback: first legal hint if available (avoids blind bomb at 8 info), else first legal action.
    for aid in sorted(id_to_action):
        if aid.startswith("hint_"):
            return id_to_action[aid]
    return legal[0]


def _describe_partner_action(action_id: str) -> str:
    if action_id.startswith("play_"):
        return f"Partner played slot {action_id.split('_', 1)[1]}"
    if action_id.startswith("discard_"):
        return f"Partner discarded slot {action_id.split('_', 1)[1]}"
    if action_id.startswith("hint_color_"):
        c = action_id.rsplit("_", 1)[1]
        return f"Partner hinted you color {c} ({COLOR_NAMES.get(c, c)})"
    if action_id.startswith("hint_rank_"):
        r = action_id.rsplit("_", 1)[1]
        return f"Partner hinted you rank {r}"
    return action_id


class Hanabi:
    """Two-player cooperative Hanabi environment (focal agent = Seat 0, strict partial observability)."""

    name = "hanabi"

    def __init__(self) -> None:
        check_ready()
        import pyspiel

        self._game: Any = pyspiel.load_game("hanabi", {"players": 2})
        self._state: Any = None
        self._rng: np.random.Generator = np.random.default_rng(0)
        self._legal_map: dict[str, int] = {}
        self._turn: int = 0
        self._last_partner_action: str = ""
        self._last_partner_summary: str = ""

    def reset(self, seed: int) -> Observation:
        self._rng = np.random.default_rng(int(seed))
        self._state = self._game.new_initial_state()
        self._turn = 0
        self._last_partner_action = ""
        self._last_partner_summary = ""
        _resolve_chance(self._state, self._rng)
        while not self._state.is_terminal() and self._state.current_player() == 1:
            self._apply_partner_turn()
        return self._observe()

    def _apply_partner_turn(self) -> None:
        act = _partner_action(self._state)
        act_str = self._state.action_to_string(1, act)
        act_id = _action_to_id(act_str)
        self._state.apply_action(act)
        _resolve_chance(self._state, self._rng)
        self._last_partner_action = act_id
        self._last_partner_summary = _describe_partner_action(act_id)

    def _score_components(self) -> tuple[float, int, int]:
        """Return `(upstream score, life tokens, info tokens)`; the score is OpenSpiel's `returns()` (HLE `Score()`)."""
        parsed = _parse_observation_string(self._state.observation_string(0))
        score = float(self._state.returns()[0])
        return score, parsed.life_tokens, parsed.info_tokens

    def _fireworks_sum(self) -> int:
        return sum(_parse_observation_string(self._state.observation_string(0)).fireworks.values())

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._state is None:
            raise RuntimeError("Hanabi.step() called before reset()")
        if choice not in self._legal_map:
            raise ValueError(f"unknown choice {choice!r}")

        act = self._legal_map[choice]
        self._state.apply_action(act)
        _resolve_chance(self._state, self._rng)
        self._turn += 1
        self._last_partner_action = ""
        self._last_partner_summary = ""

        while not self._state.is_terminal() and self._state.current_player() == 1:
            self._apply_partner_turn()

        obs = self._observe()
        fw, life, _info = self._score_components()
        progress = fw / float(MAX_SCORE)
        note_parts = [f"you: {choice}"]
        if self._last_partner_summary:
            note_parts.append(self._last_partner_summary)
        note_parts.append(f"score={int(fw)}/{MAX_SCORE}, life={life}/{MAX_LIFE_TOKENS}")
        note = "; ".join(note_parts)

        if self._state.is_terminal():
            # `success` is a perfect game (25), the statistic the Hanabi Challenge reports beside the mean score.
            return obs, Outcome(
                done=True,
                reward=progress,
                success=fw >= MAX_SCORE,
                progress=progress,
                note=note,
            )
        return obs, Outcome(
            done=False,
            success=None,
            reward=None,
            progress=progress,
            note=note,
        )

    def metrics(self) -> dict[str, float]:
        if self._state is None:
            return {
                "hle_score": 0.0,
                "score": 0.0,
                "fireworks": 0.0,
                "life_tokens": 0.0,
                "info_tokens": 0.0,
                "bombed_out": 0.0,
                "perfect": 0.0,
            }
        score, life, info = self._score_components()
        return {
            "hle_score": score,
            "score": score / float(MAX_SCORE),
            "fireworks": float(self._fireworks_sum()),
            "life_tokens": float(life),
            "info_tokens": float(info),
            "bombed_out": float(life == 0),
            "perfect": float(score >= MAX_SCORE),
        }

    def _observe(self) -> Observation:
        # Strictly parse ONLY Seat 0's partial observation — Seat 0's hidden cards are never read.
        parsed = _parse_observation_string(self._state.observation_string(0))
        fw = float(self._state.returns()[0])
        fw_str = " ".join(f"{c}{parsed.fireworks[c]}" for c in COLORS)

        self._legal_map = {}
        menu_items: list[Choice] = []
        if not self._state.is_terminal() and self._state.current_player() == 0:
            for a in self._state.legal_actions(0):
                astr = self._state.action_to_string(0, a)
                cid = _action_to_id(astr)
                self._legal_map[cid] = int(a)
                menu_items.append(Choice(id=cid, text=_action_to_text(astr, parsed.partner_hand)))

        partner_data: list[dict[str, Any]] = []
        partner_lines: list[str] = []
        for i, card in enumerate(parsed.partner_hand):
            color = card.card[0] if len(card.card) == 2 else ""
            rank = int(card.card[1]) if len(card.card) == 2 and card.card[1].isdigit() else 0
            playable = bool(color in parsed.fireworks and parsed.fireworks[color] + 1 == rank)
            guar_play = _is_guaranteed_playable(card.plausible_colors, card.plausible_ranks, parsed.fireworks)
            partner_data.append(
                {
                    "slot": i,
                    "card": card.card,
                    "color": color,
                    "rank": rank,
                    "known": card.known,
                    "known_color": card.known_color,
                    "known_rank": card.known_rank,
                    "plausible_colors": card.plausible_colors,
                    "plausible_ranks": card.plausible_ranks,
                    "playable": playable,
                    "partner_knows_playable": guar_play,
                }
            )
            tag = " [PLAYABLE NOW]" if playable else ""
            partner_lines.append(
                f"  slot {i}: {card.card} (partner knows: {card.known}, plausible: {card.plausible_colors}|{card.plausible_ranks}){tag}"
            )

        own_data: list[dict[str, Any]] = []
        own_lines: list[str] = []
        for i, card in enumerate(parsed.own_hand):
            guar_play = _is_guaranteed_playable(card.plausible_colors, card.plausible_ranks, parsed.fireworks)
            guar_dead = _is_guaranteed_dead(card.plausible_colors, card.plausible_ranks, parsed.fireworks, parsed.discards)
            own_data.append(
                {
                    "slot": i,
                    "known": card.known,
                    "known_color": card.known_color,
                    "known_rank": card.known_rank,
                    "plausible_colors": card.plausible_colors,
                    "plausible_ranks": card.plausible_ranks,
                    "guaranteed_playable": guar_play,
                    "guaranteed_dead": guar_dead,
                }
            )
            flags = []
            if guar_play:
                flags.append("GUARANTEED PLAYABLE")
            if guar_dead:
                flags.append("DEAD")
            flag_str = f" [{' '.join(flags)}]" if flags else ""
            own_lines.append(f"  slot {i}: known={card.known} (plausible: {card.plausible_colors}|{card.plausible_ranks}){flag_str}")

        discards_str = " ".join(parsed.discards) if parsed.discards else "(none)"
        lines = [
            f"Turn {self._turn} | Fireworks: {fw_str} (score {int(fw)}/{MAX_SCORE})",
            f"Life tokens: {parsed.life_tokens}/{MAX_LIFE_TOKENS} | Info tokens: {parsed.info_tokens}/{MAX_INFO_TOKENS} | Deck remaining: {parsed.deck_size}",
            f"Discards ({len(parsed.discards)}): {discards_str}",
        ]
        if self._last_partner_summary:
            lines.append(f"Last partner move: {self._last_partner_summary}")
        lines.append("Partner hand (visible to you):")
        lines.extend(partner_lines or ["  (empty)"])
        lines.append("Your hand (hidden — only public hint knowledge shown):")
        lines.extend(own_lines or ["  (empty)"])

        data: dict[str, Any] = {
            "fireworks": dict(parsed.fireworks),
            "life_tokens": parsed.life_tokens,
            "info_tokens": parsed.info_tokens,
            "deck_size": parsed.deck_size,
            "discards": list(parsed.discards),
            "partner_hand": partner_data,
            "own_hints": own_data,
            "last_partner_action": self._last_partner_action,
            "turn": self._turn,
        }
        situation = f"turn={self._turn} fw={int(fw)}/25 life={parsed.life_tokens}/3 info={parsed.info_tokens}/8 deck={parsed.deck_size}"
        return Observation(
            text="\n".join(lines),
            menu=tuple(menu_items),
            data=data,
            situation=situation,
            progress=fw / float(MAX_SCORE),
        )


def cautious(_env: Any, observation: Observation) -> str:
    """Pure-code cooperative baseline reading ONLY Seat 0's `Observation` (never `env` internals)."""
    legal = {choice.id for choice in observation.menu}
    data = observation.data
    info_tokens = int(data["info_tokens"])
    own_hints: list[dict[str, Any]] = data["own_hints"]
    partner_hand: list[dict[str, Any]] = data["partner_hand"]

    # 1. Play any own slot guaranteed playable by public hints.
    for slot_info in own_hints:
        cid = f"play_{slot_info['slot']}"
        if cid in legal and slot_info["guaranteed_playable"]:
            return cid

    # 2. Hint partner's playable card that partner does not yet know is playable.
    if info_tokens > 0:
        for pcard in partner_hand:
            if not pcard["playable"] or pcard["partner_knows_playable"]:
                continue
            rank_cid = f"hint_rank_{pcard['rank']}"
            color_cid = f"hint_color_{pcard['color']}"
            if pcard["known_rank"] is None and rank_cid in legal:
                return rank_cid
            if pcard["known_color"] is None and color_cid in legal:
                return color_cid

    # 3. Discard any own slot known dead if info tokens < 8.
    if info_tokens < MAX_INFO_TOKENS:
        for slot_info in own_hints:
            cid = f"discard_{slot_info['slot']}"
            if cid in legal and slot_info["guaranteed_dead"]:
                return cid

    # 4. Discard oldest unhinted slot if info tokens < 8 (conserve info & cycle hand).
    if info_tokens < MAX_INFO_TOKENS:
        for slot_info in own_hints:
            cid = f"discard_{slot_info['slot']}"
            if cid in legal and slot_info["known_color"] is None and slot_info["known_rank"] is None:
                return cid

    # 5. Otherwise hint partner (prefer an unhinted card), else lowest legal discard, else first legal.
    if info_tokens > 0:
        for pcard in partner_hand:
            if pcard["known_color"] is None and pcard["known_rank"] is None:
                rank_cid = f"hint_rank_{pcard['rank']}"
                color_cid = f"hint_color_{pcard['color']}"
                if rank_cid in legal:
                    return rank_cid
                if color_cid in legal:
                    return color_cid
        for choice in observation.menu:
            if choice.id.startswith("hint_"):
                return choice.id

    for choice in observation.menu:
        if choice.id.startswith("discard_"):
            return choice.id
    return observation.menu[0].id


def random_legal(_env: Any, observation: Observation) -> str:
    """Deterministic safe fallback policy reading ONLY `Observation` (discards/hints, never blind-plays)."""
    for prefix in ("discard_", "hint_"):
        for choice in observation.menu:
            if choice.id.startswith(prefix):
                return choice.id
    return observation.menu[0].id


POLICIES = {"cautious": cautious, "random_legal": random_legal}
