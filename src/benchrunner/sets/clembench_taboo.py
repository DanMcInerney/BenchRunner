"""ClemBench Taboo: the clembench word-guessing game, played and scored by clembench's own rules.

Upstream of record: `clp-research/clembench` @ `adff278de1cf1cbc30a93f3000347b102cdfc0c5`, `taboo/master.py`
(`Taboo` game master, `check_clue`, `TabooScorer.compute_scores`), run on `clp-research/clemcore` 3.7.2
(`54257742e05603ec1a0ca9e25b26c512e908f8c0`: legacy `DialogueGameMaster.step`, `utils/string_utils.remove_punctuation`,
`clemeval.save_clem_table`). Both MIT; the rules below are transcribed with attribution, and verified against the
real game master and scorer on scripted episodes (`tests/fixtures/upstream_fidelity/clembench_taboo.jsonl`).

The focal solver is the WordDescriber; the `counterparty` role is the WordGuesser. Game rules (master.py):
- The describer's reply must start with `CLUE:` and the guesser's with `GUESS:`; otherwise the game is aborted.
- `check_clue`: drop every `CLUE:`, strip, lowercase, remove ASCII punctuation, split on single spaces, drop NLTK
  English stopwords, and compare Snowball stems with the target's and each related word's stem. Any match loses.
- The guess is the reply minus every `GUESS:`, stripped, lowercased, punctuation removed; it wins iff it equals the
  target word. After `max_turns` (3) rounds without a correct guess the game is lost.
Scores (`TabooScorer`): Main Score = 100 / rounds on a win, 0 on a loss, NaN (not played) on an abort. clembench's
headline (`clemeval.save_clem_table`) is clemscore = (% Played / 100) * Quality Score, where Quality Score is the
mean Main Score over played episodes; both rounded to 2 decimals. The per-item `clemscore` here is Main Score for a
played episode and 0 for an aborted one, so its mean is that product before rounding; `summary` reports upstream's
rounded `% Played`, `Quality Score` and `clemscore`.

NLTK's English stopword list (which upstream downloads at run time) is pinned to `nltk/nltk_data` @
`98e14261eaec2244af1db4ec5b282112444495aa`, fetched at ingest and carried in `aux.jsonl` / `key.jsonl`.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import re
import string
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import dataset, declarative, native, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import (
    FunctionSolver,
    Misconfigured,
    ModelRole,
    Observation,
    Outcome,
    ProvenanceClass,
    ScoringError,
    Solver,
    SolveResult,
    Unavailable,
    UpstreamPin,
)
from ._scorer_deps import require_scorer_modules, scorer_module

NAME = "clembench_taboo"
COMMIT = "adff278de1cf1cbc30a93f3000347b102cdfc0c5"
NLTK_DATA_COMMIT = "98e14261eaec2244af1db4ec5b282112444495aa"
SOURCES: tuple[Source, ...] = (
    Source(
        file="instances.json",
        url=f"https://raw.githubusercontent.com/clp-research/clembench/{COMMIT}/taboo/in/instances.json",
        sha256="405386f956cdb410296eec2a10bc0fdfeb0df7d1fb9b271fcca83d699be80d8b",
    ),
    Source(
        file="stopwords.zip",
        url=f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_COMMIT}/packages/corpora/stopwords.zip",
        sha256="48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
    ),
)

MAX_TURNS = 3
# clemcore `clem run` defaults (cli.py: -t 0.0, -l 300), used for the guesser.
GUESSER_TEMPERATURE = 0.0
GUESSER_MAX_TOKENS = 300

_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
_WORD_RE = re.compile(r"[a-z]+")  # case grouping only (unchanged, so splits stay stable)


def remove_punctuation(text: str) -> str:
    """clemcore `utils/string_utils.remove_punctuation`."""
    return text.translate(_PUNCTUATION_TABLE)


@functools.cache
def _stemmer() -> Any:
    snowball = scorer_module("nltk.stem.snowball", benchmark=NAME, package="nltk")
    return snowball.SnowballStemmer("english")


def check_clue(clue: str, target_word: str, related_words: Sequence[str], stopwords: Sequence[str]) -> list[dict[str, Any]]:
    """Transcription of clembench `taboo/master.py::check_clue` (errors: type 0 = target, type 1 = related word)."""
    stemmer = _stemmer()
    stop = set(stopwords)
    clue = clue.replace("CLUE:", "")
    clue = clue.strip()
    clue = clue.lower()
    clue = remove_punctuation(clue)
    clue_words = clue.split(" ")
    clue_words = [clue_word for clue_word in clue_words if clue_word not in stop]
    clue_word_stems = [stemmer.stem(clue_word) for clue_word in clue_words]
    errors: list[dict[str, Any]] = []
    target_word_stem = stemmer.stem(target_word)
    related_word_stems = [stemmer.stem(related_word) for related_word in related_words]
    for clue_word, clue_word_stem in zip(clue_words, clue_word_stems, strict=True):
        if target_word_stem == clue_word_stem:
            errors.append({"type": 0, "word": clue_word, "stem": clue_word_stem})
        for related_word, related_word_stem in zip(related_words, related_word_stems, strict=True):
            if related_word_stem == clue_word_stem:
                errors.append({"type": 1, "word": clue_word, "stem": clue_word_stem, "related": related_word})
    return errors


def parse_guess(utterance: str) -> str | None:
    """`Taboo._validate_player_response` for the guesser: the guess word, or None for an invalid format (abort)."""
    if not utterance.startswith("GUESS:"):
        return None
    guess_word = utterance.replace("GUESS:", "")
    guess_word = guess_word.strip()
    guess_word = guess_word.lower()
    guess_word = remove_punctuation(guess_word)
    return guess_word.lower()


@dataclasses.dataclass(frozen=True)
class GameRules:
    """What the game master checks for one instance (from `aux.jsonl` in the env, `key.jsonl` when grading)."""

    target_word: str
    related_words: tuple[str, ...]
    stopwords: tuple[str, ...]
    max_turns: int = MAX_TURNS

    @classmethod
    def from_mapping(cls, raw: Any, *, where: str) -> GameRules:
        stop = raw.get("stopwords") if isinstance(raw, Mapping) else None
        if not isinstance(raw, Mapping) or not str(raw.get("target_word") or "") or not isinstance(stop, list) or not stop:
            raise Misconfigured(f"{NAME} {where}: Taboo game rules or pinned NLTK stopwords missing; re-ingest {NAME}")
        return cls(
            target_word=str(raw["target_word"]),
            related_words=tuple(str(w) for w in raw.get("related_words") or ()),
            stopwords=tuple(str(w) for w in stop),
            max_turns=int(raw.get("max_turns") or MAX_TURNS),
        )


@dataclasses.dataclass(frozen=True)
class GameResult:
    """Where the game master stands after a transcript: `outcome` is None while the game is still running."""

    outcome: str | None  # "success" | "lose" | "aborted" | None
    rounds: int
    reason: str = ""

    @property
    def main_score(self) -> float | None:
        """`TabooScorer` BENCH_SCORE: 100 / rounds on a win, 0 on a loss, None (NaN upstream) when aborted."""
        if self.outcome == "success":
            return 100 / self.rounds
        if self.outcome == "lose":
            return 0.0
        return None


def play(transcript: Sequence[Mapping[str, Any]], rules: GameRules) -> GameResult:
    """Replay a describer/guesser transcript through the Taboo game master (master.py + legacy DialogueGameMaster).

    Utterances are whitespace-stripped first, as clemcore's OpenAI-compatible backends return them
    (`(message.content or "").strip()`). Turns after the game ends are ignored.
    """
    rounds = 1
    expected = "agent"
    for turn in transcript:
        speaker = str(turn.get("speaker") or "")
        text = str(turn.get("text") or "").strip()
        if speaker != expected:
            raise ScoringError(f"Taboo transcript out of turn order: expected {expected!r}, got {speaker!r}")
        if speaker == "agent":
            if not text.startswith("CLUE:"):
                return GameResult("aborted", rounds, "describer invalid format")
            if check_clue(text, rules.target_word, rules.related_words, rules.stopwords):
                return GameResult("lose", rounds, "invalid clue")
            expected = "counterparty"
            continue
        guess = parse_guess(text)
        if guess is None:
            return GameResult("aborted", rounds, "guesser invalid format")
        if guess == rules.target_word:
            # Upstream quirk: a win in the last round is then overwritten by `_on_after_round` as failed(),
            # but the scorer counts the logged "correct guess", so it still scores as a win.
            return GameResult("success", rounds, "correct guess")
        if rounds >= rules.max_turns:
            return GameResult("lose", rounds, "max rounds reached")
        rounds += 1
        expected = "agent"
    return GameResult(None, rounds)


class TabooEnv(declarative.DialogueEnv):
    """`DialogueEnv` run by the Taboo game master: clemcore's message layout and end conditions."""

    def __init__(self, benchmark_name: str = NAME) -> None:
        super().__init__(
            benchmark_name=benchmark_name,
            participants=("counterparty",),
            max_ticks=MAX_TURNS,
            question="",
            counterparty_opens=False,
            temperature=GUESSER_TEMPERATURE,
            max_tokens=GUESSER_MAX_TOKENS,
        )
        self._engine = native.Episode("clembench")
        self._history: tuple[dict, ...] = ()
        self._rules_root: Path | None = None
        self._rules: dict[int, GameRules] = {}

    def _game_rules(self) -> GameRules:
        root = (dataset.default_data_dir() / self.benchmark_name).resolve()
        if self._rules_root != root:
            aux = dataset.aux(root)
            self._rules = {
                int(case.payload["seed"]): GameRules.from_mapping(aux.get(case.id, {}).get("game"), where=f"case {case.id!r}")
                for case in dataset.cases(root, split=None)
            }
            self._rules_root = root
        return self._rules[self._seed]

    def _build_participant_messages(self, participant_role: str, *, opening: bool = False) -> tuple[dict[str, Any], ...]:
        return self._history

    def reset(self, seed: int) -> Observation:
        obs = super().reset(seed)
        assert self._scenario is not None
        self._opening_data = obs.data
        state = self._engine.start(dict(dataclasses.asdict(self._game_rules()),
            describer_initial_prompt=self._scenario.scenario, guesser_initial_prompt=self._scenario.counterparty_system))
        return dataclasses.replace(obs, text=state["context"])

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._scenario is None or self._done:
            raise ValueError("Taboo requires an active game")
        clue = str(choice).strip()
        turns = [{"speaker": "agent", "text": clue, "tick": self._tick}]

        def guess(history: list[dict]) -> str:
            self._history = tuple(history)
            reply = self._call_participant("counterparty")
            turns.append(reply)
            return reply["text"].strip()

        state = self._engine.advance(clue, guess)
        if state.get("finished") and state["responses"] != [t["text"].strip() for t in (*self._transcript, *turns)]:
            raise Unavailable("Taboo recorder disagrees with the dialogue transcript")
        self._transcript.extend(turns)
        self._tick += 1
        self._done = self._stopped_early = state.get("finished", False)
        self._stop_reason = "stop_fn" if self._done else ""
        text = state.get("context", turns[-1]["text"].strip() if len(turns) > 1 else "Dialogue ended (stop_fn).")
        progress = self._tick / self.max_ticks
        obs = Observation(text=text, open_action=not self._done, progress=progress, data={
            **self._opening_data, "tick": self._tick, "transcript": [dict(t) for t in self._transcript], "stop_reason": self._stop_reason,
        })
        return obs, Outcome(done=self._done, progress=progress, note=self._stop_reason or text[:120])


@dataclasses.dataclass(frozen=True)
class TabooEnvFactory:
    """Picklable `TabooEnv` factory for in-process and `SimPool` runs."""

    benchmark_name: str = NAME

    def __call__(self) -> TabooEnv:
        return TabooEnv(benchmark_name=self.benchmark_name)


def _read_stopwords(path: Path) -> list[str]:
    """NLTK `stopwords.words('english')`: the corpus file's non-blank lines (WordListCorpusReader, utf8)."""
    with zipfile.ZipFile(path) as zf:
        raw = zf.read("stopwords/english").decode("utf-8")
    return [line for line in raw.splitlines() if line.rstrip()]


def _neutral_seed(token: str, seen_seeds: set[int]) -> int:
    nonce = 0
    while True:
        payload = f"{token}\x1f{nonce}".encode()
        candidate = int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "big") & 0x7FFFFFFF
        if candidate > 0 and candidate not in seen_seeds:
            seen_seeds.add(candidate)
            return candidate
        nonce += 1


# Splits as published before this adapter adopted upstream's prompts (a case's split hashes its opening text, which
# changed): every pre-existing case keeps its split. Case-ID suffixes after 'taboo-'.
_PUBLISHED_HELDOUT = frozenset(
    (
        "02266218e898", "02f77d210247", "05e0b915faae", "092d5292752b", "17679fb1fdd1", "1c2fed5ae6bf", "1f5da6d538ec",
        "300691d40602", "350a495c64bd", "40aa1737cd41", "40baa14f742e", "48491082ab9d", "4f90e72891a5", "5432e55121ea",
        "54dab9861bbf", "697ee507952f", "729a4abc4b58", "72ab02d27108", "8bc50a767d9e", "8ddebe175078", "8e339b800987",
        "90516f7cfb4b", "93c35c0cbf97", "bef412cb34b5", "c4db2b3f2c0c", "c7a8c605b2b7", "c8b018713083", "cce068d97f3c",
        "ddffc4a62525", "e0e5cee9b2eb",
    )
)
_PUBLISHED_DEV = frozenset(
    (
        "028a46b4beff", "09c7a1a19b6c", "0c101e1c9071", "210bf6fbc23b", "22e0e25aa475", "250c305ff4c8", "2775ad986433",
        "3cf6767ae14c", "451f7ba0e30d", "495a09a50b56", "5175a08e4cbe", "53722c91bb92", "5bbc7f967057", "8d503c7ce4d6",
        "917c60d3b059", "9432b498f918", "989555372b5c", "ab2b826f81ef", "b1ac33d1d150", "b2f214f91e3f", "b6c9afe131a1",
        "b73823627f7d", "bc6697302e4d", "c1b62957c7e0", "c320608d9df3", "c809dbd257c5", "c8f1d49ed376", "d6bd51027fe0",
        "efd591d4a7b7", "f1e1490bbee6",
    )
)


def _published_split(case: Case) -> str | None:
    suffix = case.id.removeprefix("taboo-")
    if suffix in _PUBLISHED_HELDOUT:
        return "heldout"
    return "dev" if suffix in _PUBLISHED_DEV else None


def read(raw: Path) -> Iterator[tuple[Case, dict[str, Any]]]:
    path = raw / "instances.json"
    if not path.is_file():
        raise FileNotFoundError(f"source file not found: {path}")
    stop_path = raw / "stopwords.zip"
    if not stop_path.is_file():
        raise FileNotFoundError(f"source file not found: {stop_path}")
    stopwords = _read_stopwords(stop_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    experiments = data.get("experiments") if isinstance(data, Mapping) else None
    if not isinstance(experiments, list):
        raise ValueError("instances.json: expected object with 'experiments' list")

    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()

    for exp in experiments:
        if not isinstance(exp, Mapping):
            continue
        exp_name = str(exp.get("name") or "").strip() or "taboo"
        max_rounds = int(exp["max_turns"])
        desc_tmpl = str(exp["describer_initial_prompt"])
        guess_tmpl = str(exp["guesser_initial_prompt"])
        guesser_initial_prompt = guess_tmpl.replace("$N$", str(max_rounds))
        for idx, inst in enumerate(exp.get("game_instances") or []):
            if not isinstance(inst, Mapping):
                continue
            target_word = str(inst["target_word"])
            related_words = [str(w) for w in inst["related_word"]]
            game_id = int(inst.get("game_id", idx))

            # Taboo._format_initial_prompts, verbatim (exactly three related words are shown).
            rel_words = f"- {related_words[0]}\n- {related_words[1]}\n- {related_words[2]}"
            describer_initial_prompt = (
                desc_tmpl.replace("$TARGET_WORD$", target_word).replace("$REL_WORD$", rel_words).replace("$N$", str(max_rounds))
            )

            id_token = f"taboo\x1f{exp_name}\x1f{game_id}\x1f{target_word.strip()}"
            digest = hashlib.blake2b(id_token.encode("utf-8"), digest_size=6).hexdigest()
            cid = f"taboo-{digest}"
            if cid in seen_ids:
                suffix = 1
                while f"{cid}-{suffix}" in seen_ids:
                    suffix += 1
                cid = f"{cid}-{suffix}"
            seen_ids.add(cid)
            seed = _neutral_seed(id_token, seen_seeds)
            group = "taboo-word-" + hashlib.blake2b(" ".join(_WORD_RE.findall(target_word.lower())).encode("utf-8"), digest_size=8).hexdigest()

            game = {
                "target_word": target_word,
                "related_words": related_words,
                "stopwords": stopwords,
                "max_turns": max_rounds,
            }
            case = Case(
                id=cid,
                payload={
                    "seed": seed,
                    "scenario": describer_initial_prompt,
                    "goal": "",
                    "question": "",
                    "data": {"difficulty": exp_name, "max_turns": max_rounds},
                },
                group=group,
                aux={
                    "counterparty_system": guesser_initial_prompt,
                    "game": game,
                    "experiment": exp_name,
                    "game_id": game_id,
                },
            )
            key = {"seed": seed, "band": exp_name, "experiment": exp_name, "game_id": game_id, **game}
            yield case, key


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Replay the episode through the Taboo game master and score it as `TabooScorer` does."""
    rules = GameRules.from_mapping(answer, where=f"case {case.id!r}")
    transcript = declarative.dialogue_transcript(output)
    if not transcript:
        raise ScoringError(f"case {case.id!r}: no Taboo transcript to score")
    result = play(transcript, rules)
    if result.outcome is None:
        raise ScoringError(f"case {case.id!r}: the episode ended before the Taboo game did (round {result.rounds})")
    main = result.main_score
    metrics = {
        "clemscore": main if main is not None else 0.0,
        "played": 0.0 if result.outcome == "aborted" else 1.0,
        "aborted": 1.0 if result.outcome == "aborted" else 0.0,
        "success": 1.0 if result.outcome == "success" else 0.0,
        "lose": 1.0 if result.outcome == "lose" else 0.0,
        "rounds": float(result.rounds),
    }
    if main is not None:
        metrics["main_score"] = main  # absent when aborted: upstream's Main Score is NaN (not played)
    return metrics


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """clemcore `clemeval.save_clem_table` for one game: `% Played`, `Quality Score`, `clemscore` (rounded to 2)."""
    played: list[float] = []
    quality: list[float] = []
    for case in cases:
        rec = records.get(case.id)
        metrics = getattr(rec, "metrics", None)
        if not isinstance(metrics, Mapping) or "played" not in metrics:
            return {}
        played.append(float(metrics["played"]))
        if "main_score" in metrics:
            quality.append(float(metrics["main_score"]))
    if not played:
        return {}
    pct_played = float(np.round(np.round(np.mean(played) * 100, 2), 2))
    out = {"% Played": pct_played}
    if quality:  # upstream: NaN Quality Score and clemscore when no episode was played
        quality_score = float(np.round(np.round(np.mean(quality), 2), 2))
        out["Quality Score"] = quality_score
        out["clemscore"] = float(np.round((pct_played / 100) * quality_score, 2))
    return out


def _nltk_version() -> str:
    try:
        return importlib.metadata.version("nltk")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


_SCORER_NOTE = (
    "Headline is upstream's clemscore = (% Played / 100) * Quality Score from `summary` (rounded as clemeval does); "
    "the per-item `clemscore` (Main Score, 0 when aborted) has that product as its unrounded mean, and `main_score` "
    "(present only for played episodes) has Quality Score as its mean. Departures: (1) clembench scores self-play, "
    "one model in both roles; here only the describer is the focal solver and the guesser is the bound `counterparty` "
    "(bind it to the focal model to reproduce a leaderboard entry). (2) Utterances are whitespace-stripped before the "
    "`CLUE:`/`GUESS:` format checks, as clemcore's OpenAI-compatible and Hugging Face backends return them; its "
    "Anthropic backend does not strip. (3) The describer's observations are upstream's initial prompt and then each "
    "guesser reply verbatim, but the message layout a solver builds from them (mission, question, system prompt) is "
    "the solver's own. (4) NLTK's English stopword list is pinned to nltk_data@98e14261; upstream downloads the latest "
    "at run time. (5) When no episode is played upstream reports NaN Quality Score and clemscore; `summary` omits them "
    "while the per-item mean is 0."
)

def reference_clue(target_word: str) -> str:
    """The reference describer's clue: the target spelled out letter by letter.

    Upstream's `check_clue` compares word stems only, so single letters never match the target or a related word
    (true of all 60 pinned instances); a guesser that reads the spelling wins in round 1, Main Score 100.
    """
    return "CLUE: Spelled out letter by letter, the word is " + " ".join(target_word) + "."


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference WordDescriber for `verify`: gives `reference_clue` every round until the game ends."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, max_ticks: int) -> SolveResult:
        clue = reference_clue(str(answers[case.id]["target_word"]))
        obs = env.reset(int(case.payload["seed"]))
        for _ in range(max_ticks):
            if not obs.has_actions:
                break
            obs, outcome = env.step(clue)
            if outcome.done:
                break
        return SolveResult(output=None)

    return FunctionSolver(name="gold", episode_fn=_solve)


_SPELLED = re.compile(r"letter by letter, the word is ((?:[a-z] )*[a-z])\b")


def _conformance_guesser(request: Any) -> str:
    """Offline WordGuesser for `verify`: a rule-abiding guess in the `GUESS: <word>` format the game master parses.

    It never sees the target word: it reads a clue that spells a word out letter by letter (as `reference_clue`
    does) and otherwise guesses a placeholder that is usually wrong, so the describer gets its next turn.
    """
    clue = str(request.messages[-1].get("content", "")) if request.messages else ""
    spelled = _SPELLED.findall(clue.lower())
    return f"GUESS: {spelled[-1].replace(' ', '')}" if spelled else "GUESS: answer"


BENCHMARK = dataclasses.replace(
    declarative.dialogue_benchmark(
        NAME,
        read,
        area="Games and contests",
        mission="Play clembench Taboo as the WordDescriber, following the game instructions you are given.",
        max_ticks=MAX_TURNS,
        question="",
        participants=("counterparty",),
        counterparty_opens=False,
        temperature=GUESSER_TEMPERATURE,
        max_tokens=GUESSER_MAX_TOKENS,
        grade_fn=grade,
        metric="clemscore",
        roles=(ModelRole(name="counterparty", grading=False, official_model=""),),
        scale=score.Scale(floor=0.0, ceiling=100.0, higher_is_better=True),
        sources=SOURCES,
        licence="MIT",
        heldout=0.5,
        placed=_published_split,
        summary=summary,
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="clp-research/clembench",
            commit=COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=COMMIT,
            scorer_symbol="taboo/master.py::TabooScorer.compute_scores",
        ),
        scorer_note=_SCORER_NOTE,
        check_ready=native.ready("clembench", lambda: require_scorer_modules(NAME, "nltk.stem.snowball")),
    ),
    environment_revision=native.revision("clembench"),
    make_env=TabooEnvFactory(),
    gold_solver=gold_solver,
    grading_revision=f"nltk=={_nltk_version()}",
    conformance_replies={"counterparty": _conformance_guesser},
)
