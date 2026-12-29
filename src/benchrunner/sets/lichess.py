"""Lichess puzzles: play the whole solution line, judged move by move as on lichess.org.

Upstream of record: lichess-org/lila at `LILA_COMMIT`, `ui/puzzle/src/moveTest.ts::moveTest`, the
rule lichess.org applies to each move a player makes in a puzzle (also reproduced offline by
google-deepmind/searchless_chess `src/puzzles.py::evaluate_puzzle_from_board`):

- the puzzle starts after the first move of `Moves`, which is the opponent's;
- a move that checkmates wins the puzzle at once, whether or not it is the solution move;
- any other move must equal the next solution move (UCI), else the puzzle is failed;
- after a correct move the opponent's reply from the solution is played; when the solution runs
  out the puzzle is won.

Per case `solved` is 1 for a win and 0 for a failure; its mean is the puzzle accuracy that
searchless_chess reports. Data: Lichess/chess-puzzles (CC0) at `COMMIT`; `python-chess` gives
legality, SAN and checkmate.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import importlib.util
import string
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import dataset, episode, score
from ..dataset import Case, Source, evenly
from ..types import Choice, FunctionSolver, Misconfigured, Observation, Outcome, ProvenanceClass, Solver, SolveResult, UpstreamPin

if TYPE_CHECKING:
    import chess

COMMIT = "461725966ea46898ec6481372a6326de3281bfbd"
LILA_COMMIT = "45d81f6e8c6e78c4dfa5a7cbaddc36ef9d7ded5e"
FILE = "data/train-00000-of-00003.parquet"
SOURCES: tuple[Source, ...] = (
    Source(
        file=FILE,
        url=f"https://huggingface.co/datasets/Lichess/chess-puzzles/resolve/{COMMIT}/{FILE}",
        sha256="5352e3bff4d6163851c07a0cc922b1ff72875cc6f75d994bdfc3272a37ca9e87",
    ),
)
SAMPLE = "0"
LOWEST, HIGHEST, BAND = 600, 2600, 400
SETTLED = {"RatingDeviation": 80, "NbPlays": 500, "Popularity": 80}
TRIALS, MATES_IN_ONE = 1000, 100
MAX_TICKS = 8  # player moves; the longest sampled solution has 7
# Dev membership of the earlier first-move adapter (131 of the 1,100), kept so that puzzles already shown as dev
# stay dev; every other puzzle is held out.
_DEV_IDS = (
    "00rB5 00sTO 01JlU 01jRL 025Rn 02EhX 02Jyd 02zve 03XSU 03t1T 0416t 04SG4 04WhM 04Ypw 04txB 0542a "
    "05EbJ 05UHJ 06VPM 07aIb 07jK5 08dpJ 08sMn 08tTe 09IzA 0APkE 0Aarr 0AuDZ 0CS5l 0D84y 0DQSo 0E3g5 "
    "0H3vA 0HI2I 0IVEj 0JWNT 0JaLZ 0K2Jo 0KGT2 0KJCl 0KJgY 0LCZc 0LQtz 0LawA 0LhdK 0MROi 0O18X 0P5mz "
    "0PPlJ 0Q62K 0RPY5 0Rpef 0S7Mu 0Sgc1 0SsK5 0TCrY 0TbP5 0TeAI 0UDNY 0UnkP 0UsiU 0Ux8z 0V1Lh 0VNg9 "
    "0VmZ8 0Vne9 0WZBs 0WmFX 0WxmA 0Wz34 0XP5O 0Y3QA 0YAI4 0YscA 0ZDiU 0ZKcH 0a3AZ 0a9Cl 0aHj7 0aZ7k "
    "0adC4 0b2ii 0b7Fp 0btIo 0cFPV 0cvnP 0dCAh 0dMzr 0ee9V 0ehV4 0eiD4 0eqkB 0fb2C 0gc63 0hHM0 0hhgt "
    "0hhiP 0i6S7 0jCTl 0kHt7 0kOf5 0lN2d 0lhxE 0mC72 0mmXh 0n7pI 0oMTV 0obmf 0oxAU 0p0KL 0pPMf 0pujS "
    "0qMVh 0qeh1 0qncE 0rA7w 0tbPe 0u0qp 0uWeo 0uX71 0uwPT 0v8CC 0xMOJ 0xNU8 0xiTF 0xwpk 0y9HQ 0ywsg "
    "0z7sJ 0zOMc 0zuGv"
)
DEV_PUZZLES = frozenset(_DEV_IDS.split())
_DIGITS = string.digits + string.ascii_letters
_ID_LENGTH = 5


def _seed(puzzle_id: str) -> int:
    """The episode seed is the puzzle id read as a base-62 number (ids are five characters)."""
    if len(puzzle_id) != _ID_LENGTH or any(ch not in _DIGITS for ch in puzzle_id):
        raise ValueError(f"unexpected Lichess puzzle id {puzzle_id!r}")
    value = 0
    for ch in puzzle_id:
        value = value * len(_DIGITS) + _DIGITS.index(ch)
    return value


def _puzzle_id(seed: int) -> str:
    if not 0 <= seed < len(_DIGITS) ** _ID_LENGTH:
        raise ValueError(f"seed {seed} is not a Lichess puzzle id")
    chars = []
    for _ in range(_ID_LENGTH):
        seed, digit = divmod(seed, len(_DIGITS))
        chars.append(_DIGITS[digit])
    return "".join(reversed(chars))


def _describe(board: chess.Board) -> str:
    import chess

    side = "White" if board.turn == chess.WHITE else "Black"
    pieces = []
    for color, label in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        listed = []
        for kind, name in ((chess.KING, "King"), (chess.QUEEN, "Queen"), (chess.ROOK, "Rook"), (chess.BISHOP, "Bishop"), (chess.KNIGHT, "Knight"), (chess.PAWN, "Pawn")):
            sqs = [chess.square_name(sq) for sq in sorted(board.pieces(kind, color))]
            if sqs:
                listed.append(f"{name}{'s' if len(sqs) > 1 else ''} {' '.join(sqs)}")
        pieces.append(f"{label}: {', '.join(listed)}")
    grid = "\n".join(f"{8 - r} " + " ".join(board.piece_at(chess.square(f, 7 - r)).symbol() if board.piece_at(chess.square(f, 7 - r)) else "." for f in range(8)) for r in range(8))
    return f"{side} to move.\n" + "\n".join(pieces) + f"\nBoard (rank 8 at top, upper case is White):\n{grid}\n  a b c d e f g h\nFEN: {board.fen()}"


def _label(board: chess.Board, move: chess.Move) -> str:
    """Unambiguous move text without giving away check or mate symbols."""
    return board.san(move).rstrip("+#") + f" ({move.uci()})"


def _side(board: chess.Board) -> str:
    return "White" if board.turn else "Black"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.compute as compute
    import pyarrow.parquet as parquet

    table = parquet.read_table(raw / FILE)
    rows = [
        row
        for row in table.filter(compute.starts_with(table["PuzzleId"], SAMPLE)).to_pylist()
        if row["RatingDeviation"] <= SETTLED["RatingDeviation"] and row["NbPlays"] >= SETTLED["NbPlays"] and row["Popularity"] >= SETTLED["Popularity"] and LOWEST <= row["Rating"] < HIGHEST
    ]
    plain = evenly((row for row in rows if "mateIn1" not in row["Themes"]), _band, TRIALS, lambda row: row["PuzzleId"])
    mates = evenly((row for row in rows if "mateIn1" in row["Themes"]), _band, MATES_IN_ONE, lambda row: row["PuzzleId"])
    for row in (*plain, *mates):
        moves = row["Moves"].split()
        if len(moves) < 2 or len(moves) % 2 or len(moves) // 2 > MAX_TICKS:
            raise ValueError(f"lichess: puzzle {row['PuzzleId']} has an unexpected line of {len(moves)} moves")
        yield (
            Case(
                id=f"puzzle-{row['PuzzleId']}",
                payload={"seed": _seed(row["PuzzleId"])},
                group=row["GameId"].split("/")[0],
                split="dev" if row["PuzzleId"] in DEV_PUZZLES else "heldout",
            ),
            {"fen": row["FEN"], "moves": moves, "band": f"{_band(row)}{' (mate in one)' if 'mateIn1' in row['Themes'] else ''}"},
        )


def _band(row: dict[str, Any]) -> str:
    low = LOWEST + BAND * ((row["Rating"] - LOWEST) // BAND)
    return f"rated {low} to {low + BAND - 1}"


@functools.lru_cache(maxsize=4)
def _lines(key_file: Path) -> dict[str, tuple[str, tuple[str, ...]]]:
    key = dataset.key(key_file.parent)
    if not all(isinstance(answer, Mapping) and "fen" in answer and "moves" in answer for answer in key.values()):
        raise Misconfigured(f"lichess: {key_file} predates the episode format (no puzzle lines); re-ingest lichess")
    return {cid: (answer["fen"], tuple(answer["moves"])) for cid, answer in key.items()}


class LichessPuzzle:
    """One Lichess puzzle under upstream `moveTest`: the opponent's replies come from the solution."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root
        self._board: chess.Board | None = None
        self._solution: tuple[str, ...] = ()
        self._next = 0
        self._legal: dict[str, chess.Move] = {}
        self._solved = False

    def reset(self, seed: int) -> Observation:
        import chess

        directory = (self._root or dataset.default_data_dir() / "lichess").expanduser()
        key_file = directory / dataset.KEY
        if not key_file.is_file():
            raise Misconfigured(f"lichess is not ingested under {directory}")
        line = _lines(key_file.resolve()).get(f"puzzle-{_puzzle_id(int(seed))}")
        if line is None:
            raise Misconfigured(f"lichess: no ingested puzzle for seed {seed}")
        fen, moves = line
        self._board = chess.Board(fen)
        self._solution, self._next, self._solved = moves[1:], 0, False
        opening = chess.Move.from_uci(moves[0])
        played = f"{_side(self._board)} has just played {_label(self._board, opening)}."
        self._board.push(opening)
        return self._observe(played)

    def _observe(self, said: str) -> Observation:
        board = self._board
        assert board is not None
        moves = sorted(board.legal_moves, key=lambda m: m.uci())
        self._legal = {m.uci(): m for m in moves}
        return Observation(
            text=f"{said}\n{_describe(board)}",
            menu=tuple(Choice(id=m.uci(), text=_label(board, m)) for m in moves),
            data={"fen": board.fen()},
        )

    def _finish(self, solved: bool, note: str) -> tuple[Observation, Outcome]:
        self._solved, self._legal = solved, {}
        return Observation(text=note), Outcome(done=True, success=solved, reward=float(solved), note=note)

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        import chess

        board = self._board
        if board is None or not self._legal:
            raise RuntimeError("LichessPuzzle.step() called outside an active puzzle")
        move = self._legal.get(choice)
        if move is None:
            raise ValueError(f"unknown choice {choice!r}")
        board.push(move)
        # Upstream `moveTest` checks checkmate before comparing with the solution.
        if board.is_checkmate():
            return self._finish(True, "Checkmate: puzzle solved.")
        if choice != self._solution[self._next]:
            return self._finish(False, "Wrong move: puzzle failed.")
        self._next += 1
        if self._next == len(self._solution):
            return self._finish(True, "Puzzle solved.")
        reply = chess.Move.from_uci(self._solution[self._next])
        replied = f"Best move! {_side(board)} replied {_label(board, reply)}."
        board.push(reply)
        self._next += 1
        return self._observe(replied), Outcome(note="Best move! Keep going.")

    def metrics(self) -> dict[str, float]:
        return {"solved": float(self._solved)}


def check_ready() -> None:
    """`python-chess` (optional extra `simulators`) and an ingested key holding the puzzle lines are needed."""
    if importlib.util.find_spec("chess") is None:
        raise Misconfigured("lichess requires python-chess (install with: uv sync --extra simulators)")
    key_file = dataset.default_data_dir() / "lichess" / dataset.KEY
    if not key_file.is_file():
        raise Misconfigured(f"lichess is not ingested under {key_file.parent}")
    _lines(key_file.resolve())


def _chess_version() -> str:
    """Legality, SAN and checkmate come from python-chess (distribution `chess`): its version is part of grading."""
    try:
        return importlib.metadata.version("chess")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _material(board: chess.Board, color: chess.Color) -> int:
    import chess

    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    return sum(values[p.piece_type] * (1 if p.color == color else -1) for p in board.piece_map().values())


def two_plies(_env: Any, obs: Observation) -> str:
    """Code-alone baseline: mate in one, else best material balance after opponent's best material reply."""
    import chess

    board = chess.Board(obs.data["fen"])
    me = board.turn
    best, pick = -1000.0, obs.menu[0].id
    for choice in obs.menu:
        board.push(chess.Move.from_uci(choice.id))
        if board.is_checkmate():
            value = 100.0
        elif not any(board.legal_moves):
            value = 0.0
        else:
            value = 100.0
            for reply in board.legal_moves:
                board.push(reply)
                value = min(value, -100.0 if board.is_checkmate() else float(_material(board, me)))
                board.pop()
        board.pop()
        if value > best:
            best, pick = value, choice.id
    return pick


def gold_solver(key: Mapping[str, Any]) -> Solver:
    """Reference player: the puzzle's own solution moves."""

    def _solve(case: Case, env: Any, _mission: str, _question: str, max_ticks: int) -> SolveResult:
        line = iter(key[case.id]["moves"][1::2])
        return SolveResult(output=episode.run_policy(env, int(case.payload["seed"]), lambda _env, _obs: next(line), max_ticks=max_ticks))

    return FunctionSolver(name="solution", episode_fn=_solve)


SCORER_NOTE = (
    "Per case, upstream lila `moveTest` over the whole line: a checkmating move wins at once, any other move must "
    "equal the next solution move or the puzzle fails, the opponent's replies are the solution's; `solved` is 1 for "
    "a win, 0 for a failure, and its mean is the puzzle accuracy of searchless_chess `evaluate_puzzle_from_board`. "
    "Departures: (1) a sample of 1,100 puzzles from the first of three parquet shards (ids starting '0', rating "
    "deviation <= 80, >= 500 plays, popularity >= 80, rated 600-2599, even across 400-point bands, plus 100 mate-in-one "
    "puzzles); (2) the player picks from a menu of every legal move (UCI, SAN without check or mate signs) seeing the "
    "board as text and FEN, so lila's alternative castling input (king onto rook, `altCastles`) cannot occur, and "
    "none of the sampled solutions castles; (3) no Glicko-2 puzzle rating is computed; (4) a move the solver does not "
    "make (stopping early, declining) counts as a failure."
)

BENCHMARK = dataclasses.replace(
    episode.episode_benchmark(
        "lichess",
        area="Games and contests",
        make_env=LichessPuzzle,
        mission=(
            "Solve a Lichess chess puzzle. Play the best move for the side to move; after each correct move the opponent "
            "replies automatically until the puzzle's line ends. Only the solution move is accepted, except that any "
            "move delivering checkmate solves the puzzle at once; any other move fails it."
        ),
        dev=(),
        heldout=(),
        max_ticks=MAX_TICKS,
        question="Which move do you play?",
        policies={"two_plies": two_plies},
        metric="solved",
        scale=score.Scale(floor=0.0, ceiling=1.0),
        sources=SOURCES,
        licence="CC0",
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="lichess-org/lila",
            commit=LILA_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=LILA_COMMIT,
            scorer_symbol="ui/puzzle/src/moveTest.ts::moveTest",
        ),
        scorer_note=SCORER_NOTE,
        check_ready=check_ready,
    ),
    read=read,
    heldout=0.9,
    gold_solver=gold_solver,
    grading_revision=f"python-chess=={_chess_version()}",
)

__all__ = ["BENCHMARK", "COMMIT", "DEV_PUZZLES", "FILE", "LILA_COMMIT", "SOURCES", "LichessPuzzle", "check_ready", "gold_solver", "read", "two_plies"]
