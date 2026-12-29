"""ARC-AGI-2: abstract 2D grid reasoning (ARC Prize 2025), run and scored as the ARC Prize benchmarking harness does.

Data: Chollet et al. 2025 (`arcprize/ARC-AGI-2`, Apache-2.0). All 1,000 public training puzzles are
`dev` and all 120 public evaluation puzzles are `heldout`.

Upstream of record: arcprize/arc-agi-benchmarking @ 82d20e6859f5e1bf7ebca20870d74d6929d9714f (MIT),
the harness behind the ARC Prize leaderboard. Transcribed from it:

- Prompt: `prompts/prompt_manager.py::convert_task_pairs_to_prompt` with `prompts/system_prompt.txt`.
- Attempts: `main.py --num_attempts` defaults to 2 independent predictions per test pair, so every
  test pair is two cases (`...-t<i>` is attempt 1, `...-t<i>-a2` attempt 2) with the same prompt.
- Parsing: `utils/parsing.py::parse_and_validate_json` (the first `\\boxed{...}`, else the last
  bracketed JSON value found by `backscan_json_parser`), then the `Attempt.answer` field
  (`Union[str, List[List[int]]]`, pydantic lax mode). A response that cannot be parsed raises there,
  is retried and finally saved as a null attempt, which scores 0.
- Verdict: `scoring/scoring.py::ARCScorer.score_task`: an attempt is correct when its answer equals the
  test output; an empty list is never correct.
- Headline: per task, the fraction of its test pairs solved by any attempt; the score is the mean over
  tasks (`ARCScorer.score_submission`). It is the `score` summary, not the per-case `exact_grid` mean.
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pydantic

from .. import generate, score
from ..benchmark import Benchmark
from ..dataset import Case, Source
from ..grades import GradedRecord
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, TaskKind, UpstreamPin

COMMIT = "f3283f727488ad98fe575ea6a5ac981e4a188e49"
HARNESS_COMMIT = "82d20e6859f5e1bf7ebca20870d74d6929d9714f"
SCORER_SYMBOL = "src/arc_agi_benchmarking/scoring/scoring.py::ARCScorer.score_task"
SOURCE_FILE = f"arc-agi-2-{COMMIT[:12]}.zip"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://github.com/arcprize/ARC-AGI-2/archive/{COMMIT}.zip",
        sha256="c3f9f6975d8432133419fd0e1677c42289666517af4e6f83d8a291690e14d49f",
    ),
)
ATTEMPTS = 2

Grid = list[list[int]]

# `src/arc_agi_benchmarking/prompts/system_prompt.txt` at HARNESS_COMMIT, verbatim (MIT, ARC Prize Foundation).
PROMPT_TEMPLATE = (
    "You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or "
    "transformation in the training examples that maps the input to the output, then apply that pattern to the "
    "test input to give a final output.\n\n"
    "Respond in the format of the training output examples\n\n"
    "--Training Examples--\n{training_examples}\n--End of Training Examples--\n\n"
    "--Test Input--\n{test_input}\n--End of Test Input--\n\n"
    "Your response:"
)
# `Attempt.answer`: a parsed answer is validated (and coerced, lax mode) by pydantic as this union.
_ANSWER = pydantic.TypeAdapter(str | list[list[int]])


def validate_grid(obj: Any, *, require_arc_colors: bool = False) -> Grid | None:
    """Validate that `obj` is a non-empty rectangular 2D list of integers (rejecting booleans)."""
    if not isinstance(obj, list) or not obj:
        return None
    width: int | None = None
    out: Grid = []
    for row in obj:
        if not isinstance(row, list) or not row:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        parsed_row: list[int] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int):
                return None
            if require_arc_colors and not (0 <= cell <= 9):
                return None
            parsed_row.append(cell)
        out.append(parsed_row)
    return out


def format_prompt(train_pairs: Sequence[Mapping[str, Any]], test_input: Sequence[Sequence[int]]) -> str:
    """`convert_task_pairs_to_prompt(training_pairs, test_input)`: the upstream prompt for one test pair."""
    training_examples = ""
    for i, pair in enumerate(train_pairs):
        training_examples += f"--Example {i}-- \n\n INPUT: \n\n"
        training_examples += json.dumps(pair["input"]) + "\n\n"
        training_examples += "OUTPUT: \n\n"
        training_examples += json.dumps(pair["output"]) + "\n\n"
    return PROMPT_TEMPLATE.format(training_examples=training_examples, test_input=json.dumps(test_input))


class _Unparseable(Exception):
    """Upstream's parser raised on this response: the attempt ends up null."""


_NO_JSON = object()


def _loads(candidate: str) -> Any:
    """`json.loads` as the upstream parsers call it: only `JSONDecodeError` is caught (as "no match")."""
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return _NO_JSON
    except (ValueError, RecursionError) as exc:  # digit-limit ints, runaway nesting: these escape upstream's parsers
        raise _Unparseable(str(exc)) from exc


def _extract_from_boxed(text: str) -> Any:
    """`extract_from_boxed`: `re.search(r"\\\\boxed\\{(.*?)\\}", text, re.DOTALL)` in one linear pass."""
    start = text.find("\\boxed{")
    if start < 0:
        return None
    end = text.find("}", start + len("\\boxed{"))
    if end < 0:
        return None
    parsed = _loads(text[start + len("\\boxed{") : end].strip())
    if isinstance(parsed, list) and all(isinstance(item, list) for item in parsed):
        return parsed
    return None


def _backscan_json_parser(text: str) -> Any:
    """`backscan_json_parser`: the last `]`/`}` and its matching opener, parsed as a non-empty list of lists."""
    last = max(text.rfind("]"), text.rfind("}"))
    if last < 0:
        return None
    closing = text[last]
    opening = "[" if closing == "]" else "{"
    depth = 1
    start = -1
    for i in range(last - 1, -1, -1):
        char = text[i]
        if char == closing:
            depth += 1
        elif char == opening:
            depth -= 1
            if depth == 0:
                start = i
                break
    if start < 0:
        return None
    parsed = _loads(text[start : last + 1])
    if isinstance(parsed, list) and parsed and all(isinstance(row, list) for row in parsed):
        return parsed
    return None


def parse_answer(text: str) -> Any:
    """The `Attempt.answer` upstream stores for a response, or None when its attempt ends up null."""
    try:
        for parser in (_extract_from_boxed, _backscan_json_parser):
            parsed = parser(text)
            if parsed is not None:
                return _ANSWER.validate_python(parsed)
    except (_Unparseable, pydantic.ValidationError):
        return None
    return None


def parse_grid(text: str) -> Grid | None:
    """The grid upstream would score for `text` (None when it would not score one)."""
    answer = parse_answer(text)
    return answer if isinstance(answer, list) else None


def _split_for_member(member: str) -> tuple[str, str] | None:
    parts = Path(member).parts
    if not member.endswith(".json") or "data" not in parts:
        return None
    data_idx = parts.index("data")
    if data_idx + 2 != len(parts) - 1:
        return None
    folder = parts[data_idx + 1]
    if folder == "training":
        return ("dev", "train")
    if folder == "evaluation":
        return ("heldout", "eval")
    return None


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    zip_path = raw / SOURCE_FILE
    if not zip_path.is_file():
        raise FileNotFoundError(f"ARC-AGI-2 source archive not found: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if not n.endswith("/"))
        for member in members:
            split_info = _split_for_member(member)
            if split_info is None:
                continue
            split_name, sp_tag = split_info
            task_id = Path(member).stem
            puzzle = json.loads(zf.read(member).decode("utf-8"))
            train_pairs = puzzle["train"]
            test_pairs = puzzle["test"]
            if not isinstance(train_pairs, list) or not train_pairs or not isinstance(test_pairs, list) or not test_pairs:
                raise ValueError(f"ARC-AGI-2 puzzle {task_id!r} missing train or test pairs")
            for pair in train_pairs:
                if validate_grid(pair.get("input"), require_arc_colors=True) is None:
                    raise ValueError(f"ARC-AGI-2 puzzle {task_id!r} has invalid train input grid")
                if validate_grid(pair.get("output"), require_arc_colors=True) is None:
                    raise ValueError(f"ARC-AGI-2 puzzle {task_id!r} has invalid train output grid")
            group_id = f"arc2-{sp_tag}-{task_id}"
            total_tests = len(test_pairs)
            for test_idx, test_pair in enumerate(test_pairs):
                test_in = validate_grid(test_pair.get("input"), require_arc_colors=True)
                test_out = validate_grid(test_pair.get("output"), require_arc_colors=True)
                if test_in is None or test_out is None:
                    raise ValueError(f"ARC-AGI-2 puzzle {task_id!r} test[{test_idx}] has invalid grid")
                prompt = format_prompt(train_pairs, test_in)
                for attempt in range(1, ATTEMPTS + 1):
                    # Attempt 1 keeps the case ID this pair had when it was scored on one attempt.
                    case_id = f"{group_id}-t{test_idx}" + ("" if attempt == 1 else f"-a{attempt}")
                    yield generate.pair(
                        case_id,
                        prompt,
                        {"grid": test_out, "task_id": task_id, "test_index": test_idx, "band": f"t{total_tests}"},
                        group=group_id,
                        split=split_name,
                        data={
                            "task_id": task_id,
                            "test_index": test_idx,
                            "attempt": attempt,
                            "num_test_pairs": total_tests,
                            "num_train_pairs": len(train_pairs),
                            "input_shape": [len(test_in), len(test_in[0])],
                        },
                    )


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """`ARCScorer.score_task` for one attempt: its parsed answer equals the test output."""
    text = output.get("text") if isinstance(output, Mapping) else None
    parsed = parse_answer(text) if isinstance(text, str) else None
    expected = answer["grid"] if isinstance(answer, Mapping) else answer
    hit = float(isinstance(parsed, list) and parsed != [] and parsed == expected)
    return {"exact_grid": hit, "score": hit, "valid_grid": float(isinstance(parsed, list))}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    return FunctionSolver(
        name="arc-agi-2-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": json.dumps(answers[case.id]["grid"])}),
    )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, GradedRecord]) -> dict[str, float]:
    """ARC Prize score: mean over tasks of the fraction of test pairs solved by any of the 2 attempts.

    Only tasks whose every attempt was measured count: upstream scores a failed attempt 0, BenchRunner
    keeps it unmeasured, so a task with one is left out rather than scored low.
    """
    solved: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    pairs_in_task: dict[str, int] = {}
    for c in cases:
        data = c.payload.get("data", {})
        task = str(data["task_id"])
        pairs_in_task[task] = int(data["num_test_pairs"])
        solved[task][int(data["test_index"])].append(float(records[c.id].metrics["exact_grid"]))
    task_scores = [
        sum(any(v >= 1.0 for v in by_pair[i]) for i in range(pairs_in_task[task])) / pairs_in_task[task]
        for task, by_pair in solved.items()
        if all(len(by_pair.get(i, ())) == ATTEMPTS for i in range(pairs_in_task[task]))
    ]
    if not task_scores:
        return {}
    return {"score": sum(task_scores) / len(task_scores)}


SCORER_NOTE = (
    "ARC Prize harness (arcprize/arc-agi-benchmarking): 2 attempts per test pair (cases -t<i> and -t<i>-a2, same "
    "prompt); the headline is the `score` summary, the mean over tasks of the fraction of test pairs solved by "
    "either attempt, computed over tasks whose attempts were all measured. `exact_grid` is one attempt's verdict. "
    "Departures: upstream re-asks the model (2 retries) when a response cannot be parsed and scores a still-null "
    "attempt 0; here the single response is scored (unparseable = 0) and an unmeasured attempt removes its task "
    "from `score`. Provider-side settings (model kwargs, reasoning effort) are the solver's."
)

BENCHMARK = Benchmark(
    name="arc_agi_2",
    kind=TaskKind.GENERATE,
    read=read,
    grade=grade,
    metric="exact_grid",
    sources=SOURCES,
    licence="Apache-2.0",
    area="Formal systems",
    mission="Solve the ARC-AGI-2 puzzle in the prompt.",
    summary=summary,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="arcprize/arc-agi-benchmarking",
        commit=HARNESS_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=HARNESS_COMMIT,
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    gold_solver=gold_solver,
    preserve_groups=True,
    # Answers are coerced by pydantic exactly as upstream's `Attempt` model does.
    grading_revision=f"pydantic=={pydantic.VERSION}",
)
