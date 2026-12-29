"""AGIEval (English multiple choice): LSAT, SAT, AQuA-RAT and LogiQA exam questions, 8 upstream tasks.

Upstream: Zhong et al. / Microsoft Research 2023, `ruixiangcui/AGIEval` @
`84ab72d94318290aad2e4ec820d535a95a1f7552` (MIT), data v1.1. Evaluator of record:
`post_process_and_evaluation.py` (per-task accuracy and "average for English multi choice QA", the mean of
the 8 per-task accuracies, each first rounded to `{:.2%}`), `src/post_process.py::post_process` (few-shot,
English: `parse_few_shot_qa_single_answer`, regex `answer is .*?([A-G])` then the first capital A-F),
`src/evaluation.py::evaluate_single_sample` (prediction == label) and, for the prompt,
`src/dataset_loader.py::load_dataset` with `setting_name="few-shot"`, `chat_mode=True` (`combine_prompt`,
`concat_prompt_chat_mode`, `convert_few_shot`). The README leaderboard ("AGIEval-en few-shot") uses the
few-shot setting, so that is the protocol reproduced here. Code transcribed with attribution (MIT).

How the upstream decision rule maps onto a closed case:

- The 8 tasks are upstream's `english_qa_dataset_name_list`: aqua-rat, logiqa-en, lsat-ar, lsat-lr,
  lsat-rc, sat-math, sat-en and sat-en-without-passage (the SAT-En questions shown without their passage).
- Options keep upstream's order, so option `i` is letter `"ABCDEFG"[i]`; the shown option text drops the
  embedded `(A)` prefix, which upstream's prompt keeps (`data.upstream_messages` is the exact chat).
- `upstream_choice(text, n)` applies upstream's few-shot parse to a generation: one-hot on the parsed
  letter; `None` (decline) when nothing parses or the letter is beyond the options, both scored wrong.
- Headline: upstream's English average is a macro mean over tasks, so it is `summary["english_qa_average"]`;
  the plain mean of `correct` is the micro accuracy over the selected questions.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "84ab72d94318290aad2e4ec820d535a95a1f7552"
_BASE_URL = f"https://raw.githubusercontent.com/ruixiangcui/AGIEval/{COMMIT}/data"

EXAMS: tuple[tuple[str, str], ...] = (
    ("lsat-ar", "3b3e3fe09a07c695326adb82f38da0d67d5bbaadab41551f198c3102f1ea9dc8"),
    ("lsat-lr", "c6acb4d843db7b515da4d853e52bb8e6e5f776910f2e35a1805634db24bf94ea"),
    ("lsat-rc", "0eed491b3099d66b8110d4fabb98ce43285a6ac61ea5643285eec11b8abce202"),
    ("sat-math", "9cde4c0522b6196852a5562db6e72bf8817b4802822db0fc10013d1becdab3c3"),
    ("sat-en", "33fe87b32ff16ae7ba52b27bb398190b082253b3617a3eb9737005262ba12dd4"),
    ("aqua-rat", "cff42e946e6082dacb27285dae19cb4be98408ab760fe43c6c462e543be50572"),
    ("logiqa-en", "63d0e8efaca1944e7eac5037903650f92ca9c036155a66b4e95bf2aa06da1702"),
    ("sat-en-without-passage", "77eb57bb6f6f39466d5d169de5253e77755ef521ad6692f582307672affbf593"),
)
PROMPTS_FILE = "few_shot_prompts.csv"

SOURCES = (
    *(Source(file=f"{exam}.jsonl", url=f"{_BASE_URL}/v1_1/{exam}.jsonl", sha256=digest) for exam, digest in EXAMS),
    Source(file=PROMPTS_FILE, url=f"{_BASE_URL}/{PROMPTS_FILE}", sha256="1b8b97fc025107bab7a9c6bb273fb1ecd9d5c70a2b04db340f08677d0a45c54b"),
)


# -- upstream src/dataset_loader.py + src/post_process.py, transcribed (ruixiangcui/AGIEval @ 84ab72d, MIT) --
def demonstrations(prompts_csv: Path, exam: str) -> list[dict[str, str]]:
    """`combine_prompt(load_explanation=False, chat_mode=True)` + `concat_prompt_chat_mode`, as chat messages.

    Upstream drops demonstrations once the JSON-dumped messages pass 2,048 cl100k tokens; for these 8 tasks
    every demonstration fits (3 each, 5 for aqua-rat and sat-math), which the golden vectors pin.
    """
    skip_passage = exam == "sat-en-without-passage"
    column = "sat-en" if skip_passage else exam
    with open(prompts_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    col = header.index(column)
    contexts = [ast.literal_eval(rows[i][col]) for i in (1, 3, 5, 7, 9) if rows[i][col]]
    explanations = [rows[i][col] for i in (2, 4, 6, 8, 10) if rows[i][col]]
    messages: list[dict[str, str]] = []
    for idx, (con, _exp) in enumerate(zip(contexts, explanations, strict=False)):
        passage = con["passage"] if con["passage"] is not None and not skip_passage else ""
        options = con["options"] if con["options"] is not None else ""
        label = con["label"] if con["label"] is not None else ""
        question_input = (
            f"Problem {idx + 1}.   "
            + passage
            + " "
            + con["question"]
            + "\n"
            + "Choose from the following options:    "
            + " ".join(options)
            + "\n"
        )
        messages += [{"role": "user", "content": question_input}, {"role": "assistant", "content": f"The answer is therefore {label}"}]
    return messages


def upstream_messages(demos: Sequence[Mapping[str, str]], line: Mapping[str, Any]) -> list[dict[str, str]]:
    """`convert_few_shot(..., chat_mode=True)`: the demonstrations then the question as the next problem."""
    passage = line["passage"] if line["passage"] is not None else ""
    options = line["options"] if line["options"] is not None else ""
    question_input = (
        f"Problem {len(demos) // 2 + 1}.   "
        + passage
        + " "
        + line["question"]
        + "\n"
        + "Choose from the following options:    "
        + " ".join(options)
        + "\n"
    )
    return [*map(dict, demos), {"role": "user", "content": question_input}]


def parse_answer(string: str) -> str:
    """`post_process(dataset, "few-shot", prediction)` for English single-answer QA."""
    match = re.search("answer is .*?([A-G])", string)
    if match:
        return match.group(1)
    for c in string:
        if c in {"A", "B", "C", "D", "E", "F"}:
            return c
    return ""


def upstream_choice(text: str, n_options: int) -> list[float] | None:
    """One-hot on upstream's parsed letter, or None (decline) when it parses nothing or a letter beyond the options."""
    letter = parse_answer(text)
    index = "ABCDEFG".find(letter) if letter else -1
    if not 0 <= index < n_options:
        return None
    return [float(i == index) for i in range(n_options)]


# -- data ------------------------------------------------------------------------------------------------
def _strip_option_prefix(option: str, index: int) -> str:
    """Strip embedded `(A)`..`(E)` or index-matched `A?` / `A ` option-letter prefixes for display."""
    text = str(option).strip()
    letter = chr(ord("A") + index)
    cleaned = re.sub(rf"^(?:\([A-E]\)|{letter}[.)?:]|{letter}\s+)\s*", "", text)
    return cleaned.strip() or text


def _passage_group(exam: str, passage: str, fallback: str) -> str:
    norm = " ".join(passage.lower().split())
    if not norm:
        return fallback
    return f"{exam}-p-" + hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()


def _lines(raw: Path, exam: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (raw / f"{exam}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    sat_groups: dict[tuple[str, tuple[str, ...]], str] = {}
    for exam, _ in EXAMS:
        demos = demonstrations(raw / PROMPTS_FILE, exam)
        for idx, row in enumerate(_lines(raw, exam)):
            options = list(row["options"])
            label = str(row["label"]).strip().upper()
            ans_idx = "ABCDEFG".find(label)
            if len(label) != 1 or not 0 <= ans_idx < len(options):
                raise ValueError(f"AGIEval {exam}#{idx}: label {row['label']!r} does not name one of {len(options)} options")
            cid = f"agieval-{exam}-{idx:04d}"
            question = str(row["question"]).strip()
            passage = str(row.get("passage") or "").strip()
            if exam == "sat-en-without-passage":
                # The same SAT-En question with its passage must land in the same split.
                group = sat_groups[(question, tuple(options))]
            elif passage:
                group = _passage_group(exam, passage, cid)
            else:
                group = cid
            if exam == "sat-en":
                sat_groups[(question, tuple(options))] = group
            evidence, prompt = (passage, question) if passage else (question, "Which option is the correct answer?")
            yield closed.pair(
                cid,
                evidence,
                [(prompt, [_strip_option_prefix(opt, i) for i, opt in enumerate(options)], ans_idx)],
                group=group,
                band=exam,
                data={"exam": exam, "upstream_messages": upstream_messages(demos, row)},
                fixed=True,
            )


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Per-task accuracy and `english_qa_average`: the mean of the `{:.2%}`-rounded task accuracies (upstream quirk)."""
    by_exam: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is not None:
            by_exam[case.payload["data"]["exam"]].append(float(record.metrics["correct"]))
    if not by_exam:
        return {}
    accuracy = {exam: sum(hits) / len(hits) for exam, hits in sorted(by_exam.items())}
    out = {f"{exam}_accuracy": value for exam, value in accuracy.items()}
    out["english_qa_average"] = sum(float(f"{value:.2%}"[:-1]) for value in accuracy.values()) / len(accuracy) * 0.01
    return out


BENCHMARK = closed.benchmark(
    "agieval",
    read,
    area="General academic",
    mission="Select the single correct answer for the standardized exam question.",
    sources=SOURCES,
    licence="MIT",
    heldout=0.75,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="ruixiangcui/AGIEval",
        commit=COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=COMMIT,
        scorer_symbol="src/evaluation.py::evaluate_single_sample",
    ),
    scorer_note=(
        "Headline is summary `english_qa_average` (upstream's macro mean of the 8 English multiple-choice task "
        "accuracies, each rounded to 0.01% first); `correct` is upstream's per-question verdict (few-shot parse, "
        "prediction == label) and its plain mean is micro accuracy. A closed solver reproduces upstream's parse with "
        "`upstream_choice` on a generation from `data.upstream_messages` (few-shot chat setting of the README "
        "leaderboard). Not reproduced: upstream's retry of empty API replies (up to 4 rounds) is the solver's job."
    ),
)
