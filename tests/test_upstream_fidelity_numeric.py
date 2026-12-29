"""Upstream-fidelity golden vectors for the `numeric` group: scibench, finqa, medcalc.

Each fixture under `tests/fixtures/upstream_fidelity/` holds verdicts produced by executing the upstream
evaluator on probes built from the real pinned rows (see each header's `produced_by`). These tests replay every
probe through our grader and require the same verdict, and compare the prompt we render with the messages
upstream sent.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

import benchrunner as br
from benchrunner.dataset import Case
from benchrunner.sets import finqa, medcalc, scibench
from benchrunner.types import ScoringError

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
CASE = Case(id="probe", payload={"prompt": ""})


def _load(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, *rows = (json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return header, rows


def _response(row: dict[str, Any]) -> str:
    if "response_parts" in row:
        return "".join(chunk * count for chunk, count in row["response_parts"])
    return row["response"]


@pytest.mark.parametrize("name", ["scibench", "finqa", "medcalc"])
def test_header_matches_the_upstream_pin(name: str) -> None:
    header, rows = _load(name)
    pin = br.BENCHMARKS[name].upstream
    assert (header["upstream_repo"], header["upstream_commit"], header["evidence"]) == (pin.repo, pin.commit, "executed")
    assert header["scorer_symbol"] == pin.scorer_symbol
    assert rows


# -- scibench -------------------------------------------------------------------------------------------------


def test_scibench_reproduces_every_upstream_verdict() -> None:
    _, rows = _load("scibench")
    probes = [row for row in rows if row["kind"] != "prompt"]
    assert len(probes) > 500
    mismatches = []
    for row in probes:
        started = time.perf_counter()
        got = scibench.grade(CASE, {"text": _response(row)}, {"answer_number": row["answer_number"], "unit": row["unit"]})
        assert time.perf_counter() - started < 1.0, row["id"]
        if got != {"numeric_tol": float(row["upstream_correct"])}:
            mismatches.append((row["id"], got, row["upstream_correct"]))
    assert not mismatches
    # Both verdicts are represented for the scale-convention probes the old adapter inverted.
    kinds = {(row["kind"], row["upstream_correct"]) for row in probes}
    assert {("sci_times", True), ("raw_mantissa", False), ("unit_in_box", True), ("no_box", False), ("x1.052", True)} <= kinds


def test_scibench_prompt_is_upstreams_system_and_user_turn() -> None:
    _, rows = _load("scibench")
    prompts = [row for row in rows if row["kind"] == "prompt"]
    assert len(prompts) >= 20
    for row in prompts:
        assert scibench.render_prompt(row["problem_text"], row["unit"]) == row["system"].strip() + "\n\n" + row["user"], row["id"]


def test_scibench_read_pins_splits_and_keeps_the_key_out_of_the_prompt(tmp_path: Path) -> None:
    _, rows = _load("scibench")
    prompts = {row["id"]: row for row in rows if row["kind"] == "prompt"}
    raw = tmp_path / "raw"
    raw.mkdir()
    for book, _, _ in scibench.TEXTBOOKS:
        rows_for_book = [
            {"problem_text": row["problem_text"], "unit": row["unit"], "answer_number": "1.5"}
            for key, row in sorted(prompts.items())
            if key.split("-")[1] == book
        ]
        (raw / f"{book}.json").write_text(json.dumps(rows_for_book), encoding="utf-8")
    items = list(scibench.read(raw))
    assert len(items) == len(prompts)
    for item in items:
        book, idx = item.id.split("-")[1], int(item.id.split("-")[2])
        assert item.split == ("dev" if idx in scibench._DEV_INDICES[book] else "heldout")
        assert set(item.answer) == {"answer_number", "unit"}
        assert item.data == {"textbook": book, "subject": dict((b, s) for b, s, _ in scibench.TEXTBOOKS)[book]}
    # A unit that carries a power of ten is shown without it, as upstream does (the gold then becomes absolute).
    scaled = scibench.render_prompt("Find E.", "$10^{-19} \\mathrm{~J}$")
    assert scaled.endswith("Q: Find E. The unit of the answer is \\mathrm{~J}$.\nA: The answer is")
    assert scibench.scaled_gold("3.52", "$10^{-19} \\mathrm{~J}$") == str(3.52 * 10**-19.0)


def test_scibench_gold_solver_reaches_every_upstream_scorable_gold() -> None:
    answers = {
        "ok": {"answer_number": "3.52", "unit": "$10^{-19} \\mathrm{~J}$"},
        "plain": {"answer_number": " 6.6", "unit": " $\\mathrm{~m}$"},
        "comma": {"answer_number": "89,034.79", "unit": " $"},
    }
    solver = scibench.gold_solver(answers)
    got = {cid: scibench.grade(CASE, solver.solve_generate(Case(id=cid, payload={"prompt": ""}), data_root=Path(".")).output, ans) for cid, ans in answers.items()}
    # Upstream `equiv` cannot parse the comma gold (`float('89,034.79')`), so nothing scores on it.
    assert got == {"ok": {"numeric_tol": 1.0}, "plain": {"numeric_tol": 1.0}, "comma": {"numeric_tol": 0.0}}


# -- finqa ----------------------------------------------------------------------------------------------------


def test_finqa_reproduces_every_pixiu_verdict() -> None:
    _, rows = _load("finqa")
    probes = [row for row in rows if row["kind"] != "prompt"]
    assert len(probes) > 300
    got = {row["id"]: finqa.grade(CASE, {"text": _response(row)}, {"answer": row["answer"]})["exact_match"] for row in probes}
    assert got == {row["id"]: row["upstream_acc"] for row in probes}
    assert {row["upstream_acc"] for row in probes if row["kind"] == "gold_ws"} == {1.0}
    assert {row["upstream_acc"] for row in probes if row["kind"] in ("sentence", "pct_sign", "gold_zwsp")} == {0.0}


def test_finqa_prompt_is_pixius_query_verbatim(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    _, rows = _load("finqa")
    prompts = [row for row in rows if row["kind"] == "prompt"]
    assert prompts
    filler = {"id": "filler", "query": "Context: x\nQuestion: y\nAnswer:", "answer": "0.0", "text": "y"}
    for tag, file in (("valid", finqa.VALID_FILE), ("test", finqa.TEST_FILE)):
        table = [
            {"id": row["case_id"].split("-", 2)[2], "query": row["query"], "answer": row["answer"], "text": ""}
            for row in prompts
            if row["case_id"].startswith(f"finqa-{tag}-")
        ]
        pq.write_table(pa.Table.from_pylist(table or [filler]), tmp_path / file)
    items = {item.id: item for item in finqa.read(tmp_path)}
    for row in prompts:
        assert items[row["case_id"]].prompt == row["upstream_ctx"]
        assert items[row["case_id"]].answer == {"answer": row["answer"]}


# -- medcalc --------------------------------------------------------------------------------------------------


def _medcalc_key(row: dict[str, Any]) -> dict[str, Any]:
    return {name: row[name] for name in ("calculator_id", "ground_truth", "lower_limit", "upper_limit")}


def test_medcalc_reproduces_every_upstream_verdict() -> None:
    _, rows = _load("medcalc")
    probes = [row for row in rows if row["kind"] != "prompt"]
    assert len(probes) > 2000
    assert {row["calculator_id"] for row in probes if row["kind"] == "gold_json"} >= set(medcalc.DATE_IDS | medcalc.WEEKS_DAYS_IDS)
    verdicts, extracted, refused = {}, {}, set()
    for row in probes:
        try:
            got = medcalc.grade(CASE, {"text": _response(row)}, _medcalc_key(row))["correct"]
        except ScoringError:
            refused.add(row["id"])
            continue
        verdicts[row["id"]] = "Correct" if got else "Incorrect"
        text = medcalc._WHITESPACE.sub(" ", _response(row))
        try:
            extracted[row["id"]] = medcalc.extract_answer(text, row["calculator_id"])
        except Exception as exc:  # upstream's own extract_answer raised on these too
            extracted[row["id"]] = f"EXC:{type(exc).__name__}"
    # Our refusals are exactly the probes recorded as unsupported (upstream would execute code we will not run).
    assert refused == {row["id"] for row in probes if row["ours"] == "unsupported"}
    assert verdicts == {row["id"]: row["upstream_status"] for row in probes if row["ours"] == "verdict"}
    for row in probes:
        upstream = row.get("upstream_extracted") or "".join(chunk * count for chunk, count in row["upstream_extracted_parts"])
        if row["id"] in extracted and not upstream.startswith("EXC:"):
            assert extracted[row["id"]] == upstream, row["id"]
    # Every pinned row's gold, in the JSON upstream asks for, is Correct upstream.
    assert {row["upstream_status"] for row in probes if row["kind"] == "gold_json"} == {"Correct"}
    assert sum(row["kind"] == "gold_json" for row in probes) == 1100


@pytest.mark.parametrize(
    ("calculator_id", "build"),
    [
        (4, lambda n: '{"answer": "' + "9" * n + '"}'),  # (\d+) out of, -?\d+(, ?-?\d+)+, findall
        (4, lambda n: '{"answer": "' + "9" * n + ' out"}'),
        (4, lambda n: '{"answer": "' + "1," * n + 'x"}'),
        (4, lambda n: '{"answer": "' + "1, " * n + '1"}'),
        (2, lambda n: '{"answer": "' + "9" * n + ' mL"}'),  # \s*mL/min/1.73 and %-findall backtracking
        (2, lambda n: '{"answer": "' + "1." * n + '%"}'),
        (2, lambda n: '{"answer": "' + "str(" * n + '"}'),  # str\((.*)\) without a closing parenthesis
        (2, lambda n: '"answer": ' * n + "7"),  # [Aa]nswer":\s*(.*?)\} without a closing brace
        (2, lambda n: '{"answer": "' + "-" * n + '7"}'),
        (69, lambda n: '{"answer": "1' + "' " * n + 'x 23"}'),  # spaces left by quote removal
        (2, lambda n: '{"answer": "str(' + "+".join(["1"] * (n // 100)) + ')"}'),
    ],
)
def test_medcalc_grades_hostile_replies_in_linear_time(calculator_id: int, build: Any) -> None:
    key = {"calculator_id": calculator_id, "ground_truth": "5", "lower_limit": "5", "upper_limit": "5"}
    if calculator_id == 69:
        key = {**key, "ground_truth": "('2 weeks', '3 days')", "lower_limit": "x", "upper_limit": "x"}
    timings = []
    for n in (20_000, 200_000):
        reply = build(n)
        start = time.perf_counter()
        with contextlib.suppress(ScoringError):
            medcalc.grade(CASE, {"text": reply}, key)
        timings.append(time.perf_counter() - start)
    assert timings[1] < 2.0, timings
    assert timings[1] < 40 * max(timings[0], 1e-3), timings  # ~10x the input, not ~100x the time


def test_medcalc_refuses_what_it_will_not_execute_instead_of_scoring_it() -> None:
    key = {"calculator_id": 2, "ground_truth": "5", "lower_limit": "4.75", "upper_limit": "5.25"}
    # The last one reaches check_correctness's eval, which has the full builtins upstream.
    for expression in ("9**9**9", "().__class__", "(lambda: 5)()", "1 is 1", "'%999999999d' % 5", "[5] * 10**9", "'eval(5)'"):
        with pytest.raises(ScoringError, match="cannot reproduce upstream"):
            medcalc.grade(CASE, {"text": '{"answer": "str(' + expression + ')"}'}, key)
    # What upstream's namespace resolves is evaluated, its quirks included: "^" is "**", every "g" is deleted (so
    # math.log is math.lo, an AttributeError), and the second eval can read check_correctness's locals.
    assert medcalc.grade(CASE, {"text": '{"answer": "str(round(25^0.5, 2))"}'}, key) == {"correct": 1.0}
    assert medcalc.grade(CASE, {"text": '{"answer": "str(eval(5))"}'}, key) == {"correct": 0.0}  # no builtins: NameError
    assert medcalc.grade(CASE, {"text": '{"answer": "str(math.exp(math.log(5)))"}'}, key) == {"correct": 0.0}
    assert medcalc.grade(CASE, {"text": '{"answer": "str(\'float(upper_limit)\')"}'}, key) == {"correct": 1.0}


def test_medcalc_prompt_is_upstreams_zero_shot(tmp_path: Path) -> None:
    run_py = tmp_path / "run.py"
    run_py.write_text(
        "import torch\n\ndef zero_shot(note, question):\n    system_msg = 'S {x}'\n"
        "    user_temp = f'N:{note}|Q:{question}|{{\"answer\": str(a)}}'\n    return system_msg, user_temp\n",
        encoding="utf-8",
    )
    system, parts = medcalc.zero_shot_template(run_py)
    assert medcalc.render_prompt(system, parts, note="n\n", question="q") == 'S {x}\n\nN:n\n|Q:q|{"answer": str(a)}'
    # The real prompts: upstream's zero_shot rendered by upstream for 13 pinned rows, stored as digests (CC BY-SA).
    _, rows = _load("medcalc")
    digests = {row["row"]: row["upstream_prompt_sha256"] for row in rows if row["kind"] == "prompt"}
    assert len(digests) >= 10
    raw = Path(os.environ.get("BENCHRUNNER_DATA_DIR", Path(__file__).parents[1] / "local" / "data")) / "medcalc" / "raw"
    if not all((raw / src.file).is_file() for src in medcalc.SOURCES):
        pytest.skip("medcalc raw sources not fetched; prompt digests checked only where the pinned data exists")
    items = {int(item.id.split("-")[1]): item for item in medcalc.read(raw)}
    assert {n: hashlib.sha256(items[n].prompt.encode("utf-8")).hexdigest() for n in digests} == digests
