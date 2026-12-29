"""Upstream-fidelity golden vectors for spider, bigcodebench, ds1000 and bfcl.

Each `tests/fixtures/upstream_fidelity/<benchmark>.jsonl` holds verdicts produced by the benchmark's official
evaluator on probes built from the real ingested data; these tests replay them through BenchRunner's grader.
Vectors that need pinned artefacts too large to commit (Spider's SQLite databases) run against the checkout's
`local/data` and skip when it has not been ingested; synthetic tests cover the same rules without it.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import sqlite3
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path

import pytest

from benchrunner import dataset, grades
from benchrunner.dataset import Case
from benchrunner.sets import bfcl, bigcodebench, ds1000, spider
from benchrunner.types import Misconfigured, ScoringError, Status

FIXTURES = Path(__file__).parent / "fixtures" / "upstream_fidelity"
REPO_DATA = Path(__file__).resolve().parent.parent / "local" / "data"


def _vectors(name: str) -> tuple[dict, list[dict]]:
    header, *rows = [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return header, rows


# -- spider ----------------------------------------------------------------------------------------

SPIDER_HEADER, SPIDER_ROWS = _vectors("spider")


def _spider_ready() -> bool:
    raw = REPO_DATA / "spider" / "raw"
    return (
        all((raw / name).is_file() for name in (spider.DATA_ZIP, spider.PUNKT_ZIP, spider.TABLES_FILE))
        and (REPO_DATA / "spider" / "key.jsonl").is_file()
    )


def test_spider_vectors_header_matches_pin():
    pin = spider.BENCHMARK.upstream
    assert (SPIDER_HEADER["upstream_repo"], SPIDER_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert SPIDER_HEADER["evidence"] == "executed"
    assert spider.BENCHMARK.metric == "exec"


@pytest.fixture(scope="module")
def spider_key() -> Mapping[str, dict]:
    if not _spider_ready():
        pytest.skip("spider is not ingested with its pinned databases in local/data")
    return dataset.key(REPO_DATA / "spider")


@pytest.mark.parametrize("row", SPIDER_ROWS, ids=[r["id"] for r in SPIDER_ROWS])
def test_spider_grade_reproduces_upstream_evaluate(row, spider_key):
    response = row["response"] if "response" in row else "```sql\n" + "".join(t * n for t, n in row["response_parts"]) + "\n```"
    case = Case(id=row["case_id"], payload={"prompt": ""})
    with dataset.using_data_dir(REPO_DATA):
        got = spider.grade(case, {"text": response}, spider_key[row["case_id"]])
    assert (got["exec"], got["exact"]) == (row["exec"], row["exact"])
    assert got["score"] == got["exec"]


_PUNKT_FILES = ("collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab")

_SPIDER_DB = """
CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, singer_id INTEGER REFERENCES singer(singer_id), year INTEGER);
INSERT INTO singer VALUES (1, 'Ann', 'France', 30), (2, 'Bob', 'France', 41), (3, 'Cid', 'Peru', 25);
INSERT INTO concert VALUES (10, 1, 2014), (11, 1, 2015), (12, 3, 2015);
"""

_SPIDER_TABLES = [
    {
        "db_id": "music",
        "table_names_original": ["singer", "concert"],
        "table_names": ["singer", "concert"],
        "column_names_original": [
            [-1, "*"],
            [0, "singer_id"],
            [0, "name"],
            [0, "country"],
            [0, "age"],
            [1, "concert_id"],
            [1, "singer_id"],
            [1, "year"],
        ],
        "column_names": [
            [-1, "*"],
            [0, "singer id"],
            [0, "name"],
            [0, "country"],
            [0, "age"],
            [1, "concert id"],
            [1, "singer id"],
            [1, "year"],
        ],
        "column_types": ["text", "number", "text", "text", "number", "number", "number", "number"],
        "primary_keys": [1, 5],
        "foreign_keys": [[6, 1]],
    }
]


def write_spider_raw(raw: Path, dbs: Mapping[str, str], tables: list[dict]) -> None:
    """Stand-ins for the pinned artefacts: SQLite databases zipped as in spider_data.zip, and an empty Punkt model."""
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / spider.DATA_ZIP, "w") as zf:
        for db_id, script in dbs.items():
            path = raw / f"{db_id}.sqlite"
            con = sqlite3.connect(path)
            con.executescript(script)
            con.commit()
            con.close()
            zf.write(path, f"spider_data/database/{db_id}/{db_id}.sqlite")
            zf.writestr(f"spider_data/database/{db_id}/schema.sql", script)
            path.unlink()
    with zipfile.ZipFile(raw / spider.PUNKT_ZIP, "w") as zf:
        for name in _PUNKT_FILES:
            zf.writestr(f"punkt_tab/english/{name}", "")
    (raw / spider.TABLES_FILE).write_text(json.dumps(tables), encoding="utf-8")


@pytest.fixture
def spider_music(tmp_path):
    write_spider_raw(tmp_path / "spider" / "raw", {"music": _SPIDER_DB}, _SPIDER_TABLES)
    with dataset.using_data_dir(tmp_path):
        yield lambda pred, gold: spider.grade(
            Case(id="spider-music-0", payload={"prompt": ""}), {"text": pred}, {"query": gold, "db_id": "music"}
        )


@pytest.mark.slow
def test_spider_execution_and_exact_set_match_follow_upstream_rules(spider_music):
    grade = spider_music
    gold = "SELECT name , age FROM singer WHERE country = 'France' AND age > 35"
    # Set semantics: column order, AND order and DISTINCT do not matter (execution compares bags up to column permutation).
    assert grade("SELECT DISTINCT age, name FROM singer WHERE age > 35 AND country = 'France'", gold) == {
        "score": 1.0,
        "exec": 1.0,
        "exact": 1.0,
    }
    # Values: exact set match ignores them, execution does not.
    assert grade("SELECT name , age FROM singer WHERE country = 'Peru' AND age > 35", gold) == {"score": 0.0, "exec": 0.0, "exact": 1.0}
    # A different query with the same denotation passes execution only.
    assert grade("SELECT name, age FROM singer WHERE singer_id = 2", gold) == {"score": 1.0, "exec": 1.0, "exact": 0.0}
    # Upstream quirk: LIMIT always parses as 1, so only execution sees a different limit.
    ordered = "SELECT name FROM singer ORDER BY age DESC LIMIT 1"
    assert grade("SELECT name FROM singer ORDER BY age DESC LIMIT 2", ordered) == {"score": 0.0, "exec": 0.0, "exact": 1.0}
    # ORDER BY in the gold makes row order matter.
    assert grade("SELECT name FROM singer ORDER BY age ASC", "SELECT name FROM singer ORDER BY age DESC")["exec"] == 0.0
    # Upstream quirk: every "value" substring of a prediction becomes "1".
    assert grade("SELECT count(*) FROM singer WHERE name = 'value'", "SELECT count(*) FROM singer WHERE name = '1'")["exec"] == 1.0
    # Upstream quirk: remove_distinct keeps only the first statement, so a trailing statement is ignored.
    assert grade("SELECT name, age FROM singer WHERE singer_id = 2; SELECT 1", gold)["exec"] == 1.0
    # Any empty denotation matches an empty gold denotation.
    assert grade("SELECT name FROM singer WHERE age > 99", "SELECT name FROM singer WHERE country = 'Chile'")["exec"] == 1.0
    # Read-only copies: a write statement errors and scores 0 (documented departure; upstream would execute it).
    assert grade("DELETE FROM singer", "SELECT name FROM singer WHERE country = 'Chile'")["exec"] == 0.0
    assert grade("```sql\nSELECT count(*) FROM concert\n```", "SELECT count(*) FROM concert")["exec"] == 1.0


@pytest.mark.parametrize("bad", [None, {}, {"text": None}, {"text": ""}, {"text": "  \n"}, {"text": "I cannot answer that."}])
def test_spider_empty_refused_and_malformed_outputs_score_zero(spider_music, bad):
    got = spider.grade(Case(id="spider-music-0", payload={"prompt": ""}), bad, {"query": "SELECT name FROM singer", "db_id": "music"})
    assert got == {"score": 0.0, "exec": 0.0, "exact": 0.0}


@pytest.mark.parametrize(
    "hostile",
    [
        "SELECT " + "(" * 500 + "1" + ")" * 500,
        "SELECT 1" + " " * 100_000,
        "SELECT " + ", ".join(["'a'"] * 4000),
        "SELECT " + "9" * 5000,
        "SELECT 'unterminated",
    ],
)
def test_spider_hostile_predictions_score_zero(spider_music, hostile):
    assert spider_music(hostile, "SELECT name FROM singer") == {"score": 0.0, "exec": 0.0, "exact": 0.0}


@pytest.mark.slow
def test_spider_runaway_query_is_stopped_by_upstream_timeout(spider_music):
    del spider_music
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT max(x) FROM c"
    assert spider._exec_match(endless, "SELECT count(*) FROM singer", "music", timeout=1) == 0.0


def test_spider_gold_failure_and_missing_artefacts_are_unmeasured(tmp_path, spider_music):
    with pytest.raises(ScoringError):
        spider_music("SELECT 1", "SELECT nope FROM missing_table")
    with dataset.using_data_dir(tmp_path / "empty"):
        with pytest.raises(Misconfigured):
            spider.check_ready()
        with pytest.raises(Misconfigured):
            spider.grade(Case(id="x", payload={}), {"text": "SELECT 1"}, {"query": "SELECT 1", "db_id": "music"})


# -- ds1000 ----------------------------------------------------------------------------------------

DS1000_HEADER, DS1000_ROWS = _vectors("ds1000")


def test_ds1000_vectors_header_matches_pin():
    pin = ds1000.BENCHMARK.upstream
    assert (DS1000_HEADER["upstream_repo"], DS1000_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert DS1000_HEADER["evidence"] == "executed"
    assert pin.reviewed_at == pin.commit


@pytest.fixture(scope="module")
def ds1000_key() -> Mapping[str, dict]:
    if not (REPO_DATA / "ds1000" / "key.jsonl").is_file():
        pytest.skip("ds1000 is not ingested in local/data")
    return dataset.key(REPO_DATA / "ds1000")


@pytest.mark.parametrize("row", DS1000_ROWS, ids=[r["id"] for r in DS1000_ROWS])
def test_ds1000_grade_reproduces_upstream_check_correctness(row, ds1000_key):
    response = row["response"] if "response" in row else "".join(t * n for t, n in row["response_parts"])
    got = ds1000.grade(Case(id=row["case_id"], payload={"prompt": ""}), {"text": response}, ds1000_key[row["case_id"]])
    assert (got["passed"], got["timed_out"]) == (row["passed"], row["timed_out"])


_DS_CONTEXT = """
import numpy as np


def generate_test_case(test_case_id):
    return np.arange(4), np.arange(4) * 2


def exec_test(result, ans):
    np.testing.assert_array_equal(result, ans)
    return 1


exec_context = r\"\"\"
import numpy as np
a = test_input
[insert]
result = a * 2
\"\"\"


def test_execution(solution: str):
    code = exec_context.replace("[insert]", solution)
    test_input, expected_result = generate_test_case(1)
    test_env = {"test_input": test_input}
    exec(code, test_env)
    assert exec_test(test_env["result"], expected_result)
"""
_DS_KEY = {"code_context": _DS_CONTEXT, "reference_code": "a = a"}


@pytest.mark.parametrize(
    ("response", "passed"),
    [
        ("a = a", 1.0),
        ("```python\na = a\n```\nThat keeps `a`.", 1.0),
        ("<code>\na = a\n</code>", 1.0),
        ("a = a\n# SOLUTION END\na = None", 1.0),
        ("a = a\nEND SOLUTION\na = None", 1.0),
        # upstream keeps leading prose and indentation, and a language-less fence empties the answer
        ("Here you go:\n```python\na = a\n```", 0.0),
        ("    a = a", 0.0),
        ("```\na = None\n```", 1.0),
        ("a = None", 0.0),
        ("", 1.0),
    ],
)
def test_ds1000_postprocess_and_program_rules(response, passed):
    assert ds1000.grade(Case(id="x", payload={}), {"text": response}, _DS_KEY)["passed"] == passed


@pytest.mark.slow
def test_ds1000_timeout_and_environment_gaps(monkeypatch):
    monkeypatch.setattr(ds1000, "TIMEOUT_S", 2.0)
    assert ds1000.grade(Case(id="x", payload={}), {"text": "while True:\n    pass"}, _DS_KEY) == {
        "score": 0.0,
        "passed": 0.0,
        "timed_out": 1.0,
    }
    missing = {"code_context": "import benchrunner_absent_lib_xyz\n" + _DS_CONTEXT, "reference_code": "a = a"}
    with pytest.raises(ScoringError, match="benchrunner_absent_lib_xyz"):
        ds1000.grade(Case(id="x", payload={}), {"text": "a = a"}, missing)
    # A reference that fails on this host makes a failing response unmeasured, never 0.
    broken = {"code_context": _DS_CONTEXT, "reference_code": "a = a.NAN_missing_attribute"}
    with pytest.raises(ScoringError, match="reference solution fails"):
        ds1000.grade(Case(id="x", payload={}), {"text": "a = None"}, broken)
    assert ds1000.grade(Case(id="x", payload={}), {"text": "a = a"}, broken)["passed"] == 1.0


# -- bigcodebench ----------------------------------------------------------------------------------

BCB_HEADER, BCB_ROWS = _vectors("bigcodebench")


def test_bigcodebench_vectors_header_matches_pin():
    pin = bigcodebench.BENCHMARK.upstream
    assert (BCB_HEADER["upstream_repo"], BCB_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert BCB_HEADER["evidence"] == "executed"
    assert bigcodebench.BENCHMARK.metric == "passed"


@pytest.fixture(scope="module")
def bcb_key() -> Mapping[str, dict]:
    if not (REPO_DATA / "bigcodebench" / "key.jsonl").is_file():
        pytest.skip("bigcodebench is not ingested in local/data")
    key = dataset.key(REPO_DATA / "bigcodebench")
    if "complete_prompt" not in next(iter(key.values())):
        pytest.skip("bigcodebench in local/data predates the upstream prompt; re-ingest it")
    return key


@pytest.mark.parametrize("row", BCB_ROWS, ids=[r["id"] for r in BCB_ROWS])
def test_bigcodebench_grade_reproduces_upstream_untrusted_check(row, bcb_key):
    got = bigcodebench.grade(Case(id=row["case_id"], payload={"prompt": ""}), {"text": row["response"]}, bcb_key[row["case_id"]])
    assert (got["passed"], got["timed_out"]) == (row["passed"], row["timed_out"])


def _upstream_code_extract(text: str) -> str:
    """bigcodebench/sanitize.py::code_extract @ 09dd993, verbatim: the quadratic search BenchRunner's version prunes."""
    lines = text.split("\n")
    longest_line_pair = (0, 0)
    longest_so_far = 0

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            current_lines = "\n".join(lines[i : j + 1])
            try:
                ast.parse(current_lines)
            except (SyntaxError, MemoryError):
                continue
            current_length = sum(1 for line in lines[i : j + 1] if line.strip())
            if current_length > longest_so_far:
                longest_so_far = current_length
                longest_line_pair = (i, j)

    return "\n".join(lines[longest_line_pair[0] : longest_line_pair[1] + 1])


def test_bigcodebench_code_extract_matches_upstream_search_on_random_texts():
    namespace: dict = {}
    exec(bigcodebench._SANITIZE_SOURCE, namespace)  # BenchRunner's own harness source, as the sandbox runs it
    ours = namespace["code_extract"]
    pool = [
        "",
        "   ",
        "x = 1",
        "def f():",
        "    return 1",
        "  y = 2",
        "if x:",
        "else:",
        "pass",
        "Here is code:",
        "```python",
        "```",
        "print(f())",
        "(",
        ")",
        "class A:",
        "    pass",
        "import os",
        "# note",
    ]
    rng = random.Random(1234)
    for _ in range(1500):
        text = "\n".join(rng.choice(pool) for _ in range(rng.randint(0, 12)))
        assert ours(text) == _upstream_code_extract(text), text


_BCB_TASK = {
    "complete_prompt": 'import math\n\ndef task_func(x):\n    """Return the square root of x."""\n',
    "canonical_solution": "    return math.sqrt(x)\n",
    "code_prompt": "import math\ndef task_func(x):\n",
    "entry_point": "task_func",
    "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_root(self):\n        self.assertEqual(task_func(9), 3.0)\n",
}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("response", "passed"),
    [
        ("```python\nimport math\ndef task_func(x):\n    return math.sqrt(x)\n```", 1.0),
        # upstream keeps the longest parseable span, then only the entry point and what it needs
        ("Sure.\ndef task_func(x):\n    return x ** 0.5\nThis uses a power.", 1.0),
        ("def helper():\n    return 3.0\ndef task_func(x):\n    return helper()\nprint(task_func(9))", 1.0),
        # no definition found: upstream falls back to the raw longest span, which calibration appends after
        # `code_prompt` + `pass`, so a bare body becomes the function's tail
        ("    return math.sqrt(x)", 1.0),
        ("    return x", 0.0),
        ("<think>\n```python\ndef task_func(x):\n    return 0\n```\n</think>\ndef task_func(x):\n    return math.sqrt(x)", 1.0),
        ("def task_func(x):\n    exit(0)", 0.0),
        ("", 0.0),
    ],
)
def test_bigcodebench_sanitize_and_calibration_rules(response, passed):
    got = bigcodebench.grade(Case(id="t", payload={}), {"text": response}, _BCB_TASK)
    assert (got["passed"], got["timed_out"]) == (passed, 0.0)


@pytest.mark.slow
def test_bigcodebench_timeout_and_unmeasured_environment_gaps(monkeypatch):
    monkeypatch.setattr(bigcodebench, "UNTRUSTED_TIMEOUT", 3.0)
    looping = "def task_func(x):\n    while True:\n        pass"
    assert bigcodebench.grade(Case(id="t", payload={}), {"text": looping}, _BCB_TASK) == {"score": 0.0, "passed": 0.0, "timed_out": 1.0}
    # A library the upstream evaluation image installs but this host lacks makes the response unmeasured.
    absent_here = sorted(m for m in bigcodebench.UPSTREAM_IMAGE_MODULES if __import__("importlib.util").util.find_spec(m) is None)
    if absent_here:
        uses = f"import {absent_here[0]}\nimport math\ndef task_func(x):\n    return math.sqrt(x) + 1"
        with pytest.raises(ScoringError, match=f"needs `{absent_here[0]}`"):
            bigcodebench.grade(Case(id="t", payload={}), {"text": uses}, _BCB_TASK)
    # A module no environment has is an ordinary failure, as upstream scores it.
    nowhere = "import benchrunner_absent_lib_xyz\ndef task_func(x):\n    return 3.0"
    assert bigcodebench.grade(Case(id="t", payload={}), {"text": nowhere}, _BCB_TASK)["passed"] == 0.0
    # A canonical solution that fails on this host leaves failing responses unmeasured, never 0.
    broken = dict(_BCB_TASK, canonical_solution="    return math.sqrt(x) + 1\n")
    with pytest.raises(ScoringError, match="canonical solution fails on this host"):
        bigcodebench.grade(Case(id="t", payload={}), {"text": "def task_func(x):\n    return 0"}, broken)


# -- bfcl ------------------------------------------------------------------------------------------

BFCL_HEADER, BFCL_ROWS = _vectors("bfcl")
BFCL_VERDICTS = [r for r in BFCL_ROWS if r["kind"] != "prompt"]
BFCL_PROMPTS = [r for r in BFCL_ROWS if r["kind"] == "prompt"]


def test_bfcl_vectors_header_matches_pin():
    pin = bfcl.BENCHMARK.upstream
    assert (BFCL_HEADER["upstream_repo"], BFCL_HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert BFCL_HEADER["scorer_symbol"] == pin.scorer_symbol
    assert BFCL_HEADER["evidence"] == "executed"
    assert {r["valid"] for r in BFCL_VERDICTS} == {0.0, 1.0}


@pytest.fixture(scope="module")
def bfcl_data() -> tuple[Mapping[str, Case], Mapping[str, dict]]:
    if not (REPO_DATA / "bfcl" / "key.jsonl").is_file():
        pytest.skip("bfcl is not ingested in local/data")
    key = dataset.key(REPO_DATA / "bfcl")
    if "functions" not in next(iter(key.values())):
        pytest.skip("bfcl in local/data predates the upstream checker; re-ingest it")
    return {c.id: c for c in dataset.cases(REPO_DATA / "bfcl", split=None)}, key


@pytest.mark.parametrize("row", BFCL_VERDICTS, ids=[r["id"] for r in BFCL_VERDICTS])
def test_bfcl_grade_reproduces_upstream_ast_checker(row, bfcl_data):
    cases, key = bfcl_data
    if "benchrunner" in row:  # upstream eval()s a non-literal expression here; BenchRunner leaves it unmeasured
        with pytest.raises(ScoringError, match="eval"):
            bfcl.grade(cases[row["case_id"]], {"text": row["response"]}, key[row["case_id"]])
        return
    got = bfcl.grade(cases[row["case_id"]], {"text": row["response"]}, key[row["case_id"]])
    assert (got["parsed"], got["ast_exact"]) == (row["parsed"], row["valid"])
    assert got["score"] == got["ast_exact"]


def test_bfcl_prompts_match_upstream_first_turn(bfcl_data):
    cases, _key = bfcl_data
    for row in BFCL_PROMPTS:
        assert hashlib.sha256(cases[row["case_id"]].payload["prompt"].encode()).hexdigest() == row["prompt_sha256"], row["case_id"]


_BFCL_FUNCS = [
    {
        "name": "geo.distance",
        "description": "Distance between two cities.",
        "parameters": {
            "type": "dict",
            "properties": {
                "origin": {"type": "string", "description": "Start city."},
                "hops": {"type": "integer", "description": "Stops."},
                "scale": {"type": "float", "description": "Scale."},
                "via": {"type": "array", "items": {"type": "string"}, "description": "Waypoints."},
                "unit": {"type": "string", "description": "Unit."},
            },
            "required": ["origin", "hops"],
        },
    },
    {
        "name": "geo.area",
        "description": "Area.",
        "parameters": {"type": "dict", "properties": {"city": {"type": "string", "description": "City."}}, "required": ["city"]},
    },
]
_BFCL_GT = [{"geo.distance": {"origin": ["New York, NY", "NYC"], "hops": [2], "scale": [1.5], "via": [["Boston"]], "unit": ["km", ""]}}]


def _bfcl(text: str, category: str = "simple", functions: list | None = None) -> dict[str, float]:
    funcs = functions if functions is not None else (_BFCL_FUNCS[:1] if category == "simple" else _BFCL_FUNCS)
    return bfcl.grade(Case(id="t", payload={}), {"text": text}, {"ground_truth": _BFCL_GT, "category": category, "functions": funcs})


@pytest.mark.parametrize(
    ("text", "parsed", "valid"),
    [
        ("[geo.distance(origin='New York, NY', hops=2, scale=1.5, via=['Boston'])]", 1.0, 1.0),
        # string values compare after removing spaces and ,./-_*^ and lowercasing; ints are accepted for floats
        ("geo.distance(origin='new-york ny', hops=2, scale=1.5, via=['BOSTON'], unit='KM')", 1.0, 1.0),
        ("`[geo.distance(origin='NYC', hops=(1 + 1), scale=3 / 2, via=['Boston'])]`", 1.0, 1.0),
        # a tuple is converted only for `tuple` parameters, so it fails an `array` one
        ("[geo.distance(origin='NYC', hops=2, scale=1.5, via=('Boston',))]", 1.0, 0.0),
        # a bare name is read as its string
        ("[geo.distance(origin=NYC, hops=2, scale=1.5, via=[Boston])]", 1.0, 1.0),
        # upstream's UnaryOp quirk negates the operand of any unary operator
        ("[geo.distance(origin='NYC', hops=+2, scale=1.5, via=['Boston'])]", 1.0, 0.0),
        ("[geo.distance(origin='NYC', hops=2.0, scale=1.5, via=['Boston'])]", 1.0, 0.0),
        ("[geo_distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]", 1.0, 0.0),
        ("[geo.distance('NYC', 2, 1.5, ['Boston'])]", 1.0, 0.0),
        ("[geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'], extra=1)]", 1.0, 0.0),
        (
            "[geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston']), geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]",
            1.0,
            0.0,
        ),
        # ast_parse strips every bracket and quote from both ends, so "[]" leaves nothing to parse
        ("[]", 0.0, 0.0),
        # only the function-call syntax decodes: fenced, prose-wrapped and JSON answers do not
        ("```python\n[geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]\n```", 0.0, 0.0),
        ("Sure: [geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]", 0.0, 0.0),
        ('[{"name": "geo.distance", "arguments": {"origin": "NYC", "hops": 2, "scale": 1.5, "via": ["Boston"]}}]', 0.0, 0.0),
        ("[geo.distance(origin='NYC', hops=x + 1, scale=1.5, via=['Boston'])]", 0.0, 0.0),
        ("[geo.distance(origin='NYC', hops=lambda: 2, scale=1.5, via=['Boston'])]", 0.0, 0.0),
        ("", 0.0, 0.0),
        ("<think>[geo.area(city='NYC')]</think>[geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]", 1.0, 1.0),
    ],
)
def test_bfcl_decoding_and_checker_rules(text, parsed, valid):
    got = _bfcl(text)
    assert (got["parsed"], got["ast_exact"]) == (parsed, valid)


def test_bfcl_multiple_checks_the_expected_function_only():
    assert _bfcl("[geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]", "multiple")["ast_exact"] == 1.0
    assert _bfcl("[geo.area(city='NYC')]", "multiple")["ast_exact"] == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "[geo.distance(origin='NYC', hops=9 ** 9 ** 9)]",
        "[geo.distance(origin='a' * 10 ** 9, hops=2)]",
        "[geo.distance(origin='%999999999d' % 1, hops=2)]",
        "[geo.distance(origin='NYC', hops=len + 1)]",
        "[geo.distance(origin='NYC', hops=" + " * ".join(["2 ** 499_999"] * 50) + ")]",
        "[geo.distance(origin=" + " + ".join(["'a' * 9_000_000"] * 50) + ", hops=2)]",
        "[geo.distance(origin='NYC', hops=(1 << 999_999) << 999_999)]",
    ],
)
def test_bfcl_unreproducible_eval_is_unmeasured_and_fast(text):
    start = time.monotonic()
    with pytest.raises(ScoringError):
        _bfcl(text)
    assert time.monotonic() - start < 1.0


@pytest.mark.parametrize(
    "text",
    [
        "[" * 5000 + "]" * 5000,
        "geo.distance(" + "x=[" * 300 + "]" * 300 + ")",
        "[geo.distance(origin='NYC', hops=2)]" * 20000,
        "(" * 100_000,
    ],
)
def test_bfcl_hostile_outputs_score_zero_in_linear_time(text):
    start = time.monotonic()
    assert _bfcl(text)["ast_exact"] == 0.0
    assert time.monotonic() - start < 5.0


def test_bfcl_checker_exception_is_unmeasured():
    # upstream's simple_function_checker indexes `items` of every array parameter; without it upstream's run aborts
    funcs = [
        {
            **_BFCL_FUNCS[0],
            "parameters": {
                **_BFCL_FUNCS[0]["parameters"],
                "properties": {**_BFCL_FUNCS[0]["parameters"]["properties"], "via": {"type": "array"}},
            },
        }
    ]
    with pytest.raises(ScoringError, match="ast_checker raises"):
        _bfcl("[geo.distance(origin='NYC', hops=2, scale=1.5, via=['Boston'])]", functions=funcs)


def test_bfcl_gold_solver_and_summary_use_recorded_metrics():
    answers = {
        "simple_1": {"ground_truth": [{"distance": _BFCL_GT[0]["geo.distance"]}], "category": "simple", "functions": _BFCL_FUNCS[:1]},
        "multiple_1": {"ground_truth": _BFCL_GT, "category": "multiple", "functions": _BFCL_FUNCS},
    }
    solver = bfcl.gold_solver(answers)
    cases = [Case(id=cid, payload={}) for cid in answers]
    for c in cases:
        assert bfcl.grade(c, solver.generate_fn(c, Path(".")).output, answers[c.id])["ast_exact"] == 1.0
    records = {
        "simple_1": grades.GradedRecord(case="simple_1", status=Status.ANSWERED, metrics={"score": 1.0, "ast_exact": 1.0, "parsed": 1.0}),
        "multiple_1": grades.GradedRecord(
            case="multiple_1", status=Status.ANSWERED, metrics={"score": 0.0, "ast_exact": 0.0, "parsed": 1.0}
        ),
    }
    assert bfcl.summary(cases, answers, records) == {"simple": 1.0, "multiple": 0.0}


def test_bfcl_prompt_is_upstream_system_prompt_folded_into_the_user_turn():
    question = [[{"role": "user", "content": "How far is NYC from Boston?"}]]
    prompt = bfcl.build_prompt(question, _BFCL_FUNCS[:1], "simple")
    doc = [{**_BFCL_FUNCS[0], "description": "Distance between two cities. Note that the provided function is in Python 3 syntax."}]
    assert prompt == bfcl.DEFAULT_SYSTEM_PROMPT.format(functions=doc) + "\n\nHow far is NYC from Boston?"
    assert _BFCL_FUNCS[0]["description"] == "Distance between two cities."
