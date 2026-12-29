"""Spider 1.0 (Text-to-SQL): the 1,034-question validation (dev) set across 20 SQLite databases.

Upstream: Yu et al. EMNLP 2018 (`xlangai/spider` validation parquet, identical to `dev_gold.sql`; schemas
from the official `tables.json`, CC-BY-SA-4.0). Prompts render each database's table/column/PK/FK DDL with
no gold SQL; cases are grouped by `db_id` so no database spans `dev` and `heldout`.

Evaluator of record: `taoyds/test-suite-sql-eval` @ e97acc546ecbee8fa27fa8dbf025ef61493a876c (Apache-2.0),
the official Spider evaluator since Oct 2020, run as its README prescribes for systems that predict values:
`evaluation.py --etype all` without `--plug_value` and without `--keep_distinct`. For every prediction it
reports two per-item accuracies whose plain means are its "all" column:

- `exec` ("Execution with Values", the leaderboard's ranking metric): `exec_eval.py::eval_exec_match`,
  executing gold and prediction on every `*.sqlite` file in the database's directory and comparing
  denotations as bags of rows up to column permutation (ordered when the gold has `ORDER BY`).
- `exact` ("Exact Set Match without Values"): `evaluation.py::Evaluator.eval_exact_match` over the
  `process_sql.py::get_sql` parse, with values and `DISTINCT` disabled and foreign keys canonicalised.

Both are transcribed below from `evaluation.py`, `exec_eval.py`, `process_sql.py` and `parse.py` at that
commit (Apache-2.0, attribution kept), quirks included: every "value" substring of a prediction becomes "1",
`LIMIT` always parses as 1, `remove_distinct` keeps only the first statement, the schema comes from the
SQLite file, and `nltk.word_tokenize` (Punkt sentence split, which matters: `T1.*` splits a "sentence")
tokenises. The original Spider dev databases come from the official `spider_data.zip` and Punkt's
English model from `nltk/nltk_data`, both pinned at ingest.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import io
import json
import re
import secrets
import sqlite3
import sys
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .. import dataset, sandbox, score
from ..dataset import Case, Source
from ..declarative import QAItem, qa_benchmark, read_records
from ..types import CleanupStatus, FunctionSolver, Misconfigured, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin
from ._code_utils import extract_code, extract_output_text, strip_thinking
from ._scorer_deps import require_scorer_modules, scorer_module

COMMIT = "0c350918f3f29ec754f1181c65cdce76cd6c133c"
TABLES_COMMIT = "b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c"
EVAL_REPO = "taoyds/test-suite-sql-eval"
EVAL_COMMIT = "e97acc546ecbee8fa27fa8dbf025ef61493a876c"
NLTK_DATA_COMMIT = "4f15a3d89eefe9748ec1c05be495d91289197155"
VAL_FILE = "validation-00000-of-00001.parquet"
TABLES_FILE = "tables.json"
DATA_ZIP = "spider_data.zip"
PUNKT_ZIP = "punkt_tab.zip"
_DB_PREFIX = "spider_data/database/"

SOURCES = (
    Source(
        file=VAL_FILE,
        url=f"https://huggingface.co/datasets/xlangai/spider/resolve/{COMMIT}/spider/{VAL_FILE}",
        sha256="c3e2a46303899a2d4afe3f6a3a62e59f8d589f241b3cbfb52356479b1f054888",
    ),
    Source(
        file=TABLES_FILE,
        url=f"https://raw.githubusercontent.com/taoyds/spider/{TABLES_COMMIT}/evaluation_examples/examples/{TABLES_FILE}",
        sha256="61bb20aa401f03164e2d7f3b16509b7b5f79cc9c943ca7bd159046df1159e2ed",
    ),
    # 205,800,266 bytes: the official Spider 1.0 release (Google Drive id linked from yale-lily.github.io/spider);
    # only the 20 dev databases under spider_data/database/ (106 MB uncompressed, 104 MB of it wta_1) are read.
    Source(
        file=DATA_ZIP,
        url="https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t",
        sha256="00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b",
    ),
    # 4,319,076 bytes: Punkt models for `nltk.word_tokenize`, which upstream's process_sql.tokenize calls.
    Source(
        file=PUNKT_ZIP,
        url=f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_COMMIT}/packages/tokenizers/{PUNKT_ZIP}",
        sha256="e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    ),
)


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


GRADING_REVISION = (
    f"{EVAL_REPO}@{EVAL_COMMIT};sqlparse=={_dist_version('sqlparse')};nltk=={_dist_version('nltk')};"
    f"sqlite=={sqlite3.sqlite_version};punkt_tab@{NLTK_DATA_COMMIT}"
)


# ---------------------------------------------------------------------------------------------------
# Prompt (Spider ships no LLM prompt: this schema rendering is BenchRunner's own).
# ---------------------------------------------------------------------------------------------------


def format_db_schema(schema: Mapping[str, Any]) -> str:
    """Render a Spider `tables.json` entry as clean SQL `CREATE TABLE` DDL + foreign key notes."""
    table_names = list(schema["table_names_original"])
    col_entries = list(schema["column_names_original"])
    col_types = list(schema["column_types"])

    pk_set: set[int] = set()
    for pk in schema.get("primary_keys") or ():
        if isinstance(pk, list | tuple):
            pk_set.update(int(x) for x in pk)
        else:
            pk_set.add(int(pk))

    cols_by_table: dict[int, list[tuple[int, str, str]]] = {i: [] for i in range(len(table_names))}
    col_lookup: dict[int, tuple[str, str]] = {}
    for col_idx, pair in enumerate(col_entries):
        tbl_idx, col_name = int(pair[0]), str(pair[1])
        if tbl_idx < 0:
            continue
        ctype = str(col_types[col_idx]) if col_idx < len(col_types) else "text"
        cols_by_table.setdefault(tbl_idx, []).append((col_idx, col_name, ctype))
        if 0 <= tbl_idx < len(table_names):
            col_lookup[col_idx] = (str(table_names[tbl_idx]), col_name)

    blocks: list[str] = []
    for tbl_idx, tbl_name in enumerate(table_names):
        col_lines: list[str] = []
        for col_idx, col_name, ctype in cols_by_table.get(tbl_idx, ()):
            pk_suffix = " PRIMARY KEY" if col_idx in pk_set else ""
            col_lines.append(f"  {col_name} {ctype}{pk_suffix}")
        body = ",\n".join(col_lines)
        blocks.append(f"CREATE TABLE {tbl_name} (\n{body}\n);")

    fk_lines: list[str] = []
    for fk in schema.get("foreign_keys") or ():
        if isinstance(fk, list | tuple) and len(fk) == 2:
            src = col_lookup.get(int(fk[0]))
            dst = col_lookup.get(int(fk[1]))
            if src and dst:
                fk_lines.append(f"-- {src[0]}.{src[1]} = {dst[0]}.{dst[1]}")
    if fk_lines:
        blocks.append("-- Foreign Keys:\n" + "\n".join(fk_lines))

    return "\n\n".join(blocks)


def _format_prompt(db_id: str, schema_ddl: str, question: str) -> str:
    return (
        f"Database: {db_id}\n\n"
        f"Schema:\n```sql\n{schema_ddl}\n```\n\n"
        f"Question: {question.strip()}\n\n"
        "Write a single SQLite-compatible SQL query answering the question. "
        "Return ONLY the SQL query inside a ```sql code block."
    )


def read(raw: Path) -> Iterator[QAItem]:
    tables_path = raw / TABLES_FILE
    if not tables_path.is_file():
        raise FileNotFoundError(f"Spider schema file not found: {tables_path}")
    schemas_list = json.loads(tables_path.read_text(encoding="utf-8"))
    schemas_by_db: dict[str, str] = {str(entry["db_id"]): format_db_schema(entry) for entry in schemas_list}

    rows = read_records(raw, VAL_FILE)
    for idx, row in enumerate(rows):
        db_id = str(row["db_id"]).strip()
        question = str(row["question"]).strip()
        query = str(row["query"]).strip()
        if db_id not in schemas_by_db:
            raise KeyError(f"Spider database schema missing from {TABLES_FILE}: {db_id!r}")
        cid = f"spider-{db_id}-{idx:04d}"
        prompt = _format_prompt(db_id, schemas_by_db[db_id], question)
        yield QAItem(
            id=cid,
            prompt=prompt,
            answer={"query": query, "db_id": db_id},
            group=db_id,
            band=db_id,
            data={"db_id": db_id},
        )


# ---------------------------------------------------------------------------------------------------
# Prediction line (harness step: upstream reads one prediction per line of a text file).
# ---------------------------------------------------------------------------------------------------

_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_SQL_START_RE = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)


def extract_sql(text: str) -> str:
    """Extract the SQL a response proposes: its last fenced block (else the raw text), minus comments and leading prose."""
    cleaned = strip_thinking(text).strip()
    if not cleaned:
        return ""
    body = extract_code(cleaned, languages=("sql", "sqlite", "sqlite3", "")).strip()
    body = _BLOCK_COMMENT_RE.sub(" ", body)
    body = _LINE_COMMENT_RE.sub(" ", body).strip()
    if body and not re.match(r"^\s*(?:SELECT|WITH)\b", body, re.IGNORECASE):
        m = _SQL_START_RE.search(body)
        if m:
            body = body[m.start() :].strip()
    return body


def prediction_line(text: str) -> str:
    """The prediction as upstream's `evaluate` reads it: one line of the predictions file, `l.strip().split('\\t')[0]`."""
    line = " ".join(extract_sql(text).splitlines())
    return line.strip().split("\t")[0]


# ---------------------------------------------------------------------------------------------------
# Pinned artefacts (databases, Punkt model, foreign-key maps) read at grade time from the data dir.
# ---------------------------------------------------------------------------------------------------


def _raw_dir() -> Path:
    return dataset.default_data_dir() / "spider" / "raw"


def _require_artefacts(raw: Path) -> None:
    missing = [name for name in (DATA_ZIP, PUNKT_ZIP, TABLES_FILE) if not (raw / name).is_file()]
    if missing:
        raise Misconfigured(f"spider: grading needs the pinned {', '.join(missing)} under {raw}; re-run `benchrunner ingest spider`")


@functools.lru_cache(maxsize=4)
def _db_members(zip_path: str, size: int, mtime: float) -> dict[str, tuple[str, ...]]:
    """`db_id -> zip members` for the `*.sqlite` files directly inside `spider_data/database/<db_id>/` (upstream's db_dir listing)."""
    del size, mtime
    members: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.startswith(_DB_PREFIX) or name.endswith("/"):
                continue
            parts = name[len(_DB_PREFIX) :].split("/")
            if len(parts) == 2 and ".sqlite" in parts[1]:
                members.setdefault(parts[0], []).append(name)
    return {db: tuple(sorted(names)) for db, names in members.items()}


def _zip_key(raw: Path) -> tuple[str, int, float]:
    """Cache key for the release ingest verified (`ingest` checks its pinned SHA-256)."""
    path = raw / DATA_ZIP
    if not path.is_file():
        raise Misconfigured(f"spider: grading needs the pinned {DATA_ZIP} under {raw}; re-run `benchrunner ingest spider`")
    st = path.stat()
    return str(path), st.st_size, st.st_mtime


def _extract_db(raw: Path, db_id: str, dest: Path) -> list[Path]:
    """Copy the `*.sqlite` files of `db_id` out of the pinned release into `dest`."""
    key = _zip_key(raw)
    names = _db_members(*key).get(db_id)
    if not names:
        raise ScoringError(f"spider: database {db_id!r} is not in the pinned {DATA_ZIP}")
    out: list[Path] = []
    with zipfile.ZipFile(key[0]) as zf:
        for name in names:
            target = dest / name.rsplit("/", 1)[1]
            with zf.open(name) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            out.append(target)
    return out


@functools.lru_cache(maxsize=64)
def _schema(zip_key: tuple[str, int, float], db_id: str) -> Schema:
    """Upstream `Schema(get_schema(db))` for the original database file `database/<db_id>/<db_id>.sqlite`."""
    raw = Path(zip_key[0]).parent
    with tempfile.TemporaryDirectory(prefix="br-spider-schema-") as tmp:
        paths = {p.name: p for p in _extract_db(raw, db_id, Path(tmp))}
        main = paths.get(f"{db_id}.sqlite")
        if main is None:
            raise ScoringError(f"spider: {db_id}.sqlite is not in the pinned {DATA_ZIP}")
        return Schema(get_schema(str(main)))


@functools.lru_cache(maxsize=4)
def _kmaps(tables_path: str, mtime: float) -> dict[str, dict[str, str]]:
    del mtime
    return build_foreign_key_map_from_json(tables_path)


@functools.lru_cache(maxsize=4)
def _punkt(punkt_path: str, mtime: float) -> Any:
    """Punkt English sentence splitter from the pinned `punkt_tab.zip` (what `nltk.data.find` would load)."""
    del mtime
    punkt = scorer_module("nltk.tokenize.punkt", benchmark="spider", package="nltk")
    tabdata = scorer_module("nltk.tabdata", benchmark="spider", package="nltk")
    # `PunktTokenizer("english")` = `load_punkt_params(find("tokenizers/punkt_tab/english/"))`, read from the pinned zip
    # (nltk's path guard refuses model files outside `nltk.data.path`, so the four files are decoded here as it does).
    pdec = tabdata.PunktDecoder()
    params = punkt.PunktParameters()
    with zipfile.ZipFile(punkt_path) as zf:

        def model_file(name: str) -> io.TextIOWrapper:
            return io.TextIOWrapper(io.BytesIO(zf.read(f"punkt_tab/english/{name}")), encoding="utf-8")

        params.collocations = set(pdec.tab2tups(model_file("collocations.tab")))
        params.sent_starters = pdec.txt2set(model_file("sent_starters.txt"))
        params.abbrev_types = pdec.txt2set(model_file("abbrev_types.txt"))
        params.ortho_context = pdec.tab2intdict(model_file("ortho_context.tab"))
    tokenizer = punkt.PunktSentenceTokenizer()
    tokenizer._params = params
    return tokenizer


@functools.lru_cache(maxsize=1)
def _treebank() -> Any:
    return scorer_module("nltk.tokenize", benchmark="spider", package="nltk").NLTKWordTokenizer()


def word_tokenize(text: str) -> list[str]:
    """`nltk.word_tokenize(text)` (language="english", preserve_line=False) with the pinned Punkt model."""
    raw = _raw_dir()
    punkt_path = raw / PUNKT_ZIP
    sentences = _punkt(str(punkt_path), punkt_path.stat().st_mtime).tokenize(text)
    treebank = _treebank()
    return [token for sent in sentences for token in treebank.tokenize(sent)]


def check_ready() -> None:
    """Scorer libraries (`sqlparse`, `nltk`) plus the pinned databases, Punkt model and `tables.json`."""
    require_scorer_modules("spider", "sqlparse", "nltk.tokenize.punkt")
    raw = _raw_dir()
    _require_artefacts(raw)
    _zip_key(raw)


# ---------------------------------------------------------------------------------------------------
# Transcription of taoyds/test-suite-sql-eval @ e97acc5 `process_sql.py` (Apache-2.0).
# ---------------------------------------------------------------------------------------------------
# val: number(float)/string(str)/sql(dict)
# col_unit: (agg_id, col_id, isDistinct(bool))
# val_unit: (unit_op, col_unit1, col_unit2)
# table_unit: (table_type, col_unit/sql)
# cond_unit: (not_op, op_id, val_unit, val1, val2)
# condition: [cond_unit1, 'and'/'or', cond_unit2, ...]

CLAUSE_KEYWORDS = ("select", "from", "where", "group", "order", "limit", "intersect", "union", "except")
JOIN_KEYWORDS = ("join", "on", "as")
WHERE_OPS = ("not", "between", "=", ">", "<", ">=", "<=", "!=", "in", "like", "is", "exists")
UNIT_OPS = ("none", "-", "+", "*", "/")
AGG_OPS = ("none", "max", "min", "count", "sum", "avg")
TABLE_TYPE = {"sql": "sql", "table_unit": "table_unit"}
COND_OPS = ("and", "or")
SQL_OPS = ("intersect", "union", "except")
ORDER_OPS = ("desc", "asc")


class Schema:
    """Simple schema which maps table&column to a unique identifier."""

    def __init__(self, schema: dict[str, list[str]]) -> None:
        self._schema = schema
        self._idMap = self._map(self._schema)

    @property
    def schema(self) -> dict[str, list[str]]:
        return self._schema

    @property
    def idMap(self) -> dict[str, str]:
        return self._idMap

    def _map(self, schema: dict[str, list[str]]) -> dict[str, str]:
        id_map = {"*": "__all__"}
        for key, vals in schema.items():
            for val in vals:
                id_map[key.lower() + "." + val.lower()] = "__" + key.lower() + "." + val.lower() + "__"
        for key in schema:
            id_map[key.lower()] = "__" + key.lower() + "__"
        return id_map


def get_schema(db: str) -> dict[str, list[str]]:
    """Table name -> column names, lowercased, read from the SQLite file (read-only)."""
    schema: dict[str, list[str]] = {}
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [str(table[0].lower()) for table in cursor.fetchall()]
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table})")
            schema[table] = [str(col[1].lower()) for col in cursor.fetchall()]
    finally:
        conn.close()
    return schema


def tokenize(string: str) -> list[str]:
    string = str(string)
    string = string.replace("'", '"')  # ensures all string values wrapped by "" problem??
    quote_idxs = [idx for idx, char in enumerate(string) if char == '"']
    assert len(quote_idxs) % 2 == 0, "Unexpected quote"

    # keep string value as token
    vals = {}
    for i in range(len(quote_idxs) - 1, -1, -2):
        qidx1 = quote_idxs[i - 1]
        qidx2 = quote_idxs[i]
        val = string[qidx1 : qidx2 + 1]
        key = f"__val_{qidx1}_{qidx2}__"
        string = string[:qidx1] + key + string[qidx2 + 1 :]
        vals[key] = val

    toks = [word.lower() for word in word_tokenize(string)]
    # replace with string value token
    for i in range(len(toks)):
        if toks[i] in vals:
            toks[i] = vals[toks[i]]

    # find if there exists !=, >=, <=
    eq_idxs = [idx for idx, tok in enumerate(toks) if tok == "="]
    eq_idxs.reverse()
    prefix = ("!", ">", "<")
    for eq_idx in eq_idxs:
        pre_tok = toks[eq_idx - 1]
        if pre_tok in prefix:
            toks = [*toks[: eq_idx - 1], pre_tok + "=", *toks[eq_idx + 1 :]]

    return toks


def scan_alias(toks: list[str]) -> dict[str, str]:
    """Scan the index of 'as' and build the map for all alias."""
    as_idxs = [idx for idx, tok in enumerate(toks) if tok == "as"]
    alias = {}
    for idx in as_idxs:
        alias[toks[idx + 1]] = toks[idx - 1]
    return alias


def get_tables_with_alias(schema: dict[str, list[str]], toks: list[str]) -> dict[str, str]:
    tables = scan_alias(toks)
    for key in schema:
        assert key not in tables, f"Alias {key} has the same name in table"
        tables[key] = key
    return tables


def parse_col(toks, start_idx, tables_with_alias, schema, default_tables=None):
    tok = toks[start_idx]
    if tok == "*":
        return start_idx + 1, schema.idMap[tok]

    if "." in tok:  # if token is a composite
        alias, col = tok.split(".")
        key = tables_with_alias[alias] + "." + col
        return start_idx + 1, schema.idMap[key]

    assert default_tables is not None and len(default_tables) > 0, "Default tables should not be None or empty"

    for alias in default_tables:
        table = tables_with_alias[alias]
        if tok in schema.schema[table]:
            key = table + "." + tok
            return start_idx + 1, schema.idMap[key]

    raise AssertionError(f"Error col: {tok}")


def parse_col_unit(toks, start_idx, tables_with_alias, schema, default_tables=None):
    idx = start_idx
    len_ = len(toks)
    is_block = False
    is_distinct = False
    if toks[idx] == "(":
        is_block = True
        idx += 1

    if toks[idx] in AGG_OPS:
        agg_id = AGG_OPS.index(toks[idx])
        idx += 1
        assert idx < len_ and toks[idx] == "("
        idx += 1
        if toks[idx] == "distinct":
            idx += 1
            is_distinct = True
        idx, col_id = parse_col(toks, idx, tables_with_alias, schema, default_tables)
        assert idx < len_ and toks[idx] == ")"
        idx += 1
        return idx, (agg_id, col_id, is_distinct)

    if toks[idx] == "distinct":
        idx += 1
        is_distinct = True
    agg_id = AGG_OPS.index("none")
    idx, col_id = parse_col(toks, idx, tables_with_alias, schema, default_tables)

    if is_block:
        assert toks[idx] == ")"
        idx += 1  # skip ')'

    return idx, (agg_id, col_id, is_distinct)


def parse_val_unit(toks, start_idx, tables_with_alias, schema, default_tables=None):
    idx = start_idx
    len_ = len(toks)
    is_block = False
    if toks[idx] == "(":
        is_block = True
        idx += 1

    col_unit1 = None
    col_unit2 = None
    unit_op = UNIT_OPS.index("none")

    idx, col_unit1 = parse_col_unit(toks, idx, tables_with_alias, schema, default_tables)
    if idx < len_ and toks[idx] in UNIT_OPS:
        unit_op = UNIT_OPS.index(toks[idx])
        idx += 1
        idx, col_unit2 = parse_col_unit(toks, idx, tables_with_alias, schema, default_tables)

    if is_block:
        assert toks[idx] == ")"
        idx += 1  # skip ')'

    return idx, (unit_op, col_unit1, col_unit2)


def parse_table_unit(toks, start_idx, tables_with_alias, schema):
    idx = start_idx
    len_ = len(toks)
    key = tables_with_alias[toks[idx]]

    if idx + 1 < len_ and toks[idx + 1] == "as":
        idx += 3
    else:
        idx += 1

    return idx, schema.idMap[key], key


def parse_value(toks, start_idx, tables_with_alias, schema, default_tables=None):
    idx = start_idx
    len_ = len(toks)

    is_block = False
    if toks[idx] == "(":
        is_block = True
        idx += 1

    if toks[idx] == "select":
        idx, val = parse_sql(toks, idx, tables_with_alias, schema)
    elif '"' in toks[idx]:  # token is a string value
        val = toks[idx]
        idx += 1
    else:
        try:
            val = float(toks[idx])
            idx += 1
        except Exception:
            end_idx = idx
            while (
                end_idx < len_
                and toks[end_idx] != ","
                and toks[end_idx] != ")"
                and toks[end_idx] != "and"
                and toks[end_idx] not in CLAUSE_KEYWORDS
                and toks[end_idx] not in JOIN_KEYWORDS
            ):
                end_idx += 1

            idx, val = parse_col_unit(toks[start_idx:end_idx], 0, tables_with_alias, schema, default_tables)
            idx = end_idx

    if is_block:
        assert toks[idx] == ")"
        idx += 1

    return idx, val


def parse_condition(toks, start_idx, tables_with_alias, schema, default_tables=None):
    idx = start_idx
    len_ = len(toks)
    conds: list[Any] = []

    while idx < len_:
        idx, val_unit = parse_val_unit(toks, idx, tables_with_alias, schema, default_tables)
        not_op = False
        if toks[idx] == "not":
            not_op = True
            idx += 1

        assert idx < len_ and toks[idx] in WHERE_OPS, f"Error condition: idx: {idx}, tok: {toks[idx]}"
        op_id = WHERE_OPS.index(toks[idx])
        idx += 1
        val1 = val2 = None
        if op_id == WHERE_OPS.index("between"):  # between..and... special case: dual values
            idx, val1 = parse_value(toks, idx, tables_with_alias, schema, default_tables)
            assert toks[idx] == "and"
            idx += 1
            idx, val2 = parse_value(toks, idx, tables_with_alias, schema, default_tables)
        else:  # normal case: single value
            idx, val1 = parse_value(toks, idx, tables_with_alias, schema, default_tables)
            val2 = None

        conds.append((not_op, op_id, val_unit, val1, val2))

        if idx < len_ and (toks[idx] in CLAUSE_KEYWORDS or toks[idx] in (")", ";") or toks[idx] in JOIN_KEYWORDS):
            break

        if idx < len_ and toks[idx] in COND_OPS:
            conds.append(toks[idx])
            idx += 1  # skip and/or

    return idx, conds


def parse_select(toks, start_idx, tables_with_alias, schema, default_tables=None):
    idx = start_idx
    len_ = len(toks)

    assert toks[idx] == "select", "'select' not found"
    idx += 1
    is_distinct = False
    if idx < len_ and toks[idx] == "distinct":
        idx += 1
        is_distinct = True
    val_units = []

    while idx < len_ and toks[idx] not in CLAUSE_KEYWORDS:
        agg_id = AGG_OPS.index("none")
        if toks[idx] in AGG_OPS:
            agg_id = AGG_OPS.index(toks[idx])
            idx += 1
        idx, val_unit = parse_val_unit(toks, idx, tables_with_alias, schema, default_tables)
        val_units.append((agg_id, val_unit))
        if idx < len_ and toks[idx] == ",":
            idx += 1  # skip ','

    return idx, (is_distinct, val_units)


def parse_from(toks, start_idx, tables_with_alias, schema):
    """Assume in the from clause, all table units are combined with join."""
    assert "from" in toks[start_idx:], "'from' not found"

    len_ = len(toks)
    idx = toks.index("from", start_idx) + 1
    default_tables: list[str] = []
    table_units: list[Any] = []
    conds: list[Any] = []

    while idx < len_:
        is_block = False
        if toks[idx] == "(":
            is_block = True
            idx += 1

        if toks[idx] == "select":
            idx, sql = parse_sql(toks, idx, tables_with_alias, schema)
            table_units.append((TABLE_TYPE["sql"], sql))
        else:
            if idx < len_ and toks[idx] == "join":
                idx += 1  # skip join
            idx, table_unit, table_name = parse_table_unit(toks, idx, tables_with_alias, schema)
            table_units.append((TABLE_TYPE["table_unit"], table_unit))
            default_tables.append(table_name)
        if idx < len_ and toks[idx] == "on":
            idx += 1  # skip on
            idx, this_conds = parse_condition(toks, idx, tables_with_alias, schema, default_tables)
            if len(conds) > 0:
                conds.append("and")
            conds.extend(this_conds)

        if is_block:
            assert toks[idx] == ")"
            idx += 1
        if idx < len_ and (toks[idx] in CLAUSE_KEYWORDS or toks[idx] in (")", ";")):
            break

    return idx, table_units, conds, default_tables


def parse_where(toks, start_idx, tables_with_alias, schema, default_tables):
    idx = start_idx
    len_ = len(toks)

    if idx >= len_ or toks[idx] != "where":
        return idx, []

    idx += 1
    idx, conds = parse_condition(toks, idx, tables_with_alias, schema, default_tables)
    return idx, conds


def parse_group_by(toks, start_idx, tables_with_alias, schema, default_tables):
    idx = start_idx
    len_ = len(toks)
    col_units: list[Any] = []

    if idx >= len_ or toks[idx] != "group":
        return idx, col_units

    idx += 1
    assert toks[idx] == "by"
    idx += 1

    while idx < len_ and not (toks[idx] in CLAUSE_KEYWORDS or toks[idx] in (")", ";")):
        idx, col_unit = parse_col_unit(toks, idx, tables_with_alias, schema, default_tables)
        col_units.append(col_unit)
        if idx < len_ and toks[idx] == ",":
            idx += 1  # skip ','
        else:
            break

    return idx, col_units


def parse_order_by(toks, start_idx, tables_with_alias, schema, default_tables):
    idx = start_idx
    len_ = len(toks)
    val_units: list[Any] = []
    order_type = "asc"  # default type is 'asc'

    if idx >= len_ or toks[idx] != "order":
        return idx, val_units

    idx += 1
    assert toks[idx] == "by"
    idx += 1

    while idx < len_ and not (toks[idx] in CLAUSE_KEYWORDS or toks[idx] in (")", ";")):
        idx, val_unit = parse_val_unit(toks, idx, tables_with_alias, schema, default_tables)
        val_units.append(val_unit)
        if idx < len_ and toks[idx] in ORDER_OPS:
            order_type = toks[idx]
            idx += 1
        if idx < len_ and toks[idx] == ",":
            idx += 1  # skip ','
        else:
            break

    return idx, (order_type, val_units)


def parse_having(toks, start_idx, tables_with_alias, schema, default_tables):
    idx = start_idx
    len_ = len(toks)

    if idx >= len_ or toks[idx] != "having":
        return idx, []

    idx += 1
    idx, conds = parse_condition(toks, idx, tables_with_alias, schema, default_tables)
    return idx, conds


def parse_limit(toks, start_idx):
    idx = start_idx
    len_ = len(toks)

    if idx < len_ and toks[idx] == "limit":
        idx += 2
        # make limit value can work, cannot assume put 1 as a fake limit number
        # Upstream quirk: tokens are strings, so this branch always fires and every LIMIT parses as 1.
        if type(toks[idx - 1]) is not int:
            return idx, 1

        return idx, int(toks[idx - 1])

    return idx, None


def parse_sql(toks, start_idx, tables_with_alias, schema):
    is_block = False  # indicate whether this is a block of sql/sub-sql
    len_ = len(toks)
    idx = start_idx

    sql: dict[str, Any] = {}
    if toks[idx] == "(":
        is_block = True
        idx += 1

    # parse from clause in order to get default tables
    from_end_idx, table_units, conds, default_tables = parse_from(toks, start_idx, tables_with_alias, schema)
    sql["from"] = {"table_units": table_units, "conds": conds}
    # select clause
    _, select_col_units = parse_select(toks, idx, tables_with_alias, schema, default_tables)
    idx = from_end_idx
    sql["select"] = select_col_units
    # where clause
    idx, where_conds = parse_where(toks, idx, tables_with_alias, schema, default_tables)
    sql["where"] = where_conds
    # group by clause
    idx, group_col_units = parse_group_by(toks, idx, tables_with_alias, schema, default_tables)
    sql["groupBy"] = group_col_units
    # having clause
    idx, having_conds = parse_having(toks, idx, tables_with_alias, schema, default_tables)
    sql["having"] = having_conds
    # order by clause
    idx, order_col_units = parse_order_by(toks, idx, tables_with_alias, schema, default_tables)
    sql["orderBy"] = order_col_units
    # limit clause
    idx, limit_val = parse_limit(toks, idx)
    sql["limit"] = limit_val

    idx = skip_semicolon(toks, idx)
    if is_block:
        assert toks[idx] == ")"
        idx += 1  # skip ')'
    idx = skip_semicolon(toks, idx)

    # intersect/union/except clause
    for op in SQL_OPS:  # initialize IUE
        sql[op] = None
    if idx < len_ and toks[idx] in SQL_OPS:
        sql_op = toks[idx]
        idx += 1
        idx, iue_sql = parse_sql(toks, idx, tables_with_alias, schema)
        sql[sql_op] = iue_sql
    return idx, sql


def get_sql(schema: Schema, query: str) -> dict[str, Any]:
    toks = tokenize(query)
    tables_with_alias = get_tables_with_alias(schema.schema, toks)
    _, sql = parse_sql(toks, 0, tables_with_alias, schema)
    return sql


def skip_semicolon(toks, start_idx):
    idx = start_idx
    while idx < len(toks) and toks[idx] == ";":
        idx += 1
    return idx


# ---------------------------------------------------------------------------------------------------
# Transcription of taoyds/test-suite-sql-eval @ e97acc5 `evaluation.py` exact set match (Apache-2.0).
# ---------------------------------------------------------------------------------------------------

DISABLE_VALUE = True  # Flag to disable value evaluation
DISABLE_DISTINCT = True  # Flag to disable distinct in select evaluation


def get_scores(count, pred_total, label_total):
    if pred_total != label_total:
        return 0, 0, 0
    elif count == pred_total:
        return 1, 1, 1
    return 0, 0, 0


def eval_sel(pred, label):
    pred_sel = pred["select"][1]
    label_sel = label["select"][1]
    label_wo_agg = [unit[1] for unit in label_sel]
    pred_total = len(pred_sel)
    label_total = len(label_sel)
    cnt = 0
    cnt_wo_agg = 0

    for unit in pred_sel:
        if unit in label_sel:
            cnt += 1
            label_sel.remove(unit)
        if unit[1] in label_wo_agg:
            cnt_wo_agg += 1
            label_wo_agg.remove(unit[1])

    return label_total, pred_total, cnt, cnt_wo_agg


def eval_where(pred, label):
    pred_conds = list(pred["where"][::2])
    label_conds = list(label["where"][::2])
    label_wo_agg = [unit[2] for unit in label_conds]
    pred_total = len(pred_conds)
    label_total = len(label_conds)
    cnt = 0
    cnt_wo_agg = 0

    for unit in pred_conds:
        if unit in label_conds:
            cnt += 1
            label_conds.remove(unit)
        if unit[2] in label_wo_agg:
            cnt_wo_agg += 1
            label_wo_agg.remove(unit[2])

    return label_total, pred_total, cnt, cnt_wo_agg


def eval_group(pred, label):
    pred_cols = [unit[1] for unit in pred["groupBy"]]
    label_cols = [unit[1] for unit in label["groupBy"]]
    pred_total = len(pred_cols)
    label_total = len(label_cols)
    cnt = 0
    pred_cols = [p.split(".")[1] if "." in p else p for p in pred_cols]
    label_cols = [lab.split(".")[1] if "." in lab else lab for lab in label_cols]
    for col in pred_cols:
        if col in label_cols:
            cnt += 1
            label_cols.remove(col)
    return label_total, pred_total, cnt


def eval_having(pred, label):
    pred_total = label_total = cnt = 0
    if len(pred["groupBy"]) > 0:
        pred_total = 1
    if len(label["groupBy"]) > 0:
        label_total = 1

    pred_cols = [unit[1] for unit in pred["groupBy"]]
    label_cols = [unit[1] for unit in label["groupBy"]]
    if pred_total == label_total == 1 and pred_cols == label_cols and pred["having"] == label["having"]:
        cnt = 1

    return label_total, pred_total, cnt


def eval_order(pred, label):
    pred_total = label_total = cnt = 0
    if len(pred["orderBy"]) > 0:
        pred_total = 1
    if len(label["orderBy"]) > 0:
        label_total = 1
    if (
        len(label["orderBy"]) > 0
        and pred["orderBy"] == label["orderBy"]
        and ((pred["limit"] is None and label["limit"] is None) or (pred["limit"] is not None and label["limit"] is not None))
    ):
        cnt = 1
    return label_total, pred_total, cnt


def eval_and_or(pred, label):
    pred_ao = set(pred["where"][1::2])
    label_ao = set(label["where"][1::2])

    if pred_ao == label_ao:
        return 1, 1, 1
    return len(pred_ao), len(label_ao), 0


def eval_nested(pred, label):
    label_total = 0
    pred_total = 0
    cnt = 0
    if pred is not None:
        pred_total += 1
    if label is not None:
        label_total += 1
    if pred is not None and label is not None:
        cnt += Evaluator().eval_exact_match(pred, label)
    return label_total, pred_total, cnt


def eval_iuen(pred, label):
    lt1, pt1, cnt1 = eval_nested(pred["intersect"], label["intersect"])
    lt2, pt2, cnt2 = eval_nested(pred["except"], label["except"])
    lt3, pt3, cnt3 = eval_nested(pred["union"], label["union"])
    label_total = lt1 + lt2 + lt3
    pred_total = pt1 + pt2 + pt3
    cnt = cnt1 + cnt2 + cnt3
    return label_total, pred_total, cnt


def get_keywords(sql):
    res = set()
    if len(sql["where"]) > 0:
        res.add("where")
    if len(sql["groupBy"]) > 0:
        res.add("group")
    if len(sql["having"]) > 0:
        res.add("having")
    if len(sql["orderBy"]) > 0:
        res.add(sql["orderBy"][0])
        res.add("order")
    if sql["limit"] is not None:
        res.add("limit")
    if sql["except"] is not None:
        res.add("except")
    if sql["union"] is not None:
        res.add("union")
    if sql["intersect"] is not None:
        res.add("intersect")

    # or keyword
    ao = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]
    if len([token for token in ao if token == "or"]) > 0:
        res.add("or")

    cond_units = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    # not keyword
    if len([cond_unit for cond_unit in cond_units if cond_unit[0]]) > 0:
        res.add("not")

    # in keyword
    if len([cond_unit for cond_unit in cond_units if cond_unit[1] == WHERE_OPS.index("in")]) > 0:
        res.add("in")

    # like keyword
    if len([cond_unit for cond_unit in cond_units if cond_unit[1] == WHERE_OPS.index("like")]) > 0:
        res.add("like")

    return res


def eval_keywords(pred, label):
    pred_keywords = get_keywords(pred)
    label_keywords = get_keywords(label)
    pred_total = len(pred_keywords)
    label_total = len(label_keywords)
    cnt = 0

    for k in pred_keywords:
        if k in label_keywords:
            cnt += 1
    return label_total, pred_total, cnt


def _has_agg(unit):
    return unit[0] != AGG_OPS.index("none")


def _count_agg(units):
    return len([unit for unit in units if _has_agg(unit)])


def _count_component1(sql):
    count = 0
    if len(sql["where"]) > 0:
        count += 1
    if len(sql["groupBy"]) > 0:
        count += 1
    if len(sql["orderBy"]) > 0:
        count += 1
    if sql["limit"] is not None:
        count += 1
    if len(sql["from"]["table_units"]) > 0:  # JOIN
        count += len(sql["from"]["table_units"]) - 1

    ao = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]
    count += len([token for token in ao if token == "or"])
    cond_units = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    count += len([cond_unit for cond_unit in cond_units if cond_unit[1] == WHERE_OPS.index("like")])

    return count


def _get_nested_sql(sql):
    nested = []
    for cond_unit in sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]:
        if type(cond_unit[3]) is dict:
            nested.append(cond_unit[3])
        if type(cond_unit[4]) is dict:
            nested.append(cond_unit[4])
    if sql["intersect"] is not None:
        nested.append(sql["intersect"])
    if sql["except"] is not None:
        nested.append(sql["except"])
    if sql["union"] is not None:
        nested.append(sql["union"])
    return nested


def _count_others(sql):
    count = 0
    # number of aggregation
    agg_count = _count_agg(sql["select"][1])
    agg_count += _count_agg(sql["where"][::2])
    agg_count += _count_agg(sql["groupBy"])
    if len(sql["orderBy"]) > 0:
        agg_count += _count_agg([unit[1] for unit in sql["orderBy"][1] if unit[1]] + [unit[2] for unit in sql["orderBy"][1] if unit[2]])
    agg_count += _count_agg(sql["having"])
    if agg_count > 1:
        count += 1

    # number of select columns
    if len(sql["select"][1]) > 1:
        count += 1

    # number of where conditions
    if len(sql["where"]) > 1:
        count += 1

    # number of group by clauses
    if len(sql["groupBy"]) > 1:
        count += 1

    return count


class Evaluator:
    """A simple evaluator."""

    def __init__(self) -> None:
        self.partial_scores: dict[str, dict[str, Any]] | None = None

    def eval_hardness(self, sql):
        count_comp1_ = _count_component1(sql)
        count_comp2_ = len(_get_nested_sql(sql))
        count_others_ = _count_others(sql)

        if count_comp1_ <= 1 and count_others_ == 0 and count_comp2_ == 0:
            return "easy"
        elif (count_others_ <= 2 and count_comp1_ <= 1 and count_comp2_ == 0) or (
            count_comp1_ <= 2 and count_others_ < 2 and count_comp2_ == 0
        ):
            return "medium"
        elif (
            (count_others_ > 2 and count_comp1_ <= 2 and count_comp2_ == 0)
            or (2 < count_comp1_ <= 3 and count_others_ <= 2 and count_comp2_ == 0)
            or (count_comp1_ <= 1 and count_others_ == 0 and count_comp2_ <= 1)
        ):
            return "hard"
        else:
            return "extra"

    def eval_exact_match(self, pred, label):
        partial_scores = self.eval_partial_match(pred, label)
        self.partial_scores = partial_scores

        for score_ in partial_scores.values():
            if score_["f1"] != 1:
                return 0

        if len(label["from"]["table_units"]) > 0:
            label_tables = sorted(label["from"]["table_units"])
            pred_tables = sorted(pred["from"]["table_units"])
            return label_tables == pred_tables
        return 1

    def eval_partial_match(self, pred, label):
        res = {}

        def put(name, label_total, pred_total, cnt):
            acc, rec, f1 = get_scores(cnt, pred_total, label_total)
            res[name] = {"acc": acc, "rec": rec, "f1": f1, "label_total": label_total, "pred_total": pred_total}

        label_total, pred_total, cnt, cnt_wo_agg = eval_sel(pred, label)
        put("select", label_total, pred_total, cnt)
        put("select(no AGG)", label_total, pred_total, cnt_wo_agg)
        label_total, pred_total, cnt, cnt_wo_agg = eval_where(pred, label)
        put("where", label_total, pred_total, cnt)
        put("where(no OP)", label_total, pred_total, cnt_wo_agg)
        put("group(no Having)", *eval_group(pred, label))
        put("group", *eval_having(pred, label))
        put("order", *eval_order(pred, label))
        put("and/or", *eval_and_or(pred, label))
        put("IUEN", *eval_iuen(pred, label))
        put("keywords", *eval_keywords(pred, label))
        return res


# Rebuild SQL functions for value evaluation
def rebuild_cond_unit_val(cond_unit):
    if cond_unit is None or not DISABLE_VALUE:
        return cond_unit

    not_op, op_id, val_unit, val1, val2 = cond_unit
    val1 = None if type(val1) is not dict else rebuild_sql_val(val1)
    val2 = None if type(val2) is not dict else rebuild_sql_val(val2)
    return not_op, op_id, val_unit, val1, val2


def rebuild_condition_val(condition):
    if condition is None or not DISABLE_VALUE:
        return condition

    res = []
    for idx, it in enumerate(condition):
        if idx % 2 == 0:
            res.append(rebuild_cond_unit_val(it))
        else:
            res.append(it)
    return res


def rebuild_sql_val(sql):
    if sql is None or not DISABLE_VALUE:
        return sql

    sql["from"]["conds"] = rebuild_condition_val(sql["from"]["conds"])
    sql["having"] = rebuild_condition_val(sql["having"])
    sql["where"] = rebuild_condition_val(sql["where"])
    sql["intersect"] = rebuild_sql_val(sql["intersect"])
    sql["except"] = rebuild_sql_val(sql["except"])
    sql["union"] = rebuild_sql_val(sql["union"])

    return sql


# Rebuild SQL functions for foreign key evaluation
def build_valid_col_units(table_units, schema):
    col_ids = [table_unit[1] for table_unit in table_units if table_unit[0] == TABLE_TYPE["table_unit"]]
    prefixs = [col_id[:-2] for col_id in col_ids]
    valid_col_units = []
    for value in schema.idMap.values():
        if "." in value and value[: value.index(".")] in prefixs:
            valid_col_units.append(value)
    return valid_col_units


def rebuild_col_unit_col(valid_col_units, col_unit, kmap):
    if col_unit is None:
        return col_unit

    agg_id, col_id, distinct = col_unit
    if col_id in kmap and col_id in valid_col_units:
        col_id = kmap[col_id]
    if DISABLE_DISTINCT:
        distinct = None
    return agg_id, col_id, distinct


def rebuild_val_unit_col(valid_col_units, val_unit, kmap):
    if val_unit is None:
        return val_unit

    unit_op, col_unit1, col_unit2 = val_unit
    col_unit1 = rebuild_col_unit_col(valid_col_units, col_unit1, kmap)
    col_unit2 = rebuild_col_unit_col(valid_col_units, col_unit2, kmap)
    return unit_op, col_unit1, col_unit2


def rebuild_table_unit_col(valid_col_units, table_unit, kmap):
    if table_unit is None:
        return table_unit

    table_type, col_unit_or_sql = table_unit
    if isinstance(col_unit_or_sql, tuple):
        col_unit_or_sql = rebuild_col_unit_col(valid_col_units, col_unit_or_sql, kmap)
    return table_type, col_unit_or_sql


def rebuild_cond_unit_col(valid_col_units, cond_unit, kmap):
    if cond_unit is None:
        return cond_unit

    not_op, op_id, val_unit, val1, val2 = cond_unit
    val_unit = rebuild_val_unit_col(valid_col_units, val_unit, kmap)
    return not_op, op_id, val_unit, val1, val2


def rebuild_condition_col(valid_col_units, condition, kmap):
    for idx in range(len(condition)):
        if idx % 2 == 0:
            condition[idx] = rebuild_cond_unit_col(valid_col_units, condition[idx], kmap)
    return condition


def rebuild_select_col(valid_col_units, sel, kmap):
    if sel is None:
        return sel
    distinct, _list = sel
    new_list = []
    for it in _list:
        agg_id, val_unit = it
        new_list.append((agg_id, rebuild_val_unit_col(valid_col_units, val_unit, kmap)))
    if DISABLE_DISTINCT:
        distinct = None
    return distinct, new_list


def rebuild_from_col(valid_col_units, from_, kmap):
    if from_ is None:
        return from_

    from_["table_units"] = [rebuild_table_unit_col(valid_col_units, table_unit, kmap) for table_unit in from_["table_units"]]
    from_["conds"] = rebuild_condition_col(valid_col_units, from_["conds"], kmap)
    return from_


def rebuild_group_by_col(valid_col_units, group_by, kmap):
    if group_by is None:
        return group_by

    return [rebuild_col_unit_col(valid_col_units, col_unit, kmap) for col_unit in group_by]


def rebuild_order_by_col(valid_col_units, order_by, kmap):
    if order_by is None or len(order_by) == 0:
        return order_by

    direction, val_units = order_by
    new_val_units = [rebuild_val_unit_col(valid_col_units, val_unit, kmap) for val_unit in val_units]
    return direction, new_val_units


def rebuild_sql_col(valid_col_units, sql, kmap):
    if sql is None:
        return sql

    sql["select"] = rebuild_select_col(valid_col_units, sql["select"], kmap)
    sql["from"] = rebuild_from_col(valid_col_units, sql["from"], kmap)
    sql["where"] = rebuild_condition_col(valid_col_units, sql["where"], kmap)
    sql["groupBy"] = rebuild_group_by_col(valid_col_units, sql["groupBy"], kmap)
    sql["orderBy"] = rebuild_order_by_col(valid_col_units, sql["orderBy"], kmap)
    sql["having"] = rebuild_condition_col(valid_col_units, sql["having"], kmap)
    sql["intersect"] = rebuild_sql_col(valid_col_units, sql["intersect"], kmap)
    sql["except"] = rebuild_sql_col(valid_col_units, sql["except"], kmap)
    sql["union"] = rebuild_sql_col(valid_col_units, sql["union"], kmap)

    return sql


def build_foreign_key_map(entry):
    cols_orig = entry["column_names_original"]
    tables_orig = entry["table_names_original"]

    # rebuild cols corresponding to idmap in Schema
    cols = []
    for col_orig in cols_orig:
        if col_orig[0] >= 0:
            t = tables_orig[col_orig[0]]
            c = col_orig[1]
            cols.append("__" + t.lower() + "." + c.lower() + "__")
        else:
            cols.append("__all__")

    def keyset_in_list(k1, k2, k_list):
        for k_set in k_list:
            if k1 in k_set or k2 in k_set:
                return k_set
        new_k_set: set[int] = set()
        k_list.append(new_k_set)
        return new_k_set

    foreign_key_list: list[set[int]] = []
    foreign_keys = entry["foreign_keys"]
    for fkey in foreign_keys:
        key1, key2 = fkey
        key_set = keyset_in_list(key1, key2, foreign_key_list)
        key_set.add(key1)
        key_set.add(key2)

    foreign_key_map = {}
    for key_set in foreign_key_list:
        sorted_list = sorted(key_set)
        midx = sorted_list[0]
        for idx in sorted_list:
            foreign_key_map[cols[idx]] = cols[midx]

    return foreign_key_map


def build_foreign_key_map_from_json(table: str) -> dict[str, dict[str, str]]:
    with open(table, encoding="utf-8") as f:
        data = json.load(f)
    tables = {}
    for entry in data:
        tables[entry["db_id"]] = build_foreign_key_map(entry)
    return tables


def _empty_sql() -> dict[str, Any]:
    """The empty parse `evaluate` substitutes when a prediction does not parse."""
    return {
        "except": None,
        "from": {"conds": [], "table_units": []},
        "groupBy": [],
        "having": [],
        "intersect": None,
        "limit": None,
        "orderBy": [],
        "select": [False, []],
        "union": None,
        "where": [],
    }


def exact_set_match(p_str: str, g_str: str, schema: Schema, kmap: Mapping[str, str]) -> float:
    """The `--etype match` branch of upstream `evaluate` for one (prediction, gold) pair."""
    try:
        g_sql = get_sql(schema, g_str)
    except Exception as exc:  # upstream crashes on an unparseable gold
        raise ScoringError(f"spider: upstream process_sql cannot parse the gold query: {exc!r}") from exc
    try:
        p_sql = get_sql(schema, p_str)
    except Exception:
        # If p_sql is not valid, then we will use an empty sql to evaluate with the correct sql
        p_sql = _empty_sql()
    g_valid_col_units = build_valid_col_units(g_sql["from"]["table_units"], schema)
    g_sql = rebuild_sql_val(g_sql)
    g_sql = rebuild_sql_col(g_valid_col_units, g_sql, kmap)
    p_valid_col_units = build_valid_col_units(p_sql["from"]["table_units"], schema)
    p_sql = rebuild_sql_val(p_sql)
    p_sql = rebuild_sql_col(p_valid_col_units, p_sql, kmap)
    try:
        return float(bool(Evaluator().eval_exact_match(p_sql, g_sql)))
    except TypeError:
        # Upstream crashes when sorting two sub-query FROM units (dicts); a prediction that triggers it does not match.
        return 0.0


# ---------------------------------------------------------------------------------------------------
# Execution accuracy: transcription of exec_eval.py `eval_exec_match` + parse.py `remove_distinct`.
# ---------------------------------------------------------------------------------------------------


def postprocess(query: str) -> str:
    query = query.replace("> =", ">=").replace("< =", "<=").replace("! =", "!=")
    return query


def remove_distinct(s: str) -> str:
    """Upstream quirk: `sqlparse.parse(s)[0]` keeps only the first statement."""
    sqlparse = scorer_module("sqlparse", benchmark="spider")
    toks = [t.value for t in sqlparse.parse(s)[0].flatten()]
    return "".join([t for t in toks if t.lower() != "distinct"])


TIMEOUT = 60
"""Upstream `exec_eval.TIMEOUT` seconds per query, enforced here (upstream's asyncio.wait_for cannot interrupt sqlite)."""

_EXEC_HARNESS = r'''
"""Denotation comparison of taoyds/test-suite-sql-eval @ e97acc5 exec_eval.py (Apache-2.0), run in a sandbox."""
import json
import os
import random
import re
import resource
import sqlite3
import sys
import time
from collections import defaultdict
from itertools import product


def permute_tuple(element, perm):
    assert len(element) == len(perm)
    return tuple([element[i] for i in perm])


def unorder_row(row):
    return tuple(sorted(row, key=lambda x: str(x) + str(type(x))))


def quick_rej(result1, result2, order_matters):
    s1 = [unorder_row(row) for row in result1]
    s2 = [unorder_row(row) for row in result2]
    if order_matters:
        return s1 == s2
    else:
        return set(s1) == set(s2)


def multiset_eq(l1, l2):
    if len(l1) != len(l2):
        return False
    d = defaultdict(int)
    for e in l1:
        d[e] = d[e] + 1
    for e in l2:
        d[e] = d[e] - 1
        if d[e] < 0:
            return False
    return True


def get_constraint_permutation(tab1_sets_by_columns, result2):
    num_cols = len(result2[0])
    perm_constraints = [{i for i in range(num_cols)} for _ in range(num_cols)]
    if num_cols <= 3:
        return product(*perm_constraints)

    # we sample 20 rows and constrain the space of permutations (sound pruning: the verdict does not depend on the draw)
    for _ in range(20):
        random_tab2_row = random.choice(result2)

        for tab1_col in range(num_cols):
            for tab2_col in set(perm_constraints[tab1_col]):
                if random_tab2_row[tab2_col] not in tab1_sets_by_columns[tab1_col]:
                    perm_constraints[tab1_col].remove(tab2_col)
    return product(*perm_constraints)


def result_eq(result1, result2, order_matters):
    if len(result1) == 0 and len(result2) == 0:
        return True
    if len(result1) != len(result2):
        return False
    num_cols = len(result1[0])
    if len(result2[0]) != num_cols:
        return False
    if not quick_rej(result1, result2, order_matters):
        return False
    tab1_sets_by_columns = [{row[i] for row in result1} for i in range(num_cols)]
    for perm in get_constraint_permutation(tab1_sets_by_columns, result2):
        if len(perm) != len(set(perm)):
            continue
        if num_cols == 1:
            result2_perm = result2
        else:
            result2_perm = [permute_tuple(element, perm) for element in result2]
        if order_matters:
            if result1 == result2_perm:
                return True
        else:
            if set(result1) == set(result2_perm) and multiset_eq(result1, result2_perm):
                return True
    return False


def replace_cur_year(query):
    return re.sub(r"YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", query, flags=re.IGNORECASE)


def exec_on_db(sqlite_path, query, timeout):
    query = replace_cur_year(query)
    connection = sqlite3.connect(sqlite_path)
    connection.text_factory = lambda b: b.decode(errors="ignore")
    deadline = time.monotonic() + timeout
    connection.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20000)
    cursor = connection.cursor()
    try:
        cursor.execute(query)
        result = cursor.fetchall()
        cursor.close()
        connection.close()
        return "result", result
    except Exception as e:
        cursor.close()
        connection.close()
        return "exception", e


def main():
    with open("spec.json", encoding="utf-8") as fh:
        spec = json.load(fh)
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def emit(obj):
        out.write("__SPIDER__:" + spec["nonce"] + ":" + json.dumps(obj) + "\n")
        out.flush()

    limit = int(spec["memory_bytes"])
    if sys.platform != "darwin":
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    g_str, p_str, order_matters = spec["g_str"], spec["p_str"], bool(spec["order_matters"])
    db_paths = [os.path.join("db", basename) for basename in os.listdir("db") if ".sqlite" in basename]
    if not db_paths:
        emit({"infra": "no database files"})
        return
    pred_passes = 1
    for db_path in db_paths:
        g_flag, g_denotation = exec_on_db(db_path, g_str, spec["timeout"])
        p_flag, p_denotation = exec_on_db(db_path, p_str, spec["timeout"])
        # we should expect the gold to be succesfully executed on the database
        if g_flag == "exception":
            emit({"infra": "gold query %s has error on database file %s: %r" % (g_str, db_path, g_denotation)})
            return
        if p_flag == "exception":
            pred_passes = 0
        elif not result_eq(g_denotation, p_denotation, order_matters=order_matters):
            pred_passes = 0
        if pred_passes == 0:
            break
    emit({"exec": pred_passes})


main()
'''

_MEMORY_BYTES = 4 << 30


def _exec_match(p_str: str, g_str: str, db_id: str, *, timeout: int = TIMEOUT) -> float:
    """Upstream `eval_exec_match(db, p_str, g_str, plug_value=False, keep_distinct=False, ...)` on a read-only copy."""
    # post-process the prediction. e.g. removing spaces between ">" and "="
    p_str, g_str = postprocess(p_str), postprocess(g_str)
    g_str = remove_distinct(g_str)
    try:
        p_str = remove_distinct(p_str)
    except Exception:
        return 0.0  # upstream's own preprocessing cannot read the prediction (it would crash): not a match
    # if there is order by in query, then we assume order of the rows matter
    order_matters = "order by" in g_str.lower()

    raw = _raw_dir()
    nonce = secrets.token_hex(12)
    with tempfile.TemporaryDirectory(prefix="br-spider-") as tmp:
        root = sandbox.ExecutionRoot.create(Path(tmp), prefix="spider")
        try:
            db_dir = root.workspace / "db"
            db_dir.mkdir()
            n_dbs = len(_extract_db(raw, db_id, db_dir))
            spec = {
                "nonce": nonce,
                "g_str": g_str,
                "p_str": p_str,
                "order_matters": order_matters,
                "timeout": timeout,
                "memory_bytes": _MEMORY_BYTES,
            }
            (root.workspace / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
            (root.workspace / "exec_eval.py").write_text(_EXEC_HARNESS, encoding="utf-8")
            # Workspace is bound read-only (verifier=False): the databases are read-only copies.
            argv = [*sandbox.isolated_python(root, Path(sys.executable)), "-I", "exec_eval.py"]
            env = sandbox.clean_env(root, extra={"SQLITE_TMPDIR": "/tmp"})
            res = sandbox.run_managed(
                argv, cwd=root.workspace, env=env, scratch=root.home, hard_timeout_s=2 * timeout * n_dbs + 60, name="spider_exec"
            )
            if res.cleanup_status is not CleanupStatus.OK:
                raise ScoringError(f"spider sandbox cleanup failed ({res.cleanup_status.value})")
            stdout = res.stdout_path.read_text(encoding="utf-8", errors="replace") if res.stdout_path.is_file() else ""
            stderr = res.stderr_path.read_text(encoding="utf-8", errors="replace") if res.stderr_path.is_file() else ""
        finally:
            root.cleanup()
    prefix = f"__SPIDER__:{nonce}:"
    verdicts = [json.loads(line[len(prefix) :]) for line in stdout.splitlines() if line.startswith(prefix)]
    if len(verdicts) != 1 or res.timed_out:
        why = "timed out" if res.timed_out else f"rc={res.returncode}"
        raise ScoringError(f"spider execution sandbox gave no verdict ({why}): {stderr.strip()[-400:]}")
    verdict = verdicts[0]
    if "infra" in verdict:
        raise ScoringError(f"spider: {verdict['infra']}")
    return float(verdict["exec"])


# ---------------------------------------------------------------------------------------------------
# Grade
# ---------------------------------------------------------------------------------------------------


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """Upstream `evaluate(..., etype="all", plug_value=False, keep_distinct=False)` for one prediction: `exec` and `exact`."""
    p_line = prediction_line(extract_output_text(output))
    if not p_line:
        return {"score": 0.0, "exec": 0.0, "exact": 0.0}
    raw = _raw_dir()
    _require_artefacts(raw)
    db_id = str(answer["db_id"])
    g_str = str(answer["query"]).strip()
    p_str = p_line.replace("value", "1")  # upstream quirk: every "value" substring of a prediction becomes "1"
    tables = raw / TABLES_FILE
    kmap = _kmaps(str(tables), tables.stat().st_mtime).get(db_id)
    if kmap is None:
        raise ScoringError(f"spider: {db_id!r} has no foreign-key map in {TABLES_FILE}")
    exact = exact_set_match(p_str, g_str, _schema(_zip_key(raw), db_id), kmap)
    exec_ = _exec_match(p_str, g_str, db_id)
    return {"score": exec_, "exec": exec_, "exact": exact}


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver returning each case's gold Spider SQL query."""
    return FunctionSolver(
        name="spider-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": f"```sql\n{answers[case.id]['query']}\n```"}),
    )


SCORER_NOTE = (
    "Headline `exec` is Spider's execution accuracy with values from taoyds/test-suite-sql-eval "
    "(evaluation.py --etype all, no --plug_value, no --keep_distinct); `exact` is its exact-set-match "
    "accuracy without values. Departures: (1) executed on the original Spider dev databases from "
    "spider_data.zip, not the distilled test-suite databases (testsuitedatabases.zip, 1.27 GB, Google Drive "
    "quota-blocked when pinned), so `exec` is the single-database execution accuracy (EX) commonly reported "
    "for Spider dev, an upper bound on the leaderboard's test-suite accuracy; (2) Spider defines no LLM prompt, "
    "so the DDL prompt and the extraction of one prediction line (last fenced block, SQL comments and leading "
    "prose dropped, newlines joined) are BenchRunner's; an empty extraction scores 0; (3) predictions run on "
    "read-only copies, so a write statement errors (0) where upstream would execute it; (4) upstream's 60 s "
    "query TIMEOUT is enforced (upstream's asyncio wrapper cannot interrupt sqlite) and execution is capped at "
    "4 GiB; (5) a prediction that crashes upstream's own sqlparse/sort steps scores 0 instead of aborting."
)

_BENCHMARK = qa_benchmark(
    "spider",
    read,
    grader=grade,
    metric="exec",
    area="Software and digital systems",
    mission="Translate the natural-language question into an accurate SQL query over the provided relational database schema.",
    sources=SOURCES,
    licence="CC-BY-SA-4.0",
    heldout=0.75,
    scale=score.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo=EVAL_REPO,
        commit=EVAL_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=EVAL_COMMIT,
        scorer_symbol="evaluation.py::evaluate",
    ),
    gold_solver=gold_solver,
)


BENCHMARK = dataclasses.replace(_BENCHMARK, scorer_note=SCORER_NOTE, check_ready=check_ready, grading_revision=GRADING_REVISION)
