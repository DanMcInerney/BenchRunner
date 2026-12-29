r"""Aider Polyglot Benchmark: 225 Exercism coding workspace tasks across 6 languages.

Dataset: `Aider-AI/polyglot-benchmark` @ COMMIT (Apache-2.0): C++ (26), Go (39), Java (47), JavaScript (49),
Python (34), Rust (30).

Upstream evaluator of record: `Aider-AI/aider` @ AIDER_COMMIT, `benchmark/benchmark.py::run_unit_tests`
(called once per attempt by `run_test_real`), with `benchmark/npm-test.sh`, `benchmark/cpp-test.sh` and the
toolchains of `benchmark/Dockerfile`. Its rule, reproduced here:

- the exercise's `.meta/config.json` "test" files are copied over the workspace from the original exercise;
- Java: every `@Disabled(...)` line is deleted from the test files (`re.sub(r"@Disabled\([^)]*\)\s*\n", "", ...)`);
- the language's command runs in the exercise directory with a 180 s timeout: `pytest`;
  `cargo test -- --include-ignored`; `go test ./...`; `npm-test.sh` (links `/npm-install`, rewrites
  `xtest(` to `test(` in `*.spec.js`, `npm run test`); `cpp-test.sh` (`cmake -DEXERCISM_RUN_ALL_TESTS=1
  -G "Unix Makefiles" ..` and `make`, whose post-build step runs the tests); `./gradlew test`;
- the attempt passes iff the command exits 0. A timeout is a failed attempt (`test_timeouts`).

Upstream's model sees `introduction.md` + `instructions.md` + `instructions.append.md` followed by
`prompts.instructions_addendum` naming the solution files; that text is the case's `instructions`. Its
editable files are the config "solution" files minus `CMakeLists.txt` / `Cargo.toml`.

`resolved` is upstream's `pass_rate_1` per case (tests pass after the first attempt). Upstream's headline
`pass_rate_2` (`--tries 2`) gives the model the failing test output and a second attempt; one workspace
trial cannot express that, so `pass_rate_2` is not reported.

Departures, all disclosed in `scorer_note`: tests run on the host's toolchains in a networkless Bubblewrap
sandbox (or a caller-supplied `container_image`), not in upstream's image (Python 3.11, pytest 9.0.2,
Go 1.21.5, Node 20, OpenJDK 21); dependencies upstream downloads at test time (Gradle and JUnit for
`./gradlew`, crates for three Rust exercises) come from operator-prepared offline caches, so Java runs
`./gradlew test --offline` and Cargo runs with `CARGO_NET_OFFLINE=true`; pytest plugin autoloading is off;
build files and test-collection configs a candidate adds or edits outside its solution files are restored
first (upstream's aider only edits the solution files). Missing toolchains or caches leave a case unmeasured
(`ScoringError`) and fail `check_ready` (`Misconfigured`), naming what is missing.

Hidden tests live in `aux.jsonl` and reference solutions in `key.jsonl`; `items.jsonl` carries only the
instructions, the editable file list and the starter files.

Offline caches (under `<data>/aider_polyglot/toolchains/`), built from upstream's Dockerfile recipe:
- `npm-install/`: `npm init -y && npm install jest @babel/core@7.25.2 @exercism/babel-preset-javascript@0.2.1
  @exercism/eslint-config-javascript@0.6.0 @types/jest@29.5.12 @types/node@20.12.12 babel-jest@29.6.4
  core-js@3.37.1 eslint@8.49.0`;
- `gradle-home/`: `GRADLE_USER_HOME=<that dir> ./gradlew test` once, with network, in any Java exercise;
- `cargo-home/`: `CARGO_HOME=<that dir> cargo fetch` once, with network, in `rust/{gigasecond,grep,simple-cipher}`.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import dataset, score, workspace
from ..dataset import Case, Source
from ..sandbox import (
    ExecutionRoot,
    ManagedRun,
    clean_env,
    container_labels,
    isolated_python,
    run_in_container,
    run_managed,
    safe_path,
    worker_env,
)
from ..types import CleanupStatus, FunctionSolver, Misconfigured, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
SOURCE_FILE = f"polyglot-benchmark-{COMMIT[:12]}.zip"
SOURCES = (
    Source(
        file=SOURCE_FILE,
        url=f"https://github.com/Aider-AI/polyglot-benchmark/archive/{COMMIT}.zip",
        sha256="98c528e991135c82ff309d297e140dd3f648b9e466785f58d251cf2ef8496203",
    ),
)

AIDER_REPO = "Aider-AI/aider"
AIDER_COMMIT = "5dc9490bb35f9729ef2c95d00a19ccd30c26339c"
SCORER_SYMBOL = "benchmark/benchmark.py::run_unit_tests"
TEST_TIMEOUT_S = 180.0  # run_unit_tests: `timeout = 60 * 3`; a timeout is a failed attempt.

LANGUAGES: tuple[str, ...] = ("cpp", "go", "java", "javascript", "python", "rust")

# benchmark/prompts.py::instructions_addendum @ AIDER_COMMIT, verbatim.
INSTRUCTIONS_ADDENDUM = """
####

Use the above instructions to modify the supplied files: {file_list}
Don't change the names of existing functions or classes, as they may be referenced from other code like unit tests, etc.
Only use standard libraries, don't suggest installing any packages.
"""

# benchmark/npm-test.sh and benchmark/cpp-test.sh @ AIDER_COMMIT, verbatim.
NPM_TEST_SH = "#!/bin/bash\n\n# exit when any command fails\nset -e\n\n# Create symlinks if they don't exist\n[ ! -e node_modules ] && ln -s /npm-install/node_modules .\n[ ! -e package-lock.json ] && ln -s /npm-install/package-lock.json .\n\n\nsed -i 's/\\bxtest(/test(/g' *.spec.js\nnpm run test\n\n"
CPP_TEST_SH = '#!/bin/bash\n\n# exit when any command fails\nset -e\n\n[ ! -d "build" ] && mkdir build\ncd build\ncmake -DEXERCISM_RUN_ALL_TESTS=1 -G "Unix Makefiles" ..\nmake\n\n\n'

# run_unit_tests: Java test files lose every `@Disabled(...)` line before `./gradlew test`.
_DISABLED = re.compile(r"@Disabled\([^)]*\)\s*\n")

# run_test_real: files the model never edits even when the exercise lists them as solution files.
_IGNORED_SOLUTION_FILES = frozenset({"CMakeLists.txt", "Cargo.toml"})

_PRIVATE_DIR_PREFIXES: tuple[str, ...] = (".meta/", ".approaches/", ".articles/", ".docs/")

_PROTECTED_BUILD_FILES: frozenset[str] = frozenset(
    {
        "CMakeLists.txt",
        "Cargo.toml",
        "package.json",
        "babel.config.js",
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "gradle.properties",
        "gradlew",
        "gradlew.bat",
        "go.mod",
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
    }
)

_SCORER_NOTE = (
    "Graded by upstream's rule (aider benchmark/benchmark.py::run_unit_tests): config test files restored, Java "
    "@Disabled lines removed, JavaScript xtest( -> test( via npm-test.sh, the language's test command run with a "
    "180 s timeout, pass iff exit code 0, timeout = fail. Departures: resolved is pass_rate_1 (first attempt only; "
    "upstream's headline pass_rate_2 retries once with the failing test output, which a single workspace trial "
    "cannot express); tests run on host toolchains in a networkless sandbox, not upstream's Docker image (Python "
    "3.11/pytest 9.0.2, Go 1.21.5, Node 20, OpenJDK 21); Gradle and crates come from offline caches, so Java runs "
    "`./gradlew test --offline` and Cargo runs with CARGO_NET_OFFLINE=true; pytest plugin autoload is off; build "
    "and test-collection files a candidate changes outside its solution files are restored first. A missing "
    "toolchain or cache leaves the case unmeasured."
)


# Heldout membership as published before the prompt fix (BenchRunner ingest of polyglot-benchmark@7e0611e77b54).
# Splits hash the public payload, so correcting `instructions` would otherwise move 105 of 225 cases between dev
# and heldout. Every other published case is dev; a case outside this revision is split by hash.
_PUBLISHED_HELDOUT = frozenset(
    {
        "cpp/all-your-base", "cpp/allergies", "cpp/binary-search-tree", "cpp/circular-buffer", "cpp/complex-numbers",
        "cpp/diamond", "cpp/dnd-character", "cpp/gigasecond", "cpp/kindergarten-garden", "cpp/knapsack", "cpp/meetup",
        "cpp/parallel-letter-frequency", "cpp/perfect-numbers", "cpp/robot-name", "cpp/space-age", "cpp/spiral-matrix",
        "cpp/sublist", "cpp/zebra-puzzle", "go/alphametics", "go/beer-song", "go/bowling", "go/counter",
        "go/crypto-square", "go/dnd-character", "go/hexadecimal", "go/markdown", "go/matrix", "go/palindrome-products",
        "go/pig-latin", "go/say", "go/sublist", "go/transpose", "go/variable-length-quantity", "go/wordy",
        "java/bowling", "java/connect", "java/custom-set", "java/house", "java/kindergarten-garden",
        "java/ocr-numbers", "java/phone-number", "java/pig-latin", "java/poker", "java/pov",
        "java/protein-translation", "java/resistor-color-trio", "java/sgf-parsing", "java/simple-linked-list",
        "java/state-of-tic-tac-toe", "java/tree-building", "java/wordy", "java/zipper", "javascript/alphametics",
        "javascript/binary", "javascript/book-store", "javascript/bottle-song", "javascript/complex-numbers",
        "javascript/go-counting", "javascript/grade-school", "javascript/list-ops", "javascript/palindrome-products",
        "javascript/phone-number", "javascript/pig-latin", "javascript/rational-numbers", "javascript/rectangles",
        "javascript/space-age", "javascript/wordy", "python/dominoes", "python/food-chain", "python/forth",
        "python/go-counting", "python/grep", "python/hangman", "python/pig-latin", "python/pov", "python/proverb",
        "python/scale-generator", "python/simple-linked-list", "python/transpose", "python/two-bucket", "rust/acronym",
        "rust/bowling", "rust/decimal", "rust/doubly-linked-list", "rust/fizzy", "rust/gigasecond",
        "rust/grade-school", "rust/macros", "rust/ocr-numbers", "rust/poker", "rust/react", "rust/robot-name",
        "rust/scale-generator", "rust/word-count", "rust/xorcism",
    }
)
_PUBLISHED_DEV = frozenset(
    {
        "cpp/bank-account", "cpp/clock", "cpp/crypto-square", "cpp/grade-school", "cpp/linked-list",
        "cpp/phone-number", "cpp/queen-attack", "cpp/yacht", "go/book-store", "go/bottle-song", "go/connect",
        "go/dominoes", "go/error-handling", "go/food-chain", "go/forth", "go/kindergarten-garden", "go/ledger",
        "go/octal", "go/paasio", "go/poker", "go/pov", "go/protein-translation", "go/react", "go/robot-simulator",
        "go/scale-generator", "go/simple-linked-list", "go/tree-building", "go/trinary", "go/two-bucket",
        "go/word-search", "go/zebra-puzzle", "java/affine-cipher", "java/all-your-base", "java/alphametics",
        "java/bank-account", "java/book-store", "java/bottle-song", "java/change", "java/circular-buffer",
        "java/dominoes", "java/food-chain", "java/forth", "java/go-counting", "java/hangman", "java/ledger",
        "java/mazy-mice", "java/palindrome-products", "java/pythagorean-triplet", "java/queen-attack",
        "java/rational-numbers", "java/react", "java/rest-api", "java/satellite", "java/series", "java/transpose",
        "java/twelve-days", "java/two-bucket", "java/variable-length-quantity", "java/word-search",
        "java/zebra-puzzle", "javascript/affine-cipher", "javascript/beer-song", "javascript/bowling",
        "javascript/connect", "javascript/food-chain", "javascript/forth", "javascript/grep", "javascript/house",
        "javascript/killer-sudoku-helper", "javascript/ledger", "javascript/meetup", "javascript/ocr-numbers",
        "javascript/parallel-letter-frequency", "javascript/poker", "javascript/promises", "javascript/queen-attack",
        "javascript/react", "javascript/resistor-color-trio", "javascript/rest-api", "javascript/robot-name",
        "javascript/say", "javascript/scale-generator", "javascript/simple-linked-list",
        "javascript/state-of-tic-tac-toe", "javascript/sum-of-multiples", "javascript/tournament",
        "javascript/transpose", "javascript/triangle", "javascript/twelve-days", "javascript/two-bucket",
        "javascript/variable-length-quantity", "javascript/word-search", "javascript/zebra-puzzle",
        "javascript/zipper", "python/affine-cipher", "python/beer-song", "python/book-store", "python/bottle-song",
        "python/bowling", "python/connect", "python/dot-dsl", "python/grade-school", "python/list-ops",
        "python/paasio", "python/phone-number", "python/poker", "python/react", "python/rest-api", "python/robot-name",
        "python/sgf-parsing", "python/tree-building", "python/variable-length-quantity", "python/wordy",
        "python/zebra-puzzle", "python/zipper", "rust/accumulate", "rust/alphametics", "rust/book-store",
        "rust/dot-dsl", "rust/forth", "rust/grep", "rust/luhn-from", "rust/nucleotide-codons",
        "rust/parallel-letter-frequency", "rust/pig-latin", "rust/say", "rust/simple-cipher", "rust/two-bucket",
        "rust/variable-length-quantity", "rust/wordy",
    }
)


def _published_split(case: Case) -> str | None:
    if case.id in _PUBLISHED_HELDOUT:
        return "heldout"
    return "dev" if case.id in _PUBLISHED_DEV else None


def _is_protected_build_path(p: Path) -> bool:
    if p.name in _PROTECTED_BUILD_FILES or p.name.startswith("jest.config."):
        return True
    return len(p.parts) >= 2 and p.parts[0] == ".cargo" and p.name.startswith("config")


def _has_workspace_symlinks(workspace_dir: Path) -> bool:
    """Return True if the candidate patch introduced any symlink in the index or working tree."""
    raw_diff = workspace._git(workspace_dir, "diff", "--cached", "--raw", "--no-renames", "-z")
    if raw_diff:
        tokens = raw_diff.split("\0")
        for idx in range(0, len(tokens) - 1, 2):
            meta = tokens[idx]
            if meta.startswith(":"):
                fields = meta[1:].split()
                if len(fields) >= 2 and fields[1] == "120000":
                    return True
    for dirpath, dirs, files in os.walk(workspace_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d != ".git"]
        base = Path(dirpath)
        for name in dirs:
            if (base / name).is_symlink():
                return True
        for name in files:
            if (base / name).is_symlink():
                return True
    return False


def _is_test_relpath(rel: str, configured_tests: set[str]) -> bool:
    if rel in configured_tests:
        return True
    p = Path(rel)
    parts = p.parts
    if parts and parts[0] in ("test", "tests", "benches"):
        return True
    if len(parts) >= 2 and parts[:2] == ("src", "test"):
        return True
    name = p.name
    return (
        name.endswith("_test.py")
        or name.endswith("_test.go")
        or name.endswith("_test.cpp")
        or name.endswith(".spec.js")
        or name.endswith("Test.java")
    )


def _map_reference_files(lang: str, solution_files: list[str], example_files: list[str]) -> dict[str, str]:
    """Map each upstream `.meta/example.*` path to its target workspace path."""
    mapped: dict[str, str] = {}
    if lang == "java":
        prefix = ".meta/src/reference/java/"
        for ex in example_files:
            if ex.startswith(prefix):
                mapped[ex] = "src/main/java/" + ex[len(prefix) :]
        return mapped

    sol_by_ext: dict[str, list[str]] = defaultdict(list)
    for sol in solution_files:
        if sol != "Cargo.toml":
            sol_by_ext[Path(sol).suffix].append(sol)
    for ex in example_files:
        ext = Path(ex).suffix
        cands = sol_by_ext.get(ext, [])
        if len(cands) == 1:
            mapped[ex] = cands[0]
        elif len(solution_files) == 1 and len(example_files) == 1:
            mapped[ex] = solution_files[0]
        else:
            eb = Path(ex).name
            matches = [s for s in solution_files if Path(s).name == eb]
            if len(matches) == 1:
                mapped[ex] = matches[0]
    return mapped


def _build_instructions(zf: zipfile.ZipFile, base_prefix: str, files_set: set[str], editable_files: Sequence[str]) -> str:
    """run_test_real's prompt: introduction + instructions + instructions.append, then the addendum."""
    text = ""
    for doc_rel in (".docs/introduction.md", ".docs/instructions.md", ".docs/instructions.append.md"):
        if doc_rel in files_set:
            text += zf.read(base_prefix + doc_rel).decode("utf-8")
        elif doc_rel == ".docs/instructions.md":
            raise ValueError(f"{base_prefix} has no .docs/instructions.md")
    file_list = " ".join(Path(rel).name for rel in editable_files if rel in files_set)
    return text + INSTRUCTIONS_ADDENDUM.format(file_list=file_list)


def _editable_files(cfiles: Mapping[str, Any], files_set: set[str]) -> list[str]:
    """run_test_real's solution set: config "solution" files minus build files, tests, examples, .meta, .docs."""
    tests = {str(p) for p in cfiles.get("test", [])}
    examples = {str(p) for p in cfiles.get("example", [])}
    out = []
    for rel in (str(p) for p in cfiles.get("solution", [])):
        if rel in _IGNORED_SOLUTION_FILES or rel in tests or rel in examples or rel.startswith((".meta/", ".docs/")):
            continue
        out.append(rel)
    return out


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    zip_path = raw / SOURCE_FILE
    if not zip_path.is_file():
        raise FileNotFoundError(f"Aider Polyglot source archive not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        entries = [n for n in zf.namelist() if not n.endswith("/")]
        if not entries:
            raise ValueError(f"{zip_path.name} is empty")
        root_prefix = entries[0].split("/")[0] + "/"
        ex_files: dict[tuple[str, str], list[str]] = defaultdict(list)
        for name in entries:
            if not name.startswith(root_prefix):
                continue
            rel = name[len(root_prefix) :]
            parts = rel.split("/")
            if len(parts) >= 5 and parts[0] in LANGUAGES and parts[1] == "exercises" and parts[2] == "practice":
                ex_files[(parts[0], parts[3])].append("/".join(parts[4:]))

        for (lang, slug), rel_list in sorted(ex_files.items()):
            fset = set(rel_list)
            base_prefix = f"{root_prefix}{lang}/exercises/practice/{slug}/"
            cfg_rel = ".meta/config.json"
            if cfg_rel not in fset:
                continue
            cfg = json.loads(zf.read(base_prefix + cfg_rel).decode("utf-8"))
            cfiles = cfg.get("files", {})
            editable_files = _editable_files(cfiles, fset)
            configured_tests = {str(p) for p in cfiles.get("test", [])}
            example_files = [str(p) for p in cfiles.get("example", [])]
            solution_files = [str(p) for p in cfiles.get("solution", [])]
            if not editable_files or not configured_tests:
                continue

            instructions = _build_instructions(zf, base_prefix, fset, editable_files)
            blurb = str(cfg.get("blurb") or "").strip()

            starter_files: dict[str, str] = {}
            test_files: dict[str, str] = {}
            binary_files: list[str] = []

            for rel in sorted(fset):
                if rel.startswith(_PRIVATE_DIR_PREFIXES):
                    continue
                raw_bytes = zf.read(base_prefix + rel)
                try:
                    text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    # Keep binary build wrappers (e.g. gradle-wrapper.jar) out of JSONL; extract from archive on demand.
                    binary_files.append(rel)
                    continue
                if _is_test_relpath(rel, configured_tests):
                    test_files[rel] = text
                else:
                    starter_files[rel] = text

            ref_mapping = _map_reference_files(lang, solution_files, example_files)
            reference_files: dict[str, str] = {}
            for ex_rel, target_rel in sorted(ref_mapping.items()):
                if ex_rel in fset:
                    reference_files[target_rel] = zf.read(base_prefix + ex_rel).decode("utf-8")

            cid = f"{lang}/{slug}"
            payload = {
                "language": lang,
                "exercise": slug,
                "blurb": blurb,
                "instructions": instructions,
                "editable_files": editable_files,
                "starter_files": starter_files,
            }
            aux = {
                "test_files": test_files,
                "binary_files": binary_files,
                "archive_prefix": f"{lang}/exercises/practice/{slug}/",
            }
            answer = {
                "language": lang,
                "exercise": slug,
                "editable_files": editable_files,
                "test_file_names": sorted(test_files),
                "reference_files": reference_files,
                "band": lang,
            }
            yield Case(id=cid, payload=payload, group=cid, aux=aux), answer


def _copy_binary_wrappers(case: Case, root: ExecutionRoot, data_root: Path | None) -> None:
    """Optionally extract binary build wrappers (such as `gradle-wrapper.jar`) from the pinned raw archive."""
    base_dir = (data_root or dataset.default_data_dir()).expanduser() / "aider_polyglot"
    zip_path = base_dir / "raw" / SOURCE_FILE
    if not zip_path.is_file():
        return
    lang = str(case.payload.get("language", ""))
    slug = str(case.payload.get("exercise", ""))
    if not lang or not slug:
        return
    with zipfile.ZipFile(zip_path) as zf:
        entries = zf.namelist()
        if not entries:
            return
        prefix = f"{entries[0].split('/')[0]}/{lang}/exercises/practice/{slug}/"
        for name in entries:
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            rel = name[len(prefix) :]
            if rel.startswith(_PRIVATE_DIR_PREFIXES):
                continue
            if rel.endswith(".jar"):
                dest = root.path_in_workspace(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))


def _init_workspace_git(workspace_dir: Path) -> None:
    env = worker_env()
    git_base = ["git", "-C", str(workspace_dir), "-c", "user.email=benchrunner@example.invalid", "-c", "user.name=BenchRunner"]
    subprocess.run([*git_base, "init", "-q", "-b", "main"], check=True, env=env, capture_output=True, text=True)
    subprocess.run([*git_base, "add", "-A"], check=True, env=env, capture_output=True, text=True)
    subprocess.run([*git_base, "commit", "-qm", "starter"], check=True, env=env, capture_output=True, text=True)


def prepare_workspace(case: Case, root: ExecutionRoot, *, data_root: Path | None = None) -> None:
    """Stage exercise starter files cleanly into `root.workspace` and seal a starter git commit."""
    starter_files = case.payload.get("starter_files")
    if not isinstance(starter_files, Mapping) or not starter_files:
        raise ScoringError(f"aider_polyglot case {case.id!r} missing starter_files")

    for rel, content in sorted(starter_files.items()):
        dest = root.path_in_workspace(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(str(content), encoding="utf-8")
        if Path(rel).name == "gradlew":
            os.chmod(dest, 0o755)

    _copy_binary_wrappers(case, root, data_root)
    _init_workspace_git(root.workspace)


def _resolve_hidden_tests(case: Case, answer: Mapping[str, Any], data_root: Path | None) -> dict[str, str]:
    if isinstance(answer.get("test_files"), Mapping) and answer["test_files"]:
        return {str(k): str(v) for k, v in answer["test_files"].items()}
    base_dir = (data_root or dataset.default_data_dir()).expanduser() / "aider_polyglot"
    aux_map = dataset.aux(base_dir)
    entry = aux_map.get(case.id)
    if isinstance(entry, Mapping) and isinstance(entry.get("test_files"), Mapping) and entry["test_files"]:
        return {str(k): str(v) for k, v in entry["test_files"].items()}
    raise ScoringError(f"missing hidden test_files in aux.jsonl for aider_polyglot case {case.id!r}")


def _protect_workspace_files(workspace_dir: Path, test_files: Mapping[str, str], editable_files: set[str]) -> None:
    """Restore any candidate tampering with build configs or test paths before overlaying hidden tests."""
    changed = workspace._git(workspace_dir, "diff", "--cached", "--name-only", "--no-renames", "-z").split("\0")
    test_paths = {Path(rel) for rel in test_files}
    protected: list[str] = []
    for rel in changed:
        if not rel:
            continue
        p = Path(rel)
        is_protected_build = _is_protected_build_path(p) and rel not in editable_files
        is_test_collision = p in test_paths or any(p in tp.parents for tp in test_paths)
        if is_protected_build or is_test_collision:
            protected.append(rel)
    if protected:
        # Untracked additions in protected/test paths must be removed without resolving symlinks;
        # tracked files are restored cleanly to HEAD.
        tracked = set(workspace._git(workspace_dir, "ls-tree", "-r", "--name-only", "HEAD").splitlines())
        to_restore = [rel for rel in protected if rel in tracked]
        to_remove = [rel for rel in protected if rel not in tracked]
        if to_restore:
            workspace._git(workspace_dir, "--literal-pathspecs", "restore", "--source=HEAD", "--staged", "--worktree", "--", *to_restore)
        if to_remove:
            for rel in to_remove:
                rel_p = Path(rel)
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise ScoringError(f"invalid protected path in candidate patch: {rel!r}")
                raw_target = workspace_dir / rel_p
                if raw_target.is_symlink() or raw_target.is_file():
                    raw_target.unlink()
                elif raw_target.is_dir():
                    shutil.rmtree(raw_target)
            workspace._git(workspace_dir, "--literal-pathspecs", "rm", "-rf", "--cached", "--ignore-unmatch", "--", *to_remove)


# `pytest` with no arguments in the exercise directory (run_unit_tests). pytest is imported from the
# evaluator's read-only site-packages before any workspace module can shadow it.
def _pytest_main(packages_dir: str) -> str:
    return (
        "import os, sys\n"
        f"_p = {packages_dir!r}\n"
        "if _p and os.path.isdir(_p):\n"
        "    sys.path.insert(0, _p)\n"
        "import pytest\n"
        "sys.exit(pytest.main([]))\n"
    )


_DOCKER_INFRA_MARKERS: tuple[str, ...] = (
    "Unable to find image",
    "Cannot connect to the Docker daemon",
    "pull access denied",
    "manifest unknown",
)

# Upstream's Dockerfile installs these; the exercises that need them say so in their build files.
_BOOST_HEADER = Path("/usr/include/boost/version.hpp")
_TBB_HEADER = Path("/usr/include/tbb/tbb.h")
_TBB_ALT_HEADERS = (
    Path("/usr/include/oneapi/tbb.h"),
    Path("/opt/homebrew/include/tbb/tbb.h"),
    Path("/opt/homebrew/include/oneapi/tbb.h"),
    Path("/usr/local/include/tbb/tbb.h"),
    Path("/usr/local/include/oneapi/tbb.h"),
)
_BOOST_ALT_HEADERS = (
    Path("/opt/homebrew/include/boost/version.hpp"),
    Path("/usr/local/include/boost/version.hpp"),
)


def toolchain_dir(name: str, data_root: Path | None = None) -> Path:
    """Operator-prepared offline cache (`npm-install`, `gradle-home`, `cargo-home`); see the module docstring."""
    return (data_root or dataset.default_data_dir()).expanduser() / "aider_polyglot" / "toolchains" / name


def _system_tool(name: str) -> str | None:
    """A toolchain binary the sandbox may bind: on PATH and not inside the host user's HOME."""
    found = shutil.which(name)
    if not found:
        return None
    return None if Path(found).resolve().is_relative_to(Path.home().resolve()) else found


def _cargo_needs_crates(cargo_toml: str) -> bool:
    deps = re.search(r"^\[dependencies\]\s*$(.*?)(?=^\[|\Z)", cargo_toml, re.M | re.S)
    return bool(deps and re.search(r"^\s*[A-Za-z0-9_-]+\s*=", deps.group(1), re.M))


def missing_toolchain(language: str, starter_files: Mapping[str, Any] | None = None, data_root: Path | None = None) -> list[str]:
    """What this host lacks to run upstream's test command for `language` (one exercise, or all when None)."""
    from .. import sandbox

    problem = sandbox.isolation_problem()
    missing: list[str] = [problem] if problem else []

    def need(*tools: str) -> None:
        missing.extend(f"'{tool}' (system install outside HOME)" for tool in tools if not _system_tool(tool))

    build = "\n".join(str(v) for k, v in (starter_files or {}).items() if Path(k).name in ("CMakeLists.txt", "Cargo.toml"))
    every = starter_files is None
    if language == "python":
        if importlib.util.find_spec("pytest") is None:
            missing.append(f"pytest in the evaluator Python {sys.executable}")
    elif language == "cpp":
        need("bash", "cmake", "make", "c++")
        boost_ok = _BOOST_HEADER.is_file() or (sys.platform == "darwin" and any(h.is_file() for h in _BOOST_ALT_HEADERS))
        tbb_ok = _TBB_HEADER.is_file() or any(h.is_file() for h in _TBB_ALT_HEADERS)
        if (every or "Boost" in build) and not boost_ok:
            missing.append("Boost headers (libboost-all-dev)")
        if (every or "TBB" in build) and not tbb_ok:
            missing.append("TBB headers (libtbb-dev)")
    elif language == "go":
        need("go")
    elif language == "rust":
        need("cargo", "rustc")
        if (every or _cargo_needs_crates(build)) and not (toolchain_dir("cargo-home", data_root) / "registry").is_dir():
            missing.append(f"offline crate cache {toolchain_dir('cargo-home', data_root)}")
    elif language == "javascript":
        need("bash", "node", "npm")
        if not (toolchain_dir("npm-install", data_root) / "node_modules" / ".bin" / "jest").exists():
            missing.append(f"upstream's npm package set at {toolchain_dir('npm-install', data_root)}")
    elif language == "java":
        need("sh", "javac")
        if not (toolchain_dir("gradle-home", data_root) / "wrapper" / "dists").is_dir():
            missing.append(f"offline Gradle home {toolchain_dir('gradle-home', data_root)}")
    else:
        missing.append(f"a verifier for language {language!r}")
    return missing


def toolchain_problems(data_root: Path | None = None) -> list[str]:
    return [f"{lang}: {', '.join(m)}" for lang in LANGUAGES if (m := missing_toolchain(lang, None, data_root))]


def require_toolchains() -> None:
    problems = toolchain_problems()
    if problems:
        raise Misconfigured(
            "aider_polyglot cannot run upstream's test commands on this host; missing "
            + "; ".join(problems)
            + ". Install the toolchains outside HOME and build the offline caches described in benchrunner.sets.aider_polyglot."
        )


def _isolated_command(
    root: ExecutionRoot,
    cmd: Sequence[str],
    *,
    chdir: str = "/workspace",
    ro_binds: Mapping[Path, str] | None = None,
) -> list[str]:
    """Wrap an untrusted language toolchain command in a networkless sandbox (Linux `bwrap` or macOS Seatbelt)."""
    from .. import sandbox

    exe = Path(cmd[0]).resolve()
    ro_paths: list[Path | tuple[Path, str]] = []
    if not exe.is_relative_to("/usr") and not exe.is_relative_to("/bin"):
        home = Path.home().resolve()
        if exe.is_relative_to(home):
            raise ScoringError(
                f"aider_polyglot toolchain {exe} lives under host HOME; run with container_image or a system toolchain"
            )
        prefix = exe.parent.parent
        if prefix != Path("/") and prefix.is_dir():
            ro_paths.append(prefix)
    for host, inside in (ro_binds or {}).items():
        ro_paths.append((host, inside))
    argv = sandbox.isolate_command(
        cmd,
        root=root,
        ro_paths=ro_paths,
        chdir=chdir,
        workspace_rw=True,
    )
    if sys.platform != "darwin":
        idx = argv.index("--chdir")
        argv[idx:idx] = ["--bind", str(root.scratch), "/scratch"]
    return argv


def _check_verifier_infra(
    res: ManagedRun,
    *,
    lang: str,
    case_id: str,
    container_image: str | None,
) -> tuple[str, str]:
    """Validate cleanup and Bubblewrap/Docker isolation health; return `(stdout_tail, stderr_tail)`.

    A timeout is not an infrastructure failure here: upstream counts it as a failed attempt.
    """
    stderr_tail = res.stderr_path.read_text(encoding="utf-8", errors="replace").strip()[-400:]
    stdout_tail = res.stdout_path.read_text(encoding="utf-8", errors="replace").strip()[-400:]
    if res.cleanup_status is not CleanupStatus.OK:
        raise ScoringError(f"aider_polyglot {lang} verifier cleanup failed for {case_id!r}")
    if res.timed_out:
        return stdout_tail, stderr_tail
    if container_image:
        if res.returncode in (125, 126, 127) or any(marker in stderr_tail for marker in _DOCKER_INFRA_MARKERS):
            raise ScoringError(
                f"aider_polyglot {lang} Docker runtime/image error for {case_id!r} ({container_image}, rc={res.returncode}): "
                f"{stderr_tail or stdout_tail}"
            )
    elif "bwrap:" in stderr_tail:
        raise ScoringError(f"aider_polyglot {lang} verifier isolation failed: {stderr_tail}")
    return stdout_tail, stderr_tail


def _run_isolated(
    case: Case,
    root: ExecutionRoot,
    cmd: Sequence[str],
    *,
    lang: str,
    name: str,
    timeout_s: float,
    chdir: str = "/workspace",
    env_extra: Mapping[str, str] | None = None,
    ro_binds: Mapping[Path, str] | None = None,
    container_image: str | None = None,
) -> ManagedRun:
    """Execute `cmd` in a networkless Docker container or Bubblewrap sandbox and verify infra health."""
    runtime = {"HOME": "/tmp", "TMPDIR": "/tmp", **(dict(env_extra) if env_extra else {})}
    if container_image:
        labels = container_labels("aider_polyglot", case.id, 0, f"{root.nonce}-{name}")
        try:
            res = run_in_container(
                container_image,
                cmd,
                labels=labels,
                scratch=root.home,
                mounts={root.workspace: "/workspace", root.scratch: "/scratch"},
                workdir=chdir,
                env=runtime,
                network="none",
                hard_timeout_s=timeout_s,
                name=name,
            )
        except (RuntimeError, OSError) as exc:
            raise ScoringError(
                f"aider_polyglot {lang} verifier requires Docker runtime with image {container_image!r} for {case.id!r}: {exc}"
            ) from exc
    else:
        tool_dir = [str(Path(cmd[0]).parent)] if Path(cmd[0]).is_absolute() else []
        default_bins = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] if sys.platform == "darwin" else ["/usr/local/bin", "/usr/bin", "/bin"]
        runtime.setdefault("PATH", ":".join(dict.fromkeys([*tool_dir, *default_bins])))
        run_cwd = root.workspace
        actual_cmd = list(cmd)
        if sys.platform == "darwin":
            if chdir.startswith("/scratch/"):
                run_cwd = root.scratch / chdir.removeprefix("/scratch/")
            elif chdir == "/scratch":
                run_cwd = root.scratch
            runtime = {
                k: (str(root.scratch) + v.removeprefix("/scratch") if isinstance(v, str) and v.startswith("/scratch") else v)
                for k, v in runtime.items()
            }
            if ro_binds:
                for host_path, mount_path in ro_binds.items():
                    actual_cmd = [part.replace(mount_path, str(host_path)) for part in actual_cmd]
        argv = _isolated_command(root, actual_cmd, chdir=chdir, ro_binds=ro_binds)
        env = clean_env(root, extra=runtime)
        res = run_managed(argv, cwd=run_cwd, env=env, scratch=root.home, hard_timeout_s=timeout_s, name=name)
    _check_verifier_infra(res, lang=lang, case_id=case.id, container_image=container_image)
    return res


def _run_pytest(
    case: Case,
    root: ExecutionRoot,
    *,
    timeout_s: float,
    python_exe: Path | None,
    container_image: str | None,
) -> ManagedRun:
    from .. import sandbox

    runtime = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "", "PYTEST_PLUGINS": "", "HOME": "/tmp", "TMPDIR": "/tmp"}
    if container_image:
        args = ["-I", "-c", _pytest_main("/packages")]
        labels = container_labels("aider_polyglot", case.id, 0, f"{root.nonce}-pytest")
        try:
            res = run_in_container(
                container_image,
                ["python", *args],
                labels=labels,
                scratch=root.home,
                mounts={root.workspace: "/workspace", root.scratch: "/scratch"},
                workdir="/workspace",
                env=runtime,
                network="none",
                hard_timeout_s=timeout_s,
                name="polyglot-pytest",
            )
        except (RuntimeError, OSError) as exc:
            raise ScoringError(
                f"aider_polyglot Python verifier requires Docker runtime with image {container_image!r} for {case.id!r}: {exc}"
            ) from exc
    else:
        py = Path(python_exe) if python_exe is not None else Path(sys.executable)
        if not py.is_file():
            raise ScoringError(f"aider_polyglot Python verifier executable not found: {py}")
        packages_dir = str(sandbox.venv_site_packages(py) or "") if sys.platform == "darwin" else "/packages"
        args = ["-I", "-c", _pytest_main(packages_dir)]
        argv = [*isolated_python(root, py, verifier=True), *args]
        env = clean_env(root, extra=runtime)
        res = run_managed(argv, cwd=root.workspace, env=env, scratch=root.home, hard_timeout_s=timeout_s, name="polyglot-pytest")
    _stdout, stderr_tail = _check_verifier_infra(res, lang="python", case_id=case.id, container_image=container_image)
    if not res.timed_out and "No module named 'pytest'" in stderr_tail:
        target = container_image or str(python_exe or sys.executable)
        raise ScoringError(f"aider_polyglot Python verifier requires 'pytest' installed in {target}")
    return res


def _seed_cache(root: ExecutionRoot, name: str, data_root: Path | None) -> str:
    """Copy an offline cache into this grade's scratch so a candidate's build cannot poison the shared one."""
    target = root.scratch / name
    source = toolchain_dir(name, data_root)
    if source.is_dir():
        shutil.copytree(source, target, symlinks=True)
    else:
        target.mkdir()
    return f"/scratch/{name}"


def run_unit_tests(
    case: Case,
    root: ExecutionRoot,
    language: str,
    slug: str,
    test_files: Mapping[str, str],
    *,
    timeout_s: float = TEST_TIMEOUT_S,
    data_root: Path | None = None,
    python_exe: Path | None = None,
    container_image: str | None = None,
) -> ManagedRun:
    """Upstream's per-attempt test run over a workspace whose test files are already restored."""
    if language == "java":
        for rel in sorted(test_files):
            if rel.endswith(".java"):
                path = root.path_in_workspace(rel)
                path.write_text(_DISABLED.sub("", path.read_text(encoding="utf-8")), encoding="utf-8")
    if language == "python":
        return _run_pytest(case, root, timeout_s=timeout_s, python_exe=python_exe, container_image=container_image)

    def tool(name: str) -> str:
        return name if container_image else (_system_tool(name) or name)

    def run(cmd: list[str], **kwargs: Any) -> ManagedRun:
        return _run_isolated(
            case, root, cmd, lang=language, name=f"polyglot-{language}-test", timeout_s=timeout_s, container_image=container_image, **kwargs
        )

    if language == "cpp":
        # cpp-test.sh builds in the exercise directory, whose name the exercise's CMakeLists.txt uses as the target.
        src_dir = safe_path(root.scratch, slug)
        shutil.copytree(root.workspace, src_dir, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        return run([tool("bash"), "-c", CPP_TEST_SH], chdir="/scratch/" + src_dir.relative_to(root.scratch.resolve()).as_posix())
    if language == "go":
        env = {"GOCACHE": "/scratch/gocache", "GOPATH": "/scratch/gopath", "GOPROXY": "off", "GOTOOLCHAIN": "local"}
        return run([tool("go"), "test", "./..."], env_extra=env)
    if language == "rust":
        cargo_home = "/scratch/cargo-home" if container_image else _seed_cache(root, "cargo-home", data_root)
        env = {"CARGO_TARGET_DIR": "/scratch/target", "CARGO_HOME": cargo_home, "CARGO_NET_OFFLINE": "true"}
        return run([tool("cargo"), "test", "--", "--include-ignored"], env_extra=env)
    if language == "javascript":
        binds = {} if container_image else {toolchain_dir("npm-install", data_root): "/npm-install"}
        return run([tool("bash"), "-c", NPM_TEST_SH], ro_binds=binds)
    if language == "java":
        gradle_home = "/scratch/gradle-home" if container_image else _seed_cache(root, "gradle-home", data_root)
        return run([tool("sh"), "./gradlew", "test", "--offline"], env_extra={"GRADLE_USER_HOME": gradle_home})
    raise ScoringError(f"unsupported aider_polyglot language {language!r} for case {case.id!r}")


def grade(
    case: Case,
    output: Mapping[str, Any] | None,
    answer: Mapping[str, Any],
    *,
    timeout_s: float = TEST_TIMEOUT_S,
    data_root: Path | None = None,
    python_exe: Path | None = None,
    container_image: str | None = None,
) -> dict[str, float]:
    """One upstream attempt: apply the candidate diff, restore the tests, run upstream's command; exit 0 passes."""
    if output is None or not isinstance(output, Mapping):
        return {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}
    patch = str(output.get("patch", ""))
    if not patch.strip():
        return {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}

    language = str(answer.get("language") or case.payload.get("language") or "").strip().lower()
    slug = str(answer.get("exercise") or case.payload.get("exercise") or case.id.split("/")[-1]).strip()
    editable_files = {str(p) for p in answer.get("editable_files", case.payload.get("editable_files", ()))}
    if container_image is None:
        starter = case.payload.get("starter_files")
        missing = missing_toolchain(language, starter if isinstance(starter, Mapping) else {}, data_root)
        if language == "python" and python_exe is not None:
            missing = [m for m in missing if not m.startswith("pytest")]
        if missing:
            raise ScoringError(f"aider_polyglot {language} verifier for {case.id!r} requires {', '.join(missing)}")
    test_files = _resolve_hidden_tests(case, answer, data_root)

    with tempfile.TemporaryDirectory(prefix="br-polyglot-grade-") as tmp:
        root = ExecutionRoot.create(Path(tmp), prefix="polyglot")
        try:
            prepare_workspace(case, root, data_root=data_root)

            # 1. Apply candidate patch.
            p_file = root.home / "candidate.patch"
            p_file.write_text(patch, encoding="utf-8")
            ap = subprocess.run(
                ["git", "-C", str(root.workspace), "apply", "--index", "--whitespace=nowarn", str(p_file)],
                env=worker_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            if ap.returncode != 0 or _has_workspace_symlinks(root.workspace):
                return {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}

            # 2. Protect build/config files and copy the exercise's original test files back (run_unit_tests).
            _protect_workspace_files(root.workspace, test_files, editable_files)
            resolved_ws = root.workspace.resolve()
            for rel, content in sorted(test_files.items()):
                rel_p = Path(rel)
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise ScoringError(f"invalid hidden test path: {rel!r}")
                cur = root.workspace
                for part in rel_p.parts:
                    cur = cur / part
                    if cur.is_symlink():
                        raise ScoringError(f"unexpected symlink in required test path: {rel!r}")
                dest = root.path_in_workspace(rel)
                if dest.resolve() != resolved_ws / rel_p:
                    raise ScoringError(f"unexpected symlink in required test path: {rel!r}")
                if dest.is_dir():
                    shutil.rmtree(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            # 3. Upstream's test command for the language: exit code 0 passes, a timeout is a failed attempt.
            res = run_unit_tests(
                case,
                root,
                language,
                slug,
                test_files,
                timeout_s=timeout_s,
                data_root=data_root,
                python_exe=python_exe,
                container_image=container_image,
            )
            if res.timed_out:
                return {"resolved": 0.0, "score": 0.0, "patch_applied": 1.0, "timed_out": 1.0}
            resolved = float(res.returncode == 0)
            return {"resolved": resolved, "score": resolved, "patch_applied": 1.0}
        finally:
            root.cleanup()


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling-check workspace solver writing each exercise's official upstream reference solution."""

    def _solve(case: Case, ws: Path, _mission: str, _scratch: Path) -> SolveResult:
        ref_files = answers[case.id].get("reference_files", {})
        if not isinstance(ref_files, Mapping) or not ref_files:
            raise ScoringError(f"missing reference_files for aider_polyglot case {case.id!r}")
        for rel, content in sorted(ref_files.items()):
            dest = safe_path(ws, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")
        return SolveResult(output={"applied": "reference"})

    return FunctionSolver(name="aider-polyglot-gold", workspace_fn=_solve)


BENCHMARK = dataclasses.replace(
    workspace.benchmark(
        "aider_polyglot",
        read,
        prepare_workspace=prepare_workspace,
        verify_workspace=None,  # Artifact-capture during run; hidden tests execute strictly inside grade().
        grade_fn=grade,
        metric="resolved",
        area="Software and digital systems",
        mission="Implement the exercise described in `instructions` by editing the starter files inside the workspace.",
        sources=SOURCES,
        licence="Apache-2.0",
        heldout=0.5,
        placed=_published_split,
        scale=score.Scale(floor=0.0, ceiling=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_CHECKS,
            repo=AIDER_REPO,
            commit=AIDER_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=AIDER_COMMIT,
            scorer_symbol=SCORER_SYMBOL,
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=_SCORER_NOTE,
    check_ready=require_toolchains,
    grading_revision=f"aider@{AIDER_COMMIT[:12]}:run_unit_tests",
)
