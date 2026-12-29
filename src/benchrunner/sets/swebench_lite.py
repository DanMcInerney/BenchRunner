"""SWE-bench Lite: real GitHub issue resolution, graded by SWE-bench's own evaluation harness.

Upstream of record: `SWE-bench/SWE-bench` @ `02e7a74ffd0b707aab73d203fe87bdc7c76afc8e` (v5.0.2+, MIT),
`swebench/harness/run_evaluation.py::run_instance` -> `swebench/harness/grading.py::get_eval_report`.
Data: `SWE-bench/SWE-bench_Lite` @ `b0dde109` (v5 release). Since v5 every dataset row carries the
instance's own `eval_script` (upstream's test command for that repo and version, with `test_patch`
inline), `log_parser`, `eval_type` and the official per-instance evaluation `image`.

This module owns the SWE-bench harness driver shared by `swebench_lite`, `swebench_verified` and
`swebench_multilingual`:

- `prepare_workspace` clones the repository from a local bare mirror and seals git history at
  `base_commit` (`sandbox.seal_git_repo`). Only the solver's diff (`patch`) leaves the workspace;
  `test_patch`, `FAIL_TO_PASS`/`PASS_TO_PASS` and `eval_script` stay in `key.jsonl`.
- `grade` writes the instance and the candidate diff to a one-row dataset/predictions pair and runs
  upstream's `python -m swebench.harness.run_evaluation` (pinned commit, its own venv, `.env` loading
  disabled, stripped environment) against the instance's official image. Upstream applies the diff
  (`git apply` / `--3way` / `--reject` / `patch --fuzz=5`), runs `eval_script`, parses the log with the
  instance's `log_parser` and declares the instance resolved only if every FAIL_TO_PASS and every
  PASS_TO_PASS test passes (`get_resolution_status == RESOLVED_FULL`). BenchRunner reads `resolved`
  from upstream's `report.json`; it never runs tests itself.

Outcome mapping (upstream verdict -> BenchRunner):
- empty or missing diff -> 0.0 (upstream: "empty patch", unresolved; nothing is run).
- report.json written -> `resolved` as upstream decided it, except a report upstream flags as an
  environment-tier `infra_failure` -> `ScoringError` (upstream counts it unresolved; AGENTS.md keeps
  infrastructure failures unmeasured).
- no report, `>>>>> Patch Apply Failed` in the harness log -> 0.0 (the diff did not apply).
- no report, tests exceeded upstream's 1800 s limit -> 0.0 (upstream: unresolved).
- anything else (image missing, container failure, harness crash) -> `ScoringError`.

Environment: upstream's images and Dockerfiles are linux/amd64 only (`FROM --platform=linux/amd64`,
linux-64 conda builds). A host whose Docker daemon cannot execute linux/amd64 containers cannot
reproduce upstream's environment, so `check_ready` raises `Misconfigured` there instead of grading
in a substitute environment.

Setup (from a clean checkout, after `benchrunner ingest swebench_lite --fetch`):

    python -m benchrunner.sets.swebench_lite setup swebench_lite [swebench_verified ...]

builds the bare git mirrors `prepare_workspace` clones from (`<data>/swebench_lite/mirrors/`) and the
pinned harness venv (`<data>/swebench_harness/<commit>/venv`). `--split dev` limits the mirrors to
the repositories of one split.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import dataset, resources, score, workspace
from ..benchmark import Benchmark
from ..dataset import Case, Source
from ..sandbox import (
    ExecutionRoot,
    HostLease,
    clean_env,
    run_managed,
    seal_git_repo,
    worker_env,
)
from ..types import FunctionSolver, Misconfigured, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin

COMMIT = "b0dde1093fe417d83b7184254edf8199c1f0dff5"
SOURCES = (
    Source(
        file="dev.parquet",
        url=f"https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite/resolve/{COMMIT}/data/dev-00000-of-00001.parquet",
        sha256="b90bcbfaca1b5f65155500124a977876c264a4003ab384aca4dfc39a54bef89f",
    ),
    Source(
        file="test.parquet",
        url=f"https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite/resolve/{COMMIT}/data/test-00000-of-00001.parquet",
        sha256="438e281d80587aa7be470896ce410557002fde02d2ceee3e099331d308f62dd3",
    ),
)

HARNESS_REPO = "SWE-bench/SWE-bench"
HARNESS_COMMIT = "02e7a74ffd0b707aab73d203fe87bdc7c76afc8e"
HARNESS_PACKAGE = f"swebench @ git+https://github.com/{HARNESS_REPO}@{HARNESS_COMMIT}"
HARNESS_PYTHON = "3.12"
HARNESS_SYMBOL = "swebench/harness/grading.py::get_eval_report"
HARNESS_TIMEOUT_S = 1800  # `run_evaluation --timeout` default: seconds for one instance's tests.
_PULL_ALLOWANCE_S = 3600  # Outer budget for upstream's image pull before its test clock starts.
_MODEL = "benchrunner"
_APPLY_PATCH_FAIL = ">>>>> Patch Apply Failed"  # swebench.harness.constants.APPLY_PATCH_FAIL
_TESTS_TIMED_OUT = "Test timed out after"  # run_instance's EvaluationError text for a test timeout

# Upstream's harness reads `.env` files at import (`swebench/harness/utils.py: load_dotenv()`), walking
# up from its own install path. Disable that before importing it so no host secret reaches it.
_HARNESS_BOOTSTRAP = (
    "import runpy, dotenv\n"
    "dotenv.load_dotenv = lambda *args, **kwargs: False\n"
    "runpy.run_module('swebench.harness.run_evaluation', run_name='__main__', alter_sys=True)\n"
)

_SCORER_NOTE = (
    "Graded by upstream's own harness (SWE-bench/SWE-bench run_evaluation.run_instance + grading.get_eval_report) "
    "on each instance's official linux/amd64 image; hosts that cannot run linux/amd64 containers are refused at "
    "check_ready. Departures: (1) a report upstream flags as an environment-tier infra_failure, and any harness, "
    "image or container failure, is unmeasured (ScoringError) where upstream counts it unresolved; "
    "(2) images are referenced by upstream's floating `:latest` tags, as upstream does, not by digest."
)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def _test_list(raw_val: Any) -> list[str]:
    """FAIL_TO_PASS / PASS_TO_PASS arrive as a list (v5 parquet) or a JSON-encoded list (older rows)."""
    if isinstance(raw_val, list):
        return [str(item) for item in raw_val]
    text = str(raw_val or "").strip()
    if not text:
        return []
    parsed = json.loads(text)
    return [str(item) for item in parsed] if isinstance(parsed, list) else [str(parsed)]


def harness_answer(row: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    """The key entry `grade` needs: everything upstream's `make_test_spec` reads plus the gold patch."""
    answer = {
        "repo": str(row["repo"]),
        "base_commit": str(row["base_commit"]),
        "version": str(row.get("version") or ""),
        "patch": str(row["patch"]),
        "test_patch": str(row["test_patch"]),
        "fail_to_pass": _test_list(row["FAIL_TO_PASS"]),
        "pass_to_pass": _test_list(row["PASS_TO_PASS"]),
        "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
        "eval_script": str(row["eval_script"]),
        "image": str(row["image"]),
        "log_parser": str(row["log_parser"]),
        "eval_type": str(row["eval_type"]),
    }
    if row.get("image_assets"):
        answer["image_assets"] = row["image_assets"]
    answer.update(extra)
    return answer


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as pq

    for split_name, fname in (("dev", "dev.parquet"), ("heldout", "test.parquet")):
        for row in pq.read_table(raw / fname).to_pylist():
            iid = str(row["instance_id"])
            payload = {
                "repo": str(row["repo"]),
                "base_commit": str(row["base_commit"]),
                "version": str(row["version"]),
                "problem_statement": str(row["problem_statement"]),
            }
            yield Case(id=iid, payload=payload, group=iid, split=split_name), harness_answer(row)


# ---------------------------------------------------------------------------------------------
# Workspace: bare mirrors and sealed checkouts
# ---------------------------------------------------------------------------------------------


def _base_dir(root: Path | None = None) -> Path:
    return (root or dataset.default_data_dir()).expanduser() / "swebench_lite"


def _mirror_dir(repo: str, root: Path | None = None) -> Path:
    return _base_dir(root) / "mirrors" / (repo.replace("/", "__") + ".git")


def ensure_mirror(repo: str, root: Path | None = None) -> Path:
    """Clone `https://github.com/<repo>.git` once as a local bare mirror (cross-process safe)."""
    mirror = _mirror_dir(repo, root)
    if (mirror / "HEAD").is_file():
        return mirror
    lock = mirror.parent / f".{mirror.name}.lock"
    with HostLease(lock):
        if (mirror / "HEAD").is_file():
            return mirror
        mirror.parent.mkdir(parents=True, exist_ok=True)
        tmp = mirror.with_suffix(".git.part")
        if tmp.exists():
            shutil.rmtree(tmp)
        subprocess.run(
            ["git", "clone", "--bare", "--quiet", f"https://github.com/{repo}.git", str(tmp)],
            check=True,
            env=worker_env(),
            capture_output=True,
            text=True,
        )
        tmp.rename(mirror)
        return mirror


def prepare_workspace(case: Case, root: ExecutionRoot, *, data_root: Path | None = None) -> None:
    """Clone from the cached bare mirror into `root.workspace` and seal git history at `base_commit`."""
    repo = str(case.payload["repo"])
    base_commit = str(case.payload["base_commit"])
    mirror = _mirror_dir(repo, data_root)
    if not (mirror / "HEAD").is_file():
        raise ScoringError(f"missing local mirror for {repo}; run `python -m benchrunner.sets.swebench_lite setup`")
    subprocess.run(
        ["git", "clone", "--no-hardlinks", "--quiet", str(mirror), str(root.workspace)],
        check=True,
        env=worker_env(),
        capture_output=True,
        text=True,
    )
    seal_git_repo(root.workspace, base_commit)


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Ceiling-check workspace solver applying each instance's official upstream gold `patch`."""

    def _solve(case: Case, ws: Path, _mission: str, scratch: Path) -> SolveResult:
        p = scratch / "gold.patch"
        p.write_text(str(answers[case.id]["patch"]), encoding="utf-8")
        subprocess.run(
            ["git", "-C", str(ws), "apply", "--whitespace=nowarn", str(p)], check=True, env=worker_env(), capture_output=True, text=True
        )
        return SolveResult(output={"applied": "gold"})

    return FunctionSolver(name="swebench-gold", workspace_fn=_solve)


# ---------------------------------------------------------------------------------------------
# Upstream harness: provisioning and readiness
# ---------------------------------------------------------------------------------------------


def harness_dir(root: Path | None = None) -> Path:
    return (root or dataset.default_data_dir()).expanduser() / "swebench_harness" / HARNESS_COMMIT


def harness_python(root: Path | None = None) -> Path | None:
    """The pinned harness venv's interpreter, or None when it is absent or built from another commit."""
    venv = harness_dir(root) / "venv"
    py = venv / "bin" / "python"
    stamps = list((venv / "lib").glob("python*/site-packages/swebench-*.dist-info/direct_url.json"))
    if not py.is_file() or len(stamps) != 1:
        return None
    try:
        commit = json.loads(stamps[0].read_text(encoding="utf-8"))["vcs_info"]["commit_id"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return py if commit == HARNESS_COMMIT else None


def ensure_harness(root: Path | None = None) -> Path:
    """Install upstream's harness at `HARNESS_COMMIT` into its own venv (never the BenchRunner venv)."""
    from .. import sandbox

    existing = harness_python(root)
    if existing is not None:
        return existing
    target = harness_dir(root)
    try:
        sandbox.ensure_venv(target / "venv", (HARNESS_PACKAGE,), python=HARNESS_PYTHON)
    except RuntimeError as exc:
        raise Misconfigured(f"SWE-bench harness install failed: {exc}") from exc
    installed = harness_python(root)
    if installed is None:
        raise Misconfigured(f"SWE-bench harness venv under {target} does not record commit {HARNESS_COMMIT}")
    return installed


@functools.cache
def amd64_problem() -> str | None:
    """Why this host cannot execute upstream's linux/amd64 evaluation images, or None if it can."""
    from .. import sandbox

    sandbox.docker_supports_platform.cache_clear()
    problem = sandbox.docker_supports_platform("linux/amd64")
    if problem is None:
        return None
    return (
        f"{problem}; upstream's SWE-bench images and Dockerfiles are linux/amd64 only; "
        "run on an x86_64 host or enable Rosetta/QEMU emulation for Docker"
    )


def _ingested_repos(bench_name: str, root: Path | None = None, split: str | None = None) -> list[str]:
    directory = (root or dataset.default_data_dir()).expanduser() / bench_name
    if not (directory / dataset.ITEMS).is_file():
        return []
    return sorted({str(case.payload["repo"]) for case in dataset.cases(directory, split=split)})


def readiness_problems(bench_name: str, root: Path | None = None) -> list[str]:
    """Everything missing before `bench_name` can run and be graded faithfully on this host."""
    problems: list[str] = []
    missing = [repo for repo in _ingested_repos(bench_name, root) if not (_mirror_dir(repo, root) / "HEAD").is_file()]
    if missing:
        problems.append(f"{len(missing)} bare git mirror(s) missing (e.g. {missing[0]})")
    if harness_python(root) is None:
        problems.append(f"the SWE-bench harness venv at commit {HARNESS_COMMIT[:12]} is not installed")
    amd64 = amd64_problem()
    if amd64:
        problems.append(amd64)
    return problems


def require_ready(bench_name: str) -> None:
    """`Benchmark.check_ready`: refuse at plan time rather than grade without upstream's environment."""
    problems = readiness_problems(bench_name)
    if problems:
        raise Misconfigured(
            f"{bench_name}: " + "; ".join(problems) + f". Prepare with `python -m benchrunner.sets.swebench_lite setup {bench_name}`."
        )


# ---------------------------------------------------------------------------------------------
# Upstream harness: grading
# ---------------------------------------------------------------------------------------------


def harness_instance(case: Case, answer: Mapping[str, Any], *, image: str | None = None) -> dict[str, Any]:
    """One dataset row in upstream's schema (`swebench.harness.utils.make_test_spec` reads these keys)."""
    instance = {
        "instance_id": case.id,
        "repo": str(answer["repo"]),
        "version": str(answer.get("version") or ""),
        "base_commit": str(answer["base_commit"]),
        "patch": str(answer["patch"]),
        "test_patch": str(answer["test_patch"]),
        "FAIL_TO_PASS": list(answer["fail_to_pass"]),
        "PASS_TO_PASS": list(answer["pass_to_pass"]),
        "environment_setup_commit": str(answer.get("environment_setup_commit") or ""),
        "eval_script": str(answer["eval_script"]),
        "image": image or str(answer["image"]),
        "log_parser": str(answer["log_parser"]),
        "eval_type": str(answer["eval_type"]),
    }
    if answer.get("image_assets"):
        instance["image_assets"] = answer["image_assets"]
    return instance


def _tail(path: Path, n: int = 600) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()[-n:]
    except OSError:
        return ""


def interpret_run(log_dir: Path, instance_id: str, harness_tail: str = "") -> dict[str, float]:
    """Map one upstream `run_instance` outcome (its log directory) onto BenchRunner's verdict."""
    report_path = log_dir / "report.json"
    if report_path.is_file():
        try:
            entry = json.loads(report_path.read_text(encoding="utf-8"))[instance_id]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ScoringError(f"unreadable SWE-bench report for {instance_id}: {exc}") from exc
        if not isinstance(entry, Mapping) or type(entry.get("resolved")) is not bool:
            raise ScoringError(f"malformed SWE-bench report for {instance_id}")
        if entry.get("infra_failure"):
            raise ScoringError(f"SWE-bench flagged an environment failure for {instance_id}: {entry.get('infra_failure_reason')}")
        out = {
            "resolved": float(entry["resolved"]),
            "score": float(entry["resolved"]),
            "patch_applied": 1.0,
            "tests_parsed": float(bool(entry.get("patch_successfully_applied"))),
        }
        status = entry.get("tests_status")
        if isinstance(status, Mapping):
            for kind, label in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
                bucket = status.get(kind) or {}
                ok, bad = len(bucket.get("success") or ()), len(bucket.get("failure") or ())
                out[f"{label}_passed"], out[f"{label}_total"] = float(ok), float(ok + bad)
        return out
    log = _tail(log_dir / "run_instance.log", 64 * 1024)
    if _APPLY_PATCH_FAIL in log:
        return {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}
    if _TESTS_TIMED_OUT in log:
        return {"resolved": 0.0, "score": 0.0, "patch_applied": 1.0, "timed_out": 1.0}
    detail = log[-600:] or harness_tail
    raise ScoringError(f"SWE-bench harness produced no report for {instance_id}: {detail}")


def _remove_container(name: str) -> None:
    """Remove the one container this grade created (exact name carries the run's nonce); never others."""
    if not shutil.which("docker"):
        return
    removed = resources.docker_cmd("rm", "--force", name)
    if removed.returncode and "No such container" not in removed.stderr:
        raise ScoringError(f"could not remove SWE-bench container {name}: {removed.stderr.strip()[-200:]}")


def run_harness(
    case: Case,
    patch: str,
    answer: Mapping[str, Any],
    *,
    image: str | None = None,
    timeout_s: int = HARNESS_TIMEOUT_S,
    python: Path | None = None,
) -> dict[str, float]:
    """Run upstream's `run_evaluation` on one instance and one candidate diff; return BenchRunner metrics.

    `image` substitutes the evaluation image (harness plumbing tests only: a substitute image is not
    upstream's environment, so `grade` never passes one).
    """
    py = python or harness_python()
    if py is None:
        raise ScoringError(f"SWE-bench harness venv missing; run `python -m benchrunner.sets.swebench_lite setup` ({case.id})")
    instance = harness_instance(case, answer, image=image)
    with tempfile.TemporaryDirectory(prefix="br-swe-harness-") as tmp:
        root = ExecutionRoot.create(Path(tmp), prefix="swe")
        run_id = f"br-{root.nonce}"
        dataset_path = root.workspace / "dataset.json"
        preds_path = root.workspace / "predictions.json"
        dataset_path.write_text(json.dumps([instance]), encoding="utf-8")
        preds_path.write_text(json.dumps([{"instance_id": case.id, "model_name_or_path": _MODEL, "model_patch": patch}]), encoding="utf-8")
        argv = [
            str(py),
            "-I",
            "-c",
            _HARNESS_BOOTSTRAP,
            "--dataset_name",
            str(dataset_path),
            "--split",
            "test",
            "--instance_ids",
            case.id,
            "--predictions_path",
            str(preds_path),
            "--max_workers",
            "1",
            "--run_id",
            run_id,
            "--timeout",
            str(int(timeout_s)),
        ]
        env = clean_env(
            root,
            allow_docker=True,
            extra={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHON_DOTENV_DISABLED": "1", "DO_NOT_TRACK": "1"},
        )
        container = f"sweb.eval.{case.id.lower()}.{run_id}"
        try:
            res = run_managed(
                argv,
                cwd=root.workspace,
                env=env,
                scratch=root.home,
                hard_timeout_s=float(timeout_s + _PULL_ALLOWANCE_S),
                name="swebench-harness",
            )
        finally:
            _remove_container(container)
        harness_tail = (_tail(res.stderr_path) or _tail(res.stdout_path))[-600:]
        if res.timed_out:
            raise ScoringError(f"SWE-bench harness exceeded {timeout_s + _PULL_ALLOWANCE_S}s for {case.id}")
        return interpret_run(root.workspace / "logs" / "evaluation" / run_id / _MODEL / case.id, case.id, harness_tail)


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    """Upstream's verdict for the candidate diff in `output["patch"]` (see the module docstring)."""
    patch = str(output.get("patch") or "") if isinstance(output, Mapping) else ""
    if not patch.strip():
        return {"resolved": 0.0, "score": 0.0, "patch_applied": 0.0}
    problem = amd64_problem()
    if problem:
        raise ScoringError(f"cannot reproduce upstream's environment for {case.id}: {problem}")
    return run_harness(case, patch, answer)


def harness_benchmark(
    name: str,
    read_fn: Callable[[Path], Iterator[tuple[Case, Any]]],
    *,
    sources: tuple[Source, ...],
    dataset_revision: str,
    heldout: float = 0.5,
    scorer_note: str = _SCORER_NOTE,
) -> Benchmark:
    """A SWE-bench family benchmark graded by upstream's harness (one owner for all three adapters)."""
    built = workspace.benchmark(
        name,
        read_fn,
        prepare_workspace=prepare_workspace,
        verify_workspace=None,  # Artifact capture during the run; upstream's harness grades in `grade`.
        grade_fn=grade,
        metric="resolved",
        area="Software and digital systems",
        mission="Fix the GitHub issue described in `problem_statement` cleanly inside the repository workspace.",
        sources=sources,
        licence="MIT",
        heldout=heldout,
        scale=score.Scale(floor=0.0, ceiling=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_CALLED,
            repo=HARNESS_REPO,
            commit=HARNESS_COMMIT,
            dataset_revision=dataset_revision,
            scorer_symbol=HARNESS_SYMBOL,
        ),
        gold_solver=gold_solver,
    )
    return dataclasses.replace(
        built,
        scorer_note=scorer_note,
        check_ready=functools.partial(require_ready, name),
        grading_revision=f"swebench-harness@{HARNESS_COMMIT}",
    )


BENCHMARK = harness_benchmark("swebench_lite", read, sources=SOURCES, dataset_revision=COMMIT)


# ---------------------------------------------------------------------------------------------
# Setup command
# ---------------------------------------------------------------------------------------------


def _du(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchrunner.sets.swebench_lite")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="build the bare git mirrors and the pinned SWE-bench harness venv")
    setup.add_argument("benchmarks", nargs="+", choices=("swebench_lite", "swebench_verified", "swebench_multilingual"))
    setup.add_argument("--split", choices=("dev", "heldout", "all"), default="all")
    setup.add_argument("--data", type=Path, default=None, help="data root (default: BENCHRUNNER_DATA_DIR or ~/.cache)")
    setup.add_argument("--no-mirrors", action="store_true")
    setup.add_argument("--no-harness", action="store_true")
    args = parser.parse_args(argv)
    root = args.data or dataset.default_data_dir()
    split = None if args.split == "all" else args.split
    if not args.no_mirrors:
        repos: set[str] = set()
        for name in args.benchmarks:
            found = _ingested_repos(name, root, split)
            if not found:
                print(f"{name} is not ingested under {root}; run `benchrunner ingest {name} --fetch` first", file=sys.stderr)
                return 2
            repos.update(found)
        for repo in sorted(repos):
            started = time.monotonic()
            mirror = ensure_mirror(repo, root)
            print(f"mirror {repo}: {_du(mirror) / 1e6:.0f} MB ({time.monotonic() - started:.0f}s)")
    if not args.no_harness:
        started = time.monotonic()
        py = ensure_harness(root)
        print(f"harness {HARNESS_REPO}@{HARNESS_COMMIT[:12]}: {py} ({time.monotonic() - started:.0f}s)")
    problem = amd64_problem()
    if problem:
        print(f"warning: grading will be refused on this host: {problem}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    from benchrunner.sets import swebench_lite as _canonical  # one module state, not a `__main__` copy

    raise SystemExit(_canonical.main())
