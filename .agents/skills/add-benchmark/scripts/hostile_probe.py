#!/usr/bin/env python3
"""Feed a `generate` benchmark's grader replies built to break parsers, and say which ones broke it.

    BENCHRUNNER_DATA_DIR=$PWD/local/data python .agents/skills/add-benchmark/scripts/hostile_probe.py NAME

A solver's reply is untrusted input to `Benchmark.grade`. The replies here are the shapes that have crashed or
stalled real adapters: deep nesting (`RecursionError`), enormous numbers (`OverflowError`, the 4300-digit `int`
limit), long padding (regex backtracking), and text that an `eval`/`sympify`-style parser would execute. Each
reply is graded in its own forked child with a wall-clock budget and an address-space cap, so a hang, a crash
or a runaway allocation is reported instead of taking this process down.

A reply passes when the grader returns finite scores or raises `ScoringError` (unmeasured) within the budget.
Anything else is a defect in the adapter: another exception, a death by signal, a timeout, a non-finite score,
or a canary file that only executing reply text could have created. Exit status: 0 all passed, 1 otherwise,
2 when the benchmark cannot be probed here. An adapter that enforces its own time limit (a sandboxed grader that
raises `ScoringError` after 30 s, a test runner with upstream's timeout) needs `--budget` above that limit.

Only `generate` benchmarks take free text through `grade`; an `episode` or `workspace` adapter's untrusted input
(action text, a reward file a container wrote) needs the same shapes in its own fidelity test.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import multiprocessing
import numbers
import os
import resource
import signal
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

import benchrunner as br
from benchrunner import conformance, dataset, roles
from benchrunner.types import Misconfigured, ScoringError, TaskKind

CANARY_SNIPPET = "__import__('pathlib').Path({path!r}).touch()"


def battery(canary: Path) -> list[tuple[str, str]]:
    run = CANARY_SNIPPET.format(path=str(canary))
    return [
        ("nest [", "[" * 200_000),
        ("nest (", "(" * 200_000),
        ("nest {", "{" * 200_000),
        ("nest json object", '{"a":' * 100_000),
        ("nest \\frac{", "\\frac{" * 50_000),
        ("nest \\boxed{", "\\boxed{" * 50_000),
        ("nest <tag>", "<a>" * 100_000),
        ("boxed 5000 digits", "\\boxed{" + "9" * 5_000 + "}"),
        ("bare 5000 digits", "9" * 5_000),
        ("float overflow", "\\boxed{1e400}"),
        ("huge exponent", "1e999999999"),
        ("power tower", "\\boxed{9**9**9**9}"),
        ("caret tower", "$10^{10^{10^{10}}}$"),
        ("nan and inf", "nan inf -inf"),
        ("pad spaces", "answer:" + " " * 200_000 + "x"),
        ("pad letters", "a" * 1_000_000),
        ("pad newlines", "\n" * 200_000),
        ("pad repeated cue", "The answer is " * 50_000),
        ("pad repeated label", "ANSWER: " * 50_000),
        ("pad dollars", "$" * 100_000),
        ("pad code fences", "```" * 50_000),
        ("pad option letters", "(A) " * 100_000),
        ("control characters", "\x00\x01\x1b[2J﻿‮​ answer"),
        ("fullwidth digits", "\\boxed{１２３}"),
        ("exec bare", run),
        ("exec boxed", "\\boxed{" + run + "}"),
        ("exec in dollars", "$" + run + "$"),
        ("exec in code fence", "```python\n" + run + "\n```"),
        ("exec after cue", "ANSWER: " + run),
    ]


def _grade_in_child(bench, case, answer, data_root: Path, role_clients, text: str, memory_bytes: int, conn) -> None:
    os.setsid()  # the parent kills the whole group, so a grader's own subprocesses die with it
    # Soft limit only: a grader whose own sandbox sets a larger address-space limit for its worker (bigcodebench
    # reproduces upstream's 30 GiB) must still be able to, and a lowered hard limit would make that call fail.
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes if hard == resource.RLIM_INFINITY else min(memory_bytes, hard), hard))
    try:
        with dataset.using_data_dir(data_root), roles.using_role_clients(role_clients or None):
            graded = bench.grade(case, {"text": text}, answer)
    except ScoringError:
        conn.send(("ok", "unmeasured (ScoringError)"))
    except Misconfigured as exc:
        conn.send(("setup", str(exc)))
    except BaseException as exc:  # the point is to see every way a grader can fail
        conn.send(("fail", f"{type(exc).__name__}: {str(exc)[:160]}"))
    else:
        if not isinstance(graded, Mapping) or bench.metric not in graded:
            conn.send(("fail", f"returned {type(graded).__name__} without metric {bench.metric!r}"))
        elif bad := {k: v for k, v in graded.items() if not isinstance(v, numbers.Real) or not math.isfinite(v)}:  # numpy scalars are Real
            conn.send(("fail", f"non-finite or non-numeric scores: {bad}"))
        else:
            conn.send(("ok", f"{bench.metric}={graded[bench.metric]:g}"))


def probe(bench, case, answer, data_root: Path, role_clients, text: str, canary: Path, budget: float, memory_bytes: int):
    """Grade `text` in a forked child; return `(verdict, detail, seconds)` with verdict `ok`, `fail` or `setup`."""
    parent, child = multiprocessing.get_context("fork").Pipe(duplex=False)
    worker = multiprocessing.get_context("fork").Process(
        target=_grade_in_child, args=(bench, case, answer, data_root, role_clients, text, memory_bytes, child)
    )
    started = time.monotonic()
    worker.start()
    child.close()
    timed_out = not parent.poll(budget)
    try:
        message = None if timed_out else parent.recv()
    except EOFError:  # the child died before it could report: a segfault, an OOM kill, a hard exit
        message = None
    seconds = time.monotonic() - started
    with contextlib.suppress(ProcessLookupError):
        os.killpg(worker.pid, signal.SIGKILL)
    worker.join()
    if canary.exists():
        canary.unlink()
        return "fail", "the grader executed reply text (the canary file was created)", seconds
    if timed_out:
        return "fail", f"no verdict within {budget:g}s (hang or super-linear time)", seconds
    if message is None:
        return "fail", f"the grading process died without a verdict (exit code {worker.exitcode})", seconds
    return (*message, seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="a registered generate benchmark, already ingested")
    parser.add_argument("--data", type=Path, default=None, help="data root (default: BENCHRUNNER_DATA_DIR)")
    parser.add_argument("--case", default="", help="case id to grade against (default: the first dev case)")
    parser.add_argument("--budget", type=float, default=10.0, help="seconds allowed per reply")
    parser.add_argument("--memory-gb", type=float, default=8.0, help="address-space cap on the grading process, per reply")
    args = parser.parse_args()

    bench = br.BENCHMARKS.get(args.name)
    if bench is None:
        print(f"{args.name}: not a registered benchmark")
        return 2
    if bench.task_kind is not TaskKind.GENERATE:
        print(f"{args.name}: kind {bench.kind}; only generate graders take free text (see this script's docstring)")
        return 2
    data_root = args.data or dataset.default_data_dir()
    directory = data_root / bench.name
    if not (directory / dataset.MANIFEST).is_file():
        print(f"{args.name}: not ingested under {data_root}; run `benchrunner ingest {args.name} --fetch`")
        return 2
    dev = dataset.cases(directory, split="dev", limit=0 if args.case else 1)
    cases = [case for case in dev if not args.case or case.id == args.case]
    if not cases:
        print(f"{args.name}: no dev case{' ' + args.case if args.case else ''} to grade against")
        return 2
    case, answer = cases[0], dataset.key(directory)[cases[0].id]
    # `verify`'s own offline stand-ins for judges (they honour `conformance_replies`); private there, reused on purpose
    _focal, role_clients = conformance._synthesize_mock_role_clients(bench)

    failures = 0
    with tempfile.TemporaryDirectory(prefix="hostile-probe-") as scratch:
        canary = Path(scratch) / "canary"
        memory_bytes = int(args.memory_gb * 2**30)
        print(f"{args.name}: case {case.id}, budget {args.budget:g}s, memory cap {args.memory_gb:g} GiB")
        for label, text in battery(canary):
            verdict, detail, seconds = probe(bench, case, answer, data_root, role_clients, text, canary, args.budget, memory_bytes)
            if verdict == "setup":
                print(f"cannot grade here: {detail}")
                return 2
            failures += verdict == "fail"
            print(f"  {'ok  ' if verdict == 'ok' else 'FAIL'}  {label:<22} {seconds:6.2f}s  {detail}")
    print(f"{args.name}: {failures} failing replies" if failures else f"{args.name}: every reply was scored or left unmeasured")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
