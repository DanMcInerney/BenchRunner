# Pitfalls, by cause

Every entry happened in this repository. Each gives the pattern, one instance, and the guard that would have caught it on the first pass. Read sections 1 to 4 before writing `read()` and `grade()`; read 5 to 7 before reporting.

1. [The wrong rule was reproduced](#1-the-wrong-rule-was-reproduced)
2. [The grader trusted its input](#2-the-grader-trusted-its-input)
3. [Labels leaked to the solver](#3-labels-leaked-to-the-solver)
4. [A failure was scored, or a score was dropped](#4-a-failure-was-scored-or-a-score-was-dropped)
5. [It only worked on the machine it was written on](#5-it-only-worked-on-the-machine-it-was-written-on)
6. [Concurrency](#6-concurrency)
7. [The repository fell out of step](#7-the-repository-fell-out-of-step)

## 1. The wrong rule was reproduced

The common root: writing the scorer from the paper, from memory or from "what is obviously right", then reading upstream to confirm. Start from upstream's code and transcribe.

| Pattern | Instance | Guard |
| --- | --- | --- |
| Home-grown tolerance or leniency | A default numeric tolerance accepted `3.14159` for `\pi`; a last-number fallback credited unboxed answers upstream scores 0 | No rule without an upstream line to point at. Probe near misses against upstream |
| Home-grown strictness | An extractor required a format upstream does not; `**Answer:** X` lost credit | Probe formatting variants of a correct answer against upstream |
| Wrong aggregate | Micro accuracy where upstream reports mean per-task balanced accuracy (majority predictor 0.63 against 0.39); per-row scoring where upstream requires a whole group correct; per-item clipping where upstream clips the mean | Find the function that prints upstream's headline number and reproduce it in `summary()` |
| Wrong key | The primary answer was dropped from a multi-reference key; gold taken from another field or release | Re-derive the key from the field upstream's scorer reads; answer every item with its own reference and expect the ceiling |
| Missing run rule | The answer-format suffix the extractor depends on was absent from every prompt; a passage was shown in a closed-book task; a run that hit the step limit was graded normally where upstream scores it 0 | List upstream's run rules at the gate and tick each off against the adapter |
| Judge not upstream's | Paraphrased prompt, shifted rubric anchors, a JSON envelope upstream does not use; a deterministic upstream metric replaced by a judge, and the reverse | Send upstream's template verbatim through `judge.ask`; parse with upstream's rule; golden vectors hold the rendered prompt |
| Empty reply decided by intuition | Empty responses scored as maximally unsafe without calling the judge; upstream counts them as refusals | Run upstream on an empty reply and copy the outcome |
| Unparseable judge reply decided by intuition | Treated as a failure of ours where upstream scores it wrong, or the reverse | Read what upstream does (retry, default score, skip) and reproduce that exact path |
| Labels that are not true | `upstream_derived` on a rule nobody transcribed; a `scorer_symbol` that does not exist upstream; `Scale.floor = 0` where a constant answer scores 0.30 | The pin is a claim: open the symbol at the commit; measure the floor with a zero-skill solver |
| Upstream's defect "fixed" | A quirk corrected because it looked like a bug | Reproduce it, name it in a comment and in `scorer_note`. If the defect makes the scorer useless, the candidate fails the gate instead |

## 2. The grader trusted its input

Anything a solver, an agent or a task container produced is hostile input to `grade()`.

| Pattern | Instance | Guard |
| --- | --- | --- |
| Deep nesting | About 10,000 unclosed `[` raised `RecursionError` out of a grid parser; a nested JSON reward file did the same through `json.loads` | Iterate instead of recursing, or bound depth and catch `RecursionError` at the parse; decide the outcome as upstream would |
| Enormous numbers | A float conversion raised `OverflowError` on a power; a 4,301-digit integer hits Python's `int` string limit | Compare in exact arithmetic or bound the magnitude before converting |
| Regex backtracking | 2,000 spaces after `answer:` took 12 s while holding the GIL, stalling every other trial | No nested quantifiers over the same characters; anchor and bound; time a 200,000-character reply |
| Reply text evaluated as code | Upstream's parser passes the reply to `sympy.sympify`, which is `eval` | Grade in a child process with no network, a wall clock and a memory cap (`sets/matharena.py`); a reply that hits a limit raises `ScoringError`. Never evaluate reply text in the coordinator |
| Files written inside a task container | A reward file held whatever the container chose | Parse it with the same bounds as a reply; a value upstream cannot evaluate is upstream's outcome, not a traceback |
| Non-finite scores | `NaN` from a division reaching the mean | Return finite floats only; raise `ScoringError` otherwise |

`scripts/hostile_probe.py` exercises these shapes for `generate` graders. `benchrunner verify` only sends empty and malformed mappings, so it does not cover them.

## 3. Labels leaked to the solver

| Pattern | Instance | Guard |
| --- | --- | --- |
| Case IDs encode the answer or the row order | Sequential IDs over three mirrored files let a `dev` case reveal its `heldout` twins | IDs from upstream's own identifier or a content hash; twins share a `Case.group` |
| Raw rows forwarded | Split names, labels or rationale fields in `Case.payload` | Build the payload from an allowlist of fields |
| Open book by accident | The evidence passage shown where upstream withholds it | Compare the rendered prompt with upstream's |
| Solver needs more than it should | An exec shim required Docker daemon access; the scrubbed solver environment had lost `DOCKER_HOST` | The coordinator owns privileged channels; the solver gets a narrow, scoped handle (`sets/terminal_bench.py`'s broker). Test with the scrubbed environment solvers actually receive |

## 4. A failure was scored, or a score was dropped

| Pattern | Instance | Guard |
| --- | --- | --- |
| Our failure became 0 | A missing library, a container that failed to start or a judge timeout scored as wrong | `ScoringError` for one case, `Misconfigured` for all of them |
| A benchmark-owned limit became unmeasured | A command still running at the task's agent timeout hung until the harness cut the trial, which is `truncated` and never scored | Enforce upstream's limit inside the adapter and score the outcome as upstream does |
| Host gap reported as a scorer defect | Tasks whose own reference solution fails here (library versions) | `measurable_here` leaves them unmeasured and `verify` / `check` report how many |
| Upstream credits less than a reference deserves | A few gold answers upstream's scorer rejects | `uncredited_references` states the count so `check` expects it; do not fix the scorer |

## 5. It only worked on the machine it was written on

| Pattern | Instance | Guard |
| --- | --- | --- |
| Vectors that depend on speed | A replay ran eight sandboxes per test process; on a four-core runner a passing probe exceeded upstream's 3 s limit | Bound test concurrency by core count; do not pin verdicts decided by a wall clock |
| Vectors that depend on the CPU | An ill-conditioned cross-validated fit settled on another solution on x86-64 | Pin what upstream holds constant; where a value legitimately varies, assert the rule, not the digits |
| Tests that need ingested data | Passed locally, skipped or failed on CI's empty data directory | Replay from the committed fixture; run the CI list against an empty data directory |
| Import-time dependency on the `scorers` extra | The registry failed to import in the core-wheel smoke test | Lazy import inside the function that needs it, via `scorer_module` |
| Images for one architecture | Upstream ships linux/amd64 only | `check_ready` refuses a host that cannot run them, and the report says the real images were not run |
| Provider quirks in the official judge | OpenAI reasoning models reject `max_tokens` | Send the request body the official judge accepts (`roles.output_cap_field`); unit-test the body when no key is available, and say it was not run live |

## 6. Concurrency

Trials run on up to 64 threads in one process, with simulators in worker processes. Assume every function in an adapter is called concurrently.

| Pattern | Instance | Guard |
| --- | --- | --- |
| Process-wide state changed inside a trial | `redirect_stdout` raced across threads and left the process's streams pointing at a discarded buffer | Never touch `sys.stdout`, `os.environ`, the working directory or module globals from a trial; pass state explicitly or use a subprocess |
| State committed before an external call | A dialogue turn was recorded, then the counterparty call failed; the retry recorded the turn twice | Call first, commit after; make a repeated step idempotent |
| A reply that can arrive before the request | A broker refused and closed between the client's connect and its first frame; the client reported a broken pipe instead of the refusal | After a failed send, still read. Add a test that delays one side to force the ordering |
| A runtime that cannot share a host | One JVM or GPU simulator per machine | `max_parallel` (1 takes a cross-process lease); never a module-level lock |
| Flakiness only under load | Passed alone, failed in the full parallel run | Before calling new tests stable, run them inside one full session (`-n auto` is the default), not only on their own |

## 7. The repository fell out of step

| Pattern | Guard |
| --- | --- |
| Counts and member lists restated across the docs drifted (a graphic still said 27 closed and 4 workspace after a swap) | `scripts/sync_catalog.py --facts` before and after; `git grep` each value that moved, including `.svg` text |
| The catalog document edited by hand | `scripts/sync_catalog.py` generates it; a test compares it with the registry |
| A library added to the venv but not declared | Add it to the `scorers` extra with a comment naming the benchmark, then `uv lock`; `uv lock --check` runs in CI |
| A golden-vector file left behind, or its header naming an old commit | `tests/test_upstream_fidelity_coverage.py` fails on both; moving a pin means renewing the evidence |
| Restricted dataset text committed in a fixture or test | Under a non-commercial or share-alike data licence, commit digests or synthetic items only |
| Test totals or exit status lost | `addopts` already has `-q`, so adding another hides the totals, and a pipe to `tail` hides the exit status; write to a file and append `exit=$?` |
| Two pytest sessions in one checkout | The default temp directory is shared and wiped at start: run one session at a time, and give a targeted run its own `--basetemp` |
