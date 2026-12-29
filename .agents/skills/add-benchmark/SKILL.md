---
name: add-benchmark
description: >-
  Add, replace or re-pin a benchmark in BenchRunner's registered catalog so that a BenchRunner
  score means exactly what the upstream benchmark's own score means. Use this whenever work
  touches a catalog adapter: adding a new benchmark, swapping one out, choosing which benchmark
  to adopt, porting or fixing an upstream evaluator, scorer, judge prompt or run rule, or moving
  an upstream commit or dataset pin. Use it even when the request only names a benchmark
  ("add X", "can we support Y?", "replace Z with something newer").
---

# add-benchmark: a faithful catalog adapter in one pass

A catalog benchmark is done when all of this holds:

- its per-item verdict, headline aggregate and run rules equal the upstream evaluator's at a pinned commit;
- that equality is shown by verdicts from upstream's own scorer, committed as golden vectors and replayed by a test;
- no solver output can crash, stall or run code in the grader, and no failure of ours is scored as `0.0`;
- registry, catalog, docs and the tests that pin counts agree, and `benchrunner verify` plus the CI test list pass;
- the report says what ran, what did not, and every remaining departure from upstream.

Work on one benchmark at a time and finish it before starting the next. Run every command in the project environment (`. .venv/bin/activate`, or prefix `uv run --no-sync`). A project-local benchmark that stays out of the catalog can be built with `benchrunner.declarative` or `workspace.benchmark` and referenced via `module: pkg.mod:BENCHMARK` in a YAML suite.

## The standard

**Run upstream’s code.** Use its own environment and scorer, including their quirks. Only transcribe a rule when the upstream code cannot be called, and verify it against upstream verdicts. A rule that is stricter, laxer or more sensible than upstream's is a defect here. What the solver interface cannot express goes in `scorer_note`; it is never approximated silently.

**Zero is a measurement.** An output upstream scores 0 is 0. A failure of the harness, the host, the grader or a judge call is *unmeasured*: raise `ScoringError`. A gap that affects every case (missing library, runtime or image platform) is `Misconfigured`, raised from `check_ready` before anything is spent. A limit the benchmark defines (its step cap, its agent timeout) counts the way upstream counts it; a limit the harness imposes never counts against the solver.

**Check verdicts directly.** Run upstream's scorer and ours on the same probes and require agreement on every one.

## 1. Gate the candidate before building

Building takes hours and the gate takes minutes; about half the candidates tried here failed it. Check in this order and stop at the first failure:

1. **Current and open.** Published or materially updated within the last year (two if actively maintained). Every file is reachable over HTTPS with no token and no licence click-through. Note the code and data licences.
2. **An official evaluator exists as code** at a released commit: the authors' repository, or the harness their leaderboard uses. A paper that prints a rubric but not how a judge reply becomes a verdict, or what an unparseable reply scores, is not an evaluator.
3. **The evaluator discriminates.** Execute it, unmodified, on a reference answer, a wrong answer and an empty answer for several items. References must land at the top, wrong and empty at the bottom. A scorer that returns one value for everything, or works only at an unreleased commit, fails.
4. **It fits this harness and host.** Which task kind; CPU architecture of any images; simulator, GPU or runtime-download needs; and what the scorer does with the reply (does it `eval`, `sympify` or execute it?).

On a failure, stop: report the reason with the evidence and propose alternatives. Never patch upstream to make a candidate pass, and never build first and gate later.

Carry forward: `repo@commit`, scorer `file::symbol`, dataset revision and file hashes, both licences, the headline metric and exactly how it is aggregated, the run rules, and the official judge model if there is one.

## 2. Pick the shape and read its exemplar

The kind follows upstream's scorer, not the look of the task: a benchmark whose scorer parses a generated letter is `generate` with upstream's extractor, not `closed`.

| Upstream scores | Kind and builder | Read first |
| --- | --- | --- |
| A choice among fixed options | `closed`: `declarative.mc_benchmark`, `closed.benchmark` | `sets/truthfulqa.py` |
| Text, by a deterministic rule | `generate`: `declarative.qa_benchmark(grader=<your function>)` | `sets/aime_2025.py` |
| Text, by an LLM judge | `generate` + `roles=(ModelRole(name="judge", grading=True, official_model=...),)` | `sets/atlas.py` |
| Text it computes on (`eval`, sympy, code tests) | `generate`, graded in a sandboxed child | `sets/matharena.py`, `sets/humaneval.py` |
| A simulator or tool-use episode | `episode`: `episode.episode_benchmark` + an `Env` in `envs/` | `sets/hanabi.py` with `envs/hanabi.py` |
| A dialogue with an LLM participant | `episode`: `declarative.dialogue_benchmark` | `sets/casino.py` |
| A repository or container after the solver worked in it | `workspace`: `workspace.benchmark` | `sets/swebench_lite.py`, `sets/terminal_bench.py` |

Paths are under `src/benchrunner/`. Three things the exemplars show that the table cannot:

- `grader=` calls the upstream scorer or a verified transcription. The builders' named graders (`"exact"`, `"numeric"`, `"rubric_judge"`, ...) are BenchRunner's own rules for custom benchmarks and are never upstream's.
- Fields a builder does not take (`scorer_note`, `check_ready`, `conformance_replies`, `grading_revision`, `max_parallel`) are set with `dataclasses.replace` on its result. The `Benchmark` dataclass in `benchmark.py` lists every field.
- One name everywhere, word characters only: the module, `Benchmark.name`, the fixture and the test file stem. When upstream is a harness another adapter already follows, reuse its `sets/_*.py` helper instead of transcribing twice.

## 3. Build in this order

First save the registry's current counts, which step 5 compares against: `mkdir -p local && python .agents/skills/add-benchmark/scripts/sync_catalog.py --facts > local/facts_before.txt`.

1. **`read()`: data, key, prompt.** Pin every file with `benchrunner pin URL` (a revision hash in the URL, never `main`) and give each a `Source` with its URL: a benchmark without fetchable sources counts as `manual`, which the catalog does not allow. Build `Case.payload` field by field, because raw rows carry labels and split names. The key holds everything upstream scores against (every gold candidate, the field upstream reads, the right subset and release). Case IDs are stable and label-free; `Case.group` ties together cases that share a document, template or mirrored twin so a split cannot separate them. The prompt is upstream's template verbatim, including the answer-format suffix and few-shot exemplars its extractor depends on.
2. **`grade()`: the per-item verdict.** Transcribe upstream's extraction, normalisation and comparison in upstream's order, or call upstream's library. Decide empty, refused, unparseable and over-long replies by running upstream, not by intuition. Check the code licence first: permissive code is transcribed with attribution in the module docstring; anything else is fetched at ingest and read as data, never imported or executed (`sets/medcalc.py` reads two prompt templates from a fetched file's syntax tree).
3. **`summary()`: the headline.** When upstream's headline is not a plain mean over items (macro average, per-group exact match, balanced accuracy, pass@k, a clipped mean), compute upstream's number in `Benchmark.summary` under upstream's metric name. `metric` stays the per-item value.
4. **Run rules.** Attempts, turn and step limits, termination rule, who speaks first, open or closed book, tool-error caps. A run that upstream scores 0 for hitting its limit scores 0 here. Where upstream's limit counts model turns, set `Observation.tool_results`, so several tool calls in one reply cost one turn.
5. **The declaration.** `licence` is required. `area` is an existing area unless the user wants a new one (areas are weighted equally, so a new area re-weights every broad comparison). `Scale.floor` is what a zero-skill solver scores, not 0 by habit; `pass_value=1.0` only for a unit binary metric. `UpstreamPin.provenance` says how the score is produced: `upstream_called` (upstream's code runs), `upstream_scalar` or `upstream_checks` (an artifact upstream's verifier wrote is read), `upstream_derived` (a transcription, with `reviewed_at == commit`), `user_judge` (exactly when a bound model grades). `scorer_symbol` names a symbol that exists at the commit. Add a `gold_solver` so the ceiling can be proven, `check_ready` for anything the host may lack, `max_parallel` when the runtime cannot run concurrently, and `grading_revision` for whatever source hashing cannot see (a fetched prompt, a library version).
6. **Libraries and judges.** A library the upstream scorer imports is loaded lazily through `sets/_scorer_deps.scorer_module`, required in `check_ready`, and added to the `scorers` extra in `pyproject.toml` with a comment naming the benchmark (then `uv lock`); the registry must still import without that extra. Declare model roles in `roles` and let the plan enforce their binding; do not test for them in `check_ready`. Call a judge with `roles.judge_for_role("judge", seed=None).ask(messages, temperature=..., max_tokens=...)` (the default `seed=0` adds a field upstream may not send): upstream's prompt verbatim, upstream's parse rule including what it does with a reply it cannot parse, and `conformance_replies` so `verify` exercises that parser offline.

Treat every byte the grader reads from outside as hostile: the solver's reply, an action string, a file a task container wrote. [references/pitfalls.md](references/pitfalls.md) lists the failures that have happened here, by cause; read it before writing `read()` and `grade()`, and again before reporting.

## 4. Prove it

1. **Differential run.** Execute upstream's scorer at the pinned commit in its own scratch venv, outside the checkout, with a stripped environment (no host secrets) and its files treated as untrusted data. Probe with real golds, near misses, formatting variants, empty replies, refusals and hostile shapes. Every probe must agree with `grade()`.
2. **Golden vectors.** Save upstream's verdicts to `tests/fixtures/upstream_fidelity/<name>.jsonl`: line 1 is a header `{"benchmark", "upstream_repo", "upstream_commit", "scorer_symbol", "evidence": "executed" | "read", "produced_by"}` whose repo and commit equal the `UpstreamPin`; each later line is one probe with a unique `"id"`. Aim for 150 KB or less. Data under a non-commercial or share-alike licence appears only as digests or synthetic items.
3. **Replay test.** `tests/test_upstream_fidelity_<name>.py` asserts the adapter reproduces every vector. CI runs it with no ingested data and only the `scorers` extra installed, so it reads the fixture, uses no network, and skips the parts that need Bubblewrap, Docker or a simulator where those are absent (`tests/test_upstream_fidelity_matharena.py` shows how). For a judge, the vectors are (rendered upstream prompt, judge reply, upstream verdict). Pin only what upstream holds constant across machines: a verdict decided by a wall-clock limit or an ill-conditioned numeric fit will differ on CI's smaller x86-64 runner.
4. **Hostile replies.** For a `generate` benchmark run `python .agents/skills/add-benchmark/scripts/hostile_probe.py <name>` and fix every `FAIL`; pass `--budget` above any time limit the adapter enforces itself. For `episode` and `workspace`, put the same shapes through the adapter's own untrusted inputs in the replay test.

## 5. Register and bring the repository into step

In `src/benchrunner/sets/__init__.py`, add the module name to `_BUILTIN_NAMES` (the registry loads `sets.<name>` lazily on demand). Which suites it joins is the user's decision, since membership changes what a suite measures; built-in suites stay ungated, and `@popular` and `@balanced24` have fixed sizes and scripted test arms (`tests/_e2e_arms.py`), so joining either means replacing a member. Then:

- `python .agents/skills/add-benchmark/scripts/sync_catalog.py` regenerates the catalog document; never edit it by hand.
- Run `sync_catalog.py --facts` again and compare with `local/facts_before.txt`. For each value that moved, `git grep -n` the old value across `README.md`, `AGENTS.md`, `docs/`, and `.agents/skills/bench-architect/`, and update each hit. Update the judge list in `.agents/skills/bench-architect/references/oracle_and_judge_guide.md` when adding an auxiliary-LLM benchmark.
- These tests pin the registry and fail until updated: `tests/test_benchmark_conformance_e2e.py` (benchmark count, suite sizes, catalog), `tests/test_scoring_elegance.py` (count; binary and non-binary metric sets), `tests/test_frankenstein_suites_and_resilience.py` and `tests/test_standalone.py` (count, some suite sizes), `tests/test_upstream_fidelity_coverage.py` (one fixture per benchmark, none left over). The CI workflow needs no edit: its `tests/test_upstream_fidelity_*.py` glob picks up the new test.
- Removing a benchmark is the mirror image: its module, fixture, suite entries, doc mentions, the tests that name it, and any `scorers` library only it used.
- Moving a pin means renewing the evidence: re-run the differential, regenerate the vectors (their header must name the new commit), set `reviewed_at`, and re-ingest (which refreshes `RELIABILITY.md` and `reliability.json`).

## 6. Verify

```sh
export BENCHRUNNER_DATA_DIR=$PWD/local/data && mkdir -p local/pytest_tmp
benchrunner ingest <name> --fetch
benchrunner verify <name> --require-data     # several names: one comma-separated spec
benchrunner check <name>                     # see below: SKIP with exit 1 is expected for some shapes
benchrunner diagnose <name> --format json --out local/<name>-diagnostics.json
python .agents/skills/add-benchmark/scripts/sync_catalog.py --check
ruff check . && uv lock --check
python -m pytest tests/test_upstream_fidelity_<name>.py tests/test_upstream_fidelity_coverage.py \
  tests/test_benchmark_conformance_e2e.py tests/test_scoring_elegance.py \
  --basetemp=local/pytest_tmp/<name> > local/pytest_<name>.txt 2>&1; echo "exit=$?" >> local/pytest_<name>.txt
```

- Read `verify`'s output even on exit 0: it passes with warnings, and CI's static conformance test fails on a warning.
- `check` replays known answers: impostors and ID leaks for `closed`, gold and empty replies for a benchmark with a `gold_solver`. A benchmark with a model role, or an episode or workspace without a reference solver, prints `SKIP` and exits 1 by design; `verify` and the replay test cover those.
- Then run the test groups in `.github/workflows/ci.yml` with `BENCHRUNNER_DATA_DIR` pointing at an empty directory: that is what CI does, and it is where a test that quietly needs ingested data shows up. Each CI job has a one-minute budget and runs `-m "not slow"`, so mark a test that takes more than about half a second `@pytest.mark.slow`; a plain `pytest` still runs it. One pytest session per checkout at a time. Do not add `-q` (`addopts` has one; a second hides the totals) and do not pipe to `tail` (it hides the exit status).
- Finish with a real `dev` attempt and `benchrunner autopsy` on one case, as [the verification steps](../../../docs/operations.md#verify-a-change) describes: `--solver baseline:<name>` where the benchmark has a baseline, else `--solver uninformed`, needs no model. Bind any required roles with [a configured client](../../../docs/integration.md#model-roles). Report any missing live coverage.

## 7. Report

Lead with what a reader must act on: core files edited, libraries added, case-ID changes, anything needing re-ingest. Then, per benchmark:

- upstream of record: `repo@commit`, scorer `file::symbol`, dataset revision, licences;
- evidence: how many probes ran against upstream and how many agreed, or "rule read, not executed" and why;
- every remaining departure from upstream and why it cannot be closed here;
- for a judge: the reply strings that produce the best, the worst and one intermediate score;
- the literal last line of each test run and the `verify` / `check` results;
- what was not run (an image platform this host lacks, a live judge call without keys).

Say "not verified" wherever that is the truth: the next reader will cite these numbers.
