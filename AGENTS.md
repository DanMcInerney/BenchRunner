# BenchRunner

**Goal: turn any cases from any benchmarks into one benchmark, and run it with any solver as fast as the machine and the providers allow.**

It only runs trials. The benchmark decides what happens and what counts, bugs included, so run upstream's own code. The user picks the models that judge or play a part. If a trial breaks and the solver isn't to blame, run it again. Coding agents come first among solvers.

It stands alone and depends on nothing that uses it. The benchmark owns the score, and BenchRunner passes it on. Fix a fault in the project that causes it.

## Every change

**The smallest, most elegant code that reaches the goal.** The usual mistake here is building too much. How to get there is up to you.

- **Take most of the gain for little code, then stop.** Give a rare case one simple answer, or leave it. Only a wrong score, a leaked answer or lost work must be fixed however rare.
- **Fix the cause, not each finding.** Prefer the design in which the problem can't happen. Delete what it replaces and keep no compatibility.
- **Prove it from outside,** the way a user would see it.
- **Invent no limits.** The machine, the provider and the model set them.

## BenchRunner invariants

- **Goal shapes suite:** Select representative cases via declarative `SuiteConfig` or [bench-architect](.agents/skills/bench-architect/SKILL.md). Surface coverage, cost, and uncertainty. Report raw benchmark scores separately from the equal-area portfolio summary.
- **108-benchmark catalog & ungated defaults:** Every registered benchmark (108 real + `planted`) carries pinned provenance (`95 fetch`, `9 local`, `4 external`, `0 gated`, `0 manual`). Keep all 15 built-in suites ungated; a gated upstream dataset requires explicit opt-in (`Source(gated=True)`, HTTPS-only `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`) and stays out of them. Add, replace or re-pin a catalog benchmark with [add-benchmark](.agents/skills/add-benchmark/SKILL.md): gate the candidate first, reproduce upstream's scorer exactly, and commit verdicts from upstream's own code.
- **Fair tasks:** Solvers must discover required evidence through permitted actions. Keep `key.jsonl` and `aux.jsonl` outside solver inputs (`items.jsonl`) and HTTP endpoints. Reserve `heldout` and `vault` splits for evaluation.
- **Reproducible comparisons:** Preserve original cases, upstream scorer quirks, and full metric scales (keep `domain_worst` distinct from baseline `floor`). Never hide defects behind silent filtering tiers; instead emit automatic `RELIABILITY.md` + `reliability.json` reports on `ingest` (`benchrunner info`) and inspect with `benchrunner diagnose`.
- **Honest accounting:** Parallelize independent trials; respect concurrency caps. Count benchmark-owned limits against a solver when defined, but keep harness truncations, infra outages, and grader errors unmeasured (`Status` × `ScoringStatus` × `CleanupStatus`) — never coerce them to `0.0`.

## Operating constraints

- **Credentials & isolation:** Never commit credentials. Use `--pass-env` for a trusted launcher or fleet worker. A [RoboTaskBench solver](docs/operations.md#run-robotaskbench) receives only credentials named in the operator’s solver file. Drivers, submitted code, and workspace verifiers must never inherit host secrets. Use [sandbox.py](src/benchrunner/sandbox.py) (`ExecutionRoot`, `clean_env`, `isolate_command`, `run_managed`, `seal_git_repo`, `HostLease`) to isolate workspaces on Linux (`bwrap`) and macOS (Seatbelt `sandbox-exec`), restrict networking, strip future git fixes, and clean up only the run's own resources.
- **Zero-secret role IPC:** Bind each benchmark’s declared model roles via [roles.py](src/benchrunner/roles.py) (`using_role_clients`, `role_client`, `judge_for_role`, `make_model_client`) or declaratively in `SuiteConfig` (`providers:` / `roles:` / per-slice `roles:`). Inside `SimPool` and container verifiers, proxy worker completions through coordinator-owned [LoopbackProxy](src/benchrunner/proxy.py) + `ProxyModelClient` (`X-BenchRunner-Role`, `X-BenchRunner-Benchmark`, bearer token) so worker processes never inherit host API keys.
- **Framework-free core:** Keep solver frameworks out of core dependencies (`pyproject.toml`). Keep custom selection policy in declarative `SuiteConfig` YAML (and [bench-architect](.agents/skills/bench-architect/SKILL.md) guidance). Disclose upstream judge departures and enforce non-self-judging by default (`validate_role_bindings`).
- **Testing & caches:** Run one `pytest` session per checkout (`addopts` clears `.pytest_tmp`). Keep every CI job inside one minute: mark a test that takes over about half a second `@pytest.mark.slow` (CI runs `-m "not slow"`; a plain `pytest` runs everything). Respect `max_parallel=1` serial runtimes (`HostLease`). Pass `--no-baseline-cache` after editing an external simulator worker.
- **Post-change verification:** After modifying a task, environment, or scorer, follow [verification steps](docs/operations.md#verify-a-change), pin new upstream URLs with `benchrunner pin`, run `benchrunner verify` (and `benchrunner check` where supported), inspect real dev attempts via `benchrunner autopsy`, and report unverified coverage. See [operations](docs/operations.md) for run recovery and scoring, and [integration](docs/integration.md) for solvers, roles, HTTP, and scheduling.
