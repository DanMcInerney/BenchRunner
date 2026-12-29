---
name: bench-architect
description: >-
  Choose benchmarks and individual cases, build and audit a fast BenchRunner suite,
  or evaluate improvements to a script, skill, model, pipeline or general agent.
  Use for representative sampling, held-out comparisons and recursive self-improvement.
---

# Build a reproducible suite

Save the selected cases, repeats and model roles in a single `SuiteConfig` file. Use BenchRunner to execute it and report upstream scores. The user decides what the results mean.

| Question | Evidence |
| --- | --- |
| Can this run? | A `dev` trial with inspected inputs and a graded attempt |
| What should change? | Paired development cases, failure traces, cost and coverage gaps |
| How do two solvers compare? | A frozen selection, paired results, uncertainty and missing-data bounds |

## 1. Specify the claim

1. Inspect the target project, adapter, tests, representative inputs, and prior diagnostics.
2. Freeze the specification before running candidates: mutable component, expected behavior delta, baseline, permitted observations/actions, deployment constraints, costly regressions, minimum worthwhile gain (`min_delta`), compute/USD budget, and refutation criteria. Ask only about consequential unknowns.
3. Hold all non-target variables fixed (model, tools, scenario seeds, context, prompts, step/token budgets, auxiliary role models). Add a compute-matched control when extra spend could explain gains. For deterministic transforms, prove semantic equivalence before timing.

## 2. Choose benchmarks

The generated [catalog](references/catalog.md) lists every registered benchmark, its domain, task kind, source, metric, model roles and built-in suites. The [example YAML files](../../../suites/README.md) show how to combine slices and which extras they need.

Start with `benchrunner list`, `benchrunner info NAME` (which reads the auto-generated `RELIABILITY.md` + `reliability.json`), `benchrunner verify NAME`, `benchrunner diagnose NAME`, and `UpstreamPin` metadata. When research is permitted, verify primary sources, official splits, scorers, licenses, and retrieval dates; when offline, cite local sources and flag unknowns.

Emit a candidate table with one row per serious option (plus a mainstream alternative when one exists):
- Task fit, modality (`closed`/`generate`/`episode`/`workspace`), allowed actions (including `Observation.open_action` for dialogue/multi-agent episodes), intended failure, decision mechanism.
- Accessibility (`source`: `fetch`/`local`/`gated`/`external`), platform tier (Linux/macOS native vs `linux/amd64` Docker), auxiliary roles (including `judge`, `counterparty`, `user_sim` and AgentClinic’s three roles), contamination, ambiguity, scorer fidelity, overlap.
- Pilot estimates: setup time, wall time, parallelism, tokens, tool calls, auxiliary-model & grading cost.
- Accept/reject rationale and discriminating pilot for uncertain picks.

Exclude unavailable tasks, unsupported interfaces, and unreliable measurements from the claim. Add private tasks when public sets miss the workflow. Disclose all departures from upstream scoring and official auxiliary models.

## 3. Freeze development cases

Inspect serialized **`dev`** observations, legal actions, and a real `benchrunner autopsy`. Confirm an observation-only reference can discover required evidence (a copied answer tests only the grader). Check [domain_blacklists.md](references/domain_blacklists.md), including immediate-finish shortcuts on episodes and sycophancy/length shortcuts on dialogue/judge tasks.

- **Narrow claims:** Include ordinary work, boundaries, high-cost failures, no-change, and abstention controls; weight by frequency or risk.
- **Broad claims:** Cover distinct decision mechanisms across areas (evidence gathering, planning, revision, calibration, recovery); hold out unseen families/domains for transfer; label recall/interface/shortcut controls and regression anchors.
- **Leakage cuts:** Keep related entities, templates, DBs, documents, scenario windows, and matched controls in one split; deduplicate semantically across datasets/formats; start with 1 case per independent group; keep `heldout`/`vault` groups out of examples, profiling, and tuning.
- **Provenance:** Record ID, decision, available evidence, expected failure, inclusion reason, and `source`. Never select on observed candidate gains. Surface verified upstream defects transparently via `RELIABILITY.md` and `exclude_ids` in a suite when appropriate, keeping upstream-parity scoring intact.

### Select and replay with `SuiteConfig`

Compose mixed suites directly in YAML/JSON (`SuiteConfig`), using `benchrunner cases NAME` and `benchrunner save suites/<name>.yaml "<specs>" --check-data`:

- Choose `ids` or a positive `limit` per benchmark. Use `exclude_ids`, `sample` (`head` / `random` / `stratified`), `seed`, `filter` (`id_pattern` / `group`), `repeats`, `timeout`, `weight`, and external `module: pkg.mod:BENCHMARK` references.
- Declare `providers:` and `roles:` (suite-wide or per-slice `roles:` overrides) so judge and participant models are pinned inside the same reproducible YAML file.
- Match solver capabilities to `TaskKind`. Use a [workspace agent](../../../docs/integration.md#external-agents) for repository edits and a [solver image](../../../docs/operations.md#run-robotaskbench) for RTB. For auxiliary-LLM benchmarks (`@judge`, `@multiagent`, etc.), pin explicit judge/participant bindings and `--focal-model` before spend ([oracle_and_judge_guide.md](references/oracle_and_judge_guide.md)).
- For paired comparisons, run both configurations into separate output directories within authorized budget; parallelize independent trials while respecting `max_parallel=1` runtimes.

## 4. Audit and report

For new tasks, prefer BenchRunner's declarative builders (`mc_benchmark`, `qa_benchmark`, `dialogue_benchmark` in `benchrunner.declarative`) or `workspace.benchmark`, pin remote URLs with `benchrunner pin <url>` (`--gated` for gated HF sources), and validate adapters with `benchrunner verify <spec> --require-data`, `benchrunner check <spec>`, and `benchrunner diagnose <spec>`.

- Keep stream observations causal and enforce the isolation boundaries in [sandbox_isolation.md](references/sandbox_isolation.md).
- Preserve the upstream evaluator and its handling of model replies. See [judges and participants](references/oracle_and_judge_guide.md) for binding, disclosure and separate validation checks.
- Compare runs with `benchrunner compare BASE CANDIDATE --diff` (or `--format json`) following [statistical_methods.md](references/statistical_methods.md).
- Report the suite file, replay commands, independent group counts, raw means, portfolio summary, intervals, costs, role bindings and missing evidence. Keep `heldout` and `vault` reporting aggregate.
