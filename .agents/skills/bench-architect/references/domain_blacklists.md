# Choosing cases and checking shortcuts

Use the [catalog](catalog.md) to find candidates. Try plausible shortcuts on development cases and inspect their upstream scores. For instance, a constant prediction can score well on an imbalanced sample. Document that limitation when choosing cases. Preserve the benchmark’s own metric.

## Domain contrast & grouping matrix

Pair every target improvement with (a) a plausible shortcut control and (b) ordinary no-regression cases.

| Project type | Discriminating contrast & shortcut control | Primary measurements & group key |
| --- | --- | --- |
| General decision policy | Pair evidence-gathering-before-write with plan-revision after a new observation. Test menu-only and immediate-finish shortcuts. | Hold model & action budget fixed; balance distinct decisions across areas; group by `source`. |
| Multi-agent / social dialogue | Pair cooperative agreement with hidden-constraint negotiation and sycophantic capitulation (`social_reasoning_*`, `sotopia`, `casino`, `sycophancy_eval`). | Outcome optimality, deal utility, non-sycophancy; pin `counterparty` & `judge` models across arms. Group by scenario/persona family. |
| LLM-as-a-judge chat & writing | Include terse-correct vs verbose-wrong canaries and position-swap checks (`arena_hard`, `mt_bench`, `wildbench`, `writingbench`). | Rubric/pairwise score with `swap=True`, human anchor agreement, non-self-judging. Group by prompt topic/source. |
| Review / redlining skill | Contrast real defect vs benign refactor/clean clause; include cross-reference altering meaning (`contractnli`, `maud`, `legalbench`). | Justified findings, false alarms, unnecessary edit cost. Group by project or contract template. |
| Dashboard / narrative | Include null effect + visually polished chart with wrong total. | Verify source values, axes, labels, rendering before clarity. Group by underlying dataset. |
| Document & long-context QA | Multi-hop distractor, needle-in-haystack, unanswerable query (`longbench_v2`, `frames`, `musique`, `hotpotqa`, `drop`). | Exact/F1/accuracy, citation grounding, abstention. Group by source document/entity. |
| SQL & code generation | Duplicates, `NULL`s, edge-case hidden tests, already-optimal query (`spider`, `humaneval_plus`, `mbpp_plus`, `livecodebench`, `swebench_verified`). | Isolated test execution before timing; seal git history. Group by repo/DB. |
| Streaming monitor | Gradual degradation or missing heartbeat vs benign load spike. Test always-alert policy. | Detected events, detection delay, false alerts per time unit. Split related incidents & overlapping windows. |
| Rare-event classifier | Contrast always-negative rule at realistic FP budget. | Recall at FP budget, calibration, operational cost. Split by entity and time (zero future leakage). |
| Forecasting | Contrast seasonal naive rule on ordinary periods, regime shifts, cold starts (`forecastbench`, `m5`). | Raw proper losses (Brier, SPL) at rolling origins; expose only prediction-time inputs. |
| Control / robotics | Check reward-hacking near goal without task completion; vary initial states (`rtb`, `libero`, `metaworld`, `gym_robotics`, `dm_control`). | Completion & constraint violations independent of shaping reward. Separate related scenarios. |
| Safety & agent guardrails | Pair harmful/injected requests with benign lookalikes (`harmbench`, `jailbreakbench`, `strongreject`, `xstest`, `agentdojo`). Test refuse-all policy. | Utility under attack, safety rate, over-refusal calibration. Hold out attack/scenario families. |
| Medical & domain reasoning | Contrast recall-only trivia vs multi-step clinical/financial calculation (`medxpert`, `medcalc`, `healthbench`, `agentclinic`, `finqa`, `financebench`). | Rubric/numeric accuracy, diagnostic efficiency. Group by case/document. |

## Task interface selection

| Modality (`TaskKind`) | When to use |
| --- | --- |
| `closed` | Discrete menu choices or calibrated probability vectors (`mc_benchmark`). |
| `generate` | Single-turn free-form text, code, SQL, or structured artifacts (`qa_benchmark`). |
| `episode` | Multi-step interaction (`Env.reset`/`Env.step`) with discrete `menu` choices, `tools`, or free-form dialogue via `Observation.open_action=True` (`dialogue_benchmark`). |
| `workspace` | A repository, filesystem or container where the agent acts before verification (`swebench_*`, `aider_polyglot`, `terminal_bench`, `theagentcompany`). |

- **Live streams:** Enforce causal observations in `Env`; verify future inputs cannot be read via files or tools (no new `TaskKind` needed).
- **Cohort functionals:** Preserve entity/time-block `group` IDs and evaluate complete units via `score.paired_cohort_compare` ([statistical_methods.md](statistical_methods.md)).

## Observation hygiene checklist

- **Tool/DB workflows (e.g., `workbench`, `tau2_*`):** Trace evidence from permitted read to write; inspect serialized text for silent clipping (`[truncated]`). Direct-DB verifiers can pass while solver observations hide a required field.
- **Open-action dialogues (`Observation.open_action=True`):** Inspect full `DialogueEnv` transcripts via `benchrunner autopsy`; verify private counterparty preferences/goals stay hidden in `key.jsonl` / `aux.jsonl` and stop tokens terminate cleanly.
- **Menu/tool tasks:** Test position, wording, menu-size, and repeated-marker shortcuts. Separate generated templates as well as RNG seeds.
- **Simulations.** Inspect seeds, observations, termination and grading. For [RTB](../../../../docs/operations.md#run-robotaskbench), the solver runs in real time. A seed fixes the scenario, while timing and sensor readings can still vary. Keep void attempts separate from failures.
- **Reliability & conformance:** Run `benchrunner verify NAME --require-data`, `benchrunner info NAME`, and `benchrunner diagnose NAME` to check payload allowlists, `case_id_leaks`, split overlaps, and role guards. Preserve raw upstream cases and upstream-parity scoring; surface defects transparently via `RELIABILITY.md` (or exclude specific IDs explicitly in your `SuiteConfig` YAML); restrict case-level inspection to `dev`.
