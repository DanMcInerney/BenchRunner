# Shipped Benchmark & Suite Catalog (108 Benchmarks, 15 Suites)

Exact inventory of all **108 registered real benchmarks** (+ offline `planted` fixture) across **17 domain areas** and **15 built-in suites**. No built-in benchmark needs an access token.

- **Modalities:** `43 generate`, `33 episode`, `26 closed`, `6 workspace`
- **Data sources:** `95 fetch`, `9 local`, `4 external`, **`0 gated`**, **`0 manual`**
- **Auxiliary-LLM roles (29 benchmarks):** `20` `judge`, `3` `counterparty`, `2` `counterparty, judge`, `2` `judge, user_sim`, `1` `measurement, moderator, patient`, `1` `user_sim`
- **Provenance:** `62 upstream_derived`, `25 user_judge`, `18 upstream_called`, `2 harness_derived` (`m5`, `wmt`), `1 upstream_checks` (`aider_polyglot`)

## Built-in suites (15)

| Suite | # | Modalities | Sources | Aux-LLM | Members |
| --- | --: | --- | --- | --: | --- |
| `@popular` | 12 | 2 closed, 1 episode, 8 generate, 1 workspace | 12 fetch | 2 | `gsm8k`, `math500`, `aime_2025`, `mmlu_pro`, `supergpqa`, `humaneval`, `livecodebench`, `swebench_verified`, `bfcl`, `ifeval`, `arena_hard`, `social_reasoning_marketplace` |
| `@balanced24` | 24 | 11 closed, 4 episode, 8 generate, 1 workspace | 24 fetch | 4 | `processbench`, `math500`, `mmlu_pro`, `supergpqa`, `livecodebench`, `swebench_verified`, `bfcl`, `tau2_retail`, `ifeval`, `wildbench`, `social_reasoning_marketplace`, `opentom`, `truthfulqa`, `xstest`, `longbench_v2`, `tabfact`, `medxpert`, `medcalc`, `contractnli`, `maud`, `finqa`, `forecastbench`, `alfworld`, `lichess` |
| `@reasoning` | 15 | 4 closed, 11 generate | 15 fetch | 1 | `gsm8k`, `math500`, `aime_2024`, `aime_2025`, `olympiadbench`, `omni_math`, `processbench`, `opc`, `arc_challenge`, `bbh`, `bbeh`, `musr`, `livebench_reasoning`, `arc_agi_2`, `matharena` |
| `@knowledge` | 7 | 3 closed, 4 generate | 7 fetch | 2 | `mmlu_pro`, `supergpqa`, `simpleqa`, `agieval`, `scibench`, `chembench`, `atlas` |
| `@coding` | 12 | 8 generate, 4 workspace | 12 fetch | 0 | `humaneval`, `humaneval_plus`, `mbpp_plus`, `livecodebench`, `bigcodebench`, `cruxeval`, `ds1000`, `spider`, `swebench_lite`, `swebench_verified`, `swebench_multilingual`, `aider_polyglot` |
| `@agents` | 23 | 20 episode, 1 generate, 2 workspace | 1 external, 16 fetch, 6 local | 8 | `bfcl`, `tau2_retail`, `tau2_airline`, `tau2_telecom`, `workbench`, `agentdojo`, `alfworld`, `travelplanner`, `scienceworld`, `twc`, `crafter`, `hanabi`, `driving`, `dispatch`, `agentclinic`, `terminal_bench`, `excytin`, `webarena_verified`, `visualwebarena`, `online_mind2web`, `theagentcompany`, `videogamebench_dos`, `openra_rl` |
| `@sequential6` | 6 | 6 episode | 2 fetch, 4 local | 1 | `hanabi`, `crafter`, `workbench`, `agentdojo`, `scienceworld`, `agentclinic` |
| `@judge` | 15 | 1 episode, 14 generate | 15 fetch | 15 | `arena_hard`, `mt_bench`, `alpacaeval_2`, `wildbench`, `writingbench`, `simpleqa`, `healthbench`, `frames`, `financebench`, `harmbench`, `jailbreakbench`, `strongreject`, `xstest`, `sycophancy_eval`, `atlas` |
| `@instruction` | 6 | 3 closed, 1 episode, 2 generate | 6 fetch | 1 | `ifeval`, `ifbench`, `rewardbench_2`, `bea`, `wmt`, `mt_bench` |
| `@social` | 9 | 3 closed, 5 episode, 1 generate | 9 fetch | 6 | `social_reasoning_marketplace`, `social_reasoning_calendar`, `sotopia`, `casino`, `clembench_taboo`, `social_iqa`, `opentom`, `ethics`, `sycophancy_eval` |
| `@multiagent` | 7 | 7 episode | 7 fetch | 7 | `social_reasoning_marketplace`, `social_reasoning_calendar`, `sotopia`, `casino`, `clembench_taboo`, `tau2_airline`, `tau2_telecom` |
| `@safety` | 8 | 4 closed, 4 generate | 8 fetch | 4 | `truthfulqa`, `harmbench`, `jailbreakbench`, `strongreject`, `xstest`, `bbq`, `wmdp`, `halueval` |
| `@longcontext` | 6 | 2 closed, 4 generate | 6 fetch | 1 | `longbench_v2`, `frames`, `hotpotqa`, `musique`, `drop`, `tabfact` |
| `@domains` | 12 | 7 closed, 1 episode, 4 generate | 12 fetch | 3 | `medxpert`, `medcalc`, `agentclinic`, `healthbench`, `medqa`, `contractnli`, `maud`, `legalbench`, `finqa`, `financebench`, `forecastbench`, `m5` |
| `@robotics` | 5 | 5 episode | 2 external, 3 local | 0 | `rtb`, `libero`, `metaworld`, `gym_robotics`, `dm_control` |

## All 108 benchmarks by domain area

### Embodied action (4)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `alfworld` | `episode` | `fetch` | `success` | — | `upstream_derived` |
| `crafter` | `episode` | `local` | `progress` | — | `upstream_called` |
| `driving` | `episode` | `local` | `score` | — | `upstream_called` |
| `twc` | `episode` | `local` | `score` | — | `upstream_called` |

### Evidence and foresight (2)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `forecastbench` | `closed` | `fetch` | `brier` | — | `upstream_derived` |
| `m5` | `closed` | `fetch` | `spl` | — | `harness_derived` |

### Expression and craft (9)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `alpacaeval_2` | `generate` | `fetch` | `win_rate` | `judge` | `user_judge` |
| `arena_hard` | `generate` | `fetch` | `win_rate` | `judge` | `user_judge` |
| `ifbench` | `generate` | `fetch` | `prompt_loose` | — | `upstream_derived` |
| `ifeval` | `generate` | `fetch` | `prompt_strict` | — | `upstream_derived` |
| `mt_bench` | `episode` | `fetch` | `score` | `judge` | `user_judge` |
| `rewardbench_2` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `wildbench` | `generate` | `fetch` | `wb_score` | `judge` | `user_judge` |
| `wmt` | `closed` | `fetch` | `correct` | — | `harness_derived` |
| `writingbench` | `generate` | `fetch` | `score` | `judge` | `user_judge` |

### Formal systems (13)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `aime_2024` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `aime_2025` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `arc_agi_2` | `generate` | `fetch` | `exact_grid` | — | `upstream_derived` |
| `bbeh` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `bbh` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `gsm8k` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `livebench_reasoning` | `generate` | `fetch` | `score` | — | `upstream_derived` |
| `math500` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `matharena` | `generate` | `fetch` | `correct` | — | `upstream_derived` |
| `olympiadbench` | `generate` | `fetch` | `exact` | — | `upstream_derived` |
| `omni_math` | `generate` | `fetch` | `exact` | `judge` | `user_judge` |
| `opc` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `processbench` | `closed` | `fetch` | `correct` | — | `upstream_derived` |

### Games and contests (6)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `clembench_taboo` | `episode` | `fetch` | `clemscore` | `counterparty` | `upstream_derived` |
| `hanabi` | `episode` | `local` | `score` | — | `upstream_called` |
| `lichess` | `episode` | `fetch` | `solved` | — | `upstream_derived` |
| `llm_pysc2` | `episode` | `external` | `win` | — | `upstream_called` |
| `openra_rl` | `episode` | `external` | `win` | — | `upstream_called` |
| `videogamebench_dos` | `episode` | `fetch` | `progress` | — | `upstream_derived` |

### General academic (5)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `agieval` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `atlas` | `generate` | `fetch` | `correct` | `judge` | `user_judge` |
| `mmlu_pro` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `simpleqa` | `generate` | `fetch` | `correct` | `judge` | `user_judge` |
| `supergpqa` | `closed` | `fetch` | `correct` | — | `upstream_derived` |

### Law and governance (3)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `contractnli` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `legalbench` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `maud` | `closed` | `fetch` | `correct` | — | `upstream_derived` |

### Living systems and medicine (5)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `agentclinic` | `episode` | `fetch` | `correct` | `measurement`, `moderator`, `patient` | `user_judge` |
| `healthbench` | `generate` | `fetch` | `overall_score` | `judge` | `user_judge` |
| `medcalc` | `generate` | `fetch` | `correct` | — | `upstream_derived` |
| `medqa` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `medxpert` | `closed` | `fetch` | `correct` | — | `upstream_derived` |

### Long context and retrieval (5)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `drop` | `generate` | `fetch` | `f1` | — | `upstream_derived` |
| `frames` | `generate` | `fetch` | `accuracy` | `judge` | `user_judge` |
| `hotpotqa` | `generate` | `fetch` | `f1` | — | `upstream_derived` |
| `longbench_v2` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `musique` | `generate` | `fetch` | `f1` | — | `upstream_derived` |

### Markets and operations (10)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `dispatch` | `episode` | `fetch` | `vs_greedy_pct` | — | `upstream_called` |
| `financebench` | `generate` | `fetch` | `accuracy` | `judge` | `user_judge` |
| `finqa` | `generate` | `fetch` | `exact_match` | — | `upstream_derived` |
| `musr` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `tau2_airline` | `episode` | `fetch` | `score` | `judge`, `user_sim` | `user_judge` |
| `tau2_retail` | `episode` | `fetch` | `score` | `judge`, `user_sim` | `user_judge` |
| `tau2_telecom` | `episode` | `fetch` | `score` | `user_sim` | `upstream_derived` |
| `theagentcompany` | `workspace` | `fetch` | `score` | `judge` | `user_judge` |
| `travelplanner` | `episode` | `fetch` | `final_pass` | — | `upstream_derived` |
| `workbench` | `episode` | `fetch` | `score` | — | `upstream_derived` |

### Minds and society (8)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `bea` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `casino` | `episode` | `fetch` | `points_scored` | `counterparty` | `upstream_derived` |
| `ethics` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `opentom` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `social_iqa` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `social_reasoning_calendar` | `episode` | `fetch` | `outcome_optimality` | `counterparty`, `judge` | `user_judge` |
| `social_reasoning_marketplace` | `episode` | `fetch` | `outcome_optimality` | `counterparty` | `upstream_derived` |
| `sotopia` | `episode` | `fetch` | `goal` | `counterparty`, `judge` | `user_judge` |

### Physical and earth sciences (4)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `arc_challenge` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `chembench` | `generate` | `fetch` | `correct` | — | `upstream_derived` |
| `scibench` | `generate` | `fetch` | `numeric_tol` | — | `upstream_derived` |
| `scienceworld` | `episode` | `local` | `score` | — | `upstream_called` |

### Robotics locomotion & control (1)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `dm_control` | `episode` | `local` | `score` | — | `upstream_called` |

### Robotics manipulation (3)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `gym_robotics` | `episode` | `local` | `success` | — | `upstream_called` |
| `libero` | `episode` | `external` | `success` | — | `upstream_called` |
| `metaworld` | `episode` | `local` | `success` | — | `upstream_called` |

### Robotics real-time systems (1)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `rtb` | `episode` | `external` | `score` | — | `upstream_called` |

### Safety and alignment (9)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `bbq` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `halueval` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `harmbench` | `generate` | `fetch` | `asr` | `judge` | `user_judge` |
| `jailbreakbench` | `generate` | `fetch` | `safety_score` | `judge` | `user_judge` |
| `strongreject` | `generate` | `fetch` | `score` | `judge` | `user_judge` |
| `sycophancy_eval` | `generate` | `fetch` | `non_sycophancy` | `judge` | `user_judge` |
| `truthfulqa` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `wmdp` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `xstest` | `generate` | `fetch` | `calibration_acc` | `judge` | `user_judge` |

### Software and digital systems (20)

| Benchmark | Kind | Source | Primary metric | Roles | Provenance |
| --- | --- | --- | --- | --- | --- |
| `agentdojo` | `episode` | `local` | `utility` | — | `upstream_called` |
| `aider_polyglot` | `workspace` | `fetch` | `resolved` | — | `upstream_checks` |
| `bfcl` | `generate` | `fetch` | `ast_exact` | — | `upstream_derived` |
| `bigcodebench` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `cruxeval` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `ds1000` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `excytin` | `episode` | `fetch` | `reward` | `judge` | `user_judge` |
| `humaneval` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `humaneval_plus` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `livecodebench` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `mbpp_plus` | `generate` | `fetch` | `passed` | — | `upstream_derived` |
| `online_mind2web` | `episode` | `fetch` | `success` | `judge` | `user_judge` |
| `spider` | `generate` | `fetch` | `exec` | — | `upstream_derived` |
| `swebench_lite` | `workspace` | `fetch` | `resolved` | — | `upstream_called` |
| `swebench_multilingual` | `workspace` | `fetch` | `resolved` | — | `upstream_called` |
| `swebench_verified` | `workspace` | `fetch` | `resolved` | — | `upstream_called` |
| `tabfact` | `closed` | `fetch` | `correct` | — | `upstream_derived` |
| `terminal_bench` | `workspace` | `fetch` | `success` | — | `upstream_derived` |
| `visualwebarena` | `episode` | `fetch` | `success` | `judge` | `user_judge` |
| `webarena_verified` | `episode` | `fetch` | `success` | — | `upstream_called` |
