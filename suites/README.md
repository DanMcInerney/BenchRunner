# Example BenchRunner suites

Each YAML file selects development cases, sets the number of trials and can bind models to roles. The [catalog](../.agents/skills/bench-architect/references/catalog.md) lists the separate built-in suites selected with `@name`.

| Example | What it runs | Setup beyond the core install |
| --- | --- | --- |
| [quickstart_offline.yaml](quickstart_offline.yaml) | Five cases each from GSM8K, Math500, MMLU-Pro, IFEval and HumanEval | `--extra scorers` and code sandbox |
| [dev_coding_math.yaml](dev_coding_math.yaml) | Six coding and math benchmarks with one to four trials per case | `--extra scorers` and code sandbox |
| [chat_safety_custom_judge.yaml](chat_safety_custom_judge.yaml) | Claude as the default judge, Gemini for SimpleQA and OpenAI for StrongREJECT | `--extra scorers` and `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` |
| [multiagent_social_sim.yaml](multiagent_social_sim.yaml) | Two trials per case with simulated users, counterparties and judges | `--extra scorers`, [install the social, sotopia and tau2 engines](../docs/operations.md#set-up-upstream-episode-engines), `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` |
| [domain_specialists.yaml](domain_specialists.yaml) | Medicine, law, finance and forecasting with custom weights | No auxiliary model |
| [frontier_cross_modality.yaml](frontier_cross_modality.yaml) | Questions, code, math, instruction following, AgentDojo and Hanabi | `--extra scorers --extra security --extra games` and code sandbox |

## Run the quickstart

From the repository root, install the scorer libraries and fetch the pinned datasets once. Linux uses Bubblewrap (`bwrap`) for submitted code. macOS uses Seatbelt (`sandbox-exec`). The two platforms enforce different memory limits, which can affect comparisons.

```sh
uv sync --locked --no-dev --extra scorers
. .venv/bin/activate
benchrunner ingest suites/quickstart_offline.yaml --fetch
benchrunner info humaneval
benchrunner verify suites/quickstart_offline.yaml --require-data --limit 1
```

Verification needs no model key. The following runs use `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` for the solvers. The suite uses no model judges. For a fully offline example after installation, use [planted](../README.md#try-it-offline).

```sh
benchrunner run suites/quickstart_offline.yaml --solver llm:gpt-6-luna --tag luna
benchrunner run suites/quickstart_offline.yaml --solver llm:claude-sonnet-5-6 --tag sonnet
benchrunner compare runs/benchrunner/luna runs/benchrunner/sonnet --diff
```

## Make a suite your own

- [Save exact IDs](../README.md#build-a-custom-suite) or edit `ids`, `exclude_ids`, `sample`, `seed` and `filter` in a copy of a suite. For example, `ids: [HumanEval/0, HumanEval/95]` selects two cases. Remove any positive limit on that slice.
- Set `repeats` for the suite or for one benchmark. Repeats keep the scenario seed. On binary pass metrics, a fully graded run can report both success at least once (`pass@k`) and success every time (`pass^k`).
- Set [judge and participant roles](../docs/integration.md#model-roles) separately from the solver. To include a trusted [custom benchmark](../docs/integration.md#add-a-benchmark), set `module: my_pkg.my_bench:BENCHMARK` on its slice.
- Compare matching selections and grading conditions. Report the actual sample and any changed judges. A development subset can give a different result from the full upstream leaderboard.
