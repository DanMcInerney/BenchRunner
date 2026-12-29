# Oracle, Model-Judge & Auxiliary-Participant Specification

For an existing benchmark, call its own evaluator and preserve its prompts, turn order, parsing and verdicts. Bind models to the roles it declares. For a custom task, use deterministic checks where possible and model judgment for criteria that need interpretation. Keep an auxiliary-model outage unmeasured.

## Role-binding runtime (`roles.py`) & CLI flags

BenchRunner ships **29 auxiliary-LLM benchmarks**: 28 across three standard roles (`ModelRole`), plus `agentclinic` with upstream's own three agents:
- **`judge` (`grading=True`, 24 benchmarks):** 20 judge-only (`alpacaeval_2`, `arena_hard`, `atlas`, `excytin`, `financebench`, `frames`, `harmbench`, `healthbench`, `jailbreakbench`, `mt_bench`, `omni_math`, `online_mind2web`, `simpleqa`, `strongreject`, `sycophancy_eval`, `theagentcompany`, `visualwebarena`, `wildbench`, `writingbench`, `xstest`) + 2 paired with `counterparty` (`social_reasoning_calendar`, `sotopia`) + 2 paired with `user_sim` (`tau2_retail`, `tau2_airline`, for upstream's natural-language assertions). `alpacaeval_2` needs a judge endpoint that returns token logprobs.
- **`counterparty` (`grading=False`, 5 benchmarks):** `social_reasoning_marketplace`, `social_reasoning_calendar`, `sotopia`, `casino`, `clembench_taboo`. `social_reasoning_marketplace` and `casino` are scored from the deal itself, as upstream does, and bind no judge.
- **`user_sim` (`grading=False`, 3 benchmarks):** `tau2_retail`, `tau2_airline`, `tau2_telecom`.
- **`agentclinic`'s own agents:** `patient` and `measurement` (`grading=False`) and `moderator` (`grading=True`, upstream's diagnosis comparison).

Runtime & CLI contracts:
- **ContextVar scoping ([roles.py](../../../../src/benchrunner/roles.py)):** Bind clients via `using_role_clients({"judge": client, "counterparty": partner}, cache_path=...)`. Adapters resolve live endpoints via `role_client(role)` or `judge_for_role(role="judge")` (sharing one scoped SQLite `_JudgeCache` per path, closed on scope exit).
- **Zero-secret worker IPC:** Inside `SimPool`, the coordinator hosts a thread-safe [LoopbackProxy](../../../../src/benchrunner/proxy.py) on `127.0.0.1` and passes only `(proxy_url, role_models)` to workers. Workers bind `ProxyModelClient` (`X-BenchRunner-Role`) under `worker_env()` with zero host API keys.
- `run`, `serve` and `run-agent` accept `--focal-model MODEL` and the explicit override `--allow-self-judging`. These commands, `score` and `compare` accept repeated `--role ROLE=MODEL`, `--judge MODEL`, `--role-base-url URL` and `--role-api-key-env VAR`. See [role configuration](../../../../docs/integration.md#model-roles) for YAML overrides.
- `benchrunner verify NAME` checks that the plan refuses unbound roles and self-judging by default and discloses departures from the official judge.

## Custom rubrics, pairwise comparisons and participant roles

- **Rubrics.** Define atomic criteria with positive and negative examples; require cited evidence (clause, passage, chart label) and verify cited evidence exists.
- **Pairwise comparisons.** Strip author/model identifiers, evaluate both `(A, B)` and `(B, A)` orders (`swap=True`), and record ties and order disagreements. Audit disagreements on `dev` before scaling.
- **Role binding & anti-self-judging:** Declare `roles=(ModelRole(name="judge", grading=True, official_model=...),)` on `Benchmark`. Pin `focal_model` and bind `role_bindings={"judge": ...}` in the plan. `validate_role_bindings` ([judge.py](../../../../src/benchrunner/judge.py)) normalizes model IDs (`normalize_model_id`), refuses matching engines by default (`SelfJudgingError`), and emits disclosures for unpinned focal models, `allow_self_judging=True` overrides, or departures from `official_model`.
- **LLM-as-a-participant (`counterparty`, `user_sim`):** Keep participant models identical across baseline and candidate arms (pin in `RunPlan`), verify `Observation.open_action=True` turns and stop conditions (`stop_token`, `max_ticks`) on `dev` via `benchrunner autopsy`, and monitor `LoopbackProxy.downgrades()` / `Scored.model_downgrades`.
- **Role declarations:** Declare `providers:` and `roles:` (plus `focal_model:`) explicitly in your `SuiteConfig` YAML so cross-provider routing and non-self-judging guards (`validate_role_bindings`) are enforced automatically. Log rubric version, provider substitutions, cost, and observed swap agreement.

### Native `RubricJudge` API

```python
from benchrunner.roles import judge_for_role, using_role_clients

with using_role_clients({"judge": client}, cache_path=cache_db):
    judge = judge_for_role("judge")
    rubric_verdict = judge.grade_rubric(prompt, response, rubric)
    pair_verdict = judge.grade_pairwise(prompt, cand_a, cand_b, criteria, swap=True)
```

- `rubric_verdict` returns `passed`, `score`, `reason`, `observed_model`.
- `pair_verdict` scores from A's perspective (`1.0` A wins, `0.0` B wins, `0.5` tie); reversed-order disagreement resolves to `0.5` with `swapped_agreed=False`.
- Malformed JSON, out-of-range rubric scores/flags, or invalid pairwise winners raise `ScoringError` (recorded as `ScoringStatus.ERROR` for retry, never `0.0`).

## Check a custom judge

Try plausible wrong answers alongside valid responses, including justified abstention when the task allows it. Check order sensitivity and compare judgments with independent human ratings. Report the sample size, agreement, disagreements and any gaps. With sparse labels, compare the same cases in both runs and report the human-rated subset separately.

Keep these checks separate from upstream scores. After a grading change, update `Benchmark.grading_revision` for inputs the automatic fingerprint cannot see and [regrade both runs](statistical_methods.md).
