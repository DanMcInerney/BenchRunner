# Sample size, scoring and comparison

Use pilot results to choose a sample. The [scoring module](../../../../src/benchrunner/score.py) computes the statistics below. The runner leaves stopping and deployment decisions to the user.

## 1. Sizing from paired pilot evidence

1. Run baseline and representative alternative on matched `dev` cases under identical conditions. Record paired deltas, per-trial `seconds` and `cost_usd`, within-case variance, and setup cost.
2. **Clustering:** Assign shared `Case.group` by independent unit (contract, DB, conversation, time block). Design effect approximation: `1 + (mean_group_size - 1) * max(0, ICC)`. Prefer adding independent groups over adding items per group.
3. **Allocation:** Allocate cases across strata by target weight, variance, and clustering within wall-time and USD budgets. Charge repeats in both arms; measure parallel wall time separately.
4. **Repeats & reliability:** Use repeats (`k > 1`) for run-to-run variance, setup amortization, or bounded pools (repeats on one case still share its `group`). For binary outcomes with `c` passes in `n` trials:
   - `score.pass_at_k(n, c, k)`: probability `>= 1` of `k` draws passes.
   - `score.pass_pow_k(n, c, k)`: probability all `k` draws pass.
   - `score.scored` reports these statistics for metrics with a finite `scale.pass_value` when `repeats > 1` and all trials have grades. An RTB score measures progress, time and safety. Use its separate `pass_rate` to check completion.

### Uncertainty & resolution floor

- **Exact two-sided sign test (`score.exact_sign_test`):** Minimum discordant independent pairs needed for `p <= alpha` is `ceil(log2(2 / alpha))` (`6` at `alpha=0.05` -> `resolution_floor = 6 / G` when `G >= 6`, else `None`).
- **Cluster-aware 95% CI (`score.interval`):**
  * `G < 2` independent groups -> `(-inf, +inf)` (no finite CI).
  * Zero-variance binary extremes (`0` or `1`) -> Wilson score interval (when `allow_wilson=True`).
  * `2 <= G < 15` -> cluster-robust Student-t (`df = G - 1`); finite primary-metric `Scale.limits` clamp single-arm bounds to `[lo, hi]` and paired delta bounds to `[-(hi - lo), +(hi - lo)]` (auxiliary & half-bounded metrics stay unclamped).
  * `G >= 15` -> 2000-draw deterministic cluster bootstrap.

## 2. Scale preservation & portfolio aggregation

- Keep `domain_worst`, baseline `floor`, and `ceiling` strictly separate (e.g., binary Brier loss: `ceiling=0.0`, `floor=0.25` for constant `0.5`, `domain_worst=1.0`; never clamp per-case losses at `0.25`).
- **`Scale.bounded_skill(mean, floor)`:** Maps `floor -> 0.0`, `ceiling -> +1.0`, `domain_worst -> -1.0` (smooth hyperbolic lower tail if `domain_worst` is infinite). **Invariant:** apply ONLY to aggregated benchmark means at portfolio roll-up, NEVER per-case (preserves proper scoring rules). Always report raw means beside skill.
- **Portfolio roll-up:** Apply declared stratum/benchmark weights within areas, then weight areas equally. A slice with `weight: 0` stays in regression checks but contributes nothing to mean skill.
- **Non-decomposable cohort metrics:** Use `score.paired_cohort_compare` (paired cluster bootstrap + exact/Monte-Carlo unit-swap permutation over complete independent units).
- **Sparse gold + proxy calibration:** See [oracle_and_judge_guide.md](oracle_and_judge_guide.md).

## 3. Comparison identity pins

| Artifact | What it hashes / binds |
| --- | --- |
| `suite_fingerprint` | Split, `items_sha256`, sorted selected ID sets (order-insensitive). |
| `SuiteConfig.digest()` | Canonical SHA-256 of the YAML/JSON suite specification (slices, sampling, filters, repeats, providers, roles). |
| `grading_revision` | `key_sha256`, `metric`, grader callable fingerprint, `Scale`, `UpstreamPin`, `Benchmark.grading_revision`, bound grading roles. |

Keep all artifacts under evaluator control. Grade natively (`benchrunner score` / `benchmark.judged`) and compare via `benchrunner compare`. Fixed-sample scoring checks both arms against the split, cases, repeats, pins, and matching grading revisions. Check coverage by `(benchmark, case_id, repeat)`. Earlier retries can appear in the same records file.

## 4. Read paired results

- Compare matched arms with `benchrunner compare BASE CANDIDATE --diff` (or `--format json`) after fixing sample size, splits, repeats, and auxiliary role bindings in advance.
- Note: `preserve_groups=True` keeps related rows adjacent in `items.jsonl`, but an arbitrary prefix can still split a group — verify that the selection contains complete groups.
- Report plan or grading changes, incomplete pairs, contested differences and regressions. An interval based on fewer than two independent groups is unbounded. Keep `vault` untouched during tuning.
