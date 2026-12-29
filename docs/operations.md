# Runbook

Use the [catalog](../.agents/skills/bench-architect/references/catalog.md) for exact suite membership, task kinds, roles and sources. Use `benchrunner COMMAND --help` for flags. Replace uppercase placeholders before executing examples.

## Prepare data

1. From a checkout with Python 3.12+, run `uv sync --locked --no-dev` and `. .venv/bin/activate`. Append each required `--extra NAME` to the same sync command. See [dependency groups](../pyproject.toml).
2. Fix one data root for the entire comparison. Precedence is `--data PATH`, then `BENCHRUNNER_DATA_DIR`, then `~/.cache/benchrunner/benchmarks`.
3. Run `benchrunner list` (or `--format json`). Inspect the source, task kind, primary metric, split sizes and baselines. `all` excludes the synthetic fixture `planted`.
4. Ingest only the intended selection. Every `ingest` automatically writes `RELIABILITY.md` and `reliability.json` into `<data_root>/<benchmark>/` covering upstream provenance, platform readiness, shortcut floor audits, split hygiene, and upstream caveats. Run `benchrunner info NAME` at any time to inspect it (before or after ingestion).

| Requirement | Action |
| --- | --- |
| Offline smoke test | `benchrunner ingest planted` then `benchrunner info planted` and `benchrunner check planted` |
| Pinned downloads | `benchrunner ingest SPEC --fetch` verifies source hashes. Stop on drift. For custom gated sources, require operator opt-in and HTTPS with `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`. |
| Local generation or simulation | Install the matching `simulators`, `robotics`, `games`, `security`, `science`, `browser`, or `episodes` extra. Install Java for `twc` and `scienceworld`. Run `benchrunner ingest SPEC`. |
| Upstream episode engines | For τ², SRBench, WorkBench, ALFWorld, SOTOPIA and Taboo, [set up the selected engines](#set-up-upstream-episode-engines) before running trials. |
| External simulators | See [RoboTaskBench](#run-robotaskbench) for its revision check. Configure `LIBERO_ROOT` and `LIBERO_PYTHON` for LIBERO. |
| Upstream graders | Add `--extra scorers` when required. Preserve the pinned parser, scoring rule and metric scale. Report unavailable dependencies. |
| Submitted code and workspaces | Linux uses Bubblewrap (`bwrap`); macOS uses Seatbelt (`sandbox-exec`). Docker `linux/amd64` benchmarks check platform support upfront and fail cleanly with `Misconfigured` when unavailable. See [isolation](../.agents/skills/bench-architect/references/sandbox_isolation.md). |
| Model roles | Bind all [participant and grading roles](integration.md#model-roles) via CLI flags or `providers:` / `roles:` in your YAML suite. Verify the focal model and role identities before spending. |

For LIBERO, a player gets what [LIBERO's own evaluation](../src/benchrunner/sets/libero.py) feeds a policy, under the same names:
two 128x128 camera pictures in `data["images"]` (`agentview_rgb` and `eye_in_hand_rgb`, base64 PNG, upright), `joint_states`,
`gripper_states` and the instruction. LIBERO hands a policy the same pixels with the bottom row first, so flip the rows for a policy
trained on its data. Object positions stay with the judge. As in LIBERO, the scene settles for 5 steps before the first look and a
trial lasts up to 600 more, here 120 decisions of 5 steps each. The simulator draws the pictures, so each worker host needs working
EGL or OSMesa. Scores from before `camera-pictures-v1` came from exact object positions, no picture and half the steps. They are not
comparable, and `benchrunner compare` refuses to pair them.

## Run RoboTaskBench

RTB's `standard` suite has 40 missions. Each has one `dev` case (seed 0) and one `heldout` case (seed 1). Use `--split all --limit 0` for all 80 trials. With `RTB_REPO` unset, these commands use the bundled catalog and need no simulator or Docker.

```sh
benchrunner ingest rtb
benchrunner cases rtb --split dev --limit 5 --format spec
```

**Check the RTB revision before installing images.** The [adapter](../src/benchrunner/envs/rtb.py) checks the contents of `rtb/` and `suites/` against its pinned Git commit, including checks for untracked files. The current pin is absent from the public RTB history. A public clone alone can run [RTB independently](https://github.com/DanMcInerney/robotaskbench#run-it). For a BenchRunner trial, use a checkout containing the pin and matching those two directories.

```sh
export RTB_REPO=/path/to/compatible/robotaskbench
export RTB_PYTHON="$RTB_REPO/.venv/bin/python"
( cd "$RTB_REPO" && uv sync --locked )
benchrunner ingest rtb
benchrunner verify rtb --require-data --no-e2e
( cd "$RTB_REPO" && uv run rtb setup && uv run rtb doctor --timing )
```

RTB plays and judges the trial on a real-time clock with the robot's own interface and standard deadlines. To check the installation without a model, run one trial with `--solver baseline:still`. The robot receives no commands.

For a coding agent, build its image on the RTB host. This example uses the [Codex image](https://github.com/DanMcInerney/robotaskbench/tree/main/rtb/examples/codex) and spends the host's Codex login. Save **only the fields inside** RTB's `solver:` mapping in `solver.yaml`. The `image` field is required.

```yaml
image: codex-solver
logins: [codex]
env: {MODEL: gpt-6.3-astra, EFFORT: xhigh}
```

```sh
docker build -t codex-solver "$RTB_REPO/rtb/examples/codex"
benchrunner run rtb --split dev --limit 1 --solver benchrunner.envs.rtb:Container --solver-arg file=solver.yaml --tag robot
```

For Claude Code or Antigravity, use the matching image and credentials from [RTB's examples](https://github.com/DanMcInerney/robotaskbench/tree/main/rtb/examples). For your own solver, the file can also set `command`, `secrets`, `reach`, `share` and `internet`. Put secret **names** in `secrets`. Values come from the environment. Each robot in a team gets its own solver process.

RTB reports room for trials through `rtb play`. Waiting for room doesn't count against trial time. BenchRunner records RTB's score on a 0–1 scale, retries void trials and leaves unresolved attempts unmeasured. A success can lose points for safety. Read `success` separately. Look in `runs/benchrunner/robot/rtb/trials/` for the records and use RTB's `autopsy`, `studio` or `video` on a trial folder.

## Run on several machines

```sh
benchrunner run dev.yaml --solver first --tag distributed --on here --on node-2:BenchRunner
```

Repeat `--on` for each worker. Use `here` to include this machine or `NAME:CHECKOUT` for an SSH destination and its checkout path, absolute or relative to the remote home directory. Omitting `here` lets a laptop coordinate a run on other machines.

- Install the same BenchRunner code in each checkout's `.venv` and ingest the selected data. Set up noninteractive SSH and make host-specific settings such as `RTB_REPO` available to a login shell. A machine with different code, data or missing prerequisites cannot join. Others can continue.
- BenchRunner sends files named in arguments, including suite and solver YAML, and can copy a missing solver image to a compatible host. Use `--pass-env NAME` for each credential to forward. Local login files stay local. For the Codex example above, sign in on each worker. A resource pool belongs to one machine and cannot be shared with `--on`.
- Each worker claims work as it starts a trial. `--workers` sets a ceiling per machine. A provider refusal can temporarily reduce admissions across the run. A failed trial can move to another worker, up to `--retries` additional attempts. `--patience` controls how many consecutive failures stop a worker.
- Records and trial files return to the coordinator as trials finish. Inspect `machines/` under the run for worker logs. Press Ctrl-C once to drain active work or twice to stop it. [Resume with the same tag](#recover-a-run).

## Set up upstream episode engines

These nine benchmarks use the upstream simulator for live actions. Install the families you plan to run on each worker host with Python 3.12 and uv. The command downloads pinned source archives, checks SHA-256, and builds separate virtual environments under `~/.cache/benchrunner/runtimes/episodes`. The largest archive is about 344 MiB for SRBench. No provider credentials are needed for setup.

```bash
python -m benchrunner.native setup tau2 social workbench alfworld sotopia clembench
benchrunner ingest tau2_airline --fetch
benchrunner verify tau2_airline --require-data --limit 2
```

| Setup argument | Benchmarks | Upstream execution |
| --- | --- | --- |
| `tau2` | `tau2_airline`, `tau2_retail`, `tau2_telecom` | The half-duplex orchestrator runs the user simulator, carrier and phone tools, and database replay. Each call starts with a fresh device profile. |
| `social` | `social_reasoning_calendar`, `social_reasoning_marketplace` | SRBench runs both agent loops, tool validation, delivery, and termination. The solver acts when the counterpart is waiting with no pending notification. |
| `workbench` | `workbench` | The published tools operate on fresh CSV-backed tables. BenchRunner parses the structured turns and enforces the time and iteration limits. |
| `alfworld` | `alfworld` | TextWorld 1.8.0 runs the game through Fast Downward and ALFWorld’s evaluation wrappers. |
| `sotopia` | `sotopia` | ParallelSotopiaEnv renders the two views, advances round-robin actions, and applies its rule-based termination evaluator. Profiles come from the ingested data. |
| `clembench` | `clembench_taboo` | The Taboo game master and clemcore players supply contexts, validate responses, and end the game using the pinned stopwords. |

Setup is separate from ingestion and offline grading. Keep the usual scorer extras and role bindings. Live engines run in a networkless Bubblewrap or Seatbelt sandbox. BenchRunner mediates participant model requests, retains the evidence for grading, and keeps solver observations separate from the private state. A missing runtime stops preflight. Repeat the setup command if the installed source tree changes.

Use a fresh run tag when changing engines. Comparisons require matching environment revisions, which include the upstream archive and direct dependency pins. The [runtime manifest](../src/benchrunner/_engines/sources.json) records those pins. Transitive dependencies resolve during setup. Run the corresponding replay tests after setup, for example `pytest tests/test_upstream_fidelity_tau2.py` with the three τ² datasets ingested.

## Select cases

- Start on `dev`. Reserve `heldout` and `vault` for frozen evaluation. Keep reference data and autopsies private.
- Select a name, `@suite`, task kind such as `@episode`, comma-separated list, or YAML/JSON suite. The default is 10 development cases per benchmark and one trial per case. Use `benchrunner cases NAME --split dev --limit 5 --format spec` for reusable IDs.
- Save with `benchrunner save suite.yaml SPEC --limit 10 --check-data`, or adapt one of the [example suites](../suites/README.md). To freeze the exact selection, [save explicit IDs](../README.md#build-a-custom-suite). For full schema details, see [SuiteConfig](../src/benchrunner/suite.py) and [selection guidance](../.agents/skills/bench-architect/SKILL.md).

```yaml
version: 1
name: custom-mix
split: dev
repeats: 2
providers:
  openai:
    protocol: openai
    api_key_env: OPENAI_API_KEY
  anthropic:
    protocol: anthropic
    api_key_env: ANTHROPIC_API_KEY
roles:
  judge:
    provider: openai
    model: gpt-6-luna
benchmarks:
  math500:
    limit: 20
    sample: stratified
    seed: 42
  humaneval:
    ids: [HumanEval/0, HumanEval/95]
    repeats: 3
  ifeval:
    limit: 10
    exclude_ids: [ifeval-1643]
  mt_bench:
    limit: 10
    roles:
      judge:
        provider: anthropic
        model: claude-sonnet-4-6
```

Some benchmarks copy a small reply limit from upstream for their judge, such as 16 tokens in `xstest`. Pick a judge that doesn't think by default, or it can spend the limit before it gives a verdict.

CLI overrides take precedence over slice fields, then suite defaults. A zero limit selects all eligible cases. A positive limit cannot accompany explicit IDs in a slice. A global limit never truncates explicit IDs. Repeats preserve the scenario seed and work across both in-process `run` and HTTP `serve` / `run-agent`.

## Verify a change

| Step | Command | Evidence to inspect |
| --- | --- | --- |
| Pin a new source | `benchrunner pin URL` | HTTPS URL, digest and size match the intended revision |
| Check catalog metadata | `benchrunner verify all --no-e2e --format json` | Inspect warnings even on exit 0. Static checks alone give no execution evidence. |
| Exercise ingested data | `benchrunner verify SPEC --require-data --limit 1 --format json` | Provenance, split hygiene, role guards, mini run, grading and comparison. Record skipped stages. |
| Check known behavior | `benchrunner check SPEC` | Known answers, empty responses and shortcuts where supported. A skip leaves coverage open. |
| Inspect diagnostics | `benchrunner diagnose SPEC --format json` | Leaks, duplicates, readiness, errors, missing grades and baseline floors |
| Run a dev case | `benchrunner run NAME --solver uninformed --split dev --limit 1 --tag smoke` | Use a compatible solver and necessary roles. For a reference policy use `--solver baseline:NAME`. Add `--no-baseline-cache` after a worker change. |
| Inspect an attempt | `benchrunner autopsy runs/benchrunner/smoke/NAME CASE_ID` | Public inputs, available actions, trace, output, stop reason, usage, grade and cleanup against an independent reference |

For adapter or grader changes, check wrong answers, shortcuts and interruption recovery as well. Record untested runtimes and upstream differences. See [adapter checks](../.agents/skills/add-benchmark/SKILL.md).

### Diagnose a web trial

[Trial.step](../src/benchrunner/episode.py) forwards the observation returned by the benchmark environment. The three web adapters share [BrowserSession](../src/benchrunner/envs/_browser.py). Replaying a grade checks the saved evidence. It cannot establish which page the solver saw when it chose an action.

Start with `benchrunner autopsy RUN_DIR CASE_ID`. Compare the observation before the action, the action itself and the next observation. If the trace lacks browser timings, reproduce the sequence on a local page with scripted actions.

| Symptom | Independent check |
| --- | --- |
| A form submit returns the old page | Delay the form response and record the request, document commit and first observation. Compare with a button that updates the page immediately. An unchanged URL alone proves little. |
| A named click succeeds on the wrong control or fires twice | Replace the button at the same position before clicking. Record which handler fired and how many times. Test a lost acknowledgement after delivery separately. |
| [VisualWebArena](../src/benchrunner/envs/visualwebarena.py) stops at a different step | Replay repeated fills of one field interleaved with clicks against the pinned upstream stop rule. Check element identity across observations before counting repetitions. |
| A grade looks inconsistent with the trace | For [WebArena Verified](../src/benchrunner/sets/webarena_verified.py), inspect the submitted response and network trace. For [Online-Mind2Web](../src/benchrunner/envs/online_mind2web.py), check which screenshots were captured for each action. Initial and final frames can mask a missing intermediate capture. |

Keep the original grade and report any uncertainty. A reproduced driver failure alone cannot tell you whether a particular attempt would have passed.

## Recover a run

Default output is `runs/benchrunner/TAG/NAME/`. Keep that directory and the complete dataset tree, including snapshot links. Keep keys, logs, raw exchanges and grades evaluator-side.

Use a fresh tag when environment behavior changes, including browser actions, observations or stop rules. The saved plan can still match after an implementation change. Regrading existing attempts cannot reconstruct a different sequence of actions.

| Signal | Inspect | Action |
| --- | --- | --- |
| Quiet CLI | Read stderr after 10 seconds without a completion. Check active benchmarks, pending work, worker limit and provider waits. | Distinguish long trials from a stalled process. For external agents inspect `agent_logs/`. |
| Interrupted or incomplete | [Plan](../src/benchrunner/plan.py) in `plan.json`, `run.json`, and [attempts](../src/benchrunner/runner.py) in `records.jsonl` or shard files | Repeat the command with the same tag. The writer repairs trailing partial data and skips settled case/repeat pairs. `records.jsonl` retains earlier retries, so counting lines overstates coverage. An interrupted provider call can incur duplicate spend. |
| Plan mismatch | Cases, split, repeats, solver arguments, budgets and role bindings | Resume with the original selection and options. A direct selection and a YAML suite can have different plan identities even with identical cases. Use a new tag for a changed plan or solver. |
| Missing grades or judge outage | [GradeBook](../src/benchrunner/grades.py), `grades.current`, `grades/<revision>.json` | Restore dependencies or role bindings and run `benchrunner score RUN_DIR`. Regrade both versions after grader changes. |
| Cleanup failure | `cleanup_status`, attempt root and owned processes or containers | Investigate and reclaim only the affected resources. Preserve the execution and grading evidence. |

Read the [status axes](../src/benchrunner/types.py) independently. Completed solver attempts are `answered`, `declined`, `invalid` or `unsupported`. A case the host cannot execute is `unplayable` when its benchmark declares a host capability check. It stays in the plan without a grade or retries. Use a new tag when host capabilities change. Harness truncation (`truncated`) and outages (`unanswered`) remain unmeasured and resumable. A benchmark-owned limit follows the scorer's contract. Grading reports `ok`, `none` or `error`. Cleanup reports `ok` or `failed`.

CLI exit 1 signals a failed operation or check. Exit 2 can mean bad arguments or incomplete execution. Inspect stderr and coverage even on exit 0 with `--allow-incomplete`.

## Compare

1. Run `benchrunner compare BASE/NAME CANDIDATE/NAME` for a single benchmark or `benchrunner compare BASE CANDIDATE` for portfolios (add `--diff` to inspect top regressions and rescues, or `--format json` for machine-readable output). Match case digests, repeats, and grading revisions. Use `benchrunner score RUN_DIR` to re-render or finish grading stored attempts.
2. Report paired coverage, wins/losses/ties, effect size, 95% interval, sign test, missing-data bounds and cost. Check disclosures and model substitutions. Keep independent groups distinct from repeats.
3. For portfolios, inspect overlap, added/removed tasks and regression warnings. BenchRunner maps each benchmark mean onto its skill scale, averages within areas, then weights areas equally. Keep the baseline floor distinct from the domain worst.
4. Report inconclusive or missing evidence directly. See [how the statistics are calculated](../.agents/skills/bench-architect/references/statistical_methods.md).
