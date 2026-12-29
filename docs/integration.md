# Integration contracts

## Connect a solver

Choose the interface by what your solver needs to do. A [coding agent](#external-agents) can work over HTTP, including on a prepared repository. A [Python solver](#custom-python-solver) runs in the evaluator process. For [RoboTaskBench](operations.md#run-robotaskbench), the action selects an image and RTB runs the solver for the entire trial.

### Built-in universal LLM solver

Use `llm:<model>` for multiple-choice, generation and interactive tasks that a model can answer in messages. File edits require a workspace solver. Install the scorer dependencies and ingest the suite once. Each run below uses the corresponding provider key.

```sh
uv sync --locked --no-dev --extra scorers
. .venv/bin/activate
benchrunner ingest suites/dev_coding_math.yaml --fetch
benchrunner run suites/dev_coding_math.yaml --solver llm:gpt-6-luna --tag luna
benchrunner run suites/dev_coding_math.yaml --solver llm:claude-sonnet-5-6 --tag sonnet
benchrunner run suites/dev_coding_math.yaml --solver llm:gemini-3.8-flash --tag gemini
```

The [client](../src/benchrunner/roles.py) infers the protocol from the model name or endpoint and reads `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` (also `GOOGLE_API_KEY`). A signed-in Claude CLI can supply text and image completions with `--solver llm:claude-code:sonnet:medium`. BenchRunner disables the CLI's tools for these calls.

The model ID supplies `focal_model` for the judge independence check. Repeat `--solver-arg KEY=VALUE` to set `provider`, `base_url`, `api_key_env`, `temperature`, `max_tokens`, `top_p`, `reasoning_effort`, `timeout`, `retries`, `system_prompt` or `name`. The CLI rejects raw `api_key=` values. For a custom endpoint, specify its own key variable and check the destination before sending credentials.

What BenchRunner sends depends on the model:

- **API:** OpenAI's reasoning models (o1, o3, o4, GPT-5 and GPT-6) use the Responses API when called at `api.openai.com`. Every other OpenAI-compatible model and service uses Chat Completions. To choose yourself, give the full address, such as `base_url=https://gateway.example/v1/responses`.
- **Temperature:** `temperature=0` where the model allows it. BenchRunner leaves out `temperature` and `top_p` for OpenAI's reasoning models and for Claude 4.7 and later, which reject them, even if you set them. With `reasoning_effort=none`, the Responses client includes both when supplied.
- **Effort:** `reasoning_effort=...` sets OpenAI's reasoning effort, Claude's effort or Gemini's thinking level. The levels differ by model, and the provider rejects one it doesn't know.
- **Reply limit:** Claude needs one, so BenchRunner sends 4,096 tokens, or 32,000 from Claude 5 on, because those models think inside the same limit. Other models use their own default. Set `max_tokens=...` to change it. A reply cut off at the limit is graded as it stands.
- **Timeout:** 10 minutes per request, because a reply arrives only after all the thinking. Change it with `timeout=...`, in seconds.

In multi-step benchmarks, the clients preserve provider-specific reasoning and tool-call state across turns.

### Custom Python solver

Use a trusted Python object or factory with `--solver module:attribute`. The evaluator imports it in-process. Factories receive string keywords from repeated `--solver-arg KEY=VALUE` options. Use a stable name, preserve requested and observed model IDs and return a [SolveResult](../src/benchrunner/types.py) with usage. Keep shared clients thread-safe.

BenchRunner selects cases and owns workers, simulator capacity, retries, timeouts, persistence and grading.
Keep solver state local to one trial. A solver can provide `focal_model` for the judge independence check and
`configuration_for(benchmark, kind)` for mixed suites. Return a public mapping of strings, for example a
profile name, pack digest and model ID. Return an empty mapping for the default behavior. Raise an error for
a missing required binding. The plan records each selected binding and includes it in that benchmark's
coordinate identity. Keep credentials and host-specific connection details out of this mapping.

Implement the methods in the [Solver protocol](../src/benchrunner/types.py) for the kinds you support.
BenchRunner passes `mission` and `benchmark` by keyword for every kind. For simple callbacks,
`FunctionSolver` handles the protocol. Register an episode environment with a zero-argument
`make_env` factory. Read `current_trial_context()` inside the factory if it needs a data directory,
resource lease or repeat number. The same context is available during construction in the runner,
server and simulator workers.

Use `Selection.cases()` when inspecting an executable suite. It applies IDs, exclusions, filters,
sampling, grouping and limits before sharding. A supplied resource pool must cover every selected
resource key. Without a pool, benchmarks can still use their local configuration. Timing out a
worker requests cancellation. A leased replica stays occupied until the worker exits the trial,
then abnormal exits and failed cleanup require reset before reuse.

Save as `adapter.py` to exercise the closed-question contract offline.

```python
from benchrunner import FunctionSolver, SolveResult


def choose_last(case, data_root):
    rows = []
    for question in case.payload["questions"]:
        rows.append([0.0] * (len(question["options"]) - 1) + [1.0])
    return SolveResult(output={"probs": rows, "declined": []})


solver = FunctionSolver(name="last", closed_fn=choose_last)
```

```sh
benchrunner ingest planted
PYTHONPATH="$PWD" benchrunner run planted --solver adapter:solver --limit 30 --tag last
benchrunner score runs/benchrunner/last/planted
```

| FunctionSolver callback | Contract |
| --- | --- |
| `closed_fn(case, data_root)` | Return `probs` (one probability vector per question in option order), or discrete `choices` / `choice` / `text` (coerced to one-hot vectors). Check widths, finite values and normalization. |
| `generate_fn(case, data_root)` | Return the output type the adapter grades, typically text, code or SQL. |
| `episode_fn(case, env, mission, question, max_ticks)` | Reset once with `case.payload["seed"]`. While actions remain, choose from `menu`, `tools` or free text when `open_action` is true. One step is one tool call, unless `tool_results` is set: then one step is a whole model turn, `{"content": ..., "tool_calls": [{"name", "arguments"}, ...]}`, and `tool_results` holds each call's result. Stop on `outcome.done`, no actions or the tick cap. The runner owns rewards and traces. |
| `workspace_fn(case, workspace, mission, scratch)` | Work within the assigned root. Leave changes in the workspace. BenchRunner captures artifacts and runs the verifier. |

Only implement supported callbacks. Preserve partial usage on retries. Report refusal with `Declined`, invalid output with `InvalidOutput`, transient failures with `Unavailable` and harness limits with `Truncated`. Keep benchmark-owned limits and inner harness exceptions explicit. See [attempt handling](../src/benchrunner/runner.py).

## External agents

A command launched with `run-agent` must speak BenchRunner's HTTP protocol. A wrapper can call your coding agent on the workspace returned by `prepare_workspace` and submit the session once the agent exits. The agent needs access to that path. Its temporary working directory is separate from the repository it edits.

For an offline check, save this client as `agent.py`. It always selects the first option on the `planted` fixture.

```python
import sys
from benchrunner.client import BenchClient

with BenchClient(sys.argv[1]) as client:
    for trial in client.trials():
        if trial["status"] != "pending":
            continue
        case_id = trial["id"]
        questions = client.get_trial(case_id)["payload"]["questions"]
        client.submit_closed(case_id, choices=[0] * len(questions), repeat=trial.get("repeat", 0))
```

```sh
benchrunner ingest planted
benchrunner run-agent planted --cmd "'$PWD/.venv/bin/python' '$PWD/agent.py' {url}" --limit 3 --repeats 2 --tag agent-demo
```

Use absolute paths because the launcher changes directories. `--timeout` applies to the entire command for one benchmark (900 seconds by default).

- `benchrunner serve SPEC` prints a benchmark URL map. Use [BenchClient](../src/benchrunner/client.py) with the individual benchmark URL. HTTP supports `repeats >= 1` (zero-based `repeat`, omitted from the trial list for a single repeat) and requires a single shard. Keep unauthenticated servers on loopback (`127.0.0.1`), or pass `--auth-token` for bearer-authenticated remote access (non-loopback binds refuse to start without a token).
- `benchrunner run-agent SPEC --cmd 'my-agent --url {url} --benchmark {benchmark}' --tag external` launches one process per benchmark. Available substitutions are `{url}`, `{benchmark}`, `{workspace}` and `{mission}`. Working directory and home are temporary. Logs stay under `agent_logs/`. Pass only approved credentials with `--pass-env VAR`.
- Run untrusted code under an independently restricted account or container. Limit mounts and network access. Never expose keys, traces, hidden tests or the evaluator's data directory. See the [isolation contract](../.agents/skills/bench-architect/references/sandbox_isolation.md).

| Stage | Client action | Check |
| --- | --- | --- |
| Discover | `info()`, `samples()`, `trials()` | Use disjoint samples for replay. Respect `max_parallel` when positive. Avoid replaying scored submissions. |
| Closed or generated | `get_trial(id)` then `submit_closed` or `submit_generate` | Send public output and telemetry together. |
| Episode | `env = client.open_episode(id)`, `env.reset()`, `env.step(choice)` while `not env.done`, then `env.finish(...)` | Read `repeat` from the trial row and pass it to `open_episode`. A reset may already be terminal. The server releases the simulator at termination and accepts usage afterward. |
| Workspace | `prepare_workspace(id)` then `submit_workspace(id, session_id, ...)` | Pass `repeat` to both calls. Edit the returned `workspace` and submit its `session_id`. The server captures the changes before cleanup. |
| Recovery | Inspect HTTP status and `trials()` before resubmitting | Correct invalid telemetry on 400. On 409 check existing state. After shutdown use a fresh server for [resume](operations.md#recover-a-run). |

The [server](../src/benchrunner/server.py) owns writer leases for its lifetime. Use `with BenchServer(selections) as server`. Shutdown finalizes terminal episodes, records interrupted episodes as unanswered and cleans up open workspaces.

## Parallelism

| Scope | Owner | Behavior |
| --- | --- | --- |
| Trials | [TrialWindow](../src/benchrunner/parallelism.py) | `run --workers auto` or Python `workers=None` shares a window across benchmarks. Initial admission uses demand, CPU and available memory. Healthy completions allow growth. Pressure reduces new admissions while active work drains. A positive integer fixes the ceiling. |
| Machines | [fleet](../src/benchrunner/fleet.py) | `run --on here --on NAME:CHECKOUT` has [several machines](operations.md#run-on-several-machines) run one selection. Each claims a trial as it starts it. |
| Solver's own calls | [TrialLimit](../src/benchrunner/parallelism.py) | An environment that learns of a provider's refusal, as RTB does, tells `trial_scope.refused()`. Fewer trials then start, on all machines together, until they end unrefused. |
| Benchmark | [run_portfolio](../src/benchrunner/benchmark.py) | Interleave expensive work and backfill from eligible tasks. Honor positive `max_parallel` caps. Serial runtimes take a host lease. Provider waits can defer new work for one benchmark while others run. |
| Simulators | [SimPool](../src/benchrunner/pool.py) | `--sim-workers -1` selects automatically, `0` runs in process, positive values bound the pool. Worker groups share capacity. Idle workers retire as demand falls. |
| Requests | [ProviderLimit](../src/benchrunner/limits.py) | Reuse one model client per quota. The built-in client gates each attempt per requested model, paces from remaining/reset headers, honors Retry-After and reduces concurrency after transport failures or 408/429/503. |
| External processes | [run-agent](../src/benchrunner/cli.py) | `--workers` counts commands. HTTP clients manage their own internal fan-out. Independent processes do not share the in-memory request limiter. |

For custom HTTP calls, share `limit = benchrunner.ProviderLimit()` per quota and call `limit.send(lambda: client.post(url, json=body))` per attempt. For an SDK or subprocess, use `with limit.attempt(timeout=...) as throttled` and call `throttled(delay_seconds)` whenever the upstream reports a rate limit. A recovered request retains its result.

Inspect stderr for window changes and heartbeats. Python callers can observe `on_workers(count, reason)` and `run_portfolio(on_heartbeat=...)`. Changing worker counts preserves run identity.

## Model roles

Use `benchrunner info NAME` to find the roles a benchmark needs. For example, `mt_bench` needs a judge. `tau2_retail` needs both a judge and a simulated user. A solver and a judge must use different models by default.

```sh
benchrunner ingest mt_bench --fetch
benchrunner run mt_bench --solver llm:gpt-6-luna --judge claude-sonnet-5-6 --limit 1 --tag judged
```

- `--judge MODEL` is shorthand for `--role judge=MODEL`. Repeat `--role ROLE=MODEL` for other participants. Set `--focal-model MODEL` for an agent that doesn't identify its model. Reports disclose departures from official judge choices.
- In a [suite](operations.md#select-cases), define `providers` and `roles` once, then override roles per benchmark. CLI bindings take priority. CLI role endpoints use `--role-base-url` and `--role-api-key-env`.
- A custom endpoint in YAML requires `--trust-suite`. A nonstandard credential variable needs `--allow-role-env VAR` or `--trust-suite`. Check the file before granting either. A `module` entry imports Python code.
- Python integrations use [using_role_clients](../src/benchrunner/roles.py) and `make_model_client()`. Simulator workers and container verifiers send requests through the coordinator's [LoopbackProxy](../src/benchrunner/proxy.py). Only the coordinator needs the provider keys.
- Inspect substitutions and scoring errors. [Retry grading](operations.md#recover-a-run) with `benchrunner score RUN_DIR` and the original judge bindings. A missing grade stays unmeasured.

## Add a benchmark

- Choose [mc_benchmark, qa_benchmark or dialogue_benchmark](../src/benchrunner/declarative.py) for multiple choice, generation or a multi-turn participant. Use [workspace.benchmark](../src/benchrunner/workspace.py) for file changes.
- Export a trusted `Benchmark` instance. Set `module: my_eval:BENCHMARK` on its YAML slice or register a `benchrunner.benchmarks` entry point. Match the object's name to the suite key.
- Pin provenance, preserve metric direction and bounds, and keep private answers and metadata separate from solver inputs. Run the [verification steps](operations.md#verify-a-change). For catalog changes follow [add-benchmark](../.agents/skills/add-benchmark/SKILL.md).
