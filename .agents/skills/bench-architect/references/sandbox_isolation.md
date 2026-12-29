# Solver & Workspace Isolation Contract

Evaluator owns: run directory (`runs/benchrunner/<tag>/`), `plan.json`, `run.json`, `records.jsonl`, `grades/`, `key.jsonl`, `aux.jsonl`, calibration anchors, and `heldout`/`vault` splits.
Expose only public inputs, the workspace needed by the task and authorized tools. A trusted in-process solver has evaluator privileges. A temporary working directory alone provides no filesystem isolation.

## Trust boundaries

| Execution mode | Boundary & granted access |
| --- | --- |
| Trusted Python (`--solver module:factory`) | Runs in-process with evaluator privileges. Code-review before running. |
| Trusted external launcher (`benchrunner run-agent`) | Runs host binary under `worker_env()` with `cwd`/`HOME`/`{workspace}` isolated in an ephemeral `TemporaryDirectory(prefix="benchrunner-agent-")` outside evaluator-owned `sel.out` (logs stored in `sel.out/agent_logs`). Supports `repeats >= 1` over HTTP. Validates `--pass-env VAR` up front; grant only solver-owned credentials and keep secrets out of CLI flags/logs. |
| [RTB solver](../../../../docs/operations.md#run-robotaskbench) | RTB launches a container for each robot. Keep secrets out of `env` and name approved variables in `secrets`. On a fleet, `--pass-env` forwards named values to workers. The RTB solver file determines what reaches each box. |
| Untrusted solver | Run under a separate OS user or container with minimal mounts. Expose only the assigned loopback/task endpoint and authorized tools. Deny evaluator dir, `$HOME`, Docker socket, and unrestricted egress. |
| `SimPool` workers & auxiliary LLM roles | Spawned in-venv and external-venv workers run under `worker_env()` with zero host API keys. Auxiliary LLM requests (`judge`, `counterparty`, `user_sim`) route via `ProxyModelClient` (`X-BenchRunner-Role`) to the coordinator's [LoopbackProxy](../../../../src/benchrunner/proxy.py), which holds the real `OpenAICompatibleClient` credentials and scrubs secrets from errors. |
| Submitted Python / git patches (`humaneval`, `humaneval_plus`, `mbpp_plus`, `bigcodebench`, `ds1000`, `swebench_*`, `aider_polyglot`) | Local verification requires Linux Bubblewrap (`bwrap`) with unprivileged user namespaces (isolated FS + network disabled + `RLIMIT_AS`) or macOS Seatbelt (`sandbox-exec`: network disabled, writes confined to `ExecutionRoot`, host credential dirs and BenchRunner data root denied for read; note macOS lacks Linux `RLIMIT_AS` enforcement). Workspaces also support `container_image=...` (`run_in_container`, `container_labels`, `sweep_containers`). |

### Core primitives ([sandbox.py](../../../../src/benchrunner/sandbox.py))

- `ExecutionRoot`: uniquely nonced `0o700` `workspace/`, `home/`, `scratch/` with `safe_path()` containment.
- `clean_env` / `worker_env`: deny-by-default subprocess env scrubbing ambient host secrets (`scrub_secrets` redacts values from logs and exceptions).
- `run_managed`: process-group (`start_new_session=True`) execution with file-backed output, hard + idle timeouts, and verified tree-kill (`CleanupStatus`).
- `HostLease`: cross-process `flock` for shards, plans, grades, baseline caches, and `max_parallel=1` runtimes (`scienceworld`).

Note: `ExecutionRoot`, `clean_env`, and `run_managed` alone do NOT restrict host filesystem reads or networking, and loopback `127.0.0.1` provides no auth. For untrusted model access or isolated subprocess drivers, route through a filtered relay or `LoopbackProxy` ([proxy.py](../../../../src/benchrunner/proxy.py)).

## Sealed git workspace procedure

1. Clone an independent working copy from a local bare mirror under `<data_root>` into `ExecutionRoot.workspace`.
2. Call `seal_git_repo(workspace, base_commit)` to strip forward fix commits, tags, remotes, and reflogs; verify no future solution hints remain.
3. Freeze `base_commit` before solver execution; extract unified diff against `base_commit` even if the solver creates local commits.
4. Reap only the attempt's own processes/containers (`sweep_containers` via exact labels) and record `CleanupStatus`.
5. Keep hidden tests (`test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`) evaluator-side until grading. Code-execution benchmarks (`humaneval`, `humaneval_plus`, `mbpp_plus`, `bigcodebench`, `ds1000`) run inside an isolated bwrap controller; SWE/workspace benchmarks (`swebench_lite`, `swebench_verified`, `swebench_multilingual`, `aider_polyglot`) run tests in the patched repo interpreter — use containers or independently verify hostile submissions before trusting scores.

## Verification before full runs

Before running untrusted solvers or large suites on a host:
- Verify the sandbox blocks reads of `key.jsonl`, `aux.jsonl`, `heldout`/`vault` splits, and sensitive host credential paths (`~/.ssh`, `~/.aws`, etc.) and strips ambient secret env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).
- Smoke-test the real binary on 1 public `dev` case: inspect observation, artifact, grade, usage, failure/interruption resume, cleanup status, and zero access to private paths.
