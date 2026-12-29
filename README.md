# ![BenchRunner](assets/benchrunner.svg)

**Pick cases from different benchmarks, save them in one small YAML file and run them with a coding agent, a model or your own solver.** BenchRunner schedules trials on Linux and macOS, retries infrastructure failures and reports each benchmark's own scores. Some benchmarks need Docker, a separate simulator or a specific host.

[Try it offline](#try-it-offline) · [Example suites](suites/README.md) · [Browse 108 benchmarks and 15 suites](.agents/skills/bench-architect/references/catalog.md) · [Connect a solver](docs/integration.md) · [Run and debug](docs/operations.md)

## Try it offline

With Python 3.12+ and [uv](https://docs.astral.sh/uv/), run two strategies on the same 30 cases. After installation this example needs no network, Docker or model credentials.

```sh
git clone https://github.com/DanMcInerney/BenchRunner.git
cd BenchRunner
uv sync --locked --no-dev
. .venv/bin/activate
benchrunner ingest planted
benchrunner info planted
benchrunner save demo.yaml planted --limit 30 --check-data
benchrunner run demo.yaml --solver uninformed --tag before
benchrunner run demo.yaml --solver first --tag after
benchrunner compare runs/benchrunner/before/planted runs/benchrunner/after/planted --diff
```

![Changes on 30 paired cases. First choice wins 18 and loses 12. The mean change is −2.22 percentage points with a 95% interval from −11.11 to +6.67.](assets/comparison.svg)

Each bar is one case. Mint bars show where picking first helped, and orange bars show where it hurt. Accuracy fell from **27.78% to 25.56%**, but the interval on the right crosses zero. These cases leave the winner in doubt.

## Build a custom suite

Fetch three question banks, then save a selection of 30 development cases from each. The YAML describes the selection. Someone else can run `benchrunner ingest dev.yaml --fetch` to get the data.

```sh
benchrunner ingest ethics,musr,supergpqa --fetch
benchrunner save dev.yaml ethics,musr,supergpqa --limit 30 --check-data
benchrunner run dev.yaml --solver first --tag guess
```

To save **exact cases**, use the IDs from `cases`. This file names four cases and runs each twice.

```sh
ethics=$(benchrunner cases ethics --limit 2 --format spec)
musr=$(benchrunner cases musr --limit 2 --format spec)
benchrunner save paired.yaml "$ethics,$musr" --repeats 2 --check-data
benchrunner run paired.yaml --solver first --tag sample
```

Edit [the YAML](docs/operations.md#select-cases) to change sampling, exclusions, repeats, judges or simulated participants. [Six examples](suites/README.md) cover coding, math, dialogue and other tasks. Each ingestion writes `RELIABILITY.md` and `reliability.json`. Check `benchrunner info NAME` for upstream scoring details, departures and prerequisites.

## Choose a solver

| Solver | How to connect it |
| --- | --- |
| Coding agent | [Launch a command](docs/integration.md#external-agents) with `run-agent`, or connect it to `serve`. Use the workspace API for tasks that require file edits. |
| Model | Run `benchrunner run dev.yaml --solver llm:gpt-6-luna --tag luna` with `OPENAI_API_KEY` set. See [model options](docs/integration.md#built-in-universal-llm-solver) for other providers. |
| Python | [Import a solver or factory](docs/integration.md#custom-python-solver) with `--solver module:attribute`. |
| RoboTaskBench | Browse the bundled cases offline. Live trials need a [compatible RTB checkout and solver image](docs/operations.md#run-robotaskbench). |

Use `benchrunner compare runs/benchrunner/guess runs/benchrunner/luna --diff` to see paired changes. The portfolio summary averages benchmark skill within each area, then gives each area equal weight. It leaves the original scores intact. You can also [add a benchmark](docs/integration.md#add-a-benchmark).

## Watch the scheduler

[![Twelve simulated trials on one worker and four workers. The same colors finish in 1.82 seconds and 0.53 seconds respectively.](assets/parallelism.gif)](assets/parallelism.mp4)

Each color follows one trial. When a worker finishes, it takes the next waiting trial while longer ones keep running. This [nine-second replay](assets/parallelism.mp4) shows measured start and finish times for 12 simulated waits at quarter speed. Real workloads vary.

By default, BenchRunner [adjusts parallelism](docs/integration.md#parallelism) adaptively across benchmarks, process-isolated simulators (`SimPool`), and per-provider rate limits (OpenAI, Anthropic, Gemini) on both Linux and macOS. Set `--workers 4` for a ceiling of four trials per machine, or [share the run across machines](docs/operations.md#run-on-several-machines) with `--on`.

**Interrupted?** Rerun the same command with the same tag. BenchRunner checks the saved plan, keeps completed trials and retries unfinished work. Use a new tag when switching from a direct selection to a saved YAML suite. Outages, harness truncations, and grading errors stay visible as missing evidence — never coerced to `0.0`. [Inspect or recover a run](docs/operations.md#recover-a-run).

---

[Example suites](suites/README.md) · [Suite selection guide](.agents/skills/bench-architect/SKILL.md) · [Scoring and statistics](.agents/skills/bench-architect/references/statistical_methods.md) · [MIT license](LICENSE)
