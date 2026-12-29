"""Standalone CLI for BenchRunner: ingest, check, run, serve, score, compare, and autopsy."""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import hashlib
import importlib
import json
import math
import os
import platform
import re
import shlex
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import httpx
import typer

from . import audit, benchmark, conformance, dataset, engine, evaluate, fleet, llm_solver, pool, reliability, roles, runner, score
from .parallelism import auto_max_trials, available_cpus
from .sandbox import run_managed, worker_env
from .server import BenchServer
from .sets import BENCHMARKS, SUITES, source_mode
from .suite import SuiteConfig, load_benchmark_object, suite_file_path
from .types import MODEL_TIMEOUT_S, Misconfigured, ModelClient, Solver, TaskKind

REASONS = 5  # why trials went unmeasured, said at the end
IMPOSTORS = ("uninformed", "first", "longest", "shortest", "alike")

app = typer.Typer(no_args_is_help=True, help="Run, grade and compare solvers on matched benchmark cases.")

DATA = typer.Option(None, "--data", help="Benchmark data root (default: $BENCHRUNNER_DATA_DIR or ~/.cache/benchrunner/benchmarks).")


def _data_root(data: Path | None) -> Path:
    return (data or dataset.default_data_dir()).expanduser()


def _benchmark(name: str, *, module: str | None = None) -> benchmark.Benchmark:
    if module:
        try:
            return load_benchmark_object(module, expected_name=name)
        except (ImportError, AttributeError, ValueError) as exc:
            raise typer.BadParameter(f"cannot load benchmark module {module!r}: {exc} (ensure it is importable / on PYTHONPATH)") from None
    if name not in BENCHMARKS:
        raise typer.BadParameter(f"unknown benchmark {name!r}; known: {sorted(BENCHMARKS)}")
    return BENCHMARKS[name]


def _solver_kwargs(raw_args: list[str]) -> dict[str, str]:
    kwargs = {}
    for item in raw_args:
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise typer.BadParameter("--solver-arg expects key=value")
        if key in kwargs:
            raise typer.BadParameter(f"duplicate --solver-arg key {key!r}")
        kwargs[key] = value.strip()
    return kwargs


def _said_by(value: str) -> str:
    """A solver argument, by its contents where it names a file: another machine of the run has that file elsewhere."""
    file = Path(value).expanduser()
    return hashlib.sha256(file.read_bytes()).hexdigest() if value and file.is_file() else value


def _passed_env(names: Sequence[str]) -> dict[str, str]:
    if missing := [name for name in dict.fromkeys(names) if name not in os.environ]:
        raise typer.BadParameter(f"--pass-env variable(s) not set in environment: {', '.join(missing)}")
    return {name: os.environ[name] for name in names}


def _load_solver(spec: str, args: Mapping[str, str]) -> tuple[Solver | None, str]:
    """Resolve `--solver` into `(Solver | None, baseline_name)`."""
    if spec.startswith("baseline:"):
        return None, spec.split(":", 1)[1]
    if spec in IMPOSTORS:
        return benchmark.impostor_solver(spec), ""
    kwargs = dict(args)
    if spec.startswith("llm:"):
        model_id = spec.split(":", 1)[1].strip()
        if not model_id:
            raise typer.BadParameter("--solver llm:<model> requires a non-empty model identifier")
        if "api_key" in kwargs:
            raise typer.BadParameter(
                "passing raw api_key= via --solver-arg exposes secrets in process lists; use api_key_env=ENV_VAR instead"
            )
        if "provider" in kwargs and "protocol" in kwargs:
            raise typer.BadParameter("specify either provider= or protocol= in --solver-arg, not both")
        proto = str(kwargs.pop("provider", kwargs.pop("protocol", "auto")))
        base_url = str(kwargs.pop("base_url", ""))
        api_key_env = str(kwargs.pop("api_key_env", ""))
        timeout = float(kwargs.pop("timeout", MODEL_TIMEOUT_S))
        retries = int(kwargs.pop("retries", 2))
        name = str(kwargs.pop("name", model_id))
        temperature = float(kwargs.pop("temperature", 0.0))
        max_tokens = int(kwargs.pop("max_tokens")) if "max_tokens" in kwargs else None
        top_p = float(kwargs.pop("top_p")) if "top_p" in kwargs else None
        reasoning_effort = str(kwargs.pop("reasoning_effort")) if "reasoning_effort" in kwargs else None
        system_prompt = str(kwargs.pop("system_prompt", ""))
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise typer.BadParameter(f"unknown --solver-arg key(s) for llm: solver: {unknown}")
        client = roles.make_model_client(
            model_id,
            protocol=proto,
            base_url=base_url,
            api_key_env=api_key_env,
            timeout=timeout,
            retries=retries,
            allow_default_key_on_custom_url=True,
        )
        solver = llm_solver.LLMSolver(
            client,
            name=name,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            system_prompt=system_prompt,
        )
        return solver, ""
    if ":" not in spec:
        raise typer.BadParameter(
            f"--solver must be one of {IMPOSTORS}, 'llm:<model>', 'baseline:<name>', or 'module.path:factory', got {spec!r}"
        )
    mod_name, attr = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    factory = getattr(mod, attr)
    try:
        return factory(**kwargs) if callable(factory) else factory, ""
    except Misconfigured as exc:
        raise typer.BadParameter(str(exc)) from None


def _parse_split(raw: str | None) -> str | None:
    if raw is None:
        return "dev"
    val = raw.strip().lower()
    if val == "all":
        return None
    if val not in dataset.SPLITS:
        raise typer.BadParameter(f"--split must be 'dev', 'heldout', 'vault', or 'all', got {raw!r}")
    return val


def _resolve_cli_specs(specs: str) -> list[benchmark.Selection]:
    try:
        return benchmark.resolve_specs(specs, BENCHMARKS, SUITES)
    except (KeyError, ValueError, FileNotFoundError, TypeError, ImportError, AttributeError) as exc:
        raise typer.BadParameter(str(exc)) from None


def _parse_role_bindings(raw_roles: Sequence[str], *, judge: str = "") -> dict[str, str]:
    bindings: dict[str, str] = {}
    for item in raw_roles:
        if "=" not in item:
            raise typer.BadParameter(f"--role expects role=model, got {item!r}")
        role_name, model_id = (part.strip() for part in item.split("=", 1))
        if not role_name or not model_id:
            raise typer.BadParameter(f"--role expects non-empty role=model, got {item!r}")
        if role_name in bindings:
            raise typer.BadParameter(f"duplicate --role binding for {role_name!r}")
        bindings[role_name] = model_id
    if judge_model := judge.strip():
        if "judge" in bindings and bindings["judge"] != judge_model:
            raise typer.BadParameter(f"conflicting judge bindings: --judge {judge_model!r} vs --role judge={bindings['judge']!r}")
        bindings["judge"] = judge_model
    return bindings


def _portfolio_selections(run_dir: Path, root: Path) -> list[benchmark.Selection]:
    found = []
    for hpath in sorted(run_dir.glob(f"*/{benchmark.HEADER}")):
        header = json.loads(hpath.read_text(encoding="utf-8"))
        chosen = _benchmark(header["benchmark"], module=header.get("module"))
        found.append(benchmark.Selection.from_header(chosen, root / chosen.name, hpath.parent, header))
    return found


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-") or "suite"


def _render_agent_cmd(template: str, values: Mapping[str, str]) -> list[str]:
    """Substitute `{url}`, `{benchmark}`, `{workspace}`, `{mission}` safely without choking on literal `{}`."""
    argv: list[str] = []
    for tok in shlex.split(template):
        rendered = tok
        for key, val in values.items():
            rendered = rendered.replace("{" + key + "}", val)
        argv.append(rendered)
    return argv


@contextlib.contextmanager
def _open_role_clients(
    selections: Sequence[benchmark.Selection],
    role_bindings: Mapping[str, str],
    *,
    base_url: str = "",
    api_key_env: str | None = None,
    suite_cfg: SuiteConfig | None = None,
    trust_suite: bool = False,
    allow_role_env: Sequence[str] = (),
) -> Iterator[tuple[dict[str, ModelClient] | None, list[benchmark.Selection]]]:
    """Delegate role client opening cleanly to `SuiteConfig.open_role_clients` or `roles.open_role_clients`."""
    if suite_cfg is not None:
        with suite_cfg.open_role_clients(
            selections,
            cli_role_bindings=role_bindings,
            cli_base_url=base_url,
            cli_api_key_env=api_key_env,
            trust_suite_endpoints=trust_suite,
            allowed_key_envs=allow_role_env,
        ) as (clients, updated_sels):
            yield clients, updated_sels
        return

    needed_roles = {role.name for sel in selections for role in sel.benchmark.roles}
    if not needed_roles or not role_bindings:
        yield None, list(selections)
        return

    explicit_env = ""
    if api_key_env is not None:
        explicit_env = api_key_env.strip()
        if not explicit_env:
            raise typer.BadParameter("--role-api-key-env must be a non-empty environment variable name")
        if explicit_env not in os.environ or not os.environ[explicit_env].strip():
            raise typer.BadParameter(f"--role-api-key-env variable {explicit_env!r} is not set in environment")

    with roles.open_role_clients(
        role_bindings,
        needed_roles=needed_roles,
        base_url=base_url,
        api_key_env=explicit_env,
        allow_default_key_on_custom_url=True,
    ) as clients:
        yield (clients or None), list(selections)


def _open_http_server(
    selections: Sequence[benchmark.Selection],
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    sim_workers: int | None = None,
    role_clients: Mapping[str, ModelClient] | None = None,
    resource_pool: Any = None,
    auth_token: str = "",
) -> BenchServer:
    try:
        kwargs: dict[str, Any] = {"host": host, "port": port, "sim_workers": sim_workers}
        if role_clients is not None:
            kwargs["role_clients"] = role_clients
        if resource_pool is not None:
            kwargs["resource_pool"] = resource_pool
        if auth_token:
            kwargs["auth_token"] = auth_token
        return BenchServer(selections, **kwargs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    except (runner.Stopped, Misconfigured) as exc:
        prefix = "stopped" if isinstance(exc, runner.Stopped) else "error"
        typer.echo(f"{prefix}: {exc}", err=True)
        raise typer.Exit(1) from None


def _resolve_cli_resource_pool(
    specs: str, suite_cfg: SuiteConfig | None, resource_pool: str
) -> tuple[Any, bool]:
    from .engine import resolve_resource_pool

    override = resource_pool.strip() or None
    if suite_cfg is not None:
        spath = suite_file_path(specs)
        return suite_cfg.load_resource_pool(base_dir=spath.parent if spath is not None else None, override=override)
    return resolve_resource_pool(override)


def _load_suite_if_file(specs: str) -> SuiteConfig | None:
    spath = suite_file_path(specs)
    if spath is None:
        return None
    try:
        return SuiteConfig.load(spath)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None


def _build_selections(
    specs: str,
    root: Path,
    out_dir: Path,
    run_tag: str,
    *,
    split: str | None,
    limit: int | None,
    repeats: int | None,
    baseline_name: str = "",
    solver_name: str = "",
    focal_model: str = "",
    role_bindings: Mapping[str, str] | None = None,
    allow_self_judging: bool | None = None,
    suite_cfg: SuiteConfig | None = None,
) -> list[benchmark.Selection]:
    if split is not None:
        _parse_split(split)
    if suite_cfg is not None:
        try:
            return suite_cfg.to_selections(
                root,
                out_dir / run_tag,
                registry=BENCHMARKS,
                split=split,  # type: ignore[arg-type]
                limit=limit,
                repeats=repeats,
                baseline=baseline_name,
                solver_name=solver_name,
                focal_model=focal_model,
                role_bindings=role_bindings,
                allow_self_judging=allow_self_judging,
            )
        except (KeyError, ValueError, FileNotFoundError, TypeError, ImportError, AttributeError) as exc:
            raise typer.BadParameter(str(exc)) from None
    resolved = _resolve_cli_specs(specs)
    try:
        return benchmark.bind_selections(
            resolved,
            root,
            out_dir / run_tag,
            split=split,
            limit=limit,
            repeats=repeats,
            baseline=baseline_name,
            solver_name=solver_name,
            focal_model=focal_model,
            role_bindings=role_bindings,
            allow_self_judging=bool(allow_self_judging),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_sanitize(dataclasses.asdict(obj))
    if hasattr(obj, "model_dump"):
        return _json_sanitize(obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _safe_json_dumps(obj: Any) -> str:
    return json.dumps(_json_sanitize(obj), indent=2, allow_nan=False)


def _rows_to_json(rows: Sequence[score.PortfolioRow]) -> dict[str, Any]:
    summary = score.portfolio_summary(rows)
    return {
        "summary": summary,
        "benchmarks": [
            {
                "benchmark": r.benchmark,
                "area": r.area,
                "metric": r.metric,
                "weight": r.weight,
                "mean": r.scored.metrics[r.metric].mean if r.metric in r.scored.metrics else None,
                "ci_low": r.scored.metrics[r.metric].low if r.metric in r.scored.metrics else None,
                "ci_high": r.scored.metrics[r.metric].high if r.metric in r.scored.metrics else None,
                "n": r.scored.metrics[r.metric].n if r.metric in r.scored.metrics else 0,
                "cases": r.scored.cases,
                "unmeasured": r.scored.unmeasured,
                "repeats": r.scored.repeats,
                "pass_at_k": dict(r.scored.pass_at_k),
                "pass_pow_k": dict(r.scored.pass_pow_k),
                "upstream": dict(r.scored.upstream),
                "disclosures": list(r.scored.disclosures),
                "environment_revision": r.scored.environment_revision,
            }
            for r in rows
        ],
    }


@app.command("list")
def cmd_list(
    fmt: str = typer.Option("table", "--format", help="Output format: 'table' or 'json'."),
    data: Path | None = DATA,
) -> None:
    """List every registered benchmark, domain area, kind, metric, data source, split sizes, baselines, and suites."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("table", "json"):
        raise typer.BadParameter(f"--format must be 'table' or 'json', got {fmt!r}")
    root = _data_root(data)
    if resolved_fmt == "json":
        entries: list[dict[str, Any]] = []
        for name, chosen in BENCHMARKS.items():
            if name == "planted":
                continue
            directory = root / name
            splits_map: dict[str, int] = {}
            if (directory / dataset.MANIFEST).is_file():
                splits_map = dict(dataset.manifest(directory).splits)
            entries.append(
                {
                    "area": chosen.area,
                    "benchmark": name,
                    "kind": chosen.kind,
                    "metric": chosen.metric,
                    "source": source_mode(chosen),
                    "platform_tier": reliability.infer_platform_tier(chosen, source_mode(chosen)),
                    "splits": splits_map,
                    "baselines": sorted(chosen.baselines),
                    "roles": [r.name for r in chosen.roles],
                }
            )
        typer.echo(json.dumps({"benchmarks": entries, "suites": {k: list(v) for k, v in SUITES.items()}}, indent=2))
        return
    typer.echo("| area | benchmark | kind | metric | source | dev | heldout | baselines |")
    typer.echo("| :-- | :-- | :-- | :-- | :-- | --: | --: | :-- |")
    for name, chosen in BENCHMARKS.items():
        if name == "planted":
            continue
        directory = root / name
        dev_n = held_n = "-"
        if (directory / dataset.MANIFEST).is_file():
            m = dataset.manifest(directory)
            dev_n = str(m.splits.get("dev", 0))
            held_n = str(m.splits.get("heldout", 0))
        bases = ", ".join(sorted(chosen.baselines)) or "-"
        typer.echo(f"| {chosen.area or '-'} | {name} | {chosen.kind} | {chosen.metric} | {source_mode(chosen)} | {dev_n} | {held_n} | {bases} |")
    if SUITES:
        typer.echo("\nNamed suites:")
        for sname, members in SUITES.items():
            typer.echo(f"  @{sname} ({len(members)}): {', '.join(members)}")


@app.command("info")
def cmd_info(
    name: str = typer.Argument(..., help="Registered benchmark name or external 'pkg.mod:ATTR' spec."),
    fmt: str = typer.Option("markdown", "--format", help="Output format: 'markdown' or 'json'."),
    refresh: bool = typer.Option(False, "--refresh", help="Recompute reliability audit even if reliability.json exists."),
    data: Path | None = DATA,
) -> None:
    """Display a benchmark's reliability card, upstream parity notes, shortcut audit, roles, and host readiness."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("markdown", "json"):
        raise typer.BadParameter(f"--format must be 'markdown' or 'json', got {fmt!r}")
    root = _data_root(data)
    if ":" in name and name not in BENCHMARKS:
        try:
            chosen = load_benchmark_object(name)
        except (ValueError, ImportError, AttributeError, TypeError) as exc:
            raise typer.BadParameter(str(exc)) from None
    else:
        chosen = _benchmark(name)
    directory = root / chosen.name
    rep = None if refresh else reliability.load_reliability_report(directory)
    if rep is None:
        rep = reliability.assess_reliability(
            chosen,
            directory if (directory / dataset.ITEMS).is_file() else None,
            check_host=True,
            data_root=root,
        )
    else:
        # Refresh live host readiness for the current machine and `--data` root without rewriting persisted dataset facts.
        host_ready, host_note = reliability._check_host_readiness(chosen, root)
        host_plat = f"{sys.platform}/{platform.machine()}"
        warnings = list(rep.warnings)
        if not host_ready and not any("Not ready on this host" in w for w in warnings):
            warnings.append(f"Not ready on this host ({host_plat}): {host_note}")
        rep = rep.model_copy(
            update={
                "host_platform": host_plat,
                "host_ready": host_ready,
                "host_readiness_note": host_note,
                "warnings": tuple(warnings),
            }
        )
    if resolved_fmt == "json":
        typer.echo(_safe_json_dumps(rep))
    else:
        typer.echo(reliability.format_reliability_markdown(rep), nl=False)


@app.command("cases")
def cmd_cases(
    name: str = typer.Argument(..., help="Registered benchmark name (must be ingested first)."),
    split: str = typer.Option("dev", "--split", help="Dataset split: 'dev', 'heldout', 'vault', or 'all'."),
    limit: int = typer.Option(20, "--limit", help="Maximum cases to display (0 = all)."),
    pattern: str = typer.Option("", "--filter", help="Case-insensitive substring filter on case id, group, or dev preview."),
    fmt: str = typer.Option("table", "--format", help="Output format: 'table', 'ids', or 'spec' (`name:id1+id2`)."),
    data: Path | None = DATA,
) -> None:
    """List case IDs from an ingested benchmark so you can pick cases for a custom suite."""
    chosen = _benchmark(name)
    root = _data_root(data)
    resolved_split = _parse_split(split)
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("table", "ids", "spec"):
        raise typer.BadParameter(f"--format must be 'table', 'ids', or 'spec', got {fmt!r}")
    directory = root / chosen.name
    try:
        items = dataset.cases(directory, split=resolved_split, limit=0)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from None

    def _preview(case: dataset.Case) -> str:
        if case.split != "dev":
            return "(preview hidden outside dev)"
        for key in ("prompt", "problem_statement", "evidence", "task_id"):
            val = case.payload.get(key)
            if isinstance(val, str) and val.strip():
                one = " ".join(val.split())
                return one[:87] + "..." if len(one) > 90 else one
        if "seed" in case.payload:
            extras = [f"{k}={v}" for k, v in case.payload.items() if k != "seed" and isinstance(v, (str, int, float))]
            return f"seed={case.payload['seed']}" + (f" ({', '.join(extras[:3])})" if extras else "")
        return ""

    needle = pattern.strip().lower()
    if needle:
        items = [
            c
            for c in items
            if needle in c.id.lower() or needle in c.group.lower() or (c.split == "dev" and needle in _preview(c).lower())
        ]
    if limit > 0:
        items = items[:limit]
    if resolved_fmt == "ids":
        for c in items:
            typer.echo(c.id)
        return
    if resolved_fmt == "spec":
        if not items:
            raise typer.Exit(1)
        typer.echo(f"{chosen.name}:" + "+".join(c.id for c in items))
        return
    typer.echo("| id | split | group | preview |")
    typer.echo("| :-- | :-- | :-- | :-- |")
    for c in items:
        grp = c.group.replace("|", "\\|") if c.group else "-"
        prev = _preview(c).replace("|", "\\|")
        typer.echo(f"| {c.id} | {c.split} | {grp} | {prev} |")


@app.command("save")
def cmd_save(
    path: Path = typer.Argument(..., help="Output suite file path (`.yaml`, `.yml`, or `.json`)."),
    specs: str = typer.Argument(..., help="'@suite', suite file, or comma-separated specs: 'name' or 'name:id1+id2'."),
    name: str = typer.Option("", "--name", help="Suite name (defaults to output file stem)."),
    description: str = typer.Option("", "--description", help="Optional human description of this suite."),
    split: str | None = typer.Option(
        None, "--split", help="Override default split: 'dev', 'heldout', 'vault', or 'all' (defaults to source suite or 'dev')."
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Override default case limit for benchmarks without explicit ids (0 = all; defaults to source suite or 10)."
    ),
    repeats: int | None = typer.Option(
        None, "--repeats", help="Override default repeats per case (defaults to source suite or 1)."
    ),
    check_data: bool = typer.Option(False, "--check-data", help="Verify every explicit case ID exists in local datasets."),
    data: Path | None = DATA,
) -> None:
    """Save a combined Frankenstein benchmark selection to a reusable YAML or JSON config file."""
    resolved_split: str | None = None
    if split is not None:
        resolved_split = split.strip().lower()
        if resolved_split != "all" and resolved_split not in dataset.SPLITS:
            raise typer.BadParameter(f"--split must be 'dev', 'heldout', 'vault', or 'all', got {split!r}")
    suite_name = name.strip() or path.stem
    try:
        cfg = SuiteConfig.from_specs(
            specs,
            BENCHMARKS,
            SUITES,
            name=suite_name,
            description=description,
            split=resolved_split,  # type: ignore[arg-type]
            limit=limit,
            repeats=repeats,
        )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from None
    if check_data:
        root = _data_root(data)
        for item in cfg.resolve(BENCHMARKS):
            try:
                loaded = item.cases(root / item.benchmark.name)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                raise typer.BadParameter(f"{item.benchmark.name}: {exc}") from None
            if not loaded:
                raise typer.BadParameter(f"{item.benchmark.name}: selection matches 0 cases in split={item.split!r}")
    try:
        saved = cfg.save(path)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(f"saved suite {cfg.name!r} ({len(cfg.benchmarks)} benchmark(s), sha256={cfg.digest()[:12]}) -> {saved}")


@app.command("ingest")
def cmd_ingest(
    name: str = typer.Argument(..., help="Benchmark name, '@suite[:level]', suite file (`.yaml`/`.json`), comma-separated list, or 'all'."),
    data: Path | None = DATA,
    fetch: bool = typer.Option(False, "--fetch", help="Download missing pinned source files."),
    workers: int = typer.Option(
        min(8, os.cpu_count() or 4), "--workers", help="Benchmarks and multi-file sources fetched and ingested concurrently."
    ),
) -> None:
    """Ingest pinned source files into items.jsonl, key.jsonl, and manifest.json."""
    root = _data_root(data)
    targets = [item.benchmark for item in _resolve_cli_specs(name)]
    fetch_workers = min(8, max(1, workers))

    def _ingest_one(chosen: benchmark.Benchmark) -> tuple[str, dataset.Manifest | None, list[str], str]:
        raw = root / chosen.name / "raw"
        logs: list[str] = []
        missing = [
            s
            for s in chosen.sources
            if not (raw / s.file).is_file() or (s.sha256 and dataset.sha256(raw / s.file) != s.sha256)
        ]
        if missing and not fetch:
            lines = [f"missing ({chosen.name}): {raw / s.file} from {s.url or 'manual'} sha256 {s.sha256}" for s in missing]
            if any(getattr(s, "gated", False) for s in missing):
                lines.append(
                    "Gated source detected: accept the upstream dataset licence and export HF_TOKEN (or HUGGING_FACE_HUB_TOKEN), then add --fetch."
                )
            else:
                lines.append("Add --fetch to download missing files.")
            return chosen.name, None, lines, "missing"
        try:
            if len(missing) > 1 and fetch_workers > 1:
                with ThreadPoolExecutor(
                    max_workers=min(len(missing), fetch_workers),
                    thread_name_prefix=f"benchrunner-fetch-{chosen.name}",
                ) as fex:
                    fetched = list(fex.map(lambda s: dataset.fetch(s, raw), missing))
                logs.extend(f"fetched {p}" for p in fetched)
            else:
                for s in missing:
                    logs.append(f"fetched {dataset.fetch(s, raw)}")
            m = benchmark.ingest(chosen, root)
            return chosen.name, m, logs, ""
        except ModuleNotFoundError as exc:
            return chosen.name, None, logs, f"missing Python dependency {exc.name!r} required to ingest {chosen.name}"
        except (Misconfigured, ValueError) as exc:
            return chosen.name, None, logs, str(exc)
        except FileNotFoundError as exc:
            mode = source_mode(chosen)
            if mode == "manual":
                hint = f" (manual source required under {raw})"
            elif mode == "gated":
                hint = f" (gated source: accept upstream licence and export HF_TOKEN before --fetch, or place files under {raw})"
            else:
                hint = ""
            return chosen.name, None, logs, f"{exc}{hint}"

    if len(targets) > 1 and workers > 1:
        with ThreadPoolExecutor(max_workers=min(len(targets), workers), thread_name_prefix="benchrunner-ingest") as ex:
            results = list(ex.map(_ingest_one, targets))
    else:
        results = [_ingest_one(chosen) for chosen in targets]

    failed = 0
    for bname, manifest_obj, logs, err in results:
        for line in logs:
            typer.echo(line)
        if manifest_obj is None:
            failed += 1
            if err != "missing":
                typer.echo(f"error ({bname}): {err}", err=True)
            continue
        if len(targets) > 1:
            typer.echo(f"{bname}: {manifest_obj.cases} cases {dict(manifest_obj.splits)}")
        else:
            typer.echo(manifest_obj.model_dump_json(indent=2))
        rep = reliability.load_reliability_report(root / bname)
        if rep is not None:
            typer.echo(
                f"reliability ({bname}): grade={rep.reliability_grade}, warnings={len(rep.warnings)} -> {root / bname / reliability.RELIABILITY_MD}",
                err=True,
            )
    if failed:
        raise typer.Exit(1)


@app.command("check")
def cmd_check(
    name: str = typer.Argument("all", help="'all' (every closed + fast generate check), '@suite[:level]', or comma-separated names."),
    data: Path | None = DATA,
    workers: int = typer.Option(16, help="Cases worked and graded concurrently."),
    resource_pool: str = typer.Option(
        "", "--resource-pool", help="Optional ReplicaPool JSON/YAML file path or inline JSON to preflight."
    ),
) -> None:
    """Run offline self-checks and operational contract checks across all cases."""
    root = _data_root(data)

    def _is_default_checkable(b: benchmark.Benchmark) -> bool:
        return (
            b.task_kind is TaskKind.CLOSED
            or (b.task_kind is TaskKind.GENERATE and b.gold_solver is not None)
            or b.resource_keys is not None
            or b.measurable_here is not None
        )

    if name.strip().lower() == "all":
        selections = [benchmark.Selection(benchmark=b, split="", limit=None, repeats=0) for k, b in BENCHMARKS.items() if k != "planted" and _is_default_checkable(b)]
    else:
        selections = _resolve_cli_specs(name)
        if name.strip().startswith("@"):
            selections = [s for s in selections if _is_default_checkable(s.benchmark)]

    # Resolve once. Preflight and the grader must see the exact same case IDs.
    selected = {
        sel.benchmark.name: sel.cases(root / sel.benchmark.name)
        for sel in selections if (root / sel.benchmark.name / dataset.ITEMS).is_file()
    }

    with contextlib.ExitStack() as stack:
        rpool: Any = None
        if resource_pool.strip():
            try:
                rpool, owns_rpool = engine.resolve_resource_pool(resource_pool.strip(), fallback_env=False)
            except (FileNotFoundError, ValueError) as exc:
                raise typer.BadParameter(str(exc)) from None
            if rpool is not None:
                if owns_rpool:
                    stack.callback(rpool.close)
                req_keys: set[str] = set()
                for sel in selections:
                    chosen = sel.benchmark
                    if chosen.resource_keys is None:
                        continue
                    directory = root / chosen.name
                    if (directory / dataset.ITEMS).is_file():
                        for case in selected[chosen.name]:
                            req_keys.update(k for k in chosen.resource_keys(case) if k)
                report = rpool.preflight(sorted(req_keys), raise_on_error=False)
                if not report.ok:
                    typer.echo(f"FAIL resource_pool preflight: {'; '.join(report.errors)}", err=True)
                    raise typer.Exit(1)
                typer.echo(f"OK   resource_pool preflight ({len(report.checked_keys)} key(s): {', '.join(report.checked_keys)})")

        def _check_one(
            sel: benchmark.Selection, inner_workers: int
        ) -> tuple[benchmark.Benchmark, dataset.Manifest | None, list[benchmark.Check] | Misconfigured]:
            chosen = sel.benchmark
            directory = root / chosen.name
            try:
                m = dataset.manifest(directory)
            except FileNotFoundError:
                return chosen, None, Misconfigured(f"{chosen.name}: not ingested under {root}; run `benchrunner ingest {chosen.name} --fetch`")
            if not selected.get(chosen.name):
                return chosen, m, Misconfigured(f"{chosen.name}: selection matches no cases")
            with tempfile.TemporaryDirectory() as scratch:
                try:
                    return chosen, m, benchmark.check(
                        chosen, directory, Path(scratch), workers=inner_workers, resource_pool=rpool,
                        ids=[c.id for c in selected[chosen.name]],
                    )
                except Misconfigured as exc:
                    return chosen, m, exc

        if len(selections) > 1 and workers > 1:
            outer = min(len(selections), workers)
            inner = max(1, workers // outer)
            with ThreadPoolExecutor(max_workers=outer, thread_name_prefix="benchrunner-check") as ex:
                checked = list(ex.map(lambda s: _check_one(s, inner), selections))
        else:
            checked = [_check_one(sel, max(1, workers)) for sel in selections]

    targets = [sel.benchmark for sel in selections]

    failed = 0
    for chosen, m, checks in checked:
        if isinstance(checks, Misconfigured):
            # Not checked is neither a pass nor a wrong score; only a benchmark asked for by itself fails the command.
            typer.echo(f"SKIP {chosen.name:16s} kind={chosen.kind:8s} cases={m.cases if m else 0:5d} {checks}", err=len(targets) == 1)
            failed += len(targets) == 1
            continue
        assert m is not None  # a missing manifest was reported above
        ok = all(c.passed for c in checks)
        if not ok:
            failed += 1
        if len(targets) > 1:
            status = "OK" if ok else "FAIL"
            bad = ", ".join(f"{c.impostor}({c.got:.4f}!= {c.expected:.4f} {c.note})" for c in checks if not c.passed)
            details = "; ".join(c.detail for c in checks if c.detail)
            suffix = " ".join(part for part in (bad, f"[{details}]" if details else "") if part)
            typer.echo(f"{status:4s} {chosen.name:16s} kind={chosen.kind:8s} cases={m.cases:5d} {suffix}".rstrip())
        else:
            typer.echo(f"{chosen.name}: {m.cases} cases ({m.splits}), {m.copies} copies")
            typer.echo("| check | expected | got | status |\n| :-- | --: | --: | :-- |")
            for c in checks:
                status_txt = "ok" if c.passed else f"WRONG {c.note}"
                if c.detail:
                    status_txt = f"{status_txt} ({c.detail})"
                typer.echo(f"| {c.impostor} | {c.expected:.4f} | {c.got:.4f} | {status_txt} |")
    raise typer.Exit(0 if failed == 0 else 1)


def _refuse_incomplete(selections: Sequence[benchmark.Selection], rows: Sequence[Any], allowed: bool) -> None:
    """End a run that left trials unmeasured, and say why, the commonest reason first."""
    unmeasured = sum(r.scored.unmeasured for r in rows)
    if not unmeasured or allowed:
        return
    typer.echo(f"incomplete run: {unmeasured} unmeasured trial(s) (pass --allow-incomplete to waive)", err=True)
    last = {(sel.out, *rec.attempt_key): rec for sel in selections for rec in evaluate.all_records(sel.out)}
    why = Counter(" ".join(rec.error.split()) for rec in last.values() if rec.needs_reset and rec.error)
    for error, count in why.most_common(REASONS):
        typer.echo(f"  {count} x {error}", err=True)
    if len(why) > REASONS:
        typer.echo(f"  and {len(why) - REASONS} more reasons, in records.jsonl", err=True)
    raise typer.Exit(2)


def _heartbeat(started: float, completed: int, active: Mapping[str, int], queued: int, limit: int, reason: str) -> None:
    names = list(active)
    sample = ", ".join(names[:4]) + (f" +{len(names) - 4} more" if len(names) > 4 else "")
    typer.echo(
        f"elapsed={time.monotonic() - started:.0f}s completed={completed} active={sum(active.values())} "
        f"queued={queued} workers={limit} ({reason}) running={sample}",
        err=True,
    )


@app.command("run")
def cmd_run(
    specs: str = typer.Argument("all", help="'all', '@suite', suite file (`.yaml`/`.json`), 'pkg.mod:ATTR', or comma-separated specs."),
    solver: str = typer.Option("uninformed", "--solver", help=f"One of {IMPOSTORS}, 'llm:<model>', 'baseline:<name>', or 'module:factory'."),
    solver_arg: list[str] = typer.Option([], "--solver-arg", help="Repeatable key=value args passed to solver factory."),
    split: str | None = typer.Option(None, help="dev, heldout, vault, or all (defaults to suite or dev)."),
    limit: int | None = typer.Option(
        None, help="Cases per benchmark when no explicit case ids are given (0 = all; defaults to suite or 10)."
    ),
    repeats: int | None = typer.Option(
        None, help="Independent trials per case (enables pass@k and pass^k when > 1; defaults to suite or 1)."
    ),
    workers: str = typer.Option("auto", help="Adapt across benchmarks, or set a fixed positive trial limit."),
    retries: int = typer.Option(2, "--retries", min=0, help="Automatic in-run retries for transient Unavailable errors."),
    retry_backoff: float = typer.Option(1.0, "--retry-backoff", min=0.0, help="Base exponential backoff seconds between retries."),
    patience: int = typer.Option(30, "--patience", min=0, help="Stop after this many failed trials in a row; 0 never stops."),
    sim_workers: int = typer.Option(-1, "--sim-workers", help="Process-isolated simulator workers (-1 = auto, 0 = in-process)."),
    baseline_cache: bool = typer.Option(
        True, "--baseline-cache/--no-baseline-cache", help="Reuse deterministic pure-code baseline results by content + source hash."
    ),
    role: list[str] = typer.Option(
        [], "--role", help="Repeatable auxiliary model role binding 'role=model' (e.g. --role judge=openai/gpt-6-luna)."
    ),
    judge: str = typer.Option(
        "", "--judge", help="Shorthand for --role judge=<model> (e.g. --judge claude-code:sonnet:medium)."
    ),
    resource_pool: str = typer.Option(
        "", "--resource-pool", help="ReplicaPool JSON/YAML file path or inline JSON (overrides suite.resources / $BENCHRUNNER_RESOURCE_POOL)."
    ),
    role_base_url: str = typer.Option(
        "", "--role-base-url", help="Base URL for --role clients (defaults to provider default or $OPENAI_BASE_URL)."
    ),
    role_api_key_env: str | None = typer.Option(
        None, "--role-api-key-env", help="Env var holding the API key for --role clients (auto-detected by protocol if omitted)."
    ),
    focal_model: str = typer.Option(
        "", "--focal-model", help="Focal model identifier for non-self-judging guards and plan metadata."
    ),
    allow_self_judging: bool = typer.Option(
        False, "--allow-self-judging", help="Allow focal model to fill a grading role (emits explicit disclosure banner)."
    ),
    trust_suite: bool = typer.Option(
        False, "--trust-suite", help="Allow a suite YAML to send role credentials to custom non-official base_url endpoints."
    ),
    allow_role_env: list[str] = typer.Option(
        [], "--allow-role-env", help="Authorize a suite YAML to read a non-standard api_key_env variable (repeatable)."
    ),
    on: list[str] = typer.Option(
        [], "--on", help=f"Repeatable machine to run on: '{fleet.HERE}', or NAME:CHECKOUT, an SSH destination and its BenchRunner checkout."
    ),
    pass_env: list[str] = typer.Option([], "--pass-env", help="Name of a variable, such as a provider's key, to give the machines of --on."),
    allow_incomplete: bool = typer.Option(False, "--allow-incomplete", help="Exit 0 even when unmeasured/failed trials remain."),
    fmt: str = typer.Option("markdown", "--format", help="Output format: 'markdown' or 'json'."),
    tag: str = typer.Option("", help="Run folder name under --out-dir."),
    out_dir: Path = typer.Option(Path("runs") / "benchrunner", "--out-dir", help="Root directory for run records."),
    data: Path | None = DATA,
) -> None:
    """Run any trial selection or saved YAML/JSON suite against an in-process Python solver, LLM, or built-in baseline/impostor."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("markdown", "json"):
        raise typer.BadParameter(f"--format must be 'markdown' or 'json', got {fmt!r}")
    if (line := fleet.JOINED) is not None:  # the run's folders are not this machine's
        on, out_dir, data, baseline_cache = [], line.root / "runs", None, False
    root = _data_root(data)
    parsed_roles = _parse_role_bindings(role, judge=judge)
    worker_limit = None
    if workers != "auto":
        if not workers.isdecimal() or int(workers) < 1:
            raise typer.BadParameter("expected auto or a positive integer", param_hint="--workers")
        worker_limit = int(workers)
    solver_kwargs = _solver_kwargs(solver_arg)
    resolved_solver, baseline_name = _load_solver(solver, solver_kwargs)
    eff_focal = focal_model.strip() or getattr(resolved_solver, "focal_model", "")
    solver_tag = f"baseline-{baseline_name}" if baseline_name else resolved_solver.name.replace("/", "_")
    suite_cfg = _load_suite_if_file(specs)
    if tag:
        run_tag = tag
    elif suite_cfg is not None:
        run_tag = f"{_slug(suite_cfg.name)}-{solver_tag}"
    else:
        run_tag = solver_tag
    selections = _build_selections(
        specs,
        root,
        out_dir,
        run_tag,
        split=split,
        limit=limit,
        repeats=repeats,
        baseline_name=baseline_name,
        focal_model=eff_focal,
        role_bindings=parsed_roles,
        allow_self_judging=True if allow_self_judging else None,
        suite_cfg=suite_cfg,
    )
    if not selections:
        raise typer.BadParameter(f"no selected benchmarks support baseline {baseline_name!r}")
    if solver_kwargs:
        config = [solver, [f"{k}={_said_by(v)}" for k, v in sorted(solver_kwargs.items())]]
        if extra := getattr(resolved_solver, "config_digest", ""):
            config.append(extra)
        digest = hashlib.sha256(json.dumps(config).encode()).hexdigest()
        selections = [dataclasses.replace(s, config_digest=digest) for s in selections]
    lead = None
    if on:
        env = _passed_env(pass_env)
        os.environ["BENCHRUNNER_DATA_DIR"] = str(root)  # for `here`: any other machine has its own
        try:
            lead = fleet.Lead(on, sys.argv[1:], env, [image] if (image := getattr(resolved_solver, "image", None)) else [])
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--on") from None
    started = shown = time.monotonic()
    seen = 0
    decision = "fixed" if worker_limit is not None else "auto"

    def workers_changed(count: int, reason: str) -> None:
        nonlocal decision
        decision = f"last decision was {reason}"
        typer.echo(f"{'auto ' if count else ''}workers={count} ({reason})", err=True)

    def progress(bname: str, rec: runner.Record) -> None:
        nonlocal seen, shown
        seen += 1
        if time.monotonic() - shown >= 2.0:
            shown = time.monotonic()
            typer.echo(f"{seen} trials ({seen / max(1e-9, shown - started):.1f}/s); last {bname}/{rec.case} {rec.status.value}", err=True)

    try:
        with contextlib.ExitStack() as stack:
            solver_client = getattr(resolved_solver, "client", None)
            if callable(getattr(resolved_solver, "close", None)):
                stack.callback(resolved_solver.close)
            elif solver_client is not None and callable(getattr(solver_client, "close", None)):
                stack.callback(solver_client.close)
            role_clients, selections = stack.enter_context(
                _open_role_clients(
                    selections,
                    parsed_roles,
                    base_url=role_base_url,
                    api_key_env=role_api_key_env,
                    suite_cfg=suite_cfg,
                    trust_suite=trust_suite,
                    allow_role_env=allow_role_env,
                )
            )
            role_kw = {"role_clients": role_clients} if role_clients is not None else {}
            rpool, owns_rpool = _resolve_cli_resource_pool(specs, suite_cfg, resource_pool)
            if owns_rpool and rpool is not None:
                stack.callback(rpool.close)
            if lead is not None and rpool is not None:
                raise ValueError("a resource pool is one machine's: --on cannot share it")
            benchmark.run_portfolio(
                selections,
                resolved_solver,
                workers=worker_limit,
                on_workers=workers_changed,
                on_heartbeat=lambda active, queued, cap: _heartbeat(started, seen, active, queued, cap, decision),
                retries=retries,
                retry_backoff=retry_backoff,
                patience=patience,
                on_record=progress,
                on_disclosure=lambda msg: typer.echo(f"disclosure: {msg}", err=True),
                sim_workers=None if sim_workers < 0 else sim_workers,
                baseline_cache=(root / ".baseline_cache") if baseline_cache else None,
                resource_pool=rpool,
                on=lead,
                line=line,
                **role_kw,
            )
            if line is not None:
                return
            rows = benchmark.portfolio_rows(selections, grade_workers=worker_limit or min(auto_max_trials(), available_cpus()), **role_kw)
    except KeyboardInterrupt:
        typer.echo("stopped: finished trials are saved, and the same command goes on from here", err=True)
        atexit._run_exitfuncs()  # containers and agents go too
        os._exit(130)  # a normal exit would wait for the trials that a second Ctrl-C abandons
    except (runner.Stopped, benchmark.Mismatch, Misconfigured, ValueError) as exc:
        prefix = "stopped" if isinstance(exc, runner.Stopped) else "error"
        typer.echo(f"{prefix}: {exc}", err=True)
        raise typer.Exit(1) from None
    if resolved_fmt == "json":
        typer.echo(_safe_json_dumps(_rows_to_json(rows)))
    else:
        typer.echo(score.portfolio_report(rows))
    _refuse_incomplete(selections, rows, allow_incomplete)


@app.command("join", hidden=True)
def cmd_join() -> None:
    """Be one machine of a run: `run --on` starts this at the end of an SSH line, and gives it trials."""
    heard, said = os.fdopen(os.dup(0), encoding="utf-8"), os.fdopen(os.dup(1), "w", encoding="utf-8")
    with open(os.devnull) as nothing:  # whatever else reads or prints is no part of the line
        os.dup2(nothing.fileno(), 0)
    os.dup2(2, 1)
    try:
        fleet.JOINED = fleet.Line(heard, said, Path("~/.cache/benchrunner/joined").expanduser())
    except Misconfigured as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    app(fleet.JOINED.argv)


@app.command("serve")
def cmd_serve(
    specs: str = typer.Argument("all", help="'all', '@suite', suite file (`.yaml`/`.json`), or comma-separated specs."),
    split: str | None = typer.Option(None, help="dev, heldout, vault, or all (defaults to suite or dev)."),
    limit: int | None = typer.Option(None, help="Cases per benchmark when no explicit case ids are given (0 = all; defaults to suite or 10)."),
    repeats: int | None = typer.Option(None, help="Independent trials per case (defaults to suite or 1)."),
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(0, help="Bind port (0 chooses a free ephemeral port)."),
    auth_token: str = typer.Option("", "--auth-token", help="Optional Bearer token (required when binding non-loopback --host)."),
    sim_workers: int = typer.Option(-1, "--sim-workers", help="Process-isolated simulator workers (-1 = auto, 0 = in-process)."),
    role: list[str] = typer.Option(
        [], "--role", help="Repeatable auxiliary model role binding 'role=model' (e.g. --role counterparty=openai/gpt-6-luna)."
    ),
    judge: str = typer.Option(
        "", "--judge", help="Shorthand for --role judge=<model> (e.g. --judge claude-code:sonnet:medium)."
    ),
    resource_pool: str = typer.Option(
        "", "--resource-pool", help="ReplicaPool JSON/YAML file path or inline JSON."
    ),
    role_base_url: str = typer.Option(
        "", "--role-base-url", help="Base URL for --role clients (defaults to provider default or $OPENAI_BASE_URL)."
    ),
    role_api_key_env: str | None = typer.Option(
        None, "--role-api-key-env", help="Env var holding the API key for --role clients."
    ),
    focal_model: str = typer.Option(
        "", "--focal-model", help="Focal model identifier for non-self-judging guards and plan metadata."
    ),
    allow_self_judging: bool = typer.Option(
        False, "--allow-self-judging", help="Allow focal model to fill a grading role (emits explicit disclosure banner)."
    ),
    trust_suite: bool = typer.Option(
        False, "--trust-suite", help="Allow a suite YAML to send role credentials to custom non-official base_url endpoints."
    ),
    allow_role_env: list[str] = typer.Option(
        [], "--allow-role-env", help="Authorize a suite YAML to read a non-standard api_key_env variable (repeatable)."
    ),
    tag: str = typer.Option("live", help="Run folder name under --out-dir."),
    out_dir: Path = typer.Option(Path("runs") / "benchrunner", "--out-dir", help="Root directory for run records."),
    allow_incomplete: bool = typer.Option(False, "--allow-incomplete", help="Exit 0 even when some trials are unanswered/truncated/error."),
    data: Path | None = DATA,
) -> None:
    """Serve tasks over local HTTP (loopback by default) until completion or Ctrl-C, then score."""
    root = _data_root(data)
    parsed_roles = _parse_role_bindings(role, judge=judge)
    suite_cfg = _load_suite_if_file(specs)
    selections = _build_selections(
        specs,
        root,
        out_dir,
        tag,
        split=split,
        limit=limit,
        repeats=repeats,
        solver_name=tag,
        focal_model=focal_model.strip(),
        role_bindings=parsed_roles,
        allow_self_judging=True if allow_self_judging else None,
        suite_cfg=suite_cfg,
    )
    try:
        with _open_role_clients(
            selections,
            parsed_roles,
            base_url=role_base_url,
            api_key_env=role_api_key_env,
            suite_cfg=suite_cfg,
            trust_suite=trust_suite,
            allow_role_env=allow_role_env,
        ) as (role_clients, selections):
            role_kw = {"role_clients": role_clients} if role_clients is not None else {}
            rpool, owns_rpool = _resolve_cli_resource_pool(specs, suite_cfg, resource_pool)
            with (
                contextlib.ExitStack() as rstack,
                _open_http_server(
                    selections,
                    host=host,
                    port=port,
                    sim_workers=None if sim_workers < 0 else sim_workers,
                    role_clients=role_clients,
                    resource_pool=rpool,
                    auth_token=auth_token.strip(),
                ) as srv,
            ):
                if owns_rpool and rpool is not None:
                    rstack.callback(rpool.close)
                typer.echo(
                    json.dumps(
                        {"url": srv.url, "benchmarks": {s.benchmark.name: srv.benchmark_url(s.benchmark.name) for s in selections}},
                        indent=2,
                    )
                )
                with contextlib.suppress(KeyboardInterrupt):
                    srv.wait_until_complete()
            rows = benchmark.portfolio_rows(selections, grade_workers=min(16, available_cpus()), **role_kw)
    except (runner.Stopped, benchmark.Mismatch, Misconfigured, ValueError) as exc:
        prefix = "stopped" if isinstance(exc, runner.Stopped) else "error"
        typer.echo(f"{prefix}: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(score.portfolio_report(rows))
    _refuse_incomplete(selections, rows, allow_incomplete)


@app.command("run-agent")
def cmd_run_agent(
    specs: str = typer.Argument("all", help="'all', '@suite', suite file (`.yaml`/`.json`), or comma-separated specs."),
    cmd: str = typer.Option(..., "--cmd", help="Command template with {url}, {benchmark}, {workspace}, {mission}."),
    split: str | None = typer.Option(None, help="dev, heldout, vault, or all (defaults to suite or dev)."),
    limit: int | None = typer.Option(
        None, help="Cases per benchmark when no explicit case ids are given (0 = all; defaults to suite or 10)."
    ),
    repeats: int | None = typer.Option(None, help="Independent trials per case (defaults to suite or 1)."),
    workers: int = typer.Option(4, help="Benchmarks run concurrently."),
    sim_workers: int = typer.Option(-1, "--sim-workers", help="Process-isolated simulator workers (-1 = auto, 0 = in-process)."),
    role: list[str] = typer.Option(
        [], "--role", help="Repeatable auxiliary model role binding 'role=model' (e.g. --role judge=openai/gpt-6-luna)."
    ),
    judge: str = typer.Option(
        "", "--judge", help="Shorthand for --role judge=<model> (e.g. --judge claude-code:sonnet:medium)."
    ),
    resource_pool: str = typer.Option(
        "", "--resource-pool", help="ReplicaPool JSON/YAML file path or inline JSON."
    ),
    role_base_url: str = typer.Option(
        "", "--role-base-url", help="Base URL for --role clients (defaults to provider default or $OPENAI_BASE_URL)."
    ),
    role_api_key_env: str | None = typer.Option(
        None, "--role-api-key-env", help="Env var holding the API key for --role clients."
    ),
    focal_model: str = typer.Option(
        "", "--focal-model", help="Focal model identifier for non-self-judging guards and plan metadata."
    ),
    allow_self_judging: bool = typer.Option(
        False, "--allow-self-judging", help="Allow focal model to fill a grading role (emits explicit disclosure banner)."
    ),
    trust_suite: bool = typer.Option(
        False, "--trust-suite", help="Allow a suite YAML to send role credentials to custom non-official base_url endpoints."
    ),
    allow_role_env: list[str] = typer.Option(
        [], "--allow-role-env", help="Authorize a suite YAML to read a non-standard api_key_env variable (repeatable)."
    ),
    pass_env: list[str] = typer.Option(
        [], "--pass-env", help="Name of a credential variable explicitly granted to the trusted external solver."
    ),
    timeout: float = typer.Option(900.0, help="Per-benchmark agent timeout in seconds."),
    tag: str = typer.Option("agent", help="Run folder name under --out-dir."),
    out_dir: Path = typer.Option(Path("runs") / "benchrunner", "--out-dir", help="Root directory for run records."),
    allow_incomplete: bool = typer.Option(False, "--allow-incomplete", help="Exit 0 even when some trials are unanswered/truncated/error."),
    data: Path | None = DATA,
) -> None:
    """Launch a trusted host command per benchmark with a restricted environment, then score."""
    root = _data_root(data)
    parsed_roles = _parse_role_bindings(role, judge=judge)
    passed_env = _passed_env(pass_env)
    suite_cfg = _load_suite_if_file(specs)
    selections = _build_selections(
        specs,
        root,
        out_dir,
        tag,
        split=split,
        limit=limit,
        repeats=repeats,
        solver_name=tag,
        focal_model=focal_model.strip(),
        role_bindings=parsed_roles,
        allow_self_judging=True if allow_self_judging else None,
        suite_cfg=suite_cfg,
    )
    digest = hashlib.sha256(json.dumps([cmd, sorted(pass_env)]).encode()).hexdigest()
    selections = [dataclasses.replace(s, config_digest=digest) for s in selections]
    failed = False
    try:
        with _open_role_clients(
            selections,
            parsed_roles,
            base_url=role_base_url,
            api_key_env=role_api_key_env,
            suite_cfg=suite_cfg,
            trust_suite=trust_suite,
            allow_role_env=allow_role_env,
        ) as (role_clients, selections):
            role_kw = {"role_clients": role_clients} if role_clients is not None else {}
            rpool, owns_rpool = _resolve_cli_resource_pool(specs, suite_cfg, resource_pool)
            with (
                contextlib.ExitStack() as rstack,
                _open_http_server(
                    selections,
                    sim_workers=None if sim_workers < 0 else sim_workers,
                    role_clients=role_clients,
                    resource_pool=rpool,
                ) as srv,
                tempfile.TemporaryDirectory(prefix="benchrunner-agent-") as agent_tmp,
            ):
                if owns_rpool and rpool is not None:
                    rstack.callback(rpool.close)
                agent_root = Path(agent_tmp).resolve()

                def _run_one(sel: benchmark.Selection) -> tuple[str, int, str]:
                    ws = agent_root / sel.benchmark.name
                    tmp_dir = ws / ".tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    b_url = srv.benchmark_url(sel.benchmark.name)
                    values = dict(url=b_url, benchmark=sel.benchmark.name, workspace=str(ws), mission=sel.benchmark.mission)
                    argv = _render_agent_cmd(cmd, values)
                    env = {
                        **worker_env(),
                        "HOME": str(ws),
                        "TMPDIR": str(tmp_dir),
                        "TMP": str(tmp_dir),
                        "TEMP": str(tmp_dir),
                        **passed_env,
                    }
                    proc = run_managed(argv, cwd=ws, env=env, scratch=sel.out / "agent_logs", hard_timeout_s=timeout, name="agent")
                    if proc.timed_out or proc.cleanup_status.value != "ok":
                        return sel.benchmark.name, -1, "timeout or failed cleanup"
                    return sel.benchmark.name, proc.returncode, ""

                # Launch heaviest benchmarks first (LPT) so slow agents don't create a straggler tail.
                lpt_sels = sorted(selections, key=lambda s: -pool.estimated_trial_weight(s.benchmark))
                with ThreadPoolExecutor(max_workers=max(1, workers)) as exec_pool:
                    started = time.monotonic()
                    commands = {exec_pool.submit(_run_one, sel): sel.benchmark.name for sel in lpt_sels}
                    pending = set(commands)
                    while pending:
                        done, pending = wait(pending, timeout=engine.HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
                        if not done:
                            active = {commands[f]: 1 for f in pending if f.running()}
                            _heartbeat(started, len(commands) - len(pending), active, len(pending) - len(active), max(1, workers), "agents")
                        for fut in done:
                            bname, code, err = fut.result()
                            failed |= code != 0
                            typer.echo(f"[{bname}] exit={code} {err}".strip(), err=True)

            rows = benchmark.portfolio_rows(selections, grade_workers=min(16, available_cpus()), **role_kw)
    except (runner.Stopped, benchmark.Mismatch, Misconfigured, ValueError) as exc:
        prefix = "stopped" if isinstance(exc, runner.Stopped) else "error"
        typer.echo(f"{prefix}: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(score.portfolio_report(rows))
    if failed:
        raise typer.Exit(1)
    _refuse_incomplete(selections, rows, allow_incomplete)


@app.command("score")
def cmd_score(
    run_dir: Path = typer.Argument(..., help="Either one benchmark run dir (containing run.json) or a portfolio run dir containing per-benchmark subdirs."),
    workers: int = typer.Option(8, help="Concurrent grading workers."),
    role: list[str] = typer.Option(
        [], "--role", help="Repeatable auxiliary model role binding 'role=model' for LLM-judged runs."
    ),
    judge: str = typer.Option(
        "", "--judge", help="Shorthand for --role judge=<model> (e.g. --judge claude-code:sonnet:medium)."
    ),
    role_base_url: str = typer.Option(
        "", "--role-base-url", help="Base URL for --role clients (defaults to provider default or $OPENAI_BASE_URL)."
    ),
    role_api_key_env: str | None = typer.Option(
        None, "--role-api-key-env", help="Env var holding the API key for --role clients."
    ),
    fmt: str = typer.Option("markdown", "--format", help="Output format: 'markdown' or 'json'."),
    data: Path | None = DATA,
) -> None:
    """Score a completed or partial run directory against ground-truth keys."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("markdown", "json"):
        raise typer.BadParameter(f"--format must be 'markdown' or 'json', got {fmt!r}")
    root = _data_root(data)
    parsed_roles = _parse_role_bindings(role, judge=judge)
    if (run_dir / benchmark.HEADER).is_file():
        header = json.loads((run_dir / benchmark.HEADER).read_text(encoding="utf-8"))
        chosen = _benchmark(header["benchmark"], module=header.get("module"))
        single_sel = benchmark.Selection(benchmark=chosen, directory=root / chosen.name, out=run_dir)
        try:
            with _open_role_clients(
                [single_sel],
                parsed_roles,
                base_url=role_base_url,
                api_key_env=role_api_key_env,
            ) as (role_clients, _):
                role_kw = {"role_clients": role_clients} if role_clients is not None else {}
                if resolved_fmt == "json":
                    rows = benchmark.portfolio_rows([single_sel], grade_workers=workers, **role_kw)
                    typer.echo(_safe_json_dumps(_rows_to_json(rows)))
                else:
                    typer.echo(
                        benchmark.table(
                            chosen,
                            root / chosen.name,
                            [run_dir],
                            grade_workers=workers,
                            **role_kw,
                        )
                    )
        except (benchmark.Mismatch, Misconfigured) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from None
        return
    selections = _portfolio_selections(run_dir, root)
    if not selections:
        raise typer.BadParameter(f"no runs found under {run_dir}")
    try:
        with _open_role_clients(
            selections,
            parsed_roles,
            base_url=role_base_url,
            api_key_env=role_api_key_env,
        ) as (role_clients, _):
            role_kw = {"role_clients": role_clients} if role_clients is not None else {}
            if resolved_fmt == "json":
                rows = benchmark.portfolio_rows(selections, grade_workers=workers, **role_kw)
                typer.echo(_safe_json_dumps(_rows_to_json(rows)))
            else:
                typer.echo(benchmark.portfolio_table(selections, grade_workers=workers, **role_kw))
    except (benchmark.Mismatch, Misconfigured) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None


@app.command("compare")
def cmd_compare(
    run_a: Path = typer.Argument(..., help="Baseline single-benchmark dir (with run.json) or portfolio dir (with */run.json)."),
    run_b: Path = typer.Argument(..., help="Candidate single-benchmark dir (with run.json) or portfolio dir (with */run.json)."),
    workers: int = typer.Option(8, help="Concurrent grading workers."),
    role: list[str] = typer.Option(
        [], "--role", help="Repeatable auxiliary model role binding 'role=model' for LLM-judged runs."
    ),
    judge: str = typer.Option(
        "", "--judge", help="Shorthand for --role judge=<model> (e.g. --judge claude-code:sonnet:medium)."
    ),
    role_base_url: str = typer.Option(
        "", "--role-base-url", help="Base URL for --role clients (defaults to provider default or $OPENAI_BASE_URL)."
    ),
    role_api_key_env: str | None = typer.Option(
        None, "--role-api-key-env", help="Env var holding the API key for --role clients."
    ),
    diff: bool = typer.Option(False, "--diff", help="Show top per-case regressions and rescues."),
    diff_limit: int = typer.Option(10, "--diff-limit", min=1, help="Maximum case diffs per benchmark when --diff is set."),
    fmt: str = typer.Option("markdown", "--format", help="Output format: 'markdown' or 'json'."),
    data: Path | None = DATA,
) -> None:
    """Compare two single-benchmark runs or two multi-benchmark portfolio runs with paired statistics."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("markdown", "json"):
        raise typer.BadParameter(f"--format must be 'markdown' or 'json', got {fmt!r}")
    root = _data_root(data)
    parsed_roles = _parse_role_bindings(role, judge=judge)
    a_single = (run_a / benchmark.HEADER).is_file()
    b_single = (run_b / benchmark.HEADER).is_file()
    if a_single != b_single:
        raise typer.BadParameter("compare requires either two single-benchmark run directories or two portfolio directories")
    if a_single:
        header = json.loads((run_a / benchmark.HEADER).read_text(encoding="utf-8"))
        chosen = _benchmark(header["benchmark"], module=header.get("module"))
        single_sel = benchmark.Selection(benchmark=chosen, directory=root / chosen.name, out=run_a)
        with _open_role_clients(
            [single_sel],
            parsed_roles,
            base_url=role_base_url,
            api_key_env=role_api_key_env,
        ) as (role_clients, _):
            role_kw = {"role_clients": role_clients} if role_clients is not None else {}
            if resolved_fmt == "json" or diff:
                sc_a = benchmark.judged(chosen, root / chosen.name, run_a, grade_workers=workers, **role_kw)
                sc_b = benchmark.judged(chosen, root / chosen.name, run_b, grade_workers=workers, **role_kw)
                try:
                    case_diffs = score.paired_case_diffs(
                        sc_a, sc_b, chosen.metric, higher_is_better=chosen.scale.higher_is_better, top_k=diff_limit
                    )
                except ValueError as exc:
                    raise typer.BadParameter(str(exc)) from None
                if resolved_fmt == "json":
                    typer.echo(
                        _safe_json_dumps(
                            {
                                "benchmark": chosen.name,
                                "environment_revision": sc_a.environment_revision,
                                "metric": chosen.metric,
                                "a_mean": sc_a.metrics[chosen.metric].mean if chosen.metric in sc_a.metrics else None,
                                "b_mean": sc_b.metrics[chosen.metric].mean if chosen.metric in sc_b.metrics else None,
                                "diffs": case_diffs,
                            }
                        )
                    )
                    return
                typer.echo(benchmark.table(chosen, root / chosen.name, [run_a, run_b], grade_workers=workers, **role_kw))
                if case_diffs["regressions"] or case_diffs["rescues"]:
                    typer.echo("\nTop case diffs (B vs A):")
                    for label, rows_d in (("Regressions", case_diffs["regressions"]), ("Rescues", case_diffs["rescues"])):
                        if rows_d:
                            typer.echo(f"  {label}:")
                            for d in rows_d:
                                typer.echo(f"    {d['case_id']}: {d['base']:.4f} -> {d['candidate']:.4f} ({d['delta']:+.4f})")
                return
            typer.echo(benchmark.table(chosen, root / chosen.name, [run_a, run_b], grade_workers=workers, **role_kw))
        return
    sels_a = _portfolio_selections(run_a, root)
    sels_b = _portfolio_selections(run_b, root)
    if not sels_a:
        raise typer.BadParameter(f"no runs found under {run_a}")
    if not sels_b:
        raise typer.BadParameter(f"no runs found under {run_b}")
    try:
        with _open_role_clients(
            [*sels_a, *sels_b],
            parsed_roles,
            base_url=role_base_url,
            api_key_env=role_api_key_env,
        ) as (role_clients, _):
            role_kw = {"role_clients": role_clients} if role_clients is not None else {}
            comp = benchmark.compare_portfolios(sels_a, sels_b, grade_workers=workers, **role_kw)
            per_bench_diffs: dict[str, dict[str, list[dict[str, Any]]]] = {}
            if diff:
                by_a = {s.benchmark.name: s for s in sels_a}
                by_b = {s.benchmark.name: s for s in sels_b}
                for bname in sorted(by_a.keys() & by_b.keys()):
                    sa, sb = by_a[bname], by_b[bname]
                    sc_a = benchmark.judged(sa.benchmark, sa.directory, sa.out, grade_workers=workers, **role_kw)
                    sc_b = benchmark.judged(sb.benchmark, sb.directory, sb.out, grade_workers=workers, **role_kw)
                    ds = score.paired_case_diffs(
                        sc_a, sc_b, sa.benchmark.metric, higher_is_better=sa.benchmark.scale.higher_is_better, top_k=diff_limit
                    )
                    if ds["regressions"] or ds["rescues"]:
                        per_bench_diffs[bname] = ds
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    if resolved_fmt == "json":
        payload = {
            "delta_skill": {
                "mean": comp.delta_skill.mean,
                "low": comp.delta_skill.low,
                "high": comp.delta_skill.high,
                "n": comp.delta_skill.n,
            },
            "iqm_delta": comp.iqm_delta,
            "wins": comp.wins,
            "losses": comp.losses,
            "ties": comp.ties,
            "benchmark_deltas": dict(comp.benchmark_deltas),
            "area_deltas": dict(comp.area_deltas),
            "per_benchmark": dict(comp.per_benchmark),
            **({"diffs": per_bench_diffs} if per_bench_diffs else {}),
        }
        typer.echo(_safe_json_dumps(payload))
        return
    typer.echo(score.format_portfolio_compare(comp))
    if per_bench_diffs:
        typer.echo("\nTop case diffs (B vs A):")
        for bname, dmap in per_bench_diffs.items():
            typer.echo(f"\n[{bname}]")
            for label, rows_d in (("Regressions", dmap["regressions"]), ("Rescues", dmap["rescues"])):
                if rows_d:
                    typer.echo(f"  {label}:")
                    for d in rows_d:
                        typer.echo(f"    {d['case_id']}: {d['base']:.4f} -> {d['candidate']:.4f} ({d['delta']:+.4f})")


def _diagnose_worker_budgets(
    targets: Sequence[benchmark.Benchmark],
    *,
    workers: int,
    episode_limit: int,
) -> dict[str, int]:
    """Allocate per-benchmark diagnostic worker budgets using real concurrency demand and trial weights."""
    from . import pool as pool_mod

    total_workers = max(1, int(workers))
    if len(targets) <= 1 or total_workers <= 1:
        return {b.name: total_workers for b in targets}

    ep_cap = episode_limit if episode_limit > 0 else 8
    demands: dict[str, int] = {}
    weights: dict[str, float] = {}
    for b in targets:
        if b.task_kind is TaskKind.EPISODE:
            mp = b.max_parallel
            demands[b.name] = max(1, min(ep_cap, mp) if mp > 0 else ep_cap)
        else:
            demands[b.name] = 1
        weights[b.name] = float(max(1, pool_mod.estimated_trial_weight(b)))

    multi_demands = {name: d for name, d in demands.items() if d > 1}
    budgets = {b.name: 1 for b in targets}
    if multi_demands:
        multi_weights = {name: weights[name] for name in multi_demands}
        budgets.update(pool_mod.allocate_group_caps(total_workers, multi_demands, weights_by_group=multi_weights))
    return budgets


@app.command("diagnose")
def cmd_diagnose(
    spec: str = typer.Argument("all", help="'all', '@suite', suite file (`.yaml`/`.json`), or comma-separated benchmark names."),
    fmt: str = typer.Option("markdown", "--format", help="Output format: 'markdown' or 'json'."),
    baselines: bool = typer.Option(True, "--baselines/--no-baselines", help="Evaluate declared pure-code baselines."),
    episode_limit: int = typer.Option(5, "--episode-limit", help="Max dev episodes per episode benchmark."),
    workers: int = typer.Option(
        min(16, os.cpu_count() or 8), "--workers", help="Concurrent diagnostic and baseline evaluation workers."
    ),
    out: Path | None = typer.Option(None, "--out", help="Write diagnostic output to this path."),
    data: Path | None = DATA,
) -> None:
    """Run neutral diagnostics (geometry, effective floors, code baselines, payload hygiene, curation, provenance)."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("markdown", "json"):
        raise typer.BadParameter(f"--format must be 'markdown' or 'json', got {fmt!r}")
    root = _data_root(data)
    targets = [item.benchmark for item in _resolve_cli_specs(spec)]
    if len(targets) > 1 and workers > 1:
        from . import pool as pool_mod

        outer = min(len(targets), max(1, workers))
        budgets = _diagnose_worker_budgets(targets, workers=workers, episode_limit=episode_limit)
        weights = {b.name: max(1, pool_mod.estimated_trial_weight(b)) for b in targets}

        def _diag_one(chosen: benchmark.Benchmark) -> audit.BenchmarkProfile:
            return audit.diagnose_benchmark(
                chosen,
                root,
                run_baselines=baselines,
                episode_limit=episode_limit,
                workers=budgets.get(chosen.name, 1),
            )

        order = sorted(range(len(targets)), key=lambda i: (-weights[targets[i].name], i))
        with ThreadPoolExecutor(max_workers=outer, thread_name_prefix="benchrunner-diagnose") as ex:
            futs = {i: ex.submit(_diag_one, targets[i]) for i in order}
            profiles = [futs[i].result() for i in range(len(targets))]
    else:
        profiles = [
            audit.diagnose_benchmark(
                chosen,
                root,
                run_baselines=baselines,
                episode_limit=episode_limit,
                workers=workers,
            )
            for chosen in targets
        ]
    if resolved_fmt == "json":
        rendered = json.dumps([p.model_dump(mode="json") for p in profiles], indent=2) + "\n"
    else:
        rendered = audit.format_diagnostics_markdown(profiles) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        typer.echo(f"diagnosed {len(profiles)} benchmark(s) -> {out}")
    else:
        typer.echo(rendered, nl=False)


@app.command("verify")
def cmd_verify(
    specs: str = typer.Argument("all", help="'all', '@suite[:level]', suite file (`.yaml`/`.json`), or comma-separated benchmark names."),
    require_data: bool = typer.Option(False, "--require-data", help="Fail if any selected benchmark is not ingested under --data."),
    e2e: bool = typer.Option(True, "--e2e/--no-e2e", help="Run mini E2E portfolio, grading, GradeBook, and compare checks when data exists."),
    limit: int = typer.Option(3, "--limit", min=1, help="Cases per benchmark sampled for E2E verification."),
    workers: int = typer.Option(4, "--workers", min=1, help="Concurrent workers for E2E verification."),
    fmt: str = typer.Option("markdown", "--format", help="Output format: 'markdown' or 'json'."),
    data: Path | None = DATA,
) -> None:
    """Verify benchmark adapters against BenchRunner metadata, role-guard, dataset, and E2E invariants."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("markdown", "json"):
        raise typer.BadParameter(f"--format must be 'markdown' or 'json', got {fmt!r}")
    root = _data_root(data)
    targets = [item.benchmark for item in _resolve_cli_specs(specs)]
    reports = [
        conformance.verify_benchmark(
            chosen,
            root,
            run_e2e=e2e,
            require_data=require_data,
            sample_limit=limit,
            workers=workers,
        )
        for chosen in targets
    ]
    if resolved_fmt == "json":
        typer.echo(json.dumps([r.model_dump(mode="json") for r in reports], indent=2))
    else:
        typer.echo(conformance.format_conformance_markdown(reports))
    raise typer.Exit(0 if all(r.passed for r in reports) else 1)


@app.command("pin")
def cmd_pin(
    url: str = typer.Argument(..., help="Upstream source URL to stream and compute exact SHA-256 and byte size."),
    file: str = typer.Option("", "--file", help="Override local filename in the emitted Source(...) snippet."),
    gated: bool = typer.Option(False, "--gated", help="Mark the emitted Source(...) snippet with gated=True."),
    fmt: str = typer.Option("snippet", "--format", help="Output format: 'snippet' or 'json'."),
) -> None:
    """Stream a remote URL, compute its exact SHA-256 and byte size, and emit a ready-to-paste Source(...) snippet."""
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in ("snippet", "json"):
        raise typer.BadParameter(f"--format must be 'snippet' or 'json', got {fmt!r}")
    try:
        src, byte_size = dataset.pin_source_url(url, filename=file, gated=gated)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    except (httpx.HTTPError, Misconfigured) as exc:
        typer.echo(f"pin failed for {url}: {exc}", err=True)
        raise typer.Exit(1) from None
    if resolved_fmt == "json":
        payload: dict[str, Any] = {"file": src.file, "url": src.url, "sha256": src.sha256, "bytes": byte_size}
        if src.gated:
            payload["gated"] = True
        typer.echo(_safe_json_dumps(payload))
    else:
        typer.echo(dataset.format_source_snippet(src, byte_size, gated=src.gated))


@app.command("autopsy")
def cmd_autopsy(
    run_dir: Path = typer.Argument(..., help="Benchmark run directory (containing run.json)."),
    case: str = typer.Argument(..., help="Case id to inspect."),
    data: Path | None = DATA,
) -> None:
    """Inspect one trial line by line: ground truth, output, grade, and exchanges."""
    root = _data_root(data)
    header = json.loads((run_dir / benchmark.HEADER).read_text(encoding="utf-8"))
    chosen = _benchmark(header["benchmark"], module=header.get("module"))
    typer.echo(benchmark.autopsy(chosen, root / chosen.name, run_dir, case))
