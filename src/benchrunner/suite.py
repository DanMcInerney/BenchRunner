"""Declarative YAML/JSON Frankenstein benchmark suites.

A `SuiteConfig` combines any subset of cases, filters, sampling/stratification rules,
per-benchmark concurrency caps, resource pools, auxiliary LLM roles (OpenAI, Anthropic,
Gemini, or Claude Code CLI), repeat counts, and external `pkg.mod:ATTR` benchmarks.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import json
import os
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import MODEL_TIMEOUT_S, Misconfigured, ModelClient, canonical_json

if TYPE_CHECKING:
    from .benchmark import Benchmark, Selection
    from .dataset import Case
    from .resources import ReplicaPool

SplitSpec = Literal["dev", "heldout", "vault", "all"]
SampleSpec = Literal["head", "random", "stratified"]
ProtocolSpec = Literal["auto", "openai", "anthropic", "gemini", "claude-code"]

SUITE_EXTENSIONS = frozenset({".yaml", ".yml", ".json"})
_SAFE_LLM_KEY_ENVS: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "TOGETHER_API_KEY",
        "GROQ_API_KEY",
        "DEEPSEEK_API_KEY",
        "MISTRAL_API_KEY",
        "XAI_API_KEY",
        "FIREWORKS_API_KEY",
        "AZURE_OPENAI_API_KEY",
    }
)


def _is_standard_llm_key_env(name: str) -> bool:
    return name in _SAFE_LLM_KEY_ENVS or (name.startswith("BENCHRUNNER_") and name.endswith("_API_KEY"))


def _validate_module_spec(spec: str) -> tuple[str, str]:
    if not isinstance(spec, str) or not spec or spec != spec.strip() or ":" not in spec:
        raise ValueError(f"benchmark module spec must use 'pkg.mod:ATTR' format, got {spec!r}")
    mod_name, attr_path = spec.split(":", 1)
    if not mod_name or not attr_path or ":" in attr_path:
        raise ValueError(f"benchmark module spec must use 'pkg.mod:ATTR' format, got {spec!r}")
    if not all(part.isidentifier() for part in mod_name.split(".")):
        raise ValueError(f"invalid Python module path {mod_name!r} in spec {spec!r}")
    if not all(part.isidentifier() for part in attr_path.split(".")):
        raise ValueError(f"invalid attribute path {attr_path!r} in spec {spec!r}")
    return mod_name, attr_path


def load_benchmark_object(spec: str, *, expected_name: str | None = None) -> Benchmark:
    """Import an external `Benchmark` adapter from `'pkg.mod:ATTR'` and verify type and optional name."""
    from .benchmark import Benchmark

    mod_name, attr_path = _validate_module_spec(spec)
    obj: Any = importlib.import_module(mod_name)
    for part in attr_path.split("."):
        if not hasattr(obj, part):
            raise AttributeError(f"module {mod_name!r} has no attribute {attr_path!r}")
        obj = getattr(obj, part)
    if not isinstance(obj, Benchmark):
        raise TypeError(f"external benchmark {spec!r} resolved to {type(obj).__name__}, expected Benchmark")
    if expected_name is not None and obj.name != expected_name:
        raise ValueError(f"external benchmark {spec!r} has name {obj.name!r}, expected {expected_name!r}")
    return obj


class ProviderSpec(BaseModel):
    """Named LLM provider endpoint configuration reusable across suite and slice roles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol: ProtocolSpec = "auto"
    base_url: str = ""
    api_key_env: str = ""
    timeout: float = Field(default=MODEL_TIMEOUT_S, gt=0)
    retries: int = Field(default=2, ge=0)
    extra_headers: dict[str, str] = Field(default_factory=dict)


class RoleSpec(BaseModel):
    """Declarative binding for an auxiliary model role (`judge`, `counterparty`, `user_sim`, etc.)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    provider: str = ""
    protocol: ProtocolSpec = "auto"
    base_url: str = ""
    api_key_env: str = ""
    timeout: float | None = Field(default=None, gt=0)
    retries: int | None = Field(default=None, ge=0)
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_string(cls, raw: Any) -> Any:
        return {"model": raw.strip()} if isinstance(raw, str) else raw

    def to_compact(self) -> str | dict[str, Any]:
        if (
            not self.provider
            and self.protocol == "auto"
            and not self.base_url
            and not self.api_key_env
            and self.timeout is None
            and self.retries is None
            and not self.extra_headers
        ):
            return self.model
        out: dict[str, Any] = {"model": self.model}
        if self.provider:
            out["provider"] = self.provider
        if self.protocol != "auto":
            out["protocol"] = self.protocol
        if self.base_url:
            out["base_url"] = self.base_url
        if self.api_key_env:
            out["api_key_env"] = self.api_key_env
        if self.timeout is not None:
            out["timeout"] = self.timeout
        if self.retries is not None:
            out["retries"] = self.retries
        if self.extra_headers:
            out["extra_headers"] = dict(self.extra_headers)
        return out


class CaseFilter(BaseModel):
    """Declarative case filter applied before sampling/limiting a benchmark slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id_pattern: str = ""
    group: str = ""

    @model_validator(mode="after")
    def _validate_regexes(self) -> CaseFilter:
        for field_name, pat in (("id_pattern", self.id_pattern), ("group", self.group)):
            if pat:
                try:
                    re.compile(pat)
                except re.error as exc:
                    raise ValueError(f"invalid regex for filter.{field_name}: {exc}") from exc
        return self

    def build_predicate(self) -> Callable[[Case], bool]:
        return self

    def __call__(self, case: Case) -> bool:
        return (not self.id_pattern or bool(re.search(self.id_pattern, case.id))) and (
            not self.group or bool(re.search(self.group, case.group))
        )


class BenchmarkSlice(BaseModel):
    """Per-benchmark case selection, stratification, concurrency cap, repeats, and role overrides."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ids: tuple[str, ...] | None = None
    exclude_ids: tuple[str, ...] = ()
    limit: int | None = Field(default=None, ge=0)
    split: SplitSpec | None = None
    repeats: int | None = Field(default=None, ge=1)
    sample: SampleSpec | None = None
    seed: int | None = None
    stratify_by: tuple[str, ...] = ()
    """Optional dotted payload/case fields used as strata when `sample='stratified'`."""
    unique_groups: bool = False
    """When True, draw at most one case per non-empty `case.group` (guarantees DE=1.00 cluster independence)."""
    filter: CaseFilter | None = None
    roles: dict[str, RoleSpec] = Field(default_factory=dict)
    max_parallel: int | None = Field(default=None, ge=1)
    """Optional per-slice concurrency cap overriding `Benchmark.max_parallel` and `ReplicaPool` sizing."""
    timeout: float | None = Field(default=None, gt=0)
    weight: float = Field(default=1.0, ge=0)
    module: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_shorthand(cls, raw: Any) -> Any:
        if raw is None:
            return {}
        if isinstance(raw, bool):
            raise ValueError("benchmark slice cannot be a boolean; use a mapping, integer limit, or list of case IDs")
        if isinstance(raw, int):
            return {"limit": raw}
        if isinstance(raw, (list, tuple)):
            return {"ids": tuple(raw)}
        return raw

    @model_validator(mode="after")
    def _validate_slice(self) -> BenchmarkSlice:
        if self.ids is not None:
            if not self.ids:
                raise ValueError("explicit `ids` list must be non-empty")
            cleaned = [cid.strip() for cid in self.ids]
            if any(not cid for cid in cleaned):
                raise ValueError("case IDs must be non-empty strings")
            if any(raw != clean for raw, clean in zip(self.ids, cleaned, strict=True)):
                raise ValueError("case IDs must not have leading or trailing whitespace")
            if len(set(cleaned)) != len(cleaned):
                raise ValueError("duplicate case IDs in benchmark slice")
            if self.limit is not None and self.limit != 0:
                raise ValueError("specify either `ids` or a positive `limit`, not both")
        if self.module is not None:
            _validate_module_spec(self.module)
        return self

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.ids is not None:
            out["ids"] = list(self.ids)
        elif self.limit is not None:
            out["limit"] = self.limit
        if self.exclude_ids:
            out["exclude_ids"] = list(self.exclude_ids)
        if self.split is not None:
            out["split"] = self.split
        if self.repeats is not None:
            out["repeats"] = self.repeats
        if self.sample is not None:
            out["sample"] = self.sample
        if self.seed is not None:
            out["seed"] = self.seed
        if self.stratify_by:
            out["stratify_by"] = list(self.stratify_by)
        if self.unique_groups:
            out["unique_groups"] = True
        if self.filter is not None:
            out["filter"] = self.filter.model_dump(exclude_defaults=True)
        if self.roles:
            out["roles"] = {k: v.to_compact() for k, v in self.roles.items()}
        if self.max_parallel is not None:
            out["max_parallel"] = self.max_parallel
        if self.timeout is not None:
            out["timeout"] = self.timeout
        if self.weight != 1.0:
            out["weight"] = self.weight
        if self.module is not None:
            out["module"] = self.module
        return out


class SuiteConfig(BaseModel):
    """Saved, shareable definition of a combined Frankenstein multi-benchmark suite."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    name: str = Field(min_length=1)
    description: str = ""
    split: SplitSpec = "dev"
    limit: int = Field(default=10, ge=0)
    repeats: int = Field(default=1, ge=1)
    sample: SampleSpec = "head"
    seed: int = 0
    focal_model: str = ""
    allow_self_judging: bool = False
    resources: str | dict[str, Any] | None = None
    """Optional `ReplicaPool` path or inline mapping (falls back to `$BENCHRUNNER_RESOURCE_POOL`)."""
    providers: dict[str, ProviderSpec] = Field(default_factory=dict)
    roles: dict[str, RoleSpec] = Field(default_factory=dict)
    benchmarks: dict[str, BenchmarkSlice]

    @model_validator(mode="after")
    def _validate_suite(self) -> SuiteConfig:
        if not self.name.strip():
            raise ValueError("suite `name` must be non-empty")
        if not self.benchmarks:
            raise ValueError("suite must include at least one benchmark")
        for rname, rspec in self.roles.items():
            if rspec.provider and rspec.provider not in self.providers:
                raise ValueError(f"suite role {rname!r} references unknown provider {rspec.provider!r}")
        for bname, sl in self.benchmarks.items():
            for rname, rspec in sl.roles.items():
                if rspec.provider and rspec.provider not in self.providers:
                    raise ValueError(f"benchmark {bname!r} role {rname!r} references unknown provider {rspec.provider!r}")
        return self

    def digest(self) -> str:
        return hashlib.sha256(canonical_json(self.model_dump(mode="json")).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"version": self.version, "name": self.name}
        if self.description:
            doc["description"] = self.description
        doc["split"] = self.split
        doc["limit"] = self.limit
        doc["repeats"] = self.repeats
        if self.sample != "head":
            doc["sample"] = self.sample
        if self.seed:
            doc["seed"] = self.seed
        if self.focal_model:
            doc["focal_model"] = self.focal_model
        if self.allow_self_judging:
            doc["allow_self_judging"] = True
        if self.resources is not None:
            doc["resources"] = self.resources
        if self.providers:
            doc["providers"] = {k: v.model_dump(exclude_defaults=True) for k, v in self.providers.items()}
        if self.roles:
            doc["roles"] = {k: v.to_compact() for k, v in self.roles.items()}
        doc["benchmarks"] = {name: sl.to_compact_dict() for name, sl in self.benchmarks.items()}
        return doc

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def save(self, path: str | Path) -> Path:
        dest = Path(path).expanduser()
        suffix = dest.suffix.lower()
        if suffix not in SUITE_EXTENSIONS:
            raise ValueError(f"unsupported suite file extension {dest.suffix!r}; use .yaml, .yml, or .json")
        text = self.to_json() if suffix == ".json" else self.to_yaml()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.part")
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return dest

    @classmethod
    def load(cls, path: str | Path) -> SuiteConfig:
        src = Path(path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"suite file not found: {src}")
        raw_text = src.read_text(encoding="utf-8")
        suffix = src.suffix.lower()
        if suffix == ".json":
            data = json.loads(raw_text)
        elif suffix in (".yaml", ".yml"):
            data = yaml.safe_load(raw_text)
        else:
            raise ValueError(f"unsupported suite file extension {src.suffix!r}; use .yaml, .yml, or .json")
        if not isinstance(data, Mapping):
            raise ValueError(f"suite file {src} must contain a YAML/JSON mapping at top level")
        return cls.model_validate(data)

    def load_resource_pool(
        self,
        *,
        base_dir: Path | None = None,
        override: ReplicaPool | str | Path | Mapping[str, Any] | None = None,
    ) -> tuple[ReplicaPool | None, bool]:
        """Resolve a `ReplicaPool` from CLI override > `self.resources` > `$BENCHRUNNER_RESOURCE_POOL`."""
        from .engine import resolve_resource_pool

        if override is not None:
            return resolve_resource_pool(override, fallback_env=False)
        src: Any = self.resources
        if isinstance(src, str) and src.strip() and not src.strip().startswith(("{", "[")):
            p = Path(src.strip()).expanduser()
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            src = p
        return resolve_resource_pool(src, fallback_env=True)

    @classmethod
    def from_specs(
        cls,
        specs: str,
        registry: Mapping[str, Benchmark],
        suites: Mapping[str, Sequence[str]] | None = None,
        *,
        name: str,
        description: str = "",
        split: SplitSpec | None = None,
        limit: int | None = None,
        repeats: int | None = None,
    ) -> SuiteConfig:
        from .benchmark import resolve_specs

        if (source := suite_file_path(specs)) is not None:
            suite = cls.load(source)
            given = {k: v for k, v in (("split", split), ("limit", limit), ("repeats", repeats)) if v is not None}
            slices = {bname: sl.model_copy(update=dict.fromkeys(given)) for bname, sl in suite.benchmarks.items()}
            return suite.model_copy(update={"name": name, "description": description or suite.description, "benchmarks": slices, **given})
        resolved = resolve_specs(specs, registry, suites)
        split_vals = {item.split for item in resolved if item.split != ""}
        all_have_split = all(item.split != "" for item in resolved)
        default_split: SplitSpec = (
            split
            if split is not None
            else (next(iter(split_vals)) if all_have_split and len(split_vals) == 1 else "dev")  # type: ignore[assignment]
        )
        non_id_limits = [item.limit for item in resolved if item.ids is None]
        default_limit = (
            limit
            if limit is not None
            else (non_id_limits[0] if non_id_limits and None not in non_id_limits and len(set(non_id_limits)) == 1 else 10)  # type: ignore[assignment]
        )
        rep_vals = [item.repeats for item in resolved]
        default_repeats = (
            repeats
            if repeats is not None
            else (rep_vals[0] if rep_vals and all(r > 0 for r in rep_vals) and len(set(rep_vals)) == 1 else 1)
        )
        slices: dict[str, BenchmarkSlice] = {}
        for item in resolved:
            slice_split: SplitSpec | None = (
                item.split  # type: ignore[assignment]
                if (split is None and item.split not in ("", None) and item.split != default_split)
                else None
            )
            slice_repeats = item.repeats if (repeats is None and item.repeats > 0 and item.repeats != default_repeats) else None
            slice_roles = {k: RoleSpec.model_validate(v) for k, v in item.role_specs.items()} if item.role_specs else {}
            common: dict[str, Any] = {
                "exclude_ids": item.exclude_ids,
                "filter": item.filter_fn,
                "split": slice_split,
                "repeats": slice_repeats,
                "roles": slice_roles,
                "max_parallel": item.max_parallel,
                "timeout": item.wall_seconds,
                "weight": item.weight,
                "module": item.module,
                "stratify_by": item.stratify_by,
                "unique_groups": item.unique_groups,
            }
            if item.ids is not None:
                slices[item.benchmark.name] = BenchmarkSlice(ids=tuple(item.ids), **common)
            else:
                slice_limit = item.limit if (limit is None and item.limit is not None and item.limit != default_limit) else None
                slices[item.benchmark.name] = BenchmarkSlice(
                    limit=slice_limit,
                    sample=item.sample if item.sample != "head" else None,
                    seed=item.seed if item.seed else None,
                    **common,
                )
        return cls(name=name, description=description, split=default_split, limit=default_limit, repeats=default_repeats, benchmarks=slices)

    def resolve(self, registry: Mapping[str, Benchmark]) -> list[Selection]:
        """Resolve all slices directly into `Selection`s against `registry` or external `module:` specs."""
        from .benchmark import Selection

        out: list[Selection] = []
        for bname, sl in self.benchmarks.items():
            if sl.module is not None:
                chosen = load_benchmark_object(sl.module, expected_name=bname)
            elif bname in registry:
                chosen = registry[bname]
            else:
                raise KeyError(f"suite {self.name!r} references unknown benchmark {bname!r}; known: {sorted(registry)}")
            eff_split = sl.split if sl.split is not None else self.split
            eff_repeats = sl.repeats if sl.repeats is not None else self.repeats
            eff_limit = 0 if sl.ids is not None else (sl.limit if sl.limit is not None else self.limit)
            eff_sample = sl.sample if sl.sample is not None else self.sample
            eff_seed = sl.seed if sl.seed is not None else self.seed
            merged_role_specs = {**self.roles, **sl.roles}
            out.append(
                Selection(
                    benchmark=chosen,
                    ids=sl.ids,
                    limit=eff_limit,
                    repeats=eff_repeats,
                    split=eff_split,
                    exclude_ids=sl.exclude_ids,
                    sample=eff_sample,
                    seed=eff_seed,
                    stratify_by=sl.stratify_by,
                    unique_groups=sl.unique_groups,
                    filter_fn=sl.filter.build_predicate() if sl.filter is not None else None,
                    max_parallel=sl.max_parallel,
                    wall_seconds=sl.timeout,
                    weight=sl.weight,
                    role_bindings={rname: rspec.model for rname, rspec in merged_role_specs.items()},
                    role_specs=merged_role_specs,
                    module=sl.module,
                )
            )
        return out

    def _effective_role_params(self, spec: RoleSpec) -> tuple[str, str, str, float, int, dict[str, str]]:
        prov = self.providers.get(spec.provider) if spec.provider else None
        protocol = spec.protocol if spec.protocol != "auto" else (prov.protocol if prov else "auto")
        base_url = spec.base_url or (prov.base_url if prov else "")
        api_key_env = spec.api_key_env or (prov.api_key_env if prov else "")
        timeout = spec.timeout if spec.timeout is not None else (prov.timeout if prov else MODEL_TIMEOUT_S)
        retries = spec.retries if spec.retries is not None else (prov.retries if prov else 2)
        headers = {**(prov.extra_headers if prov else {}), **spec.extra_headers}
        return protocol, base_url, api_key_env, timeout, retries, headers

    @contextlib.contextmanager
    def open_role_clients(
        self,
        selections: Sequence[Selection],
        *,
        cli_role_bindings: Mapping[str, str] | None = None,
        cli_base_url: str = "",
        cli_api_key_env: str | None = None,
        trust_suite_endpoints: bool = False,
        allowed_key_envs: Sequence[str] | frozenset[str] | set[str] | None = None,
    ) -> Iterator[tuple[dict[str, ModelClient] | None, list[Selection]]]:
        """Validate YAML credential safety and delegate role client opening to `roles.open_role_clients`."""
        from . import roles as roles_mod

        needed_by_bench = {sel.benchmark.name: {r.name for r in sel.benchmark.roles} for sel in selections}
        all_needed = {r for rs in needed_by_bench.values() for r in rs}
        if not all_needed:
            yield None, list(selections)
            return

        explicit_allowed = frozenset(allowed_key_envs or ())
        cli_map = dict(cli_role_bindings or {})

        def _to_binding(spec: RoleSpec, *, from_cli: bool = False) -> roles_mod.RoleBinding:
            protocol, yaml_base_url, yaml_key_env, timeout, retries, headers = self._effective_role_params(spec)
            eff_env = (cli_api_key_env or "") if from_cli else (yaml_key_env or cli_api_key_env or "")
            eff_url = cli_base_url if from_cli else (yaml_base_url or cli_base_url)
            eff_proto = roles_mod.infer_protocol(spec.model, eff_url) if protocol == "auto" else protocol
            if not from_cli and eff_proto != "claude-code":
                if yaml_base_url and not roles_mod.is_official_endpoint(eff_proto, yaml_base_url) and not trust_suite_endpoints:
                    raise Misconfigured(
                        f"suite YAML defines custom base_url {yaml_base_url!r} for role {spec.model!r}; "
                        "pass --trust-suite (or trust_suite_endpoints=True) to authorize sending credentials to non-official endpoints"
                    )
                if yaml_key_env and not _is_standard_llm_key_env(yaml_key_env) and yaml_key_env not in explicit_allowed and not trust_suite_endpoints:
                    raise Misconfigured(
                        f"suite YAML references non-standard api_key_env {yaml_key_env!r} for role {spec.model!r}; "
                        f"pass --allow-role-env {yaml_key_env} or --trust-suite to authorize reading it"
                    )
            return roles_mod.RoleBinding(
                model=spec.model,
                protocol=eff_proto,
                base_url="" if eff_proto == "claude-code" else eff_url,
                api_key_env="" if eff_proto == "claude-code" else eff_env,
                timeout=timeout,
                retries=retries,
                extra_headers=headers,
                allow_default_key_on_custom_url=from_cli or trust_suite_endpoints,
            )

        bindings: dict[str, roles_mod.RoleBinding] = {}
        global_keys: list[str] = []
        slice_keys: dict[str, list[tuple[str, str]]] = {}

        for rname, rspec in self.roles.items():
            if rname in all_needed and rname not in cli_map:
                bindings[rname] = _to_binding(rspec)
                global_keys.append(rname)
        for rname, model_id in cli_map.items():
            if rname in all_needed:
                bindings[rname] = _to_binding(RoleSpec(model=model_id), from_cli=True)
                global_keys.append(rname)
        for sel in selections:
            bname = sel.benchmark.name
            sl = self.benchmarks.get(bname)
            needed = needed_by_bench[bname]
            if sl is not None and sl.roles and needed:
                for rname, rspec in sl.roles.items():
                    if rname in needed and rname not in cli_map:
                        qkey = f"__slice__:{bname}:{rname}"
                        bindings[qkey] = _to_binding(rspec)
                        slice_keys.setdefault(bname, []).append((rname, qkey))

        with roles_mod.open_role_clients(bindings) as opened:
            global_clients = {rname: opened[rname] for rname in global_keys if rname in opened}
            updated_selections: list[Selection] = []
            for sel in selections:
                if pairs := slice_keys.get(sel.benchmark.name):
                    slice_clients = {rname: opened[qkey] for rname, qkey in pairs if qkey in opened}
                    if slice_clients:
                        sel = dataclasses.replace(sel, role_clients={**(sel.role_clients or {}), **slice_clients})
                updated_selections.append(sel)
            yield (global_clients or None), updated_selections

    def to_selections(
        self,
        data_root: Path,
        out_dir: Path,
        *,
        registry: Mapping[str, Benchmark] | None = None,
        split: SplitSpec | None = None,
        limit: int | None = None,
        repeats: int | None = None,
        baseline: str = "",
        solver_name: str = "",
        config_digest: str = "",
        focal_model: str = "",
        role_bindings: Mapping[str, str] | None = None,
        allow_self_judging: bool | None = None,
    ) -> list[Selection]:
        from .benchmark import bind_selections
        from .sets import BENCHMARKS

        reg = BENCHMARKS if registry is None else registry
        return bind_selections(
            self.resolve(reg),
            data_root,
            out_dir,
            split=split,
            limit=limit,
            repeats=repeats,
            default_split=self.split,
            default_limit=self.limit,
            default_repeats=self.repeats,
            baseline=baseline,
            solver_name=solver_name,
            config_digest=config_digest or self.digest(),
            focal_model=focal_model or self.focal_model,
            role_bindings=role_bindings,
            allow_self_judging=self.allow_self_judging if allow_self_judging is None else allow_self_judging,
        )


def suite_file_path(spec: str) -> Path | None:
    cleaned = spec.strip()
    if not cleaned or "," in cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    return candidate if candidate.suffix.lower() in SUITE_EXTENSIONS else None


__all__ = [
    "SUITE_EXTENSIONS",
    "BenchmarkSlice",
    "CaseFilter",
    "ProviderSpec",
    "RoleSpec",
    "SuiteConfig",
    "load_benchmark_object",
    "suite_file_path",
]
