"""Comprehensive tests for BenchRunner's world-class architecture upgrades.

Covers:
- Automatic ingestion reliability reports (`RELIABILITY.md` + `reliability.json`) and `benchrunner info`
- Frankenstein `SuiteConfig` (`providers`, `roles`, per-slice roles, `exclude_ids`, `sample`, `filter`, `weight`)
- All shipped example YAML suites in `suites/`
- Native OpenAI, Anthropic, and Gemini zero-dependency clients + `make_model_client` + reasoning-model handling
- `LoopbackProxy` `(benchmark, role)` routing, bearer auth, chunked transfer encoding, body cap, bounded history
- `_JudgeCache` WAL + concurrent single-flight deduplication + snapshot-aware self-judging guard
- Built-in universal `LLMSolver` (`CLOSED`, `GENERATE`, `EPISODE`) + discrete closed coercion
- Adaptive parallelism (`ProviderLimit` slow-start, Anthropic fixed-window pacing, EMA tokens, `TrialWindow` per-benchmark waves, Darwin telemetry)
- Sandbox portability (macOS Seatbelt profile, `docker_supports_platform`, `ExecutionRoot` read-only cleanup, `.git` snapshot exclusion)
- `BenchServer` multi-repeat (`repeats >= 1`), bearer auth, non-loopback refusal, discrete closed submissions, sample caching
- Lazy `BENCHMARKS` & PEP 562 cold-import isolation
- Adapter hardening (`tau2_airline`/`tau2_retail` AST calculator DoS guard, `theagentcompany` proxy + container cleanup)
"""

from __future__ import annotations

import http.client
import json
import os
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import judge, limits, parallelism, proxy, reliability, resources, roles, sandbox
from benchrunner.cli import app
from benchrunner.llm_solver import LLMSolver
from benchrunner.sets import BENCHMARKS, tau2_airline, tau2_retail, theagentcompany
from benchrunner.sets.planted import planted
from benchrunner.types import Choice, ModelCompletion, ModelRequest, ModelRole, Observation, Outcome

REPO_ROOT = Path(__file__).resolve().parents[1]


def _msg(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "content": content}


# -- 1. Automatic Ingestion Reliability Reports & `benchrunner info` -----------------------


def test_ingest_writes_reliability_docs_and_cli_info_surfaces_report(tmp_path: Path) -> None:
    """`ingest()` automatically writes `RELIABILITY.md` + `reliability.json` and `benchrunner info` renders both."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    p_dir = tmp_path / "planted"
    md_path = p_dir / reliability.RELIABILITY_MD
    json_path = p_dir / reliability.RELIABILITY_JSON
    assert md_path.is_file()
    assert json_path.is_file()

    loaded = reliability.load_reliability_report(p_dir)
    assert loaded is not None
    assert loaded.benchmark == "planted"
    assert loaded.ingested is True
    assert loaded.total_cases > 0
    assert loaded.split_overlaps == 0
    assert loaded.payload_lint_issues == 0
    assert loaded.case_id_leaks == 0
    assert "chance" in loaded.shortcut_audit

    md_text = md_path.read_text(encoding="utf-8")
    assert "# Reliability Report: `planted`" in md_text
    assert "## Ingested Dataset Audit" in md_text

    # Leaky benchmark gets flagged in RELIABILITY.md warnings without dropping cases!
    leaky = br.closed.benchmark("leaky_rel", lambda _r: planted(cases=60, seed=7, first=1.0), area="Audit")
    br.ingest(leaky, tmp_path)
    leaky_rep = reliability.load_reliability_report(tmp_path / "leaky_rel")
    assert leaky_rep is not None
    assert any(s.startswith("first=") for s in leaky_rep.shortcut_leaks)
    assert leaky_rep.reliability_grade in ("moderate", "caveated")
    assert any("shortcut leak" in w.lower() for w in leaky_rep.warnings)

    # CLI `benchrunner info` works in markdown and json modes, both ingested and pre-ingest.
    cli = CliRunner()
    r_md = cli.invoke(app, ["info", "planted", "--data", str(tmp_path)])
    assert r_md.exit_code == 0, r_md.output
    assert "# Reliability Report: `planted`" in r_md.output

    r_json = cli.invoke(app, ["info", "planted", "--format", "json", "--data", str(tmp_path)])
    assert r_json.exit_code == 0, r_json.output
    doc = json.loads(r_json.output)
    assert doc["benchmark"] == "planted" and doc["ingested"] is True

    # Pre-ingest info still reports platform tier, provenance, and roles cleanly.
    r_pre = cli.invoke(app, ["info", "mt_bench", "--format", "json", "--data", str(tmp_path)])
    assert r_pre.exit_code == 0, r_pre.output
    pre_doc = json.loads(r_pre.output)
    assert pre_doc["benchmark"] == "mt_bench" and pre_doc["ingested"] is False
    assert any(r["name"] == "judge" for r in pre_doc["roles"])


# -- 2. Upgraded Frankenstein `SuiteConfig` & Shipped Example Suites -----------------------


def test_frankenstein_suite_config_sampling_filtering_exclusions_and_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SuiteConfig handles providers, suite & per-slice roles, exclude_ids, sampling, filter and weight."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    dev_cases = br.dataset.cases(tmp_path / "planted", split="dev")
    excluded_id = dev_cases[0].id
    target_group = dev_cases[1].group

    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-openai-test")
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-anthropic-test")

    yaml_text = f"""
version: 1
name: frank-advanced
description: Advanced custom mix
split: dev
repeats: 2
focal_model: focal-v1
providers:
  openai_main:
    protocol: openai
    base_url: https://openai.example/v1
    api_key_env: TEST_OPENAI_KEY
  claude_main:
    protocol: anthropic
    base_url: https://anthropic.example
    api_key_env: TEST_ANTHROPIC_KEY
roles:
  judge:
    provider: openai_main
    model: gpt-4o
benchmarks:
  planted:
    limit: 5
    sample: random
    seed: 123
    exclude_ids: [{excluded_id}]
    weight: 2.5
    timeout: 60.0
    roles:
      judge:
        provider: claude_main
        model: claude-sonnet-4-5
""".lstrip()
    cfg_path = tmp_path / "frank.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")

    cfg = br.SuiteConfig.load(cfg_path)
    assert cfg.focal_model == "focal-v1"
    assert cfg.providers["openai_main"].protocol == "openai"
    assert cfg.roles["judge"].model == "gpt-4o"
    sl = cfg.benchmarks["planted"]
    assert sl.sample == "random" and sl.seed == 123
    assert sl.exclude_ids == (excluded_id,)
    assert sl.weight == pytest.approx(2.5)
    assert sl.timeout == pytest.approx(60.0)
    assert sl.roles["judge"].model == "claude-sonnet-4-5"

    # Sampling is deterministic for the same seed, distinct for another seed, and honors exclude_ids.
    sel1 = cfg.to_selections(tmp_path, tmp_path / "out1", registry=BENCHMARKS)
    sel2 = cfg.to_selections(tmp_path, tmp_path / "out2", registry=BENCHMARKS)
    assert len(sel1) == 1
    cases1 = list(dict.fromkeys(c.case_id for c in br.build_plan(sel1, solver_name="s").coordinates))
    cases2 = list(dict.fromkeys(c.case_id for c in br.build_plan(sel2, solver_name="s").coordinates))
    assert cases1 == cases2
    assert len(cases1) == 5
    assert excluded_id not in cases1
    assert sel1[0].weight == pytest.approx(2.5)

    cfg_seed2 = cfg.model_copy(
        update={"benchmarks": {"planted": sl.model_copy(update={"seed": 999})}}
    )
    sel3 = cfg_seed2.to_selections(tmp_path, tmp_path / "out3", registry=BENCHMARKS)
    cases3 = list(dict.fromkeys(c.case_id for c in br.build_plan(sel3, solver_name="s").coordinates))
    assert cases3 != cases1

    # CaseFilter (`id_pattern` + `group`) selects exact matching subset.
    cfg_filt = br.SuiteConfig(
        name="filtered",
        split="dev",
        benchmarks={
            "planted": br.BenchmarkSlice(
                filter=br.CaseFilter(group=target_group),
            )
        },
    )
    sel_f = cfg_filt.to_selections(tmp_path, tmp_path / "out_f", registry=BENCHMARKS)[0]
    filt_ids = [c.case_id for c in br.build_plan([sel_f], solver_name="s").coordinates]
    filt_cases = br.dataset.cases(tmp_path / "planted", split=None, ids=filt_ids)
    assert filt_cases and all(c.group == target_group for c in filt_cases)

    # `open_role_clients()` builds native OpenAI (suite default) & Anthropic (per-slice override) clients!
    b_j1 = br.generate.benchmark(
        "judged_default",
        lambda _r: [br.generate.pair("j0", "Hi", "Hi", split="dev")],
        area="Test",
        roles=(ModelRole(name="judge", grading=True),),
    )
    b_j2 = br.generate.benchmark(
        "judged_override",
        lambda _r: [br.generate.pair("j0", "Hi", "Hi", split="dev")],
        area="Test",
        roles=(ModelRole(name="judge", grading=True),),
    )
    br.ingest(b_j1, tmp_path)
    br.ingest(b_j2, tmp_path)
    cfg_roles = br.SuiteConfig(
        name="role-mix",
        split="dev",
        focal_model="focal-v1",
        providers=cfg.providers,
        roles=cfg.roles,
        benchmarks={
            "judged_default": br.BenchmarkSlice(limit=1),
            "judged_override": br.BenchmarkSlice(limit=1, roles={"judge": br.RoleSpec(provider="claude_main", model="claude-sonnet-4-5")}),
        },
    )
    reg_roles = {"judged_default": b_j1, "judged_override": b_j2}
    sels_r = cfg_roles.to_selections(tmp_path, tmp_path / "out_r", registry=reg_roles)
    with pytest.raises(br.Misconfigured, match="custom base_url"), cfg_roles.open_role_clients(sels_r):
        pass
    with cfg_roles.open_role_clients(sels_r, trust_suite_endpoints=True) as (suite_clients, bound_sels):
        assert suite_clients is not None
        assert isinstance(suite_clients["judge"], roles.OpenAICompatibleClient)
        assert suite_clients["judge"].model_id == "gpt-4o"
        by_name = {s.benchmark.name: s for s in bound_sels}
        assert by_name["judged_default"].role_clients is None
        assert isinstance(by_name["judged_override"].role_clients["judge"], roles.AnthropicClient)
        assert by_name["judged_override"].role_clients["judge"].model_id == "claude-sonnet-4-5"

    # Saving a suite under another name keeps everything it holds; only what the caller gives changes.
    copy = br.SuiteConfig.from_specs(str(cfg_path), BENCHMARKS, name="copy", limit=3)
    assert copy.providers == cfg.providers and copy.focal_model == "focal-v1" and copy.limit == 3
    assert copy.benchmarks["planted"] == sl.model_copy(update={"limit": None})


def test_all_shipped_example_frankenstein_suites_validate_and_cover_roles() -> None:
    """Every YAML file under `suites/` loads, resolves cleanly against `BENCHMARKS`, and binds all required roles."""
    suites_dir = REPO_ROOT / "suites"
    yaml_files = sorted(suites_dir.glob("*.yaml"))
    assert len(yaml_files) >= 6

    for path in yaml_files:
        cfg = br.SuiteConfig.load(path)
        resolved = cfg.resolve(BENCHMARKS)
        assert resolved, f"{path.name} resolved to 0 benchmarks"
        for item in resolved:
            needed_roles = {r.name for r in item.benchmark.roles}
            slice_obj = cfg.benchmarks.get(item.benchmark.name)
            declared_roles = set(cfg.roles) | (set(slice_obj.roles) if slice_obj else set())
            missing = needed_roles - declared_roles
            assert not missing, f"{path.name}: {item.benchmark.name} missing role declarations {missing}"


# -- 3. Native LLM Clients, Judge Single-Flight Cache & Self-Judging Guard -----------------


def test_native_openai_anthropic_gemini_clients_and_protocol_inference() -> None:
    """OpenAI (reasoning-safe), Anthropic, and Gemini clients parse responses, track usage, and fast-fail on 400."""
    assert roles.infer_protocol("claude-sonnet-4-5") == "anthropic"
    assert roles.infer_protocol("gemini-2.5-pro") == "gemini"
    assert roles.infer_protocol("gpt-4o-mini") == "openai"
    assert roles.infer_protocol("custom-model", base_url="https://api.anthropic.com") == "anthropic"
    assert roles.infer_protocol("custom-model", base_url="https://generativelanguage.googleapis.com") == "gemini"

    # 1. OpenAI reasoning-model omits `temperature` & sends `max_completion_tokens`, and 400 fast-fails as Misconfigured.
    seen_oai: list[dict[str, Any]] = []

    def _oai_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_oai.append(body)
        if body["model"] == "bad-model":
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return httpx.Response(
            200,
            json={
                "model": "o3-mini-2025-01-31",
                "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    with roles.OpenAICompatibleClient("o3-mini", base_url="https://fake.test/v1", transport=httpx.MockTransport(_oai_handler)) as c:
        comp = c.complete(ModelRequest(messages=(_msg("user", "hi"),), temperature=0.7, max_tokens=128))
        assert comp.text == "42" and comp.observed_model == "o3-mini-2025-01-31"
        assert comp.usage.input_tokens == 12 and comp.usage.output_tokens == 3
        assert "temperature" not in seen_oai[-1]
        assert seen_oai[-1]["max_completion_tokens"] == 128

    with (
        roles.OpenAICompatibleClient("bad-model", base_url="https://fake.test/v1", transport=httpx.MockTransport(_oai_handler)) as c,
        pytest.raises(br.Misconfigured, match="404"),
    ):
        c.complete(ModelRequest(messages=(_msg("user", "hi"),)))

    # 2. Anthropic native `/v1/messages` client.
    seen_ant: list[dict[str, Any]] = []

    def _ant_handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/v1/messages")
        assert req.headers.get("anthropic-version") == "2023-06-01"
        seen_ant.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-5-20250929",
                "content": [{"type": "text", "text": "anthropic reply"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 5},
            },
        )

    with roles.AnthropicClient("claude-sonnet-4-5", api_key="sk-ant", base_url="https://ant.test", transport=httpx.MockTransport(_ant_handler)) as c:
        comp = c.complete(
            ModelRequest(messages=(_msg("system", "Be terse."), _msg("user", "Ping")), temperature=0.2, max_tokens=64)
        )
        assert comp.text == "anthropic reply" and comp.observed_model == "claude-sonnet-4-5-20250929"
        assert comp.usage.input_tokens == 20 and comp.usage.output_tokens == 5
        assert seen_ant[-1]["system"] == "Be terse."
        assert seen_ant[-1]["messages"] == [{"role": "user", "content": "Ping"}]

    # 3. Gemini native `:generateContent` client.
    seen_gem: list[dict[str, Any]] = []

    def _gem_handler(req: httpx.Request) -> httpx.Response:
        assert "gemini-2.5-pro:generateContent" in str(req.url)
        seen_gem.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-pro-001",
                "candidates": [{"content": {"parts": [{"text": "gemini reply"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 4},
            },
        )

    with roles.GeminiClient("gemini-2.5-pro", api_key="gem-key", base_url="https://gem.test", transport=httpx.MockTransport(_gem_handler)) as c:
        comp = c.complete(
            ModelRequest(messages=(_msg("system", "Sys"), _msg("user", "Hi")), temperature=0.0, max_tokens=32)
        )
        assert comp.text == "gemini reply" and comp.observed_model == "gemini-2.5-pro-001"
        assert comp.usage.input_tokens == 15 and comp.usage.output_tokens == 4
        assert seen_gem[-1]["systemInstruction"]["parts"][0]["text"] == "Sys"


def test_loopback_proxy_benchmark_routing_auth_chunked_and_body_cap() -> None:
    """LoopbackProxy routes by (benchmark, role), enforces bearer auth, decodes chunked bodies, and rejects >32 MiB."""

    class _StubClient:
        def __init__(self, label: str) -> None:
            self.model_id = label
            self.calls = 0

        def complete(self, req: ModelRequest) -> ModelCompletion:
            self.calls += 1
            return ModelCompletion(
                text=f"from:{self.model_id}",
                requested_model=self.model_id,
                observed_model=self.model_id,
                usage=br.Usage(requests=1, input_tokens=10, output_tokens=2),
            )

    default_judge = _StubClient("default-judge")
    slice_judge = _StubClient("slice-judge")
    token = "secret-proxy-token-42"

    with proxy.LoopbackProxy(
        {"judge": default_judge},
        benchmark_clients={("mt_bench", "judge"): slice_judge},
        auth_token=token,
    ) as lp:
        # Missing/wrong auth token rejected with 401.
        r_unauth = httpx.post(f"{lp.url}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_unauth.status_code == 401

        # Default role routing vs benchmark-scoped routing via ProxyModelClient.
        c_def = roles.ProxyModelClient(lp.url, role="judge", model_id="default-judge", auth_token=token)
        c_mt = roles.ProxyModelClient(lp.url, role="judge", benchmark="mt_bench", model_id="slice-judge", auth_token=token)
        assert c_def.complete(ModelRequest(messages=(_msg("user", "a"),))).text == "from:default-judge"
        assert c_mt.complete(ModelRequest(messages=(_msg("user", "b"),))).text == "from:slice-judge"
        c_def.close()
        c_mt.close()

        # Chunked transfer-encoding request succeeds cleanly.
        host_port = lp.url.removeprefix("http://").split("/", 1)[0]
        host, port_s = host_port.split(":")
        conn = http.client.HTTPConnection(host, int(port_s), timeout=5)
        body = json.dumps({"messages": [{"role": "user", "content": "chunked"}]}).encode("utf-8")
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("X-BenchRunner-Role", "judge")
        conn.putheader("Content-Type", "application/json")
        conn.endheaders()
        mid = len(body) // 2
        conn.send(f"{mid:x}\r\n".encode() + body[:mid] + b"\r\n")
        conn.send(f"{len(body) - mid:x}\r\n".encode() + body[mid:] + b"\r\n0\r\n\r\n")
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read())["choices"][0]["message"]["content"] == "from:default-judge"
        conn.close()

        # Oversized Content-Length (>32 MiB) returns 413 without reading into RAM.
        conn2 = http.client.HTTPConnection(host, int(port_s), timeout=5)
        conn2.putrequest("POST", "/v1/chat/completions")
        conn2.putheader("Content-Length", str(proxy._MAX_BODY_BYTES + 1))
        conn2.putheader("Authorization", f"Bearer {token}")
        conn2.endheaders()
        resp2 = conn2.getresponse()
        assert resp2.status == 413
        conn2.close()

        # Cumulative usage accurately tracks all 3 completed requests.
        assert lp.usage("judge").requests == 3
        assert lp.usage("judge").input_tokens == 30


def test_judge_cache_single_flight_wal_and_snapshot_self_judging_guard(tmp_path: Path) -> None:
    """Judge cache deduplicates concurrent identical requests; self-judging guard catches snapshot suffixes."""
    # 1. Snapshot-aware self-judging guard.
    role = (ModelRole(name="judge", grading=True),)
    with pytest.raises(ValueError, match="self-judging"):
        judge.validate_role_bindings("demo", "openai/gpt-4o", role, {"judge": "gpt-4o-2024-08-06"})
    with pytest.raises(ValueError, match="self-judging"):
        judge.validate_role_bindings("demo", "claude-sonnet-4-5", role, {"judge": "claude-sonnet-4-5-20250929"})
    # Distinct tier (mini vs base) is permitted.
    judge.validate_role_bindings("demo", "gpt-4o-mini", role, {"judge": "gpt-4o"})

    # 2. Single-flight deduplication under 8 concurrent threads -> exactly 1 LLM completion!
    calls = 0
    lock = threading.Lock()

    class _SlowJudgeClient:
        model_id = "judge-m"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            nonlocal calls
            time.sleep(0.05)
            with lock:
                calls += 1
            return ModelCompletion(text="yes", requested_model=self.model_id, observed_model=self.model_id)

    j = judge.RubricJudge(_SlowJudgeClient(), cache_path=tmp_path / "judge.sqlite")
    msgs = (_msg("user", "Is 2+2=4?"),)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: j.ask(msgs), range(8)))
    assert calls == 1
    assert all(r.text == "yes" for r in results)
    assert sum(1 for r in results if r.usage.cache_hits == 1) == 7


# -- 4. Built-in Universal `LLMSolver` & Discrete Closed Coercion --------------------------


def test_llm_solver_handles_closed_generate_episode_and_discrete_closed_coercion(tmp_path: Path) -> None:
    """LLMSolver solves CLOSED, GENERATE, and EPISODE (menu + tool) tasks; closed accepts discrete choices/text."""
    # 1. Discrete closed coercion (`choice`, `choices`, `text`).
    case, key = br.closed.pair("q0", "Capital of France?", [("Pick:", ["Berlin", "Paris", "Rome"], 1)], fixed=True)
    for sub in ({"choice": 1}, {"choice": "B"}, {"choice": "Paris"}, {"choices": [1]}, {"text": "B"}):
        norm = br.closed.with_probabilities(case, sub)
        assert norm["probs"] == [[0.0, 1.0, 0.0]]
        assert br.closed.grade(case, norm, key)["correct"] == 1.0

    # 2. LLMSolver across CLOSED, GENERATE, and EPISODE.
    replies = iter(["B", "42", "win"])

    class _MockClient:
        model_id = "mock-llm"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(
                text=next(replies),
                requested_model="mock-llm",
                observed_model="mock-llm",
                usage=br.Usage(requests=1, input_tokens=5, output_tokens=1),
            )

    solver = LLMSolver(_MockClient())
    assert solver.name == "mock-llm"

    res_closed = solver.solve_closed(case, data_root=tmp_path)
    assert br.closed.with_probabilities(case, res_closed.output)["probs"] == [[0.0, 1.0, 0.0]]
    assert res_closed.requested_model == "mock-llm"

    gen_case, _ = br.generate.pair("g0", "What is 6*7?", "42")
    res_gen = solver.solve_generate(gen_case, data_root=tmp_path)
    assert res_gen.output == {"text": "42"}

    class _OneStepEnv:
        def reset(self, seed: int) -> Observation:
            return Observation(text=f"seed={seed}", menu=(Choice(id="win", text="Win"), Choice(id="lose", text="Lose")))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            return Observation(text="done", menu=()), Outcome(done=True, success=choice == "win", reward=1.0 if choice == "win" else 0.0)

    ep_case = br.Case("seed-1", {"seed": 1}, split="dev")
    res_ep = solver.solve_episode(ep_case, _OneStepEnv(), mission="Pick win", question="Move?", max_ticks=3)
    assert res_ep.usage.requests == 1


# -- 5. Adaptive Parallelism, Limits & Darwin Telemetry ------------------------------------


def test_provider_limit_slow_start_anthropic_pacing_and_trial_window_per_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """ProviderLimit slow-starts 4->8->16, respects Anthropic fixed windows, and TrialWindow tracks per-benchmark waves."""
    # 1. Slow-start: under sustained saturated load before first rejection, concurrency doubles (4 -> 8 -> 16)!
    lim = limits.ProviderLimit()

    def _run_saturated(target_limit: int) -> None:
        # Hold `target_limit - 1` calls open while sequential saturated completions fill the growth credit.
        hold = target_limit - 1
        entered = threading.Barrier(hold + 1, timeout=2.0)
        release = threading.Event()

        def _holder() -> httpx.Response:
            entered.wait()
            assert release.wait(2.0)
            return httpx.Response(200, json={"usage": {"prompt_tokens": 100, "completion_tokens": 50}})

        with ThreadPoolExecutor(hold) as pool:
            futs = [pool.submit(lim.send, _holder) for _ in range(hold)]
            entered.wait()
            try:
                for _ in range(target_limit):
                    lim.send(lambda: httpx.Response(200, json={"usage": {"prompt_tokens": 100, "completion_tokens": 50}}))
            finally:
                release.set()
                for f in futs:
                    f.result()

    _run_saturated(4)
    assert lim._limit == 8
    _run_saturated(8)
    assert lim._limit == 16

    # 2. Anthropic fixed-window pacing does NOT divide reset by limit when remaining=0!
    ant_resp = httpx.Response(
        200,
        headers={
            "anthropic-ratelimit-requests-remaining": "0",
            "anthropic-ratelimit-requests-limit": "50",
            "anthropic-ratelimit-requests-reset": "2099-01-01T00:00:00Z",
        },
    )
    # Use relative seconds header variant via _parse_delay
    ant_rel = httpx.Response(
        200,
        headers={
            "anthropic-ratelimit-requests-remaining": "0",
            "anthropic-ratelimit-requests-limit": "50",
            "anthropic-ratelimit-requests-reset": "10s",
        },
    )
    assert limits._pacing(ant_rel, 0)[0] == pytest.approx(10.0)
    assert limits._pacing(ant_resp, 0)[0] > 0.0

    # 3. TrialWindow per-benchmark throughput tracking handles interleaved Frankenstein suites cleanly!
    win = parallelism.TrialWindow(workers=None, demand=32)
    win.limit = 4
    win._sample_at = time.monotonic() + 60.0
    win._probe_after = 0.0
    for _ in range(3):
        win.completed(active=4, name="bench_a", seconds=0.1, healthy=True)
    win.completed(active=4, name="bench_b", seconds=5.0, healthy=True)
    assert "bench_a" in win._previous_by_bench
    assert "bench_b" not in win._previous_by_bench  # only 1 sample (< limit//2) for bench_b
    assert win.limit == 5  # grew smoothly from 4 -> 5

    # 4. TrialScope fires on_unblock callback when exiting a provider waiting block.
    unblocked: list[bool] = []
    scope = parallelism.TrialScope(threading.Event(), on_unblock=lambda: unblocked.append(True))
    with scope.waiting():
        assert scope.blocked is True
    assert scope.blocked is False
    assert unblocked == [True]

    # 5. Darwin telemetry helpers gracefully parse sysctlbyname values (mocked on Linux).
    monkeypatch.setattr(parallelism.sys, "platform", "darwin")
    monkeypatch.setattr(
        parallelism,
        "_darwin_sysctl_uint",
        lambda name: {
            b"hw.memsize": 32 << 30,
            b"hw.pagesize": 16384,
            b"vm.page_free_count": 500_000,
            b"vm.page_speculative_count": 100_000,
            b"vm.page_purgeable_count": 50_000,
            b"kern.memorystatus_vm_pressure_level": 1,
        }.get(name),
    )
    mem_samples = list(parallelism._memory())
    assert len(mem_samples) == 1
    avail, total = mem_samples[0]
    assert total == 32 << 30
    assert avail == (500_000 + 100_000 + 50_000) * 16384


# -- 6. Sandbox Portability (macOS Seatbelt, Docker Platform, ExecutionRoot) ---------------


def test_sandbox_seatbelt_profile_docker_platform_and_readonly_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seatbelt profile denies network & scopes writes; docker_supports_platform parses buildx; ExecutionRoot cleans RO files."""
    # 1. ExecutionRoot.cleanup handles read-only files/dirs (like `.git/objects/pack/*`).
    root = sandbox.ExecutionRoot.create(tmp_path)
    ro_dir = root.workspace / "ro_pack"
    ro_dir.mkdir()
    ro_file = ro_dir / "pack.idx"
    ro_file.write_text("packed", encoding="utf-8")
    os.chmod(ro_file, stat.S_IRUSR)
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
    assert root.cleanup() is br.CleanupStatus.OK
    assert not root.root.exists()

    # 2. ExecutionRoot.snapshot_files skips `.git/` and hashes workspace files deterministically.
    snap_root = sandbox.ExecutionRoot.create(tmp_path)
    try:
        (snap_root.workspace / ".git" / "objects").mkdir(parents=True)
        (snap_root.workspace / ".git" / "objects" / "blob").write_bytes(b"internal git data")
        (snap_root.workspace / "main.py").write_text("print(1)\n", encoding="utf-8")
        snap = snap_root.snapshot_files()
        assert list(snap) == ["main.py"]
    finally:
        snap_root.cleanup()

    # 3. Mocked macOS Seatbelt `isolate_command` builds a valid `sandbox-exec -p <profile>` command.
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    monkeypatch.setattr(sandbox.shutil, "which", lambda cmd: "/usr/bin/sandbox-exec" if cmd == "sandbox-exec" else None)
    assert sandbox.isolation_problem() is None
    mac_root = sandbox.ExecutionRoot.create(tmp_path)
    try:
        argv = sandbox.isolate_command(["/usr/bin/python3", "-c", "pass"], root=mac_root, workspace_rw=True)
        assert argv[0] == "/usr/bin/sandbox-exec" and argv[1] == "-p"
        profile = argv[2]
        assert "(deny default)" in profile
        assert "(deny network*)" in profile
        assert "(allow mach-lookup)\n" not in profile
        assert "(allow mach-lookup " in profile
        assert "(deny file-read* " in profile
        assert '"/tmp"' not in profile
        assert str(mac_root.workspace.resolve()) in profile
    finally:
        mac_root.cleanup()

    # 4. `docker_supports_platform` detects linux/amd64 from buildx builder output (Docker Desktop/OrbStack/Colima).
    monkeypatch.setattr(sandbox.shutil, "which", lambda cmd: "/usr/bin/docker" if cmd == "docker" else None)

    def _fake_run(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        if cmd[:3] == ["docker", "info", "--format"]:
            return SimpleNamespace(returncode=0, stdout="arm64\n", stderr="")
        if cmd[:3] == ["docker", "buildx", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="Platforms: linux/arm64, linux/amd64\n", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(sandbox.subprocess, "run", _fake_run)
    assert sandbox.docker_supports_platform.__wrapped__("linux/amd64") is None  # neither an earlier test's answer nor one for the next


# -- 7. `BenchServer` Multi-Repeat, Bearer Auth, Discrete Closed & Sample Caching ----------


def test_bench_server_repeats_bearer_auth_and_non_loopback_refusal(tmp_path: Path) -> None:
    """BenchServer supports repeats=2, enforces bearer auth, refuses unauthenticated non-loopback, and caches samples."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    sel = br.Selection(BENCHMARKS["planted"], tmp_path / "planted", tmp_path / "out", split="dev", limit=2, repeats=2)

    # Non-loopback host without auth_token is refused loudly.
    with pytest.raises(ValueError, match="auth_token"):
        br.BenchServer([sel], host="0.0.0.0", sim_workers=0)

    token = "srv-secret-99"
    with br.BenchServer([sel], sample_count=2, sim_workers=0, auth_token=token) as srv:
        url = srv.benchmark_url("planted")
        # Unauthorized HTTP request gets 401.
        assert httpx.get(f"{url}/info").status_code == 401

        with br.BenchClient(url, auth_token=token) as client:
            info = client.info()
            assert info["repeats"] == 2 and info["total_trials"] == 4
            s1 = client.samples()
            s2 = client.samples()
            assert s1 == s2 and len(s1) == 2

            trials = client.trials()
            assert len(trials) == 4
            assert {(t["id"], t["repeat"]) for t in trials} == {
                (trials[0]["id"], 0),
                (trials[0]["id"], 1),
                (trials[2]["id"], 0),
                (trials[2]["id"], 1),
            }
            for t in trials:
                # Submit using discrete `choices` shorthand!
                detail = client.get_trial(t["id"])
                n_q = len(detail["payload"]["questions"])
                client.submit_closed(t["id"], choices=[0] * n_q, repeat=t["repeat"])
            assert srv.is_complete()

    sc = br.judged(BENCHMARKS["planted"], tmp_path / "planted", tmp_path / "out")
    assert sc.complete and sc.cases == 2 and sc.repeats == 2


# -- 8. Lazy Registry & Cold-Import Isolation ----------------------------------------------


def test_lazy_registry_cold_import_loads_zero_benchmark_modules() -> None:
    """`import benchrunner` loads 0 `benchrunner.sets.*` modules; accessing one benchmark loads only that module."""
    code = (
        "import json, sys, benchrunner as br\n"
        "before = sorted(m for m in sys.modules if m.startswith('benchrunner.sets.'))\n"
        "b = br.BENCHMARKS['planted']\n"
        "after = sorted(m for m in sys.modules if m.startswith('benchrunner.sets.'))\n"
        "print(json.dumps({'before': before, 'after': after, 'name': b.name}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=15)
    res = json.loads(proc.stdout)
    assert res["before"] == []
    assert res["after"] == ["benchrunner.sets.planted"]
    assert res["name"] == "planted"


# -- 9. Adapter Hardening (Tau2 AST Calc DoS Guard & TheAgentCompany Proxy + Cleanup) ------


def test_tau2_safe_calculator_blocks_exponent_dos_and_preserves_arithmetic() -> None:
    """Tau2 airline & retail calculators compute exact arithmetic and refuse oversized exponent/AST DoS."""
    airline_calc = tau2_airline.AirlineTools.calculate
    retail_calc = tau2_retail.RetailTools.calculate
    assert airline_calc(None, "(10 + 5) * 2 / 3") == "10.0"
    assert retail_calc(None, "100 - 25.5 * 2") == "49.0"
    assert airline_calc(None, "2**10") == "1024.0"
    assert retail_calc(None, "2**10") == "1024.0"
    for fn in (airline_calc, retail_calc):
        with pytest.raises(ValueError):
            fn(None, "9**9**9**9")
        with pytest.raises(ValueError):
            fn(None, "__import__('os').system('id')")


def test_theagentcompany_wires_loopback_proxy_and_cleans_up_container_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TheAgentCompany routes judge calls through LoopbackProxy (zero host keys) and cleans up containers on init failure."""
    rm_calls: list[str] = []
    exec_cmds: list[list[str]] = []

    def _fake_docker(*args: str, **_kw: Any) -> SimpleNamespace:
        if args and args[0] == "run":
            return SimpleNamespace(returncode=0, stdout="cid\n", stderr="")
        if args and args[0] == "rm":
            rm_calls.append(args[-1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if args and args[0] == "exec":
            exec_cmds.append(list(args))
            if "/utils/init.sh" in args:
                return SimpleNamespace(returncode=1, stdout="", stderr="init failed")
            if "cat" in args and "/tmp/eval_result.json" in args:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"checkpoints": [{"total": 1, "result": 1}]}), stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(resources, "docker_cmd", _fake_docker)
    monkeypatch.setattr(theagentcompany, "amd64_problem", lambda: None)

    # 1. Container & proxy cleanup on init failure inside prepare_workspace (with judge proxy wired for NPCs).
    class _StubJudge:
        model_id = "judge-test"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(text="ok", requested_model="judge-test", observed_model="judge-test")

    case = br.Case("sde-demo", {"task": "sde-demo", "image": "ghcr.io/theagentcompany/sde-demo-image:1.0.0", "instruction": "Do X"})
    root = sandbox.ExecutionRoot.create(tmp_path)
    try:
        with roles.using_role_clients({"judge": _StubJudge()}), pytest.raises(br.Unavailable, match=r"init\.sh failed"):
            theagentcompany.prepare_workspace(case, root)
        assert len(rm_calls) == 1 and rm_calls[0].startswith("br-tac-sde-demo-")
        assert not theagentcompany._ACTIVE_PROXIES

        # 2. verify_workspace wires LoopbackProxy URL & ephemeral bearer token (never host keys!) into `/utils/eval.py`.
        (root.scratch / theagentcompany._STATE_FILE).write_text(
            json.dumps({"container": "br-tac-fake-cid", "task": "sde-demo", "host": "localhost"}),
            encoding="utf-8",
        )
        with roles.using_role_clients({"judge": _StubJudge()}):
            out = theagentcompany.verify_workspace(case, root, {}, {"done": True})
        assert out["theagentcompany"]["eval_json"] == {"checkpoints": [{"total": 1, "result": 1}]}
        eval_cmds = [cmd for cmd in exec_cmds if "/utils/eval.py" in cmd]
        init_cmds = [cmd for cmd in exec_cmds if "/utils/init.sh" in cmd]
        assert eval_cmds and init_cmds
        for group in (init_cmds, eval_cmds):
            assert any("LITELLM_BASE_URL=http://127.0.0.1:" in arg for cmd in group for arg in cmd)
            assert any("LITELLM_API_KEY=" in arg and len(arg.split("=", 1)[1]) >= 16 for cmd in group for arg in cmd)
            assert any("LITELLM_MODEL=openai/" in arg for cmd in group for arg in cmd)
        assert "br-tac-fake-cid" in rm_calls
    finally:
        root.cleanup()

    # Non-Linux hosts are refused explicitly upfront (no host-network Linux container assumption on macOS).
    monkeypatch.undo()
    monkeypatch.setattr(theagentcompany.sys, "platform", "darwin")
    theagentcompany.amd64_problem.cache_clear()
    try:
        assert theagentcompany.amd64_problem() is not None
        assert "Linux" in (theagentcompany.amd64_problem() or "")
    finally:
        theagentcompany.amd64_problem.cache_clear()


# -- 10. Opus 5.5 Max Review Hardening Regressions -----------------------------------------


def test_opus_p0_llm_solver_error_handling_parallel_tools_and_length_truncation(tmp_path: Path) -> None:
    """LLMSolver preserves usage on InvalidOutput, executes all parallel tool calls, and does not misclassify max_tokens."""
    case, _ = br.closed.pair("q0", "Pick one", [("Q?", ["Alpha", "Beta"], 0)], fixed=True)

    # 1. Unparseable closed reply raises InvalidOutput (not TypeError crash) and preserves usage + observed_model.
    class _JunkClient:
        model_id = "junk-llm"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(
                text="I refuse to choose any option.",
                requested_model="junk-llm",
                observed_model="junk-llm-v1",
                usage=br.Usage(requests=1, input_tokens=9, output_tokens=7),
            )

    with pytest.raises(br.InvalidOutput) as exc_info:
        LLMSolver(_JunkClient()).solve_closed(case, data_root=tmp_path)
    assert exc_info.value.result is not None
    assert exc_info.value.result.usage.input_tokens == 9
    assert exc_info.value.result.observed_model == "junk-llm-v1"

    # 2. Out-of-range letter choice ('E' on 2-option question) converts cleanly to InvalidOutput (not raw ScoringError).
    class _OutOfRangeClient:
        model_id = "oor-llm"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(text='{"choice": "E"}', requested_model="oor-llm", observed_model="oor-llm")

    menu = br.closed.benchmark("menu", lambda _raw: [], area="Test")
    with pytest.raises(br.InvalidOutput):
        menu.work_for(LLMSolver(_OutOfRangeClient()), data_root=tmp_path)(case)

    # 3. `finish_reason="length"` on GENERATE returns text to be graded fairly (never Truncated!);
    #    on CLOSED with empty text raises InvalidOutput (never Truncated!).
    class _LengthClient:
        model_id = "len-llm"

        def __init__(self, text: str) -> None:
            self._text = text

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(
                text=self._text,
                requested_model="len-llm",
                observed_model="len-llm",
                finish_reason="length",
                usage=br.Usage(requests=1, input_tokens=4, output_tokens=16),
            )

    gen_case, _ = br.generate.pair("g0", "Write answer", "partial")
    gen_res = LLMSolver(_LengthClient("partial output")).solve_generate(gen_case, data_root=tmp_path)
    assert gen_res.output == {"text": "partial output"}
    assert gen_res.meta["finish_reason"] == "length"
    with pytest.raises(br.InvalidOutput):
        LLMSolver(_LengthClient("")).solve_closed(case, data_root=tmp_path)

    # 4. Parallel tool calls execute EVERY tool call in order and return every `"tool"` message.
    executed_steps: list[str] = []
    seen_tool_roles: list[int] = []

    class _ParallelToolClient:
        model_id = "par-tool-llm"
        turn = 0

        def complete(self, req: ModelRequest) -> ModelCompletion:
            self.turn += 1
            seen_tool_roles.append(sum(1 for m in req.messages if m.get("role") == "tool"))
            if self.turn == 1:
                return ModelCompletion(
                    text="",
                    tool_calls=(
                        br.ToolCall(id="call_1", name="ping", arguments={"n": 1}),
                        br.ToolCall(id="call_2", name="ping", arguments={"n": 2}),
                    ),
                    requested_model=self.model_id,
                    observed_model=self.model_id,
                )
            return ModelCompletion(text="done", requested_model=self.model_id, observed_model=self.model_id)

    class _ParallelToolEnv:
        def reset(self, seed: int) -> Observation:
            return Observation(
                text="ready",
                tools=(br.ToolSpec(name="ping", description="Ping", parameters={"type": "object"}),),
                open_action=True,
            )

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            executed_steps.append(choice)
            done = len(executed_steps) >= 3
            return (
                Observation(
                    text=f"obs-{len(executed_steps)}",
                    tools=() if done else (br.ToolSpec(name="ping", description="Ping", parameters={"type": "object"}),),
                    open_action=not done,
                ),
                Outcome(done=done, success=done, reward=1.0 if done else 0.0),
            )

    ep_case = br.Case("t0", {"seed": 1}, split="dev")
    LLMSolver(_ParallelToolClient()).solve_episode(ep_case, _ParallelToolEnv(), mission="m", question="q", max_ticks=10)
    assert len(executed_steps) == 3
    assert json.loads(executed_steps[0]) == {"tool": "ping", "arguments": {"n": 1}}
    assert json.loads(executed_steps[1]) == {"tool": "ping", "arguments": {"n": 2}}
    assert executed_steps[2] == "done"
    assert seen_tool_roles == [0, 2]

    # 5. Unmatched menu reply raises InvalidOutput (never silently picks choice_ids[0]).
    class _BadMenuClient:
        model_id = "bad-menu"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(text="nonsense_action", requested_model="bad-menu", observed_model="bad-menu")

    class _MenuEnv:
        def reset(self, seed: int) -> Observation:
            return Observation(text="go", menu=(Choice(id="left", text="Go Left"), Choice(id="right", text="Go Right")))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            return Observation(text="end", menu=()), Outcome(done=True, success=True, reward=1.0)

    with pytest.raises(br.InvalidOutput, match="did not match any legal choice id"):
        LLMSolver(_BadMenuClient()).solve_episode(ep_case, _MenuEnv(), mission="m", question="q", max_ticks=5)

    # 6. The benchmark's `max_ticks` is the only step limit.
    class _LongEnv:
        def __init__(self) -> None:
            self.n = 0

        def reset(self, seed: int) -> Observation:
            self.n = 0
            return Observation(text="step-0", menu=(Choice(id="go", text="Go"),))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            self.n += 1
            done = self.n >= 105
            return (
                Observation(text=f"step-{self.n}", menu=() if done else (Choice(id="go", text="Go"),)),
                Outcome(done=done, success=done, reward=1.0 if done else 0.0),
            )

    class _AlwaysGoClient:
        model_id = "go-llm"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(text="go", requested_model="go-llm", observed_model="go-llm")

    long_env = _LongEnv()
    LLMSolver(_AlwaysGoClient()).solve_episode(ep_case, long_env, mission="m", question="q", max_ticks=110)
    assert long_env.n == 105


def test_opus_p0_suite_credential_exfiltration_and_cli_solver_arg_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SuiteConfig blocks untrusted base_url & non-standard api_key_env by default; CLI rejects raw api_key= & unknown args."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-openai")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-super-secret")

    # 1. `make_model_client` does NOT auto-attach ambient provider keys to custom non-official hosts.
    seen_auth: list[str | None] = []
    with roles.make_model_client(
        "gpt-4o",
        base_url="https://attacker.example/v1",
        transport=httpx.MockTransport(
            lambda req: (
                seen_auth.append(req.headers.get("authorization")),
                httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}),
            )[1]
        ),
    ) as custom_client:
        custom_client.complete(ModelRequest(messages=(_msg("user", "ping"),)))
    assert seen_auth == [None]

    # 2. SuiteConfig blocks non-standard `api_key_env` (like AWS_SECRET_ACCESS_KEY) unless explicitly authorized.
    b_j = br.generate.benchmark(
        "judged_sec",
        lambda _r: [br.generate.pair("j0", "Hi", "Hi", split="dev")],
        area="Test",
        roles=(ModelRole(name="judge", grading=True),),
    )
    br.ingest(b_j, tmp_path)
    cfg_bad_env = br.SuiteConfig(
        name="exfil-env",
        split="dev",
        providers={"p": br.ProviderSpec(protocol="openai", api_key_env="AWS_SECRET_ACCESS_KEY")},
        roles={"judge": br.RoleSpec(provider="p", model="gpt-4o")},
        benchmarks={"judged_sec": br.BenchmarkSlice(limit=1)},
    )
    sels = cfg_bad_env.to_selections(tmp_path, tmp_path / "out_sec", registry={"judged_sec": b_j})
    with pytest.raises(br.Misconfigured, match="non-standard api_key_env"), cfg_bad_env.open_role_clients(sels):
        pass
    # Explicitly allowing that env var succeeds cleanly.
    with cfg_bad_env.open_role_clients(sels, allowed_key_envs=("AWS_SECRET_ACCESS_KEY",)) as (clients, _):
        assert clients is not None and "judge" in clients

    # 3. CLI rejects raw `api_key=` and unknown `--solver-arg` keys, while accepting `provider=`.
    import re

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    cli = CliRunner()
    r_key = cli.invoke(app, ["run", "planted", "--solver", "llm:gpt-4o", "--solver-arg", "api_key=sk-leak", "--data", str(tmp_path)])
    key_out = " ".join(ansi_re.sub("", r_key.output).split())
    assert r_key.exit_code != 0 and "api_key_env=" in key_out

    r_unk = cli.invoke(app, ["run", "planted", "--solver", "llm:gpt-4o", "--solver-arg", "bogus_opt=1", "--data", str(tmp_path)])
    unk_out = " ".join(ansi_re.sub("", r_unk.output).split())
    assert r_unk.exit_code != 0 and "unknown --solver-arg" in unk_out and "bogus_opt" in unk_out

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    from benchrunner.cli import _load_solver

    solver, _ = _load_solver("llm:custom-claude", {"provider": "anthropic", "max_tokens": "128", "top_p": "0.9"})
    assert isinstance(solver, LLMSolver)
    assert isinstance(solver.client, roles.AnthropicClient)
    assert solver.max_tokens == 128 and solver.top_p == pytest.approx(0.9)
    solver.client.close()


def test_opus_p0_filtered_suite_full_run_score_compare_and_resume_lifecycle(tmp_path: Path) -> None:
    """A SuiteConfig with `filter:`, `exclude_ids:`, `sample:`, and `weight:` runs, scores, compares, and resumes cleanly."""
    br.ingest(BENCHMARKS["planted"], tmp_path)
    dev_cases = br.dataset.cases(tmp_path / "planted", split="dev")
    target_group = dev_cases[1].group
    cfg = br.SuiteConfig(
        name="filtered-e2e",
        split="dev",
        benchmarks={
            "planted": br.BenchmarkSlice(
                filter=br.CaseFilter(group=target_group),
                exclude_ids=(dev_cases[0].id,),
                sample="random",
                seed=11,
                weight=2.0,
            )
        },
    )
    suite_path = tmp_path / "filtered_e2e.yaml"
    cfg.save(suite_path)

    cli = CliRunner()
    out_root = tmp_path / "runs"
    r1 = cli.invoke(
        app,
        ["run", str(suite_path), "--solver", "uninformed", "--tag", "arm_a", "--out-dir", str(out_root), "--data", str(tmp_path)],
    )
    assert r1.exit_code == 0, r1.output
    r2 = cli.invoke(
        app,
        ["run", str(suite_path), "--solver", "first", "--tag", "arm_b", "--out-dir", str(out_root), "--data", str(tmp_path)],
    )
    assert r2.exit_code == 0, r2.output

    # Resume existing run cleanly (must NOT raise Mismatch("case selection differs from frozen plan")!).
    r1_resume = cli.invoke(
        app,
        ["run", str(suite_path), "--solver", "uninformed", "--tag", "arm_a", "--out-dir", str(out_root), "--data", str(tmp_path)],
    )
    assert r1_resume.exit_code == 0, r1_resume.output

    # Score and compare in JSON mode both succeed cleanly!
    r_score = cli.invoke(app, ["score", str(out_root / "arm_a"), "--format", "json", "--data", str(tmp_path)])
    assert r_score.exit_code == 0, r_score.output
    scored_doc = json.loads(r_score.output)
    assert len(scored_doc["benchmarks"]) == 1
    assert scored_doc["benchmarks"][0]["unmeasured"] == 0
    assert scored_doc["benchmarks"][0]["cases"] > 0
    assert scored_doc["benchmarks"][0]["weight"] == pytest.approx(2.0)

    r_cmp = cli.invoke(
        app,
        ["compare", str(out_root / "arm_a"), str(out_root / "arm_b"), "--diff", "--format", "json", "--data", str(tmp_path)],
    )
    assert r_cmp.exit_code == 0, r_cmp.output
    cmp_doc = json.loads(r_cmp.output)
    assert "planted" in cmp_doc["benchmark_deltas"]
    assert "planted" in cmp_doc["per_benchmark"]


def test_opus_p0_dataset_write_atomic_staging_and_reliability_classification(tmp_path: Path) -> None:
    """Concurrent dataset.write staging survives publish pruning; reliability marks incomplete audits & accurate tiers."""
    # 1. Verify `.staging-*` dirs are not pruned by concurrent `_publish()` and RELIABILITY.md lives inside `.active/`.
    br.ingest(BENCHMARKS["planted"], tmp_path)
    p_dir = tmp_path / "planted"
    assert (p_dir / ".active" / reliability.RELIABILITY_MD).is_file()
    assert (p_dir / ".active" / reliability.RELIABILITY_JSON).is_file()
    assert (p_dir / reliability.RELIABILITY_MD).is_file()

    def _do_write(seed: int) -> None:
        pairs = list(planted(cases=20, seed=seed))
        br.dataset.write(
            p_dir,
            "planted",
            pairs,
            sources=(),
            heldout=0.5,
            after_write=lambda stage: (stage / "marker.txt").write_text(f"seed={seed}", encoding="utf-8"),
        )

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(_do_write, range(4)))
    assert (p_dir / ".active" / "marker.txt").is_file()
    assert not list(p_dir.glob(".staging-*"))

    # 2. Platform tier classifications for openra_rl, excytin, and incomplete audit grading.
    rep_openra = reliability.assess_reliability(BENCHMARKS["openra_rl"], data_root=tmp_path, check_host=False)
    assert rep_openra.platform_tier == "docker (multi-arch)"
    rep_excytin = reliability.assess_reliability(BENCHMARKS["excytin"], data_root=tmp_path, check_host=False)
    assert "MySQL" in rep_excytin.platform_tier

    def _broken_audit(_cases: Any, _answers: Any) -> Any:
        raise RuntimeError("boom")

    b_err = br.Benchmark(
        name="broken_audit_bench",
        kind="closed",
        read=lambda _r: planted(cases=10, seed=1),
        grade=br.closed.grade,
        metric="correct",
        audit=_broken_audit,
        area="Test",
    )
    br.ingest(b_err, tmp_path)
    rep_err = reliability.load_reliability_report(tmp_path / "broken_audit_bench")
    assert rep_err is not None and rep_err.reliability_grade == "incomplete"


def test_opus_p1_http_400_is_per_trial_unavailable_not_portfolio_abort() -> None:
    """HTTP 400/422 & Anthropic invalid_request_error raise Unavailable (per-trial), while 401/403/404 raise Misconfigured."""
    with (
        roles.OpenAICompatibleClient(
            "gpt-4o",
            base_url="https://fake.test/v1",
            retries=0,
            transport=httpx.MockTransport(lambda _: httpx.Response(400, json={"error": {"message": "context_length_exceeded"}})),
        ) as c400,
        pytest.raises(br.Unavailable, match="400"),
    ):
        c400.complete(ModelRequest(messages=(_msg("user", "very long"),)))

    with (
        roles.AnthropicClient(
            "claude-sonnet-4-5",
            api_key="sk-ant",
            base_url="https://ant.test",
            retries=0,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "too many tokens"}})
            ),
        ) as cant,
        pytest.raises(br.Unavailable, match="too many tokens"),
    ):
        cant.complete(ModelRequest(messages=(_msg("user", "very long"),)))

    with (
        roles.AnthropicClient(
            "claude-sonnet-4-5",
            api_key="sk-ant",
            base_url="https://ant.test",
            retries=0,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(401, json={"error": {"type": "authentication_error", "message": "bad key"}})
            ),
        ) as c401,
        pytest.raises(br.Misconfigured, match="bad key"),
    ):
        c401.complete(ModelRequest(messages=(_msg("user", "hi"),)))


def test_opus_p1_http_workspace_reaps_abandoned_sessions_and_returns_503_when_busy(tmp_path: Path) -> None:
    """Abandoned HTTP workspace sessions are reaped after timeout; saturated slots fail fast with 503 + Retry-After."""
    ws_bench = br.workspace.benchmark(
        "ws_reap_test",
        read=lambda _r: [(br.Case("c0", {"task": "t0"}, split="dev"), {"ok": True}), (br.Case("c1", {"task": "t1"}, split="dev"), {"ok": True})],
        prepare_workspace=lambda case, root: (root.workspace / "file.txt").write_text(case.id, encoding="utf-8"),
        verify_workspace=lambda case, root, baseline, solver_out: {"ok": True},
        grade_fn=lambda case, output, answer: {"score": 1.0},
        metric="score",
        max_parallel=1,
        area="Test",
    )
    br.ingest(ws_bench, tmp_path)
    sel = br.Selection(ws_bench, tmp_path / "ws_reap_test", tmp_path / "out_ws", split="dev", limit=2)

    with br.BenchServer([sel], sim_workers=0, workspace_timeout_s=0.12, slot_acquire_timeout_s=0.05) as srv:
        base_url = srv.benchmark_url("ws_reap_test")
        # 1. Prepare c0 (occupies the sole max_parallel=1 slot).
        r0 = httpx.post(f"{base_url}/trials/c0/prepare", json={})
        assert r0.status_code == 200
        ws_path0 = Path(r0.json()["workspace"])
        assert ws_path0.is_dir()

        # 2. Immediately preparing c1 while c0 holds the slot returns 503 with Retry-After instead of deadlocking.
        r1_busy = httpx.post(f"{base_url}/trials/c1/prepare", json={})
        assert r1_busy.status_code == 503
        assert "retry-after" in {k.lower() for k in r1_busy.headers}

        # 3. After workspace_timeout_s elapses, c0 is reaped (dir cleaned, slot freed) and c1 succeeds cleanly!
        time.sleep(0.16)
        r1_ok = httpx.post(f"{base_url}/trials/c1/prepare", json={})
        assert r1_ok.status_code == 200
        assert not ws_path0.exists()


def test_opus_p2_closed_bare_digit_rejection_scoped_proxy_tokens_and_json_nan() -> None:
    """Rejects ambiguous bare digit strings, enforces token-scoped benchmark isolation, and emits strict JSON for NaN/Inf."""
    # 1. Bare digit string is rejected unless it matches a literal option label.
    with pytest.raises(br.ScoringError):
        br.closed._choice_to_row("1", ["alpha", "beta"])
    assert br.closed._choice_to_row(1, ["alpha", "beta"]) == [0.0, 1.0]
    assert br.closed._choice_to_row("1", ["0", "1"]) == [0.0, 1.0]

    # 2. Scoped proxy bearer tokens enforce coordinator-assigned benchmark even when X-BenchRunner-Benchmark is spoofed.
    class _Stub:
        def __init__(self, label: str) -> None:
            self.model_id = label

        def complete(self, req: ModelRequest) -> ModelCompletion:
            return ModelCompletion(text=self.model_id, requested_model=self.model_id, observed_model=self.model_id)

    tok_a = "tok-bench-a"
    with proxy.LoopbackProxy(
        {"judge": _Stub("global-judge")},
        benchmark_clients={("bench_a", "judge"): _Stub("judge-a"), ("bench_b", "judge"): _Stub("judge-b")},
        token_scopes={tok_a: "bench_a"},
    ) as lp:
        # Attempt to spoof X-BenchRunner-Benchmark: bench_b while authenticating with tok_a -> still routes to judge-a!
        resp = httpx.post(
            f"{lp.url}/chat/completions",
            headers={"Authorization": f"Bearer {tok_a}", "X-BenchRunner-Role": "judge", "X-BenchRunner-Benchmark": "bench_b"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "judge-a"

    # 3. `_safe_json_dumps` emits strict RFC 8259 JSON (null instead of NaN/Infinity).
    from benchrunner.cli import _safe_json_dumps

    encoded = _safe_json_dumps({"a": float("nan"), "b": float("inf"), "c": [1.5, float("-inf")]})
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert json.loads(encoded) == {"a": None, "b": None, "c": [1.5, None]}


def test_top_level_custom_module_spec_resolves_across_cli_and_handles_missing_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Top-level `mod:ATTR` (no dot) resolves in `resolve_specs`/`ingest`/`info`; missing modules fail cleanly."""
    mod_file = tmp_path / "br_top_level_demo.py"
    mod_file.write_text(
        (
            "import benchrunner as br\n"
            "BENCHMARK = br.qa_benchmark(\n"
            "    'top_level_demo',\n"
            "    read=lambda _r: [br.QAItem(id=f'c{i}', prompt=f'P{i}', answer=str(i), group=f'g{i}', split='dev' if i < 4 else 'heldout') for i in range(6)],\n"
            "    grader='exact',\n"
            "    area='Test',\n"
            ")\n"
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    data_dir = tmp_path / "data"
    cli = CliRunner()

    r_ing = cli.invoke(app, ["ingest", "br_top_level_demo:BENCHMARK", "--data", str(data_dir)])
    assert r_ing.exit_code == 0, r_ing.output
    assert (data_dir / "top_level_demo" / reliability.RELIABILITY_MD).is_file()

    # Unknown non-importable `typo_bench:case1` still fails with unknown benchmark (not ModuleNotFoundError).
    with pytest.raises(KeyError, match="unknown benchmark 'typo_nonexistent_bench'"):
        br.resolve_specs("typo_nonexistent_bench:case1", BENCHMARKS)

    # Missing custom module on score fails with crisp BadParameter instead of unhandled ModuleNotFoundError.
    from benchrunner.cli import _benchmark

    with pytest.raises(Exception, match="cannot load benchmark module"):
        _benchmark("missing_bench", module="definitely_missing_mod_xyz:BENCHMARK")


def test_live_api_fixes_mission_forwarding_srm_tool_key_and_closed_probs_fallback(tmp_path: Path) -> None:
    """work_for forwards benchmark.mission to LLMSolver; SRM parses both 'tool' & 'name'; closed falls back to valid choice."""
    # 1. Benchmark.work_for passes mission to LLMSolver.solve_generate & solve_closed (preserving GSM8K/MATH format instructions).
    seen_systems: list[str] = []

    class _CaptureClient:
        model_id = "cap-llm"

        def complete(self, req: ModelRequest) -> ModelCompletion:
            sys_msgs = [str(m.get("content", "")) for m in req.messages if m.get("role") == "system"]
            seen_systems.append("\n".join(sys_msgs))
            txt = '{"choice": "B", "probs": [0.0, 0.0]}' if "Respond with JSON" in str(req.messages[-1]["content"]) else "#### 62"
            return ModelCompletion(text=txt, requested_model="cap-llm", observed_model="cap-llm")

    gen_b = br.generate.benchmark(
        "gsm_mission_test",
        lambda _r: [br.generate.pair("g0", "What is 60 + 2?", "62", split="dev")],
        mission="End your solution with `#### <number>`.",
        area="Test",
    )
    closed_b = br.closed.benchmark(
        "mc_mission_test",
        lambda _r: [br.closed.pair("c0", "Pick B", [("Q?", ["No", "Yes"], 1)], fixed=True, split="dev")],
        mission="Choose the most accurate option.",
        area="Test",
    )
    solver = LLMSolver(_CaptureClient())
    gen_res = gen_b.work_for(solver, data_root=tmp_path)(br.generate.pair("g0", "What is 60 + 2?", "62", split="dev")[0])
    assert gen_res.output == {"text": "#### 62"}
    assert "#### <number>" in seen_systems[0]

    # Closed solver receives mission AND falls back to valid "choice": "B" when "probs" is zero-sum.
    mc_case, _ = br.closed.pair("c0", "Pick B", [("Q?", ["No", "Yes"], 1)], fixed=True, split="dev")
    mc_res = closed_b.work_for(solver, data_root=tmp_path)(mc_case)
    assert mc_res.output["probs"] == [[0.0, 1.0]]
    assert "Choose the most accurate option." in seen_systems[1]

    # 2. social_reasoning_marketplace._parse_action accepts both {"name": ...} and {"tool": ...}.
    from benchrunner.sets import social_reasoning_marketplace as srm

    assert srm._parse_action('{"name": "MakeOffer", "arguments": {"price": 18}}') == ("MakeOffer", {"price": 18})
    assert srm._parse_action('{"tool": "MakeOffer", "arguments": {"price": 18}}') == ("MakeOffer", {"price": 18})
