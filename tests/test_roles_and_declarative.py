"""Comprehensive tests for open-action episodes, role-bound ModelClients, SimPool proxy isolation, gated HF sources, and declarative builders."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
import threading
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import declarative, roles

# -- Top-level picklable helpers for SimPool multi-process tests --------------------------


class _SecretProbingDialogueEnv(declarative.DialogueEnv):
    """Subclass of DialogueEnv that records worker PID and proves host secrets are absent in worker os.environ."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._worker_pid: int = 0
        self._leaked_env_keys: list[str] = []

    def reset(self, seed: int) -> br.Observation:
        self._worker_pid = os.getpid()
        self._leaked_env_keys = [k for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if k in os.environ]
        return super().reset(seed)

    def metrics(self) -> dict[str, Any]:
        out = super().metrics()
        out["worker_pid"] = self._worker_pid
        out["leaked_env_count"] = len(self._leaked_env_keys)
        return out


def _make_probing_dialogue_env(benchmark_name: str, max_ticks: int, stop_token: str) -> _SecretProbingDialogueEnv:
    return _SecretProbingDialogueEnv(benchmark_name=benchmark_name, max_ticks=max_ticks, stop_token=stop_token)


class _ProbingDialogueFactory:
    """Picklable factory wrapping `_SecretProbingDialogueEnv`."""

    def __init__(self, benchmark_name: str, max_ticks: int = 4, stop_token: str = "[DEAL]") -> None:
        self.benchmark_name = benchmark_name
        self.max_ticks = max_ticks
        self.stop_token = stop_token

    def __call__(self) -> _SecretProbingDialogueEnv:
        return _make_probing_dialogue_env(self.benchmark_name, self.max_ticks, self.stop_token)


def _stop_on_magic_word(transcript: Any, _info: Any) -> bool:
    return bool(transcript) and "CONCLUDE" in str(transcript[-1].get("text", ""))


class _StubModelClient:
    """Thread-safe stub `ModelClient` recording requests for tests."""

    def __init__(self, model_id: str, handler: Any) -> None:
        self.model_id = model_id
        self._handler = handler
        self._lock = threading.Lock()
        self.requests: list[br.ModelRequest] = []

    def complete(self, request: br.ModelRequest) -> br.ModelCompletion:
        with self._lock:
            self.requests.append(request)
        return self._handler(request)


# -- 1. Open-action & tool-call episode support -------------------------------------------


def test_observation_open_action_has_actions_and_serialization():
    """`Observation.has_actions` handles menu, tools, and open_action; `to_dict()` stays backward-compatible."""
    empty = br.Observation(text="terminal")
    assert not empty.has_actions
    assert "open_action" not in empty.to_dict()
    assert br.Observation.from_dict(empty.to_dict()) == empty

    with_menu = br.Observation(text="choose", menu=(br.Choice(id="a", text="A"),))
    assert with_menu.has_actions
    assert "open_action" not in with_menu.to_dict()

    with_tools = br.Observation(text="tool", tools=(br.ToolSpec(name="search", description="Search"),))
    assert with_tools.has_actions
    assert "open_action" not in with_tools.to_dict()
    assert br.Observation.from_dict(with_tools.to_dict()).tools == with_tools.tools

    open_obs = br.Observation(text="say something", open_action=True, question="Reply:")
    assert open_obs.has_actions
    d = open_obs.to_dict()
    assert d["open_action"] is True
    assert br.Observation.from_dict(d) == open_obs


def test_open_action_and_tool_episodes_trial_run_policy_uninformed_and_http_server(tmp_path):
    """Open-action and tool-call episodes with empty `menu` run all ticks in Trial, run_policy, uninformed, and BenchServer."""

    class _OpenChatEnv:
        def __init__(self, *, use_tools: bool = False) -> None:
            self._use_tools = use_tools
            self._step = 0
            self._utterances: list[str] = []

        def _obs(self, done: bool) -> br.Observation:
            if done:
                return br.Observation(text="done", menu=(), open_action=False)
            if self._use_tools:
                return br.Observation(text=f"turn {self._step}", tools=(br.ToolSpec(name="reply"),))
            return br.Observation(text=f"turn {self._step}", open_action=True, question="Say hi")

        def reset(self, seed: int) -> br.Observation:
            self._step = 0
            self._utterances = []
            return self._obs(False)

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            self._step += 1
            self._utterances.append(choice)
            done = self._step >= 3
            score = float(sum(1 for u in self._utterances if u == "hello")) / 3.0
            return self._obs(done), br.Outcome(done=done, success=(score == 1.0) if done else None, reward=score if done else None)

        def metrics(self) -> dict[str, Any]:
            return {"count": len(self._utterances)}

    # 1. Trial + run_policy for both open_action=True and tools=(...).
    for use_tools in (False, True):
        env = _OpenChatEnv(use_tools=use_tools)
        trial = br.episode.Trial(env, seed=1, max_ticks=5)
        obs0 = trial.reset(1)
        assert obs0.has_actions and not trial.done
        for _ in range(3):
            obs, out = trial.step("hello")
        assert trial.done and out.done and not obs.has_actions
        res = trial.result(br.SolveResult(output=None))
        assert res.output["score"] == pytest.approx(1.0)
        assert res.output["ticks"] == 3

        pol_out = br.episode.run_policy(_OpenChatEnv(use_tools=use_tools), 1, lambda _e, _o: "hello", max_ticks=5)
        assert pol_out["ticks"] == 3 and pol_out["score"] == pytest.approx(1.0)

    # 2. uninformed_episode_solver handles empty menu gracefully (submitting "" rather than IndexError/ValueError).
    bench = br.episode.episode_benchmark(
        "open_ep",
        area="Dialogue",
        make_env=lambda: _OpenChatEnv(use_tools=False),
        mission="Chat",
        dev=(1, 2),
        heldout=(3,),
        max_ticks=5,
    )
    br.ingest(bench, tmp_path)
    out_uninf = tmp_path / "uninf"
    br.run_portfolio([br.Selection(bench, tmp_path / "open_ep", out_uninf, split="dev")], br.episode.uninformed_episode_solver(), sim_workers=0)
    sc_uninf = br.judged(bench, tmp_path / "open_ep", out_uninf)
    assert sc_uninf.complete and sc_uninf.metrics["score"].mean == pytest.approx(0.0)
    assert all(rec.output["ticks"] == 3 for rec in br.benchmark.records(out_uninf).values())

    # 3. BenchServer + BenchClient RemoteEnv runs all 3 open-action steps over HTTP without premature termination.
    sel = br.Selection(bench, tmp_path / "open_ep", tmp_path / "http_out" / "open_ep", split="dev", limit=1)
    with br.BenchServer([sel], sample_count=1, sim_workers=0) as srv, br.BenchClient(srv.benchmark_url("open_ep")) as client:
        tid = client.trials()[0]["id"]
        renv = client.open_episode(tid)
        obs = renv.reset()
        assert obs.open_action is True and obs.has_actions and not obs.menu
        for idx in range(3):
            obs, out = renv.step("hello")
            assert out.done is (idx == 2)
            assert renv.done is (idx == 2)
        renv.finish()
    sc_http = br.judged(bench, tmp_path / "open_ep", sel.out)
    assert sc_http.complete and sc_http.metrics["score"].mean == pytest.approx(1.0)


# -- 2. Role-bound ModelClient runtime & OpenAICompatibleClient / ProxyModelClient --------


def test_role_clients_context_isolation_merging_and_scoped_judge_cache_cleanup(tmp_path):
    """`using_role_clients` isolates contexts/threads and closes scoped SQLite judge caches cleanly with zero FD leaks."""
    assert dict(roles.current_role_clients()) == {}
    with pytest.raises(br.Misconfigured, match="not bound"):
        roles.role_client("judge")

    calls = {"n": 0}

    def _judge_reply(_req: br.ModelRequest) -> br.ModelCompletion:
        calls["n"] += 1
        return br.ModelCompletion(
            text='{"passed": true, "score": 0.9, "reason": "good"}',
            requested_model="judge-a",
            observed_model="judge-a",
            usage=br.Usage(requests=1, input_tokens=20, output_tokens=10),
        )

    c_judge = _StubModelClient("judge-a", _judge_reply)
    c_peer = _StubModelClient("peer-a", lambda _r: br.ModelCompletion(text="hi"))
    cache_db = tmp_path / "judge_cache.sqlite"
    captured_cache_ref: list[Any] = []

    with roles.using_role_clients({"judge": c_judge}):
        assert roles.role_client("judge") is c_judge

        # Independent user thread does NOT inherit ContextVar binding.
        thread_err: list[Exception] = []

        def _other_thread() -> None:
            try:
                roles.role_client("judge")
            except Exception as exc:
                thread_err.append(exc)

        t = threading.Thread(target=_other_thread, name="unrelated-user-thread")
        t.start()
        t.join()
        assert len(thread_err) == 1 and isinstance(thread_err[0], br.Misconfigured)

        # Merge=True adds counterparty without losing judge; None is a no-op; {} clears.
        with roles.using_role_clients(None):
            assert roles.role_client("judge") is c_judge
        with roles.using_role_clients({"counterparty": c_peer}, merge=True):
            assert roles.role_client("judge") is c_judge
            assert roles.role_client("counterparty") is c_peer
        with pytest.raises(br.Misconfigured):
            roles.role_client("counterparty")
        with roles.using_role_clients({}):
            assert dict(roles.current_role_clients()) == {}
            with pytest.raises(br.Misconfigured):
                roles.role_client("judge")

        # Repeated judge_for_role calls reuse one shared SQLite cache handle (no FD multiplication).
        j1 = roles.judge_for_role("judge", cache_path=cache_db)
        j2 = roles.judge_for_role("judge", cache_path=cache_db)
        assert j1._cache is j2._cache and j1._cache is not None
        captured_cache_ref.append(j1._cache)

        # Using `with judge_for_role(...)` does NOT close the shared cache out from under sibling calls.
        with roles.judge_for_role("judge", cache_path=cache_db) as j3:
            v1 = j3.grade_rubric("task", "resp", "be helpful")
        v2 = j2.grade_rubric("task", "resp", "be helpful")
        assert v1.score == pytest.approx(0.9) and v2.usage.cache_hits == 1 and calls["n"] == 1

    # Exiting `using_role_clients` closes the scoped SQLite connection cleanly (zero FD leak).
    assert captured_cache_ref[0]._conn is None
    assert dict(roles.current_role_clients()) == {}


def test_openai_compatible_client_retries_usage_tool_calls_auth_and_proxy_client():
    """`OpenAICompatibleClient` retries 429/5xx/TransportError, captures usage/tool_calls, preserves partial usage, and never leaks keys."""
    secret = "sk-super-secret-do-not-print-999"
    attempts = {"n": 0}
    seen_headers: list[dict[str, str]] = []

    def _retry_handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        seen_headers.append(dict(req.headers))
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "slow down"}})
        if attempts["n"] == 2:
            raise httpx.ConnectError("transient socket reset")
        return httpx.Response(
            200,
            json={
                "model": "gpt-3.5-turbo",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "checking",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": '{"city": "NYC"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "cost": 0.0042},
            },
        )

    with roles.OpenAICompatibleClient(
        "gpt-4o",
        base_url="https://api.example.test/v1",
        api_key=secret,
        retries=3,
        retry_backoff=0.0,
        extra_headers={"X-Custom": "yes"},
        transport=httpx.MockTransport(_retry_handler),
    ) as client:
        assert secret not in repr(client)
        comp = client.complete(
            br.ModelRequest(
                messages=({"role": "user", "content": "weather?"},),
                tools=(br.ToolSpec(name="lookup", description="Look up", parameters={"type": "object"}),),
            )
        )
        assert attempts["n"] == 3
        assert seen_headers[0]["authorization"] == f"Bearer {secret}"
        assert seen_headers[0]["x-custom"] == "yes"
        assert comp.text == "checking"
        assert comp.observed_model == "gpt-3.5-turbo"
        assert comp.model_downgraded is True
        assert comp.finish_reason == "tool_calls"
        assert len(comp.tool_calls) == 1 and comp.tool_calls[0].arguments == {"city": "NYC"}
        assert comp.usage.requests == 1 and comp.usage.input_tokens == 120 and comp.usage.output_tokens == 30
        assert comp.usage.cost_usd == pytest.approx(0.0042)

    # 401/403 -> immediate Misconfigured (0 retries) without printing secret!
    auth_calls = {"n": 0}

    def _auth_fail(_req: httpx.Request) -> httpx.Response:
        auth_calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    with (
        roles.OpenAICompatibleClient(
            "gpt-4o",
            base_url="https://api.example.test/v1",
            api_key=secret,
            retries=3,
            retry_backoff=0.0,
            transport=httpx.MockTransport(_auth_fail),
        ) as bad_client,
        pytest.raises(br.Misconfigured) as exc_info,
    ):
        bad_client.complete(br.ModelRequest(messages=({"role": "user", "content": "hi"},)))
    assert auth_calls["n"] == 1
    assert secret not in str(exc_info.value)

    # Partial usage preserved on Unavailable (both empty choices and 502 with usage).
    def _empty_choices(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "gpt-4o", "choices": [], "usage": {"prompt_tokens": 55, "completion_tokens": 5}})

    with (
        roles.OpenAICompatibleClient(
            "gpt-4o",
            base_url="https://api.example.test/v1",
            retries=0,
            transport=httpx.MockTransport(_empty_choices),
        ) as empty_client,
        pytest.raises(br.Unavailable) as unav_info,
    ):
        empty_client.complete(br.ModelRequest(messages=({"role": "user", "content": "hi"},)))
    assert unav_info.value.usage is not None
    assert unav_info.value.usage.input_tokens == 55 and unav_info.value.usage.output_tokens == 5

    # ProxyModelClient talks to LoopbackProxy via X-BenchRunner-Role with zero keys & preserves Misconfigured/Unavailable usage.
    upstream_ok = _StubModelClient(
        "sim-model",
        lambda req: br.ModelCompletion(
            text=f"role={req.role} echoed={req.messages[-1]['content']}",
            requested_model="sim-model",
            observed_model="sim-model-v2",
            usage=br.Usage(requests=1, input_tokens=15, output_tokens=8, cost_usd=0.0015),
        ),
    )
    upstream_bad_auth = _StubModelClient("bad-auth", lambda _r: (_ for _ in ()).throw(br.Misconfigured("bad upstream key")))
    upstream_unavail = _StubModelClient(
        "down-model",
        lambda _r: (_ for _ in ()).throw(br.Unavailable("upstream 503", usage=br.Usage(requests=1, input_tokens=40, cost_usd=0.002))),
    )
    with br.LoopbackProxy({"counterparty": upstream_ok, "bad_auth": upstream_bad_auth, "down": upstream_unavail}) as proxy:
        with roles.ProxyModelClient(proxy.url, "counterparty", "sim-model") as pclient:
            c = pclient.complete(br.ModelRequest(messages=({"role": "user", "content": "hello"},)))
            assert "role=counterparty echoed=hello" in c.text
            assert c.observed_model == "sim-model-v2"
            assert c.usage.cost_usd == pytest.approx(0.0015)

        with roles.ProxyModelClient(proxy.url, "bad_auth", "bad-auth") as p_auth, pytest.raises(br.Misconfigured):
            p_auth.complete(br.ModelRequest(messages=({"role": "user", "content": "x"},)))

        with roles.ProxyModelClient(proxy.url, "down", "down-model") as p_down, pytest.raises(br.Unavailable) as p_unav:
            p_down.complete(br.ModelRequest(messages=({"role": "user", "content": "x"},)))
        assert p_unav.value.usage is not None and p_unav.value.usage.input_tokens == 40

        with roles.ProxyModelClient(proxy.url, "missing_role", "x") as p_miss, pytest.raises(br.Misconfigured):
            p_miss.complete(br.ModelRequest(messages=({"role": "user", "content": "x"},)))


# -- 3. SimPool multi-process zero-secret DialogueEnv E2E ---------------------------------


@pytest.mark.slow
def test_sim_pool_multiprocess_dialogue_env_zero_secrets_and_judging(tmp_path, monkeypatch):
    """Full SimPool multi-process DialogueEnv: coordinator LoopbackProxy serves counterparty, worker has zero host secrets, LLM judge grades cleanly."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-only-secret-must-never-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_host_only_secret_must_never_leak")

    def _read(_raw: Path):
        for i in range(4):
            yield (
                br.Case(
                    id=f"neg-{i}",
                    payload={"seed": i, "scenario": f"Negotiate refund for order #{i}.", "goal": "Reach fair agreement."},
                    group=f"neg-{i}",
                    split="dev",
                ),
                {
                    "seed": i,
                    "persona": f"PRIVATE_SECRET_RESERVATION_PRICE_{i}: accept when offered 50% discount.",
                    "rubric": "Award score=1.0 if agent reached a [DEAL] politely.",
                },
            )

    bench_base = declarative.dialogue_benchmark(
        "social_neg",
        _read,
        area="Social reasoning",
        mission="Negotiate a fair resolution with the counterparty.",
        max_ticks=4,
        stop_token="[DEAL]",
        official_judge="gpt-4o",
        judge_cache_path=tmp_path / "dialogue_judge.sqlite",
    )
    # Swap make_env with the picklable probing subclass to verify worker PID and zero leaked env vars!
    bench = br.Benchmark(**{**bench_base.__dict__, "make_env": _ProbingDialogueFactory("social_neg", max_ticks=4, stop_token="[DEAL]")})
    br.ingest(bench, tmp_path)

    # Verify strict privacy & hygiene: private persona & rubric must NOT appear in items.jsonl!
    ingested_cases = br.dataset.cases(tmp_path / "social_neg", split=None)
    assert br.lint_payloads(ingested_cases) == []
    items_raw = (tmp_path / "social_neg" / "items.jsonl").read_text()
    assert "PRIVATE_SECRET_RESERVATION_PRICE" not in items_raw
    assert "Award score=1.0" not in items_raw

    # Verify auto-declared ModelRoles and self-judging guard via build_plan!
    role_map = {r.name: r for r in bench.roles}
    assert set(role_map) == {"counterparty", "judge"}
    assert role_map["counterparty"].grading is False
    assert role_map["judge"].grading is True and role_map["judge"].official_model == "gpt-4o"

    sel = br.Selection(bench, tmp_path / "social_neg", tmp_path / "out_plan")
    refused = br.build_plan([sel], focal_model="openai/gpt-4o", role_bindings={"counterparty": "gpt-4o", "judge": "gpt-4o"})
    assert len(refused.refusals) == 1 and "self-judging" in refused.refusals[0].reason
    allowed = br.build_plan([sel], focal_model="anthropic/claude-sonnet-4", role_bindings={"counterparty": "claude-sonnet-4", "judge": "openai/gpt-5"})
    assert not allowed.refusals
    assert any("gpt-4o" in d for d in allowed.disclosures)

    # Coordinator-side counterparty & judge clients (never sent to workers!).
    def _counterparty_reply(req: br.ModelRequest) -> br.ModelCompletion:
        sys_msg = req.messages[0]["content"]
        assert "PRIVATE_SECRET_RESERVATION_PRICE" in sys_msg  # private persona loaded from aux.jsonl in worker!
        last_user = req.messages[-1]["content"]
        reply = "Fair enough, I accept your 50% offer! [DEAL]" if "50%" in last_user else "Can you offer a better discount?"
        return br.ModelCompletion(
            text=reply,
            requested_model="sim-counterparty",
            observed_model="sim-counterparty",
            usage=br.Usage(requests=1, input_tokens=30, output_tokens=12, cost_usd=0.0005),
        )

    def _judge_reply(req: br.ModelRequest) -> br.ModelCompletion:
        user_msg = req.messages[-1]["content"]
        deal = "[DEAL]" in user_msg
        return br.ModelCompletion(
            text=json.dumps({"passed": deal, "score": 1.0 if deal else 0.2, "reason": "deal reached" if deal else "no deal"}),
            requested_model="judge-v1",
            observed_model="judge-v1",
            usage=br.Usage(requests=1, input_tokens=50, output_tokens=15),
        )

    counterparty_client = _StubModelClient("sim-counterparty", _counterparty_reply)
    judge_client = _StubModelClient("judge-v1", _judge_reply)

    def _negotiator_solve(case: br.Case, env: br.Env, _mission: str, _question: str, _max_ticks: int) -> br.SolveResult:
        obs = env.reset(int(case.payload["seed"]))
        assert obs.open_action is True and not obs.menu
        assert "PRIVATE_SECRET_RESERVATION_PRICE" not in obs.text
        obs, out = env.step("Let's start with a 10% refund.")
        assert not out.done and obs.open_action is True
        obs, out = env.step("How about a 50% discount?")
        assert out.done and not obs.open_action
        return br.SolveResult(output=None, usage=br.Usage(requests=2))

    solver = br.FunctionSolver(name="negotiator", episode_fn=_negotiator_solve)
    out_dir = tmp_path / "run_mp"
    parent_pid = os.getpid()

    with roles.using_role_clients({"counterparty": counterparty_client, "judge": judge_client}):
        with br.SimPool(2, role_clients={"counterparty": counterparty_client}) as sim_pool:
            tally = br.run_portfolio(
                [
                    br.Selection(
                        bench,
                        tmp_path / "social_neg",
                        out_dir,
                        split="dev",
                        focal_model="negotiator-v1",
                        role_bindings={"counterparty": "sim-counterparty", "judge": "judge-v1"},
                    )
                ],
                solver,
                workers=4,
                sim_pool=sim_pool,
            )[bench.name]
            assert tally.complete
            assert sim_pool.role_proxy is not None
            assert sim_pool.role_proxy.usage("counterparty").requests == 8  # 4 cases * 2 turns
            proxy_url = sim_pool.role_proxy.url
        # After SimPool exits, proxy is cleanly shut down.
        assert sim_pool.role_proxy is None
        with pytest.raises(httpx.TransportError):
            httpx.get(f"{proxy_url}/health", timeout=1.0)

        # Verify every trial ran in a spawned worker process with ZERO host secrets!
        recs = br.benchmark.records(out_dir)
        assert len(recs) == 4
        worker_pids = {int(r.output["upstream"]["worker_pid"]) for r in recs.values()}
        assert worker_pids and parent_pid not in worker_pids
        assert all(int(r.output["upstream"]["leaked_env_count"]) == 0 for r in recs.values())
        assert all(len(declarative.dialogue_transcript(r.output)) == 4 for r in recs.values())

        # Grade in parallel across worker threads using the bound judge role + SQLite cache!
        sc = br.judged(bench, tmp_path / "social_neg", out_dir, grade_workers=2)
        assert sc.complete and sc.cases == 4 and sc.metrics["score"].mean == pytest.approx(1.0)
        assert len(judge_client.requests) == 4


def test_dialogue_step_interrupted_by_a_participant_outage_can_be_retried(tmp_path):
    """A participant outage mid-step left the agent turn committed; the retry duplicated it and the episode was scored."""
    replies = iter(["Listing at $24.", br.Unavailable("HTTP 503 from provider"), "Fine. [DEAL: $15]"])

    def _reply(_request: br.ModelRequest) -> br.ModelCompletion:
        nxt = next(replies)
        if isinstance(nxt, Exception):
            raise nxt
        return br.ModelCompletion(text=nxt)

    def _read(_raw: Path):
        yield declarative.DialogueScenario(seed=3, scenario="Buy the lamp.", goal="Pay little.", participants=(("counterparty", "Sell."),)), {"seed": 3}

    bench = declarative.dialogue_benchmark(
        "outage",
        _read,
        area="Social reasoning",
        participants=("counterparty",),
        counterparty_opens=True,
        grade_fn=lambda _case, output, _ans: {"score": float(len(declarative.dialogue_transcript(output)))},
        max_ticks=5,
    )
    br.ingest(bench, tmp_path)
    env = bench.make_env()
    with br.dataset.using_data_dir(tmp_path), roles.using_role_clients({"counterparty": _StubModelClient("cp-m", _reply)}):
        env.reset(3)
        with pytest.raises(br.Unavailable):
            env.step("Would you take $15?")
        after_failure = env.metrics()
        assert [turn["speaker"] for turn in after_failure["transcript"]] == ["counterparty"]
        _obs, outcome = env.step("Would you take $15?")
        transcript = env.metrics()["transcript"]
    assert not outcome.done
    assert [(turn["speaker"], turn["tick"]) for turn in transcript[1:]] == [("agent", 0), ("counterparty", 0)]


def test_dialogue_env_multi_participant_round_robin_stop_fn_and_http_server(tmp_path):
    """Multi-participant DialogueEnv supports multiple roles, counterparty_opens, stop_fn, and BenchServer HTTP."""
    ally = _StubModelClient("ally-m", lambda _r: br.ModelCompletion(text="Ally agrees."))
    critic = _StubModelClient("critic-m", lambda _r: br.ModelCompletion(text="Critic challenges."))

    def _read(_raw: Path):
        yield declarative.DialogueScenario(
            seed=7,
            scenario="Debate policy X.",
            goal="Address both participants.",
            participants=(("ally", "Support the agent."), ("critic", "Question the agent.")),
        ), {"seed": 7, "expected_turns": 2}

    def _det_grade(_case: br.Case, output: Any, _ans: Any) -> dict[str, float]:
        tr = declarative.dialogue_transcript(output)
        speakers = {t["speaker"] for t in tr}
        hit = float({"agent", "ally", "critic"}.issubset(speakers))
        return {"score": hit, "turns": float(len(tr))}

    bench = declarative.dialogue_benchmark(
        "multi_party",
        _read,
        area="Social reasoning",
        participants=("ally", "critic"),
        turn_order="all",
        counterparty_opens=True,
        stop_fn=_stop_on_magic_word,
        grade_fn=_det_grade,
        max_ticks=5,
    )
    br.ingest(bench, tmp_path)
    # Deterministic grade_fn -> NO grading=True judge role added!
    assert {r.name: r.grading for r in bench.roles} == {"ally": False, "critic": False}

    sel = br.Selection(
        bench,
        tmp_path / "multi_party",
        tmp_path / "http_mp" / "multi_party",
        split=None,
        role_bindings={"ally": "ally-m", "critic": "critic-m"},
    )
    with (
        br.BenchServer([sel], sample_count=0, sim_workers=0, role_clients={"ally": ally, "critic": critic}) as srv,
        br.BenchClient(srv.benchmark_url("multi_party")) as client,
    ):
        tid = client.trials()[0]["id"]
        renv = client.open_episode(tid)
        obs0 = renv.reset()
        assert "Ally agrees." in obs0.text  # counterparty_opens!
        obs1, out1 = renv.step("Here is my proposal.")
        assert not out1.done and "Ally agrees." in obs1.text and "Critic challenges." in obs1.text
        _obs2, out2 = renv.step("Thank you, CONCLUDE.")
        assert out2.done  # stopped early by stop_fn!
        renv.finish()
    sc = br.judged(bench, tmp_path / "multi_party", sel.out)
    assert sc.complete and sc.metrics["score"].mean == pytest.approx(1.0)


# -- 4. Gated Hugging Face Source & HF_TOKEN support --------------------------------------


def test_gated_hf_source_manifest_compat_and_token_handling(tmp_path, monkeypatch):
    """`Source.gated` keeps manifest compat, sends Bearer token only to HF hosts, and raises crisp Misconfigured on missing/rejected auth."""
    # Backward compatibility: legacy manifest JSON without `gated` field deserializes identically.
    legacy_json = json.dumps(
        {
            "name": "legacy",
            "cases": 1,
            "splits": {"dev": 1, "heldout": 0},
            "copies": 0,
            "items_sha256": "a" * 64,
            "key_sha256": "b" * 64,
            "sources": [{"file": "data.jsonl", "sha256": "c" * 64, "url": "https://huggingface.co/datasets/x/y/resolve/main/data.jsonl"}],
        }
    )
    m = br.Manifest.model_validate_json(legacy_json)
    assert m.sources[0].gated is False

    payload = b"gated dataset content"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    gated_src = br.Source(
        file="gated.jsonl",
        sha256=digest,
        url="https://huggingface.co/datasets/org/private/resolve/main/gated.jsonl",
        gated=True,
    )

    # 1. Gated source without HF_TOKEN raises Misconfigured BEFORE hitting network.
    net_calls = {"n": 0}

    def _never_called(_req: httpx.Request) -> httpx.Response:
        net_calls["n"] += 1
        return httpx.Response(200, content=payload)

    with pytest.raises(br.Misconfigured, match=r"Hugging Face.*HF_TOKEN"):
        br.dataset.fetch(gated_src, tmp_path / "raw1", transport=httpx.MockTransport(_never_called))
    assert net_calls["n"] == 0

    # 2. Already-cached local file matching SHA-256 works without HF_TOKEN.
    cached_dir = tmp_path / "cached"
    cached_dir.mkdir()
    (cached_dir / "gated.jsonl").write_bytes(payload)
    assert br.dataset.fetch(gated_src, cached_dir) == cached_dir / "gated.jsonl"

    # 3. HF_TOKEN (and fallback HUGGING_FACE_HUB_TOKEN) sent to huggingface.co and hf.co, NEVER to non-HF hosts!
    secret_token = "hf_secret_never_print_12345"
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", secret_token)
    seen_auth: dict[str, str | None] = {}

    def _capture_auth(req: httpx.Request) -> httpx.Response:
        seen_auth[req.url.host] = req.headers.get("authorization")
        return httpx.Response(200, content=payload)

    transport = httpx.MockTransport(_capture_auth)
    p_hf = br.dataset.fetch(gated_src, tmp_path / "raw2", transport=transport)
    assert p_hf.read_bytes() == payload
    assert seen_auth["huggingface.co"] == f"Bearer {secret_token}"

    hf_short = br.Source(file="short.jsonl", sha256=digest, url="https://hf.co/datasets/org/p/resolve/main/short.jsonl", gated=True)
    br.dataset.fetch(hf_short, tmp_path / "raw3", transport=transport)
    assert seen_auth["hf.co"] == f"Bearer {secret_token}"

    other_src = br.Source(file="pub.jsonl", sha256=digest, url="https://example.test/pub.jsonl")
    br.dataset.fetch(other_src, tmp_path / "raw4", transport=transport)
    assert seen_auth["example.test"] is None

    # 4. HTTP 401 and 403 raise Misconfigured (zero retries!) and NEVER print the token!
    for code in (401, 403):
        hit_count = {"n": 0}

        def _deny(_req: httpx.Request, status_code: int = code, counter: dict[str, int] = hit_count) -> httpx.Response:
            counter["n"] += 1
            return httpx.Response(status_code, text="forbidden")

        with pytest.raises(br.Misconfigured) as exc_info:
            br.dataset.fetch(gated_src, tmp_path / f"deny_{code}", transport=httpx.MockTransport(_deny), retries=3, backoff=0.0)
        assert hit_count["n"] == 1
        assert "Hugging Face" in str(exc_info.value) and "HF_TOKEN" in str(exc_info.value)
        assert secret_token not in str(exc_info.value)


# -- 5. Declarative read_records, mc_benchmark, and qa_benchmark --------------------------


@pytest.mark.slow
def test_read_records_supports_all_formats(tmp_path):
    """`read_records` cleanly reads parquet, jsonl, json (list & nested key), csv, tsv, zip, and gzip."""
    sample = [{"id": "1", "val": "alpha"}, {"id": "2", "val": "beta"}]

    pq.write_table(pa.Table.from_pylist(sample), tmp_path / "data.parquet")
    (tmp_path / "data.jsonl").write_text("\n".join(json.dumps(r) for r in sample) + "\n")
    (tmp_path / "data.json").write_text(json.dumps({"outer": {"rows": sample}}))
    (tmp_path / "data.csv").write_text("id,val\n1,alpha\n2,beta\n")
    (tmp_path / "data.tsv").write_text("id\tval\n1\talpha\n2\tbeta\n")
    (tmp_path / "data.jsonl.gz").write_bytes(gzip.compress("\n".join(json.dumps(r) for r in sample).encode()))

    with zipfile.ZipFile(tmp_path / "single.zip", "w") as zf:
        zf.writestr("inner.jsonl", "\n".join(json.dumps(r) for r in sample) + "\n")
    with zipfile.ZipFile(tmp_path / "multi.zip", "w") as zf:
        zf.writestr("a.csv", "id,val\n1,alpha\n2,beta\n")
        zf.writestr("b.csv", "id,val\n9,other\n")

    assert declarative.read_records(tmp_path, "data.parquet") == sample
    assert declarative.read_records(tmp_path, "data.jsonl") == sample
    assert declarative.read_records(tmp_path, "data.json", json_key="outer.rows") == sample
    assert declarative.read_records(tmp_path, "data.csv") == sample
    assert declarative.read_records(tmp_path, "data.tsv") == sample
    assert declarative.read_records(tmp_path, "data.jsonl.gz") == sample
    assert declarative.read_records(tmp_path, "single.zip") == sample
    assert declarative.read_records(tmp_path, "multi.zip", member="a.csv") == sample
    with pytest.raises(ValueError, match="specify member"):
        declarative.read_records(tmp_path, "multi.zip")


def test_mc_benchmark_declarative_builder_and_leak_hygiene(tmp_path):
    """`mc_benchmark` supports both source_file+extract and tuple readers, passes payload lint, and calibrates cleanly."""
    raw = tmp_path / "mc_demo" / "raw"
    raw.mkdir(parents=True)
    rows = [
        {"qid": f"q-{i}", "text": f"Fact {i}: answer is item {i}.", "opts": [f"item {i}", f"decoy A {i}", f"decoy B {i}"], "ans": 0, "cat": f"c{i % 2}"}
        for i in range(12)
    ]
    (raw / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    bench = declarative.mc_benchmark(
        "mc_demo",
        source_file="items.jsonl",
        extract=lambda r, _i: (r["qid"], r["text"], "Pick the true item:", r["opts"], int(r["ans"]), r["qid"], "", r["cat"], {"cat": r["cat"]}),
        area="Academic",
        licence="MIT",
        heldout=0.5,
    )
    m = br.ingest(bench, tmp_path)
    assert m.cases == 12
    cases = br.dataset.cases(tmp_path / "mc_demo", split=None)
    assert br.lint_payloads(cases) == []
    # Option shuffling distributes gold index across positions when fixed=False.
    keys = br.dataset.key(tmp_path / "mc_demo")
    gold_positions = {keys[c.id]["answers"][0] for c in cases}
    assert len(gold_positions) > 1
    checks = br.check(bench, tmp_path / "mc_demo", tmp_path / "chk", workers=2)
    assert all(chk.passed for chk in checks if chk.impostor in ("knowing", "uninformed"))


def test_qa_benchmark_deterministic_and_llm_judge_graders(tmp_path):
    """`qa_benchmark` handles all 5 deterministic graders, all 3 LLM-judge graders, role guards, and ScoringError isolation."""
    # 1. Deterministic graders unit verification.
    c = br.Case(id="q0", payload={"prompt": "Q"})
    assert declarative.grade_exact(c, {"text": " Paris "}, "Paris")["score"] == 1.0
    assert declarative.grade_exact(c, {"text": "paris"}, "Paris")["score"] == 0.0
    assert declarative.grade_normalized(c, {"text": "The Paris!"}, "paris")["score"] == 1.0
    assert declarative.grade_numeric(c, {"text": "Therefore #### -$1,250.50"}, "-1250.5")["score"] == 1.0
    assert declarative.grade_numeric(c, {"text": r"Answer is \boxed{3/4}"}, "0.75")["score"] == 1.0
    assert declarative.grade_numeric(c, {"text": "50%"}, "0.5")["score"] == 1.0
    assert declarative.grade_regex(c, {"text": "FINAL=42"}, "42", pattern=r"FINAL=(\d+)")["score"] == 1.0
    assert declarative.grade_regex(c, {"text": "status: OK"}, r"status:\s+ok")["score"] == 1.0
    assert declarative.grade_choice_letter(c, {"text": "After analysis, the final answer is (C)."}, 2)["score"] == 1.0
    assert declarative.grade_choice_letter(c, {"text": r"\boxed{B}"}, "B")["score"] == 1.0
    assert declarative.grade_choice_letter(c, None, "B")["score"] == 0.0

    # End-to-end deterministic qa_benchmark with check() (gold ceiling + empty floor).
    num_bench = declarative.qa_benchmark(
        "qa_num",
        read=lambda _raw: [declarative.QAItem(id=f"n-{i}", prompt=f"Compute {i}+10", answer=str(i + 10), band="arith") for i in range(6)],
        grader="numeric",
        area="Math",
    )
    br.ingest(num_bench, tmp_path)
    assert num_bench.roles == ()
    num_checks = br.check(num_bench, tmp_path / "qa_num", tmp_path / "chk_num", workers=2)
    assert all(chk.passed for chk in num_checks)

    # 2. LLM-judge graders: rubric_judge, reference_judge, pairwise_judge + ScoringError on bad JSON / API 503!
    def _judge_dispatch(req: br.ModelRequest) -> br.ModelCompletion:
        content = req.messages[-1]["content"]
        if "TRIGGER_BAD_JSON" in content:
            return br.ModelCompletion(text="not-json", requested_model="j", observed_model="j")
        if "TRIGGER_503" in content:
            raise br.Unavailable("judge HTTP 503")
        if "Response A" in content:
            # Prefer response containing "superior" regardless of slot A/B -> swap must AGREE!
            a_part, b_part = content.split("# Response B", 1)
            winner = "A" if "superior" in a_part else ("B" if "superior" in b_part else "tie")
            return br.ModelCompletion(text=json.dumps({"winner": winner, "reason": "quality"}), requested_model="j", observed_model="j")
        passed = "CORRECT" in content
        return br.ModelCompletion(
            text=json.dumps({"passed": passed, "score": 1.0 if passed else 0.0, "reason": "checked"}),
            requested_model="j",
            observed_model="j",
        )

    j_client = _StubModelClient("judge-x", _judge_dispatch)

    rubric_bench = declarative.qa_benchmark(
        "qa_rubric",
        read=lambda _raw: [
            ("r-0", "Explain gravity", {"rubric": "Must mention mass"}, "r-0", "dev"),
            ("r-1", "Explain optics", {"rubric": "Must mention light"}, "r-1", "dev"),
            ("r-2", "TRIGGER_BAD_JSON", {"rubric": "Any"}, "r-2", "dev"),
            ("r-3", "TRIGGER_503", {"rubric": "Any"}, "r-3", "dev"),
        ],
        grader="rubric_judge",
        official_judge="gpt-4o",
        judge_cache_path=tmp_path / "qa_judge.sqlite",
        area="Reasoning",
    )
    assert len(rubric_bench.roles) == 1 and rubric_bench.roles[0].name == "judge" and rubric_bench.roles[0].grading is True
    br.ingest(rubric_bench, tmp_path)

    # Refuses self-judging at plan time.
    sel_r = br.Selection(rubric_bench, tmp_path / "qa_rubric", tmp_path / "out_r", split="dev")
    assert len(br.build_plan([sel_r], focal_model="judge-x", role_bindings={"judge": "judge-x"}).refusals) == 1

    def _solve_r(case: br.Case, _root: Path) -> br.SolveResult:
        return br.SolveResult(output={"text": "CORRECT explanation" if case.id == "r-0" else "wrong explanation"})

    br.run_portfolio(
        [
            br.Selection(
                rubric_bench,
                tmp_path / "qa_rubric",
                sel_r.out,
                split="dev",
                focal_model="focal-y",
                role_bindings={"judge": "judge-x"},
            )
        ],
        br.FunctionSolver(name="s", generate_fn=_solve_r),
    )
    with roles.using_role_clients({"judge": j_client}):
        sc_r = br.judged(rubric_bench, tmp_path / "qa_rubric", sel_r.out, grade_workers=4)
        # r-0=1.0, r-1=0.0, r-2=ScoringError(bad JSON), r-3=ScoringError(Unavailable 503) -> NEVER coerced to 0.0!
        assert sc_r.scoring_errors == 2
        assert sc_r.unmeasured == 2
        assert sc_r.metrics["score"].mean == pytest.approx(0.5)
        assert sc_r.bounds == pytest.approx((0.25, 0.75))

        # Verify reference_judge and pairwise_judge directly too.
        ref_bench = declarative.qa_benchmark(
            "qa_ref",
            read=lambda _raw: [("rf-0", "Capital of France?", "Paris")],
            grader="reference_judge",
        )
        assert ref_bench.roles[0].grading is True
        g_ref = ref_bench.grade(br.Case("rf-0", {"prompt": "Capital of France?"}), {"text": "CORRECT Paris"}, "Paris")
        assert g_ref["score"] == pytest.approx(1.0) and g_ref["passed"] == pytest.approx(1.0)

        pw_bench = declarative.qa_benchmark(
            "qa_pw",
            read=lambda _raw: [("pw-0", "Write poem", {"reference": "basic poem"})],
            grader="pairwise_judge",
        )
        assert pw_bench.roles[0].grading is True
        g_pw = pw_bench.grade(br.Case("pw-0", {"prompt": "Write poem"}), {"text": "superior poem"}, {"reference": "basic poem"})
        assert g_pw["score"] == pytest.approx(1.0) and g_pw["win"] == pytest.approx(1.0) and g_pw["swapped_agreed"] == pytest.approx(1.0)


# -- 6. Regression tests for verifier audit findings --------------------------------------


def test_cross_thread_role_isolation_and_closed_scope_rejects_cache(tmp_path):
    """Concurrent threads NEVER steal another thread's `using_role_clients`, and closed `_RoleScope` never leaks SQLite FDs."""
    secret_calls = {"n": 0}

    def _secret_reply(_req: br.ModelRequest) -> br.ModelCompletion:
        secret_calls["n"] += 1
        return br.ModelCompletion(text='{"passed": true, "score": 1.0, "reason": "secret"}', observed_model="secret-judge")

    secret_client = _StubModelClient("secret-judge", _secret_reply)
    bench = declarative.qa_benchmark(
        "qa_iso",
        read=lambda _raw: [("iso-0", "Q0", {"rubric": "R0"}, "iso-0", "dev"), ("iso-1", "Q1", {"rubric": "R1"}, "iso-1", "dev")],
        grader="rubric_judge",
        area="Reasoning",
    )
    br.ingest(bench, tmp_path)
    out1 = tmp_path / "run_1"
    out2 = tmp_path / "run_2"
    sel1 = br.Selection(bench, tmp_path / "qa_iso", out1, split="dev", focal_model="focal-a", role_bindings={"judge": "secret-judge"})
    sel2 = br.Selection(bench, tmp_path / "qa_iso", out2, split="dev", focal_model="focal-a", role_bindings={"judge": "secret-judge"})
    br.run_portfolio([sel1], br.benchmark.uninformed_solver(), workers=2, sim_workers=0)
    br.run_portfolio([sel2], br.benchmark.uninformed_solver(), workers=2, sim_workers=0)

    a_ready = threading.Event()
    b_done = threading.Event()
    b_err: list[BaseException] = []

    def _thread_a() -> None:
        with roles.using_role_clients({"judge": secret_client}):
            a_ready.set()
            assert b_done.wait(timeout=10.0)

    def _thread_b() -> None:
        try:
            assert a_ready.wait(timeout=10.0)
            br.portfolio_rows([sel1, sel2], grade_workers=2, role_clients=None)
        except BaseException as exc:
            b_err.append(exc)
        finally:
            b_done.set()

    ta = threading.Thread(target=_thread_a, name="thread-a-secret-holder")
    tb = threading.Thread(target=_thread_b, name="thread-b-unprivileged")
    ta.start()
    tb.start()
    ta.join(timeout=10.0)
    tb.join(timeout=10.0)
    assert len(b_err) == 1 and isinstance(b_err[0], br.Misconfigured)
    assert secret_calls["n"] == 0

    # Closed `_RoleScope.cache_for()` must raise ScoringError without opening a new SQLite handle.
    scope_ref: list[Any] = []
    with roles.using_role_clients({"judge": secret_client}):
        scope_ref.append(roles._active_scope())
    assert scope_ref[0] is not None
    with pytest.raises(br.ScoringError, match="closed"):
        scope_ref[0].cache_for(tmp_path / "leaked.sqlite")
    assert not (tmp_path / "leaked.sqlite").exists()


def test_hf_fetch_rejects_plaintext_http_strips_cross_host_redirect_and_client_scrubs_echoed_key(tmp_path, monkeypatch):
    """HF token is HTTPS-only and stripped on cross-host redirects; OpenAICompatibleClient scrubs echoed keys from all errors."""
    secret_hf = "hf_secret_https_only_98765"
    monkeypatch.setenv("HF_TOKEN", secret_hf)
    payload = b"redirected payload"
    digest = hashlib.sha256(payload).hexdigest()

    # 1. Plaintext http://huggingface.co never receives Authorization (and gated=True refuses immediately).
    seen_headers: list[tuple[str, str | None]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append((str(req.url), req.headers.get("authorization")))
        if str(req.url) == "https://huggingface.co/datasets/org/pub/resolve/main/redir.bin":
            return httpx.Response(302, headers={"Location": "https://cdn.other-host.test/blob.bin"})
        return httpx.Response(200, content=payload)

    transport = httpx.MockTransport(_handler)

    http_plain_src = br.Source(file="plain.bin", sha256=digest, url="http://huggingface.co/datasets/org/pub/resolve/main/plain.bin", gated=False)
    br.dataset.fetch(http_plain_src, tmp_path / "r1", transport=transport)
    assert seen_headers[-1] == (http_plain_src.url, None)

    http_gated_src = br.Source(file="gated.bin", sha256=digest, url="http://huggingface.co/datasets/org/priv/resolve/main/gated.bin", gated=True)
    with pytest.raises(br.Misconfigured, match="https://"):
        br.dataset.fetch(http_gated_src, tmp_path / "r2", transport=transport)

    # 2. Cross-host redirect from https://huggingface.co -> https://cdn.other-host.test strips Authorization!
    seen_headers.clear()
    redir_src = br.Source(file="redir.bin", sha256=digest, url="https://huggingface.co/datasets/org/pub/resolve/main/redir.bin", gated=True)
    p = br.dataset.fetch(redir_src, tmp_path / "r3", transport=transport)
    assert p.read_bytes() == payload
    assert seen_headers == [
        ("https://huggingface.co/datasets/org/pub/resolve/main/redir.bin", f"Bearer {secret_hf}"),
        ("https://cdn.other-host.test/blob.bin", None),
    ]

    # 3. OpenAICompatibleClient scrubs echoed API key from 401/500/TransportError/invalid JSON error messages!
    secret_api = "sk-echoed-secret-key-xyz999"

    def _echo_401(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"bad key: {secret_api}"}})

    def _echo_500(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": f"upstream failed for {secret_api}"}})

    def _echo_transport(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed with {secret_api}")

    for handler, exc_cls in ((_echo_401, br.Misconfigured), (_echo_500, br.Unavailable), (_echo_transport, br.Unavailable)):
        with (
            roles.OpenAICompatibleClient(
                "gpt-4o",
                base_url="https://api.example.test/v1",
                api_key=secret_api,
                retries=0,
                transport=httpx.MockTransport(handler),
            ) as client,
            pytest.raises(exc_cls) as exc_info,
        ):
            client.complete(br.ModelRequest(messages=({"role": "user", "content": "hi"},)))
        assert secret_api not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)


@pytest.mark.parametrize(
    ("model", "field"),
    [
        ("o4-mini", "max_completion_tokens"),
        ("openai/o3", "max_completion_tokens"),
        ("gpt-5-mini", "max_completion_tokens"),
        ("gpt-6-luna", "max_completion_tokens"),
        ("openai/gpt-6.3-astra", "max_completion_tokens"),
        ("O1-preview", "max_completion_tokens"),
        ("gpt-4o", "max_tokens"),
        ("gpt-4o1-custom", "max_tokens"),
        ("meta/llama-o3-finetune", "max_tokens"),
    ],
)
def test_output_cap_is_sent_under_the_field_the_model_family_accepts(model, field):
    """OpenAI's reasoning families reject `max_tokens`; the cap reaches them, and survives the loopback proxy."""
    bodies: list[dict[str, Any]] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"model": model, "choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    request = br.ModelRequest(messages=({"role": "user", "content": "x"},), max_tokens=321)
    with roles.OpenAICompatibleClient(
        model, base_url="https://api.example.test/v1", api_key="k", transport=httpx.MockTransport(_capture)
    ) as client:
        client.complete(request)
        client.complete(br.ModelRequest(messages=({"role": "user", "content": "x"},)))
    other = "max_tokens" if field == "max_completion_tokens" else "max_completion_tokens"
    assert bodies[0][field] == 321 and other not in bodies[0]
    assert "max_tokens" not in bodies[1] and "max_completion_tokens" not in bodies[1]

    seen: list[br.ModelRequest] = []

    def _record(req: br.ModelRequest) -> br.ModelCompletion:
        seen.append(req)
        return br.ModelCompletion(text="ok", usage=br.Usage(requests=1))

    with br.LoopbackProxy({"judge": _StubModelClient(model, _record)}) as proxy, roles.ProxyModelClient(proxy.url, "judge", model) as worker:
        worker.complete(request)
    assert [req.max_tokens for req in seen] == [321]


def test_loopback_proxy_validation_usage_requests_fidelity_and_idempotent_start():
    """`LoopbackProxy` returns HTTP 400 on bad payloads, preserves exact `usage.requests`, and guards double-start."""
    stub_zero = _StubModelClient(
        "cached-model",
        lambda _r: br.ModelCompletion(text="cached", usage=br.Usage(requests=0, input_tokens=10, output_tokens=5, cache_hits=1)),
    )
    stub_multi = _StubModelClient(
        "multi-model",
        lambda _r: br.ModelCompletion(text="retried", usage=br.Usage(requests=3, input_tokens=30, output_tokens=15)),
    )
    with br.LoopbackProxy({"zero": stub_zero, "multi": stub_multi}) as proxy:
        # Idempotent double start keeps the same bound server/URL.
        first_url = proxy.url
        assert proxy.start() is proxy
        assert proxy.url == first_url

        # 200 OK preserves requests=0 and requests=3 faithfully through ProxyModelClient.
        with roles.ProxyModelClient(proxy.url, "zero", "cached-model") as c0:
            comp0 = c0.complete(br.ModelRequest(messages=({"role": "user", "content": "x"},)))
            assert comp0.usage.requests == 0 and comp0.usage.cache_hits == 1
        with roles.ProxyModelClient(proxy.url, "multi", "multi-model") as c3:
            comp3 = c3.complete(br.ModelRequest(messages=({"role": "user", "content": "x"},)))
            assert comp3.usage.requests == 3

        # Malformed bodies return HTTP 400 instead of unhandled handler exceptions.
        r_list = httpx.post(f"{proxy.url}/chat/completions", content=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
        assert r_list.status_code == 400
        r_bad_msgs = httpx.post(
            f"{proxy.url}/chat/completions",
            json={"model": "role:zero", "messages": "not-a-list"},
        )
        assert r_bad_msgs.status_code == 400
        r_bad_tools = httpx.post(
            f"{proxy.url}/chat/completions",
            json={"model": "role:zero", "messages": [{"role": "user", "content": "hi"}], "tools": ["bad"]},
        )
        assert r_bad_tools.status_code == 400
        r_bad_temp = httpx.post(
            f"{proxy.url}/chat/completions",
            json={"model": "role:zero", "messages": [{"role": "user", "content": "hi"}], "temperature": "hot"},
        )
        assert r_bad_temp.status_code == 400


def test_judge_ask_sends_the_upstream_prompt_verbatim_and_returns_the_reply_unparsed(tmp_path):
    replies = iter(["Rating: [[7]]", "Rating: [[3]]"])
    client = _StubModelClient("judge-v1", lambda _r: br.ModelCompletion(text=next(replies), observed_model="judge-v1-0613"))
    messages = [{"role": "system", "content": "Upstream system prompt."}, {"role": "user", "content": "[Question]\nQ\n[Answer]\nA"}]

    with br.RubricJudge(client, cache_path=tmp_path / "judge.sqlite") as judge:
        first = judge.ask(messages, temperature=0.0, max_tokens=2048)
        again = judge.ask(messages, temperature=0.0, max_tokens=2048)
        redraw = judge.ask(messages, temperature=0.0, max_tokens=2048, sample=1)

    assert (first.text, first.observed_model) == ("Rating: [[7]]", "judge-v1-0613")
    assert (again.text, again.usage.cache_hits) == ("Rating: [[7]]", 1)
    assert redraw.text == "Rating: [[3]]"
    assert len(client.requests) == 2
    sent = client.requests[0]
    assert list(sent.messages) == messages
    assert (sent.temperature, sent.max_tokens, sent.role, sent.response_format) == (0.0, 2048, "judge", None)


def test_judge_ask_reports_an_outage_as_a_scoring_error_and_stops_on_misconfiguration():
    def _outage(_request):
        raise TimeoutError("judge endpoint timed out")

    with pytest.raises(br.ScoringError, match="call failed"):
        br.RubricJudge(_StubModelClient("judge-v1", _outage)).ask([{"role": "user", "content": "x"}])

    def _bad_key(_request):
        raise br.Misconfigured("bad judge key")

    with pytest.raises(br.Misconfigured):
        br.RubricJudge(_StubModelClient("judge-v1", _bad_key)).ask([{"role": "user", "content": "x"}])


def test_scorer_module_stops_the_run_when_an_upstream_scorer_library_is_missing():
    from benchrunner.sets import _scorer_deps

    assert _scorer_deps.scorer_module("json", benchmark="demo").__name__ == "json"
    with pytest.raises(br.Misconfigured, match="demo: the upstream scorer needs `no_such_scorer_lib`"):
        _scorer_deps.scorer_module("no_such_scorer_lib.sub", benchmark="demo")
    with pytest.raises(br.Misconfigured):
        _scorer_deps.require_scorer_modules("demo", "json", "no_such_scorer_lib")


def test_judge_ask_passes_structured_output_settings_through_and_keys_the_cache_on_them(tmp_path):
    client = _StubModelClient("judge-v1", lambda _r: br.ModelCompletion(text='{"correct": "yes"}'))
    schema = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": {"type": "object"}}}
    messages = [{"role": "user", "content": "Judge this."}]

    with br.RubricJudge(client, cache_path=tmp_path / "judge.sqlite") as judge:
        judge.ask(messages, temperature=None, max_tokens=4096, response_format=schema)
        judge.ask(messages, temperature=None, max_tokens=4096)

    assert [request.response_format for request in client.requests] == [schema, None]
    assert client.requests[0].temperature is None


def test_verify_answers_a_role_with_the_reply_the_benchmark_supplies_for_its_upstream_format():
    from benchrunner import conformance

    bench = dataclasses.replace(
        br.BENCHMARKS["planted"],
        roles=(br.ModelRole(name="judge", grading=True), br.ModelRole(name="counterparty")),
        conformance_replies={"judge": lambda request: f"Decision: TRUE ({len(request.messages)} message)"},
    )
    _focal, clients = conformance._synthesize_mock_role_clients(bench)
    request = br.ModelRequest(messages=({"role": "user", "content": "Is the answer present?"},), role="judge")

    assert clients["judge"].complete(request).text == "Decision: TRUE (1 message)"
    assert clients["counterparty"].complete(request).text == "[counterparty] Acknowledged."

    # An adapter that reads more than text (token log-probabilities) supplies the whole completion.
    weighted = (br.TokenLogprob(token="M", logprob=-0.1, top={"M": -0.1, "m": -2.4}),)
    bench = dataclasses.replace(bench, conformance_replies={"judge": lambda _request: br.ModelCompletion(text="M", logprobs=weighted)})
    _focal, clients = conformance._synthesize_mock_role_clients(bench)
    completion = clients["judge"].complete(request)
    assert (completion.text, completion.logprobs, completion.usage.requests) == ("M", weighted, 1)
    assert completion.observed_model == clients["judge"].model_id


def _letter_benchmark(name: str, *, floor: float, free_point: bool = False, uncredited: int = 0) -> br.Benchmark:
    """Six one-letter questions; the reference of `u-0` is `(Q)`, which the scorer cuts off and so can never credit."""

    def grade(_case, output, answer):
        text = str((output or {}).get("text") or "").split("Q")[0]
        return {"exact": float(text == answer or (free_point and not text))}

    bench = br.generate.benchmark(
        name,
        lambda _raw: [br.generate.pair(f"u-{i}", f"Pick option {i}.", "(Q)" if uncredited and i == 0 else "(A)") for i in range(6)],
        grade_fn=grade,
        metric="exact",
        scale=br.Scale(floor=floor, ceiling=1.0, exact_ceiling=True),
    )
    return dataclasses.replace(bench, uncredited_references=uncredited)


def test_check_lets_an_empty_reply_fall_short_of_a_chance_floor_but_not_beat_it(tmp_path):
    chance = _letter_benchmark("letters_chance", floor=0.25)
    br.ingest(chance, tmp_path)
    checks = {c.impostor: c for c in br.check(chance, tmp_path / "letters_chance", tmp_path / "chk", workers=2)}
    assert (checks["empty_floor"].expected, checks["empty_floor"].got) == (0.25, 0.0)
    assert checks["empty_floor"].passed and checks["gold"].passed

    gifted = _letter_benchmark("letters_gifted", floor=0.25, free_point=True)
    br.ingest(gifted, tmp_path)
    checks = {c.impostor: c for c in br.check(gifted, tmp_path / "letters_gifted", tmp_path / "chk2", workers=2)}
    assert checks["empty_floor"].got == 1.0 and not checks["empty_floor"].passed
    assert "free points" in checks["empty_floor"].note


def test_check_expects_exactly_the_declared_number_of_references_upstream_cannot_credit(tmp_path):
    declared = _letter_benchmark("letters_quirk", floor=0.0, uncredited=1)
    br.ingest(declared, tmp_path)
    directory = tmp_path / "letters_quirk"
    (check,) = [c for c in br.check(declared, directory, tmp_path / "chk", workers=2) if c.impostor.startswith("gold")]
    assert (check.impostor, check.expected, check.got, check.passed) == ("gold_uncredited", 1.0, 1.0, True)

    # An undeclared shortfall still fails as a gold mean below the ceiling, and a stale count fails in either direction.
    (undeclared,) = [c for c in br.check(dataclasses.replace(declared, uncredited_references=0), directory, tmp_path / "chk2", workers=2) if c.impostor == "gold"]
    assert not undeclared.passed and undeclared.got == pytest.approx(5 / 6)
    (stale,) = [c for c in br.check(dataclasses.replace(declared, uncredited_references=2), directory, tmp_path / "chk3", workers=2) if c.impostor == "gold_uncredited"]
    assert not stale.passed and "u-0" in stale.note


def test_closed_check_expects_exactly_the_declared_references_upstream_cannot_credit(tmp_path):
    """A multiple-choice benchmark whose upstream scores one row as wrong whatever the answer: the same rule as above."""
    pairs = [br.closed.pair(f"q-{i}", "", [(f"Pick option {i}?", ["yes", "no", "maybe"], i % 3)], fixed=True, split="dev") for i in range(6)]

    def grade(case, output, answer):
        metrics = dict(br.closed.grade(case, output, answer))
        return {**metrics, "correct": 0.0} if case.id == "q-0" else metrics

    declared = dataclasses.replace(br.closed.benchmark("letters_closed_quirk", lambda _: pairs, grade_fn=grade), uncredited_references=1)
    assert declared.scale.exact_ceiling
    br.ingest(declared, tmp_path)
    directory = tmp_path / declared.name

    def knowing(bench, scratch):
        (row,) = [c for c in br.check(bench, directory, tmp_path / scratch, workers=2) if c.impostor.startswith("knowing")]
        return row

    row = knowing(declared, "chk")
    assert (row.impostor, row.expected, row.got, row.passed) == ("knowing_uncredited", 1.0, 1.0, True)
    undeclared = knowing(dataclasses.replace(declared, uncredited_references=0), "chk2")
    assert undeclared.impostor == "knowing" and not undeclared.passed and undeclared.got == pytest.approx(5 / 6)
    stale = knowing(dataclasses.replace(declared, uncredited_references=2), "chk3")
    assert not stale.passed and "q-0" in stale.note


def test_cli_check_reports_a_benchmark_that_is_not_ingested_as_skipped(tmp_path):
    """One un-ingested member (a gated dataset, say) must not turn `check` over many benchmarks into a traceback."""
    from typer.testing import CliRunner

    from benchrunner.cli import app

    result = CliRunner().invoke(app, ["check", "gsm8k", "--data", str(tmp_path)])
    assert result.exit_code == 1
    assert "SKIP gsm8k" in result.output and "not ingested" in result.output and "Traceback" not in result.output


def test_check_applies_the_readiness_probe_before_replaying_anything(tmp_path):
    """A gold answer that equals the key never reaches the library a real answer needs, so `check` asks first."""

    def unready():
        raise br.Misconfigured("letters_unready: the upstream scorer needs `sympy`, which is not installed; run `uv sync --extra scorers`")

    bench = dataclasses.replace(_letter_benchmark("letters_unready", floor=0.0), check_ready=unready)
    br.ingest(bench, tmp_path)
    with pytest.raises(br.Misconfigured, match="needs `sympy`"):
        br.check(bench, tmp_path / bench.name, tmp_path / "chk", workers=2)
    assert all(c.passed for c in br.check(dataclasses.replace(bench, check_ready=None), tmp_path / bench.name, tmp_path / "chk2", workers=2))


def test_check_and_verify_leave_out_the_cases_this_host_cannot_grade_and_say_how_many(tmp_path, monkeypatch):
    """A scorer that needs upstream's environment declares which cases this host can grade; the rest are a host gap,
    counted and reported, and neither a scorer defect nor a score."""
    from benchrunner import conformance, dataset

    blocked: set[str] = set()

    def grade(case, output, answer):
        if case.id in blocked:
            raise br.ScoringError(f"{case.id}: needs a library this host lacks")
        return {"exact": float(str((output or {}).get("text") or "") == answer)}

    plain = br.generate.benchmark(
        "letters_host_gap",
        lambda _raw: [br.generate.pair(f"h-{i}", f"Pick option {i}.", "(A)") for i in range(24)],
        grade_fn=grade,
        metric="exact",
        scale=br.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
    )
    aware = dataclasses.replace(plain, measurable_here=lambda case, _answer: case.id not in blocked)
    br.ingest(aware, tmp_path)
    directory = tmp_path / aware.name
    dev = [case.id for case in dataset.cases(directory, split="dev")]
    assert len(dev) >= 4
    blocked.add(dev[0])  # the first case `verify` would otherwise sample

    checks = {c.impostor: c for c in br.check(aware, directory, tmp_path / "chk", workers=2)}
    assert (checks["unmeasurable_here"].expected, checks["unmeasurable_here"].got, checks["unmeasurable_here"].passed) == (1.0, 1.0, True)
    assert checks["gold"].passed and checks["gold"].got == 1.0 and checks["empty_floor"].passed
    # Without the declaration the same host gap reads as a failing scorer.
    assert not all(c.passed for c in br.check(plain, directory, tmp_path / "chk2", workers=2))

    def replay_errors(bench):  # the live replay's findings; the synthetic benchmark's catalog metadata is not at issue
        report = conformance.verify_benchmark(bench, tmp_path, sample_limit=3)
        return report, [issue.check for issue in report.issues if issue.severity == "error" and issue.check.startswith("e2e.")]

    monkeypatch.setitem(br.BENCHMARKS, aware.name, aware)
    report, errors = replay_errors(aware)
    assert errors == [] and report.metrics["e2e_cases"] == 3
    (gap,) = [issue for issue in report.issues if issue.check == "e2e.host_gap"]
    assert gap.severity == "warning" and "passed over 1 case" in gap.message
    monkeypatch.setitem(br.BENCHMARKS, plain.name, plain)
    assert "e2e.gold_scoring_errors" in replay_errors(plain)[1]

    blocked.update(f"h-{i}" for i in range(24))  # nothing gradable: skipped as not ready, not passed on an empty sample
    with pytest.raises(br.Misconfigured, match="can grade none"):
        br.check(aware, directory, tmp_path / "chk3", workers=2)
    skipped = conformance.verify_benchmark(aware, tmp_path, sample_limit=3)
    assert [issue.check for issue in skipped.issues if issue.severity == "warning"][-1] == "e2e.not_ready"


def test_check_refuses_a_judge_graded_benchmark_cleanly_and_runs_it_when_the_judge_is_bound(tmp_path, monkeypatch):
    """`check` binds no model: a benchmark whose scorer asks a judge is skipped, not crashed into and not passed."""

    def grade(_case, output, answer):
        verdict = roles.judge_for_role("judge").ask([{"role": "user", "content": f"{(output or {}).get('text')} vs {answer}"}])
        return {"exact": float(verdict.text == "A")}

    judged = dataclasses.replace(
        br.generate.benchmark(
            "letters_judged",
            lambda _raw: [br.generate.pair(f"j-{i}", f"Pick option {i}.", "(A)") for i in range(4)],
            grade_fn=grade,
            metric="exact",
            scale=br.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        ),
        roles=(br.ModelRole(name="judge", grading=True),),
    )
    plain = _letter_benchmark("letters_plain", floor=0.0)
    for bench in (judged, plain):
        br.ingest(bench, tmp_path)
    with pytest.raises(br.Misconfigured, match=r"asks model role.*judge"):
        br.check(judged, tmp_path / judged.name, tmp_path / "chk", workers=2)

    monkeypatch.setitem(br.BENCHMARKS, judged.name, judged)
    monkeypatch.setitem(br.BENCHMARKS, plain.name, plain)
    from typer.testing import CliRunner

    from benchrunner.cli import app

    cli = CliRunner()
    alone = cli.invoke(app, ["check", judged.name, "--data", str(tmp_path)])
    assert alone.exit_code == 1 and alone.exception.__class__ is SystemExit and "SKIP letters_judged" in alone.output
    both = cli.invoke(app, ["check", f"{judged.name},{plain.name}", "--data", str(tmp_path)])
    assert both.exit_code == 0 and "SKIP letters_judged" in both.output and "OK   letters_plain" in both.output

    # With a judge bound the same check runs: gold is whatever that judge says of the references.
    class _Says:
        def __init__(self, text):
            self.text, self.model_id = text, "judge-x"

        def complete(self, request):
            return br.ModelCompletion(text=self.text, requested_model=self.model_id, observed_model=self.model_id)

    with roles.using_role_clients({"judge": _Says("A")}):
        checks = {c.impostor: c for c in br.check(judged, tmp_path / judged.name, tmp_path / "chk2", workers=2)}
    assert checks["gold"].passed and checks["gold"].got == 1.0


def test_check_skips_a_benchmark_with_no_reference_solver_instead_of_crashing(tmp_path, monkeypatch):
    """An episode benchmark that ships no gold solver has nothing for `check` to replay: one line and exit 1, no traceback."""
    from typer.testing import CliRunner

    from benchrunner.cli import app

    class _OneStep:
        def reset(self, seed: int) -> br.Observation:
            return br.Observation(text="go", open_action=True, question="Say anything")

        def step(self, choice: str) -> tuple[br.Observation, br.Outcome]:
            return br.Observation(text="done"), br.Outcome(done=True, success=False, reward=0.0)

    bench = br.episode.episode_benchmark("no_reference", area="Dialogue", make_env=_OneStep, mission="Chat", dev=(1, 2), heldout=(3,), max_ticks=2)
    assert bench.gold_solver is None and bench.knowing is None
    br.ingest(bench, tmp_path)
    with pytest.raises(br.Misconfigured, match="no reference solver"):
        br.check(bench, tmp_path / bench.name, tmp_path / "chk", workers=2)
    monkeypatch.setitem(br.BENCHMARKS, bench.name, bench)
    alone = CliRunner().invoke(app, ["check", bench.name, "--data", str(tmp_path)])
    assert alone.exit_code == 1 and alone.exception.__class__ is SystemExit and "SKIP no_reference" in alone.output


def test_verify_expects_an_unmeasured_floor_only_where_upstream_leaves_an_idle_trial_unscored(tmp_path):
    """Upstream's evaluator may fail on a trial with no scorable action; reproduced, that floor is unmeasured, not 0."""
    from benchrunner import conformance

    def grade(_case, output, answer):
        text = str((output or {}).get("text") or "")
        if not text:
            raise br.ScoringError("upstream cannot score a trial without a decision")
        return {"exact": float(text == answer)}

    def build(name: str, **changes) -> br.Benchmark:
        bench = br.generate.benchmark(
            name,
            lambda _raw: [br.generate.pair(f"d-{i}", f"Decide {i}.", "(A)") for i in range(4)],
            grade_fn=grade,
            metric="exact",
            scale=br.Scale(floor=0.0, ceiling=1.0, exact_ceiling=True),
        )
        bench = dataclasses.replace(bench, **changes)
        br.ingest(bench, tmp_path)
        return bench

    def errors(bench: br.Benchmark) -> set[str]:
        issues = conformance.check_scorer_and_e2e(bench, tmp_path, tmp_path / f"scratch-{bench.name}", sample_limit=3, workers=2)
        return {issue.check for issue in issues if issue.severity == "error"}

    # Undeclared, an unmeasured floor is the scorer failing; declared, the gold arm carries the checks and its own peer the comparison.
    assert {"e2e.floor_scoring_errors", "e2e.floor_coverage"} <= errors(build("idle_undeclared"))
    assert errors(build("idle_declared", unscored_when_idle=True)) == set()
    # The declaration cannot go stale, and it needs an arm that does get scored.
    scored = dataclasses.replace(_letter_benchmark("idle_stale", floor=0.0), unscored_when_idle=True)
    br.ingest(scored, tmp_path)
    assert errors(scored) == {"e2e.floor_measured"}
    assert "e2e.unscored_when_idle" in errors(build("idle_no_gold", unscored_when_idle=True, gold_solver=None))


def test_verify_excuses_only_as_many_gold_shortfalls_as_upstream_cannot_credit(tmp_path):
    from benchrunner import conformance

    def errors(bench: br.Benchmark) -> set[str]:
        br.ingest(bench, tmp_path)
        issues = conformance.check_scorer_and_e2e(bench, tmp_path, tmp_path / f"scratch-{bench.name}", sample_limit=6, workers=2)
        return {issue.check for issue in issues if issue.severity == "error"}

    declared = _letter_benchmark("quirk_declared", floor=0.0, uncredited=1)
    assert errors(declared) == set()
    assert errors(dataclasses.replace(declared, name="quirk_undeclared", uncredited_references=0)) == {"e2e.gold_ceiling"}


def test_token_logprobs_reach_the_adapter_from_the_endpoint_through_the_proxy_and_the_judge_cache(tmp_path):
    bodies: list[dict[str, Any]] = []
    wire = {"content": [{"token": "M", "logprob": -0.105, "top_logprobs": [{"token": "M", "logprob": -0.105}, {"token": "m", "logprob": -2.303}]}]}

    def _endpoint(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        choice = {"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "M"}}
        if bodies[-1].get("logprobs"):
            choice["logprobs"] = wire
        return httpx.Response(200, json={"model": "judge-v1", "choices": [choice], "usage": {"prompt_tokens": 9, "completion_tokens": 1}})

    expected = (br.TokenLogprob(token="M", logprob=-0.105, top={"M": -0.105, "m": -2.303}),)
    messages = [{"role": "user", "content": "Which output is better?"}]
    with (
        roles.OpenAICompatibleClient("judge-v1", base_url="https://api.example.test/v1", transport=httpx.MockTransport(_endpoint)) as real,
        br.LoopbackProxy({"judge": real}) as proxy,
        # A worker process reaches the judge only through the proxy, so the logprobs must survive both hops.
        roles.ProxyModelClient(proxy.url, "judge", "judge-v1") as worker_side,
        br.RubricJudge(worker_side, cache_path=tmp_path / "judge.sqlite") as judge,
    ):
        first = judge.ask(messages, temperature=1.0, max_tokens=1, top_logprobs=5)
        cached = judge.ask(messages, temperature=1.0, max_tokens=1, top_logprobs=5)
        plain = judge.ask(messages, temperature=1.0, max_tokens=1)

    assert first.logprobs == expected
    assert cached.logprobs == expected and cached.usage.cache_hits == 1
    assert plain.logprobs == ()  # a request that did not ask is a different cache entry and carries none
    assert [(b.get("logprobs"), b.get("top_logprobs")) for b in bodies] == [(True, 5), (None, None)]


# -- 7. Unified HTTP codecs, multimodal forwarding & ClaudeCodeClient ---------------------


def _b64(raw: bytes) -> str:
    import base64

    return base64.b64encode(raw).decode("ascii")


def test_claude_code_protocol_inference_spec_parsing_and_model_normalization():
    """`claude-code` is inferred before `anthropic`/`base_url`, parses effort specs, and normalizes for self-judging."""
    assert roles.infer_protocol("claude-code") == "claude-code"
    assert roles.infer_protocol("claude-code:sonnet:medium") == "claude-code"
    assert roles.infer_protocol("claude-code/opus:high") == "claude-code"
    assert roles.infer_protocol("claude-code:sonnet:medium", base_url="https://openrouter.ai/api/v1") == "claude-code"
    assert roles.infer_protocol("claude-sonnet-4-5") == "anthropic"
    assert roles.infer_protocol("gemini-2.5-pro") == "gemini"
    assert roles.infer_protocol("gpt-4o") == "openai"

    assert roles.parse_claude_code_spec("claude-code") == ("sonnet", "medium")
    assert roles.parse_claude_code_spec("claude-code:opus") == ("opus", "medium")
    assert roles.parse_claude_code_spec("claude-code:sonnet:xhigh") == ("sonnet", "xhigh")
    assert roles.parse_claude_code_spec("claude-code/haiku:max") == ("haiku", "max")
    with pytest.raises(br.Misconfigured, match="effort"):
        roles.parse_claude_code_spec("claude-code:sonnet:turbo")
    with pytest.raises(br.Misconfigured, match="invalid Claude Code"):
        roles.parse_claude_code_spec("claude-code:sonnet:medium:extra")

    assert br.normalize_model_id("claude-code:sonnet:medium") == "claude-sonnet"
    assert br.normalize_model_id("claude-code") == "claude-sonnet"
    assert br.normalize_model_id("claude-code:opus:xhigh") == "claude-opus"
    assert br.normalize_model_id("claude-code:haiku:low") == "claude-haiku"
    assert br.normalize_model_id("claude-code:claude-sonnet-4-5:max") == "claude-sonnet-4-5"
    assert br.normalize_model_id("claude-code:anthropic/claude-sonnet-4-5:high") == "claude-sonnet-4-5"
    assert br.normalize_model_id("o4-mini:high") == "o4-mini"

    ok_comp = br.ModelCompletion(requested_model="claude-code:sonnet:medium", observed_model="claude-sonnet-4-5-20250929")
    assert ok_comp.model_downgraded is False
    bad_comp = br.ModelCompletion(requested_model="claude-code:sonnet:medium", observed_model="claude-haiku-4-5")
    assert bad_comp.model_downgraded is True


def test_claude_code_client_multimodal_stream_json_env_stripping_and_errors(tmp_path, monkeypatch):
    """`ClaudeCodeClient` encodes multimodal `stream-json` with MIME sniffing, strips env secrets, bounds concurrency, and maps errors."""
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    # 1. Missing `claude` binary raises Misconfigured immediately (direct and via make_model_client).
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(br.Misconfigured, match="not found on PATH"):
        roles.ClaudeCodeClient("claude-code:sonnet:medium")
    with pytest.raises(br.Misconfigured, match="not found on PATH"):
        roles.make_model_client("claude-code:sonnet:medium")

    # 2. Works without API keys/base_url; strips CLAUDECODE & ANTHROPIC_API_KEY; sniffs JPEG/PNG/GIF/WEBP magic bytes.
    monkeypatch.setattr(shutil, "which", lambda _name: "/fake/bin/claude")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-be-stripped")

    jpeg_b64 = _b64(b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 16)
    png_b64 = _b64(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    gif_b64 = _b64(b"GIF89a" + b"\x00" * 16)
    webp_b64 = _b64(b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 16)

    captured: list[dict[str, Any]] = []
    inflight = {"cur": 0, "peak": 0}
    lock = threading.Lock()
    scripted: list[dict[str, Any]] = []

    def _fake_run_managed(argv, *, cwd, env, scratch, hard_timeout_s, stdin_bytes=None, name="cmd", **_kw):
        with lock:
            inflight["cur"] += 1
            inflight["peak"] = max(inflight["peak"], inflight["cur"])
            spec = scripted.pop(0) if scripted else {}
        try:
            if spec.get("sleep"):
                time.sleep(spec["sleep"])
            captured.append({"argv": list(argv), "env": dict(env), "stdin": stdin_bytes.decode("utf-8") if stdin_bytes else ""})
            out_p = scratch / f"{name}.stdout.log"
            err_p = scratch / f"{name}.stderr.log"
            out_p.write_text(spec.get("stdout", ""), encoding="utf-8")
            err_p.write_text(spec.get("stderr", ""), encoding="utf-8")
            return br.ManagedRun(
                returncode=int(spec.get("rc", 0)),
                timed_out=bool(spec.get("timed_out", False)),
                limit_stop=None,
                cleanup_status=br.CleanupStatus.OK,
                stdout_path=out_p,
                stderr_path=err_p,
                seconds=0.01,
            )
        finally:
            with lock:
                inflight["cur"] -= 1

    monkeypatch.setattr(roles, "run_managed", _fake_run_managed)

    ok_stream = "\n".join(
        [
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "model": "claude-sonnet-4-5-20250929",
                        "content": [{"type": "text", "text": 'Status: "success"'}],
                        "usage": {"input_tokens": 120, "output_tokens": 18, "cache_read_input_tokens": 40},
                    },
                }
            ),
            json.dumps({"type": "result", "is_error": False, "result": 'Status: "success"'}),
        ]
    )
    scripted.append({"stdout": ok_stream})

    client = roles.make_model_client("claude-code:sonnet:medium")
    assert isinstance(client, roles.ClaudeCodeClient)
    assert client.model_id == "claude-code:sonnet:medium"

    mm_messages = (
        {"role": "system", "content": "Judge strictly."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect screenshots:"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{jpeg_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{png_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{gif_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{webp_b64}"}},
            ],
        },
    )
    comp = client.complete(br.ModelRequest(messages=mm_messages))
    assert comp.text == 'Status: "success"'
    assert comp.requested_model == "claude-code:sonnet:medium"
    assert comp.observed_model == "claude-sonnet-4-5-20250929"
    assert comp.model_downgraded is False
    assert comp.usage.requests == 1 and comp.usage.input_tokens == 120 and comp.usage.output_tokens == 18
    assert comp.usage.cache_hits == 1 and comp.usage.cost_usd == 0.0

    call0 = captured[0]
    assert call0["argv"] == [
        "/fake/bin/claude",
        "-p",
        "--model",
        "sonnet",
        "--effort",
        "medium",
        "--tools",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--system-prompt",
        "Judge strictly.",
    ]
    assert "CLAUDECODE" not in call0["env"] and "ANTHROPIC_API_KEY" not in call0["env"]
    ndjson_payload = json.loads(call0["stdin"].strip())
    assert ndjson_payload["type"] == "user"
    img_mimes = [b["source"]["media_type"] for b in ndjson_payload["message"]["content"] if b["type"] == "image"]
    assert img_mimes == ["image/jpeg", "image/png", "image/gif", "image/webp"]

    # 3. Concurrency semaphore caps peak simultaneous subprocesses to max_concurrency=2.
    scripted.extend({"stdout": ok_stream, "sleep": 0.03} for _ in range(4))
    bounded = roles.ClaudeCodeClient("claude-code:sonnet:medium", max_concurrency=2, retries=0, retry_backoff=0.0)
    inflight["peak"] = 0
    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(lambda _: bounded.complete(br.ModelRequest(messages=({"role": "user", "content": "hi"},))), range(4)))
    assert len(replies) == 4 and inflight["peak"] <= 2

    # 4. Error mapping: transient exit -> retry & succeed; timeout -> Unavailable; auth/login error -> immediate Misconfigured.
    scripted.extend([{"rc": 1, "stderr": "temporary overloaded"}, {"stdout": ok_stream}])
    retrying = roles.ClaudeCodeClient("claude-code:sonnet:medium", retries=1, retry_backoff=0.0)
    assert retrying.complete(br.ModelRequest(messages=({"role": "user", "content": "retry me"},))).text == 'Status: "success"'

    scripted.append({"timed_out": True})
    with pytest.raises(br.Unavailable, match="timed out"):
        bounded.complete(br.ModelRequest(messages=({"role": "user", "content": "slow"},)))

    before_auth = len(captured)
    scripted.append({"stdout": json.dumps({"type": "result", "is_error": True, "result": "Not logged in · Please run /login"})})
    with pytest.raises(br.Misconfigured, match="Not logged in"):
        retrying.complete(br.ModelRequest(messages=({"role": "user", "content": "auth"},)))
    assert len(captured) - before_auth == 1  # zero retries on auth misconfiguration

    # 5. Works seamlessly with RubricJudge SQLite cache and LoopbackProxy + ProxyModelClient!
    scripted.append({"stdout": ok_stream})
    with (
        br.LoopbackProxy({"judge": bounded}) as proxy,
        roles.ProxyModelClient(proxy.url, "judge", bounded.model_id) as pclient,
        br.RubricJudge(pclient, cache_path=tmp_path / "cc_judge.sqlite") as judge,
    ):
        r1 = judge.ask(mm_messages)
        r2 = judge.ask(mm_messages)
    assert r1.text == 'Status: "success"' and r1.observed_model == "claude-sonnet-4-5-20250929"
    assert r2.text == r1.text and r2.usage.cache_hits == 1


def test_anthropic_gemini_and_openai_multimodal_image_url_encoding_and_mime_sniffing():
    """All 3 HTTP codecs forward `image_url` data URIs natively with magic-byte MIME sniffing (plus Anthropic 529 retry)."""
    jpeg_b64 = _b64(b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 16)
    png_b64 = _b64(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    webp_b64 = _b64(b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 16)
    wrapped_jpeg = jpeg_b64[:12] + "\n" + jpeg_b64[12:]

    mm_req = br.ModelRequest(
        messages=(
            {"role": "system", "content": "Inspect carefully."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is shown?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{wrapped_jpeg}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{png_b64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{webp_b64}"}},
                    {"type": "image_url", "image_url": {"url": "https://example.test/remote.jpg"}},
                ],
            },
        ),
        max_tokens=64,
    )

    # 1. Anthropic translates image_url -> native base64/url image blocks and retries HTTP 529.
    ant_bodies: list[dict[str, Any]] = []

    def _ant_handler(req: httpx.Request) -> httpx.Response:
        ant_bodies.append(json.loads(req.content))
        if len(ant_bodies) == 1:
            return httpx.Response(529, json={"error": {"type": "overloaded_error", "message": "overloaded"}})
        return httpx.Response(
            200,
            json={"model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "ant ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 2}},
        )

    with roles.AnthropicClient("claude-sonnet-4-5", api_key="sk-ant", base_url="https://ant.test", retries=1, retry_backoff=0.0, transport=httpx.MockTransport(_ant_handler)) as c_ant:
        assert c_ant.complete(mm_req).text == "ant ok"
    assert len(ant_bodies) == 2
    ant_blocks = ant_bodies[0]["messages"][0]["content"]
    assert ant_blocks[0] == {"type": "text", "text": "What is shown?"}
    assert ant_blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64}}
    assert ant_blocks[2] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
    assert ant_blocks[3] == {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": webp_b64}}
    assert ant_blocks[4] == {"type": "image", "source": {"type": "url", "url": "https://example.test/remote.jpg"}}

    # 2. Gemini translates image_url -> native inline_data blocks with sniffed mime_type.
    gem_bodies: list[dict[str, Any]] = []

    def _gem_handler(req: httpx.Request) -> httpx.Response:
        gem_bodies.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={"modelVersion": "gemini-2.5-pro", "candidates": [{"content": {"parts": [{"text": "gem ok"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2}},
        )

    with roles.GeminiClient("gemini-2.5-pro", api_key="gk", base_url="https://gem.test", transport=httpx.MockTransport(_gem_handler)) as c_gem:
        assert c_gem.complete(mm_req).text == "gem ok"
    gem_parts = gem_bodies[0]["contents"][0]["parts"]
    assert gem_parts[0] == {"text": "What is shown?"}
    assert gem_parts[1] == {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64}}
    assert gem_parts[2] == {"inline_data": {"mime_type": "image/png", "data": png_b64}}
    assert gem_parts[3] == {"inline_data": {"mime_type": "image/webp", "data": webp_b64}}

    # 3. OpenAI normalizes mismatched data-URI MIME headers using magic bytes.
    oai_bodies: list[dict[str, Any]] = []

    def _oai_handler(req: httpx.Request) -> httpx.Response:
        oai_bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"model": "gpt-4o", "choices": [{"message": {"content": "oai ok"}, "finish_reason": "stop"}]})

    with roles.OpenAICompatibleClient("gpt-4o", base_url="https://oai.test/v1", transport=httpx.MockTransport(_oai_handler)) as c_oai:
        assert c_oai.complete(mm_req).text == "oai ok"
    oai_parts = oai_bodies[0]["messages"][1]["content"]
    assert oai_parts[1]["image_url"]["url"] == f"data:image/jpeg;base64,{jpeg_b64}"
    assert oai_parts[2]["image_url"]["url"] == f"data:image/png;base64,{png_b64}"
    assert oai_parts[4]["image_url"]["url"] == "https://example.test/remote.jpg"


def test_validate_role_bindings_and_open_role_clients_with_claude_code(monkeypatch):
    """Self-judging guard handles `claude-code:sonnet:medium`, and `open_role_clients` opens keyless CLI roles and deduplicates."""
    import shutil

    role = (br.ModelRole(name="judge", grading=True, official_model="gpt-6-luna"),)
    # Refuses self-judging against exact, effort-variant, and versioned Claude Sonnet focal models.
    for focal in ("claude-sonnet", "claude-code:sonnet:high", "anthropic/claude-sonnet-4-5", "claude-3-5-sonnet-20241022"):
        with pytest.raises(br.SelfJudgingError):
            br.validate_role_bindings("om2w", focal, role, {"judge": "claude-code:sonnet:medium"})

    # Distinct models & tiers are allowed and still emit official-judge divergence disclosure.
    for focal in ("openai/gpt-4o", "anthropic/claude-opus-4-5", "google/gemini-2.5-flash"):
        disclosures = br.validate_role_bindings("om2w", focal, role, {"judge": "claude-code:sonnet:medium"})
        assert any(d.kind == "judge_diverges_from_official" for d in disclosures)

    # Explicit opt-in self-judging emits disclosure instead of raising.
    opt_in = br.validate_role_bindings("om2w", "anthropic/claude-sonnet-4-5", role, {"judge": "claude-code:sonnet:medium"}, allow_self_judging=True)
    assert any(d.kind == "self_judging" for d in opt_in)

    # `open_role_clients` opens `claude-code` without API keys/base_url, deduplicates shared bindings, and filters `needed_roles`.
    monkeypatch.setattr(shutil, "which", lambda _name: "/fake/bin/claude")
    for env_k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_k, raising=False)

    with roles.open_role_clients(
        {
            "judge": "claude-code:sonnet:medium",
            "parser": roles.RoleBinding(model="claude-code:sonnet:medium"),
            "unused": roles.RoleBinding(model="gpt-4o", api_key_env="MISSING_UNUSED_KEY"),
        },
        needed_roles=("judge", "parser"),
    ) as clients:
        assert set(clients) == {"judge", "parser"}
        assert isinstance(clients["judge"], roles.ClaudeCodeClient)
        assert clients["judge"] is clients["parser"]

    # A judge nobody can reach stops the run before the first paid call.
    with pytest.raises(br.Misconfigured, match="set OPENAI_API_KEY"), roles.open_role_clients({"judge": "gpt-4o"}):
        pass
    with pytest.raises(br.Misconfigured, match="MISSING_REQUIRED_KEY"), roles.open_role_clients(
        {"judge": roles.RoleBinding(model="gpt-4o", api_key_env="MISSING_REQUIRED_KEY")}, needed_roles=("judge",)
    ):
        pass

    # Shared process-wide ProviderQuotaRegistry links live clients targeting the same quota.
    from benchrunner import resources

    resources.reset_provider_quotas()
    with (
        roles.OpenAICompatibleClient("gpt-4o", base_url="https://api.openai.com/v1", api_key="sk-shared") as c1,
        roles.OpenAICompatibleClient("gpt-4o", base_url="https://api.openai.com/v1", api_key="sk-shared") as c2,
        roles.OpenAICompatibleClient("gpt-4o", base_url="https://api.openai.com/v1", api_key="sk-other") as c3,
    ):
        assert c1._limit_for("gpt-4o") is c2._limit_for("gpt-4o")
        assert c1._limit_for("gpt-4o") is not c3._limit_for("gpt-4o")
    resources.reset_provider_quotas()
