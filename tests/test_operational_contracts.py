"""Operational contract & edge-case gate tests across all 6 hardening dimensions.

Covers:
1. Placeholder <-> Resource-Key Closure (`conformance`, `evaluate.check`, `benchrunner check`, WA/VWA adapters).
2. Lease Isolation & Dirty-on-Timeout (`engine.run_trials` & `BenchServer` with live local `127.0.0.1:0` HTTP replicas).
3. Record Size Budget (`check_record_size_budget`, bulky HAR & screenshot offload, exact score preservation).
4. Action / Menu Fuzzing (symbol-bearing `Choice.id`s across `Observation`/`Choice`, `episode.Trial`,
   `closed.with_probabilities`, and `BenchServer` HTTP `/step` round-trip).
5. Exception Attribution Matrix (`Unavailable`, `Misconfigured`, `InvalidOutput`, uncaught `RuntimeError`,
   `named_exception`, harness-owned `LimitStop`/`Truncated`, benchmark-owned `LimitStop`).
6. Pool Preflight Dry-Run (missing keys, unreachable closed port, missing reset strategy on `WARM_RESETTABLE`
   and `EPHEMERAL` failing fast with `trial_calls == 0` across `engine.run_trials`, `BenchServer`,
   `evaluate.check`, and `benchrunner check --resource-pool`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import socket
import threading
import time
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import benchrunner as br
from benchrunner import artifacts, benchmark, closed, conformance, dataset, engine, episode, evaluate, runner, score
from benchrunner.cli import app
from benchrunner.dataset import Case
from benchrunner.resources import LeaseMode, ReplicaPool, ReplicaSpec, ResetStrategy, ResourceState
from benchrunner.server import BenchServer
from benchrunner.sets import visualwebarena, webarena_verified
from benchrunner.types import (
    Choice,
    FunctionSolver,
    InvalidOutput,
    LimitStop,
    Misconfigured,
    ModelRole,
    Observation,
    Outcome,
    ScoringError,
    SolveResult,
    Status,
    Termination,
    Truncated,
    Unavailable,
)

# ---------------------------------------------------------------------------
# Shared test helpers (real local 127.0.0.1:0 HTTP replica & closed TCP port)
# ---------------------------------------------------------------------------


def _closed_local_port() -> int:
    """Reserve and immediately close a local ephemeral TCP port guaranteed to reject connections."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LocalReplicaServer:
    """Real local `127.0.0.1:0` HTTP server recording reads, mutations, health checks, and `/reset` POSTs."""

    def __init__(self, key: str) -> None:
        self.key = key
        self._lock = threading.Lock()
        self.requests: list[tuple[str, str]] = []
        self.reset_count = 0
        self.page_hits = 0
        self.mutate_hits = 0
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                with parent._lock:
                    parent.requests.append(("GET", self.path))
                    if self.path.startswith("/page"):
                        parent.page_hits += 1
                body = json.dumps({"key": parent.key, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
                with parent._lock:
                    parent.requests.append(("POST", self.path))
                    if self.path == "/reset":
                        parent.reset_count += 1
                    elif self.path == "/mutate":
                        parent.mutate_hits += 1
                body = json.dumps({"ok": True, "key": parent.key, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self.health_url = f"{self.url}/health"
        self.reset_url = f"{self.url}/reset"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
            name=f"test-replica-{key}",
        )
        self._thread.start()

    def spec(self, *, reset_strategy: ResetStrategy = ResetStrategy.URL) -> ReplicaSpec:
        if reset_strategy is ResetStrategy.URL:
            return ReplicaSpec(
                key=self.key,
                url=self.url,
                port=self.port,
                name=f"{self.key}-local-{self.port}",
                health_url=self.health_url,
                reset_strategy=ResetStrategy.URL,
                reset_url=self.reset_url,
            )
        return ReplicaSpec(
            key=self.key,
            url=self.url,
            port=self.port,
            name=f"{self.key}-local-{self.port}",
            health_url=self.health_url,
            reset_strategy=reset_strategy,
        )

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


@contextlib.contextmanager
def _local_replicas(*keys: str) -> Iterator[dict[str, _LocalReplicaServer]]:
    servers = {k: _LocalReplicaServer(k) for k in keys}
    try:
        yield servers
    finally:
        for srv in servers.values():
            srv.close()


def _wait_all_available(rpool: ReplicaPool, *keys: str, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(
            all(st is ResourceState.AVAILABLE for st in rpool.slot_states(k).values())
            for k in keys
        ):
            return
        time.sleep(0.005)
    states = {k: rpool.slot_states(k) for k in keys}
    raise AssertionError(f"replicas did not return to AVAILABLE within {timeout_s}s: {states}")


class _NoOpEnv:
    def reset(self, seed: int) -> Observation:
        return Observation(text=f"seed={seed}", menu=(Choice(id="ok", text="OK"),))

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        return Observation(text="done"), Outcome(done=True, success=True, reward=1.0)


# ===========================================================================
# 1. Placeholder <-> Resource-Key Closure
# ===========================================================================


def test_placeholder_resource_closure_catches_missing_keys_across_payload_and_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`check_operational_contracts`, `verify_benchmark`, `evaluate.check`, and `benchrunner check` enforce placeholder closure."""
    # Recursive extraction covers all 8 known site tokens and ignores unrelated __TOKENS__.
    nested = {
        "start_url": "__CLASSIFIEDS__/item |AND| __REDDIT__/f/test",
        "start_urls": ["__SHOPPING__/cart", "__SHOPPING_ADMIN__/orders", "__GITLAB__/repo"],
        "eval": {
            "reference_url": "__MAP__/directions",
            "program_html": [{"url": "__WIKIPEDIA__/wiki/Test"}, {"url": "__HOMEPAGE__/index"}],
            "ignored": "__SSH_HOST__ and __CUSTOM_TOKEN__",
        },
    }
    assert conformance.extract_site_placeholders(nested) == {
        "classifieds",
        "reddit",
        "shopping",
        "shopping_admin",
        "gitlab",
        "map",
        "wikipedia",
        "homepage",
    }

    # Build a synthetic web-style episode benchmark whose resource_keys intentionally omits sites.
    cases_and_keys = [
        (
            Case(
                id="c-start-url",
                payload={"seed": 1, "sites": ["classifieds"], "start_url": "__CLASSIFIEDS__/1 |AND| __REDDIT__/f/x"},
            ),
            {"eval": {"reference_url": "__CLASSIFIEDS__/1"}},
        ),
        (
            Case(
                id="c-start-urls",
                payload={"seed": 2, "sites": ["shopping"], "start_urls": ["__SHOPPING__", "__GITLAB__/org/repo", "__MAP__/route"]},
            ),
            {"eval": {"reference_url": "__WIKIPEDIA__/Main"}},
        ),
        (
            Case(
                id="c-eval-only",
                payload={"seed": 3, "sites": ["shopping"], "start_url": "__SHOPPING__"},
            ),
            {"eval": {"program_html": [{"url": "__SHOPPING_ADMIN__/sales/order"}]}},
        ),
    ]
    cases = [c for c, _ in cases_and_keys]
    answers = {c.id: ans for c, ans in cases_and_keys}

    leaky_bench = dataclasses.replace(
        episode.episode_benchmark("leaky_web", area="Web", make_env=_NoOpEnv, mission="m", dev=(1, 2, 3), heldout=(), max_ticks=2),
        read=lambda _raw: cases_and_keys,
        resource_keys=lambda case: tuple(case.payload.get("sites") or ()),
    )

    issues = conformance.check_operational_contracts(leaky_bench, cases, answers)
    assert len(issues) == 3
    assert all(i.check == "contract.placeholder_resource_closure" and i.severity == "error" for i in issues)
    by_msg = "\n".join(i.message for i in issues)
    assert "c-start-url" in by_msg and "reddit" in by_msg
    assert "c-start-urls" in by_msg and "gitlab" in by_msg and "map" in by_msg and "wikipedia" in by_msg
    assert "c-eval-only" in by_msg and "shopping_admin" in by_msg

    # Benchmark with site placeholders and NO resource_keys hook at all must also fail closure!
    no_hook_bench = dataclasses.replace(leaky_bench, name="no_hook_web", resource_keys=None)
    no_hook_issues = conformance.check_operational_contracts(no_hook_bench, cases[:1], answers)
    assert len(no_hook_issues) == 1
    assert "no resource_keys hook" in no_hook_issues[0].message

    # Complete resource_keys hook passes cleanly (even on an episode benchmark with roles + unready check_ready!).
    complete_bench = dataclasses.replace(
        leaky_bench,
        name="complete_web",
        resource_keys=lambda case: tuple(
            sorted(
                set(case.payload.get("sites") or ())
                | conformance.extract_site_placeholders(case.payload)
                | conformance.extract_site_placeholders(answers[case.id])
            )
        ),
        roles=(ModelRole(name="judge", grading=True),),
        check_ready=lambda: (_ for _ in ()).throw(Misconfigured("playwright missing")),
    )
    assert conformance.check_operational_contracts(complete_bench, cases, answers) == []

    # Wire check into verify_benchmark, evaluate.check, and `benchrunner check`.
    br.ingest(leaky_bench, tmp_path)
    br.ingest(complete_bench, tmp_path)

    rep_bad = conformance.verify_benchmark(leaky_bench, tmp_path, run_e2e=False)
    assert any(i.check == "contract.placeholder_resource_closure" and i.severity == "error" for i in rep_bad.issues)

    chk_bad = {c.impostor: c for c in evaluate.check(leaky_bench, tmp_path / leaky_bench.name, tmp_path / "s1", workers=1)}
    assert not chk_bad["placeholder_resource_closure"].passed
    assert chk_bad["placeholder_resource_closure"].got == 3.0

    # Episode benchmark without gold_solver still passes `evaluate.check` & `benchrunner check` cleanly via contract checks!
    chk_ok = {c.impostor: c for c in evaluate.check(complete_bench, tmp_path / complete_bench.name, tmp_path / "s2", workers=1)}
    assert chk_ok["placeholder_resource_closure"].passed
    assert chk_ok["placeholder_resource_closure"].got == 0.0

    monkeypatch.setitem(br.BENCHMARKS, leaky_bench.name, leaky_bench)
    monkeypatch.setitem(br.BENCHMARKS, complete_bench.name, complete_bench)
    cli = CliRunner()
    res_bad = cli.invoke(app, ["check", leaky_bench.name, "--data", str(tmp_path)])
    assert res_bad.exit_code == 1
    assert "placeholder_resource_closure" in res_bad.output and "WRONG" in res_bad.output

    res_ok = cli.invoke(app, ["check", complete_bench.name, "--data", str(tmp_path)])
    assert res_ok.exit_code == 0, res_ok.output
    assert "placeholder_resource_closure" in res_ok.output and "ok" in res_ok.output


def test_real_wa_and_vwa_resource_keys_placeholder_closure() -> None:
    """Real `webarena_verified` and `visualwebarena` `resource_keys` hooks close over cross-site synthetic payloads."""
    vwa_cases = [
        Case(
            id="classifieds-231",
            payload={
                "seed": 231,
                "sites": ["classifieds"],
                "start_url": "__REDDIT__/f/Maine/99914/new-tourist-trap |AND| __CLASSIFIEDS__",
            },
        ),
        Case(
            id="classifieds-233",
            payload={
                "seed": 233,
                "sites": ["classifieds"],
                "start_url": "__CLASSIFIEDS__/index.php?page=item&id=28914 |AND| __REDDIT__/f/springfieldMO/48540/never",
            },
        ),
        Case(
            id="shopping-cross",
            payload={
                "seed": 2001,
                "sites": ["shopping"],
                "start_url": "__SHOPPING__ |AND| __WIKIPEDIA__/wiki/Chair |AND| __HOMEPAGE__",
            },
        ),
    ]
    vwa_answers = {
        "classifieds-231": {"eval": {"reference_url": "__CLASSIFIEDS__/index.php?page=item&id=69345"}},
        "classifieds-233": {"eval": {"reference_answers": {"must_include": ["lion king"]}}},
        "shopping-cross": {"eval": {"reference_url": "__SHOPPING__/checkout"}},
    }
    assert visualwebarena.BENCHMARK.resource_keys is not None
    assert visualwebarena.BENCHMARK.resource_keys(vwa_cases[0]) == ("classifieds", "reddit")
    assert visualwebarena.BENCHMARK.resource_keys(vwa_cases[1]) == ("classifieds", "reddit")
    assert visualwebarena.BENCHMARK.resource_keys(vwa_cases[2]) == ("homepage", "shopping", "wikipedia")
    assert conformance.check_operational_contracts(visualwebarena.BENCHMARK, vwa_cases, vwa_answers) == []

    wa_cases = [
        Case(
            id="task-cross-1",
            payload={
                "seed": 10,
                "sites": ["shopping"],
                "start_urls": ["__SHOPPING__/orders", "__SHOPPING_ADMIN__/sales", "__GITLAB__/org/repo"],
            },
        ),
        Case(
            id="task-cross-2",
            payload={
                "seed": 20,
                "sites": ["reddit"],
                "start_urls": ["__REDDIT__/f/maps", "__MAP__/search", "__WIKIPEDIA__/wiki/OSM"],
            },
        ),
    ]
    assert webarena_verified.BENCHMARK.resource_keys is not None
    assert webarena_verified.BENCHMARK.resource_keys(wa_cases[0]) == ("gitlab", "shopping", "shopping_admin")
    assert webarena_verified.BENCHMARK.resource_keys(wa_cases[1]) == ("map", "reddit", "wikipedia")
    assert conformance.check_operational_contracts(webarena_verified.BENCHMARK, wa_cases) == []


# ===========================================================================
# 2. Lease Isolation & Dirty-on-Timeout
# ===========================================================================


def test_lease_isolation_and_dirty_on_mutation_unavailable_and_timeout_engine(tmp_path: Path) -> None:
    """`engine.run_trials` uses leased non-default HTTP URLs and resets replicas on mutation, `Unavailable`, and wall timeout."""
    with _local_replicas("shopping", "reddit") as replicas:
        shop, reddit = replicas["shopping"], replicas["reddit"]
        assert shop.port not in (7770, 9999) and reddit.port not in (7770, 9999)
        rpool = ReplicaPool(
            [shop.spec(reset_strategy=ResetStrategy.URL), reddit.spec(reset_strategy=ResetStrategy.URL)],
            lease_mode=LeaseMode.WARM_RESETTABLE,
            reset_timeout_s=5.0,
        )
        observed_urls: list[dict[str, str]] = []

        def _work(case: Case) -> SolveResult:
            ctx = br.current_trial_context()
            assert ctx is not None and ctx.lease is not None
            urls = dict(ctx.lease.urls)
            observed_urls.append(urls)
            assert urls["shopping"] == shop.url and urls["reddit"] == reddit.url

            mode = case.payload["mode"]
            if mode == "readonly":
                r1 = httpx.get(f"{urls['shopping']}/page", timeout=2.0)
                r2 = httpx.get(f"{urls['reddit']}/page", timeout=2.0)
                assert r1.status_code == 200 and r2.status_code == 200
                return SolveResult(output={"score": 1.0, "success": True, "ticks": 1, "trace": []})
            if mode == "mutate_shop":
                r = httpx.post(f"{urls['shopping']}/mutate", timeout=2.0)
                assert r.status_code == 200
                ctx.lease.mark_dirty("shopping")
                return SolveResult(output={"score": 1.0, "success": True, "ticks": 1, "trace": []})
            if mode == "unavailable":
                raise Unavailable("upstream replica 503")
            if mode == "timeout":
                # Wait cooperatively on trial cancel event so wall_timeout_s fires fast without lingering.
                assert ctx.cancel is not None
                ctx.cancel.wait(timeout=2.0)
                return SolveResult(output={"score": 0.0, "success": False, "ticks": 0, "trace": []})
            raise AssertionError(f"unknown mode {mode!r}")

        def _run_case(cid: str, mode: str, *, wall_timeout_s: float | None = None) -> runner.Record:
            rec_path = tmp_path / f"{cid}.jsonl"
            job = engine.TrialJob(
                bench="web_iso",
                case=Case(id=cid, payload={"seed": 1, "mode": mode}),
                resource_keys=("shopping", "reddit"),
                wall_timeout_s=wall_timeout_s,
            )
            stream = engine.TrialStream(name="web_iso", records_path=rec_path, work=_work, jobs=[job], max_parallel=1)
            engine.run_trials([stream], workers=1, resource_pool=rpool)
            _wait_all_available(rpool, "shopping", "reddit")
            recs = runner.load_all(rec_path)
            assert len(recs) == 1
            return recs[0]

        with rpool:
            # 1. Read-only episode hits leased ephemeral ports -> clean reuse, zero resets.
            rec_ro = _run_case("case-ro", "readonly")
            assert rec_ro.status is Status.ANSWERED
            assert shop.page_hits == 1 and reddit.page_hits == 1
            assert shop.reset_count == 0 and reddit.reset_count == 0
            assert rpool.clean_reuse_count == 2

            # 2. Mutating episode marks only "shopping" dirty -> triggers reset on shopping only.
            rec_mut = _run_case("case-mut", "mutate_shop")
            assert rec_mut.status is Status.ANSWERED
            assert shop.mutate_hits == 1
            assert shop.reset_count == 1 and reddit.reset_count == 0

            # 3. Env raising Unavailable -> Status.UNANSWERED and BOTH leased replicas reset!
            rec_unavail = _run_case("case-unavail", "unavailable")
            assert rec_unavail.status is Status.UNANSWERED
            assert shop.reset_count == 2 and reddit.reset_count == 1

            # 4. Trial exceeding wall_timeout_s -> Status.TRUNCATED and ALL leased keys marked dirty -> reset!
            rec_to = _run_case("case-timeout", "timeout", wall_timeout_s=0.08)
            assert rec_to.status is Status.TRUNCATED
            assert rec_to.limit_stop is not None and rec_to.limit_stop.owner == "harness"
            assert shop.reset_count == 3 and reddit.reset_count == 2

        assert len(observed_urls) == 4


def test_lease_isolation_and_dirty_on_abnormal_exit_benchserver(tmp_path: Path) -> None:
    """`BenchServer` reuses clean HTTP replicas and triggers resets on `Unavailable` and `truncated` exits."""
    with _local_replicas("shopping", "reddit") as replicas:
        shop, reddit = replicas["shopping"], replicas["reddit"]
        rpool = ReplicaPool(
            [shop.spec(reset_strategy=ResetStrategy.URL), reddit.spec(reset_strategy=ResetStrategy.URL)],
            lease_mode=LeaseMode.WARM_RESETTABLE,
            reset_timeout_s=5.0,
        )
        fail_reset_once = {"flag": False}

        class _StatefulEnv:
            def __init__(self, lease: Any = None) -> None:
                self._lease = lease

            def reset(self, seed: int) -> Observation:
                if fail_reset_once["flag"]:
                    fail_reset_once["flag"] = False
                    raise Unavailable("site unavailable during reset")
                if self._lease is not None:
                    assert self._lease.urls["shopping"] == shop.url
                    assert self._lease.urls["reddit"] == reddit.url
                    assert httpx.get(f"{self._lease.urls['shopping']}/page", timeout=2.0).status_code == 200
                return Observation(text=f"s={seed}", menu=(Choice(id="go", text="Go"),))

            def step(self, choice: str) -> tuple[Observation, Outcome]:
                return Observation(text="done"), Outcome(done=True, success=True, reward=1.0)

        def _make_env() -> _StatefulEnv:
            active_ctx = br.current_trial_context()
            return _StatefulEnv(lease=active_ctx.lease if active_ctx is not None else None)

        bench = dataclasses.replace(
            episode.episode_benchmark(
                "srv_iso",
                area="Web",
                make_env=_make_env,
                mission="m",
                dev=(1, 2, 3),
                heldout=(),
                max_ticks=2,
            ),
            resource_keys=lambda _case: ("shopping", "reddit"),
        )
        br.ingest(bench, tmp_path)
        sel = br.Selection(bench, tmp_path / bench.name, tmp_path / "srv_out", split="dev", limit=3)

        with rpool, BenchServer([sel], sample_count=0, sim_workers=0, resource_pool=rpool) as srv:
            base = srv.benchmark_url(bench.name)
            with httpx.Client(timeout=5.0, headers={"Connection": "close"}) as client:
                # 1. Clean completion -> clean reuse (zero resets).
                r1 = client.post(f"{base}/trials/seed-1/reset", json={})
                assert r1.status_code == 200
                sid1 = r1.json()["session_id"]
                s1 = client.post(f"{base}/trials/seed-1/step", json={"session_id": sid1, "choice": "go", "finalize": True})
                assert s1.status_code == 200 and s1.json()["finalized"] is True
                _wait_all_available(rpool, "shopping", "reddit")
                assert shop.reset_count == 0 and reddit.reset_count == 0

                # 2. Reset raising Unavailable -> marks ALL leased replicas dirty -> triggers reset on both.
                fail_reset_once["flag"] = True
                with pytest.raises(Unavailable):
                    srv.served[bench.name].reset_episode("seed-2", sample=False)
                _wait_all_available(rpool, "shopping", "reddit")
                assert shop.reset_count == 1 and reddit.reset_count == 1

                # 3. Session ending with status=truncated -> marks ALL leased replicas dirty -> triggers reset on both.
                r2 = client.post(f"{base}/trials/seed-2/reset", json={})
                assert r2.status_code == 200
                sid2 = r2.json()["session_id"]
                f2 = client.post(f"{base}/trials/seed-2/finish", json={"session_id": sid2, "status": "truncated"})
                assert f2.status_code == 200
                _wait_all_available(rpool, "shopping", "reddit")
                assert shop.reset_count == 2 and reddit.reset_count == 2


# ===========================================================================
# 3. Record Size Budget
# ===========================================================================


def test_record_size_budget_offloads_bulky_har_and_screenshots_preserving_scores(tmp_path: Path) -> None:
    """Bulky multi-MB HAR traces & screenshots offload into `artifacts/<sha256>.json`, keep `records.jsonl` compact, and score identically."""
    big_har = [
        {"request": {"method": "GET", "url": f"http://shop.local/item/{i}"}, "body": "H" * 16_000}
        for i in range(100)
    ]  # ~1.6 MB
    big_screenshots = ["S" * 800_000, "T" * 800_000]  # ~1.6 MB

    class _BulkyEnv:
        def reset(self, seed: int) -> Observation:
            self._seed = seed
            return Observation(text="ready", menu=(Choice(id="submit", text="Submit"),))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            return Observation(text="done"), Outcome(done=True, success=True, reward=1.0)

        def metrics(self) -> dict[str, Any]:
            return {
                "submitted": True,
                "network_trace": big_har,
                "screenshots_b64": big_screenshots,
            }

    def _grade_bulky(case: Case, output: Any, answer: Any) -> dict[str, float]:
        if output is None:
            return {"success": 0.0}
        up = output.get("upstream") or {}
        har = up.get("network_trace")
        shots = up.get("screenshots_b64")
        ok = (
            isinstance(har, list)
            and len(har) == len(big_har)
            and har[-1]["body"] == "H" * 16_000
            and isinstance(shots, list)
            and len(shots) == 2
            and len(shots[0]) == 800_000
            and shots[1].startswith("TTTT")
        )
        return {"success": 1.0 if ok else 0.0}

    bench = dataclasses.replace(
        episode.episode_benchmark(
            "bulky_web",
            area="Web",
            make_env=_BulkyEnv,
            mission="Capture bulky evidence",
            dev=(1, 2),
            heldout=(3,),
            max_ticks=2,
            metric="success",
            scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
        ),
        grade=_grade_bulky,
    )
    br.ingest(bench, tmp_path)
    out_dir = tmp_path / "run_bulky"
    sel = br.Selection(bench, tmp_path / bench.name, out_dir, split="dev", limit=2)

    solver = FunctionSolver(
        name="submit-solver",
        episode_fn=lambda case, env, _m, _q, max_ticks: SolveResult(
            output=episode.run_policy(env, int(case.payload["seed"]), lambda _e, _o: "submit", max_ticks=max_ticks)
        ),
    )
    benchmark.run_portfolio([sel], solver, workers=1, sim_workers=0)

    rec_path = benchmark.shard_file(out_dir)
    assert conformance.check_record_size_budget(rec_path) == []
    assert rec_path.stat().st_size < 32_000  # Compact JSONL well under 1 MB budget despite >6 MB raw payloads

    # Offloaded blobs exist at artifacts/<sha256>.json.
    loaded_recs = runner.load_all(rec_path)
    refs = artifacts.referenced_blobs(loaded_recs)
    assert len(refs) >= 2
    for sha in refs:
        assert (out_dir / artifacts.ARTIFACTS_DIR / f"{sha}.json").is_file()

    # Graded score via benchmark.judged matches un-offloaded direct grade verbatim.
    sc = benchmark.judged(bench, tmp_path / bench.name, out_dir, grade_workers=1)
    raw_direct = _grade_bulky(
        Case(id="seed-1", payload={"seed": 1}),
        {"upstream": {"submitted": True, "network_trace": big_har, "screenshots_b64": big_screenshots}},
        {"seed": 1},
    )
    assert sc.metrics["success"].mean == pytest.approx(raw_direct["success"]) == 1.0

    # verify_benchmark E2E replay also passes check_record_size_budget on bulky outputs.
    rep_bulky = conformance.verify_benchmark(bench, tmp_path, run_e2e=True, sample_limit=1, workers=1)
    assert not any(i.check == "contract.record_size_budget" for i in rep_bulky.issues)
    assert not any(i.severity == "error" and i.check.startswith("e2e.") for i in rep_bulky.issues)

    # Negative tests for check_record_size_budget.
    oversized = tmp_path / "oversized.jsonl"
    oversized.write_text(json.dumps({"case": "huge-1", "blob": "X" * 200_000}) + "\n", encoding="utf-8")
    budget_issues = conformance.check_record_size_budget(oversized, max_line_bytes=128_000, max_file_bytes=150_000)
    assert len(budget_issues) == 2
    assert all(i.check == "contract.record_size_budget" and i.severity == "error" for i in budget_issues)
    assert any("total size" in i.message for i in budget_issues)
    assert any("huge-1" in i.message and "line size" in i.message for i in budget_issues)

    missing_issues = conformance.check_record_size_budget(tmp_path / "does-not-exist.jsonl")
    assert len(missing_issues) == 1 and "not found" in missing_issues[0].message


# ===========================================================================
# 4. Action / Menu Fuzzing
# ===========================================================================


_SYMBOL_CHOICE_IDS: tuple[str, ...] = (
    "j0+",
    "j0-",
    "a/b",
    "foo bar",
    "x:y=z",
    "[1,2]",
    'say "hi"',
    "it's",
    "αβγ/δ+1",
    "lead?q=1&b=2#h",
)


def test_action_menu_fuzzing_across_observation_trial_closed_and_benchserver(tmp_path: Path) -> None:
    """Symbol-bearing `Choice.id`s survive `Observation`, `episode.Trial`, `closed.with_probabilities`, and `BenchServer` `/step`."""
    # 1. Observation / Choice round-trip preserves every symbol-bearing ID verbatim.
    choices = tuple(Choice(id=cid, text=f"Move {cid}") for cid in _SYMBOL_CHOICE_IDS)
    obs = Observation(text="Pick one", menu=choices, question="Which action?")
    rt = Observation.from_dict(obs.to_dict())
    assert tuple(c.id for c in rt.menu) == _SYMBOL_CHOICE_IDS

    # 2. episode.Trial preserves every symbol-bearing choice in its trace & snapshot_output.
    class _FuzzEnv:
        def reset(self, seed: int) -> Observation:
            self._idx = 0
            return Observation(text="start", menu=choices)

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            if choice not in _SYMBOL_CHOICE_IDS:
                raise ValueError(f"unknown choice {choice!r}")
            self._idx += 1
            done = self._idx >= len(_SYMBOL_CHOICE_IDS)
            return (
                Observation(text=f"after:{choice}", menu=() if done else choices),
                Outcome(done=done, success=done, reward=float(self._idx) / len(_SYMBOL_CHOICE_IDS), note=choice),
            )

    trial = episode.Trial(_FuzzEnv(), seed=7, max_ticks=len(_SYMBOL_CHOICE_IDS))
    init_obs = trial.reset(7)
    assert tuple(c.id for c in init_obs.menu) == _SYMBOL_CHOICE_IDS
    for cid in _SYMBOL_CHOICE_IDS:
        _o, outcome = trial.step(cid)
        assert outcome.note == cid
    snap = trial.snapshot_output()
    assert [step["choice"] for step in snap["trace"]] == list(_SYMBOL_CHOICE_IDS)

    # 3. closed.with_probabilities + closed.grade with symbol-bearing options, weights, and exact ties.
    c_case, c_key = closed.pair(
        "sym-closed",
        "Pick the symbol.",
        [("Select symbol", list(_SYMBOL_CHOICE_IDS), 0)],
        fixed=True,
    )
    for idx, cid in enumerate(_SYMBOL_CHOICE_IDS):
        rec_choice = closed.with_probabilities(c_case, {"choice": cid})
        assert rec_choice["probs"] == [[1.0 if i == idx else 0.0 for i in range(len(_SYMBOL_CHOICE_IDS))]]
        assert closed.grade(c_case, rec_choice, c_key)["correct"] == pytest.approx(1.0 if idx == 0 else 0.0)
        rec_text = closed.with_probabilities(c_case, {"text": cid})
        assert rec_text["probs"] == rec_choice["probs"]

    # Unnormalized weights normalize to sum==1 and preserve original weights; exact ties split credit evenly.
    tie_case, tie_key = closed.pair(
        "tie-closed",
        "Pick.",
        [("A or B?", ["j0+", "j0-", "a/b", "x:y=z"], 0)],
        fixed=True,
    )
    weighted = closed.with_probabilities(tie_case, {"probs": [[3.0, 3.0, 0.0, 0.0]]})
    assert weighted["probs"] == [[0.5, 0.5, 0.0, 0.0]]
    assert weighted["weights"] == [[3.0, 3.0, 0.0, 0.0]]
    assert math.isclose(sum(weighted["probs"][0]), 1.0, abs_tol=1e-12)
    tie_metrics = closed.grade(tie_case, weighted, tie_key)
    assert tie_metrics["correct"] == pytest.approx(0.5)

    four_way = closed.with_probabilities(tie_case, {"probs": [[2.0, 2.0, 2.0, 2.0]]})
    assert closed.grade(tie_case, four_way, tie_key)["correct"] == pytest.approx(0.25)

    for bad_row in ([[0.0, 0.0, 0.0, 0.0]], [[-1.0, 2.0, 0.0, 0.0]], [[float("nan"), 1.0, 0.0, 0.0]]):
        with pytest.raises(ScoringError):
            closed.with_probabilities(tie_case, {"probs": bad_row})

    # 4. BenchServer HTTP /step round-trip preserves every symbol-bearing Choice.id verbatim.
    bench = episode.episode_benchmark(
        "fuzz_srv",
        area="Control",
        make_env=_FuzzEnv,
        mission="Fuzz choices",
        dev=(7,),
        heldout=(),
        max_ticks=len(_SYMBOL_CHOICE_IDS),
    )
    br.ingest(bench, tmp_path)
    out_dir = tmp_path / "fuzz_out"
    sel = br.Selection(bench, tmp_path / bench.name, out_dir, split="dev", limit=1)
    with BenchServer([sel], sample_count=0, sim_workers=0) as srv:
        base = srv.benchmark_url(bench.name)
        with httpx.Client(timeout=5.0, headers={"Connection": "close"}) as client:
            r0 = client.post(f"{base}/trials/seed-7/reset", json={})
            assert r0.status_code == 200
            sid = r0.json()["session_id"]
            assert [c["id"] for c in r0.json()["observation"]["menu"]] == list(_SYMBOL_CHOICE_IDS)
            for idx, cid in enumerate(_SYMBOL_CHOICE_IDS):
                payload: dict[str, Any] = {"session_id": sid, "choice": cid}
                if idx == len(_SYMBOL_CHOICE_IDS) - 1:
                    payload["finalize"] = True
                rs = client.post(f"{base}/trials/seed-7/step", json=payload)
                assert rs.status_code == 200, (cid, rs.text)
                assert rs.json()["outcome"]["note"] == cid
            assert rs.json()["done"] is True and rs.json()["finalized"] is True

    recs = runner.load_all(benchmark.shard_file(out_dir))
    assert len(recs) == 1 and recs[0].status is Status.ANSWERED
    assert [step["choice"] for step in recs[0].output["trace"]] == list(_SYMBOL_CHOICE_IDS)


# ===========================================================================
# 5. Exception Attribution Matrix
# ===========================================================================


def test_exception_attribution_matrix_attempt_and_engine(tmp_path: Path) -> None:
    """Every exception/stop path maps to the exact honest 3-axis status without ever coercing infra faults to `0.0`."""
    c = Case(id="attr-1", payload={"seed": 1})

    def _run_engine_single(name: str, work_fn: Any, *, wall_timeout_s: float | None = None) -> runner.Record:
        rec_path = tmp_path / f"{name}.jsonl"
        job = engine.TrialJob(bench=name, case=c, wall_timeout_s=wall_timeout_s)
        stream = engine.TrialStream(name=name, records_path=rec_path, work=work_fn, jobs=[job])
        engine.run_trials([stream], workers=1)
        recs = runner.load_all(rec_path)
        assert len(recs) == 1
        return recs[0]

    def _check_unmeasured(rec: runner.Record) -> None:
        sc = score.scored(
            [c],
            {c.id: {"ok": True}},
            {},
            lambda _case, _out, _ans: {"acc": 0.0},
            "acc",
            all_attempts=[rec],
        )
        assert sc.unmeasured == 1 and sc.values == {}

    # 1. Unavailable -> Status.UNANSWERED (NEVER "swallowed exception", NEVER 0.0).
    def _raise_unavailable(_case: Case) -> SolveResult:
        raise Unavailable("upstream 503 service unavailable")

    for rec in (runner.attempt(c, _raise_unavailable), _run_engine_single("unavail", _raise_unavailable)):
        assert rec.status is Status.UNANSWERED
        assert rec.termination is Termination.INFRA_ERROR
        assert rec.error_kind == "Unavailable"
        assert "swallowed exception" not in rec.error.lower()
        assert rec.output is None
        _check_unmeasured(rec)

    # 2. Misconfigured -> re-raises in attempt(), aborts run cleanly with Stopped in engine.run_trials().
    def _raise_misconfigured(_case: Case) -> SolveResult:
        raise Misconfigured("missing API credentials")

    with pytest.raises(Misconfigured, match="missing API credentials"):
        runner.attempt(c, _raise_misconfigured)
    with pytest.raises(runner.Stopped, match="missing API credentials"):
        _run_engine_single("misconf", _raise_misconfigured)

    # 3. InvalidOutput -> Status.INVALID.
    def _raise_invalid(_case: Case) -> SolveResult:
        raise InvalidOutput("malformed JSON action")

    for rec in (runner.attempt(c, _raise_invalid), _run_engine_single("invalid", _raise_invalid)):
        assert rec.status is Status.INVALID
        assert rec.termination is Termination.PARSE_FAILURE
        assert rec.error_kind == "InvalidOutput"

    # 4. Uncaught harness crash (RuntimeError) -> re-raises (NEVER silently coerced to 0.0).
    def _raise_bug(_case: Case) -> SolveResult:
        raise RuntimeError("unexpected harness bug")

    with pytest.raises(RuntimeError, match="unexpected harness bug"):
        runner.attempt(c, _raise_bug)
    with pytest.raises(RuntimeError, match="unexpected harness bug"):
        _run_engine_single("bug", _raise_bug)

    # 5. Swallowed inner exception (`named_exception`) -> attribution guard FORCES Status.UNANSWERED (NEVER 0.0).
    def _return_named_exc(_case: Case) -> SolveResult:
        return SolveResult(output={"acc": 0.0}, named_exception="ZeroDivisionError")

    for rec in (runner.attempt(c, _return_named_exc), _run_engine_single("named_exc", _return_named_exc)):
        assert rec.status is Status.UNANSWERED
        assert rec.termination is Termination.INFRA_ERROR
        assert rec.named_exception == "ZeroDivisionError"
        assert rec.output is None
        _check_unmeasured(rec)

    # 6. Harness-owned LimitStop / Truncated -> Status.TRUNCATED (NEVER 0.0); benchmark-owned stays ANSWERED.
    def _raise_truncated(_case: Case) -> SolveResult:
        raise Truncated(
            "hit harness budget",
            limit_stop=LimitStop(name="wall_timeout", owner="harness", provenance="user"),
        )

    def _return_harness_limit(_case: Case) -> SolveResult:
        return SolveResult(
            output={"acc": 0.0},
            limit_stop=LimitStop(name="max_tokens", owner="harness", provenance="user"),
        )

    for label, fn in (("trunc_exc", _raise_truncated), ("trunc_res", _return_harness_limit)):
        for rec in (runner.attempt(c, fn), _run_engine_single(label, fn)):
            assert rec.status is Status.TRUNCATED
            assert rec.termination is Termination.HARNESS_LIMIT
            assert rec.limit_stop is not None and rec.limit_stop.owner == "harness"
            _check_unmeasured(rec)

    def _return_bench_limit(_case: Case) -> SolveResult:
        return SolveResult(
            output={"acc": 0.0},
            termination=Termination.MAX_STEPS,
            limit_stop=LimitStop(name="max_steps", owner="benchmark", provenance="upstream"),
        )

    rec_bench_lim = _run_engine_single("bench_lim", _return_bench_limit)
    assert rec_bench_lim.status is Status.ANSWERED
    assert rec_bench_lim.termination is Termination.MAX_STEPS


# ===========================================================================
# 6. Pool Preflight Dry-Run
# ===========================================================================


@pytest.mark.parametrize(
    ("failure_mode", "expected_fragment"),
    [
        ("missing_key", "missing required replica key(s): gitlab"),
        ("unreachable", "unreachable"),
        ("missing_reset_warm", "reset_strategy='none'"),
        ("missing_reset_ephemeral", "reset_strategy='none'"),
    ],
)
def test_pool_preflight_dry_run_fails_fast_before_trial_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
    expected_fragment: str,
) -> None:
    """Missing keys, unreachable ports, and missing reset strategies ALL fail fast with `trial_calls == 0`."""
    trial_calls = 0

    class _CountingEnv:
        def reset(self, seed: int) -> Observation:
            nonlocal trial_calls
            trial_calls += 1
            return Observation(text="never reached", menu=(Choice(id="ok", text="OK"),))

        def step(self, choice: str) -> tuple[Observation, Outcome]:
            return Observation(text="done"), Outcome(done=True, success=True, reward=1.0)

    def _counting_work(case: Case) -> SolveResult:
        nonlocal trial_calls
        trial_calls += 1
        return SolveResult(output={"score": 1.0, "success": True, "ticks": 1, "trace": []})

    def _counting_gold(_answers: Mapping[str, Any]) -> FunctionSolver:
        return FunctionSolver(name="counting-gold", episode_fn=lambda c, *_a, **_kw: _counting_work(c))

    bench = dataclasses.replace(
        episode.episode_benchmark(
            f"preflight_{failure_mode}",
            area="Web",
            make_env=_CountingEnv,
            mission="m",
            dev=(1,),
            heldout=(),
            max_ticks=2,
        ),
        resource_keys=lambda _case: ("shopping", "gitlab"),
        gold_solver=_counting_gold,
    )
    br.ingest(bench, tmp_path)
    bdir = tmp_path / bench.name
    cases = dataset.cases(bdir, split=None)

    closed_port = _closed_local_port()
    with _local_replicas("shopping", "gitlab") as live:
        if failure_mode == "missing_key":
            cfg: dict[str, Any] = {
                "lease_mode": "warm_resettable",
                "replicas": [{"key": "shopping", "url": live["shopping"].url, "reset_strategy": "noop"}],
            }
            rpool = ReplicaPool.from_config(cfg)
        elif failure_mode == "unreachable":
            cfg = {
                "lease_mode": "warm_resettable",
                "replicas": [
                    {"key": "shopping", "url": live["shopping"].url, "reset_strategy": "noop"},
                    {"key": "gitlab", "url": f"http://127.0.0.1:{closed_port}", "reset_strategy": "noop"},
                ],
            }
            rpool = ReplicaPool.from_config(cfg)
        elif failure_mode == "missing_reset_warm":
            cfg = {
                "lease_mode": "warm_resettable",
                "replicas": [
                    {"key": "shopping", "url": live["shopping"].url, "reset_strategy": "none"},
                    {"key": "gitlab", "url": live["gitlab"].url, "reset_strategy": "noop"},
                ],
            }
            rpool = ReplicaPool.from_config(cfg)
        else:
            cfg = {
                "lease_mode": "ephemeral",
                "replicas": [
                    {"key": "shopping", "url": live["shopping"].url, "reset_strategy": "none"},
                    {"key": "gitlab", "url": live["gitlab"].url, "reset_strategy": "noop"},
                ],
            }
            rpool = ReplicaPool.from_config(cfg)

        pool_file = tmp_path / f"pool_{failure_mode}.json"
        pool_file.write_text(json.dumps(cfg), encoding="utf-8")

        with rpool:
            # 1. conformance.check_operational_contracts reports contract.pool_preflight error.
            c_issues = conformance.check_operational_contracts(bench, cases, resource_pool=rpool)
            assert any(
                i.check == "contract.pool_preflight" and i.severity == "error" and expected_fragment in i.message
                for i in c_issues
            )
            assert trial_calls == 0

            # 2. engine.run_trials fails fast with Misconfigured BEFORE Trial #1.
            job = engine.TrialJob(bench=bench.name, case=cases[0], resource_keys=("shopping", "gitlab"))
            stream = engine.TrialStream(name=bench.name, records_path=tmp_path / "eng.jsonl", work=_counting_work, jobs=[job])
            with pytest.raises(Misconfigured, match=expected_fragment.replace("(", r"\(").replace(")", r"\)")):
                engine.run_trials([stream], workers=1, resource_pool=rpool)
            assert trial_calls == 0

            # 3. server.BenchServer fails fast with Misconfigured BEFORE Trial #1.
            sel = br.Selection(bench, bdir, tmp_path / "srv_pf", split="dev", limit=1)
            with pytest.raises(Misconfigured, match=expected_fragment.replace("(", r"\(").replace(")", r"\)")):
                BenchServer([sel], sample_count=0, sim_workers=0, resource_pool=rpool)
            assert trial_calls == 0

            # 4. evaluate.check fails pool_preflight BEFORE running gold_solver (trial_calls == 0).
            checks = {c.impostor: c for c in evaluate.check(bench, bdir, tmp_path / "chk_pf", workers=1, resource_pool=rpool)}
            assert not checks["pool_preflight"].passed
            assert expected_fragment in checks["pool_preflight"].note
            assert trial_calls == 0

            # 5. CLI `benchrunner check --resource-pool` exits 1 with actionable error and trial_calls == 0.
            monkeypatch.setitem(br.BENCHMARKS, bench.name, bench)
            res = CliRunner().invoke(app, ["check", bench.name, "--data", str(tmp_path), "--resource-pool", str(pool_file)])
            assert res.exit_code == 1
            assert expected_fragment in res.output
            assert trial_calls == 0


def test_pool_preflight_dry_run_passes_with_live_local_replicas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Healthy local replicas pass `check_operational_contracts`, `evaluate.check`, and `benchrunner check --resource-pool`."""
    bench = dataclasses.replace(
        episode.episode_benchmark("pf_ok_ep", area="Web", make_env=_NoOpEnv, mission="m", dev=(1,), heldout=(), max_ticks=2),
        resource_keys=lambda _case: ("shopping", "gitlab"),
    )
    br.ingest(bench, tmp_path)
    bdir = tmp_path / bench.name
    cases = dataset.cases(bdir, split=None)

    with _local_replicas("shopping", "gitlab") as live:
        cfg = {
            "lease_mode": "warm_resettable",
            "replicas": [
                {"key": "shopping", "url": live["shopping"].url, "reset_strategy": "url", "reset_url": live["shopping"].reset_url},
                {"key": "gitlab", "url": live["gitlab"].url, "reset_strategy": "url", "reset_url": live["gitlab"].reset_url},
            ],
        }
        pool_file = tmp_path / "pool_ok.json"
        pool_file.write_text(json.dumps(cfg), encoding="utf-8")

        with ReplicaPool.from_config(cfg) as rpool:
            assert conformance.check_operational_contracts(bench, cases, resource_pool=rpool) == []
            checks = {c.impostor: c for c in evaluate.check(bench, bdir, tmp_path / "chk_ok", workers=1, resource_pool=rpool)}
            assert checks["placeholder_resource_closure"].passed
            assert checks["pool_preflight"].passed

        monkeypatch.setitem(br.BENCHMARKS, bench.name, bench)
        res = CliRunner().invoke(app, ["check", bench.name, "--data", str(tmp_path), "--resource-pool", str(pool_file)])
        assert res.exit_code == 0, res.output
        assert "OK   resource_pool preflight" in res.output
        assert "pool_preflight" in res.output
