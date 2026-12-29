"""Fast unit tests for unified Docker helpers and `DockerContainer` FSM lifecycle in `resources.py`."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchrunner import resources, sandbox
from benchrunner.envs import excytin, llm_pysc2, openra_rl
from benchrunner.resources import (
    ContainerState,
    DockerContainer,
    active_containers,
    cleanup_active_containers,
    docker_available,
    docker_host_env,
    docker_image_exists,
    docker_labels,
    free_tcp_port,
)
from benchrunner.sets import swebench_lite
from benchrunner.types import Misconfigured, ScoringError


def _cp(args: tuple[Any, ...] = ("docker",), rc: int = 0, out: str | bytes = "", err: str | bytes = "") -> subprocess.CompletedProcess[Any]:
    return subprocess.CompletedProcess(list(args), rc, out, err)


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    """Ensure every test starts and ends with an empty active container registry."""
    resources._ACTIVE_CONTAINERS.clear()
    yield
    resources._ACTIVE_CONTAINERS.clear()


def test_docker_host_env_strips_secrets_and_preserves_docker_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docker_dir = tmp_path / ".docker"
    docker_dir.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    monkeypatch.setenv("DOCKER_CONTEXT", "orbstack")
    monkeypatch.setenv("DOCKER_TLS_VERIFY", "1")
    monkeypatch.setenv("DOCKER_CERT_PATH", str(tmp_path / "certs"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.delenv("DOCKER_CONFIG", raising=False)
    # Secrets that must NEVER leak into host docker CLI invocations.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")

    env = docker_host_env()
    assert env["HOME"] == str(tmp_path)
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["DOCKER_HOST"] == "unix:///var/run/docker.sock"
    assert env["DOCKER_CONTEXT"] == "orbstack"
    assert env["DOCKER_CONFIG"] == str(docker_dir)
    assert env["DOCKER_TLS_VERIFY"] == "1"
    assert env["DOCKER_CERT_PATH"] == str(tmp_path / "certs")
    assert env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    for secret in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"):
        assert secret not in env


def test_free_tcp_port_returns_bindable_ephemeral_port() -> None:
    port = free_tcp_port()
    assert 1 <= port <= 65535
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        assert sock.getsockname()[1] == port


def test_docker_available_and_image_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resources, "docker_cmd", lambda *a, **_kw: _cp(a, 0, "27.4.0\n", ""))
    assert docker_available() == (True, "27.4.0")
    assert docker_image_exists("alpine:3.20") is True
    assert docker_image_exists("   ") is False

    def _missing(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(resources, "docker_cmd", _missing)
    ok, reason = docker_available()
    assert ok is False and "PATH" in reason
    assert docker_image_exists("alpine:3.20") is False

    def _timeout(*a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(list(a), 5.0)

    monkeypatch.setattr(resources, "docker_cmd", _timeout)
    ok, reason = docker_available(timeout_s=5.0)
    assert ok is False and "timed out" in reason
    assert docker_image_exists("alpine:3.20") is False

    monkeypatch.setattr(resources, "docker_cmd", lambda *a, **_kw: _cp(a, 1, "", "Cannot connect to Docker daemon"))
    ok, reason = docker_available()
    assert ok is False and "Cannot connect" in reason
    assert docker_image_exists("alpine:3.20") is False


def test_container_state_fsm_transitions_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    def _fake(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "run":
            return _cp(args, 0, "cid-123\n", "")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fake)

    # Empty name / image validation.
    with pytest.raises(ValueError, match="non-empty"):
        DockerContainer("   ", "alpine:latest")
    with pytest.raises(ValueError, match="requires an image"):
        DockerContainer("br-no-img").start()

    # CREATED -> REMOVED without starting does NOT invoke `docker rm`.
    unstarted = DockerContainer("br-unstarted", "alpine:latest")
    assert unstarted.state is ContainerState.CREATED
    with pytest.raises(ValueError, match="cannot pause"):
        unstarted.pause()
    with pytest.raises(ValueError, match="cannot wait_http"):
        unstarted.wait_http("http://127.0.0.1:9/health")
    assert unstarted.stop() is True
    assert unstarted.state is ContainerState.CREATED
    assert unstarted.remove() is True
    assert unstarted.state is ContainerState.REMOVED
    assert calls == []

    # CREATED -> RUNNING -> STOPPED -> REMOVED
    c = DockerContainer("br-fsm-1", "alpine:latest", benchmark="demo", nonce="abc")
    assert c.state is ContainerState.CREATED
    c.start(command=("sleep", "60"))
    assert c.state is ContainerState.RUNNING
    assert c.container_id == "cid-123"
    assert "br-fsm-1" in active_containers()

    # Cannot start twice.
    with pytest.raises(ValueError, match="cannot start"):
        c.start()

    # pause / unpause allowed in RUNNING.
    assert c.pause().returncode == 0
    assert c.unpause().returncode == 0

    # stop transitions RUNNING -> STOPPED (and is idempotent).
    assert c.stop() is True
    assert c.state is ContainerState.STOPPED
    assert c.stop() is True
    with pytest.raises(ValueError, match="cannot pause"):
        c.pause()
    with pytest.raises(ValueError, match="cannot start"):
        c.start()

    # remove transitions STOPPED -> REMOVED and unregisters.
    assert c.remove() is True
    assert c.state is ContainerState.REMOVED
    assert "br-fsm-1" not in active_containers()

    # All operations on REMOVED fail loudly, except idempotent stop()/remove().
    assert c.remove() is True
    assert c.stop() is True
    with pytest.raises(ValueError, match="cannot start"):
        c.start()
    with pytest.raises(RuntimeError, match="already removed"):
        c.exec("echo hi")
    with pytest.raises(RuntimeError, match="already removed"):
        c.cp_to("/tmp/a", "/tmp/b")
    with pytest.raises(RuntimeError, match="already removed"):
        c.cp_from("/tmp/b", "/tmp/a")
    with pytest.raises(RuntimeError, match="already removed"):
        c.stream_cp_from("/tmp/b")


def test_mandatory_owned_label_authority_and_start_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Any, ...]] = []
    monkeypatch.setattr(resources, "docker_cmd", lambda *a, **_kw: (seen.append(a), _cp(a, 0, "cid\n", ""))[1])

    # Authority check: caller attempting to override benchrunner.owned=false is ignored.
    lbls = docker_labels(benchmark="tac", nonce="n1", extra={"benchrunner.owned": "false", "custom": "val"})
    assert lbls == {
        "benchrunner.owned": "true",
        "benchrunner.benchmark": "tac",
        "benchrunner.nonce": "n1",
        "custom": "val",
    }

    with DockerContainer(
        "br-flags-test",
        "example/img:1",
        benchmark="demo",
        nonce="n42",
        labels={"benchrunner.owned": "false", "team": "qa"},
    ) as c:
        c.start(
            platform="linux/amd64",
            cpus=2.0,
            memory="4096m",
            pids_limit=256,
            network="br-net",
            workdir="/app",
            ports={"127.0.0.1:18000": 8000},
            volumes={"/host/data": "/data:ro"},
            env={"FOO": "bar"},
            auto_rm=True,
            extra_args=("--init",),
            command=("python3", "-m", "server"),
        )
        assert c.state is ContainerState.RUNNING

    assert c.state is ContainerState.REMOVED
    run_cmd = seen[0]
    assert run_cmd[:4] == ("run", "-d", "--rm", "--name")
    assert "--label" in run_cmd
    label_pairs = [run_cmd[i + 1] for i, tok in enumerate(run_cmd) if tok == "--label"]
    assert "benchrunner.owned=true" in label_pairs
    assert "benchrunner.owned=false" not in label_pairs
    assert "benchrunner.benchmark=demo" in label_pairs
    assert "benchrunner.nonce=n42" in label_pairs
    assert "team=qa" in label_pairs
    assert run_cmd[run_cmd.index("--cpus") + 1 : run_cmd.index("--cpus") + 4] == ("2", "--memory", "4096m")
    assert "--pids-limit" in run_cmd and run_cmd[run_cmd.index("--pids-limit") + 1] == "256"
    assert "-p" in run_cmd and "127.0.0.1:18000:8000" in run_cmd
    assert "-v" in run_cmd and "/host/data:/data:ro" in run_cmd
    assert "-e" in run_cmd and "FOO=bar" in run_cmd
    assert run_cmd[-5:] == ("--init", "example/img:1", "python3", "-m", "server")
    assert seen[-1] == ("rm", "--force", "br-flags-test")


def test_wait_http_succeeds_after_warmup_and_fails_fast_on_early_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []
    container_status = {"value": "running"}

    def _fake(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "run":
            return _cp(args, 0, "cid\n", "")
        if args[0] == "inspect":
            return _cp(args, 0, f"{container_status['value']}\n", "")
        if args[0] == "logs":
            return _cp(args, 0, "", "fatal: segfault on startup\n")
        if args[0] == "rm":
            return _cp(args, 0, "", "")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fake)

    # 1. Warmup: first probe fails with ConnectError, second returns 503, third returns 200 {"ok": True}.
    attempts = {"n": 0}

    def _transport(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ConnectError("connection refused", request=request)
        if attempts["n"] == 2:
            return httpx.Response(503, json={"ok": False}, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    with httpx.Client(transport=httpx.MockTransport(_transport)) as client:
        with DockerContainer("br-http-ok", "srv:1") as c:
            c.start()
            resp = c.wait_http(
                "http://127.0.0.1:9999/health",
                timeout_s=5.0,
                interval_s=0.005,
                check_fn=lambda r: r.status_code == 200 and bool(r.json().get("ok")),
                client=client,
            )
            assert resp.status_code == 200 and resp.json()["ok"] is True
            assert c.state is ContainerState.RUNNING
        assert c.state is ContainerState.REMOVED

    # 2. Early exit: container crashes immediately -> fails fast (does NOT wait timeout_s) and auto-removes!
    calls.clear()
    container_status["value"] = "exited"

    def _always_refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(_always_refused)) as client:
        c2 = DockerContainer("br-http-crash", "srv:1")
        c2.start()
        with pytest.raises(RuntimeError, match=r"exited early.*segfault on startup"):
            c2.wait_http("http://127.0.0.1:9999/health", timeout_s=30.0, interval_s=0.01, client=client)
        assert c2.state is ContainerState.REMOVED
        assert "br-http-crash" not in active_containers()
        assert ("rm", "--force", "br-http-crash") in calls

    # 3. Timeout while still running -> raises TimeoutError and auto-removes!
    calls.clear()
    container_status["value"] = "running"
    with httpx.Client(transport=httpx.MockTransport(_always_refused)) as client:
        c3 = DockerContainer("br-http-timeout", "srv:1")
        c3.start()
        with pytest.raises(TimeoutError, match="did not become healthy"):
            c3.wait_http("http://127.0.0.1:9999/health", timeout_s=0.02, interval_s=0.005, client=client)
        assert c3.state is ContainerState.REMOVED
        assert "br-http-timeout" not in active_containers()
        assert ("rm", "--force", "br-http-timeout") in calls


def test_start_failure_and_timeout_auto_remove_zero_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    # 1. Non-zero docker run triggers automatic rm --force to clean up Created-state leftovers.
    def _fail_run(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "run":
            return _cp(args, 125, "", "port is already allocated")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fail_run)
    c1 = DockerContainer("br-fail-run", "srv:1")
    with pytest.raises(RuntimeError, match="port is already allocated"):
        c1.start()
    assert c1.state is ContainerState.REMOVED
    assert ("rm", "--force", "br-fail-run") in calls
    assert active_containers() == ()

    # 2. Timeout during docker run triggers automatic rm --force and raises TimeoutError.
    calls.clear()

    def _timeout_run(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "run":
            raise subprocess.TimeoutExpired(["docker", *args], 5.0)
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _timeout_run)
    c2 = DockerContainer("br-timeout-run", "srv:1")
    with pytest.raises(TimeoutError, match="timed out starting container"):
        c2.start(timeout_s=5.0)
    assert c2.state is ContainerState.REMOVED
    assert ("rm", "--force", "br-timeout-run") in calls
    assert active_containers() == ()

    # 3. Name collision ("already in use") must NOT force-remove the pre-existing foreign container!
    calls.clear()

    def _name_conflict(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "run":
            return _cp(args, 125, "", 'Conflict. The container name "/br-dup" is already in use by container abc.')
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _name_conflict)
    c3 = DockerContainer("br-dup", "srv:1")
    with pytest.raises(RuntimeError, match="already in use"):
        c3.start()
    assert c3.state is ContainerState.REMOVED
    assert not any(c[0] == "rm" for c in calls)
    assert active_containers() == ()


def test_idempotent_remove_and_atexit_registry_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    rm_calls: list[tuple[Any, ...]] = []

    def _fake(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        if args[0] == "run":
            return _cp(args, 0, "cid\n", "")
        if args[0] == "rm":
            rm_calls.append(args)
            if args[-1] == "br-gone":
                return _cp(args, 1, "", "Error response from daemon: No such container: br-gone")
            return _cp(args, 0, "", "")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fake)

    c1 = DockerContainer("br-live-1", "img:1").start()
    c2 = DockerContainer("br-live-2", "img:1", remove_volumes=True).start()
    c3 = DockerContainer("br-gone", "img:1").start()
    c_persist = DockerContainer("br-persistent", "mysql:9.0", auto_cleanup=False).start()

    assert set(active_containers()) == {"br-live-1", "br-live-2", "br-gone"}
    assert "br-persistent" not in active_containers()

    # Explicit remove is idempotent (only 1 docker rm call even if invoked 3 times).
    assert c1.remove() is True
    assert c1.remove() is True
    assert c1.remove() is True
    assert rm_calls == [("rm", "--force", "br-live-1")]

    # cleanup_active_containers() cleans remaining tracked containers (including --volumes and missing-container tolerance).
    cleaned = cleanup_active_containers()
    assert set(cleaned) == {"br-live-2", "br-gone"}
    assert ("rm", "--force", "--volumes", "br-live-2") in rm_calls
    assert ("rm", "--force", "br-gone") in rm_calls
    assert c2.state is ContainerState.REMOVED
    assert c3.state is ContainerState.REMOVED
    assert c_persist.state is ContainerState.RUNNING  # untouched by atexit sweep
    assert active_containers() == ()
    assert cleanup_active_containers() == []


def test_migrated_adapters_use_unified_docker_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    def _fake(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "info":
            return _cp(args, 0, "27.4.0\n", "")
        if args[:2] == ("image", "inspect"):
            return _cp(args, 1, "", "No such image")
        if args[0] == "rm":
            if "bad-err" in args[-1]:
                return _cp(args, 1, "", "permission denied")
            return _cp(args, 1, "", "No such container")
        if args[0] == "exec":
            return _cp(args, 0, "col1\tcol2\n", "")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fake)
    monkeypatch.setattr(sandbox.shutil, "which", lambda cmd: "/usr/bin/docker" if cmd == "docker" else None)

    # 1. openra_rl & llm_pysc2 check_ready route through resources.docker_available / docker_image_exists.
    monkeypatch.delenv("OPENRA_RL_URL", raising=False)
    with pytest.raises(Misconfigured, match="not pulled locally"):
        openra_rl.check_ready()

    monkeypatch.delenv("LLM_PYSC2_URL", raising=False)
    monkeypatch.setattr(llm_pysc2, "_host_can_emulate_amd64", lambda: True)
    with pytest.raises(Misconfigured, match="not built locally"):
        llm_pysc2.check_ready()

    # 2. swebench_lite._remove_container swallows missing container and raises ScoringError on real errors.
    swebench_lite._remove_container("sweb.eval.missing.nonce")
    with pytest.raises(ScoringError, match="could not remove"):
        swebench_lite._remove_container("sweb.eval.bad-err.nonce")

    # 3. excytin._docker_mysql_query uses DockerContainer.exec with -i and bench_ro.
    rows, ok = excytin._docker_mysql_query("incident_5", "SELECT 1;")
    assert ok is True and rows == [("col1", "col2")]
    exec_call = next(c for c in calls if c[0] == "exec")
    assert "-i" in exec_call and "bench_ro" in exec_call and "SELECT 1" in exec_call

    # 4. sandbox.container_labels enforces benchrunner.owned=true and clean_env(allow_docker=True) strips secrets.
    lbls = sandbox.container_labels("run1", "coord1", 0, "n1")
    assert lbls["benchrunner.owned"] == "true" and lbls["benchrunner.nonce"] == "n1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-leak")
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/test.sock")
    root = sandbox.ExecutionRoot.create(tmp_path)
    try:
        env = sandbox.clean_env(root, allow_docker=True)
        assert env["DOCKER_HOST"] == "unix:///tmp/test.sock"
        assert env["HOME"] == str(root.home)
        assert "OPENAI_API_KEY" not in env
    finally:
        root.cleanup()


def test_migrated_clients_container_lifecycle_and_early_exit_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify llm_pysc2, openra_rl, and excytin drive DockerContainer and leave zero leaked containers on failure."""
    from benchrunner.types import Unavailable

    calls: list[tuple[Any, ...]] = []
    status_val = {"v": "running"}

    def _fake(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "info":
            return _cp(args, 0, "27.4.0\n", "")
        if args[0] == "ps":
            return _cp(args, 0, "", "")
        if args[0] == "run":
            return _cp(args, 0, "cid\n", "")
        if args[0] == "inspect":
            return _cp(args, 0, f"{status_val['v']}\n", "")
        if args[0] == "logs":
            return _cp(args, 0, "", "crash-log\n")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fake)

    # 1. llm_pysc2 SMAC start -> health -> reset -> stop cleans container and passes owned+benchmark labels.
    monkeypatch.delenv("LLM_PYSC2_URL", raising=False)

    def _sc2_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True}, request=request)
        if request.url.path == "/reset":
            return httpx.Response(200, json={"kind": "query", "agent_name": "CombatGroup"}, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    with httpx.Client(transport=httpx.MockTransport(_sc2_transport)) as hc:
        sc2_client = llm_pysc2._LLMPySC2HTTPClient(replay_dir=tmp_path / "replays", http_client=hc)
        ev = sc2_client.start(llm_pysc2.resolve_seed(401))  # 2s3z (SMAC)
        assert ev["kind"] == "query"
        assert len(active_containers()) == 1
        sc2_client.stop()
        assert active_containers() == ()
    run_call = next(c for c in calls if c[0] == "run")
    assert "benchrunner.owned=true" in run_call and "benchrunner.benchmark=llm_pysc2" in run_call
    assert any(c[:2] == ("rm", "--force") for c in calls)

    # 2. openra_rl container exits early during wait_http -> fails fast with Unavailable & removes container.
    calls.clear()
    status_val["v"] = "exited"
    monkeypatch.delenv("OPENRA_RL_URL", raising=False)

    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(_refuse)) as hc:
        ora_client = openra_rl._OpenEnvHTTPClient(http_client=hc)
        with pytest.raises(Unavailable, match=r"exited early.*crash-log"):
            ora_client.start(openra_rl.resolve_seed(openra_rl.DEV_SEEDS[0]))
        assert active_containers() == ()
    assert any("benchrunner.benchmark=openra_rl" in c for c in calls if c[0] == "run")
    assert any(c[:2] == ("rm", "--force") for c in calls)

    # 3. excytin ensure_incident_container preserves :ro mounts & --secure-file-priv=, removes broken init container.
    calls.clear()
    raw = tmp_path / "excytin_raw"
    csv_dir = raw / "data_anonymized" / "incidents" / "incident_5"
    csv_dir.mkdir(parents=True)
    (csv_dir / "Alerts.meta").write_text('{"Id": "string"}', encoding="utf-8")
    (csv_dir / "Alerts.csv").write_text("Id\n1\n", encoding="utf-8")

    inspect_n = {"n": 0}

    def _fake_excytin(*args: Any, **_kw: Any) -> subprocess.CompletedProcess[Any]:
        calls.append(args)
        if args[0] == "info":
            return _cp(args, 0, "27.4.0\n", "")
        if args[0] == "ps":
            return _cp(args, 0, "", "")
        if args[0] == "inspect":
            inspect_n["n"] += 1
            if inspect_n["n"] == 1:
                return _cp(args, 1, "", "No such container")
            return _cp(args, 0, "exited\n", "")
        if args[0] == "run":
            return _cp(args, 0, "cid\n", "")
        if args[0] == "logs":
            return _cp(args, 0, "", "mysqld fatal init error\n")
        return _cp(args, 0, "", "")

    monkeypatch.setattr(resources, "docker_cmd", _fake_excytin)
    with pytest.raises(Misconfigured, match=r"exited during init.*mysqld fatal init error"):
        excytin.ensure_incident_container("incident_5", raw)
    ex_run = next(c for c in calls if c[0] == "run")
    assert "benchrunner.owned=true" in ex_run and "benchrunner.benchmark=excytin" in ex_run
    assert any(str(arg).endswith(":/docker-entrypoint-initdb.d/init_data.sql:ro") for arg in ex_run)
    assert any(str(arg).endswith(":/excytin-files:ro") for arg in ex_run)
    assert "--secure-file-priv=" in ex_run
    assert any(c[:2] == ("rm", "--force") for c in calls)
    assert active_containers() == ()

