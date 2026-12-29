"""Upstream execution boundary. Exercise the real subprocess using a tiny offline engine."""

import shutil
import sys
import threading
import zipfile
from pathlib import Path

import pytest

import benchrunner as br
from benchrunner import dataset, native

FAMILIES = {
    "tau2": ["tau2_airline", "tau2_retail", "tau2_telecom"],
    "social": ["social_reasoning_calendar", "social_reasoning_marketplace"],
    "workbench": ["workbench"],
    "alfworld": ["alfworld"],
    "sotopia": ["sotopia"],
    "clembench": ["clembench_taboo"],
}


def test_engine_revisions_bind_source_and_dependencies(monkeypatch):
    for family, names in FAMILIES.items():
        source = native._SOURCES[family]
        revision = native.revision(family)
        for name in names:
            bench = br.BENCHMARKS[name]
            assert bench.environment_revision == revision
            assert source["url"].endswith("/" + bench.upstream.commit)
            assert bench.check_ready is not None
        assert all("==" in spec for spec in source["dependencies"])
        monkeypatch.setitem(source, "dependencies", [*source["dependencies"], "changed==1"])
        assert native.revision(family) != revision


def test_engine_missing_fails_preflight_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "_base", lambda: tmp_path)
    for family in FAMILIES:
        with pytest.raises(br.Misconfigured, match=f"setup {family}"):
            native.ready(family)()
    assert not list(tmp_path.iterdir())


def test_engine_extracts_only_import_tree_and_rejects_traversal(tmp_path, monkeypatch):
    archive = tmp_path / "test.zip"
    target = tmp_path / "extracted"
    monkeypatch.setattr(dataset, "fetch", lambda *_: archive)
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("repo/tasks/secret", "private")
        z.writestr("repo/src/tau2/module.py", "")
    native._extract("tau2", target)
    assert [p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()] == ["tau2/module.py"]
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("repo/src/tau2/../../escape", "no")
    with pytest.raises(ValueError, match="unsafe path"):
        native._extract("tau2", target)
    assert not (tmp_path / "escape").exists()


@pytest.mark.slow
def test_worker_isolation_retry_cancel_and_crash(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(native, "_idle", threading.local())
    engines = tmp_path / "drivers"
    engines.mkdir()
    shutil.copy(native._ENGINES / "worker.py", engines)
    monkeypatch.setattr(native, "_ENGINES", engines)
    secret = tmp_path / "key.jsonl"
    secret.write_text("private")
    monkeypatch.setenv("BENCHRUNNER_TEST_SECRET", "private")
    monkeypatch.setattr(native, "_base", lambda: tmp_path / "runtimes")
    rt = native._runtime("workbench")
    (rt / "venv/bin").mkdir(parents=True)
    (rt / "venv/lib/python3.12/site-packages").mkdir(parents=True)
    (rt / "venv/bin/python").symlink_to(sys.executable)
    (rt / "venv/.benchrunner-venv.sha256").touch()
    (rt / "source").mkdir()
    (rt / "source.sha256").write_text(native._tree_digest(rt / "source"))
    (engines / "workbench_trial.py").write_text("""
import os
from pathlib import Path

def run(config, exchange):
    print("upstream noise")
    assert "BENCHRUNNER_TEST_SECRET" not in os.environ
    assert not Path(config["secret"]).is_file()
    cmd = exchange(done=False, state={"version": 1})
    if cmd == "exit":
        os._exit(2)
    return {"answer": exchange(request={"action": cmd})}
""")
    env = native.Episode("workbench")
    config = {"secret": str(secret)}
    assert env.start(config) == {"version": 1}
    assert env.start(config) == {"version": 1}  # interrupt the first trial
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            raise br.Unavailable("provider outage")
        return "completed"

    with pytest.raises(br.Unavailable, match="provider outage"):
        env.advance("turn", respond)
    with pytest.raises(ValueError, match="retry"):
        env.advance("different", respond)
    assert env.advance("turn", respond) == {"answer": "completed"}
    assert requests == [{"action": "turn"}] * 2
    env.start(config)
    with pytest.raises(br.Unavailable, match="engine stopped"):
        env.advance("exit")
    (rt / "source/changed.py").write_text("raise AssertionError")
    with pytest.raises(br.Misconfigured, match="Modified"):
        env.start(config)
