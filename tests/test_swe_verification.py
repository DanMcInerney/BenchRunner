"""SWE-bench workspaces: sealed checkouts from local mirrors, and the setup command that builds them.

Grading itself is upstream's harness; see tests/test_upstream_fidelity_workspace.py.
"""

import json
import subprocess

import pytest

import benchrunner as br
from benchrunner.sets import swebench_lite as swe


def _mirror_with_future_fix(tmp_path):
    source = tmp_path / "upstream"
    source.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.email=test@example.org", "-c", "user.name=Test", *args],
            cwd=source,
            capture_output=True,
            check=True,
            text=True,
            env=swe.worker_env(),
        ).stdout

    git("init", "-q", "-b", "main")
    (source / "calc.py").write_text("def result(): return 0\n")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD").strip()
    (source / "calc.py").write_text("def result(): return 1\n")
    git("commit", "-qam", "the fix")
    git("tag", "v-after-fix")
    fix = git("rev-parse", "HEAD").strip()
    mirror = swe._mirror_dir("acme/calc", tmp_path)
    mirror.parent.mkdir(parents=True)
    git("clone", "--bare", "-q", ".", str(mirror))
    return base, fix


def test_prepare_workspace_seals_history_at_base_commit(tmp_path):
    base, fix = _mirror_with_future_fix(tmp_path)
    case = br.Case("acme__calc-1", {"repo": "acme/calc", "base_commit": base})
    root = br.ExecutionRoot.create(tmp_path / "exec", prefix="swe")
    try:
        swe.prepare_workspace(case, root, data_root=tmp_path)
        assert (root.workspace / "calc.py").read_text() == "def result(): return 0\n"
        probe = subprocess.run(["git", "-C", str(root.workspace), "cat-file", "-e", f"{fix}^{{commit}}"], capture_output=True)
        refs = subprocess.run(["git", "-C", str(root.workspace), "for-each-ref"], capture_output=True, text=True).stdout
        assert probe.returncode != 0 and refs == ""
    finally:
        root.cleanup()


def test_prepare_workspace_names_the_setup_command_when_a_mirror_is_missing(tmp_path):
    root = br.ExecutionRoot.create(tmp_path / "exec", prefix="swe")
    try:
        with pytest.raises(br.ScoringError, match=r"benchrunner\.sets\.swebench_lite setup"):
            swe.prepare_workspace(br.Case("a__b-1", {"repo": "a/b", "base_commit": "0" * 40}), root, data_root=tmp_path)
    finally:
        root.cleanup()


def test_setup_command_builds_mirrors_for_the_ingested_repositories(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "swebench_verified"
    directory.mkdir()
    rows = [
        {"id": "a__b-1", "group": "a__b-1", "split": "dev", "payload": {"repo": "a/b"}},
        {"id": "c__d-1", "group": "c__d-1", "split": "heldout", "payload": {"repo": "c/d"}},
    ]
    (directory / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    built: list[str] = []

    def _fake_mirror(repo, root=None):
        built.append(repo)
        path = swe._mirror_dir(repo, root)
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(swe, "ensure_mirror", _fake_mirror)
    monkeypatch.setattr(swe, "amd64_problem", lambda: None)
    assert swe.main(["setup", "swebench_verified", "--split", "dev", "--no-harness", "--data", str(tmp_path)]) == 0
    assert built == ["a/b"]
    assert swe.main(["setup", "swebench_verified", "--no-harness", "--data", str(tmp_path)]) == 0
    assert built == ["a/b", "a/b", "c/d"]
    assert swe.main(["setup", "swebench_lite", "--no-harness", "--data", str(tmp_path)]) == 2
    assert "benchrunner ingest swebench_lite --fetch" in capsys.readouterr().err
