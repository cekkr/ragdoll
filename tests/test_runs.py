from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ragdoll import __version__, paths
from ragdoll.config import InferenceConfig, RunConfig, config_to_dict
from ragdoll.runs import (
    RUN_RECORD_FILE,
    RUN_RECORD_VERSION,
    TRACKED_PACKAGES,
    create_run_dir,
    git_state,
    latest_run,
    model_state,
    package_versions,
    parse_submodule_status,
    words_state,
)

NOW = datetime(2026, 12, 9, 13, 4, 5, tzinfo=UTC)


def test_create_run_dir_layout_and_record(tmp_path):
    config = RunConfig(name="smoke-a", kind="smoke", seed=3)
    run_dir = create_run_dir(config, root=tmp_path, now=NOW)
    assert run_dir == tmp_path / "smoke" / "20261209T130405Z-smoke-a"
    record = json.loads((run_dir / RUN_RECORD_FILE).read_text())
    assert record["record_version"] == RUN_RECORD_VERSION
    assert record["created_utc"] == "2026-12-09T13:04:05+00:00"
    assert record["config"] == config_to_dict(config)
    assert record["ragdoll_version"] == __version__
    assert set(record["git"]) == {"commit", "dirty", "submodules"}
    assert set(record["packages"]) == set(TRACKED_PACKAGES)
    assert record["model"]["gguf_path"] == str(config.inference.resolved_gguf_path())
    assert record["words"] is None


def test_timestamp_is_utc(tmp_path):
    local = NOW.astimezone(timezone(timedelta(hours=2)))
    run_dir = create_run_dir(RunConfig(name="a", kind="finetune"), root=tmp_path, now=local)
    assert run_dir.name == "20261209T130405Z-a"


def test_run_dir_is_never_reused(tmp_path):
    config = RunConfig(name="a", kind="smoke")
    create_run_dir(config, root=tmp_path, now=NOW)
    with pytest.raises(FileExistsError):
        create_run_dir(config, root=tmp_path, now=NOW)


def test_default_root_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    run_dir = create_run_dir(RunConfig(name="a", kind="smoke"), now=NOW)
    assert run_dir.parent.parent == tmp_path.resolve()


def test_git_state_of_this_repo():
    state = git_state(paths.REPO_ROOT)
    if state["commit"] is None:
        pytest.skip("not a git checkout")
    assert len(state["commit"]) == 40
    assert isinstance(state["dirty"], bool)


def test_parse_submodule_status():
    a, b, c = "a" * 40, "b" * 40, "c" * 64
    text = f"{a} thirds/cheetah (heads/main)\n+{b} x/y (v1-2-g)\n-{c} z\nnoise"
    assert parse_submodule_status(text) == {"thirds/cheetah": a, "x/y": b, "z": c}
    assert parse_submodule_status(f" {a} p (d)") == {"p": a}


def test_git_state_outside_git(tmp_path):
    assert git_state(tmp_path / "missing") == {"commit": None, "dirty": None, "submodules": {}}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_model_state(tmp_path):
    missing = model_state(tmp_path / "none.gguf")
    assert missing == {
        "gguf_path": str(tmp_path / "none.gguf"),
        "exists": False,
        "size_bytes": None,
        "repo_commit": None,
    }

    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "-q")
    gguf = repo / "m.gguf"
    gguf.write_bytes(b"GGUF1234")
    untracked = model_state(gguf)
    assert untracked["exists"] is True and untracked["size_bytes"] == 8
    assert untracked["repo_commit"] is None  # lies in a repo but is not tracked by it

    _git(repo, "add", "m.gguf")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "m")
    assert model_state(gguf)["repo_commit"] == _git(repo, "rev-parse", "HEAD")


def test_record_uses_configured_gguf(tmp_path):
    gguf = tmp_path / "x.gguf"
    config = RunConfig(name="a", kind="smoke", inference=InferenceConfig(gguf_path=gguf))
    run_dir = create_run_dir(config, root=tmp_path / "runs", now=NOW)
    record = json.loads((run_dir / RUN_RECORD_FILE).read_text())
    assert record["model"]["gguf_path"] == str(gguf)
    assert record["model"]["exists"] is False


def test_package_versions(monkeypatch):
    monkeypatch.setattr("ragdoll.runs.TRACKED_PACKAGES", ("pytest", "no-such-dist-ragdoll"))
    versions = package_versions()
    assert versions["pytest"] == pytest.__version__
    assert versions["no-such-dist-ragdoll"] is None


def test_latest_run(tmp_path):
    assert latest_run("dataset", "toy", root=tmp_path) is None
    older = create_run_dir(RunConfig(name="toy", kind="smoke"), root=tmp_path, now=NOW)
    newer = create_run_dir(
        RunConfig(name="toy", kind="smoke"), root=tmp_path, now=NOW + timedelta(seconds=1)
    )
    create_run_dir(RunConfig(name="x-toy", kind="smoke"), root=tmp_path, now=NOW)
    create_run_dir(RunConfig(name="toy-2", kind="smoke"), root=tmp_path, now=NOW)
    assert older != newer
    assert latest_run("smoke", "toy", root=tmp_path) == newer


def test_words_state_identifies_the_word_file(tmp_path):
    path = tmp_path / "words.sqlite3"
    assert words_state(path) == {"path": str(path), "sha256": None}
    path.write_bytes(b"words")
    assert words_state(path)["sha256"] == hashlib.sha256(b"words").hexdigest()
