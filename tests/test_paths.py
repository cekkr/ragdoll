from pathlib import Path

import pytest

from ragdoll import paths

SCRIPT = paths.REPO_ROOT / "scripts" / "setup_env.sh"


def test_repo_root_contains_project_files():
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()
    assert (paths.REPO_ROOT / "src" / "ragdoll").is_dir()


@pytest.mark.parametrize(
    "line",
    [
        f'MODEL_ID="{paths.REFERENCE_MODEL_ID}"',
        f'GGUF_REPO="{paths.REFERENCE_GGUF_REPO}"',
        f'GGUF_QUANT="{paths.REFERENCE_GGUF_QUANT}"',
        'CHEETAH_DIR="${REPO_ROOT}/thirds/cheetah"',
        'CHEETAH_SERVER="${CHEETAH_DIR}/cheetah-server"',
    ],
)
def test_setup_script_constants_match_paths(line):
    assert line in SCRIPT.read_text().splitlines()


def test_cheetah_dir():
    assert paths.CHEETAH_DIR == paths.THIRDS_DIR / "cheetah"


def test_default_cheetah_server_path(monkeypatch):
    monkeypatch.delenv(paths.CHEETAH_SERVER_ENV, raising=False)
    assert paths.cheetah_server_path().parent == paths.CHEETAH_DIR
    assert paths.cheetah_server_path().name.startswith("cheetah-server")


def test_cheetah_server_override(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(paths.CHEETAH_SERVER_ENV, str(tmp_path / "srv"))
    assert paths.cheetah_server_path() == tmp_path / "srv"


def test_default_gguf_path(monkeypatch):
    monkeypatch.delenv(paths.REFERENCE_GGUF_ENV, raising=False)
    expected = paths.THIRDS_DIR / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-Q4_K_M.gguf"
    assert paths.reference_gguf_path() == expected


def test_default_base_model_dir(monkeypatch):
    monkeypatch.delenv(paths.REFERENCE_MODEL_DIR_ENV, raising=False)
    assert paths.reference_model_dir() == paths.THIRDS_DIR / "Qwen3.5-9B"


def test_default_runs_dir(monkeypatch):
    monkeypatch.delenv(paths.RUNS_DIR_ENV, raising=False)
    assert paths.runs_dir() == paths.REPO_ROOT / "runs"


def test_runs_dir_is_ignored_by_git():
    assert "/runs/" in (paths.REPO_ROOT / ".gitignore").read_text().splitlines()


def test_env_overrides(monkeypatch, tmp_path: Path):
    gguf = tmp_path / "model.gguf"
    monkeypatch.setenv(paths.REFERENCE_GGUF_ENV, str(gguf))
    monkeypatch.setenv(paths.REFERENCE_MODEL_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    assert paths.reference_gguf_path() == gguf.resolve()
    assert paths.reference_model_dir() == tmp_path.resolve()
    assert paths.runs_dir() == (tmp_path / "runs").resolve()


@pytest.mark.parametrize("recipe", ["mixed", "guarded"])
def test_mixed_script_keeps_the_reset_target_separate_from_export(tmp_path, monkeypatch, recipe):
    import os
    import subprocess

    calls = tmp_path / "calls"
    python = tmp_path / "python"
    python.write_text(
        '#!/bin/bash\necho "$*" >> "$CALLS"\nif [[ "$2" == ragdoll.finetune.train ]]; then exit 2; fi\n'
    )
    python.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CALLS", str(calls))
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT.with_name("train_mixed.sh")),
            *(["--guarded"] if recipe == "guarded" else []),
            "--cheetah-port",
            "4500",
            "--set",
            "export.bf16_scratch_dir=/dev/shm",
        ],
        check=False,
    )
    assert result.returncode == 2
    commands = calls.read_text().splitlines()
    if recipe == "guarded":
        assert commands[1] == "-m ragdoll.dataset.curate configs/guarded-graph.toml"
    assert len(commands) == (5 if recipe == "guarded" else 4)
    assert (
        commands[-1]
        == f"-m ragdoll.finetune.train configs/{recipe}-train.toml --set train.cheetah_port=4500"
    )
