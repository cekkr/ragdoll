from __future__ import annotations

import json

import pytest

from ragdoll import paths, smoke
from ragdoll.config import RunConfig, load_run_config


@pytest.mark.model
def test_smoke_cli_writes_report(reference_inference_config, monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    config = tmp_path / "smoke.toml"
    config.write_text('name = "t"\nkind = "smoke"\n[inference]\nn_ctx = 2048\nmax_tokens = 64\n')
    assert smoke.main([str(config)]) == 0
    (report_path,) = tmp_path.glob("smoke/*-t/smoke.json")
    report = json.loads(report_path.read_text())
    assert report["passed"] is True
    assert {c["name"] for c in report["cases"]} == {name for name, *_ in smoke.CASES}


def test_smoke_cli_config_error(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "t"\n')
    assert smoke.main([str(bad)]) == 2
    assert "kind: required key is missing" in capsys.readouterr().err


def test_default_smoke_config_is_valid():
    config = load_run_config(smoke.DEFAULT_CONFIG)
    assert isinstance(config, RunConfig) and config.kind == "smoke"
