from __future__ import annotations

import json

from ragdoll import paths
from ragdoll.dataset import build
from ragdoll.dataset.manifest import file_sha256
from ragdoll.records import read_records

TOY_CONFIG = paths.REPO_ROOT / "configs" / "toy-dataset.toml"


def test_build_toy_dataset(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    assert build.main([str(TOY_CONFIG)]) == 0
    (run_dir,) = tmp_path.glob("dataset/*-toy-dataset")
    names = {p.name for p in run_dir.iterdir()}
    assert names == {
        "run.json",
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
        "validation.json",
        "manifest.json",
    }
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["validation"]["ok"] is True
    assert manifest["formats"] == {
        "record_schema": 2,
        "context": 1,
        "prompt": 1,
        "kg": 1,
        "planning": 1,
    }
    for split, entry in manifest["files"].items():
        path = run_dir / entry["path"]
        assert entry["sha256"] == file_sha256(path)
        records = read_records(path)
        assert len(records) == entry["records"]
        assert {r.split for r in records} <= {split}
    # Every task type is in every split with the toy config's seed.
    for counts in manifest["counts"].values():
        assert set(counts) == {"fact_qa", "multi_hop", "procedure", "unanswerable", "not_in_graph"}
    assert "dataset written to" in capsys.readouterr().out
    run_record = json.loads((run_dir / "run.json").read_text())
    assert run_record["config"]["dataset"]["allowed_licences"] == ["Apache-2.0"]


def test_dataset_version_is_content_addressed(monkeypatch, tmp_path):
    versions = []
    for root in ("a", "b"):
        monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / root))
        run_dir, ok = build.build(build.load_run_config(TOY_CONFIG))
        assert ok
        versions.append(json.loads((run_dir / "manifest.json").read_text())["dataset_version"])
    assert versions[0] == versions[1]


def test_validation_failure_exit_code(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    config = tmp_path / "bad.toml"
    config.write_text(
        'name = "bad"\nkind = "dataset"\n[dataset]\n'
        f'kg_path = "{paths.REPO_ROOT / "examples" / "toy-kg.json"}"\n'
        'allowed_licences = ["MIT"]\n'
    )
    assert build.main([str(config)]) == 1
    assert "VALIDATION FAILED" in capsys.readouterr().err
    (run_dir,) = tmp_path.glob("dataset/*-bad")
    assert json.loads((run_dir / "manifest.json").read_text())["validation"]["ok"] is False


def test_config_errors_exit_2(tmp_path, capsys):
    config = tmp_path / "c.toml"
    config.write_text('name = "c"\nkind = "smoke"\n')
    assert build.main([str(config)]) == 2
    config.write_text(
        'name = "c"\nkind = "dataset"\n[dataset]\nkg_path = "missing.json"\n'
        'allowed_licences = ["MIT"]\n'
    )
    assert build.main([str(config)]) == 2
    assert "cannot read knowledge graph" in capsys.readouterr().err


def test_import_splits_restrict_assignment(tmp_path, monkeypatch):
    from ragdoll.config import run_config_from_dict
    from ragdoll.records import read_records, split_path

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    sample = paths.REPO_ROOT / "tests" / "data" / "musique-sample.jsonl"
    config = run_config_from_dict(
        {
            "name": "held-out",
            "kind": "dataset",
            "dataset": {
                "allowed_licences": ["CC-BY-SA-4.0"],
                "imports": [{"format": "musique", "path": str(sample), "splits": ["test"]}],
            },
        }
    )
    run_dir, ok = build.build(config)
    assert ok
    assert len(read_records(split_path(run_dir, "test"))) == 3
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["sources"][0]["splits"] == ["test"]


def test_cli_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    args = [str(TOY_CONFIG), "--set", "name=toy-seed-7", "--set", "seed=7"]
    assert build.main(args) == 0
    (run_dir,) = tmp_path.glob("dataset/*-toy-seed-7")
    record = json.loads((run_dir / "run.json").read_text())
    assert record["config"]["seed"] == 7 and record["config"]["name"] == "toy-seed-7"
    assert build.main([str(TOY_CONFIG), "--set", "dataset.distractors=-1"]) == 2
