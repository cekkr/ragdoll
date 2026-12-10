from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragdoll import paths
from ragdoll.config import run_config_from_dict
from ragdoll.dataset import build, release
from ragdoll.finetune import traces


def worlds_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    config = run_config_from_dict(
        {
            "name": "w",
            "kind": "dataset",
            "seed": 1,
            "dataset": {"allowed_licences": ["Apache-2.0"], "worlds": {"count": 3}},
        }
    )
    dataset_dir, ok = build.build(config)
    assert ok
    render = tmp_path / "render.toml"
    render.write_text(f'name = "r"\nkind = "finetune"\n[render]\ndataset_dir = "{dataset_dir}"\n')
    assert traces.main([str(render)]) == 0
    (render_dir,) = (tmp_path / "runs").glob("finetune/*-r")
    return dataset_dir, render_dir / "replay.json"


def test_publish_copies_and_records(tmp_path, monkeypatch):
    dataset_dir, replay = worlds_dataset(tmp_path, monkeypatch)
    out = tmp_path / "datasets" / "w-1"
    assert release.main([str(dataset_dir), "--replay", str(replay), "--out", str(out)]) == 0
    names = {p.name for p in out.iterdir()}
    assert names == {
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
        "manifest.json",
        "validation.json",
        "release.json",
    }
    info = json.loads((out / "release.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert info["dataset_version"] == manifest["dataset_version"]
    assert info["replay"]["ok"] and set(info["licences"]) == {"Apache-2.0"}
    assert info["parents"] == []
    # never overwritten
    with pytest.raises(release.ReleaseError, match="never overwritten"):
        release.publish(dataset_dir, replay, out)


def test_refuses_failed_replay_other_dataset_and_tampering(tmp_path, monkeypatch):
    dataset_dir, replay = worlds_dataset(tmp_path, monkeypatch)
    report = json.loads(replay.read_text())

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**report, "ok": False, "failures": [{"record": "x"}]}))
    with pytest.raises(release.ReleaseError, match="do not replay"):
        release.publish(dataset_dir, bad, tmp_path / "o1")

    other = tmp_path / "other.json"
    other.write_text(json.dumps({**report, "dataset_dir": "/x", "dataset_version": "y"}))
    with pytest.raises(release.ReleaseError, match="another dataset"):
        release.publish(dataset_dir, other, tmp_path / "o2")

    with (dataset_dir / "train.jsonl").open("a") as out:
        out.write("\n")
    with pytest.raises(release.ReleaseError, match="differs from its manifest"):
        release.publish(dataset_dir, replay, tmp_path / "o3")
    assert not (tmp_path / "o3").exists()


def test_paths_become_repository_relative(tmp_path, monkeypatch):
    dataset_dir, replay = worlds_dataset(tmp_path, monkeypatch)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    manifest["parent"] = {"dataset_dir": str(dataset_dir.resolve())}
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest))
    out = release.publish(dataset_dir, replay, tmp_path / "rel", root=tmp_path)
    text = (out / "manifest.json").read_text()
    assert str(tmp_path) not in text and "runs/dataset/" in text
    assert (out / "train.jsonl").read_bytes() == (dataset_dir / "train.jsonl").read_bytes()
    assert release.relative_paths('{"p": "/a/b/c"}', root=Path("/a")) == '{"p": "b/c"}'
    info = json.loads((out / "release.json").read_text())
    assert len(info["parents"]) <= 2  # a dataset that names itself as parent does not loop
