from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.config import EvalConfig
from ragdoll.dataset import build
from ragdoll.dataset_files import DatasetError, check_graph, load_dataset, resolve_dataset
from ragdoll.knowledge import KnowledgeGraph, load_kg

TOY_DATASET = paths.REPO_ROOT / "configs" / "toy-dataset.toml"


@pytest.fixture
def dataset_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    run_dir, ok = build.build(build.load_run_config(TOY_DATASET))
    assert ok
    return run_dir


def test_resolve_and_load(dataset_dir):
    assert resolve_dataset(EvalConfig(dataset_run="toy-dataset")) == dataset_dir
    manifest, records = load_dataset(dataset_dir, "test")
    assert manifest["name"] == "toy-dataset" and records
    check_graph(manifest, load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json"))
    with pytest.raises(DatasetError, match="generated from graph 'toy-brennmoor'"):
        check_graph(manifest, KnowledgeGraph(id="other", version="1"))


def test_dataset_errors(dataset_dir, tmp_path):
    with pytest.raises(DatasetError, match="no dataset run named 'nope'"):
        resolve_dataset(EvalConfig(dataset_run="nope"))
    with pytest.raises(DatasetError, match="not a dataset directory"):
        resolve_dataset(EvalConfig(dataset_dir=tmp_path))

    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["formats"]["prompt"] = 99
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="differ from this code"):
        load_dataset(dataset_dir, "test")
    manifest["formats"].update(prompt=1, context=3)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="unsupported context format"):
        load_dataset(dataset_dir, "test")
    manifest["formats"]["context"] = 1
    manifest["validation"]["ok"] = False
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="failed validation"):
        load_dataset(dataset_dir, "test")
