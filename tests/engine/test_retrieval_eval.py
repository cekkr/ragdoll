from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.config import run_config_from_dict
from ragdoll.dataset import build
from ragdoll.dataset_files import DatasetError
from ragdoll.engine import retrieval_eval
from ragdoll.records import read_records, split_path

TOY_DATASET = paths.REPO_ROOT / "configs" / "toy-dataset.toml"
TOY_RETRIEVAL = paths.REPO_ROOT / "configs" / "toy-retrieval.toml"


@pytest.fixture
def dataset_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    run_dir, ok = build.build(build.load_run_config(TOY_DATASET))
    assert ok
    return run_dir


def test_toy_retrieval_run(dataset_dir, tmp_path):
    run_dir = retrieval_eval.run(retrieval_eval.load_run_config(TOY_RETRIEVAL))
    assert run_dir.parent == tmp_path / "eval"
    records = read_records(split_path(dataset_dir, "test"))
    lines = (run_dir / retrieval_eval.RESULTS_FILE).read_text().splitlines()
    assert len(lines) == sum(r.answerable for r in records)
    metrics = json.loads((run_dir / retrieval_eval.METRICS_FILE).read_text())
    assert metrics["dataset"]["skipped_unanswerable"] == sum(not r.answerable for r in records)
    assert metrics["store"] == "memory"
    overall = metrics["metrics"]["all"]
    assert overall["recall"] == 1.0 and overall["mrr"] == 1.0
    assert overall["context_tokens"] <= 1024
    first = json.loads(lines[0])
    assert first["gold"] and first["retrieval"]["trace"]


def test_score_retrieval_ranks():
    from ragdoll.engine.retrieval import Retrieval, ScoredItem

    class FakeRecord:
        citations = ("a", "b")

    class FakeBundle:
        items = ("x", "a")

    ranked = tuple(ScoredItem(i, 1.0, 1.0, 0.0) for i in ("x", "a", "y", "b"))
    retrieval = Retrieval("q", FakeBundle(), ranked, (), 10, ())
    scores = retrieval_eval.score_retrieval(FakeRecord(), retrieval, top_k=3)
    assert scores["recall"] == 0.5 and scores["found_all"] is False
    assert scores["ranked_recall"] == 0.5
    assert scores["mrr"] == 0.5


def test_graph_mismatch_and_cli_errors(dataset_dir, tmp_path, capsys):
    other = tmp_path / "other.json"
    kg = json.loads((paths.REPO_ROOT / "examples" / "toy-kg.json").read_text())
    kg["id"] = "other-graph"
    other.write_text(json.dumps(kg))
    config = run_config_from_dict(
        {
            "name": "r",
            "kind": "eval",
            "eval": {"dataset_run": "toy-dataset", "modes": ["retrieved"]},
            "engine": {"kg_path": str(other)},
        }
    )
    with pytest.raises(DatasetError, match="other-graph"):
        retrieval_eval.run(config)
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "r"\nkind = "eval"\n[eval]\ndataset_run = "toy-dataset"\n')
    assert retrieval_eval.main([str(bad)]) == 2
    assert "[engine]" in capsys.readouterr().err
