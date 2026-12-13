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


def test_trace_retrieval_scores_only_answerable_trace_records(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    data = run_config_from_dict(
        {
            "name": "worlds",
            "kind": "dataset",
            "seed": 2,
            "dataset": {
                "allowed_licences": ["Apache-2.0"],
                "worlds": {"count": 3, "questions": 1},
                "validation_fraction": 0,
                "test_fraction": 0,
            },
        }
    )
    dataset_dir, ok = build.build(data)
    assert ok
    settings = run_config_from_dict(
        {
            "name": "trace-retrieval",
            "kind": "eval",
            "eval": {
                "dataset_dir": str(dataset_dir),
                "split": "train",
                "modes": ["retrieved"],
                "trace_retrieval": True,
            },
        }
    )
    run_dir = retrieval_eval.run(settings)
    metrics = json.loads((run_dir / retrieval_eval.METRICS_FILE).read_text())
    eligible = [
        r for r in read_records(split_path(dataset_dir, "train")) if r.trace and r.answerable
    ]
    assert metrics["trace_retrieval"] and metrics["graph"] is None
    assert metrics["metrics"]["all"]["n"] == len(eligible) > 0
    assert metrics["metrics"]["all"]["recall"] > 0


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


def test_parse_grid_and_combinations():
    from ragdoll.config import ConfigError, RetrievalConfig

    grid = retrieval_eval.parse_grid(["retrieval.top_k=3,8,3", "retrieval.hop_decay=0.5,1"])
    assert grid == {"top_k": (3, 8), "hop_decay": (0.5, 1)}
    settings = retrieval_eval.combinations(RetrievalConfig(hops=2), grid)
    assert [(s.top_k, s.hop_decay, s.hops) for s in settings] == [
        (3, 0.5, 2),
        (3, 1.0, 2),
        (8, 0.5, 2),
        (8, 1.0, 2),
    ]
    for bad in ("top_k=3", "eval.limit=3", "retrieval.nope=1", "retrieval.top_k=3,"):
        with pytest.raises(ConfigError):
            retrieval_eval.parse_grid([bad])
    for bad in (
        {"top_k": (0,)},
        {"hops": ("two",)},
        {"top_k": tuple(range(1, 65)), "hops": (0, 1, 2, 3, 3)},
    ):
        with pytest.raises(ConfigError):
            retrieval_eval.combinations(RetrievalConfig(), {k: tuple(v) for k, v in bad.items()})


def test_sweep(dataset_dir, tmp_path, capsys):
    args = [str(TOY_RETRIEVAL), "--grid", "retrieval.top_k=1,3,8", "--grid", "retrieval.hops=0,1"]
    # Settings are never tuned on the test split.
    assert retrieval_eval.main(args) == 2
    assert "never on test" in capsys.readouterr().err
    assert retrieval_eval.main([*args, "--set", "eval.split=train"]) == 0
    (run_dir,) = (tmp_path / "eval").iterdir()
    sweep = json.loads((run_dir / retrieval_eval.SWEEP_FILE).read_text())
    assert sweep["dataset"]["split"] == "train" and sweep["grid"] == {
        "top_k": [1, 3, 8],
        "hops": [0, 1],
    }
    results = sweep["results"]
    assert len(results) == 6
    keys = [retrieval_eval._rank(r) for r in results]
    assert keys == sorted(keys)  # best first
    by_setting = {(r["retrieval"]["top_k"], r["retrieval"]["hops"]): r["metrics"] for r in results}
    # One item cannot hold both facts of a two-hop question.
    assert by_setting[(1, 1)]["multi_hop"]["found_all"] == 0.0
    assert by_setting[(8, 1)]["all"]["recall"] >= by_setting[(1, 1)]["all"]["recall"]
    assert results[0]["metrics"]["all"]["recall"] == max(
        m["all"]["recall"] for m in by_setting.values()
    )


def test_budget_report(dataset_dir):
    run_dir = retrieval_eval.run(retrieval_eval.load_run_config(TOY_RETRIEVAL))
    metrics = json.loads((run_dir / retrieval_eval.METRICS_FILE).read_text())
    budget = metrics["budget"]
    lines = [
        json.loads(x) for x in (run_dir / retrieval_eval.RESULTS_FILE).read_text().splitlines()
    ]
    nodes = [line["score"]["nodes"] for line in lines]
    assert budget["n"] == len(lines) and budget["nodes"]["max"] == max(nodes) > 0
    assert budget["queries"]["limit"] == 64 and budget["nodes"]["limit"] == 2048
    assert budget["queries"]["over_half"] == 0


def test_budget_report_numbers():
    from ragdoll.engine.query import QueryBudget

    rows = [("t", {"queries": q, "nodes": n}) for q, n in ((2, 10), (4, 30), (8, 90))]
    report = retrieval_eval.budget_report(rows, QueryBudget(max_queries=10, max_nodes=100))
    assert report["queries"] == {
        "limit": 10,
        "mean": 4.67,
        "p95": 8,
        "max": 8,
        "max_share": 0.8,
        "over_half": 1,
    }
    assert report["nodes"]["over_half"] == 1 and report["nodes"]["p95"] == 90
    assert retrieval_eval.percentile([5, 1, 3, 2], 0.5) == 2
    assert retrieval_eval.budget_report([])["queries"] == {"limit": 64}
