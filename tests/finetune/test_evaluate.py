from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import EvalConfig, run_config_from_dict
from ragdoll.context import DO_NOT_KNOW
from ragdoll.dataset import build
from ragdoll.finetune import evaluate
from ragdoll.records import read_records, split_path

TOY_DATASET = paths.REPO_ROOT / "configs" / "toy-dataset.toml"


@pytest.fixture
def dataset_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    run_dir, ok = build.build(build.load_run_config(TOY_DATASET))
    assert ok
    return run_dir


def oracle(dataset_dir, split="test"):
    """Fake model: the reference answer with context, 'I do not know' without."""
    answers = {
        r.prompt_messages()[1]["content"]: r.answer
        for r in read_records(split_path(dataset_dir, split))
    }

    def chat(messages):
        text = answers.get(messages[1]["content"], DO_NOT_KNOW)
        return Completion(text, None, text, messages[1]["content"], 10, 5, "stop")

    return chat


def eval_config(**eval_section):
    return run_config_from_dict(
        {"name": "t-eval", "kind": "eval", "eval": {"dataset_run": "toy-dataset", **eval_section}}
    )


def test_oracle_run(dataset_dir, tmp_path):
    run_dir = evaluate.run(eval_config(), chat=oracle(dataset_dir))
    assert run_dir.parent == tmp_path / "eval"
    metrics = json.loads((run_dir / evaluate.METRICS_FILE).read_text())
    assert metrics["dataset"]["dir"] == str(dataset_dir)
    assert metrics["dataset"]["split"] == "test"
    with_context = metrics["metrics"]["with_context"]["all"]
    assert with_context["answer_correct"] == 1.0
    assert with_context["refusal_correct"] == 1.0
    assert with_context["citation_recall"] == 1.0
    assert with_context["step_order"] == 1.0
    closed = metrics["metrics"]["closed_book"]["all"]
    assert closed["answer_correct"] == 0.0 and closed["refused"] == 1.0
    predictions = [
        json.loads(line) for line in (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    ]
    n = len(read_records(split_path(dataset_dir, "test")))
    assert len(predictions) == 2 * n
    assert {p["mode"] for p in predictions} == {"closed_book", "with_context"}
    assert all(len(p["prompt_sha256"]) == 64 for p in predictions)


def test_limit_split_and_modes(dataset_dir):
    config = eval_config(split="validation", modes=["with_context"], limit=3)
    run_dir = evaluate.run(config, chat=oracle(dataset_dir, "validation"))
    lines = (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    assert len(lines) == 3
    assert set(json.loads((run_dir / evaluate.METRICS_FILE).read_text())["metrics"]) == {
        "with_context"
    }


def test_dataset_errors(dataset_dir, tmp_path, capsys):
    with pytest.raises(evaluate.DatasetError, match="no dataset run named 'nope'"):
        evaluate.resolve_dataset(eval_config(dataset_run="nope").eval)
    with pytest.raises(evaluate.DatasetError, match="not a dataset directory"):
        evaluate.resolve_dataset(EvalConfig(dataset_dir=tmp_path))

    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["formats"]["prompt"] = 99
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(evaluate.DatasetError, match="differ from this code"):
        evaluate.load_dataset(dataset_dir, "test")
    manifest["formats"]["prompt"] = 1
    manifest["validation"]["ok"] = False
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(evaluate.DatasetError, match="failed validation"):
        evaluate.load_dataset(dataset_dir, "test")

    config = tmp_path / "e.toml"
    config.write_text('name = "e"\nkind = "eval"\n[eval]\ndataset_run = "toy-dataset"\n')
    assert evaluate.main([str(config)]) == 2
    assert "failed validation" in capsys.readouterr().err


@pytest.mark.model
def test_reference_model_on_two_records(reference_inference_config, dataset_dir):
    config = run_config_from_dict(
        {
            "name": "t-model",
            "kind": "eval",
            "inference": {"n_ctx": 2048, "max_tokens": 200},
            "eval": {"dataset_run": "toy-dataset", "modes": ["with_context"], "limit": 2},
        }
    )
    run_dir = evaluate.run(config)
    metrics = json.loads((run_dir / evaluate.METRICS_FILE).read_text())
    assert metrics["metrics"]["with_context"]["all"]["n"] == 2
