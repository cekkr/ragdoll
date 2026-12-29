from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import load_run_config, run_config_from_dict
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset import build
from ragdoll.finetune import evaluate, samples
from ragdoll.records import read_records, split_path

EVAL = """name = "t"
kind = "eval"
[eval]
dataset_run = "worlds"
split = "{split}"
modes = ["planned"]
[planning]
max_rounds = 5
[retrieval]
token_budget = 4096
"""


@pytest.fixture
def run(monkeypatch, tmp_path):
    """An evaluation whose model follows the traces, except that it answers chains at once."""
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    dataset = {
        "allowed_licences": ["Apache-2.0"],
        "validation_fraction": 0.5,
        "worlds": {"count": 8},
    }
    dataset_dir, ok = build.build(
        run_config_from_dict({"name": "worlds", "kind": "dataset", "seed": 11, "dataset": dataset})
    )
    assert ok
    config = tmp_path / "eval.toml"
    config.write_text(EVAL.format(split="validation"))
    loaded = load_run_config(config)
    rows = []
    for record in read_records(split_path(dataset_dir, "validation")):
        if record.trace is None:
            continue
        texts = [step.text() for step in record.trace.rounds] + [record.answer]
        if record.trace.pattern == "chain":
            texts = ['{"action": "answer"}', NOT_IN_CONTEXT]
        queue = iter(texts)

        def chat(messages, queue=queue):
            text = next(queue)
            return Completion(text, None, text, messages[-1]["content"], 1, 1, "stop")

        plan = evaluate.trace_planner(chat, loaded.retrieval, loaded.planning)
        evaluate.evaluate_records([record], ["planned"], chat, plan=plan, on_prediction=rows.append)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return config, predictions


def test_document_shows_replies_queries_and_outcomes(run, tmp_path):
    config, predictions = run
    out = tmp_path / "samples.md"
    args = [str(config), str(predictions), "--out", str(out), "--label", "M"]
    assert samples.main(args) == 0
    text = out.read_text()
    assert text.count('<a id="s') == 50
    assert "**Model:** M" in text and "`direction_fallback` on" in text
    assert "Queries already run:" in text
    assert "Answer the question using only the context" in text
    chain = text[text.index("worlds:chain — ") :].split("<a id=")[0]
    assert "**Wrong: evidence not found.** The model refused;" in chain
    assert "The reference trace replies here:" in chain
    assert "Planning ended because the model chose to answer." in chain
    lookup = text[text.index("worlds:lookup — ") :].split("<a id=")[0]
    assert '"op": "search"' in lookup and "Added to the context:" in lookup
    assert samples.main(args) == 0
    assert out.read_text() == text  # the same samples again


def test_a_replay_that_differs_from_the_run_is_an_error(run, tmp_path, capsys):
    config, predictions = run
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    for row in rows:
        row["context_items"] = row["context_items"][:-1]
    predictions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "samples.md"
    assert samples.main([str(config), str(predictions), "--out", str(out)]) == 2
    assert "differs from the prediction" in capsys.readouterr().err
    assert not out.exists()


def test_refused_requests(run, tmp_path, capsys):
    config, predictions = run
    out = ["--out", str(tmp_path / "samples.md")]
    assert samples.main([str(config), str(predictions), *out, "--count", "5000"]) == 2
    assert "5000 samples wanted" in capsys.readouterr().err
    config.write_text(EVAL.format(split="test"))
    assert samples.main([str(config), str(predictions), *out]) == 2
    assert "test split are refused" in capsys.readouterr().err


def test_completed_path_has_answer_prompt_without_a_model_plan(run):
    from dataclasses import replace

    from ragdoll.dataset_files import load_dataset, resolve_dataset

    config = load_run_config(run[0], ["planning.guided=true", "planning.stop_on_path=true"])
    records = load_dataset(resolve_dataset(config.eval), "validation")[1]
    record = next(
        r for r in records if r.trace and r.trace.pattern == "known" and len(r.citations) == 1
    )
    graph = record.trace.graph
    fact = graph.node(record.citations[0])
    record = replace(
        record, question=f"What is the {fact.predicate} of {graph.entity(fact.subject).name}?"
    )

    def answer(messages):
        assert "Queries already run" not in messages[-1]["content"]
        return Completion(record.answer, None, record.answer, "", 1, 1, "stop")

    rows = []
    planner = evaluate.trace_planner(answer, config.retrieval, config.planning)
    evaluate.evaluate_records(
        [record], ["planned"], answer, plan=planner, on_prediction=rows.append
    )
    row = rows[0]
    assert row["ready_path"] == list(record.citations)
    assert row["score"]["first_action_correct"] and row["planning_rounds"] == 0
    sample = samples.replay(record, row, config)
    rendered = samples.render([sample], max_rounds=5, facts=[])
    assert "visible facts completed the path" in rendered
    assert "Planning prompt, round 1" not in rendered
