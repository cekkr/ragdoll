from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import run_config_from_dict
from ragdoll.context import DO_NOT_KNOW
from ragdoll.dataset import build
from ragdoll.finetune import evaluate
from ragdoll.records import read_records, split_path

TOY_DATASET = paths.REPO_ROOT / "configs" / "toy-dataset.toml"
TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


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


def test_cli_reports_dataset_errors(dataset_dir, tmp_path, capsys):
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["validation"]["ok"] = False
    manifest_path.write_text(json.dumps(manifest))
    config = tmp_path / "e.toml"
    config.write_text('name = "e"\nkind = "eval"\n[eval]\ndataset_run = "toy-dataset"\n')
    assert evaluate.main([str(config)]) == 2
    assert "failed validation" in capsys.readouterr().err


def question_oracle(dataset_dir, split="test"):
    """Fake model: the reference answer of whatever question it is asked.

    An unanswerable record repeats its fact_qa twin's question; the answerable
    record's answer wins, since retrieval finds the withheld fact.
    """
    records = read_records(split_path(dataset_dir, split))
    answers = {r.question: r.answer for r in records if r.answerable}

    def chat(messages):
        question = messages[-1]["content"].rsplit("Question: ", 1)[1]
        text = answers.get(question, DO_NOT_KNOW)
        return Completion(text, None, text, messages[-1]["content"], 10, 5, "stop")

    return chat


def test_retrieved_mode(dataset_dir):
    config = run_config_from_dict(
        {
            "name": "t-retrieved",
            "kind": "eval",
            "eval": {"dataset_run": "toy-dataset", "modes": ["retrieved"]},
            "engine": {"kg_path": str(TOY_KG)},
        }
    )
    run_dir = evaluate.run(config, chat=question_oracle(dataset_dir))
    records = read_records(split_path(dataset_dir, "test"))
    predictions = [
        json.loads(line) for line in (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    ]
    retrieved = [p for p in predictions if p["mode"] == "retrieved"]
    # unanswerable records are skipped, not_in_graph records are scored
    assert len(retrieved) == sum(r.answerable or r.task_type == "not_in_graph" for r in records)
    assert {p["task_type"] for p in retrieved} >= {"fact_qa", "not_in_graph"}
    assert all(p["context_items"] for p in retrieved)
    metrics = json.loads((run_dir / evaluate.METRICS_FILE).read_text())
    cell = metrics["metrics"]["retrieved"]["all"]
    assert cell["answer_correct"] == 1.0
    absent = metrics["metrics"]["retrieved"]["not_in_graph"]
    assert absent["refusal_correct"] == 1.0
    assert cell["invalid_citations"] == 0.0  # the toy test split retrieves every gold item
    assert metrics["graph"]["kg_id"] == "toy-brennmoor"


def test_retrieved_mode_with_planning(dataset_dir):
    """Planning prompts reach the model; an answer that is not a plan ends planning."""
    config = run_config_from_dict(
        {
            "name": "t-planning",
            "kind": "eval",
            "eval": {"dataset_run": "toy-dataset", "modes": ["retrieved"]},
            "engine": {"kg_path": str(TOY_KG)},
            "planning": {"max_rounds": 2},
        }
    )
    run_dir = evaluate.run(config, chat=question_oracle(dataset_dir))
    predictions = [
        json.loads(line) for line in (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    ]
    assert predictions
    assert all(p["planning_rounds"] == 1 and p["context_tokens"] > 0 for p in predictions)
    metrics = json.loads((run_dir / evaluate.METRICS_FILE).read_text())
    assert metrics["metrics"]["retrieved"]["all"]["context_recall"] == 1.0


def test_retrieved_mode_needs_a_retriever(dataset_dir):
    records = read_records(split_path(dataset_dir, "test"))
    with pytest.raises(ValueError, match="retrieve function"):
        evaluate.evaluate_records(records, ["retrieved"], question_oracle(dataset_dir))


def test_trace_retrieval_runs_engine_on_questions(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    settings = run_config_from_dict(
        {
            "name": "worlds",
            "kind": "dataset",
            "seed": 2,
            "dataset": {
                "allowed_licences": ["Apache-2.0"],
                "worlds": {"count": 2, "questions": 1},
                "validation_fraction": 0,
                "test_fraction": 0,
            },
        }
    )
    dataset_dir, ok = build.build(settings)
    assert ok
    config = run_config_from_dict(
        {
            "name": "cold",
            "kind": "eval",
            "eval": {
                "dataset_dir": str(dataset_dir),
                "split": "train",
                "modes": ["retrieved"],
                "trace_retrieval": True,
            },
        }
    )
    run_dir = evaluate.run(config, chat=question_oracle(dataset_dir, "train"))
    records = {r.id: r for r in read_records(split_path(dataset_dir, "train")) if r.trace}
    predicted = [
        json.loads(row) for row in (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    ]
    assert {row["record_id"] for row in predicted} == set(records)
    assert all(row["total_seconds"] >= row["retrieval_seconds"] >= 0 for row in predicted)
    assert all(row["total_seconds"] >= row["seconds"] >= 0 for row in predicted)
    assert any(not r.answerable for r in records.values())
    assert any(
        row["context_items"] != list(records[row["record_id"]].context.items) for row in predicted
    )


def _world_records():
    from ragdoll.config import WorldsConfig
    from ragdoll.dataset.worlds import generate_worlds_records

    return [
        r for r in generate_worlds_records(WorldsConfig(count=2), seed=4) if r.trace is not None
    ]


def trace_oracle(record, *, first_reply=None):
    """Fake model: the trace's replies to planning prompts, the reference answer after."""
    from ragdoll.planning import PLANNER_SYSTEM_PROMPT

    replies = [r.text() for r in record.trace.rounds]
    if first_reply is not None:
        replies[0] = first_reply

    def chat(messages):
        planning = messages[0]["content"] == PLANNER_SYSTEM_PROMPT
        text = replies.pop(0) if planning and replies else record.answer
        if planning and text == record.answer:
            text = '{"action": "answer"}'
        return Completion(text, None, text, messages[-1]["content"], 10, 5, "stop")

    return chat


def test_planned_mode_with_the_trace_replies_scores_perfectly():
    from ragdoll.config import PlanningConfig, RetrievalConfig

    records = _world_records()
    assert {r.trace.pattern for r in records} >= {"known", "chain", "missing"}
    for record in records:
        chat = trace_oracle(record)
        plan = evaluate.trace_planner(
            chat, RetrievalConfig(token_budget=4096), PlanningConfig(max_rounds=5)
        )
        metrics = evaluate.evaluate_records([record], ["planned"], chat, plan=plan)
        cell = metrics["planned"][record.trace.pattern]
        assert cell["first_action_correct"] == 1.0 and cell["plan_valid"] == 1.0, record.id
        assert cell["extra_rounds"] == 0 and cell["query_errors"] == 0, record.id
        assert cell["found_expected"] in (1.0, None), record.id
        if record.answerable:
            assert cell["answer_correct"] == 1.0 and cell["context_recall"] == 1.0, record.id
        else:
            assert cell["refusal_correct"] == 1.0, record.id


def test_planned_mode_scores_a_model_that_answers_at_once():
    from ragdoll.config import PlanningConfig, RetrievalConfig

    record = next(r for r in _world_records() if r.trace.pattern == "chain")
    chat = trace_oracle(record, first_reply='{"action": "answer"}')
    plan = evaluate.trace_planner(chat, RetrievalConfig(token_budget=4096), PlanningConfig(5))
    predictions = []
    metrics = evaluate.evaluate_records(
        [record], ["planned"], chat, plan=plan, on_prediction=predictions.append
    )
    cell = metrics["planned"]["chain"]
    assert cell["first_action_correct"] == 0.0 and cell["found_expected"] == 0.0
    assert cell["extra_rounds"] == 1 - len(record.trace.rounds)
    assert predictions[0]["pattern"] == "chain" and predictions[0]["plan_errors"] == []


def test_match_trace_format_preserves_configured_round_limits(monkeypatch):
    from dataclasses import replace

    from ragdoll.config import ConfigError, PlanningConfig, RetrievalConfig
    from ragdoll.planning import GUIDED_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT

    with pytest.raises(ConfigError, match="planned validation"):
        eval_config(dataset_run="data", match_trace_format=True, split="test")
    record = next(r for r in _world_records() if r.trace.pattern == "chain")
    prompts = []
    limits = []
    recoveries = []
    planner = evaluate.Planner

    def observe(retriever, chat, settings):
        limits.append(settings.max_rounds)
        recoveries.append(settings.recover_guided)
        return planner(retriever, chat, settings)

    monkeypatch.setattr(evaluate, "Planner", observe)

    def chat(messages):
        prompts.append(messages[0]["content"])
        return Completion(record.trace.rounds[0].text(), None, "", "", 10, 5, "stop")

    plan = evaluate.trace_planner(
        chat, RetrievalConfig(), PlanningConfig(max_rounds=1), match_trace_format=True
    )
    assert len(plan(record).rounds) == 1
    guided = replace(record, trace=replace(record.trace, planning_format=2))
    assert len(plan(guided).rounds) == 1
    assert prompts == [PLANNER_SYSTEM_PROMPT, GUIDED_SYSTEM_PROMPT]
    assert limits == [1, 1]
    plan = evaluate.trace_planner(
        chat,
        RetrievalConfig(),
        PlanningConfig(max_rounds=7, guided=True, recover_guided=True),
        match_trace_format=True,
        legacy_max_rounds=5,
    )
    plan(record)
    plan(guided)
    assert limits[-2:] == [5, 7]
    assert recoveries == [False, False, False, True]


def test_planned_mode_needs_a_plan_function_and_skips_non_traces(dataset_dir):
    with pytest.raises(ValueError, match="plan function"):
        evaluate.evaluate_records([], ["planned"], oracle(dataset_dir))
    records = read_records(split_path(dataset_dir, "test"))
    plan = evaluate.trace_planner(oracle(dataset_dir), *_configs())
    assert evaluate.evaluate_records(records, ["planned"], oracle(dataset_dir), plan=plan) == {}


def _configs():
    from ragdoll.config import PlanningConfig, RetrievalConfig

    return RetrievalConfig(), PlanningConfig(max_rounds=2)


def test_strict_grounding_replaces_ungrounded_answers(dataset_dir):
    records = [r for r in read_records(split_path(dataset_dir, "test")) if r.answerable]
    answers = {r.prompt_messages()[1]["content"]: r.answer for r in records}

    def embellishing(messages):
        reference = answers.get(messages[1]["content"], DO_NOT_KNOW)
        text = f"{reference} Source: Atlas of Europe, 1987."
        return Completion(text, None, text, messages[1]["content"], 10, 5, "stop")

    rows = []
    metrics = evaluate.evaluate_records(
        records, ["with_context"], embellishing, on_prediction=rows.append, strict_grounding=True
    )
    assert metrics["with_context"]["all"]["refused"] == 1.0
    assert all(row["answer"].startswith("The context does not contain") for row in rows)
    assert all("Atlas" in row["original_answer"] and row["grounding"] for row in rows)
    loose = evaluate.evaluate_records(records, ["with_context"], embellishing)
    assert loose["with_context"]["all"]["refused"] == 0.0


def test_contrast_scoring_requires_complete_pairs_in_one_project():
    from ragdoll.dataset.histories import contrasts, histories
    from ragdoll.finetune.compare import compare

    rows = {r.id: r for r in contrasts(2, 46)}
    records = [
        rows["contrast-0.actor-a"],
        rows["contrast-1.actor-b"],  # missing partners
        rows["contrast-0.papers-a"],
        rows["contrast-0.papers-b"],
        rows["contrast-0.withdrawal-a"],
        rows["contrast-0.withdrawal-b"],
        next(histories(1, 31)),  # legacy, outside pair metrics
    ]
    outputs = iter(r.answer if r.answerable else r.answer + " Extra." for r in records)

    def chat(messages):
        answer = next(outputs)
        return Completion(answer, None, answer, messages[1]["content"], 10, 5, "stop")

    metrics = evaluate.evaluate_records(records, ["with_context"], chat)
    assert "paired_exact" in evaluate.format_table(metrics)
    groups = metrics["with_context"]
    assert groups["all"]["n"] == 7
    assert groups["all"]["answer_correct"] == 1
    assert groups["all"]["n_paired_exact"] == 2 and groups["all"]["paired_exact"] == 0.5
    assert groups["revisions"]["paired_exact"] == 0
    assert groups["sources"]["paired_exact"] == 1
    assert groups["users"]["n_paired_exact"] == 0 and groups["users"]["paired_exact"] is None
    run = {"metrics": metrics, "dataset": {"dataset_version": "test", "split": "test"}}
    paired = [r for r in compare(run, run) if r["metric"] == "paired_exact" and r["group"] == "all"]
    assert len(paired) == 1 and paired[0]["n"] == 2


def test_planned_prediction_flags_discarded_reference_evidence():
    from ragdoll.config import PlanningConfig, RetrievalConfig

    record = next(r for r in _world_records() if r.trace.pattern == "known")
    evidence = record.citations[0]
    replies = iter([json.dumps({"action": "answer", "discard": [evidence]}), DO_NOT_KNOW])

    def chat(messages):
        text = next(replies)
        return Completion(text, None, text, "", 10, 5, "stop")

    plan = evaluate.trace_planner(
        chat, RetrievalConfig(), PlanningConfig(max_rounds=3, guided=True)
    )
    predictions = []
    evaluate.evaluate_records(
        [record], ["planned"], chat, plan=plan, on_prediction=predictions.append
    )
    assert predictions[0]["discarded_items"] == predictions[0]["discarded_citations"] == [evidence]
    assert predictions[0]["score"]["context_recall"] < 1


def test_repeated_queries_are_a_subset_of_query_errors():
    from ragdoll.finetune.metrics import score_plan

    record = _world_records()[0]
    rounds = [
        {
            "plan": {"action": "query"},
            "queries": [],
            "errors": ["plan: ignored discard", "unlisted entity: e1", "lookup: already run"],
        }
    ]
    result = score_plan(record, rounds)
    assert result["repeated_queries"] == 1
    assert result["query_errors"] == 2 and not result["plan_valid"]
