from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ragdoll.config import ConfigError, TrainConfig, load_run_config
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.finetune import feedback
from ragdoll.finetune.sft import objective
from ragdoll.finetune.train import Example
from ragdoll.paths import REPO_ROOT
from ragdoll.records import iter_records


@pytest.fixture
def trace():
    return next(
        r
        for r in iter_records(REPO_ROOT / "datasets/agentic-1k-v3/train.jsonl")
        if r.trace and r.answerable and r.answer_keys and r.citations and not r.steps
    )


def test_step_rewards(trace):
    plan = '{"action":"answer"}'
    assert feedback.verdict(trace, "plan", plan, plan) == "pass"
    assert feedback.verdict(trace, "plan", plan, "bad") == "invalid_plan"
    query = '{"action":"query","queries":[{"op":"search","text":"river"}]}'
    assert feedback.verdict(trace, "plan", query, plan) == "wrong_action_or_query"
    assert feedback.verdict(trace, "citation", trace.answer, trace.answer) == "pass"
    assert feedback.verdict(trace, "citation", trace.answer, NOT_IN_CONTEXT) == "false_refusal"
    assert (
        feedback.verdict(trace, "citation", trace.answer, trace.answer + " [bad]")
        == "wrong_citations"
    )
    assert feedback.verdict(trace, "refusal", NOT_IN_CONTEXT, NOT_IN_CONTEXT) == "pass"
    assert feedback.verdict(trace, "refusal", NOT_IN_CONTEXT, "yes") == "missed_refusal"
    assert (
        feedback.verdict(trace, "refusal", NOT_IN_CONTEXT, NOT_IN_CONTEXT + " [bad]")
        == "wrong_citations"
    )


def test_settings_and_smoothing():
    assert TrainConfig(sft_run="s").feedback_per_group == 0
    for changes in (
        {"evaluate_before": False},
        {"eval_every": 0},
        {"feedback_per_group": -1},
        {"feedback_strength": 1.1},
        {"early_stopping_min_delta": 0.001},
    ):
        with pytest.raises(ConfigError, match="feedback"):
            TrainConfig(
                **({"sft_run": "s", "feedback_per_group": 1, "evaluate_before": True} | changes)
            )
    train = {"a": {"errors": 2, "n": 2}, "b": {"errors": 0, "n": 2}}
    weights = feedback.update_weights(train, {}, 1)
    assert weights == {"a": 1.5, "b": 1}
    assert feedback.update_weights(train, {}, 0) == {"a": 1, "b": 1}
    assert feedback.update_weights({"a": train["b"]}, weights, 1) == {"a": 1.25}
    assert not feedback.train_hops({"synth:guided/plan/3": {"errors": 1, "n": 2}})


def test_train_rotates_and_alone_controls_weights_and_depth(trace, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    trace = replace(trace, provenance=replace(trace.provenance, params={"hops": 3}))
    other = replace(trace, id="validation", group="validation", split="validation")
    loaded = []

    def load(path, split):
        loaded.append(split)
        return {"dataset_version": "v"}, {"train": [trace], "validation": [other]}[split]

    monkeypatch.setattr(feedback, "load_dataset", load)

    def rows(r):
        return [Example([i], [4, 5], f"{r.id}:{i}", "plan", "synth:guided") for i in range(4)]

    train, validation = rows(trace), rows(other)
    report = {"dataset_dir": "test", "dataset_version": "v"}
    loop = feedback.Feedback(report, train, validation, 11)
    assert loaded == ["train", "validation"]
    with pytest.raises(ValueError, match="changed"):
        feedback.Feedback(report | {"dataset_version": "other"}, train, validation, 11)
    with pytest.raises(ValueError, match="unknown"):
        feedback.Feedback(report, validation, train, 11)
    model = torch.nn.Linear(1, 1)
    plan = '{"action":"answer"}'
    tokenizer = SimpleNamespace(decode=lambda *a, **kw: plan)

    def greedy(model, tokenizer, device, row, limit):
        assert not model.training and not torch.is_grad_enabled()
        return (plan, row in validation) if correct_validation else (plan, row in train)

    monkeypatch.setattr(feedback, "greedy_reply", greedy)
    samples = []
    for draw in range(2):
        correct_validation = draw == 0
        result = loop.measure(
            model, tokenizer, "cpu", tmp_path, draw, per_group=2, strength=1, draw=draw
        )
        assert model.training and result["validation_errors"] == draw * 2
        assert {e.loss_scale for e in train} == {1.5 if not draw else 1.25}
        assert {e.loss_scale for e in validation} == {1}
        detail = json.loads((tmp_path / f"step-{draw:06}.json").read_text())
        samples.append([r["key"] for r in detail["predictions"]])
    assert samples[0][2:] == samples[1][2:] and set(samples[0][:2]).isdisjoint(samples[1][:2])
    override = (tmp_path / "synth-000000.txt").read_text().strip()
    cfg = load_run_config(REPO_ROOT / "configs/full-synth.toml", [override])
    assert cfg.synth.train_hops == (1, 2, 3, 4, 5, 3)
    assert not (tmp_path / "synth-000001.txt").exists()


@pytest.mark.parametrize("split", ["train", "validation"])
def test_reference_trace_replies_pass_even_when_replay_found_more_than_expected(split):
    for record in iter_records(REPO_ROOT / f"datasets/agentic-1k-v3/{split}.jsonl"):
        if not record.trace:
            continue
        for turn in record.trace.rounds:
            assert feedback.verdict(record, "plan", turn.text(), turn.text()) == "pass"
        kind = objective(record, "answer")
        assert feedback.verdict(record, kind, record.answer, record.answer) == "pass", record.id


def test_pinned_validation_splits_query_and_stop_across_training_seeds(trace, monkeypatch):
    for option in ({"feedback_validation_seed": 0}, {"feedback_keep_initial": True}):
        with pytest.raises(ConfigError, match="feedback_per_group"):
            TrainConfig(sft_run="s", **option)
    record = next(
        r
        for r in iter_records(REPO_ROOT / "datasets/agentic-1k-v3/validation.jsonl")
        if r.trace and len(r.trace.rounds) >= 3 and r.trace.rounds[-1].action == "answer"
    )
    monkeypatch.setattr(
        feedback,
        "load_dataset",
        lambda path, split: ({"dataset_version": "v"}, [trace if split == "train" else record]),
    )
    report = {"dataset_dir": "test", "dataset_version": "v"}
    train = [Example([i], [4, 5], f"{trace.id}:{i}", "plan", "a") for i in range(12)]
    val = [
        Example([i], [4, 5], f"{record.id}:{i}", "plan", "b")
        for i in range(len(record.trace.rounds))
    ]
    a, b = [feedback.Feedback(report, train, val, seed, validation_seed=0) for seed in (2, 3)]
    assert a.samples["train"] != b.samples["train"]
    assert a.samples["validation"] == b.samples["validation"]
    assert a.samples["validation"]["b/plan/answer"] == [val[-1]]
    assert len(a.samples["validation"]["b/plan/query"]) == len(val) - 1


def test_passage_stages_cover_initial_and_followup_without_changing_training(trace, monkeypatch):
    with pytest.raises(ConfigError, match="feedback_validation_seed"):
        TrainConfig(sft_run="s", feedback_passage_stages=True)
    record = next(
        r
        for r in iter_records(REPO_ROOT / "datasets/agentic-1k-v3/validation.jsonl")
        if r.id.startswith("mq.") and len(r.trace.rounds) >= 3 and r.citations
    )
    monkeypatch.setattr(
        feedback,
        "load_dataset",
        lambda path, split: ({"dataset_version": "v"}, [trace if split == "train" else record]),
    )
    report = {"dataset_dir": "test", "dataset_version": "v"}
    train = [Example([0], [1, 2], f"{trace.id}:0", "plan", "musique")]
    val = [
        Example([0], [1, 2], f"{record.id}:{i}", "plan", "musique")
        for i in range(len(record.trace.rounds))
    ]
    loop = feedback.Feedback(report, train, val, 11, validation_seed=23, passage_stages=True)
    assert loop.samples["train"] == {"musique/plan": train}
    prefix = f"musique/plan/query/supports-{len(record.citations)}"
    assert loop.samples["validation"][prefix + "/initial"] == val[:1]
    assert {e.key for e in loop.samples["validation"][prefix + "/followup"]} == {
        e.key for e in val[1:-1]
    }
