from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.finetune import selection
from ragdoll.finetune.train import Example
from ragdoll.paths import REPO_ROOT
from ragdoll.records import read_records


def examples():
    trace = next(
        r
        for r in read_records(REPO_ROOT / "datasets" / "agentic-1k-v3" / "validation.jsonl")
        if r.trace and r.answerable and r.answer_keys
    )
    return trace, [
        Example([1, 2], [3, 4], f"{trace.id}:{i}", kind)
        for i, kind in enumerate(selection.OBJECTIVES)
    ]


def test_validation_needs_matching_split_version_and_complete_pairs(monkeypatch):
    record, rows = examples()
    report = {"validation_pairs": True, "dataset_dir": "x", "dataset_version": "v"}

    def load(path, split):
        assert split == "validation"
        return {"dataset_version": "v"}, [record, replace(record, id="other")]

    monkeypatch.setattr(selection, "load_dataset", load)
    assert selection.validation_records(report, rows)[record.id] == record
    with pytest.raises(ValueError, match="changed"):
        selection.validation_records(report | {"dataset_version": "old"}, rows)
    with pytest.raises(ValueError, match="full paired"):
        selection.validation_records(report, rows[:-1])
    rows[1].key = "other:0"
    with pytest.raises(ValueError, match="incomplete"):
        selection.validation_records(report, rows)
    rows[1].key = "unknown:0"
    with pytest.raises(ValueError, match="unknown"):
        selection.validation_records(report, rows)


@pytest.mark.parametrize("correct", [True, False])
def test_greedy_decisions_score_both_directions_without_target_tokens(correct):
    torch = pytest.importorskip("torch")
    record, rows = examples()
    answers = [record.answer, NOT_IN_CONTEXT]
    it = iter(answers if correct else answers[::-1])

    class Model(torch.nn.Module):
        def generate(self, input_ids, **kwargs):
            assert (
                input_ids.tolist() == [[1, 2]] and not self.training and not torch.is_grad_enabled()
            )
            assert kwargs["do_sample"] is False and kwargs["eos_token_id"] == 4
            return torch.tensor([[1, 2, 7]])

    def decode(ids, skip_special_tokens):
        assert skip_special_tokens
        if ids == [3]:  # the refusal's reference, for the debug log only
            return NOT_IN_CONTEXT
        assert ids.tolist() == [7]
        return next(it)

    model = Model()
    logged = []
    stats = selection.decisions(
        model, SimpleNamespace(decode=decode), "cpu", rows, {record.id: record}, logged
    )
    assert [d.answer for d in logged] == (answers if correct else answers[::-1])
    assert [d.reference for d in logged] == answers
    assert [d.correct for d in logged] == [correct, correct]
    assert model.training
    assert stats["gold"] == stats["negatives"] == 1
    assert (
        stats["false_refusals"]
        == stats["missed_refusals"]
        == stats["gold_errors"]
        == int(not correct)
    )


def test_large_code_and_evidence_gains_cannot_hide_regressions():
    stats = {"gold_errors": 2, "false_refusals": 1, "missed_refusals": 1}
    losses = dict.fromkeys(selection.OBJECTIVES, 0.1)
    baseline = {"initial_decisions": stats, "initial_objective_losses": losses}
    improved = losses | {"code": 0.0, "evidence": 0.0}
    default = selection.selection_key(baseline, stats, losses)
    assert selection.selection_key(baseline, stats, improved) < default
    for name in selection.PROTECTED:
        assert selection.selection_key(baseline, stats, improved | {name: 0.13}) > default
    for name, count in stats.items():
        regressed = dict.fromkeys(stats, 0) | {name: count + 1}
        assert selection.selection_key(baseline, regressed, improved) > default
