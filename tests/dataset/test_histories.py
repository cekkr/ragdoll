from __future__ import annotations

from ragdoll.config import load_run_config
from ragdoll.context import build_messages
from ragdoll.dataset.build import collect
from ragdoll.dataset.validate import validate_records
from ragdoll.finetune.metrics import WITH_CONTEXT, score_answer
from ragdoll.finetune.traces import replay_record
from ragdoll.paths import REPO_ROOT


def test_history_split_replay_and_strict_scoring():
    config = load_run_config(REPO_ROOT / "configs/history-dataset.toml")
    records, sources, _ = collect(config.dataset, config.seed)
    assert sources[0]["records"] == len(records) == 480
    assert validate_records(records, allowed_licences=("Apache-2.0",)).ok
    assert {r.split for r in records} == {"train", "validation", "test"}
    assert len({(r.group, r.split) for r in records}) == 32
    for r in records:
        replay = replay_record(r, config.retrieval, config.planning)
        assert replay.steps == [
            {
                "kind": "answer",
                "messages": build_messages(r.question, r.context),
                "target": r.answer,
            }
        ]
        assert score_answer(r, r.answer, mode=WITH_CONTEXT).refusal_correct
        if r.answerable:
            assert score_answer(r, r.answer, mode=WITH_CONTEXT).answer_correct
            assert not score_answer(r, r.answer + " False.", mode=WITH_CONTEXT).answer_correct
        if r.provenance.params["case"] == "papers":
            assert r.answer.startswith("Conflict.")
        if r.provenance.params["case"] == "ranked":
            assert r.answer.startswith("Disputed (preferred") and "high" in r.answer
