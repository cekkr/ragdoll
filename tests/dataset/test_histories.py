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


def test_contrast_projects_are_disjoint_reproducible_and_replayable():
    from collections import Counter

    from ragdoll.dataset.histories import contrasts

    config = load_run_config(REPO_ROOT / "configs/contrast-dataset.toml")
    records, sources, _ = collect(config.dataset, config.seed)
    assert sources[0]["kind"] == "history_contrasts"
    assert sources[0]["generator_version"] == "3"
    assert sources[0]["records"] == len(records) == 896
    assert validate_records(records, allowed_licences=("Apache-2.0",)).ok
    assert Counter(r.split for r in records) == {"train": 672, "validation": 84, "test": 140}
    assert len({(r.group, r.split) for r in records}) == 32
    assert list(contrasts(1, config.seed)) == list(contrasts(1, config.seed))
    pairs = {}
    for r in records:
        params = r.provenance.params
        key = (r.group, params["family"], params["pair"])
        pairs.setdefault(key, {})[params["side"]] = r
        replay = replay_record(r, config.retrieval, config.planning)
        assert replay.steps == [
            {
                "kind": "answer",
                "messages": build_messages(r.question, r.context),
                "target": r.answer,
            }
        ]
    assert len(pairs) == 32 * 14
    for sides in pairs.values():
        a, b = sides["a"], sides["b"]
        assert a.answer != b.answer
        assert a.prompt_messages() != b.prompt_messages()


def test_only_the_requested_evidence_changes_the_verdict():
    from ragdoll.context import NOT_IN_CONTEXT, serialize_context
    from ragdoll.dataset.histories import contrasts

    rows = {r.provenance.params["case"]: r for r in contrasts(1, 46)}
    for pair in ("ranks", "actor"):
        a, b = rows[pair + "-a"], rows[pair + "-b"]
        assert a.question == b.question and a.context.items == b.context.items
        assert a.citations == b.citations[::-1]
        assert a.answer.startswith("Disputed (preferred") and b.answer.startswith(
            "Disputed (preferred"
        )
        assert a.answer.split(").")[0] != b.answer.split(").")[0]
    assert rows["papers-a"].answer.startswith("Conflict.")
    assert rows["papers-b"].answer.startswith("Corroborated.")
    assert rows["majority-a"].answer.startswith("Conflict.")
    assert rows["majority-b"].answer.startswith("Disputed (preferred")
    assert rows["copies-a"].answer.startswith("Reported.")
    assert rows["copies-b"].answer.startswith("Corroborated.")
    assert rows["testimony-a"].answer.startswith("Unverified.")
    assert rows["testimony-b"].answer.startswith("Disputed (preferred")
    assert rows["pressure-a"].answer.startswith("Disputed (preferred")
    assert rows["pressure-b"].answer.startswith("Conflict.")
    assert "user-b" not in serialize_context(rows["scope-a"].context)
    assert "user-b" in serialize_context(rows["scope-b"].context)
    assert len(rows["scope-a"].citations) == 1
    assert len(rows["scope-b"].citations) == 3
    assert len(rows["timeline-a"].citations) == 1
    assert len(rows["timeline-b"].citations) == 2

    before, after = rows["receipt-a"], rows["receipt-b"]
    assert before.question.split("known on")[0] == after.question.split("known on")[0]
    assert after.citations[0] not in before.context.items
    assert before.citations[0] in after.context.items and before.citations != after.citations
    assert rows["effective-a"].citations == after.citations == rows["link-b"].citations
    assert rows["effective-b"].citations[0] not in after.context.items
    assert rows["link-a"].answer.startswith("Conflict.")
    assert rows["resolve-a"].answer.startswith("Conflict.")
    assert rows["resolve-b"].answer.startswith("Corroborated.")
    assert rows["withdrawal-a"].answerable
    assert rows["withdrawal-b"].answer == NOT_IN_CONTEXT
    assert len(rows["withdrawal-b"].context.items) == 2
