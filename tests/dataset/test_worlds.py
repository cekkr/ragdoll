from __future__ import annotations

import re
from collections import Counter

import pytest

from ragdoll.config import PlanningConfig, RetrievalConfig, WorldsConfig
from ragdoll.context import NOT_IN_CONTEXT, extract_citations
from ragdoll.dataset.validate import validate_records
from ragdoll.dataset.worlds import build_world, generate_worlds_records
from ragdoll.finetune.metrics import score_answer
from ragdoll.finetune.traces import replay_record
from ragdoll.records import Record

CONFIG = WorldsConfig(count=6, questions=2)


@pytest.fixture(scope="module")
def records() -> list[Record]:
    return generate_worlds_records(CONFIG, seed=3)


def test_deterministic(records):
    again = generate_worlds_records(CONFIG, seed=3)
    assert [r.to_dict() for r in again] == [r.to_dict() for r in records]
    assert generate_worlds_records(CONFIG, seed=4)[0].to_dict() != records[0].to_dict()


def test_world_respects_max_facts_and_has_conflicts():
    config = WorldsConfig(count=1, entities=40, max_facts=4, conflicts=0.5)
    world = build_world(0, config, seed=1)
    per_subject = Counter(f.subject for f in world.kg.facts)
    assert max(per_subject.values()) <= 4
    assert world.conflicts
    for subject, predicate in world.conflicts:
        values = {
            f.value for f in world.kg.facts if (f.subject, f.predicate) == (subject, predicate)
        }
        assert len(values) == 2


def test_every_pattern_is_generated_and_valid(records):
    patterns = Counter(r.trace.pattern for r in records if r.trace is not None)
    assert set(patterns) == set(CONFIG.patterns)
    assert Counter(r.task_type for r in records)["conflicting"] == patterns["conflict"]
    report = validate_records(records, allowed_licences=["Apache-2.0"])
    assert report.ok and not report.issues, report.to_dict()["issues"][:3]
    assert len({r.group for r in records}) == CONFIG.count


def test_pattern_shapes(records):
    for record in records:
        if record.trace is None:
            continue
        actions = [r.action for r in record.trace.rounds]
        pattern = record.trace.pattern
        if pattern == "known":
            assert actions == ["answer"]
            assert set(record.citations) <= set(record.context.items)
        elif pattern == "compare":
            assert actions == ["query", "answer"] and len(record.trace.rounds[0].queries) == 2
        else:
            assert actions[-1] == "answer" and set(actions[:-1]) == {"query"}
            assert not set(record.citations) <= set(record.context.items) or not record.citations
        if pattern == "missing":
            assert not record.answerable and record.answer.startswith(NOT_IN_CONTEXT)
        if pattern == "conflict":
            assert "disagree" in record.answer and len(record.answer_keys) == 2
        if pattern == "inverse":
            first = record.trace.rounds[0].queries[0]
            assert first["op"] == "about" and first["relation"] == "object"
            assert first["entity"] in {e.id for e in record.context.graph.entities}
        if pattern == "lookup":
            first = record.trace.rounds[0].queries[0]
            assert first["op"] == "search"
            assert set(first["text"].split()) <= set(re.findall(r"[^\W_]+", record.question))
            # The named entity is not listed yet: only the search can find it.
            subject = record.trace.graph.node(record.citations[0]).subject
            assert subject not in {e.id for e in record.context.graph.entities}


def test_lookup_search_words_are_unique_to_the_entity(records):
    for record in records:
        if record.trace is None or record.trace.pattern != "lookup":
            continue
        words = record.trace.rounds[0].queries[0]["text"].lower().split()
        graph = record.trace.graph
        subject = graph.node(record.citations[0]).subject
        for entity in graph.entities:
            named = set(entity.name.lower().replace("-", " ").split())
            assert (entity.id == subject) == bool(named & set(words)), (record.id, entity)


def test_inverse_answers_are_unique(records):
    for record in records:
        if record.trace is None or record.trace.pattern != "inverse":
            continue
        link = record.trace.graph.node(record.citations[0])
        world = build_world(int(record.id.split(".")[1][1:]), CONFIG, seed=3)
        same = [
            f for f in world.kg.facts if f.object == link.object and f.predicate == link.predicate
        ]
        assert same == [link]


def test_every_trace_replays_through_the_engine_planner(records):
    for record in records:
        replay = replay_record(record, RetrievalConfig(), PlanningConfig())
        assert replay.ok, (record.id, replay.problems)
        plans = [s for s in replay.steps if s["kind"] == "plan"]
        rounds = record.trace.rounds if record.trace is not None else ()
        assert [s["target"] for s in plans] == [r.text() for r in rounds]
        assert replay.steps[-1]["kind"] == "answer"


def test_distractors_include_value_facts(records):
    # A value fact has no object; that must not exclude every value fact from the pool.
    distractors = 0
    for record in records:
        if record.trace is None or record.trace.pattern != "lookup":
            continue
        graph = record.context.graph
        distractors += sum(1 for i in record.context.items if graph.node(i).value is not None)
    assert distractors > 0


def test_evidence_cases_replay_the_same_question_with_different_evidence():
    settings = WorldsConfig(count=12, start_index=10000, patterns=("evidence",), questions=2)
    records = generate_worlds_records(settings, seed=11)
    assert len(records) == settings.count * settings.questions * 3
    assert validate_records(records, allowed_licences=["Apache-2.0"]).ok
    directions = set()
    exhausted = set()
    for ready, query, missing in zip(records[::3], records[1::3], records[2::3], strict=True):
        assert ready.question == query.question == missing.question
        assert ready.group == query.group == missing.group
        assert ready.trace.pattern == "evidence_ready"
        assert query.trace.pattern == "evidence_query"
        assert missing.trace.pattern == "evidence_missing"
        link, value_id = query.citations
        value = query.trace.graph.node(value_id)
        assert {link, value_id} <= set(ready.context.items)
        assert value_id not in query.context.items
        assert query.context.items == missing.context.items
        assert set(query.trace.item_ids()) - set(missing.trace.item_ids()) == {value_id}
        assert not missing.answerable and missing.answer.startswith(NOT_IN_CONTEXT)
        assert extract_citations(missing.answer) == [link]
        assert set(extract_citations(query.answer)) == {link, value_id}
        assert any(
            f.predicate == value.predicate and f.subject != value.subject and f.value != value.value
            for f in query.context.graph.facts
        )
        assert [r.action for r in ready.trace.rounds] == ["answer"]
        assert query.trace.rounds[0].action == missing.trace.rounds[0].action == "query"
        assert query.trace.rounds[0].reply == missing.trace.rounds[0].reply
        for case in (ready, query, missing):
            replay = replay_record(case, RetrievalConfig(), PlanningConfig())
            assert replay.ok, (case.id, replay.problems)
        if len(query.trace.rounds) == 3:
            directions.add(query.trace.rounds[0].queries[0].get("relation", "subject"))
        exhausted.add(missing.trace.rounds[-1].action)
    assert directions == {"subject", "object"}
    assert exhausted == {"query", "answer"}


def test_procedure_traces_give_the_run_the_reading_selects(records):
    runs = set()
    for record in records:
        if record.trace is None or record.trace.pattern != "procedure":
            continue
        proc = record.trace.graph.node(record.citations[0])
        assert proc.is_run(record.steps) and record.steps != tuple(s.id for s in proc.steps)
        check = proc.steps[1]
        reading = int(re.search(r"reads (\d+)", record.question).group(1))
        threshold = int(re.search(r"(\d+)", check.next[0].when).group(1))
        taken = record.steps[2]
        assert taken == check.next[0 if reading > threshold else 1].to
        runs.add(taken == check.next[0].to)
        query = record.trace.rounds[0].queries[0]
        assert query == {"op": "about", "entity": proc.subject}
    assert runs == {True, False}  # both branches occur


def test_procedures_fit_under_max_facts():
    world = build_world(0, WorldsConfig(count=1, entities=40, procedures=1.0), seed=1)
    assert world.kg.procedures
    items = Counter(f.subject for f in world.kg.facts)
    items.update(p.subject for p in world.kg.procedures)
    assert max(items.values()) <= 5


def test_profile_questions_give_what_is_recorded_and_name_the_gap():
    settings = WorldsConfig(
        count=30, start_index=30000, entities=32, patterns=("profile",), questions=3,
        matched_distractors=True, distractors=4,
    )  # fmt: skip
    records = generate_worlds_records(settings, seed=11)
    assert validate_records(records, allowed_licences=["Apache-2.0"]).ok
    gaps = [r for r in records if "No fact gives the" in r.answer]
    assert 0 < len(records) - len(gaps) < len(gaps)  # both cases, so a gap is not assumed
    for record in records:
        assert record.answerable and len(record.answer_keys) == 2
        assert replay_record(record, RetrievalConfig(), PlanningConfig()).ok
        assert score_answer(record, record.answer, mode="with_context").answer_correct
    for record in gaps:
        key = next(k for k in record.answer_keys if k.startswith("no fact gives the "))
        predicate = key.removeprefix("no fact gives the ")
        entity = record.trace.graph.node(record.citations[-1]).subject
        assert not any(
            f.subject == entity and f.predicate == predicate for f in record.trace.graph.facts
        )
        invented = record.answer.replace("No fact gives the", "Here is the")
        assert not score_answer(record, invented, mode="with_context").answer_correct
    assert {len(r.trace.rounds) for r in records} == {2, 3}  # named, and one hop away
