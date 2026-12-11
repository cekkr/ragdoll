from __future__ import annotations

import dataclasses

import pytest

from ragdoll import paths
from ragdoll.config import DatasetConfig
from ragdoll.dataset.synthetic import generate_records
from ragdoll.dataset.validate import jaccard, near_duplicate_pairs, shingles, validate_records
from ragdoll.knowledge import load_kg
from ragdoll.records import RecordError

ALLOWED = ("Apache-2.0",)


@pytest.fixture(scope="module")
def records():
    kg = load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")
    config = DatasetConfig(kg_path=paths.REPO_ROOT / "x", allowed_licences=ALLOWED)
    return generate_records(kg, config, seed=6)


def codes(report):
    return {(i.severity, i.code) for i in report.issues}


def test_generated_dataset_is_clean(records):
    report = validate_records(records, allowed_licences=ALLOWED)
    assert report.ok and report.issues == []
    assert report.records == len(records)
    assert set(report.counts) == {"train", "validation", "test"}
    assert report.to_dict()["errors"] == 0


def _replace(records, record_id, **changes):
    return [dataclasses.replace(r, **changes) if r.id == record_id else r for r in records]


@pytest.mark.parametrize(
    ("record_id", "changes", "code"),
    [
        ("fact_qa.f-zorvex7-open", {"answer": "It opens at 42 kPa."}, "citation_missing"),
        (
            "fact_qa.f-zorvex7-open",
            {"answer": "42 kPa [f-zorvex7-open] [zz-not-in-context]."},
            "citation_outside",
        ),
        ("fact_qa.f-zorvex7-open", {"answer": "About 40 [f-zorvex7-open]."}, "answer_key_missing"),
        ("procedure.p-start-p2", {"steps": ("p-start-p2.s2", "p-start-p2.s1")}, "steps_mismatch"),
    ],
)
def test_record_errors(records, record_id, changes, code):
    report = validate_records(_replace(records, record_id, **changes), allowed_licences=ALLOWED)
    assert not report.ok
    assert codes(report) == {("error", code)}
    assert report.errors[0].record_id == record_id


def test_licence_error(records):
    report = validate_records(records, allowed_licences=["MIT"])
    assert {i.code for i in report.errors} == {"licence"}
    assert len(report.errors) == len(records)


def test_duplicate_id_and_group_leak(records):
    first = records[0]
    other_split = "test" if first.split != "test" else "train"
    leaked = [*records, dataclasses.replace(first, split=other_split)]
    report = validate_records(leaked, allowed_licences=ALLOWED)
    assert {("error", "duplicate_id"), ("error", "group_leak"), ("error", "exact_duplicate")} <= (
        codes(report)
    )


def test_exact_duplicate_within_split_is_a_warning(records):
    first = records[0]
    dup = dataclasses.replace(first, id=first.id + ".copy")
    report = validate_records([*records, dup], allowed_licences=ALLOWED)
    assert report.ok
    assert codes(report) == {("warning", "exact_duplicate_split")}


def test_near_duplicates_across_splits(records):
    base = next(r for r in records if r.split == "train" and r.task_type == "fact_qa")
    near = dataclasses.replace(
        base, id="near", group="near", split="test", question=base.question.rstrip("?") + " now?"
    )
    pairs = near_duplicate_pairs([base, near], threshold=0.8)
    assert [(a.id, b.id) for a, b, _ in pairs] == [(base.id, "near")]
    report = validate_records(
        [*records, near], allowed_licences=ALLOWED, near_duplicate_threshold=0.8
    )
    assert ("warning", "near_duplicate") in codes(report)
    assert validate_records([*records, near], allowed_licences=ALLOWED).ok
    # Same split: not reported.
    assert near_duplicate_pairs([base, dataclasses.replace(near, split="train")], 0.8) == []


def test_split_coverage_warning(records):
    subset = [r for r in records if not (r.split == "test" and r.task_type == "procedure")]
    report = validate_records(subset, allowed_licences=ALLOWED)
    assert report.ok
    assert [(i.code, i.record_id) for i in report.warnings] == [("split_coverage", "test")]


def test_shingles_and_jaccard():
    assert shingles("Ab  cdef") == shingles("ab cdef")
    assert shingles("abc") == frozenset({"abc"})
    assert jaccard(shingles("hello world"), shingles("hello world")) == 1.0
    assert jaccard(frozenset(), frozenset()) == 1.0


# -- query traces ---------------------------------------------------------------


def _world_trace():
    from ragdoll.config import WorldsConfig
    from ragdoll.dataset.worlds import generate_worlds_records

    records = generate_worlds_records(WorldsConfig(count=1, patterns=("chain",)), seed=5)
    return next(r for r in records if len(r.trace.rounds) >= 3)


def _with_rounds(record, rounds):
    from ragdoll.records import Trace

    trace = Trace(pattern=record.trace.pattern, graph=record.trace.graph, rounds=tuple(rounds))
    return dataclasses.replace(record, trace=trace)


def _codes(record):
    report = validate_records([record], allowed_licences=["Apache-2.0"])
    return {i.code for i in report.issues}


def test_world_trace_is_clean():
    assert _codes(_world_trace()) == set()


def test_trace_unlisted_and_repeat():
    from ragdoll.records import TraceRound

    record = _world_trace()
    rounds = list(record.trace.rounds)
    # Skip the first hop: the second entity is not listed yet.
    assert "trace_unlisted" in _codes(_with_rounds(record, rounds[1:]))
    assert "trace_repeat" in _codes(_with_rounds(record, [rounds[0], rounds[0], *rounds[1:]]))
    wrong = TraceRound(rounds[0].reply, ("f-does-not-exist",))
    with pytest.raises(RecordError, match="not in the graph"):
        _with_rounds(record, [wrong, *rounds[1:]])


def test_trace_expect_and_stops():
    from ragdoll.records import TraceRound

    record = _world_trace()
    rounds = list(record.trace.rounds)
    second = rounds[1].expect[0]
    misplaced = TraceRound(rounds[0].reply, (second,))
    assert "trace_expect" in _codes(_with_rounds(record, [misplaced, *rounds[1:]]))
    get_known = TraceRound(
        {"action": "query", "queries": [{"op": "get", "ids": [record.context.items[0]]}]}
    )
    assert "trace_stops" in _codes(_with_rounds(record, [get_known, *rounds]))


def test_procedure_trace_steps_must_be_a_run():
    from ragdoll.config import WorldsConfig
    from ragdoll.dataset.worlds import generate_worlds_records

    records = generate_worlds_records(WorldsConfig(count=2, patterns=("procedure",)), seed=5)
    record = records[0]
    assert _codes(record) == set()
    first, check, taken, last = record.steps
    proc = record.trace.graph.node(record.citations[0])
    other = next(t.to for t in proc.steps[1].next if t.to != taken)
    both = dataclasses.replace(record, steps=(first, check, taken, other, last))
    assert "steps_mismatch" in _codes(both)
    everything = dataclasses.replace(record, steps=tuple(s.id for s in proc.steps))
    assert "steps_mismatch" not in _codes(everything)  # the whole list stays allowed
