from __future__ import annotations

import dataclasses
import json

import pytest

from ragdoll import paths
from ragdoll.context import NOT_IN_CONTEXT, RAG_SYSTEM_PROMPT, ContextBundle
from ragdoll.knowledge import load_kg
from ragdoll.records import (
    Provenance,
    Record,
    RecordError,
    read_records,
    split_path,
    write_records,
)

PROV = Provenance(
    generator="tests", generator_version="1", source="kg:toy", licence="Apache-2.0", params={"k": 1}
)


@pytest.fixture(scope="module")
def kg():
    return load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")


@pytest.fixture
def fact_record(kg) -> Record:
    return Record(
        id="r-1",
        task_type="fact_qa",
        split="train",
        group="f-zorvex7-open",
        question="What is the opening pressure of the Zorvex-7 relief valve?",
        answer="The opening pressure of the Zorvex-7 relief valve is 42 kPa [f-zorvex7-open].",
        answerable=True,
        context=ContextBundle.from_graph(kg, ["f-p2-flow", "f-zorvex7-open"]),
        provenance=PROV,
        citations=("f-zorvex7-open",),
        answer_keys=("42 kPa",),
    )


def test_round_trip_jsonl(tmp_path, fact_record, kg):
    procedure = Record(
        id="r-2",
        task_type="procedure",
        split="test",
        group="p-start-p2",
        question="How do I start Pump P2?",
        answer="1. Check [p-start-p2.s1] ...",
        answerable=True,
        context=ContextBundle.from_graph(kg, ["p-start-p2"]),
        provenance=PROV,
        citations=("p-start-p2",),
        steps=("p-start-p2.s1", "p-start-p2.s2"),
    )
    path = tmp_path / "train.jsonl"
    assert write_records(path, [fact_record, procedure]) == 2
    assert read_records(path) == [fact_record, procedure]
    line = json.loads(path.read_text().splitlines()[0])
    assert line["schema_version"] == 2 and line["context"]["items"] == [
        "f-p2-flow",
        "f-zorvex7-open",
    ]


def test_messages(fact_record):
    messages = fact_record.training_messages()
    assert messages[0]["content"] == RAG_SYSTEM_PROMPT
    assert (
        "[f-zorvex7-open] Zorvex-7 relief valve | opening pressure | 42 kPa"
        in messages[1]["content"]
    )
    assert messages[2] == {"role": "assistant", "content": fact_record.answer}
    closed = fact_record.prompt_messages(with_context=False)
    assert closed[1]["content"] == f"Question: {fact_record.question}"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": "bad id"}, "invalid id"),
        ({"task_type": "chat"}, "task_type must be one of"),
        ({"split": "dev"}, "split must be one of"),
        ({"question": " "}, "question must be non-empty"),
        ({"answerable": False}, "fact_qa records are answerable"),
        ({"citations": ()}, "answerable records need citations"),
        ({"citations": ("f-kaltra-hq",)}, "citations not in context"),
        ({"steps": ("x",)}, "steps only for procedure records and traces"),
        ({"schema_version": 3}, "unsupported schema_version"),
        (
            {"task_type": "unanswerable", "answerable": False, "citations": ()},
            "unanswerable answer must be",
        ),
        (
            {"task_type": "not_in_graph", "answerable": False, "citations": ()},
            "not_in_graph answer must be",
        ),
        (
            {"task_type": "not_in_graph", "answerable": False},
            "not_in_graph records cite nothing",
        ),
    ],
)
def test_invalid_records(fact_record, changes, message):
    with pytest.raises(RecordError) as info:
        dataclasses.replace(fact_record, **changes)
    assert message in str(info.value)


@pytest.mark.parametrize("task_type", ["unanswerable", "not_in_graph"])
def test_refusal_records(fact_record, task_type):
    record = dataclasses.replace(
        fact_record,
        task_type=task_type,
        answerable=False,
        citations=(),
        answer_keys=(),
        answer=NOT_IN_CONTEXT,
    )
    assert Record.from_dict(record.to_dict()) == record


def test_provenance_validation():
    with pytest.raises(RecordError, match="licence"):
        dataclasses.replace(PROV, licence="")
    with pytest.raises(RecordError, match="JSON values"):
        dataclasses.replace(PROV, params={"x": object()})


def test_read_errors_name_file_and_line(tmp_path, fact_record):
    path = tmp_path / "x.jsonl"
    good = json.dumps(fact_record.to_dict())
    bad = dict(fact_record.to_dict(), extra=1)
    path.write_text(f"{good}\n\n{json.dumps(bad)}\n")
    with pytest.raises(RecordError, match=r"x\.jsonl:3: unknown record key\(s\): extra"):
        read_records(path)
    path.write_text("{not json\n")
    with pytest.raises(RecordError, match=r"x\.jsonl:1:"):
        read_records(path)
    broken = dict(fact_record.to_dict())
    broken["context"]["items"] = ["nope"]
    path.write_text(json.dumps(broken) + "\n")
    with pytest.raises(RecordError, match="invalid context"):
        read_records(path)


def test_split_path(tmp_path):
    assert split_path(tmp_path, "validation") == tmp_path / "validation.jsonl"
    with pytest.raises(RecordError):
        split_path(tmp_path, "dev")


# -- query traces, schema 2 ---------------------------------------------------


def trace_record(kg, **changes) -> Record:
    from ragdoll.records import Trace, TraceRound

    graph = kg.subgraph(["f-p2-flow", "f-zorvex7-open"])
    rounds = changes.pop(
        "rounds",
        (
            TraceRound({"action": "query", "queries": [{"op": "about", "entity": "e-p2"}]}),
            TraceRound({"action": "answer"}),
        ),
    )
    fields = {
        "id": "t-1",
        "task_type": "query_trace",
        "split": "train",
        "group": "g",
        "question": "What is the flow of P2?",
        "answer": "It is [f-p2-flow].",
        "answerable": True,
        "context": ContextBundle.from_graph(graph, []),
        "provenance": PROV,
        "citations": ("f-p2-flow",),
        "trace": Trace(pattern="chain", graph=graph, rounds=tuple(rounds)),
    }
    fields.update(changes)
    return Record(**fields)


def test_trace_record_round_trip(tmp_path, kg):
    record = trace_record(kg)
    path = tmp_path / "t.jsonl"
    write_records(path, [record])
    (back,) = read_records(path)
    assert back == record and back.trace.rounds[0].text().startswith('{"action": "query"')
    gold = back.gold_context()
    assert gold.items == ()  # no expected ids: the first context only


def test_gold_context_adds_expected_items(kg):
    from ragdoll.records import TraceRound

    rounds = (
        TraceRound(
            {"action": "query", "queries": [{"op": "get", "ids": ["f-p2-flow"]}]}, ("f-p2-flow",)
        ),
        TraceRound({"action": "answer"}),
    )
    record = trace_record(kg, rounds=rounds)
    assert record.gold_context().items == ("f-p2-flow",)
    assert "[f-p2-flow]" in record.prompt_messages()[1]["content"]


@pytest.mark.parametrize(
    ("rounds", "message"),
    [
        ([{"action": "answer"}, {"action": "answer"}], "only the last round may answer"),
        ([{"action": "query", "queries": [{"op": "neighbors", "node": "e-p2"}]}], "op must be"),
        ([{"action": "query", "queries": [{"op": "about", "entity": "bad id"}]}], "node id"),
        ([{"action": "query", "queries": [{"op": "about", "entity": "e-p2"}], "x": 1}], "unknown"),
        ([], "at least one round"),
    ],
)
def test_invalid_traces(kg, rounds, message):
    from ragdoll.records import TraceRound

    with pytest.raises(RecordError, match=message):
        trace_record(kg, rounds=tuple(TraceRound(r) for r in rounds))


def test_trace_rules(kg):
    with pytest.raises(RecordError, match="a trace is required"):
        trace_record(kg, task_type="multi_hop")
    with pytest.raises(RecordError, match="must start with"):
        trace_record(kg, answerable=False, citations=())
    refusal = trace_record(kg, answerable=False, answer=f"{NOT_IN_CONTEXT} Found [f-p2-flow].")
    assert not refusal.answerable and refusal.citations == ("f-p2-flow",)
    with pytest.raises(RecordError, match="not in the trace graph"):
        trace_record(kg, citations=("f-p2-head",))


def test_schema_1_records_are_read(fact_record):
    data = fact_record.to_dict()
    data["schema_version"] = 1
    del data["provenance"]["lineage"]
    assert Record.from_dict(data).schema_version == 2


def test_lineage_entries_need_op_patch_author(fact_record):
    data = fact_record.to_dict()
    data["provenance"]["lineage"] = [{"op": "edit", "patch": "p1"}]
    with pytest.raises(RecordError, match="lineage"):
        Record.from_dict(data)
    data["provenance"]["lineage"] = [{"op": "edit", "patch": "p1", "author": "agent:x"}]
    assert Record.from_dict(data).provenance.lineage[0]["author"] == "agent:x"


def test_conflicting_needs_two_citations(fact_record):
    with pytest.raises(RecordError, match="both sides"):
        dataclasses.replace(fact_record, task_type="conflicting")


def test_legacy_traces_reject_guided_fields_and_unknown_formats(kg):
    data = trace_record(kg).to_dict()
    data["trace"]["rounds"][0]["reply"]["note"] = "Find the flow."
    with pytest.raises(RecordError, match="unknown"):
        Record.from_dict(data)
    for version in (True, 3):
        data["trace"]["planning_format"] = version
        with pytest.raises(RecordError, match="unsupported planning_format"):
            Record.from_dict(data)
