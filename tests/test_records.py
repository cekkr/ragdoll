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
    assert line["schema_version"] == 1 and line["context"]["items"] == [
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
        ({"answerable": False}, "answerable must be false exactly"),
        ({"citations": ()}, "answerable records need citations"),
        ({"citations": ("f-kaltra-hq",)}, "citations not in context"),
        ({"steps": ("x",)}, "steps only for procedures"),
        ({"schema_version": 2}, "unsupported schema_version"),
        (
            {"task_type": "unanswerable", "answerable": False, "citations": ()},
            "unanswerable answer must be",
        ),
    ],
)
def test_invalid_records(fact_record, changes, message):
    with pytest.raises(RecordError) as info:
        dataclasses.replace(fact_record, **changes)
    assert message in str(info.value)


def test_unanswerable_record(fact_record):
    record = dataclasses.replace(
        fact_record,
        task_type="unanswerable",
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
