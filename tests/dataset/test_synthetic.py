from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

from ragdoll import paths
from ragdoll.config import DatasetConfig
from ragdoll.context import NOT_IN_CONTEXT, serialize_context
from ragdoll.dataset.synthetic import (
    assign_split,
    generate_records,
    kg_source_id,
    procedure_answer,
)
from ragdoll.knowledge import Chunk, load_kg

CONFIG = DatasetConfig(kg_path=paths.REPO_ROOT / "x", allowed_licences=("Apache-2.0",))


@pytest.fixture(scope="module")
def kg():
    return load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")


@pytest.fixture(scope="module")
def records(kg):
    return generate_records(kg, CONFIG, seed=6)


def by_id(records):
    return {r.id: r for r in records}


def test_counts_and_determinism(kg, records):
    assert Counter(r.task_type for r in records) == {
        "fact_qa": 22,
        "unanswerable": 22,
        "multi_hop": 13,
        "procedure": 3,
        "not_in_graph": 4,
    }
    assert generate_records(kg, CONFIG, seed=6) == records
    assert [r.split for r in generate_records(kg, CONFIG, seed=7)] != [r.split for r in records]


def test_fact_qa_record(records):
    r = by_id(records)["fact_qa.f-zorvex7-open"]
    assert r.question == "What is the opening pressure of Zorvex-7 relief valve?"
    assert r.answer == "The opening pressure of Zorvex-7 relief valve is 42 kPa [f-zorvex7-open]."
    assert r.citations == ("f-zorvex7-open",) and r.answer_keys == ("42 kPa",)
    assert "f-zorvex7-open" in r.context.items and len(r.context.items) == 1 + CONFIG.distractors
    assert r.provenance.source.startswith("kg:toy-brennmoor@1#")
    assert r.provenance.licence == "Apache-2.0"
    obj = by_id(records)["fact_qa.f-zorvex7-maker"]
    assert obj.answer_keys == ("Kaltra Fluidics",)


def test_multi_hop_record(records):
    r = by_id(records)["multi_hop.f-zorvex7-maker.f-kaltra-founded"]
    assert r.question == "What is the founding year of the manufacturer of Zorvex-7 relief valve?"
    assert r.citations == ("f-zorvex7-maker", "f-kaltra-founded")
    assert r.answer_keys == ("1987",)


def test_unanswerable_shares_group_and_withholds_answer(records):
    table = by_id(records)
    for r in records:
        if r.task_type != "unanswerable":
            continue
        twin = table[r.id.replace("unanswerable.", "fact_qa.", 1)]
        assert (r.group, r.split, r.question) == (twin.group, twin.split, twin.question)
        assert r.answer == NOT_IN_CONTEXT and not r.answerable
        assert twin.citations[0] not in r.context.items
        # The withheld answer is not stated anywhere in the context.
        assert twin.answer_keys[0].lower() not in serialize_context(r.context).lower()


def test_not_in_graph_records(records, kg):
    table = by_id(records)
    direct = table["not_in_graph.e-kaltra.no-support-hours"]
    assert direct.question == "What is the support hours of Kaltra Fluidics?"
    assert direct.answer == NOT_IN_CONTEXT and not direct.answerable and not direct.citations
    # The context holds what retrieval would find: the company's other facts.
    assert {"f-kaltra-hq", "f-kaltra-founded"} <= set(direct.context.items)
    assert direct.provenance.params["absent"] == {
        "entity": "e-kaltra",
        "predicate": "support hours",
    }
    hop = table["not_in_graph.f-zorvex7-maker.no-support-hours"]
    assert hop.question == (
        "What is the support hours of the manufacturer of Zorvex-7 relief valve?"
    )
    assert "f-zorvex7-maker" in hop.context.items
    for r in records:
        if r.task_type != "not_in_graph":
            continue
        absent = r.provenance.params["absent"]
        # No node of the graph states the asked fact.
        assert not any(
            f.subject == absent["entity"] and f.predicate == absent["predicate"] for f in kg.facts
        )
        # Other entities of the same type have the predicate (a plausible question).
        entity_type = kg.entity(absent["entity"]).type
        assert any(
            f.predicate == absent["predicate"] and kg.entity(f.subject).type == entity_type
            for f in kg.facts
        )


def test_not_in_graph_skips_predicates_free_text_mentions(kg):
    chunk = Chunk(
        id="c-kaltra-hours",
        source=kg.chunks[0].source,
        text="Kaltra Fluidics support hours are 9 to 5.",
    )
    with_chunk = dataclasses.replace(kg, chunks=(*kg.chunks, chunk))
    config = dataclasses.replace(CONFIG, task_types=("not_in_graph",))
    groups = {r.group for r in generate_records(with_chunk, config, seed=6)}
    assert groups == {"e-ostrel.no-headquarters-city", "f-seal-supplier.no-headquarters-city"}


def test_distractors_never_answer(records, kg):
    for r in records:
        if r.task_type not in ("fact_qa", "multi_hop"):
            continue
        needed = {(kg.node(c).subject, kg.node(c).predicate) for c in r.citations}
        for item in r.context.items:
            node = kg.node(item)
            if item not in r.citations and hasattr(node, "predicate"):
                assert (node.subject, node.predicate) not in needed


def test_procedure_answer(kg):
    text = procedure_answer(kg.node("p-replace-seal"))
    lines = text.splitlines()
    assert lines[0] == "To replace the seal of the Zorvex-7 relief valve [p-replace-seal]:"
    assert lines[1] == "Before you start: Pump P2 is stopped; A K-40 seal kit is available."
    assert lines[3] == (
        "2. Read the PS-4 pressure sensor. [p-replace-seal.s2] Then: if the pressure is above "
        "5 kPa, go to step 3; if the pressure is 5 kPa or below, go to step 4."
    )
    assert lines[-1].startswith("7. Reopen") and len(lines) == 9


def test_assign_split_is_stable_and_proportional():
    assert assign_split("g", 0, 0.1, 0.2) == assign_split("g", 0, 0.1, 0.2)
    splits = Counter(assign_split(f"g{i}", 0, 0.1, 0.2) for i in range(5000))
    assert abs(splits["test"] / 5000 - 0.2) < 0.03
    assert abs(splits["validation"] / 5000 - 0.1) < 0.03
    assert assign_split("g", 0, 0.0, 0.0) == "train"


def test_task_type_selection_and_source_id(kg):
    config = DatasetConfig(
        kg_path=paths.REPO_ROOT / "x",
        allowed_licences=("Apache-2.0",),
        task_types=("procedure",),
        distractors=0,
    )
    records = generate_records(kg, config, seed=0)
    assert {r.task_type for r in records} == {"procedure"}
    assert all(r.context.items == (r.group,) for r in records)
    assert kg_source_id(kg) == f"kg:toy-brennmoor@1#{kg.content_hash()[:12]}"


def test_assign_split_restricted_to_allowed_splits():
    groups = [f"g{i}" for i in range(400)]
    full = [assign_split(g, 3, 0.15, 0.25) for g in groups]
    assert full == [assign_split(g, 3, 0.15, 0.25, ("train", "validation", "test")) for g in groups]
    assert {assign_split(g, 3, 0.15, 0.25, ("test",)) for g in groups} == {"test"}
    no_test = [assign_split(g, 3, 0.15, 0.25, ("train", "validation")) for g in groups]
    assert set(no_test) == {"train", "validation"}
    assert 0.1 < no_test.count("validation") / len(groups) < 0.3  # 0.15 / 0.75 = 0.2
