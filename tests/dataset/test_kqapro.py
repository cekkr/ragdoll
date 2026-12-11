from __future__ import annotations

import shutil

import pytest

from ragdoll import paths
from ragdoll.config import (
    DatasetConfig,
    ImportConfig,
    PlanningConfig,
    RetrievalConfig,
)
from ragdoll.dataset.build import collect
from ragdoll.dataset.importers import ImportFailed, import_records
from ragdoll.dataset.kqapro import MAX_ITEMS
from ragdoll.dataset.validate import validate_records
from ragdoll.finetune.traces import replay_record
from ragdoll.graph_query import About, reference_ids

SAMPLE = paths.REPO_ROOT / "tests" / "data" / "kqapro-sample"


@pytest.fixture(scope="module")
def imported():
    return import_records(ImportConfig(format="kqapro", path=SAMPLE / "train.json"))


def test_supported_programs_convert_and_the_rest_are_counted(imported):
    records, stats = imported
    assert stats["outcomes"] == {
        "converted": 13,
        "skipped_ambiguous": 1,  # "Velmora" names a city and a river, nothing filters
        "skipped_answer_mismatch": 1,  # KQA's answer is not the knowledge base's value
        "skipped_function_Count": 1,
        "skipped_no_relation": 1,  # nothing links Dunmere to the Harbour Party
    }
    assert stats["licence"] == "CC-BY-SA-4.0" and stats["licence_verified"]
    assert {r.trace.pattern for r in records} == {"chain", "inverse", "compare"}


def test_traces_validate_and_replay(imported):
    records, _ = imported
    report = validate_records(records, allowed_licences=["CC-BY-SA-4.0"])
    assert report.ok and not report.issues, report.to_dict()["issues"][:3]
    for record in records:
        replay = replay_record(record, RetrievalConfig(), PlanningConfig())
        assert replay.ok, (record.id, replay.problems)


def test_trace_shapes(imported):
    records, _ = imported
    by_question = {r.question: r for r in records}
    inverse = by_question["Which country has Saltholm as its capital?"]
    assert inverse.trace.rounds[0].queries == (
        {"op": "about", "entity": "e-q4", "relation": "object"},
    )
    deep = by_question[
        "When was the head of state of the country of the human settlement Velmora born?"
    ]
    assert [len(r.queries) for r in deep.trace.rounds] == [1, 1, 1, 0]
    assert deep.answer_keys == ("1958-11-30",) and "1958-11-30" in deep.answer
    compare = by_question["Which has more inhabitants, Dunmere or Saltholm?"]
    assert len(compare.trace.rounds[0].queries) == 2
    assert compare.answer.startswith("Saltholm has the higher population")
    for record in records:
        graph = record.trace.graph
        for step in record.trace.rounds:
            for query in step.queries:
                about = About(entity=query["entity"], relation=query.get("relation", "subject"))
                ids, truncated = reference_ids(graph, about)
                assert not truncated and len(ids) <= MAX_ITEMS
        for source in graph.sources:  # Wikidata items link; the sample's C ids do not
            item = source.id.removeprefix("s-").upper()
            wikidata = f"https://www.wikidata.org/wiki/{item}"
            assert source.uri == (wikidata if item.startswith("Q") else None)


def test_missing_kb_and_counterfactual_are_refused(tmp_path):
    shutil.copy(SAMPLE / "train.json", tmp_path / "train.json")
    with pytest.raises(ImportFailed, match="kb.json not found"):
        import_records(ImportConfig(format="kqapro", path=tmp_path / "train.json"))
    with pytest.raises(ImportFailed, match="counterfactual"):
        import_records(
            ImportConfig(format="kqapro", path=SAMPLE / "train.json", counterfactual=True)
        )


def test_kqa_val_as_the_test_split():
    config = DatasetConfig(
        allowed_licences=("CC-BY-SA-4.0",),
        imports=(
            ImportConfig(
                format="kqapro", path=SAMPLE / "train.json", splits=("train", "validation")
            ),
            ImportConfig(format="kqapro", path=SAMPLE / "val.json", splits=("test",)),
        ),
    )
    records = collect(config, seed=1)[0]
    assert {r.split for r in records if r.id.startswith("kq.val.")} == {"test"}
    assert {r.split for r in records if r.id.startswith("kq.train.")} <= {"train", "validation"}
    report = validate_records(records, allowed_licences=["CC-BY-SA-4.0"])
    assert not [i for i in report.issues if i.severity == "error"]


def test_relation_questions_and_concept_starts(imported):
    records, _ = imported
    by_question = {r.question: r for r in records}
    relation = by_question["How is Saltholm related to the Republic of Ostara?"]
    assert relation.trace.pattern == "chain"
    assert [r.queries for r in relation.trace.rounds] == [({"op": "about", "entity": "e-q4"},), ()]
    assert relation.citations == ("f-q4-country-q2",) and relation.answer_keys == ("country",)
    # Both named entities are listed before the first query.
    listed = {e.id for e in relation.context.graph.entities}
    assert {"e-q4", "e-q2"} <= listed

    # "Ostaran" is a concept (no entity has that name): it acts as an entity, listed
    # through its superclass when nothing else points to it.
    to_concept = by_question["What is the connection between Ilsa Brann and Ostaran?"]
    assert to_concept.answer_keys == ("languages spoken, written or signed",)
    assert "f-c7-subclass-of-c8" in to_concept.context.items
    speakers = by_question["Who speaks Ostaran?"]
    assert speakers.trace.pattern == "inverse"
    assert speakers.trace.rounds[0].queries == (
        {"op": "about", "entity": "e-c7", "relation": "object"},
    )
    assert "Ilsa Brann" in speakers.answer


def test_and_picks_one_entity_of_a_name_by_a_relation(imported):
    records, _ = imported
    by_question = {r.question: r for r in records}
    # "Velmora" names a city and a river: And keeps the one twinned with Dunmere,
    # so every trace starts with the facts pointing to Dunmere.
    find_velmora = {"op": "about", "entity": "e-q3", "relation": "object"}
    twin = "f-q1-twinned-administrative-body-q3"

    relation = by_question[
        "How is the Velmora twinned with Dunmere related to the Republic of Ostara?"
    ]
    assert [r.queries for r in relation.trace.rounds] == [
        (find_velmora,),
        ({"op": "about", "entity": "e-q1"},),
        (),
    ]
    assert relation.citations == (twin, "f-q1-country-q2")
    assert relation.trace.pattern == "inverse"

    compare = by_question[
        "Which has more inhabitants, the Velmora twinned with Dunmere or Saltholm?"
    ]
    assert [r.queries for r in compare.trace.rounds] == [
        (find_velmora,),
        ({"op": "about", "entity": "e-q1"}, {"op": "about", "entity": "e-q4"}),
        (),
    ]
    assert compare.trace.pattern == "compare" and twin in compare.citations

    attribute = by_question["When was the Velmora twinned with Dunmere founded?"]
    assert attribute.answer_keys == ("1803-05-02",) and twin in attribute.citations

    # The hop already found the relation asked for: no further query.
    found = by_question["How is the Velmora twinned with Dunmere related to Dunmere?"]
    assert [r.queries for r in found.trace.rounds] == [(find_velmora,), ()]
    assert found.citations == (twin,)
