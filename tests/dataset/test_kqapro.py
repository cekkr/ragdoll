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
        "converted": 21,
        "skipped_ambiguous": 1,  # "Velmora" names a city and a river, nothing filters
        "skipped_answer_mismatch": 1,  # KQA's answer is not the knowledge base's value
        "skipped_count_filtered": 1,  # "cities" drops the river Velmora from the count
        "skipped_no_relation": 1,  # nothing links Dunmere to the Harbour Party
        "skipped_verify_unit": 1,  # "41 foot" against a value in metres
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


def test_count_questions_list_every_counted_fact(imported):
    records, _ = imported
    by_question = {r.question: r for r in records}
    count = by_question["How many things have the Republic of Ostara as their country?"]
    assert count.trace.pattern == "inverse" and count.answer_keys == ("4",)
    (first, last) = count.trace.rounds
    assert first.queries == ({"op": "about", "entity": "e-q2", "relation": "object"},)
    assert set(first.expect) == set(count.citations) and len(count.citations) == 4
    assert count.answer.endswith("have Republic of Ostara as their country: 4 in all.")
    assert last.queries == ()

    # A FilterConcept that removes nothing, and a count after a hop.
    twinned = by_question["How many cities is Dunmere twinned with?"]
    assert twinned.citations == ("f-q1-twinned-administrative-body-q3",)
    hop = by_question["How many heads of state does the country of Saltholm have?"]
    assert [len(r.queries) for r in hop.trace.rounds] == [1, 1, 0]
    assert hop.answer.endswith("is Ilsa Brann [f-q2-head-of-state-q5]: 1 in all.")


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Is Ilsa Brann's family name Brann?", "Yes: the family name of Ilsa Brann is Brann"),
        (
            "Is the area of the country of Dunmere more than 90000 square kilometre?",
            "No: the country of Dunmere is Republic of Ostara",
        ),
        ("Was the Harbour Party founded before 1950?", "Yes: the inception of Harbour Party"),
        (
            "Was the head of state of the Republic of Ostara born on 1958-11-29?",
            "No: the head of state",
        ),
        ("Was the city of Velmora founded after 1800?", "Yes: the inception of Velmora"),
    ],
)
def test_verify_questions_answer_yes_or_no(imported, question, answer):
    records, _ = imported
    record = {r.question: r for r in records}[question]
    assert record.answer.startswith(answer)
    assert record.answer_keys == (answer.split(":")[0].lower(),)
    assert record.trace.pattern == "chain"


def test_verify_answers_say_how_the_value_compares(imported):
    records, _ = imported
    by_question = {r.question: r for r in records}
    area = by_question["Is the area of the country of Dunmere more than 90000 square kilometre?"]
    assert area.answer.endswith(
        "81200 square kilometre [f-q2-area], not more than 90000 square kilometre."
    )
    born = by_question["Was the head of state of the Republic of Ostara born on 1958-11-29?"]
    assert born.answer.endswith("1958-11-30 [f-q5-date-of-birth], not 1958-11-29.")
    founded = by_question["Was the Harbour Party founded before 1950?"]
    assert founded.answer.endswith("1947 [f-q6-inception], before 1950.")
