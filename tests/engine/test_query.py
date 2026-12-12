from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.engine.query import (
    MAX_IDS,
    About,
    BudgetExceeded,
    Get,
    Neighbors,
    QueryBudget,
    QueryError,
    QueryRunner,
    Search,
    parse_query,
    query_to_dict,
    run_queries,
)
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


@pytest.fixture(scope="module")
def store():
    return MemoryGraphStore(load_kg(TOY_KG))


@pytest.mark.parametrize(
    "data",
    [
        {"op": "search", "text": "seal kit", "kinds": ["fact"], "limit": 4},
        {"op": "about", "entity": "e-zorvex7", "relation": "object", "predicate": None},
        {"op": "neighbors", "node": "f-p2-flow", "relation": "source", "direction": "out"},
        {"op": "get", "ids": ["f-p2-flow", "e-ps4"]},
        {"op": "branch", "procedure": "p-replace-seal", "condition": "pressure above 5 kPa"},
    ],
)
def test_parse_round_trip(data):
    query = parse_query(data)
    again = parse_query(query_to_dict(query))
    assert again == query


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"op": "drop", "table": "x"}, "op must be one of"),
        ({"op": "search", "text": "x", "extra": 1}, "unknown"),
        ({"op": "search", "text": "  "}, "text must not be empty"),
        ({"op": "search", "text": "x" * 1001}, "at most"),
        ({"op": "search", "text": "x", "kinds": ["table"]}, "kinds"),
        ({"op": "search", "text": "x", "limit": 0}, "limit"),
        ({"op": "search", "text": "x", "limit": 65}, "limit"),
        ({"op": "search", "text": "x", "limit": True}, "limit"),
        ({"op": "about", "entity": "Bad Id"}, "entity"),
        ({"op": "about", "entity": "e-x", "relation": "source"}, "relation"),
        ({"op": "neighbors", "node": "e-x", "direction": "up"}, "direction"),
        ({"op": "get", "ids": []}, "ids"),
        ({"op": "get", "ids": [f"n-{i}" for i in range(MAX_IDS + 1)]}, "ids"),
        ("search", "object"),
    ],
)
def test_invalid_queries(data, message):
    with pytest.raises(QueryError, match=message):
        parse_query(data)


def test_search_and_truncation(store):
    runner = QueryRunner(store)
    result = runner.run(Search(text="What is the opening pressure of the Zorvex-7?", limit=2))
    assert result.ids[0] == "f-zorvex7-open"
    assert len(result.ids) == 2 and result.truncated
    assert result.scores[0] >= result.scores[1]
    assert runner.trace == [result]


def test_about_with_predicate(store):
    runner = QueryRunner(store)
    all_about = runner.run(About(entity="e-zorvex7"))
    assert "f-zorvex7-open" in all_about.ids and "p-replace-seal" in all_about.ids
    maker = runner.run(About(entity="e-zorvex7", predicate="Manufacturer "))
    assert maker.ids == ("f-zorvex7-maker",)
    as_object = runner.run(About(entity="e-zorvex7", relation="object"))
    assert as_object.ids == ("f-p2-relief",)
    assert runner.run(About(entity="e-zorvex7", limit=1)).truncated


def test_neighbors_and_get(store):
    runner = QueryRunner(store)
    out = runner.run(Neighbors(node="f-kaltra-hq"))
    assert set(out.ids) == {"e-kaltra", "e-varnhollow", "src-supplier-sheet"}
    assert ("f-kaltra-hq", "object", "e-varnhollow") in out.edges
    into = runner.run(Neighbors(node="src-valve-manual", direction="in", relation="source"))
    assert "c-valve-intro" in into.ids
    got = runner.run(Get(ids=("f-p2-flow", "missing-id")))
    assert got.ids == ("f-p2-flow",)
    assert got.records["f-p2-flow"].data["value"] == "180 litres per minute"
    assert "records" not in got.to_dict()


def test_budget(store):
    runner = QueryRunner(store, QueryBudget(max_queries=2))
    runner.run(Get(ids=("f-p2-flow",)))
    runner.run(Get(ids=("f-p2-flow",)))
    with pytest.raises(BudgetExceeded, match="2 queries"):
        runner.run(Get(ids=("f-p2-flow",)))
    nodes = QueryRunner(store, QueryBudget(max_nodes=3))
    with pytest.raises(BudgetExceeded, match="node budget"):
        nodes.run(About(entity="e-zorvex7"))


def test_run_queries_json(store):
    results = run_queries(store, [{"op": "get", "ids": ["e-ps4"]}, {"op": "search", "text": "ps4"}])
    assert [r.to_dict()["query"]["op"] for r in results] == ["get", "search"]


@pytest.mark.parametrize(
    ("condition", "target", "score"),
    [
        ("the pressure is above 5 kPa", "p-replace-seal.s3", 1.0),
        ("pressure 5 kPa or below", "p-replace-seal.s4", 1.0),
        # A stated reading is compared with the thresholds, not matched by words.
        ("Pressure reads 3 kPa, below the limit", "p-replace-seal.s4", 1.0),
        ("the PS-4 reads 7 kPa", "p-replace-seal.s3", 0.5),
        ("pressure is 7.5 kPa", "p-replace-seal.s3", 1.0),
        ("pressure is 5 kPa", "p-replace-seal.s4", 1.0),
    ],
)
def test_branch_follows_the_matching_condition(store, condition, target, score):
    from ragdoll.engine.query import Branch, QueryRunner

    result = QueryRunner(store).run(Branch(procedure="p-replace-seal", condition=condition))
    assert result.ids == (target,) and result.scores == (score,)
    assert result.edges == (("p-replace-seal.s2", "next", target),)


def test_branch_finds_nothing(store):
    from ragdoll.engine.query import Branch, QueryError, QueryRunner, parse_query

    runner = QueryRunner(store)
    assert runner.run(Branch(procedure="p-replace-seal", condition="flow rate")).ids == ()
    assert runner.run(Branch(procedure="p-calibrate-ps4", condition="pressure above")).ids == ()
    assert runner.run(Branch(procedure="f-p2-flow", condition="pressure")).ids == ()  # a fact
    assert runner.run(Branch(procedure="p-missing", condition="pressure")).ids == ()
    for bad in ({"procedure": "p-x", "condition": " "}, {"procedure": "p x", "condition": "c"}):
        with pytest.raises(QueryError):
            parse_query({"op": "branch", **bad})


def test_match_branches_keeps_comparison_words():
    from ragdoll.engine.query import condition_words, match_branches

    assert {"above", "not"} <= condition_words("If the level is not above the mark")
    record = {
        "steps": [
            {
                "id": "s1",
                "next": [{"to": "s2", "when": "level high"}, {"to": "s3", "when": "otherwise"}],
            },
            {"id": "s2"},
            {"id": "s3", "next": [{"to": "s1", "when": "level high again"}]},
        ]
    }
    assert match_branches(record, "the level is high") == [("s1", "s2", 1.0)]
    assert match_branches(record, "otherwise") == [("s1", "s3", 1.0)]


def test_match_branches_compares_numbers():
    from ragdoll.engine.query import match_branches

    record = {
        "steps": [
            {
                "id": "s1",
                "next": [
                    {"to": "s2", "when": "the level is above 2 m"},
                    {"to": "s3", "when": "otherwise"},
                ],
            },
            {
                "id": "s2",
                "next": [
                    {"to": "s4", "when": "the temperature is 40 °C or more"},
                    {"to": "s5", "when": "the temperature is below 40 °C"},
                ],
            },
            {
                "id": "s3",
                "next": [
                    {"to": "s4", "when": "the flow is at least 3 m"},
                    {"to": "s5", "when": "the flow is under 3 m"},
                ],
            },
            {"id": "s4"},
            {"id": "s5"},
        ]
    }
    assert match_branches(record, "the level reads 2.5 m") == [("s1", "s2", 1.0)]
    # Every threshold of the step fails: its otherwise branch.
    assert match_branches(record, "the level reads 1 m") == [("s1", "s3", 1.0)]
    # Units pick the step, the reading the branch (0.5: "temperature" is not said).
    assert match_branches(record, "it reads 41 °C") == [("s2", "s4", 0.5)]
    assert match_branches(record, "the temperature reads 41 °C") == [("s2", "s4", 1.0)]
    # The same unit in two steps: the words the condition shares pick one.
    assert match_branches(record, "the flow reads 1 m") == [("s3", "s5", 1.0)]
    # A different unit decides nothing, and no word matches.
    assert match_branches(record, "it reads 41 bar") == []
    # A threshold in the condition is matched by words, as before.
    assert match_branches(record, "temperature below 40 °C") == [("s2", "s5", 1.0)]
