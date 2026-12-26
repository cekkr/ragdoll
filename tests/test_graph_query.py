from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.graph_query import (
    MAX_PATH_ENTITIES,
    About,
    FindPath,
    Get,
    Neighbors,
    QueryError,
    Search,
    parse_query,
    query_key,
    query_to_dict,
    reference_ids,
    shortest_path,
)
from ragdoll.knowledge import load_kg


@pytest.fixture(scope="module")
def kg():
    return load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")


def test_engine_reexports_the_shared_schema():
    from ragdoll.engine import query

    assert query.About is About and query.parse_query is parse_query


def test_query_key_ignores_key_order():
    a = parse_query({"op": "about", "entity": "e-x", "relation": "object"})
    b = parse_query({"relation": "object", "entity": "e-x", "op": "about"})
    assert query_key(a) == query_key(b)
    assert parse_query(query_to_dict(a)) == a


def test_reference_ids_match_the_memory_store(kg):
    store = MemoryGraphStore(kg)
    runner = QueryRunner(store, QueryBudget(max_queries=10_000, max_nodes=100_000))
    queries = [Get(ids=("f-p2-flow", "nope", "e-p2"))]
    for entity in kg.entities:
        queries += [
            About(entity=entity.id),
            About(entity=entity.id, relation="object"),
            About(entity=entity.id, limit=1),
            Neighbors(node=entity.id, direction="in"),
            Neighbors(node=entity.id, direction="out", relation="source"),
        ]
    for fact in kg.facts:
        queries.append(About(entity=fact.subject, predicate=fact.predicate))
        queries.append(Neighbors(node=fact.id))
    for query in queries:
        result = runner.run(query)
        assert reference_ids(kg, query) == (result.ids, result.truncated), query


def test_search_has_no_reference(kg):
    with pytest.raises(QueryError, match="no reference"):
        reference_ids(kg, Search(text="pump"))


def test_paths_match_the_memory_store(kg):
    runner = QueryRunner(MemoryGraphStore(kg), QueryBudget(max_queries=10_000, max_nodes=100_000))
    found = 0
    for start in kg.entities:
        for end in kg.entities:
            if start.id == end.id:
                continue
            for hops in (1, 2, 4, 5):
                query = FindPath(start=start.id, end=end.id, max_hops=hops)
                result = runner.run(query)
                assert reference_ids(kg, query) == (result.ids, result.truncated), query
                found += bool(result.ids)
    assert found > 20


def test_path_follows_facts_both_ways(kg):
    # Zorvex-7 -(maker)-> Kaltra Fluidics -(headquarters city)-> Varnhollow.
    two = FindPath(start="e-zorvex7", end="e-varnhollow")
    ids, truncated = reference_ids(kg, two)
    assert not truncated and len(ids) == 2
    assert [kg.node(i).subject for i in ids] == ["e-zorvex7", "e-kaltra"]
    assert reference_ids(kg, FindPath(start="e-zorvex7", end="e-varnhollow", max_hops=1)) == (
        (),
        False,
    )
    # The other way round walks the same facts backwards.
    back, _ = reference_ids(kg, FindPath(start="e-varnhollow", end="e-zorvex7"))
    assert back == tuple(reversed(ids))
    assert reference_ids(kg, FindPath(start="e-zorvex7", end="e-not-there")) == ((), False)


def test_path_validation_and_limits():
    assert parse_query({"op": "path", "start": "e-a", "end": "e-b"}) == FindPath("e-a", "e-b", 3)
    for bad in (
        {"op": "path", "start": "e-a", "end": "e-a"},
        {"op": "path", "start": "e-a", "end": "e-b", "max_hops": 6},
        {"op": "path", "start": "e-a", "end": "e-b", "max_hops": True},
        {"op": "path", "start": "e-a"},
        {"op": "path", "start": "e a", "end": "e-b"},
    ):
        with pytest.raises(QueryError):
            parse_query(bad)

    # A star around e-hub: the visit cap stops the search and says so.
    def star(entity):
        if entity == "e-hub":
            return [(f"f-{i:04d}", f"e-{i:04d}") for i in range(MAX_PATH_ENTITIES + 10)], False
        return [], False

    assert shortest_path(FindPath(start="e-hub", end="e-9999"), star) == ((), True)
    # A cut link list is reported even when a path is found.
    assert shortest_path(FindPath(start="e-a", end="e-b"), lambda e: ([("f-1", "e-b")], True)) == (
        ("f-1",),
        True,
    )


def test_path_charges_the_budget(kg):
    from ragdoll.engine.query import BudgetExceeded

    runner = QueryRunner(MemoryGraphStore(kg), QueryBudget(max_nodes=3))
    with pytest.raises(BudgetExceeded):
        runner.run(FindPath(start="e-zorvex7", end="e-varnhollow", max_hops=4))
