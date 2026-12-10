from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.graph_query import (
    About,
    Get,
    Neighbors,
    QueryError,
    Search,
    parse_query,
    query_key,
    query_to_dict,
    reference_ids,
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
