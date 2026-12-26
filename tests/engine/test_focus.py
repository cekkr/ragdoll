from __future__ import annotations

from dataclasses import replace

import pytest

from ragdoll.config import RetrievalConfig
from ragdoll.engine.query import BudgetExceeded, QueryBudget
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import Entity, Fact, KnowledgeGraph, Source


def chain_graph():
    return KnowledgeGraph(
        "focus",
        "1",
        (Source("src", "Fixture", "Apache-2.0"),),
        tuple(Entity(f"e{i}", "place", f"Town{i}") for i in range(5)),
        tuple(Fact(f"f{i}", f"e{i}", "region", ("src",), object=f"e{i + 1}") for i in range(4))
        + tuple(
            Fact(f"v{i}", f"e{i}", "population", ("src",), value=str(100 + i)) for i in range(5)
        ),
    )


@pytest.mark.parametrize("depth", range(1, 6))
def test_focus_resolves_each_depth(depth):
    question = "What is the population of " + "the region of " * (depth - 1) + "Town0?"
    retriever = Retriever(MemoryGraphStore(chain_graph()), RetrievalConfig(hops=depth, focus=True))
    result = retriever.retrieve(question)
    assert result.items == (*[f"f{i}" for i in range(depth - 1)], f"v{depth - 1}")
    assert len([r for r in result.trace if r["query"]["op"] == "about"]) == depth
    assert result.pruned and set(result.pruned).isdisjoint(result.items)
    assert retriever.retrieve("What is the population of Town0?").items == ("v0",)
    with pytest.raises(BudgetExceeded):
        retriever.retrieve(question, budget=QueryBudget(max_queries=2))


def test_missing_ambiguous_truncated_or_over_depth_paths_do_not_prune():
    graph = chain_graph()
    conflict = replace(
        graph, facts=(*graph.facts, replace(graph.node("v0"), id="v-conflict", value="333"))
    )
    crowded = replace(graph, entities=(*graph.entities, Entity("extra", "place", "Town0 Annex")))
    for kg, question, limit in (
        (conflict, "What is the population of Town0?", 16),
        (graph, "What is the area of Town0?", 16),
        (graph, "What is the population of the region of Town0?", 16),
        (crowded, "What is the population of Town0?", 1),
    ):
        result = Retriever(
            MemoryGraphStore(kg), RetrievalConfig(hops=1, focus=True, search_limit=limit)
        ).retrieve(question)
        if kg is conflict:
            assert {"v-conflict", "v0"} <= set(result.items)
        assert not result.pruned


def test_typed_inverse_checks_target_type():
    store = MemoryGraphStore(chain_graph())
    retriever = Retriever(store, RetrievalConfig(hops=2, focus=True))
    q = "What is the population of the place whose region is Town1?"
    assert retriever.retrieve(q).items == ("f0", "v0")
    assert not retriever.retrieve(q.replace("place", "device")).pruned


@pytest.mark.cheetah
def test_five_facts_on_cheetah(cheetah_server):
    from ragdoll.engine.cheetah import CheetahGraphStore

    with CheetahGraphStore(cheetah_server.host, cheetah_server.port, "t-five-facts") as store:
        store.load(chain_graph())
        question = "What is the population of " + "the region of " * 4 + "Town0?"
        result = Retriever(store, RetrievalConfig(hops=5, focus=True)).retrieve(question)
        assert result.items == ("f0", "f1", "f2", "f3", "v4")
        assert set(result.pruned) == {"v0", "v1", "v2", "v3"}
