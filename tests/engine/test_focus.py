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


def test_stop_on_path_protects_prefix_and_skips_redundant_plan():
    from ragdoll.backends.gguf import Completion
    from ragdoll.config import PlanningConfig
    from ragdoll.engine.planner import Planner
    from ragdoll.engine.query import QueryRunner

    question = "What is the population of the place whose region is Town1?"
    store = MemoryGraphStore(chain_graph())
    settings = PlanningConfig(max_rounds=3, guided=True, stop_on_path=True)
    calls = []

    def chat(messages):
        calls.append(messages)
        text = '{"action":"query","discard":["f0","v1"],"queries":[{"op":"about","entity":"e0"}]}'
        return Completion(text, None, text, "", 10, 5, "stop")

    def plan(items):
        return Planner(Retriever(store), chat, settings).plan(
            question, items, QueryRunner(store, QueryBudget())
        )

    ready = plan(["v1", "v0", "f0"])
    assert not calls and not ready.rounds and not ready.trace
    assert ready.ready_path == ready.items == ("f0", "v0")
    assert ready.pruned == ("v1",)
    partial = plan(["v1", "f0"])
    assert len(calls) == len(partial.rounds) == 1
    assert partial.rounds[0]["protected"] == ["f0"]
    assert partial.rounds[0]["discarded"] == ["v1"]
    assert partial.items == ready.items and partial.to_dict()["ready_path"] == ["f0", "v0"]


def test_visible_path_requires_unique_visible_facts_and_correct_type():
    from ragdoll.context import ContextBundle
    from ragdoll.engine.focus import visible_path

    graph = chain_graph()
    graph = replace(
        graph, facts=(*graph.facts, replace(graph.node("v0"), id="conflict", value="22"))
    )
    q = "What is the population of the place whose region is Town1?"
    for question, items in (
        (q, ["f0", "v0", "conflict"]),
        (q.replace("place", "device"), ["f0", "v0"]),
        (q, ["f0"]),
        ("Who lives in Town1?", ["f0", "v0"]),
    ):
        assert not visible_path(
            question, ContextBundle.from_graph(graph, items), RetrievalConfig()
        )[1]


def test_last_query_can_complete_a_fact_path_alongside_a_procedure():
    from ragdoll.backends.gguf import Completion
    from ragdoll.config import PlanningConfig
    from ragdoll.engine.planner import Planner
    from ragdoll.engine.query import QueryRunner
    from ragdoll.knowledge import Procedure, Step

    procedure = Procedure("p", "Travel", (Step("s", "Walk"),), ("src",), subject="e0")
    store = MemoryGraphStore(replace(chain_graph(), procedures=(procedure,)))
    question = "What is the population of the place whose region is Town1?"

    def chat(messages):
        reply = '{"action":"query","discard":["f0"],"queries":[{"op":"about","entity":"e0"}]}'
        return Completion(reply, None, reply, "", 10, 5, "stop")

    for limit in (1, 2):
        settings = PlanningConfig(max_rounds=limit, guided=True, stop_on_path=True)
        result = Planner(Retriever(store), chat, settings).plan(
            question, ["p", "f0"], QueryRunner(store, QueryBudget())
        )
        assert len(result.rounds) == 1
        assert result.rounds[0]["protected"] == ["f0"]
        assert result.ready_path == result.items == ("f0", "v0")
        assert result.pruned == ("p",)


def test_path_stop_does_not_ignore_evidence_that_did_not_fit():
    from ragdoll.backends.gguf import Completion
    from ragdoll.config import PlanningConfig
    from ragdoll.engine.planner import Planner
    from ragdoll.engine.query import QueryRunner

    graph = chain_graph()
    conflict = replace(graph.node("v0"), id="conflict", value="22")
    store = MemoryGraphStore(replace(graph, facts=(*graph.facts, conflict)))
    retriever = Retriever(
        store,
        RetrievalConfig(token_budget=16),
        count_tokens=lambda s: 17 if "conflict" in s else 12,
    )
    settings = PlanningConfig(max_rounds=2, guided=True, stop_on_path=True)

    def chat(messages):
        return Completion('{"action": "answer"}', None, "", "", 1, 1, "stop")

    result = Planner(retriever, chat, settings).plan(
        "What is the population of Town0?", ["v0", "conflict"], QueryRunner(store, QueryBudget())
    )
    assert result.skipped == ("conflict",)
    assert len(result.rounds) == 1 and not result.ready_path
