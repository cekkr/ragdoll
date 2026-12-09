from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.engine.store import (
    Edge,
    GraphStoreError,
    MemoryGraphStore,
    StoreInfo,
    kg_edges,
    kg_info,
    kg_node_records,
)
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


@pytest.fixture(scope="module")
def kg():
    return load_kg(TOY_KG)


@pytest.fixture
def store(kg):
    return MemoryGraphStore(kg)


def test_kg_records_and_edges(kg):
    records = {r.id: r for r in kg_node_records(kg)}
    assert len(records) == 3 + 8 + 22 + 3 + 2
    assert records["f-kaltra-hq"].kind == "fact"
    assert records["f-kaltra-hq"].data["object"] == "e-varnhollow"
    edges = set(kg_edges(kg))
    assert Edge("f-kaltra-hq", "e-kaltra", "subject") in edges
    assert Edge("f-kaltra-hq", "e-varnhollow", "object") in edges
    assert Edge("p-calibrate-ps4", "e-ps4", "subject") in edges
    assert Edge("c-valve-intro", "src-valve-manual", "source") in edges
    info = kg_info(kg)
    assert info.content_hash == kg.content_hash()
    assert info.counts["fact"] == 22
    assert StoreInfo.from_dict(info.to_dict()) == info


def test_empty_store(kg):
    store = MemoryGraphStore()
    assert store.info() is None
    with pytest.raises(GraphStoreError):
        store.subgraph(["f-kaltra-hq"])
    store.load(kg)
    assert store.info().kg_id == kg.id


def test_nodes_and_edges(store):
    found = store.nodes(["f-p2-flow", "nope"])
    assert list(found) == ["f-p2-flow"]
    about = store.edges("e-zorvex7", direction="in", relation="subject")
    assert [e.source for e in about] == sorted(e.source for e in about)
    assert {e.source for e in about} >= {"f-zorvex7-open", "f-zorvex7-maker", "p-replace-seal"}
    assert len(store.edges("e-zorvex7", direction="in", limit=2)) == 2
    assert store.edges("f-kaltra-hq", relation="object") == [
        Edge("f-kaltra-hq", "e-varnhollow", "object")
    ]
    with pytest.raises(GraphStoreError):
        store.edges("e-zorvex7", direction="sideways")


def test_search_ranks_by_terms(store):
    hits = store.search(["opening", "pressure", "zorvex", "7"], limit=3)
    assert hits[0].id == "f-zorvex7-open"
    assert hits == sorted(hits, key=lambda h: (-h.score, h.id))
    assert all(h.id.startswith(("f-", "p-", "c-")) for h in hits)
    entities = store.search(["kaltra"], kinds=("entity",))
    assert [h.id for h in entities] == ["e-kaltra"]
    assert store.search(["nonexistentterm"]) == []


def test_subgraph_is_minimal_and_valid(store, kg):
    sub = store.subgraph(["f-kaltra-hq", "c-valve-intro"])
    assert [f.id for f in sub.facts] == ["f-kaltra-hq"]
    assert {e.id for e in sub.entities} == {"e-kaltra", "e-varnhollow"}
    assert {s.id for s in sub.sources} == {"src-supplier-sheet", "src-valve-manual"}
    assert same_graph(sub, kg.subgraph(["f-kaltra-hq", "c-valve-intro"]))


def same_graph(a, b):
    """Equal content; node order within a section may differ between stores."""
    da, db = a.to_dict(), b.to_dict()
    for data in (da, db):
        for key, value in data.items():
            if isinstance(value, list):
                data[key] = sorted(value, key=lambda node: node["id"])
    return da == db
