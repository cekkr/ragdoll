"""cheetah backend against the memory backend (``--run-cheetah``).

Offline tests cover what needs no server; the ``cheetah``-marked ones share one
private server (``cheetah_server`` fixture), each test in its own database.
"""

from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.config import EngineConfig, RetrievalConfig
from ragdoll.engine import cheetah, store
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.session import open_store
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


def test_scores_weigh_rarity_length_and_strength():
    lengths = {"rare": 4, "learned": 4, "long": 40} | {f"common{i}": 4 for i in range(10)}
    seeds = [
        {"term": "a", "matches": [{"id": i, "score": 0.5} for i in lengths if "common" in i]},
        {"term": "b", "matches": [{"id": "rare"}, {"id": "long"}, {"id": "not-ours"}]},
        {"term": "b", "matches": [{"id": "learned", "word": "other", "strength": 0.5}]},
    ]
    scores = cheetah._scores(seeds, lengths, 4)
    assert scores["rare"] > scores["common1"] and scores["rare"] > scores["long"]
    # One node says "other", so it is rarer than "b", but stands for half of it.
    assert scores["learned"] == pytest.approx(0.5 * store.bm25(1, 1, len(lengths), 1))
    assert "not-ours" not in scores


def test_missing_binary(tmp_path, monkeypatch):
    pytest.importorskip("cheetah_db")
    monkeypatch.setenv(paths.CHEETAH_SERVER_ENV, str(tmp_path / "nope"))
    with pytest.raises(cheetah.CheetahUnavailableError, match="setup_env.sh"):
        cheetah.LocalCheetahServer()


@pytest.fixture
def stores(cheetah_server, request):
    kg = load_kg(TOY_KG)
    database = "t-" + request.node.name.replace("_", "-")[:40]
    with cheetah.CheetahGraphStore(cheetah_server.host, cheetah_server.port, database) as ch:
        ch.load(kg)
        yield kg, MemoryGraphStore(kg), ch


@pytest.mark.cheetah
def test_same_records_edges_and_info(stores):
    kg, memory, ch = stores
    assert ch.info() == memory.info()
    ids = [n.id for n in (*kg.sources, *kg.entities, *kg.facts, *kg.procedures, *kg.chunks)]
    assert ch.nodes(ids) == memory.nodes(ids)
    for node_id in ("e-zorvex7", "f-kaltra-hq", "src-valve-manual"):
        for direction in ("out", "in"):
            assert ch.edges(node_id, direction=direction) == memory.edges(
                node_id, direction=direction
            )
    items = ["f-kaltra-hq", "p-calibrate-ps4", "c-valve-intro"]
    assert canonical(ch.subgraph(items)) == canonical(memory.subgraph(items))


@pytest.mark.cheetah
def test_nodes_batched_and_one_by_one_agree(stores):
    """``GRAPH_NODE_GET ids=…`` (one call per 256 ids) and the per-id fallback agree."""
    kg, memory, ch = stores
    ids = [n.id for n in (*kg.entities, *kg.facts)] * 2 + ["absent-node"]
    ids += [f"absent-{i}" for i in range(300)]
    batched = ch.nodes(ids)
    assert batched == memory.nodes(ids)
    assert ch._batched
    ch._batched = False
    assert ch.nodes(ids) == batched


def canonical(graph):
    """Graph dict with every section sorted by id (stores may order nodes differently)."""
    data = graph.to_dict()
    return {
        k: sorted(v, key=lambda n: n["id"]) if isinstance(v, list) else v for k, v in data.items()
    }


@pytest.mark.cheetah
def test_same_paths(stores):
    from ragdoll.engine.query import FindPath, QueryRunner

    kg, memory, ch = stores
    on_memory, on_cheetah = QueryRunner(memory), QueryRunner(ch)
    entities = [e.id for e in kg.entities]
    found = 0
    for start in entities:
        for end in entities:
            if start != end:
                query = FindPath(start=start, end=end, max_hops=4)
                expected = on_memory.run(query)
                assert on_cheetah.run(query) == expected
                found += bool(expected.ids)
        on_memory.budget.queries = on_cheetah.budget.queries = 0
        on_memory.budget.nodes = on_cheetah.budget.nodes = 0
    assert found > 20


@pytest.mark.cheetah
def test_same_branches(stores):
    from ragdoll.engine.query import Branch, QueryRunner

    kg, memory, ch = stores
    for proc in kg.procedures:
        for condition in ("pressure above 5 kPa", "5 kPa or below", "otherwise"):
            query = Branch(procedure=proc.id, condition=condition)
            assert QueryRunner(ch).run(query) == QueryRunner(memory).run(query)


@pytest.mark.cheetah
def test_search_agrees_on_the_best_hit(stores):
    _, memory, ch = stores
    for question, best in [
        ("opening pressure zorvex 7 relief valve", "f-zorvex7-open"),
        ("reference gauge test port", "p-calibrate-ps4"),
        ("kaltra headquarters city", "f-kaltra-hq"),
    ]:
        terms = question.split()
        assert ch.search(terms, limit=3)[0].id == best
        assert memory.search(terms, limit=3)[0].id == best
    assert [h.id for h in ch.search(["kaltra"], kinds=("entity",))] == ["e-kaltra"]


@pytest.mark.cheetah
def test_search_does_not_walk_the_graph(stores, monkeypatch):
    _, _, ch = stores
    replies = []
    send = ch._conn.send

    def recording(command):
        replies.append(send(command))
        return replies[-1]

    monkeypatch.setattr(ch._conn, "send", recording)
    # Facts about Kaltra match the word and have edges to other nodes.
    assert ch.search(["kaltra"], limit=16)
    [found] = [
        r.payload()["associations"] for r in replies if "associations" in (r.payload() or {})
    ]
    assert found and all(a["distance"] == 0 for a in found)


@pytest.mark.cheetah
def test_retrieval_on_cheetah(stores):
    _, _, ch = stores
    result = Retriever(ch, RetrievalConfig(top_k=4)).retrieve(
        "What is the headquarters city of the manufacturer of Zorvex-7 relief valve?"
    )
    assert {"f-zorvex7-maker", "f-kaltra-hq"} <= set(result.items)


@pytest.mark.cheetah
def test_open_store_reuses_a_loaded_server(cheetah_server, tmp_path):
    kg = load_kg(TOY_KG)
    settings = EngineConfig(
        kg_path=TOY_KG,
        store="cheetah",
        cheetah_host=cheetah_server.host,
        cheetah_port=cheetah_server.port,
        cheetah_database="t-reuse",
    )
    with open_store(settings, kg) as store:
        assert store.info().content_hash == kg.content_hash()
        store._conn  # noqa: B018 - connected
    loads = []
    original = cheetah.CheetahGraphStore.load
    try:
        cheetah.CheetahGraphStore.load = lambda self, g: loads.append(g) or original(self, g)
        with open_store(settings, kg):
            pass
    finally:
        cheetah.CheetahGraphStore.load = original
    assert loads == []  # same content hash: no reload


@pytest.mark.cheetah
def test_open_store_private_server(tmp_path):
    pytest.importorskip("cheetah_db")
    if not paths.cheetah_server_path().is_file():
        pytest.skip("cheetah-server not built")
    kg = load_kg(TOY_KG)
    with open_store(EngineConfig(kg_path=TOY_KG, store="cheetah"), kg, workdir=tmp_path) as st:
        assert st.info().kg_id == kg.id
    assert (tmp_path / "cheetah").is_dir()


@pytest.mark.cheetah
def test_training_reset_always_clears_only_the_reserved_database(cheetah_server, tmp_path):
    from ragdoll.finetune.train import TRAIN_DATABASE, reset_training_database

    kg = load_kg(TOY_KG)
    host, port = cheetah_server.host, cheetah_server.port
    with cheetah.CheetahGraphStore(host, port, "t-serving") as serving:
        serving.load(kg)
        for _ in range(2):
            with cheetah.CheetahGraphStore(host, port, TRAIN_DATABASE) as scratch:
                scratch.load(kg)
                assert scratch.nodes(["f-kaltra-hq"])
            report = reset_training_database(port, tmp_path)
            assert report == {"database": TRAIN_DATABASE, "private": False, "reset": True}
            with cheetah.CheetahGraphStore(host, port, TRAIN_DATABASE) as cleared:
                assert cleared.info() is None and not cleared.nodes(["f-kaltra-hq"])
            assert serving.info() is not None and serving.nodes(["f-kaltra-hq"])


@pytest.mark.cheetah
def test_guided_plans_match_memory_and_cheetah(stores):
    from ragdoll.backends.gguf import Completion
    from ragdoll.config import PlanningConfig
    from ragdoll.engine.planner import Planner
    from ragdoll.engine.query import QueryRunner

    _, memory, ch = stores

    def exchange(store):
        replies = iter(
            [
                '{"action":"query","note":"Check the maker.","queries":[{"op":"about","entity":"e-kaltra"}]}',
                (
                    '{"action":"query","note":"Ignore the headquarters.","discard":["f-kaltra-hq"],'
                    '"queries":[{"op":"get","ids":["f-kaltra-hq"]}]}'
                ),
                '{"action":"answer","note":"The year is available."}',
            ]
        )

        def chat(messages):
            text = next(replies)
            return Completion(text, None, text, "", 1, 1, "stop")

        planner = Planner(
            Retriever(store, RetrievalConfig()), chat, PlanningConfig(guided=True, max_rounds=4)
        )
        result = planner.plan(
            "When was the maker founded?", ["f-zorvex7-maker"], QueryRunner(store)
        )
        assert not any(r["errors"] for r in result.rounds)
        assert len(result.rounds) == 3 and result.rounds[1]["discarded"] == ["f-kaltra-hq"]
        assert "f-kaltra-founded" in result.items and "f-kaltra-hq" not in result.items
        return result.items, result.rounds

    assert exchange(memory) == exchange(ch)


@pytest.mark.cheetah
def test_focused_translation_and_search_on_both_stores(stores, monkeypatch, tmp_path):
    from ragdoll.engine import retrieval, words
    from ragdoll.lexicon import Lexicon

    lexicon = Lexicon()
    lexicon.add("unit-n", "eng", "weight")
    lexicon.add("unit-n", "ita", "peso")
    for module in (retrieval, words):
        monkeypatch.setattr(module, "load_lexicon", lambda directory: lexicon)
    settings = RetrievalConfig(wordnet_dir=tmp_path, query_language="ita", focus=True, hops=5)
    for each in stores[1:]:
        words.teach(each, stores[0], settings)
        retriever = Retriever(each, settings)
        result = retriever.retrieve("Qual è il peso di Zorvex-7 relief valve?")
        assert result.items == ("f-zorvex7-weight",)
        assert "f-zorvex7-maker" in result.pruned
        assert retriever.retrieve("peso").items[0] == "f-zorvex7-weight"


@pytest.mark.cheetah
def test_unicode_search_preserves_spelling_and_combining_marks(cheetah_server):
    from ragdoll.engine.query import QueryRunner, Search
    from ragdoll.knowledge import Chunk, KnowledgeGraph, Source

    kg = KnowledgeGraph(
        id="g",
        version="1",
        sources=(Source("s", "Notes", "Apache-2.0"),),
        chunks=tuple(
            Chunk(f"c{i}", "s", word)
            for i, word in enumerate(("cafe\u0301", "cafe", "हिन्दी", "Łódź", "が", "か"))
        ),
    )
    with cheetah.CheetahGraphStore(
        cheetah_server.host, cheetah_server.port, "unicode-search"
    ) as ch:
        ch.load(kg)
        memory = MemoryGraphStore(kg)
        for word, expected in (
            ("cafe", ("c1", "c0")),
            ("CAFÉ", ("c0", "c1")),
            ("cafe\u0301", ("c0", "c1")),
            ("हिन्दी", ("c2",)),
            ("lodz", ("c3",)),
            ("が", ("c4",)),
            ("か", ("c5",)),
        ):
            for backend in (memory, ch):
                assert QueryRunner(backend).run(Search(word)).ids == expected
        assert ch.nodes(["c0"]) == memory.nodes(["c0"])


@pytest.mark.cheetah
def test_complete_chunks_matches_training_search_across_sessions(cheetah_server, monkeypatch):
    from ragdoll.knowledge import Chunk, KnowledgeGraph, Source

    prefix = " ".join(f"prefix{i}" for i in range(90))
    kg = KnowledgeGraph(
        id="g",
        version="1",
        sources=(Source("s", "Notes", "Apache-2.0"),),
        chunks=(
            Chunk("c0", "s", f"river {prefix} café river river"),
            Chunk("c1", "s", f"river {prefix} brook"),
            Chunk("c2", "s", f"cafe {prefix} cafe"),
        ),
    )
    memory = MemoryGraphStore(kg)
    address = cheetah_server.host, cheetah_server.port, "complete-chunks"
    settings = EngineConfig(
        kg_path=TOY_KG,
        store="cheetah",
        cheetah_host=address[0],
        cheetah_port=address[1],
        cheetah_database=address[2],
        cheetah_complete_chunks=True,
    )
    with open_store(settings, kg) as db:
        assert db.search(["brook"]) == memory.search(["brook"])
    with cheetah.CheetahGraphStore(*address) as db:
        assert db.info() is None
    with cheetah.CheetahGraphStore(*address, complete_chunks=True) as db:
        assert db.info() == memory.info()
        for query in (["river"], ["brook"], ["cafe"], ["café"], ["river", "brook"], ["riverr"]):
            assert db.search(query) == memory.search(query)
        assert not db.search(["brook"], kinds=("entity",))
        assert db.search(["river"], limit=1)[0].id == "c0"
        calls = []
        send = db._conn.send

        def record(command):
            calls.append(command.split()[:2])
            return send(command)

        monkeypatch.setattr(db._conn, "send", record)
        terms = ["missing", "brook", "river", "café", "cafe"]
        assert db.search(terms) == memory.search(terms)
        assert [c for c in calls if c[0] == "BATCH"] == [["BATCH", "PAIR_GET"], ["BATCH", "READ"]]
