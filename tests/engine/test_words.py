from __future__ import annotations

import math

import pytest

from ragdoll import paths
from ragdoll.config import RetrievalConfig
from ragdoll.engine import words
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.engine.words import WordConcepts, search_phrase, teach, wordnet_concepts
from ragdoll.knowledge import load_kg
from ragdoll.lexicon import Lexicon

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


def flat(*concepts: tuple[str, ...]) -> WordConcepts:
    return WordConcepts({str(i): dict.fromkeys(c, 1.0) for i, c in enumerate(concepts)})


def test_ambiguity_weakens_an_association():
    known = flat(("river", "fiume"), ("bank", "shore"), ("bank", "lender"), ("bank",))
    anything = lambda _: True
    assert known.associates("fiume", anything) == [("river", 1.0)]
    assert known.associates("shore", anything) == [
        ("bank", pytest.approx(math.sqrt(1 / math.sqrt(3))))
    ]
    # Two words that only share an ambiguous one are not associated.
    assert "lender" not in dict(known.associates("shore", anything))
    assert known.associates("shore", {"river"}.__contains__) == []
    assert known.associates("unknown", anything) == []


def test_a_learned_phrase_wins_over_its_words():
    known = flat(("guinea pig", "cavia"), ("pig", "maiale"))
    said = {"cavia", "maiale", "guinea"}.__contains__
    query = ("old", "guinea", "pig")
    assert known.substitutes(query, said) == {"guinea": {"cavia": 1.0}, "pig": {"cavia": 1.0}}
    assert known.substitutes(("pig", "guinea"), said) == {"pig": {"maiale": 1.0}}
    # The phrase itself needs all of its words in the graph.
    assert known.substitutes(("cavia",), said) == {"cavia": {}}


def test_a_word_the_graph_says_leans_less_on_its_synonyms():
    known = flat(("shore", "bank"), ("bank",), ("river", "fiume"))
    (loose,) = known.substitutes(("shore",), {"bank"}.__contains__)["shore"].values()
    assert loose == pytest.approx(math.sqrt(1 / math.sqrt(2)))
    said = {"bank", "shore", "river", "fiume"}.__contains__
    assert known.substitutes(("shore",), said)["shore"] == {"bank": pytest.approx(loose**4)}
    # An exact translation still counts in full.
    assert known.substitutes(("fiume",), said)["fiume"] == {"river": 1.0}


def test_only_useful_phrases_are_taught():
    assert search_phrase("Río") == "río"
    assert search_phrase("point of view") == "point view"
    for useless in ("set out", "of course", "come", "la", "phrase holding five useful words"):
        assert search_phrase(useless) is None


def test_wordnet_concepts_are_limited_to_the_graph_and_keep_ambiguity():
    lexicon = Lexicon()
    for sense, language, word in (
        ("river-n", "eng", "river"),
        ("river-n", "ita", "fiume"),
        ("flood-n", "ita", "fiume"),
        ("flood-n", "eng", "flood"),
        ("dog-n", "eng", "dog"),
    ):
        lexicon.add(sense, language, word)
    lexicon.uses["river-n"] = 9
    assert wordnet_concepts(lexicon, {"river"}) == {
        "river-n": dict.fromkeys(("river", "fiume"), round(1 + math.log(10), 4)),
        "flood-n": {"fiume": 1.0},
    }


@pytest.fixture
def lexicon(monkeypatch):
    lexicon = Lexicon()
    for sense, language, word in (
        ("unit-n", "eng", "weight"),
        ("unit-n", "ita", "peso"),
        ("company-n", "eng", "manufacturer"),
        ("company-n", "eng", "producer"),
        ("sum-n", "eng", "rated flow"),
        ("sum-n", "spa", "caudal"),
    ):
        lexicon.add(sense, language, word)
    monkeypatch.setattr(words, "load_lexicon", lambda directory: lexicon)
    return lexicon


def check_words(store, kg, tmp_path):
    """Synonyms and translations reach the same facts, and can be taken back."""
    plain, learned = RetrievalConfig(hops=0), RetrievalConfig(hops=0, wordnet_dir=tmp_path)
    before = store.search(("zorvex", "weight"), limit=5)
    assert store.search(("peso",)) == store.search(("producer",)) == []
    teach(store, kg, learned)
    teach(store, kg, learned)
    assert store.search(("zorvex", "weight"), limit=5) == before
    assert store.search(("zorvex", "peso"), limit=5) == before
    for asked, said in (("producer", ("manufacturer",)), ("caudal", ("rated", "flow"))):
        found = {hit.id for hit in store.search((asked,))}
        assert found and found == set.intersection(
            *({hit.id for hit in store.search((word,), limit=64)} for word in said)
        )
    trace = Retriever(store, plain).retrieve("manufacturer producer").trace
    assert trace[0]["query"]["text"] == "manufacturer producer"
    teach(store, kg, plain)
    assert store.search(("peso",)) == []


def test_memory_store_follows_learned_words(lexicon, tmp_path):
    kg = load_kg(TOY_KG)
    store = MemoryGraphStore(kg)
    check_words(store, kg, tmp_path)
    teach(store, kg, RetrievalConfig(wordnet_dir=tmp_path))
    store.load(kg)
    assert store.search(("peso",)) == []


@pytest.mark.cheetah
def test_cheetah_learns_the_same_words(cheetah_server, lexicon, tmp_path, monkeypatch):
    from ragdoll.engine.cheetah import CheetahGraphStore

    kg = load_kg(TOY_KG)
    memory, settings = MemoryGraphStore(kg), RetrievalConfig(wordnet_dir=tmp_path)
    where = cheetah_server.host, cheetah_server.port, "t-words"
    with CheetahGraphStore(*where) as store:
        store.load(kg)
        check_words(store, kg, tmp_path)
        teach(store, kg, settings)
        teach(memory, kg, settings)
        for asked in ("peso", "producer", "caudal", "zorvex peso", "pump producer"):
            query = asked.split()
            assert {h.id for h in store.search(query, limit=64)} == {
                h.id for h in memory.search(query, limit=64)
            }, asked
            assert store.search(query)[0].id == memory.search(query)[0].id
    # The words belong to the database: a later run finds them and teaches nothing.
    with CheetahGraphStore(*where) as store:
        monkeypatch.setattr(store._graph, "learn_words", None)
        teach(store, kg, settings)
        assert store.search(("peso",))
