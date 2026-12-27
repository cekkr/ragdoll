from __future__ import annotations

import gzip
import io
import json
import math
import sqlite3
from types import SimpleNamespace

import pytest

from ragdoll import paths
from ragdoll.config import ConfigError, RetrievalConfig
from ragdoll.engine import wordpack
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.engine.wordpack import WordPack, WordPackError, build, extract, ship
from ragdoll.engine.words import MINOR, WordConcepts, teach
from ragdoll.knowledge import load_kg
from ragdoll.lexicon import Lexicon

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


def raw(word, lang="en", pos="noun", senses=({"glosses": ["-"]},), **more) -> dict:
    return {"word": word, "lang_code": lang, "pos": pos, "senses": list(senses), **more}


#: Hand-written entries in the layout of wiktextract; not copied from Wiktionary.
RAW = [
    raw(
        "weight",
        translations=[
            {"lang_code": "it", "word": "peso", "sense": "heaviness"},
            {"lang_code": "es", "word": "peso", "sense": "heaviness"},
            {"lang_code": "fr", "word": "poids", "sense": "heaviness"},
        ],
        forms=[{"form": "weights", "tags": ["plural"]}, {"form": "en-noun", "tags": ["class"]}],
    ),
    raw("Peso", "es", senses=[{"glosses": ["a coin (money)"]}, {"glosses": ["coin"]}]),
    raw("pesi", "it", senses=[{"glosses": ["plural of peso"], "form_of": [{"word": "peso"}]}]),
    raw("manufacturer", synonyms=[{"word": "producer"}, {"word": "maker", "sense": "person"}]),
    raw("the", pos="article"),
    raw("la", "it", pos="article"),
    raw("thing", senses=[{"glosses": ["-"], "synonyms": [{"word": "olde"}], "tags": ["obsolete"]}]),
    raw("poids", "fr"),
]


def entries() -> list[dict]:
    lines = [json.dumps(entry).encode() + b"\n" for entry in RAW]
    return json.loads(json.dumps(list(extract(lines))))


@pytest.fixture(scope="module")
def words_file(tmp_path_factory):
    lexicon = Lexicon()
    lexicon.add("sum-n", "eng", "rated flow")
    lexicon.add("sum-n", "spa", "caudal")
    out = tmp_path_factory.mktemp("words") / "words.sqlite3"
    counts = build(entries(), lexicon, {"wiktionary": "a test"}, out)
    assert counts["minor"] == 2 and counts["forms"] == 2
    return out


def test_extract_keeps_three_languages_and_the_used_fields():
    kept = {(e["word"], e["lang"]): e for e in entries()}
    assert ("poids", "fr") not in kept and len(kept) == len(RAW) - 1
    weight = kept["weight", "en"]
    assert [t[:2] for t in weight["translations"]] == [["it", "peso"], ["es", "peso"]]
    assert weight["forms"] == ["weights"]
    assert kept["pesi", "it"]["senses"][0]["of"] == ["peso"]


def test_extract_bounds_the_forms_of_one_entry():
    many = raw("dar", "es", "verb", forms=[{"form": f"da{i}"} for i in range(500)])
    (entry,) = extract([json.dumps(many).encode()])
    assert len(entry["forms"]) == wordpack.MAX_FORMS


def test_a_graph_is_taught_what_its_words_can_mean(words_file):
    with WordPack(words_file) as pack:
        assert pack.minor_words() == {"the", "la"}
        concepts, other = pack.concepts({"weight"})
        assert list(concepts.values()) == [
            {"peso": 1.0, "weight": 1.0, "pesi": 0.9, "weights": 0.9},
        ]
        # "peso", one word in two languages, also means a coin; no node says so, but it weakens the link.
        assert other == {"peso": 1.0}
        known = WordConcepts(concepts, other)
        assert known.associates("peso", {"weight"}.__contains__) == [
            ("weight", pytest.approx(math.sqrt(1 / math.sqrt(2))))
        ]
        # An inflected form in the graph brings in its lemma; a phrase needs all its words.
        assert "peso" in set().union(*pack.concepts({"pesi"})[0].values())
        assert pack.concepts({"flow"}) == ({}, {})
        assert set(*pack.concepts({"rated", "flow"})[0].values()) == {"rated flow", "caudal"}
        assert not any("olde" in c for c in pack.concepts({"thing"})[0].values())


def test_unusable_files_are_refused(words_file, tmp_path):
    with pytest.raises(WordPackError, match="--with-words"):
        WordPack(tmp_path / "none.sqlite3")
    text = tmp_path / "text.sqlite3"
    text.write_text("not a database, but long enough to be read as one" * 40)
    with pytest.raises(WordPackError, match="not a word file"):
        WordPack(text)
    newer = tmp_path / "newer.sqlite3"
    newer.write_bytes(words_file.read_bytes())
    db = sqlite3.connect(newer)
    db.execute("UPDATE meta SET value = '99' WHERE key = 'version'")
    db.commit()
    db.close()
    with pytest.raises(WordPackError, match="version 99"):
        WordPack(newer)
    with pytest.raises(ConfigError, match="version 99"):
        kg = load_kg(TOY_KG)
        teach(MemoryGraphStore(kg), kg, RetrievalConfig(words_file=newer))


def test_ship_copies_the_file_with_its_licence(words_file, tmp_path):
    record = ship(words_file, tmp_path)
    copy = tmp_path / record["file"]
    assert copy.read_bytes() == words_file.read_bytes()
    assert record["sha256"] == wordpack.file_sha256(words_file)
    assert record["licence"] == "CC-BY-SA-4.0" and record["sources"] == {"wiktionary": "a test"}
    notice = (tmp_path / wordpack.NOTICE_FILE).read_text()
    assert "Wiktionary" in notice and "Princeton" in notice and "CC-BY-SA-4.0" in notice


def test_cli_extracts_builds_and_describes(tmp_path, monkeypatch, capsys):
    lines = b"".join(json.dumps(entry).encode() + b"\n" for entry in RAW)
    reduced, out = tmp_path / "x.jsonl.gz", tmp_path / "words.sqlite3"
    monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=io.BytesIO(lines)))
    assert wordpack.main(["extract", "--out", str(reduced)]) == 0
    with gzip.open(reduced, "rt") as handle:
        assert len(handle.readlines()) == len(RAW) - 1
    assert wordpack.main(["build", "--wiktionary", str(reduced), "--out", str(out)]) == 0
    capsys.readouterr()
    assert wordpack.main(["info", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["licence"] == "CC-BY-SA-4.0"
    monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=io.BytesIO(b"")))
    assert wordpack.main(["extract", "--out", str(tmp_path / "y.gz")]) == 2


TEXTS = ["the weight of the pump", "la pesi", "the the the", "manufacturer", "rated flow"]


def check_texts(store):
    found = store.compare("the weight", TEXTS)
    # "weight" counts 1 and "the" MINOR, on both sides.
    assert found[0].covers == pytest.approx(1, abs=1e-5)
    assert found[2].covers == pytest.approx(MINOR / (1 + MINOR), abs=1e-5)
    assert found[2].covered == pytest.approx(1, abs=1e-5)
    assert 0.4 < found[1].covers < 1 and found[3].score == 0
    assert store.compare("caudal", ["rated flow"])[0].score == pytest.approx(1, abs=1e-5)
    # Half of a phrase is not the phrase.
    assert store.compare("caudal", ["the flow"])[0].score == 0
    assert store.compare("weight", []) == []
    for bad in (("", ["weight"]), ("weight", ["..."])):
        with pytest.raises(ValueError, match="1 to 512 words"):
            store.compare(*bad)


def test_memory_store_learns_from_the_word_file(words_file):
    kg = load_kg(TOY_KG)
    store = MemoryGraphStore(kg)
    assert store.compare("peso", ["weight"])[0].score == 0
    teach(store, kg, RetrievalConfig(words_file=words_file))
    assert store.search(("pesi",)) and store.search(("producer",)) and store.search(("caudal",))
    check_texts(store)


@pytest.mark.cheetah
def test_cheetah_learns_the_same_from_the_word_file(cheetah_server, words_file, monkeypatch):
    from ragdoll.engine.cheetah import CheetahGraphStore

    kg, settings = load_kg(TOY_KG), RetrievalConfig(words_file=words_file)
    memory = MemoryGraphStore(kg)
    teach(memory, kg, settings)
    where = cheetah_server.host, cheetah_server.port, "t-wordpack"
    with CheetahGraphStore(*where) as store:
        store.load(kg)
        teach(store, kg, settings)
        check_texts(store)
        for text in (*TEXTS, "peso maker", "weights of la producer"):
            for ours, theirs in zip(
                memory.compare(text, TEXTS), store.compare(text, TEXTS), strict=True
            ):
                assert (ours.score, ours.covers, ours.covered) == pytest.approx(
                    (theirs.score, theirs.covers, theirs.covered), abs=1e-5
                )
        for query in (("pesi",), ("producer",), ("weight", "pump"), ("zorvex", "peso")):
            ours, theirs = memory.search(query, limit=64), store.search(query, limit=64)
            assert {h.id for h in ours} == {h.id for h in theirs}, query
            assert ours[0].id == theirs[0].id
        monkeypatch.setattr(store._graph, "learn_words", None)
        teach(store, kg, settings)  # known already
