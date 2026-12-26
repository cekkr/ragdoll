from __future__ import annotations

import hashlib
from zipfile import ZipFile

import pytest

from ragdoll import lexicon
from ragdoll.config import ConfigError, RetrievalConfig
from ragdoll.lexicon import Lexicon, attribute_question, load_lexicon, translated_label


def test_verified_archives_and_pos_alignment(tmp_path, monkeypatch):
    with ZipFile(tmp_path / "wordnet.zip", "w") as archive:
        archive.writestr("wordnet/LICENSE", "fixture")
        for part in ("noun", "verb", "adj", "adv"):
            archive.writestr(
                f"wordnet/data.{part}",
                {
                    "noun": "  header\n00000001 00 n 02 weight 0 free_weight 0 000 | ignored",
                    "adj": "00000001 00 s 01 heavy(p) 0 000 | ignored",
                }.get(part, ""),
            )
    with ZipFile(tmp_path / "omw-1.4.zip", "w") as archive:
        for language, member in lexicon.MEMBERS.items():
            root = f"omw-1.4/{member}"
            archive.writestr(f"{root}/LICENSE", "fixture")
            archive.writestr(f"{root}/citation.bib", "credit")
            tag = "ita:lemma" if language == "ita" else "lemma"
            archive.writestr(
                f"{root}/wn-data-{language}.tab",
                f"00000001-n\t{tag}\tpeso\n00000001-a\t{tag}\tpesante\n00000001-n\tdef\tignore",
            )
    for name in lexicon.ARCHIVES:
        monkeypatch.setitem(
            lexicon.ARCHIVES, name, hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        )
    data = load_lexicon(tmp_path)
    assert data is load_lexicon(tmp_path)
    assert data.alternatives("Peso", "ita", "eng") == ["weight", "free weight"]
    assert data.alternatives("heavy", "eng", "spa") == ["pesante"]
    assert translated_label(data, "Peso", "spa", "eng") == "weight"
    assert translated_label(data, "pesante", "ita", "eng") is None
    assert translated_label(data, "fiume", "ita", "eng") is None
    (tmp_path / "wordnet.zip").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_lexicon(tmp_path)


def test_no_chaining_across_homonyms_and_bounded_expansion():
    data = Lexicon()
    for sense, words in (("x", ["shore", "bank"]), ("y", ["bank", "lender"])):
        for word in words:
            data.add(sense, "eng", word)
    assert data.expand(("shore",), "eng", "eng") == ["bank"]
    for word in "abcde":
        data.add("x", "spa", word)
    assert len(data.expand(("shore",), "eng", "spa")) == 3
    assert attribute_question("¿Cuál es el peso de Atlas?", "spa") == ("Atlas", ["peso"])
    assert attribute_question("Qual è il peso di Atlas?", "ita") == ("Atlas", ["peso"])
    with pytest.raises(ConfigError):
        RetrievalConfig(query_language="fra")
    with pytest.raises(ConfigError):
        RetrievalConfig(query_language="ita")


def test_exact_label_requires_unambiguous_noun_pair_or_reviewed_alignment():
    data = Lexicon()
    data.add("1-n", "ita", "riva")
    data.add("1-n", "eng", "shore")
    assert translated_label(data, "riva", "ita", "eng") == "shore"
    data.add("2-n", "eng", "shore")
    assert translated_label(data, "riva", "ita", "eng") is None
    data.add("1-n", "eng", "bank")
    assert translated_label(data, "riva", "ita", "eng") is None


def test_prefer_verified_translation_over_incidental_senses():
    data = Lexicon()
    for sense, word in (("x-n", "flow"), ("y-n", "river")):
        data.add(sense, "eng", word)
        data.add(sense, "spa", "río")
    assert data.expand(("río",), "spa", "eng") == ["river"]
