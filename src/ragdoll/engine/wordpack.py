"""The word file: which words mean the same, in English, Italian and Spanish.

One SQLite file built once from two open dictionaries and shipped next to a
model, so every graph store can be taught from it (:mod:`ragdoll.engine.words`):

* **Wiktionary**, through the machine-readable extracts of kaikki.org:
  translations, synonyms and inflected forms (``inhabitants``, ``pesaba``);
* **WordNet** with the Italian and Spanish wordnets, at a tenth of the weight.

Wiktionary is CC BY-SA, so the whole file is (:data:`LICENCE`), separately from
the model it accompanies. Its ``meta`` table carries sources and notices.

Two steps, no network access of their own::

    curl ... | gunzip -c | python -m ragdoll.engine.wordpack extract --out EXTRACT
    python -m ragdoll.engine.wordpack build --wiktionary EXTRACT --wordnet DIR --out words.sqlite3

``scripts/setup_env.sh --with-words`` runs both.

Tables: ``lemma`` (a dictionary word of one language), ``member`` (lemma ->
concept, with a weight), ``form`` (inflected or alternative spelling -> lemma)
and ``minor`` (grammatical words). All text is what a search makes of it
(:func:`ragdoll.engine.words.search_phrase`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import sqlite3
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Self

from ragdoll.engine.text import tokens
from ragdoll.lexicon import Lexicon, load_lexicon

WORD_PACK_VERSION = 1
LANGUAGES = ("en", "it", "es")
LICENCE = "CC-BY-SA-4.0"
WIKTIONARY_URL = "https://kaikki.org/dictionary/raw-wiktextract-data.jsonl.gz"
NOTICE = (
    "Contains material from Wiktionary (https://en.wiktionary.org, CC BY-SA 4.0 and GFDL), "
    "extracted by wiktextract and kaikki.org; Princeton WordNet 3.0 (Copyright 2006 by Princeton "
    "University, all rights reserved, provided 'as is' without warranty; "
    "https://wordnet.princeton.edu/license-and-commercial-use); MultiWordNet and the Multilingual "
    "Central Repository through the Open Multilingual Wordnet 1.4 (CC BY 3.0). The entries were "
    "selected, normalized and joined into concepts for ragdoll."
)

#: Weight of a sense by where it comes from: translation tables and English
#: glosses say what a word means, synonym lists are looser.
TRANSLATION, GLOSS, SYNONYM, WORDNET = 1.0, 1.0, 0.5, 0.1
#: How much an inflected form keeps of its lemma's meaning.
FORM = 0.9
#: The most words cheetah accepts for one concept.
MAX_WORDS = 256
#: The most forms read from one entry: Spanish verbs list hundreds with clitics.
MAX_FORMS = 80
WORDS_FILE = "words.sqlite3"
NOTICE_FILE = "words.NOTICE.txt"

_CODES = {"eng": "en", "ita": "it", "spa": "es"}

_WORD = re.compile(r"[^\W\d_]+(?:[ '-][^\W\d_]+){0,3}")
_SKIPPED_POS = frozenset(
    [
        "abbrev",
        "affix",
        "character",
        "infix",
        "interfix",
        "letter",
        "name",
        "num",
        "phrase",
        "prefix",
        "proverb",
        "punct",
        "suffix",
        "symbol",
    ]
)
_MINOR_POS = frozenset(
    ["article", "conj", "contraction", "det", "particle", "postp", "prep", "pron"]
)
_SKIPPED_TAGS = frozenset(("archaic", "dated", "misspelling", "obsolete", "rare"))
_SKIPPED_FORMS = frozenset(
    ("auxiliary", "class", "inflection-template", "romanization", "table-tags")
)


class WordPackError(ValueError):
    """The word file, or a source of it, cannot be used."""


# --- extract ---------------------------------------------------------------- #
def extract(lines: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    """The entries of :data:`LANGUAGES` in raw wiktextract data, reduced to what is used."""
    marks = tuple(f'"lang_code": "{language}"'.encode() for language in LANGUAGES)
    for line in lines:
        if not any(mark in line for mark in marks):
            continue
        entry = json.loads(line)
        if entry.get("lang_code") not in LANGUAGES or not entry.get("word"):
            continue
        yield {
            "word": entry["word"],
            "lang": entry["lang_code"],
            "pos": entry.get("pos", ""),
            "senses": [
                {
                    "gloss": (sense.get("glosses") or [""])[-1][:200],
                    "of": _words(sense.get("form_of")) + _words(sense.get("alt_of")),
                    "synonyms": _words(sense.get("synonyms")),
                    "tags": sense.get("tags", []),
                }
                for sense in entry.get("senses", [])
            ],
            "forms": [
                form["form"]
                for form in entry.get("forms", [])
                if form.get("form") and not _SKIPPED_FORMS & set(form.get("tags", []))
            ][:MAX_FORMS],
            "synonyms": [(s["word"], s.get("sense", "")) for s in _named(entry.get("synonyms"))],
            "translations": [
                (t.get("lang_code") or t.get("code"), t["word"], t.get("sense", ""))
                for t in _named(entry.get("translations"))
                if (t.get("lang_code") or t.get("code")) in LANGUAGES
            ],
        }


def _named(items: Any) -> list[dict[str, Any]]:
    return [item for item in items or () if item.get("word")]


def _words(items: Any) -> list[str]:
    return [item["word"] for item in _named(items)]


# --- build ------------------------------------------------------------------ #
Lemma = tuple[str, str]  # language, search phrase


def build(
    entries: Iterable[Mapping[str, Any]],
    lexicon: Lexicon | None,
    sources: Mapping[str, str],
    out: Path,
) -> dict[str, int]:
    """Write the word file; returns what it holds."""
    from ragdoll.engine.words import search_phrase

    phrases: dict[str, str | None] = {}

    def phrase(text: str) -> str | None:
        text = unicodedata.normalize("NFC", text).lower().replace("’", "'").strip()
        if text not in phrases:
            usable = len(text) <= 48 and _WORD.fullmatch(text)
            phrases[text] = search_phrase(text) if usable else None
        return phrases[text]

    concepts: dict[tuple[str, ...], dict[Lemma, float]] = defaultdict(dict)
    forms: dict[Lemma, set[str]] = defaultdict(set)
    minor: set[str] = set()

    def link(key: tuple[str, ...], weight: float, *words: tuple[str, str | None]) -> None:
        concepts[key].update({(lang, word): weight for lang, word in words if word})

    for entry in entries:
        language, pos = entry["lang"], entry["pos"]
        if pos in _MINOR_POS and entry["word"].islower():
            minor.update(tokens(entry["word"]) if len(tokens(entry["word"])) == 1 else ())
        word = phrase(entry["word"])
        if word is None or pos in _SKIPPED_POS:
            continue
        for number, sense in enumerate(entry["senses"]):
            for base in filter(None, map(phrase, sense["of"])):
                if base != word:
                    forms[(language, base)].add(word)
            if sense["of"] or _SKIPPED_TAGS & set(sense["tags"]):
                continue
            if language != "en":
                for meaning in _gloss_words(sense["gloss"]):
                    english = phrase(meaning)
                    if english:
                        link(("g", english, pos), GLOSS, (language, word), ("en", english))
            if sense["synonyms"]:
                others = [(language, phrase(s)) for s in sense["synonyms"]]
                link(("s", language, word, pos, str(number)), SYNONYM, (language, word), *others)
        for form in filter(None, map(phrase, entry["forms"])):
            if form != word and " " not in form:
                forms[(language, word)].add(form)
        for other, meaning in entry["synonyms"]:
            key = ("s", language, word, pos, meaning)
            link(key, SYNONYM, (language, word), (language, phrase(other)))
        for other_language, other, meaning in entry["translations"]:
            key = ("t", word, pos, meaning)
            link(key, TRANSLATION, (language, word), (other_language, phrase(other)))
    if lexicon is not None:
        for sense, by_language in lexicon.lemmas.items():
            weight = WORDNET * (1 + math.log1p(lexicon.uses.get(sense, 0)))
            names = [(_CODES[lang], phrase(n)) for lang, ns in by_language.items() for n in ns]
            link(("w", sense), weight, *names)
    return _write(concepts, forms, minor, sources, out)


def _gloss_words(gloss: str) -> list[str]:
    """The English words an Italian or Spanish entry is explained with, when it is by words."""
    parts = re.split(r"[,;]", re.sub(r"\([^)]*\)", "", gloss))
    words = [re.sub(r"^(to|a|an|the) ", "", part.strip().rstrip(".").lower()) for part in parts]
    return [word for word in words if word and len(word.split()) <= 3][:4]


def _write(
    concepts: Mapping[tuple[str, ...], Mapping[Lemma, float]],
    forms: Mapping[Lemma, set[str]],
    minor: set[str],
    sources: Mapping[str, str],
    out: Path,
) -> dict[str, int]:
    kept = [members for _, members in sorted(concepts.items()) if len({w for _, w in members}) > 1]
    ids = {lemma: i for i, lemma in enumerate(sorted({m for members in kept for m in members}))}
    norms: dict[Lemma, float] = defaultdict(float)
    for members in kept:
        # One spelling shared by two languages ("piano") is one word of a concept.
        strongest: dict[str, tuple[float, Lemma]] = {}
        for lemma, weight in sorted(members.items()):
            if weight > strongest.get(lemma[1], (0.0, lemma))[0]:
                strongest[lemma[1]] = (weight, lemma)
        for weight, lemma in strongest.values():
            norms[lemma] += weight * weight
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.unlink(missing_ok=True)
    db = sqlite3.connect(part)
    try:
        db.executescript(
            """
            PRAGMA journal_mode = OFF;
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
            CREATE TABLE lemma (id INTEGER PRIMARY KEY, phrase TEXT NOT NULL, square REAL NOT NULL);
            CREATE TABLE member (lemma INTEGER, concept INTEGER, weight REAL NOT NULL,
                                 PRIMARY KEY (lemma, concept)) WITHOUT ROWID;
            CREATE TABLE form (lemma INTEGER, phrase TEXT, PRIMARY KEY (lemma, phrase)) WITHOUT ROWID;
            CREATE TABLE minor (word TEXT PRIMARY KEY) WITHOUT ROWID;
            """
        )
        db.executemany(
            "INSERT INTO lemma VALUES (?, ?, ?)",
            ((i, lemma[1], round(norms[lemma], 4)) for lemma, i in ids.items()),
        )
        db.executemany(
            "INSERT INTO member VALUES (?, ?, ?)",
            sorted((ids[m], c, round(w, 4)) for c, ms in enumerate(kept) for m, w in ms.items()),
        )
        db.executemany(
            "INSERT INTO form VALUES (?, ?)",
            sorted((ids[lemma], f) for lemma, fs in forms.items() if lemma in ids for f in fs),
        )
        db.executemany("INSERT INTO minor VALUES (?)", ((word,) for word in sorted(minor)))
        db.executescript(
            """
            CREATE INDEX lemma_phrase ON lemma (phrase);
            CREATE INDEX member_concept ON member (concept);
            CREATE INDEX form_phrase ON form (phrase);
            """
        )
        counts = {
            "concepts": len(kept),
            "lemmas": len(ids),
            "forms": db.execute("SELECT COUNT(*) FROM form").fetchone()[0],
            "minor": len(minor),
        }
        meta = {
            "version": str(WORD_PACK_VERSION),
            "licence": LICENCE,
            "notice": NOTICE,
            "languages": ",".join(LANGUAGES),
            "sources": json.dumps(dict(sources), sort_keys=True),
            "counts": json.dumps(counts),
        }
        db.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
        db.commit()
        db.execute("VACUUM")
    finally:
        db.close()
    part.replace(out)
    return counts


# --- read ------------------------------------------------------------------- #
class WordPack:
    """A word file opened for reading."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise WordPackError(f"{path}: no such word file (scripts/setup_env.sh --with-words)")
        self.path = path
        self._db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            self.meta: dict[str, str] = dict(self._db.execute("SELECT key, value FROM meta"))
        except sqlite3.DatabaseError as exc:
            self._db.close()
            raise WordPackError(f"{path}: not a word file ({exc})") from exc
        if self.meta.get("version") != str(WORD_PACK_VERSION):
            found = self.meta.get("version")
            self._db.close()
            raise WordPackError(f"{path}: word file version {found}, need {WORD_PACK_VERSION}")

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def minor_words(self) -> frozenset[str]:
        return frozenset(word for (word,) in self._db.execute("SELECT word FROM minor"))

    def concepts(
        self, vocabulary: Collection[str]
    ) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
        """What to teach a store whose nodes say ``vocabulary``.

        The concepts one of those words can mean, with every word and inflected
        form that names them, and for each of these words the weight of the
        senses left out: they lead nowhere here, but they are what makes an
        ambiguous word a weak association.
        """
        db = self._db
        db.execute("CREATE TEMP TABLE IF NOT EXISTS said (word TEXT PRIMARY KEY) WITHOUT ROWID")
        db.execute("DELETE FROM said")
        db.executemany("INSERT OR IGNORE INTO said VALUES (?)", ((word,) for word in vocabulary))
        reached = {row[0] for row in db.execute("SELECT id FROM lemma JOIN said ON phrase = word")}
        reached.update(
            r[0] for r in db.execute("SELECT lemma FROM form JOIN said ON phrase = word")
        )
        # Phrases: '!' is the first character after the space.
        for lemma, phrase in db.execute(
            "SELECT id, phrase FROM said JOIN lemma ON phrase > word || ' ' AND phrase < word || '!'"
        ):
            if all(token in vocabulary for token in phrase.split()):
                reached.add(lemma)

        members: dict[int, list[tuple[int, float]]] = defaultdict(list)
        wanted = {
            c for (c,) in self._in("SELECT DISTINCT concept FROM member WHERE lemma IN", reached)
        }
        for concept, lemma, weight in self._in(
            "SELECT concept, lemma, weight FROM member WHERE concept IN", wanted
        ):
            members[concept].append((lemma, weight))
        lemmas = {lemma for row in members.values() for lemma, _ in row}
        names = dict(self._in("SELECT id, phrase FROM lemma WHERE id IN", lemmas))
        forms: dict[int, list[str]] = defaultdict(list)
        for lemma, phrase in self._in("SELECT lemma, phrase FROM form WHERE lemma IN", lemmas):
            forms[lemma].append(phrase)

        taught: dict[str, dict[str, float]] = {}
        squares: dict[str, float] = defaultdict(float)
        for concept in sorted(members):
            words: dict[str, float] = {}
            for lemma, weight in members[concept]:
                words[names[lemma]] = max(words.get(names[lemma], 0.0), weight)
            for lemma, weight in members[concept]:
                for form in forms[lemma]:
                    words[form] = max(words.get(form, 0.0), round(FORM * weight, 4))
            # Dictionary words first, then the forms the graph itself says.
            ranked = sorted(words, key=lambda w: (-words[w], w not in vocabulary, w))[:MAX_WORDS]
            if len(ranked) > 1:
                taught[f"w{concept}"] = {word: words[word] for word in ranked}
                for word in ranked:
                    squares[word] += words[word] ** 2

        totals: dict[str, float] = defaultdict(float)
        for word, square in self._in("SELECT phrase, square FROM lemma WHERE phrase IN", squares):
            totals[word] += square
        for word, square in self._in(
            "SELECT form.phrase, square FROM form JOIN lemma ON id = lemma WHERE form.phrase IN",
            squares,
        ):
            totals[word] += FORM * FORM * square
        other = {
            word: round(math.sqrt(rest), 4)
            for word, square in squares.items()
            if (rest := totals[word] - square) > 0.001
        }
        return taught, other

    def _in(self, query: str, values: Collection[Any]) -> Iterator[tuple[Any, ...]]:
        ordered = sorted(values)
        for start in range(0, len(ordered), 900):
            part = ordered[start : start + 900]
            yield from self._db.execute(f"{query} ({','.join('?' * len(part))})", part)


def ship(path: Path, directory: Path) -> dict[str, Any]:
    """Copy a word file and its notice next to a model; returns what to record."""
    with WordPack(path) as pack:
        meta = pack.meta
    shutil.copyfile(path, directory / WORDS_FILE)
    text = f"{WORDS_FILE}: {meta['licence']}\n\n{meta['notice']}\n"
    (directory / NOTICE_FILE).write_text(text, encoding="utf-8")
    return {
        "file": WORDS_FILE,
        "sha256": file_sha256(directory / WORDS_FILE),
        "version": int(meta["version"]),
        "licence": meta["licence"],
        "sources": json.loads(meta["sources"]),
    }


def read_entries(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.wordpack", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    reduce = commands.add_parser(
        "extract", help="raw wiktextract JSON Lines on stdin -> a small extract"
    )
    reduce.add_argument("--out", type=Path, required=True)
    make = commands.add_parser("build", help="extract + WordNet -> the word file")
    make.add_argument("--wiktionary", type=Path, required=True)
    make.add_argument("--wordnet", type=Path)
    make.add_argument("--out", type=Path, required=True)
    info = commands.add_parser("info", help="what a word file holds")
    info.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "extract":
            part = args.out.with_name(args.out.name + ".part")
            count = 0
            with gzip.open(part, "wt", encoding="utf-8", compresslevel=6) as handle:
                for entry in extract(sys.stdin.buffer):
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    count += 1
            if not count:
                raise WordPackError("no English, Italian or Spanish entry on stdin")
            part.replace(args.out)
            print(f"{count} entries: {args.out}")
        elif args.command == "build":
            lexicon = load_lexicon(args.wordnet) if args.wordnet else None
            sources = {
                "wiktionary": WIKTIONARY_URL,
                "wiktionary_extract_sha256": file_sha256(args.wiktionary),
            }
            if lexicon is not None:
                sources["wordnet"] = "WordNet 3.0 and OMW 1.4 (MultiWordNet, MCR)"
            counts = build(read_entries(args.wiktionary), lexicon, sources, args.out)
            print(f"{args.out}: {counts}, {args.out.stat().st_size / 1e6:.0f} MB")
        else:
            with WordPack(args.file) as pack:
                print(json.dumps({**pack.meta, "sha256": file_sha256(args.file)}, indent=2))
    except (OSError, ValueError, EOFError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
