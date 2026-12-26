"""Local WordNet 3.0 and aligned OMW 1.4 lemmas. Never download or unpickle data."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize
from zipfile import ZipFile

ARCHIVES = {
    "wordnet.zip": "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
    "omw-1.4.zip": "3b941e664852f3297b6040236626065796a2aaf7d7f9eec8779a3beaa1096c2d",
}
ORIGIN = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/"
LANGUAGES = {"eng": "English", "ita": "Italian", "spa": "Spanish"}
MEMBERS = {"ita": "ita", "spa": "mcr"}
LICENCE = "WordNet-3.0 AND CC-BY-3.0"


def canonical(text: str) -> str:
    return " ".join(normalize("NFC", text).casefold().replace("_", " ").split())


class Lexicon:
    """A sense index. Join only on offset AND part of speech, never transitively."""

    def __init__(self) -> None:
        self.lemmas: dict[str, dict[str, list[str]]] = {}
        self.index: dict[str, dict[str, list[str]]] = {lang: {} for lang in LANGUAGES}
        self.notices: dict[str, str] = {}

    def add(self, sense: str, language: str, text: str) -> None:
        word = canonical(text)
        if not word or not re.fullmatch(r"[^\W\d_]+(?:[ '-][^\W\d_]+){0,3}", word):
            return
        words = self.lemmas.setdefault(sense, {}).setdefault(language, [])
        if word not in words:
            words.append(word)
            self.index[language].setdefault(word, []).append(sense)

    def alternatives(self, word: str, source: str, target: str) -> list[str]:
        """Prefer translations confirmed by multiple senses, then source order."""
        word = canonical(word)
        counts: Counter[str] = Counter()
        for sense in self.index[source].get(word, ()):
            counts.update(self.lemmas[sense].get(target, ()))
        counts.pop(word, None)
        return [other for other, _ in counts.most_common()]

    def expand(self, words: tuple[str, ...], source: str, target: str) -> list[str]:
        """Bound ambiguity and search cost. Prefer matching short phrases to single words."""
        added: dict[str, None] = {}
        for width in (3, 2, 1):
            for start in range(len(words) - width + 1):
                phrase = " ".join(words[start : start + width])
                if len(phrase) < 3:
                    continue
                # Prefer a verified label to unrelated senses (río → river, not pump flow).
                exact = translated_label(self, phrase, source, target) if source != target else None
                hints = [exact] if exact else self.alternatives(phrase, source, target)[:3]
                for other in hints:
                    if other not in words:
                        added[other] = None
                        if len(added) == 12:
                            return list(added)
        return list(added)


def _read(directory: Path) -> Lexicon:
    lexicon = Lexicon()
    with ZipFile(directory / "wordnet.zip") as archive:
        lexicon.notices["Princeton WordNet 3.0"] = archive.read("wordnet/LICENSE").decode()
        for part in ("noun", "verb", "adj", "adv"):
            with archive.open(f"wordnet/data.{part}") as lines:
                for raw in lines:
                    if not raw[:1].isdigit():
                        continue
                    fields = raw.split(b"|", 1)[0].decode().split()
                    pos = "a" if fields[2] == "s" else fields[2]
                    sense = f"{fields[0]}-{pos}"
                    for word in fields[4 : 4 + 2 * int(fields[3], 16) : 2]:
                        lexicon.add(sense, "eng", re.sub(r"\((?:a|p|ip)\)$", "", word))
    with ZipFile(directory / "omw-1.4.zip") as archive:
        for language, member in MEMBERS.items():
            root = f"omw-1.4/{member}"
            lexicon.notices[member] = "\n".join(
                archive.read(f"{root}/{name}").decode() for name in ("citation.bib", "LICENSE")
            )
            with archive.open(f"{root}/wn-data-{language}.tab") as lines:
                for raw in lines:
                    fields = raw.decode().strip().split("\t")
                    if (
                        len(fields) == 3
                        and fields[1] in {"lemma", f"{language}:lemma"}
                        and fields[0] in lexicon.lemmas
                    ):
                        lexicon.add(fields[0], language, fields[2])
    return lexicon


def load_lexicon(directory: Path) -> Lexicon:
    """Avoid rebuilding for each trace. Invalidate the cache when either archive changes."""
    try:
        version = tuple((directory / name).stat().st_ctime_ns for name in ARCHIVES)
        return _verified(directory, version)
    except OSError as exc:
        raise ValueError(f"WordNet: {exc}. Run scripts/setup_env.sh --with-wordnet") from exc


@lru_cache(maxsize=1)
def _verified(directory: Path, version: tuple[int, ...]) -> Lexicon:
    for name, digest in ARCHIVES.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"WordNet checksum mismatch for {name}")
    return _read(directory)


# Common polysemous attributes whose domain meaning has been reviewed.
# Still require direct sense alignment in the pinned archives.
_LABELS = (
    ("weight", "peso", "peso"),
    ("population", "popolazione", "población"),
    ("river", "fiume", "río"),
    ("country", "paese", "país"),
    ("length", "lunghezza", "longitud"),
    ("pressure", "pressione", "presión"),
    ("manufacturer", "produttore", "fabricante"),
    ("height", "altezza", "altura"),
    ("temperature", "temperatura", "temperatura"),
    ("color", "colore", "color"),
)


def translated_label(lexicon: Lexicon, label: str, source: str, target: str) -> str | None:
    """Resolve reviewed labels or a single noun sense with only one target spelling."""
    word = canonical(label)
    senses = lexicon.index[source].get(word, ())
    if len(senses) == 1 and senses[0].endswith("-n"):
        names = lexicon.lemmas[senses[0]].get(target, ())
        if len(names) == 1 and len(lexicon.index[target][names[0]]) == 1:
            return names[0]
    for row in _LABELS:
        labels = dict(zip(LANGUAGES, row, strict=True))
        if labels[source] == word:
            other = labels[target]
            if set(senses).intersection(lexicon.index[target].get(other, ())):
                return other
    return None


def attribute_question(question: str, language: str) -> tuple[str, list[str]] | None:
    """Parse only simple attribute questions, preserving the entity spelling."""
    prefix, separator = {
        "eng": (r"what is (?:the )?", r" of (?:the )?"),
        "ita": (r"qual (?:è|e') (?:il |la |l['’])?", r" (?:di |del |della |dell['’])"),
        "spa": (r"¿?cuál es (?:el |la )?", r" (?:del |de (?:la )?)"),
    }[language]
    match = re.fullmatch(prefix + r"([^?]+)\?", question.strip(), re.IGNORECASE)
    if not match:
        return None
    *labels, entity = re.split(separator, match[1], flags=re.IGNORECASE)
    if not labels or not entity.strip():
        return None
    return entity, [canonical(label) for label in reversed(labels)]
