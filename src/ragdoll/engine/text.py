"""Search text and terms for knowledge-graph nodes.

Every store backend indexes the same text, built here, and every query is
reduced to terms by the same tokenizer, so backends differ only in how they
score a term match, never in what a node "says".

Tokens are lower-cased runs of letters, marks and digits, following cheetah's
term index (``textWords``), so a term sent to the server is a
token the server indexed. Stop words are dropped from query terms and from the
terms a backend indexes: they match everything and, in cheetah, would use up a
node's bounded term budget.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache

from ragdoll.knowledge import Chunk, Entity, Fact, KnowledgeGraph, Procedure, Source

_TOKEN_RE = re.compile(r"[^\W_]+")

#: English function words and question words; never useful as search terms.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only
    or other our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would
    you your yours yourself yourselves tell give list explain describe steps step
    """.split()  # noqa: SIM905 - a word block reads better than 130 quoted strings
)


def tokens(text: str) -> list[str]:
    """Keep combining marks attached to their letters and normalize search text only."""
    if text.isascii():
        return _TOKEN_RE.findall(text.lower())
    words = []
    current: list[str] = []
    for char in unicodedata.normalize("NFC", text).lower():
        if char.isalpha() or char.isdecimal():
            current.append(char)
            continue
        category = unicodedata.category(char)
        if (
            (category == "Cf" and char != "\u200b")
            or category == "Me"
            or unicodedata.name(char, "").startswith("VARIATION SELECTOR")
        ):
            continue
        if current and category.startswith("M"):
            current.append(char)
        elif current:
            words.append(unicodedata.normalize("NFC", "".join(current)))
            current.clear()
    if current:
        words.append(unicodedata.normalize("NFC", "".join(current)))
    return words


_SPELLINGS = str.maketrans(
    {
        "ß": "ss",
        "æ": "ae",
        "œ": "oe",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "þ": "th",
        "ı": "i",
        "ħ": "h",
        "ŧ": "t",
        "ς": "σ",
    }
)


@lru_cache(maxsize=8192)
def spelling_key(word: str) -> str:
    """Cheetah's textFold lookup key for a lowercase term. Keep the original in evidence."""
    if word.isascii():
        return word
    result = []
    base = ""
    for char in unicodedata.normalize("NFKD", word).lower():
        if unicodedata.category(char).startswith("M"):
            script = unicodedata.name(base, "").partition(" ")[0] if base else ""
            if script in {"LATIN", "GREEK", "HEBREW", "ARABIC"}:
                continue
            if script == "CYRILLIC" and (
                char in "\u0300\u0301" or (char == "\u0308" and base == "е")
            ):
                continue
        else:
            base = char
        result.append(char)
    return unicodedata.normalize("NFC", "".join(result).translate(_SPELLINGS))


def terms(text: str | Iterable[str]) -> tuple[str, ...]:
    """Distinct non-stop-word tokens of ``text`` (or of several texts), in first-seen order."""
    parts = [text] if isinstance(text, str) else list(text)
    seen: dict[str, None] = {}
    for part in parts:
        for token in tokens(part):
            if token not in STOPWORDS:
                seen.setdefault(token, None)
    return tuple(seen)


def node_texts(kg: KnowledgeGraph) -> dict[str, str]:
    """Searchable text of every entity, fact, procedure and chunk of ``kg``.

    A fact reads as ``<subject name> <predicate> <value or object name>``, a
    procedure as its name, subject, preconditions and steps, a chunk as its
    source title, section, reading state and text. Sources are provenance, not search targets.
    """
    names = {e.id: e.name for e in kg.entities}
    titles = {s.id: s.title for s in kg.sources}
    texts: dict[str, str] = {}
    for entity in kg.entities:
        texts[entity.id] = f"{entity.name} {entity.type}"
    for fact in kg.facts:
        target = fact.value if fact.value is not None else names[fact.object]
        texts[fact.id] = f"{names[fact.subject]} {fact.predicate} {target}"
    for proc in kg.procedures:
        parts = [proc.name]
        if proc.subject:
            parts.append(names[proc.subject])
        parts.extend(proc.preconditions)
        parts.extend(step.text for step in proc.steps)
        texts[proc.id] = " ".join(parts)
    for chunk in kg.chunks:
        # The chapter number too, so "chapter 4" finds "Chapter IV".
        place = chunk.place
        where = [place.section, place.chapter] if place else []
        parts = [titles[chunk.source], *where, chunk.state, chunk.text]
        texts[chunk.id] = " ".join(str(part) for part in parts if part)
    return texts


def node_kind(node: object) -> str:
    """Kind name of a knowledge-graph node (``source``, ``entity``, ``fact``, ...)."""
    for kind, cls in (
        ("source", Source),
        ("entity", Entity),
        ("fact", Fact),
        ("procedure", Procedure),
        ("chunk", Chunk),
    ):
        if isinstance(node, cls):
            return kind
    raise TypeError(f"not a knowledge-graph node: {node!r}")
