"""Search text and terms for knowledge-graph nodes.

Every store backend indexes the same text, built here, and every query is
reduced to terms by the same tokenizer, so backends differ only in how they
score a term match, never in what a node "says".

Tokens are lower-cased runs of letters and digits, the same split cheetah's
term index uses (``graphRecallTokens``), so a term sent to the server is a
token the server indexed. Stop words are dropped from query terms and from the
terms a backend indexes: they match everything and, in cheetah, would use up a
node's bounded term budget.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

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
    """Lower-cased letter/digit runs of ``text``, in order, with repeats."""
    return _TOKEN_RE.findall(text.lower())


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
