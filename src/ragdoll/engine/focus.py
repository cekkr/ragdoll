"""Resolve a narrow class of explicit factual paths without any answer or gold ids."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ragdoll.config import RetrievalConfig
from ragdoll.context import ContextBundle
from ragdoll.engine.query import MAX_LIMIT, About, Get, QueryRunner, Search
from ragdoll.lexicon import Lexicon, attribute_question, canonical, translated_label


@dataclass(frozen=True)
class Link:
    predicate: str
    direction: str = "subject"
    target_type: str | None = None


def _link(clause: str) -> tuple[str, Link] | None:
    inverse = re.fullmatch(r"the (\w+) whose (.+?) is (.+)", clause)
    if inverse:
        return inverse[3], Link(inverse[2], "object", inverse[1])
    predicate, sep, entity = clause.removeprefix("the ").partition(" of ")
    return (entity, Link(predicate)) if sep and entity else None


def _steps(question: str) -> tuple[str, list[Link]] | None:
    """The typed forward/inverse clauses emitted by guided world synthesis."""
    if question.startswith("First find ") and question.endswith("?"):
        clauses = question[:-1].removeprefix("First find ").split(". ")
        if len(clauses) < 2 or not clauses[-1].startswith("What is "):
            return None
        if any(not c.startswith("Then find ") for c in clauses[1:-1]):
            return None
        clauses[-1] = clauses[-1].removeprefix("What is ")
        parts = [_link(c.removeprefix("Then find ")) for c in clauses]
        if not all(parts):
            return None
        start, first = parts[0]
        links = [first]
        for reference, link in parts[1:]:
            if not re.fullmatch(r"that \w+", reference):
                return None
            previous = links[-1]
            kind = reference[5:]
            if previous.target_type and previous.target_type != kind:
                return None
            links[-1] = Link(previous.predicate, previous.direction, kind)
            links.append(link)
        return start, links
    if " whose " in question and question.startswith("What is the ") and question.endswith("?"):
        outer = _link(question[8:-1])
        inner = _link(outer[0]) if outer else None
        if inner and inner[1].direction == "object":
            return inner[0], [inner[1], outer[1]]
    return None


def _question_path(question: str, source: str) -> tuple[str, list[Link]] | None:
    path = _steps(question) if source == "eng" else None
    if path:
        return path
    parsed = attribute_question(question, source)
    if not parsed:
        return None
    start, predicates = parsed
    return start, [Link(p) for p in predicates]


def visible_path(
    question: str, bundle: ContextBundle, settings: RetrievalConfig
) -> tuple[tuple[str, ...], bool]:
    """Return the unambiguous prefix of an explicit path and whether it ends in a value."""
    graph = bundle.graph
    # About also returns procedures for the subject. They cannot supply a
    # competing factual edge. Free-text chunks can carry conflicting evidence.
    if settings.query_language != settings.graph_language or graph.chunks:
        return (), False
    path = _question_path(question, settings.query_language)
    if not path or len(path[1]) > 5:
        return (), False
    start, links = path
    starts = [e.id for e in graph.entities if canonical(e.name) == canonical(start)]
    if len(starts) != 1:
        return (), False
    current = starts[0]
    support = []
    for index, link in enumerate(links):
        matches = [
            f
            for f in graph.facts
            if f.id in bundle.items
            and f.predicate == link.predicate
            and getattr(f, link.direction) == current
        ]
        if not matches:
            return tuple(support), False
        if len(matches) != 1 or matches[0].id in support:
            return (), False
        fact = matches[0]
        support.append(fact.id)
        if index + 1 == len(links):
            return (tuple(support), True) if fact.value is not None else ((), False)
        current = fact.object if link.direction == "subject" else fact.subject
        if not current or (link.target_type and graph.entity(current).type != link.target_type):
            return (), False
    return (), False


def resolve_path(
    question: str, settings: RetrievalConfig, runner: QueryRunner, lexicon: Lexicon | None
) -> tuple[list[str], list[str]] | None:
    """Return support and rejected siblings. Any ambiguity or truncation aborts pruning."""
    source, target = settings.query_language, settings.graph_language
    path = _question_path(question, source)
    if not path:
        return None
    start, links = path
    if not 1 <= len(links) <= min(settings.hops, settings.top_k):
        return None
    hits = runner.run(Search(start, kinds=("entity",), limit=settings.search_limit))
    if hits.truncated or not hits.ids:
        return None
    records = runner.run(Get(hits.ids)).records
    matches = [i for i in hits.ids if canonical(records[i].data["name"]) == canonical(start)]
    if len(matches) != 1:
        return None
    current = matches[0]
    support: list[str] = []
    observed: dict[str, None] = {}
    for number, link in enumerate(links):
        predicate = link.predicate
        if source != target:
            if not lexicon or not (
                translated := translated_label(lexicon, predicate, source, target)
            ):
                return None
            predicate = translated
        result = runner.run(About(current, relation=link.direction, limit=MAX_LIMIT))
        if result.truncated or not result.ids:
            return None
        observed.update(dict.fromkeys(result.ids))
        records = runner.run(Get(result.ids)).records
        matches = [i for i in result.ids if records[i].data.get("predicate") == predicate]
        if len(matches) != 1 or matches[0] in support:
            return None
        item = matches[0]
        support.append(item)
        if number + 1 == len(links):
            break
        current = records[item].data.get("object" if link.direction == "subject" else "subject")
        if not current:
            return None
        if link.target_type:
            node = runner.run(Get((current,))).records.get(current)
            if not node or node.data["type"] != link.target_type:
                return None
    return support, [i for i in observed if i not in support]
