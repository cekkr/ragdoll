"""Resolve a narrow class of explicit factual paths without any answer or gold ids."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ragdoll.config import RetrievalConfig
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


def resolve_path(
    question: str, settings: RetrievalConfig, runner: QueryRunner, lexicon: Lexicon | None
) -> tuple[list[str], list[str]] | None:
    """Return support and rejected siblings. Any ambiguity or truncation aborts pruning."""
    source, target = settings.query_language, settings.graph_language
    path = _steps(question) if source == "eng" else None
    if path:
        start, links = path
    else:
        parsed = attribute_question(question, source)
        if not parsed:
            return None
        start, predicates = parsed
        links = [Link(p) for p in predicates]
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
