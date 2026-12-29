"""Knowledge-graph model and its JSON file format (shared by every part).

The knowledge graph (KG) holds what the model must *retrieve* rather than
memorize. Node kinds:

    Source     a document or dataset a statement comes from, with its licence
    Entity     a thing with a type and a display name
    Fact       subject entity + predicate + either a literal value or an object entity
    Procedure  ordered, possibly branching steps (each step a node with transitions)
    Chunk      a passage of source text

Every fact, procedure and chunk cites at least one source (provenance). All ids
share one namespace and use ``[A-Za-z0-9][A-Za-z0-9._-]*``, so a citation
``[id]`` in model output identifies exactly one node.

File format (``KG_FORMAT_VERSION`` = 1), JSON::

    {"format_version": 1, "id": "toy-valves", "version": "1",
     "sources":    [{"id", "title", "licence", "uri"?}],
     "entities":   [{"id", "type", "name", "sources"?}],
     "facts":      [{"id", "subject", "predicate", "value" | "object", "sources"}],
     "procedures": [{"id", "name", "subject"?, "preconditions"?, "sources",
                     "steps": [{"id", "text", "next"?: [{"to", "when"?}]}]}],
     "chunks":     [{"id", "source", "text", "place"?, "state"?}]}

A chunk's ``place`` is ``{"lines": [first, last], "section"?, "chapter"?}``.

A step without ``next`` continues with the following step (or ends the
procedure if it is the last); ``"next": []`` ends it explicitly. Predicates are
lower-case phrases ("opening pressure"), used verbatim in prompts.

The storage backend (planned: cheetah) is an engine concern; this module is the
canonical in-memory and on-disk form that datasets and the engine exchange.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

#: Version of the KG JSON format. Bump it on incompatible changes.
KG_FORMAT_VERSION = 1

ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
#: What a fact predicate may look like: a lower-case phrase.
PREDICATE_RE = re.compile(r"[a-z0-9][a-z0-9 '()/,-]*")


class KnowledgeGraphError(ValueError):
    """A knowledge graph file or object violates the model's invariants."""


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    licence: str
    uri: str | None = None


@dataclass(frozen=True)
class Entity:
    id: str
    type: str
    name: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Fact:
    id: str
    subject: str
    predicate: str
    sources: tuple[str, ...]
    #: Literal object (e.g. "42 kPa"); exactly one of value/object is set.
    value: str | None = None
    #: Entity id of the object.
    object: str | None = None


@dataclass(frozen=True)
class Transition:
    #: Id of the next step (in the same procedure).
    to: str
    #: Condition under which this transition applies; ``None`` = unconditional.
    when: str | None = None


@dataclass(frozen=True)
class Step:
    id: str
    text: str
    #: Outgoing transitions; empty means the procedure ends after this step.
    next: tuple[Transition, ...] = ()


@dataclass(frozen=True)
class Procedure:
    id: str
    name: str
    steps: tuple[Step, ...]
    sources: tuple[str, ...]
    subject: str | None = None
    preconditions: tuple[str, ...] = ()

    def is_run(self, step_ids: Sequence[str]) -> bool:
        """Whether ``step_ids`` is one complete run: first step to an end, along transitions."""
        steps = {step.id: step for step in self.steps}
        if not step_ids or step_ids[0] != self.steps[0].id:
            return False
        for here, there in pairwise(step_ids):
            if here not in steps or there not in {t.to for t in steps[here].next}:
                return False
        last = steps.get(step_ids[-1])
        return last is not None and not last.next


@dataclass(frozen=True)
class Place:
    """Where in its document a chunk stands (``ragdoll.passages``)."""

    #: First and last line of the passage in the file, counted from 1.
    first_line: int
    last_line: int
    #: Heading of the section it stands in, e.g. ``Chapter IV. THE FLIGHT``.
    section: str | None = None
    #: Number of that chapter, when the heading has one.
    chapter: int | None = None

    def label(self) -> str:
        """``Chapter IV. THE FLIGHT, lines 1400-1412``."""
        one = self.first_line == self.last_line
        lines = f"line {self.first_line}" if one else f"lines {self.first_line}-{self.last_line}"
        return f"{self.section}, {lines}" if self.section else lines


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str
    place: Place | None = None
    #: What holds at this point of the document, written by a model while it read
    #: the document in order (``ragdoll.engine.reading``). Not text of the source.
    state: str | None = None


@dataclass(frozen=True)
class KnowledgeGraph:
    id: str
    version: str
    sources: tuple[Source, ...] = ()
    entities: tuple[Entity, ...] = ()
    facts: tuple[Fact, ...] = ()
    procedures: tuple[Procedure, ...] = ()
    chunks: tuple[Chunk, ...] = ()
    _index: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate(self)

    # -- lookup ---------------------------------------------------------------

    def node(self, node_id: str) -> Any:
        """Return the node (of any kind, including procedure steps) with this id."""
        try:
            return self._index[node_id]
        except KeyError:
            raise KeyError(f"no node {node_id!r} in knowledge graph {self.id!r}") from None

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._index

    def entity(self, entity_id: str) -> Entity:
        node = self.node(entity_id)
        if not isinstance(node, Entity):
            raise KeyError(f"{entity_id!r} is a {type(node).__name__}, not an entity")
        return node

    def facts_about(self, entity_id: str) -> tuple[Fact, ...]:
        """Facts whose subject is ``entity_id``, in file order."""
        return tuple(f for f in self.facts if f.subject == entity_id)

    def procedure_of_step(self, step_id: str) -> Procedure:
        for procedure in self.procedures:
            if any(step.id == step_id for step in procedure.steps):
                return procedure
        raise KeyError(f"no step {step_id!r} in knowledge graph {self.id!r}")

    # -- derived graphs -------------------------------------------------------

    def subgraph(self, item_ids: Iterable[str]) -> KnowledgeGraph:
        """Return the smallest valid graph holding ``item_ids`` (facts, procedures, chunks).

        Entities referenced by the items and the sources they cite are included;
        everything keeps the order of this graph.
        """
        wanted = set(item_ids)
        for item_id in wanted:
            if not isinstance(self.node(item_id), (Fact, Procedure, Chunk)):
                raise KnowledgeGraphError(f"{item_id!r} is not a fact, procedure or chunk")
        facts = tuple(f for f in self.facts if f.id in wanted)
        procedures = tuple(p for p in self.procedures if p.id in wanted)
        chunks = tuple(c for c in self.chunks if c.id in wanted)
        entity_ids = {f.subject for f in facts} | {f.object for f in facts if f.object}
        entity_ids |= {p.subject for p in procedures if p.subject}
        entities = tuple(e for e in self.entities if e.id in entity_ids)
        source_ids = {s for node in (*facts, *procedures, *entities) for s in node.sources}
        source_ids |= {c.source for c in chunks}
        sources = tuple(s for s in self.sources if s.id in source_ids)
        return KnowledgeGraph(
            id=self.id,
            version=self.version,
            sources=sources,
            entities=entities,
            facts=facts,
            procedures=procedures,
            chunks=chunks,
        )

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Canonical JSON-ready form (optional fields omitted when empty)."""
        return {
            "format_version": KG_FORMAT_VERSION,
            "id": self.id,
            "version": self.version,
            "sources": [
                _drop_empty(id=s.id, title=s.title, licence=s.licence, uri=s.uri)
                for s in self.sources
            ],
            "entities": [
                _drop_empty(id=e.id, type=e.type, name=e.name, sources=list(e.sources))
                for e in self.entities
            ],
            "facts": [
                _drop_empty(
                    id=f.id,
                    subject=f.subject,
                    predicate=f.predicate,
                    value=f.value,
                    object=f.object,
                    sources=list(f.sources),
                )
                for f in self.facts
            ],
            "procedures": [_procedure_dict(p) for p in self.procedures],
            "chunks": [_chunk_dict(c) for c in self.chunks],
        }

    def content_hash(self) -> str:
        """SHA-256 of the canonical JSON form (stable across key order and whitespace)."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KnowledgeGraph:
        """Parse the JSON form; raises :class:`KnowledgeGraphError` on any problem."""
        try:
            return _parse(data)
        except KnowledgeGraphError:
            raise
        except (KeyError, TypeError, AttributeError) as exc:
            raise KnowledgeGraphError(f"malformed knowledge graph: {exc!r}") from exc


def load_kg(path: str | Path) -> KnowledgeGraph:
    """Read a knowledge graph JSON file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeGraphError(f"{path}: cannot read knowledge graph: {exc}") from exc
    try:
        return KnowledgeGraph.from_dict(data)
    except KnowledgeGraphError as exc:
        raise KnowledgeGraphError(f"{path}: {exc}") from exc


def save_kg(kg: KnowledgeGraph, path: str | Path) -> None:
    """Write ``kg`` as indented JSON (canonical field order)."""
    Path(path).write_text(json.dumps(kg.to_dict(), indent=2, ensure_ascii=False) + "\n")


# -- parsing ------------------------------------------------------------------

_TOP_KEYS = {
    "format_version",
    "id",
    "version",
    "sources",
    "entities",
    "facts",
    "procedures",
    "chunks",
}


def _parse(data: Mapping[str, Any]) -> KnowledgeGraph:
    if not isinstance(data, Mapping):
        raise KnowledgeGraphError("knowledge graph must be a JSON object")
    _no_unknown(data, _TOP_KEYS, "knowledge graph")
    if data.get("format_version") != KG_FORMAT_VERSION:
        raise KnowledgeGraphError(
            f"format_version {data.get('format_version')!r} is not supported "
            f"(expected {KG_FORMAT_VERSION})"
        )
    return KnowledgeGraph(
        id=_str(data, "id", "knowledge graph"),
        version=_str(data, "version", "knowledge graph"),
        sources=tuple(_parse_source(d) for d in data.get("sources", [])),
        entities=tuple(_parse_entity(d) for d in data.get("entities", [])),
        facts=tuple(_parse_fact(d) for d in data.get("facts", [])),
        procedures=tuple(_parse_procedure(d) for d in data.get("procedures", [])),
        chunks=tuple(_parse_chunk(d) for d in data.get("chunks", [])),
    )


def _parse_source(d: Mapping[str, Any]) -> Source:
    _no_unknown(d, {"id", "title", "licence", "uri"}, "source")
    return Source(
        id=_str(d, "id", "source"),
        title=_str(d, "title", "source"),
        licence=_str(d, "licence", "source"),
        uri=_opt_str(d, "uri", "source"),
    )


def _parse_entity(d: Mapping[str, Any]) -> Entity:
    _no_unknown(d, {"id", "type", "name", "sources"}, "entity")
    return Entity(
        id=_str(d, "id", "entity"),
        type=_str(d, "type", "entity"),
        name=_str(d, "name", "entity"),
        sources=_strs(d, "sources", "entity"),
    )


def _parse_fact(d: Mapping[str, Any]) -> Fact:
    _no_unknown(d, {"id", "subject", "predicate", "value", "object", "sources"}, "fact")
    return Fact(
        id=_str(d, "id", "fact"),
        subject=_str(d, "subject", "fact"),
        predicate=_str(d, "predicate", "fact"),
        sources=_strs(d, "sources", "fact"),
        value=_opt_str(d, "value", "fact"),
        object=_opt_str(d, "object", "fact"),
    )


def _parse_procedure(d: Mapping[str, Any]) -> Procedure:
    _no_unknown(d, {"id", "name", "subject", "preconditions", "sources", "steps"}, "procedure")
    raw_steps = d.get("steps")
    if not isinstance(raw_steps, list):
        raise KnowledgeGraphError(f"procedure {d.get('id')!r}: steps must be a list")
    steps = []
    for i, s in enumerate(raw_steps):
        _no_unknown(s, {"id", "text", "next"}, "step")
        if "next" in s:
            if not isinstance(s["next"], list):
                raise KnowledgeGraphError(f"step {s.get('id')!r}: next must be a list")
            transitions = []
            for t in s["next"]:
                _no_unknown(t, {"to", "when"}, "transition")
                transitions.append(
                    Transition(
                        to=_str(t, "to", "transition"), when=_opt_str(t, "when", "transition")
                    )
                )
            nxt = tuple(transitions)
        elif i + 1 < len(raw_steps):
            nxt = (Transition(to=_str(raw_steps[i + 1], "id", "step")),)
        else:
            nxt = ()
        steps.append(Step(id=_str(s, "id", "step"), text=_str(s, "text", "step"), next=nxt))
    return Procedure(
        id=_str(d, "id", "procedure"),
        name=_str(d, "name", "procedure"),
        steps=tuple(steps),
        sources=_strs(d, "sources", "procedure"),
        subject=_opt_str(d, "subject", "procedure"),
        preconditions=_strs(d, "preconditions", "procedure"),
    )


def _parse_chunk(d: Mapping[str, Any]) -> Chunk:
    _no_unknown(d, {"id", "source", "text", "place", "state"}, "chunk")
    return Chunk(
        id=_str(d, "id", "chunk"),
        source=_str(d, "source", "chunk"),
        text=_str(d, "text", "chunk"),
        place=None if d.get("place") is None else _parse_place(d["place"], d.get("id")),
        state=_opt_str(d, "state", "chunk"),
    )


def _parse_place(d: Any, chunk_id: Any) -> Place:
    where = f"chunk {chunk_id!r}: place"
    _no_unknown(d, {"lines", "section", "chapter"}, where)
    lines, chapter = d.get("lines"), d.get("chapter")
    if (
        not isinstance(lines, (list, tuple))
        or len(lines) != 2
        or not all(type(n) is int for n in lines)
    ):
        raise KnowledgeGraphError(f"{where}: lines must be [first, last]")
    if chapter is not None and type(chapter) is not int:
        raise KnowledgeGraphError(f"{where}: chapter must be an integer")
    return Place(lines[0], lines[1], _opt_str(d, "section", where), chapter)


def _no_unknown(d: Any, allowed: set[str], what: str) -> None:
    if not isinstance(d, Mapping):
        raise KnowledgeGraphError(f"{what} must be a JSON object, got {type(d).__name__}")
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise KnowledgeGraphError(f"{what} {d.get('id')!r}: unknown key(s): {', '.join(unknown)}")


def _str(d: Mapping[str, Any], key: str, what: str) -> str:
    value = d.get(key)
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeGraphError(f"{what} {d.get('id')!r}: {key} must be a non-empty string")
    return value


def _opt_str(d: Mapping[str, Any], key: str, what: str) -> str | None:
    return None if d.get(key) is None else _str(d, key, what)


def _strs(d: Mapping[str, Any], key: str, what: str) -> tuple[str, ...]:
    value = d.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise KnowledgeGraphError(f"{what} {d.get('id')!r}: {key} must be a list of strings")
    return tuple(value)


def _drop_empty(**fields: Any) -> dict[str, Any]:
    return {k: v for k, v in fields.items() if v not in (None, [], ())}


def _chunk_dict(c: Chunk) -> dict[str, Any]:
    entry: dict[str, Any] = {"id": c.id, "source": c.source, "text": c.text}
    if c.place is not None:
        entry["place"] = _drop_empty(
            lines=[c.place.first_line, c.place.last_line],
            section=c.place.section,
            chapter=c.place.chapter,
        )
    if c.state is not None:
        entry["state"] = c.state
    return entry


def _procedure_dict(p: Procedure) -> dict[str, Any]:
    steps = []
    for i, step in enumerate(p.steps):
        entry: dict[str, Any] = {"id": step.id, "text": step.text}
        implicit = (Transition(to=p.steps[i + 1].id),) if i + 1 < len(p.steps) else ()
        if step.next != implicit:
            entry["next"] = [_drop_empty(to=t.to, when=t.when) for t in step.next]
        steps.append(entry)
    return _drop_empty(
        id=p.id,
        name=p.name,
        subject=p.subject,
        preconditions=list(p.preconditions),
        sources=list(p.sources),
        steps=steps,
    )


# -- validation ---------------------------------------------------------------


def _validate(kg: KnowledgeGraph) -> None:
    def fail(message: str) -> None:
        raise KnowledgeGraphError(f"knowledge graph {kg.id!r}: {message}")

    index: dict[str, Any] = {}
    nodes: list[Any] = [*kg.sources, *kg.entities, *kg.facts, *kg.procedures, *kg.chunks]
    nodes += [step for p in kg.procedures for step in p.steps]
    for node in nodes:
        if not ID_RE.fullmatch(node.id):
            fail(f"invalid id {node.id!r} (allowed: letters, digits, '.', '_', '-')")
        if node.id in index:
            fail(f"duplicate id {node.id!r}")
        index[node.id] = node
    object.__setattr__(kg, "_index", index)

    def require(ref: str | None, kind: type, owner: str, what: str) -> None:
        if ref is not None and not isinstance(index.get(ref), kind):
            fail(f"{owner}: {what} {ref!r} is not a known {kind.__name__.lower()}")

    for source in kg.sources:
        if not source.licence.strip():
            fail(f"source {source.id!r} has no licence")
    for entity in kg.entities:
        for ref in entity.sources:
            require(ref, Source, f"entity {entity.id!r}", "source")
    for fact in kg.facts:
        owner = f"fact {fact.id!r}"
        require(fact.subject, Entity, owner, "subject")
        if (fact.value is None) == (fact.object is None):
            fail(f"{owner}: exactly one of value and object must be set")
        require(fact.object, Entity, owner, "object")
        if not PREDICATE_RE.fullmatch(fact.predicate):
            fail(f"{owner}: predicate {fact.predicate!r} must be a lower-case phrase")
        _require_sources(fact.sources, owner, fail, require)
    for procedure in kg.procedures:
        owner = f"procedure {procedure.id!r}"
        require(procedure.subject, Entity, owner, "subject")
        _require_sources(procedure.sources, owner, fail, require)
        _validate_steps(procedure, fail)
    for chunk in kg.chunks:
        owner = f"chunk {chunk.id!r}"
        require(chunk.source, Source, owner, "source")
        # Place and state are rendered on the chunk's one context line.
        shown = [chunk.state, chunk.place.section if chunk.place else None]
        if any(text is not None and len(text.splitlines()) != 1 for text in shown):
            fail(f"{owner}: section and state must be one non-empty line")
        if chunk.place and not 1 <= chunk.place.first_line <= chunk.place.last_line:
            fail(f"{owner}: invalid lines {chunk.place.first_line}-{chunk.place.last_line}")


def _require_sources(sources: tuple[str, ...], owner: str, fail: Any, require: Any) -> None:
    if not sources:
        fail(f"{owner}: at least one source is required")
    for ref in sources:
        require(ref, Source, owner, "source")


def _validate_steps(procedure: Procedure, fail: Any) -> None:
    owner = f"procedure {procedure.id!r}"
    if not procedure.steps:
        fail(f"{owner}: at least one step is required")
    by_id = {step.id: step for step in procedure.steps}
    for step in procedure.steps:
        for transition in step.next:
            if transition.to not in by_id:
                fail(f"{owner}: step {step.id!r} goes to unknown step {transition.to!r}")
        unconditional = [t for t in step.next if t.when is None]
        if len(step.next) > 1 and unconditional:
            fail(f"{owner}: step {step.id!r} mixes branches with an unconditional transition")
    reachable, stack = set(), [procedure.steps[0].id]
    while stack:
        current = stack.pop()
        if current not in reachable:
            reachable.add(current)
            stack.extend(t.to for t in by_id[current].next)
    unreachable = [s.id for s in procedure.steps if s.id not in reachable]
    if unreachable:
        fail(f"{owner}: unreachable step(s) {', '.join(unreachable)}")
    if not any(not by_id[s].next for s in reachable):
        fail(f"{owner}: no step ends the procedure")
