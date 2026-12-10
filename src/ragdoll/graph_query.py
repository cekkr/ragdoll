"""Graph query language: typed, validated queries (shared contract).

The JSON queries a model emits during planning (``{"op": "about", "entity":
"e-x"}``) are part of what it is trained on, so their schema is shared: the
engine executes them (``ragdoll.engine.query.QueryRunner`` against a memory or
cheetah store) and the dataset builders write and check them in
``query_trace`` records. Neither may import the other, so the schema lives
here, next to :mod:`ragdoll.planning` (the prompt that asks for them).

A query is a frozen dataclass that validates itself; :func:`parse_query`
builds one from JSON and rejects unknown operations, unknown keys, malformed
ids and out-of-range limits with :class:`QueryError`.

Operations:

* ``search``    — nodes whose text matches ``text`` (``kinds``, ``limit``);
* ``about``     — items whose ``subject`` (or ``object``) is ``entity``,
  optionally only facts with ``predicate``;
* ``neighbors`` — typed edges around ``node`` (``relation``, ``direction``);
* ``get``       — the records of up to :data:`MAX_IDS` ids.

:func:`reference_ids` gives the result ids of the graph-structural operations
(``about``, ``neighbors``, ``get``) on a :class:`~ragdoll.knowledge.KnowledgeGraph`
exactly as every store returns them (the store contract fixes edge order), so
dataset code can check what a planned query will find without a store.
``search`` ranking is backend-specific and has no reference here.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from ragdoll.knowledge import ID_RE, KnowledgeGraph

#: Node kinds a store holds, in KG JSON order.
NODE_KINDS = ("source", "entity", "fact", "procedure", "chunk")

#: Node kinds that can be context items.
ITEM_KINDS = ("fact", "procedure", "chunk")

#: Edge types (relations) a store holds.
RELATIONS = ("subject", "object", "source")

#: Edge directions, seen from the node asked about.
DIRECTIONS = ("out", "in")

#: Largest ``limit`` any query may ask for.
MAX_LIMIT = 64
#: Most ids one ``get`` may name.
MAX_IDS = 64
#: Longest ``search`` text, in characters.
MAX_TEXT = 1000


class QueryError(ValueError):
    """A query is malformed or out of bounds."""


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise QueryError(message)


def _check_id(value: Any, what: str) -> None:
    _check(
        isinstance(value, str) and ID_RE.fullmatch(value) is not None,
        f"{what} must be a node id, got {value!r}",
    )


def _check_limit(limit: Any) -> None:
    _check(
        isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= MAX_LIMIT,
        f"limit must be an integer in [1, {MAX_LIMIT}], got {limit!r}",
    )


@dataclass(frozen=True)
class Search:
    """Nodes of ``kinds`` whose text matches ``text``."""

    op: ClassVar[str] = "search"
    text: str
    kinds: tuple[str, ...] = ITEM_KINDS
    limit: int = 16

    def __post_init__(self) -> None:
        _check(isinstance(self.text, str) and self.text.strip() != "", "text must not be empty")
        _check(len(self.text) <= MAX_TEXT, f"text must be at most {MAX_TEXT} characters")
        _check(
            bool(self.kinds) and all(k in NODE_KINDS for k in self.kinds),
            f"kinds must be a non-empty subset of {NODE_KINDS}",
        )
        _check_limit(self.limit)


@dataclass(frozen=True)
class About:
    """Items (facts, procedures) whose ``relation`` endpoint is ``entity``."""

    op: ClassVar[str] = "about"
    entity: str
    relation: str = "subject"
    predicate: str | None = None
    limit: int = 16

    def __post_init__(self) -> None:
        _check_id(self.entity, "entity")
        _check(self.relation in ("subject", "object"), "relation must be 'subject' or 'object'")
        _check(
            self.predicate is None or (isinstance(self.predicate, str) and self.predicate != ""),
            "predicate must be a non-empty string",
        )
        _check_limit(self.limit)


@dataclass(frozen=True)
class Neighbors:
    """Typed edges around ``node``."""

    op: ClassVar[str] = "neighbors"
    node: str
    relation: str | None = None
    direction: str = "out"
    limit: int = 16

    def __post_init__(self) -> None:
        _check_id(self.node, "node")
        _check(
            self.relation is None or self.relation in RELATIONS,
            f"relation must be one of {RELATIONS}",
        )
        _check(self.direction in DIRECTIONS, f"direction must be one of {DIRECTIONS}")
        _check_limit(self.limit)


@dataclass(frozen=True)
class Get:
    """The records of ``ids``."""

    op: ClassVar[str] = "get"
    ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _check(
            isinstance(self.ids, tuple) and 0 < len(self.ids) <= MAX_IDS,
            f"ids must name 1 to {MAX_IDS} nodes",
        )
        for node_id in self.ids:
            _check_id(node_id, "ids entry")


Query = Search | About | Neighbors | Get

QUERY_TYPES: dict[str, type] = {cls.op: cls for cls in (Search, About, Neighbors, Get)}


def parse_query(data: Mapping[str, Any]) -> Query:
    """Build a query from its JSON form; raises :class:`QueryError`."""
    _check(isinstance(data, Mapping), "a query must be a JSON object")
    op = data.get("op")
    _check(op in QUERY_TYPES, f"op must be one of {sorted(QUERY_TYPES)}, got {op!r}")
    cls = QUERY_TYPES[op]
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names - {"op"})
    _check(not unknown, f"{op}: unknown key(s) {unknown}")
    kwargs = {k: v for k, v in data.items() if k != "op"}
    for key in ("kinds", "ids"):
        if key in kwargs:
            _check(isinstance(kwargs[key], list), f"{op}.{key} must be an array")
            kwargs[key] = tuple(kwargs[key])
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise QueryError(f"{op}: {exc}") from exc


def query_to_dict(query: Query) -> dict[str, Any]:
    """JSON form of ``query`` (inverse of :func:`parse_query`)."""
    data: dict[str, Any] = {"op": query.op}
    for f in dataclasses.fields(query):
        value = getattr(query, f.name)
        data[f.name] = list(value) if isinstance(value, tuple) else value
    return data


def query_key(query: Query) -> str:
    """Identity of a query (two queries with the same key return the same result)."""
    return json.dumps(query_to_dict(query), sort_keys=True)


def reference_ids(kg: KnowledgeGraph, query: Query) -> tuple[tuple[str, ...], bool]:
    """Result ids and ``truncated`` of an ``about``/``neighbors``/``get`` query on ``kg``.

    Matches :class:`ragdoll.engine.query.QueryRunner` on any store holding
    ``kg`` (edges are ordered by far endpoint id, then relation). Raises
    :class:`QueryError` for ``search``.
    """
    if isinstance(query, Get):
        return tuple(i for i in query.ids if i in kg), False
    if isinstance(query, About):
        ids = [source for source, _ in _in_edges(kg, query.entity, query.relation)]
        cut_edges = len(ids) > MAX_LIMIT
        ids = ids[: MAX_LIMIT + 1]
        if query.predicate is not None:
            wanted = query.predicate.strip().lower()
            ids = [i for i in ids if getattr(kg.node(i), "predicate", None) == wanted]
        return tuple(ids[: query.limit]), len(ids) > query.limit or cut_edges
    if isinstance(query, Neighbors):
        edges = kg_edge_tuples(kg)
        if query.direction == "out":
            found = sorted((e for e in edges if e[0] == query.node), key=lambda e: (e[1], e[2]))
            far = [e[1] for e in found if query.relation is None or e[2] == query.relation]
        else:
            found = sorted((e for e in edges if e[1] == query.node), key=lambda e: (e[0], e[2]))
            far = [e[0] for e in found if query.relation is None or e[2] == query.relation]
        return tuple(far[: query.limit]), len(far) > query.limit
    raise QueryError(f"no reference result for {query.op!r} queries")


def kg_edge_tuples(kg: KnowledgeGraph) -> list[tuple[str, str, str]]:
    """Every ``(source, target, relation)`` edge, as ``ragdoll.engine.store.kg_edges``."""
    edges: list[tuple[str, str, str]] = []
    for entity in kg.entities:
        edges.extend((entity.id, s, "source") for s in entity.sources)
    for fact in kg.facts:
        edges.append((fact.id, fact.subject, "subject"))
        if fact.object is not None:
            edges.append((fact.id, fact.object, "object"))
        edges.extend((fact.id, s, "source") for s in fact.sources)
    for proc in kg.procedures:
        if proc.subject:
            edges.append((proc.id, proc.subject, "subject"))
        edges.extend((proc.id, s, "source") for s in proc.sources)
    for chunk in kg.chunks:
        edges.append((chunk.id, chunk.source, "source"))
    return edges


def _in_edges(kg: KnowledgeGraph, node: str, relation: str) -> list[tuple[str, str]]:
    return sorted((e[0], e[2]) for e in kg_edge_tuples(kg) if e[1] == node and e[2] == relation)
