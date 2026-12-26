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
* ``get``       — the records of up to :data:`MAX_IDS` ids;
* ``path``      — the facts of a shortest chain of facts linking entity ``start``
  to entity ``end`` (each fact joins its subject and its object, followed either
  way), at most ``max_hops`` facts long (:func:`shortest_path`).

* ``branch``    — the steps a procedure goes to when ``condition`` holds: the
  targets of its conditional transitions whose ``when`` text best matches
  ``condition`` (a value the condition states is compared with thresholds in
  the same unit, ``ragdoll.engine.conditions``; otherwise word overlap,
  comparison words such as "above" and "below" kept; ``ragdoll.engine.query``).

``path`` and ``branch`` are for direct callers (``/v1/query``, retrieval code); the planner does
not offer it to the model (``ragdoll.planning.PLAN_OPS``).

:func:`reference_ids` gives the result ids of the graph-structural operations
(``about``, ``neighbors``, ``get``, ``path``) on a :class:`~ragdoll.knowledge.KnowledgeGraph`
exactly as every store returns them (the store contract fixes edge order), so
dataset code can check what a planned query will find without a store.
``search`` ranking is backend-specific and ``branch`` matching lives in the
engine; neither has a reference here.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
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
#: Most facts in a ``path``.
MAX_PATH_HOPS = 5
#: Most entities one ``path`` query visits before it gives up (``truncated``).
MAX_PATH_ENTITIES = 256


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


@dataclass(frozen=True)
class FindPath:
    """The facts of a shortest fact chain from entity ``start`` to entity ``end``."""

    op: ClassVar[str] = "path"
    start: str
    end: str
    max_hops: int = 3

    def __post_init__(self) -> None:
        _check_id(self.start, "start")
        _check_id(self.end, "end")
        _check(self.start != self.end, "start and end must differ")
        _check(
            isinstance(self.max_hops, int)
            and not isinstance(self.max_hops, bool)
            and 1 <= self.max_hops <= MAX_PATH_HOPS,
            f"max_hops must be an integer in [1, {MAX_PATH_HOPS}], got {self.max_hops!r}",
        )


@dataclass(frozen=True)
class Branch:
    """Targets of ``procedure``'s conditional transitions that best match ``condition``."""

    op: ClassVar[str] = "branch"
    procedure: str
    condition: str

    def __post_init__(self) -> None:
        _check_id(self.procedure, "procedure")
        _check(
            isinstance(self.condition, str) and self.condition.strip() != "",
            "condition must not be empty",
        )
        _check(len(self.condition) <= MAX_TEXT, f"condition must be at most {MAX_TEXT} characters")


Query = Search | About | Neighbors | Get | FindPath | Branch

QUERY_TYPES: dict[str, type] = {
    cls.op: cls for cls in (Search, About, Neighbors, Get, FindPath, Branch)
}

#: ``step(entity)`` → the ``(fact id, other entity)`` links of an entity, and
#: whether a limit cut them (see :func:`shortest_path`).
StepFn = Callable[[str], tuple[Sequence[tuple[str, str]], bool]]


def shortest_path(query: FindPath, step: StepFn) -> tuple[tuple[str, ...], bool]:
    """Fact ids of the first shortest chain from ``query.start`` to ``query.end``.

    Breadth first; each entity's links are followed in the order ``step``
    gives (fact id, then the other entity), and the first way an entity is
    reached is kept, so the result is the same on every store. Returns ``()``
    when no chain of at most ``max_hops`` facts exists. ``truncated`` is true
    when a link list was cut or :data:`MAX_PATH_ENTITIES` were visited: a
    shorter or any chain may then have been missed.
    """
    parent: dict[str, tuple[str, str] | None] = {query.start: None}
    frontier = [query.start]
    truncated = False
    for _hop in range(query.max_hops):
        following = []
        for entity in frontier:
            links, cut = step(entity)
            truncated = truncated or cut
            for fact, other in links:
                if other in parent:
                    continue
                if len(parent) >= MAX_PATH_ENTITIES:
                    return (), True
                parent[other] = (entity, fact)
                if other == query.end:
                    facts = []
                    node = other
                    while (link := parent[node]) is not None:
                        node, fact_id = link
                        facts.append(fact_id)
                    return tuple(reversed(facts)), truncated
                following.append(other)
        if not following:
            break
        frontier = following
    return (), truncated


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
    """Result ids and ``truncated`` of an ``about``/``neighbors``/``get``/``path`` query on ``kg``.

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
    if isinstance(query, FindPath):
        return shortest_path(query, lambda entity: kg_links(kg, entity))
    raise QueryError(f"no reference result for {query.op!r} queries")


def kg_links(kg: KnowledgeGraph, entity: str) -> tuple[list[tuple[str, str]], bool]:
    """``(fact, other entity)`` links of ``entity`` as a store returns them for ``path``.

    Facts with ``entity`` as subject, then as object (each list the first
    :data:`MAX_LIMIT` edges by fact id, as an ``about`` query reads them);
    value facts link nothing. Sorted by fact id, then the other entity.
    """
    links: list[tuple[str, str]] = []
    cut = False
    for relation, other in (("subject", "object"), ("object", "subject")):
        facts = [source for source, _ in _in_edges(kg, entity, relation)]
        cut = cut or len(facts) > MAX_LIMIT
        for fact_id in facts[:MAX_LIMIT]:
            far = getattr(kg.node(fact_id), other, None)
            if far is not None:
                links.append((fact_id, far))
    return sorted(links), cut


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
