"""Typed graph queries with validation and limits.

The only way retrieval — and, later, a fine-tuned model emitting query traces —
reads a :class:`~ragdoll.engine.store.GraphStore`. A query is a frozen
dataclass that validates itself; :func:`parse_query` builds one from JSON
(``{"op": "search", "text": "..."}``) and rejects unknown operations, unknown
keys, malformed ids and out-of-range limits with :class:`QueryError`.

Operations:

* ``search``    — nodes whose text matches ``text`` (``kinds``, ``limit``);
* ``about``     — items whose ``subject`` (or ``object``) is ``entity``,
  optionally only facts with ``predicate``;
* ``neighbors`` — typed edges around ``node`` (``relation``, ``direction``);
* ``get``       — the records of up to :data:`MAX_IDS` ids.

A :class:`QueryRunner` executes queries against a store under a
:class:`QueryBudget` (queries and nodes touched per request) and keeps a trace
of what ran. Exhausting the budget raises :class:`BudgetExceeded`; nothing is
silently truncated except by a query's own ``limit``, which its result reports
as ``truncated``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ragdoll.engine.store import (
    DIRECTIONS,
    ITEM_KINDS,
    NODE_KINDS,
    RELATIONS,
    GraphStore,
    NodeRecord,
)
from ragdoll.engine.text import terms
from ragdoll.knowledge import ID_RE

#: Largest ``limit`` any query may ask for.
MAX_LIMIT = 64
#: Most ids one ``get`` may name.
MAX_IDS = 64
#: Longest ``search`` text, in characters.
MAX_TEXT = 1000
#: Most query terms sent to the store (cheetah's GRAPH_RECALL seed cap).
MAX_TERMS = 32


class QueryError(ValueError):
    """A query is malformed or out of bounds."""


class BudgetExceeded(QueryError):
    """A request ran more queries or touched more nodes than its budget allows."""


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


@dataclass(frozen=True)
class QueryResult:
    """What a query returned: node ids (best first for ``search``) and their scores.

    ``edges`` is filled by ``neighbors``, ``records`` by ``get`` (not part of
    the JSON trace); ``truncated`` means the query's ``limit`` cut the answer.
    """

    query: Query
    ids: tuple[str, ...]
    scores: tuple[float, ...] = ()
    edges: tuple[tuple[str, str, str], ...] = ()
    truncated: bool = False
    records: Mapping[str, NodeRecord] = field(default_factory=dict, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"query": query_to_dict(self.query), "ids": list(self.ids)}
        if self.scores:
            data["scores"] = list(self.scores)
        if self.edges:
            data["edges"] = [list(e) for e in self.edges]
        if self.truncated:
            data["truncated"] = True
        return data


@dataclass
class QueryBudget:
    """Per-request ceilings: queries run and nodes returned or read."""

    max_queries: int = 64
    max_nodes: int = 2048
    queries: int = 0
    nodes: int = 0

    def charge(self, queries: int = 0, nodes: int = 0) -> None:
        self.queries += queries
        self.nodes += nodes
        if self.queries > self.max_queries:
            raise BudgetExceeded(f"query budget exhausted ({self.max_queries} queries)")
        if self.nodes > self.max_nodes:
            raise BudgetExceeded(f"node budget exhausted ({self.max_nodes} nodes)")


@dataclass
class QueryRunner:
    """Runs queries against ``store`` under ``budget``, recording a trace."""

    store: GraphStore
    budget: QueryBudget = field(default_factory=QueryBudget)
    trace: list[QueryResult] = field(default_factory=list)

    def run(self, query: Query) -> QueryResult:
        self.budget.charge(queries=1)
        if isinstance(query, Search):
            result = self._search(query)
        elif isinstance(query, About):
            result = self._about(query)
        elif isinstance(query, Neighbors):
            result = self._neighbors(query)
        elif isinstance(query, Get):
            found = self.store.nodes(query.ids)
            result = QueryResult(query, tuple(i for i in query.ids if i in found), records=found)
        else:  # pragma: no cover - the Query union is closed
            raise QueryError(f"unknown query {query!r}")
        self.budget.charge(nodes=len(result.ids))
        self.trace.append(result)
        return result

    def _search(self, query: Search) -> QueryResult:
        query_terms = terms(query.text)[:MAX_TERMS]
        hits = self.store.search(query_terms, kinds=query.kinds, limit=query.limit + 1)
        shown = hits[: query.limit]
        return QueryResult(
            query,
            tuple(h.id for h in shown),
            tuple(h.score for h in shown),
            truncated=len(hits) > query.limit,
        )

    def _about(self, query: About) -> QueryResult:
        # One more edge than asked tells a full page from a cut one.
        edges = self.store.edges(
            query.entity, direction="in", relation=query.relation, limit=MAX_LIMIT + 1
        )
        ids = [e.source for e in edges]
        if query.predicate is not None:
            self.budget.charge(nodes=len(ids))
            records = self.store.nodes(ids)
            wanted = query.predicate.strip().lower()
            ids = [i for i in ids if i in records and records[i].data.get("predicate") == wanted]
        cut = len(ids) > query.limit or len(edges) > MAX_LIMIT
        return QueryResult(query, tuple(ids[: query.limit]), truncated=cut)

    def _neighbors(self, query: Neighbors) -> QueryResult:
        edges = self.store.edges(
            query.node, direction=query.direction, relation=query.relation, limit=query.limit + 1
        )
        shown = edges[: query.limit]
        far = [e.target if query.direction == "out" else e.source for e in shown]
        return QueryResult(
            query,
            tuple(far),
            edges=tuple((e.source, e.relation, e.target) for e in shown),
            truncated=len(edges) > query.limit,
        )


def run_queries(store: GraphStore, queries: Sequence[Mapping[str, Any]]) -> list[QueryResult]:
    """Parse and run JSON queries in order under one default budget."""
    runner = QueryRunner(store)
    return [runner.run(parse_query(q)) for q in queries]
