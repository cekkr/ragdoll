"""Running graph queries against a store, with limits and a trace.

The only way retrieval and the model's planned queries read a
:class:`~ragdoll.engine.store.GraphStore`. The query schema itself (``Search``,
``About``, ``Neighbors``, ``Get``, :func:`parse_query`, limits) is the shared
contract :mod:`ragdoll.graph_query`, re-exported here, because dataset builders
write the same queries into ``query_trace`` records.

A :class:`QueryRunner` executes queries against a store under a
:class:`QueryBudget` (queries and nodes touched per request) and keeps a trace
of what ran. Exhausting the budget raises :class:`BudgetExceeded`; nothing is
silently truncated except by a query's own ``limit``, which its result reports
as ``truncated``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ragdoll.engine.store import GraphStore, NodeRecord
from ragdoll.engine.text import terms, tokens
from ragdoll.graph_query import (
    MAX_IDS,
    MAX_LIMIT,
    MAX_TEXT,
    QUERY_TYPES,
    About,
    Branch,
    FindPath,
    Get,
    Neighbors,
    Query,
    QueryError,
    Search,
    parse_query,
    query_to_dict,
    shortest_path,
)

__all__ = [
    "MAX_IDS",
    "MAX_LIMIT",
    "MAX_TERMS",
    "MAX_TEXT",
    "QUERY_TYPES",
    "About",
    "Branch",
    "BudgetExceeded",
    "FindPath",
    "Get",
    "Neighbors",
    "Query",
    "QueryBudget",
    "QueryError",
    "QueryResult",
    "QueryRunner",
    "Search",
    "parse_query",
    "query_to_dict",
    "run_queries",
]  # fmt: skip

#: Most query terms sent to the store (cheetah's GRAPH_RECALL seed cap).
MAX_TERMS = 32

#: Words ignored when ``branch`` compares conditions. Unlike search stop words,
#: comparison and negation words ("above", "below", "not", "more") count.
CONDITION_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "be",
        "been",
        "if",
        "it",
        "its",
        "of",
        "to",
        "and",
        "when",
        "then",
    ]
)


def condition_words(text: str) -> set[str]:
    """The words ``branch`` compares: tokens without :data:`CONDITION_STOPWORDS`."""
    return {t for t in tokens(text) if t not in CONDITION_STOPWORDS}


def match_branches(record: Mapping[str, Any], condition: str) -> list[tuple[str, str, float]]:
    """``(from step, to step, score)`` of a procedure record's best-matching transitions.

    Score = share of the transition's ``when`` words found in ``condition``;
    every conditional transition with the highest score (> 0) is returned, in
    step order. ``otherwise`` matches only a condition that says "otherwise".
    """
    wanted = condition_words(condition)
    found = []
    for step in record.get("steps", ()):
        for transition in step.get("next", ()):
            when = transition.get("when")
            if not when:
                continue
            words = condition_words(when)
            score = len(words & wanted) / len(words) if words else 0.0
            if score > 0:
                found.append((step["id"], transition["to"], round(score, 4)))
    best = max((s for _, _, s in found), default=0.0)
    return [f for f in found if f[2] == best]


class BudgetExceeded(QueryError):
    """A request ran more queries or touched more nodes than its budget allows."""


@dataclass(frozen=True)
class QueryResult:
    """What a query returned: node ids (best first for ``search``) and their scores.

    ``edges`` is filled by ``neighbors`` (and by ``branch``: ``(step, "next", step)``),
    ``records`` by ``get`` (not part of the JSON trace); ``truncated`` means the
    query's ``limit`` cut the answer.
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
        elif isinstance(query, Branch):
            result = self._branch(query)
        elif isinstance(query, FindPath):
            ids, cut = shortest_path(query, self._links)
            result = QueryResult(query, ids, truncated=cut)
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

    def _branch(self, query: Branch) -> QueryResult:
        record = self.store.nodes([query.procedure]).get(query.procedure)
        if record is None or record.kind != "procedure":
            return QueryResult(query, ())
        matches = match_branches(record.data, query.condition)
        return QueryResult(
            query,
            tuple(to for _, to, _ in matches),
            tuple(score for _, _, score in matches),
            edges=tuple((here, "next", to) for here, to, _ in matches),
        )

    def _links(self, entity: str) -> tuple[list[tuple[str, str]], bool]:
        """``(fact, other entity)`` links for ``path`` (``graph_query.kg_links`` on a store)."""
        links: list[tuple[str, str]] = []
        cut = False
        for relation, other in (("subject", "object"), ("object", "subject")):
            edges = self.store.edges(entity, direction="in", relation=relation, limit=MAX_LIMIT + 1)
            cut = cut or len(edges) > MAX_LIMIT
            ids = [e.source for e in edges[:MAX_LIMIT]]
            self.budget.charge(nodes=len(ids))
            records = self.store.nodes(ids)
            links.extend(
                (i, far) for i in ids if i in records and (far := records[i].data.get(other))
            )
        return sorted(links), cut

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
