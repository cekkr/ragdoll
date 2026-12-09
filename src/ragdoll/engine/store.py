"""Graph store interface and the in-memory backend.

A :class:`GraphStore` holds one knowledge graph (``ragdoll.knowledge``) as
nodes and typed edges and answers four primitive requests, which is all the
query layer (``ragdoll.engine.query``) needs:

* ``nodes(ids)`` — the stored records, in the KG JSON form of each node;
* ``edges(node, direction, relation)`` — typed edges around a node;
* ``search(terms, kinds, limit)`` — lexical candidates for query terms;
* ``info()`` — which graph (id, version, content hash) the store holds.

The graph's shape in a store is fixed here, for every backend:

* one node per source, entity, fact, procedure and chunk, under its KG id;
  procedure steps stay inside their procedure (a step is never retrieved alone);
* edges ``fact -subject-> entity``, ``fact -object-> entity``,
  ``procedure -subject-> entity`` and ``node -source-> source`` for every
  source a node cites (a chunk's own source included).

Backends: :class:`MemoryGraphStore` (this module, BM25 over
``ragdoll.engine.text.node_texts``) and ``ragdoll.engine.cheetah.CheetahGraphStore``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from ragdoll.engine.text import node_texts, terms, tokens
from ragdoll.knowledge import KG_FORMAT_VERSION, KnowledgeGraph

#: Node kinds a store holds, in KG JSON order.
NODE_KINDS = ("source", "entity", "fact", "procedure", "chunk")

#: Node kinds that can be context items.
ITEM_KINDS = ("fact", "procedure", "chunk")

#: Edge types (relations) a store holds.
RELATIONS = ("subject", "object", "source")

#: Edge directions, seen from the node asked about.
DIRECTIONS = ("out", "in")

_KG_SECTION = {kind: "entities" if kind == "entity" else f"{kind}s" for kind in NODE_KINDS}


class GraphStoreError(RuntimeError):
    """A store request failed or the store does not hold what was expected."""


@dataclass(frozen=True)
class NodeRecord:
    """One stored node: its id, kind and KG JSON form (``KnowledgeGraph.to_dict`` entry)."""

    id: str
    kind: str
    data: Mapping[str, Any]


@dataclass(frozen=True)
class Edge:
    """A typed, directed edge ``source -relation-> target``."""

    source: str
    target: str
    relation: str


@dataclass(frozen=True)
class Hit:
    """A search result: node id and backend-specific score (higher is better)."""

    id: str
    score: float


@dataclass(frozen=True)
class StoreInfo:
    """Identity of the graph a store holds."""

    kg_id: str
    version: str
    content_hash: str
    counts: Mapping[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kg_id": self.kg_id,
            "version": self.version,
            "content_hash": self.content_hash,
            "counts": dict(self.counts),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoreInfo:
        return cls(
            kg_id=data["kg_id"],
            version=data["version"],
            content_hash=data["content_hash"],
            counts=dict(data.get("counts", {})),
        )


def kg_info(kg: KnowledgeGraph) -> StoreInfo:
    data = kg.to_dict()
    return StoreInfo(
        kg_id=kg.id,
        version=kg.version,
        content_hash=kg.content_hash(),
        counts={kind: len(data[_KG_SECTION[kind]]) for kind in NODE_KINDS},
    )


def kg_node_records(kg: KnowledgeGraph) -> list[NodeRecord]:
    """Every node of ``kg`` as a :class:`NodeRecord`, in KG JSON order."""
    data = kg.to_dict()
    return [
        NodeRecord(id=entry["id"], kind=kind, data=entry)
        for kind in NODE_KINDS
        for entry in data[_KG_SECTION[kind]]
    ]


def kg_edges(kg: KnowledgeGraph) -> list[Edge]:
    """Every edge of ``kg`` in the store shape (see the module docstring)."""
    edges: list[Edge] = []
    for entity in kg.entities:
        edges.extend(Edge(entity.id, s, "source") for s in entity.sources)
    for fact in kg.facts:
        edges.append(Edge(fact.id, fact.subject, "subject"))
        if fact.object is not None:
            edges.append(Edge(fact.id, fact.object, "object"))
        edges.extend(Edge(fact.id, s, "source") for s in fact.sources)
    for proc in kg.procedures:
        if proc.subject:
            edges.append(Edge(proc.id, proc.subject, "subject"))
        edges.extend(Edge(proc.id, s, "source") for s in proc.sources)
    for chunk in kg.chunks:
        edges.append(Edge(chunk.id, chunk.source, "source"))
    return edges


class GraphStore(ABC):
    """A knowledge graph held as nodes and typed edges; see the module docstring."""

    #: Backend name, as in ``[engine] store``.
    backend: str = ""

    @abstractmethod
    def load(self, kg: KnowledgeGraph) -> None:
        """Replace the store's contents with ``kg``."""

    @abstractmethod
    def info(self) -> StoreInfo | None:
        """The graph the store holds, or ``None`` when it holds none."""

    @abstractmethod
    def nodes(self, ids: Iterable[str]) -> dict[str, NodeRecord]:
        """Records of the requested ids that exist (missing ids are omitted)."""

    @abstractmethod
    def edges(
        self,
        node_id: str,
        *,
        direction: str = "out",
        relation: str | None = None,
        limit: int = 64,
    ) -> list[Edge]:
        """Up to ``limit`` edges leaving (``out``) or entering (``in``) ``node_id``.

        Ordered by the far endpoint's id, so two backends return the same page.
        """

    @abstractmethod
    def search(
        self, query_terms: Sequence[str], *, kinds: Sequence[str] = ITEM_KINDS, limit: int = 16
    ) -> list[Hit]:
        """Up to ``limit`` nodes of ``kinds`` matching ``query_terms``, best first.

        Scores are only comparable within one result list.
        """

    def close(self) -> None:
        """Release connections; the stored graph is left as it is."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def subgraph(self, item_ids: Sequence[str]) -> KnowledgeGraph:
        """The smallest valid graph holding ``item_ids`` (see ``KnowledgeGraph.subgraph``)."""
        info = self.info()
        if info is None:
            raise GraphStoreError("the store holds no knowledge graph")
        records = self.nodes(item_ids)
        missing = [i for i in item_ids if i not in records]
        if missing:
            raise GraphStoreError(f"not in the store: {missing}")
        wrong = [i for i in item_ids if records[i].kind not in ITEM_KINDS]
        if wrong:
            raise GraphStoreError(f"not facts, procedures or chunks: {wrong}")
        entity_ids: set[str] = set()
        for record in records.values():
            entity_ids.update(
                v for k in ("subject", "object") if (v := record.data.get(k)) is not None
            )
        records.update(self.nodes(sorted(entity_ids - set(records))))
        source_ids: set[str] = set()
        for record in records.values():
            source_ids.update(record.data.get("sources", ()))
            if record.kind == "chunk":
                source_ids.add(record.data["source"])
        records.update(self.nodes(sorted(source_ids - set(records))))
        order = {item: i for i, item in enumerate(item_ids)}
        data: dict[str, Any] = {
            "format_version": KG_FORMAT_VERSION,
            "id": info.kg_id,
            "version": info.version,
        }
        for kind in NODE_KINDS:
            chosen = [r for r in records.values() if r.kind == kind]
            chosen.sort(key=lambda r: (order.get(r.id, len(order)), r.id))
            data[_KG_SECTION[kind]] = [dict(r.data) for r in chosen]
        return KnowledgeGraph.from_dict(data)


def check_edge_request(direction: str, relation: str | None, limit: int) -> None:
    if direction not in DIRECTIONS:
        raise GraphStoreError(f"direction must be one of {DIRECTIONS}, not {direction!r}")
    if relation is not None and relation not in RELATIONS:
        raise GraphStoreError(f"relation must be one of {RELATIONS}, not {relation!r}")
    if limit < 1:
        raise GraphStoreError("limit must be >= 1")


class MemoryGraphStore(GraphStore):
    """In-process store: dictionaries plus a BM25 index over node texts.

    The reference backend: no server, deterministic, and the behaviour the
    other backends are compared against.
    """

    backend = "memory"

    #: BM25 parameters (Robertson/Sparck Jones defaults).
    K1 = 1.2
    B = 0.75

    def __init__(self, kg: KnowledgeGraph | None = None) -> None:
        self._info: StoreInfo | None = None
        self._records: dict[str, NodeRecord] = {}
        self._out: dict[str, list[Edge]] = {}
        self._in: dict[str, list[Edge]] = {}
        self._postings: dict[str, dict[str, int]] = {}
        self._lengths: dict[str, int] = {}
        if kg is not None:
            self.load(kg)

    def load(self, kg: KnowledgeGraph) -> None:
        self._records = {r.id: r for r in kg_node_records(kg)}
        out: dict[str, list[Edge]] = defaultdict(list)
        into: dict[str, list[Edge]] = defaultdict(list)
        for edge in kg_edges(kg):
            out[edge.source].append(edge)
            into[edge.target].append(edge)
        self._out = {k: sorted(v, key=lambda e: (e.target, e.relation)) for k, v in out.items()}
        self._in = {k: sorted(v, key=lambda e: (e.source, e.relation)) for k, v in into.items()}
        postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._lengths = {}
        for node_id, text in node_texts(kg).items():
            keep = set(terms(text))
            counts = Counter(t for t in tokens(text) if t in keep)
            self._lengths[node_id] = sum(counts.values())
            for term, count in counts.items():
                postings[term][node_id] = count
        self._postings = dict(postings)
        self._info = kg_info(kg)

    def info(self) -> StoreInfo | None:
        return self._info

    def nodes(self, ids: Iterable[str]) -> dict[str, NodeRecord]:
        return {i: self._records[i] for i in ids if i in self._records}

    def edges(
        self,
        node_id: str,
        *,
        direction: str = "out",
        relation: str | None = None,
        limit: int = 64,
    ) -> list[Edge]:
        check_edge_request(direction, relation, limit)
        table = self._out if direction == "out" else self._in
        found = [e for e in table.get(node_id, ()) if relation is None or e.relation == relation]
        return found[:limit]

    def search(
        self, query_terms: Sequence[str], *, kinds: Sequence[str] = ITEM_KINDS, limit: int = 16
    ) -> list[Hit]:
        if not self._lengths:
            return []
        wanted = set(kinds)
        n_docs = len(self._lengths)
        average = sum(self._lengths.values()) / n_docs
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(query_terms):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for node_id, tf in postings.items():
                if self._records[node_id].kind not in wanted:
                    continue
                norm = tf + self.K1 * (1 - self.B + self.B * self._lengths[node_id] / average)
                scores[node_id] += idf * tf * (self.K1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [Hit(node_id, round(score, 6)) for node_id, score in ranked[:limit]]
