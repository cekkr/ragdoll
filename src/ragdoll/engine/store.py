"""Graph store interface and the in-memory backend.

A :class:`GraphStore` holds one knowledge graph (``ragdoll.knowledge``) as
nodes and typed edges and answers four primitive requests, which is all the
query layer (``ragdoll.engine.query``) needs:

* ``nodes(ids)`` — the stored records, in the KG JSON form of each node;
* ``edges(node, direction, relation)`` — typed edges around a node;
* ``search(terms, kinds, limit)`` — lexical candidates for query terms;
* ``info()`` — which graph (id, version, content hash) the store holds.

A store can also be taught which words mean the same (``learn_words``,
``ragdoll.engine.words``); ``search`` then follows them.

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
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from ragdoll.engine.text import node_texts, spelling_key, terms, tokens
from ragdoll.engine.words import Comparison, Concepts, WordConcepts
from ragdoll.graph_query import (
    DIRECTIONS,
    ITEM_KINDS,
    NODE_KINDS,
    RELATIONS,
    kg_edge_tuples,
)
from ragdoll.knowledge import KG_FORMAT_VERSION, KnowledgeGraph

# NODE_KINDS, ITEM_KINDS, RELATIONS and DIRECTIONS belong to the shared query contract
# (ragdoll.graph_query) and are re-exported here.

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
    return [Edge(source, target, relation) for source, target, relation in kg_edge_tuples(kg)]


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

    @abstractmethod
    def learn_words(
        self,
        concepts: Concepts,
        *,
        other: Mapping[str, float] | None = None,
        minor: Collection[str] = (),
    ) -> None:
        """Know exactly ``concepts`` (see ``ragdoll.engine.words``); empty forgets all.

        ``other``: per word, the weight of its senses outside ``concepts``.
        ``minor``: words that count little when texts are compared.

        ``load`` forgets them too: they were chosen for the graph it replaces.
        """

    @abstractmethod
    def compare(self, text: str, others: Sequence[str]) -> list[Comparison]:
        """How much ``text`` says the same as each of ``others``, with the learned words."""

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


#: BM25 parameters (Robertson/Sparck Jones defaults), the same for every backend.
K1 = 1.2
B = 0.75


def bm25(tf: int, df: int, n_docs: int, length: float) -> float:
    """BM25 of one term; ``length`` is the node's word count over the average one."""
    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
    return idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length))


def text_counts(kg: KnowledgeGraph) -> dict[str, Counter[str]]:
    """How often each searchable node of ``kg`` says each of its search terms."""
    counts = {}
    for node_id, text in node_texts(kg).items():
        keep = set(terms(text))
        counts[node_id] = Counter(t for t in tokens(text) if t in keep)
    return counts


class MemoryGraphStore(GraphStore):
    """In-process store: dictionaries plus a BM25 index over node texts.

    The reference backend: no server, deterministic, and the behaviour the
    other backends are compared against.
    """

    backend = "memory"

    def __init__(self, kg: KnowledgeGraph | None = None) -> None:
        self._info: StoreInfo | None = None
        self._records: dict[str, NodeRecord] = {}
        self._out: dict[str, list[Edge]] = {}
        self._in: dict[str, list[Edge]] = {}
        self._postings: dict[str, dict[str, int]] = {}
        self._spellings: dict[str, list[str]] = {}
        self._lengths: dict[str, int] = {}
        self._average = 0.0
        self._words = WordConcepts({})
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
        for node_id, counts in text_counts(kg).items():
            self._lengths[node_id] = sum(counts.values())
            for term, count in counts.items():
                postings[term][node_id] = count
        self._postings = dict(postings)
        self._spellings = {}
        for term in sorted(postings):
            if not term.isascii() and (key := spelling_key(term)) != term:
                variants = self._spellings.setdefault(key, [])
                if len(variants) < 16:  # cheetah textMaxSpellings
                    variants.append(term)
        self._average = sum(self._lengths.values()) / max(1, len(self._lengths))
        self._words = WordConcepts({})
        self._info = kg_info(kg)

    def learn_words(
        self,
        concepts: Concepts,
        *,
        other: Mapping[str, float] | None = None,
        minor: Collection[str] = (),
    ) -> None:
        self._words = WordConcepts(concepts, other, minor)

    def compare(self, text: str, others: Sequence[str]) -> list[Comparison]:
        return self._words.compare(text, others)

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
        query = list(dict.fromkeys(query_terms))
        learned = self._words.substitutes(query, self._postings.__contains__)
        scores: dict[str, float] = defaultdict(float)
        for term in query:
            best = self._lexical(term)
            for word, strength in learned.get(term, {}).items():
                for node_id, score in self._phrase(word).items():
                    best[node_id] = max(best.get(node_id, 0.0), strength * score)
            for node_id, score in best.items():
                if self._records[node_id].kind in wanted:
                    scores[node_id] += score
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [Hit(node_id, round(score, 6)) for node_id, score in ranked[:limit]]

    def _lexical(self, term: str) -> dict[str, float]:
        """One hit per node across spellings, using cheetah's lexical strength."""
        key = spelling_key(term)
        if key == term and key not in self._spellings:
            return self._bm25(term)
        variants = dict.fromkeys((term, key, *self._spellings.get(key, ())))
        matches = {}
        for word in variants:
            for node, count in self._postings.get(word, {}).items():
                matches.setdefault(node, (count, 1.0 if word == term else 0.95))
        return {
            node: strength
            * bm25(count, len(matches), len(self._lengths), self._lengths[node] / self._average)
            for node, (count, strength) in matches.items()
        }

    def _bm25(self, term: str) -> dict[str, float]:
        postings = self._postings.get(term, {})
        return {
            node_id: bm25(
                tf, len(postings), len(self._lengths), self._lengths[node_id] / self._average
            )
            for node_id, tf in postings.items()
        }

    def _phrase(self, phrase: str) -> dict[str, float]:
        """Nodes saying every word of ``phrase``, with the words' mean score."""
        words = [self._bm25(word) for word in phrase.split()]
        common = set(words[0]).intersection(*words[1:])
        return {node_id: sum(w[node_id] for w in words) / len(words) for node_id in common}
