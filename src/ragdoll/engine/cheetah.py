"""cheetah backend of the graph store, and a private local cheetah server.

cheetah (``thirds/cheetah``) is a separate Go server reached over TCP through
its dependency-free Python client ``cheetah_db``, which ``scripts/setup_env.sh``
installs into the virtualenv. The client is imported lazily, so importing this
module costs nothing when the memory backend is used.

Mapping (see ``ragdoll.engine.store`` for the graph shape):

* a KG node is a cheetah graph node with the same id, label ``<kind>``, and
  props ``{"kind", "terms", "record"}`` — ``record`` is the node's KG JSON
  form, ``terms`` its search terms (``ragdoll.engine.text``) for the server's
  lexical term index; the node's search text is stored as a reference
  sentence, which the index reads too;
* an edge is a directed cheetah edge of the same type (``subject``,
  ``object``, ``source``);
* the store's identity (``StoreInfo``) is the JSON value of the pair
  ``ragdoll:kg``, and the word count of every searchable node that of
  ``ragdoll:lengths``;
* learned words are cheetah's own (``GRAPH_WORDS``); the pair ``ragdoll:words``
  holds the digest of what was taught, so a server that is still running is not
  taught again.

``search`` is ``GRAPH_RECALL`` with the query terms as free-text seeds,
``cache=off`` (the association cache learns from every recall, which would make
results depend on earlier queries) and no walk along edges: only the seeds'
own matches (``distance == 0``) count, and hydrating their neighbours took
half of the time and of the reply.

Known limit: cheetah indexes at most ~12 tokens of a node's id and labels plus
20 property tokens plus 20 reference tokens (``graphNodeIndexTokens``), so only
the first ~40 distinct terms of a long chunk are searchable; keep ingestion
chunks short or enable ``cheetah_complete_chunks`` to supplement recall with
chunk postings in the same database. The server finds which nodes each term
matches. Ragdoll scores them with BM25 (:func:`_scores`).
"""

from __future__ import annotations

import hashlib
import json
import socket
import tempfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from ragdoll import paths
from ragdoll.engine.store import (
    ITEM_KINDS,
    RELATIONS,
    Edge,
    GraphStore,
    GraphStoreError,
    Hit,
    NodeRecord,
    StoreInfo,
    bm25,
    check_edge_request,
    kg_edges,
    kg_info,
    kg_node_records,
    text_counts,
)
from ragdoll.engine.text import node_texts, spelling_key, terms
from ragdoll.engine.words import MAX_TEXTS, MINOR, Comparison, Concepts, text_tokens
from ragdoll.knowledge import KnowledgeGraph

#: Pair holding the JSON ``StoreInfo`` of the loaded graph.
INFO_KEY = "ragdoll:kg"
#: Layout 3 indexes Unicode terms and their canonical word counts.
LAYOUT = 3
#: Pair holding how many search words each node says.
LENGTHS_KEY = "ragdoll:lengths"
#: Pair holding the digest of the learned words; absent when nothing was taught.
WORDS_KEY = "ragdoll:words"

#: GRAPH_RECALL accepts at most this many seeds per call.
MAX_SEEDS = 32

_EDGE_BATCH = 256
_WORDS_BATCH = 256
_TRAITS_BATCH = 4096
#: Most nodes a single search term may match (cheetah caps candidates at 512).
_SEED_LIMIT = 512
_MAX_RECALL_LIMIT = 2048
#: An edge type ragdoll never writes: a search must not walk the graph.
_NO_RELATION = "none"


def _chunk_key(term: str) -> str:
    return "ragdoll:chunk:" + hashlib.sha256(spelling_key(term).encode()).hexdigest()


def _chunk_postings(
    kg: KnowledgeGraph, counts: dict[str, Counter[str]]
) -> dict[str, dict[str, dict[str, int]]]:
    """Supplement the first 20 property terms. Keep repeats for BM25 even in short chunks."""
    postings: dict[str, dict[str, dict[str, int]]] = {}
    for chunk in sorted(kg.chunks, key=lambda c: c.id):
        words = counts[chunk.id]
        extra = {spelling_key(w) for i, w in enumerate(words) if i >= 20 or words[w] > 1}
        for word, count in words.items():
            if spelling_key(word) in extra:
                nodes = postings.setdefault(_chunk_key(word), {})
                if len(nodes) < _SEED_LIMIT or chunk.id in nodes:
                    nodes.setdefault(chunk.id, {})[word] = count
    return postings


class CheetahUnavailableError(GraphStoreError):
    """The cheetah client or server binary is missing."""


def import_cheetah_db() -> Any:
    try:
        import cheetah_db
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise CheetahUnavailableError(
            "the cheetah_db client is not installed; run scripts/setup_env.sh "
            "(it installs thirds/cheetah/binders/python into the virtualenv)"
        ) from exc
    return cheetah_db


class CheetahGraphStore(GraphStore):
    """Graph store in one cheetah database (``database``) on ``host:port``."""

    backend = "cheetah"

    def __init__(
        self,
        host: str,
        port: int,
        database: str = "ragdoll",
        *,
        timeout: float = 30.0,
        complete_chunks: bool = False,
    ) -> None:
        cheetah_db = import_cheetah_db()
        from cheetah_db import graph, kv

        self._graph = graph
        self._kv = kv
        self._error = cheetah_db.CheetahError
        self.database = database
        self.complete_chunks = complete_chunks
        self._has_chunks: bool | None = None
        self._lengths: dict[str, int] | None = None
        #: One ``GRAPH_NODE_GET ids=…`` per 256 nodes; off after an older server refuses it.
        self._batched = hasattr(graph, "get_nodes")
        self._conn = cheetah_db.CheetahClient(host, port, database=database, timeout=timeout)
        if not self._conn.connect():
            raise GraphStoreError(
                f"cannot connect to cheetah at {host}:{port}: {self._conn.describe_failures()}"
            )

    def close(self) -> None:
        self._conn.close()

    def _call(self, what: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except self._error as exc:
            raise GraphStoreError(f"cheetah {what} failed: {exc}") from exc

    def reset(self) -> None:
        """Clear just the selected database, even if its graph hash matches."""
        self._lengths = None
        self._has_chunks = None
        response = self._call("RESET_DB", self._conn.reset_database, self.database)
        if not response.ok:
            raise GraphStoreError(f"cheetah RESET_DB {self.database} failed: {response.reason}")

    def load(self, kg: KnowledgeGraph) -> None:
        """Reset the database, then write every node, edge and the store info."""
        self.reset()
        texts = node_texts(kg)
        for record in kg_node_records(kg):
            text = texts.get(record.id)
            props = {
                "kind": record.kind,
                "terms": " ".join(terms(text)) if text else "",
                "record": record.data,
            }
            references = [{"id": record.id, "text": text}] if text else None
            self._call(
                f"GRAPH_NODE_SET {record.id}",
                self._graph.set_node,
                self._conn,
                record.id,
                labels=[record.kind],
                props=props,
                references=references,
            )
        edges = kg_edges(kg)
        for relation in RELATIONS:
            items = [{"from": e.source, "to": e.target} for e in edges if e.relation == relation]
            for start in range(0, len(items), _EDGE_BATCH):
                result = self._call(
                    "GRAPH_EDGE_SET_BATCH",
                    self._graph.edge_set_batch,
                    self._conn,
                    items[start : start + _EDGE_BATCH],
                    continue_on_error=False,
                    type=relation,
                    directed=1,
                )
                if result.get("failed"):
                    raise GraphStoreError(f"cheetah edge batch failed: {result}")
        counts = text_counts(kg)
        lengths = {node_id: words.total() for node_id, words in counts.items()}
        self._has_chunks = bool(kg.chunks)
        if self.complete_chunks and self._has_chunks:
            rows = list(_chunk_postings(kg, counts).items())
            for start in range(0, len(rows), 128):
                self._call(
                    "PAIR_PUT_BATCH chunk terms",
                    self._kv.put_json_batch,
                    self._conn,
                    rows[start : start + 128],
                )
        self._call(
            "PAIR_SET ragdoll:lengths",
            self._kv.put_json,
            self._conn,
            LENGTHS_KEY,
            lengths,
            upsert=True,
        )
        self._call(
            "PAIR_SET ragdoll:kg",
            self._kv.put_json,
            self._conn,
            INFO_KEY,
            {**kg_info(kg).to_dict(), "layout": LAYOUT, "complete_chunks": self.complete_chunks},
            upsert=True,
        )

    def learn_words(
        self,
        concepts: Concepts,
        *,
        other: Mapping[str, float] | None = None,
        minor: Collection[str] = (),
    ) -> None:
        traits = {word: {"other": weight} for word, weight in (other or {}).items()}
        for word in minor:
            traits.setdefault(word, {})["importance"] = MINOR
        digest = None
        if concepts or traits:
            canonical = json.dumps([concepts, traits], sort_keys=True, ensure_ascii=False)
            digest = hashlib.sha256(canonical.encode()).hexdigest()
        known = self._call("PAIR_GET ragdoll:words", self._kv.get_json, self._conn, WORDS_KEY)
        if known == digest:
            return
        self._call("DEL graph_words", self._graph.forget_words, self._conn, everything=True)
        rows = list(concepts.items())
        for start in range(0, len(rows), _WORDS_BATCH):
            self._call(
                "GRAPH_WORDS learn",
                self._graph.learn_words,
                self._conn,
                dict(rows[start : start + _WORDS_BATCH]),
            )
        described = list(traits.items())
        for start in range(0, len(described), _TRAITS_BATCH):
            self._call(
                "GRAPH_WORDS learn",
                self._graph.describe_words,
                self._conn,
                dict(described[start : start + _TRAITS_BATCH]),
            )
        # Last, so an interrupted lesson is taught again.
        self._call(
            "PAIR_SET ragdoll:words", self._kv.put_json, self._conn, WORDS_KEY, digest, upsert=True
        )

    def compare(self, text: str, others: Sequence[str]) -> list[Comparison]:
        text_tokens(text)
        found: list[Comparison] = []
        for start in range(0, len(others), MAX_TEXTS):
            part = list(others[start : start + MAX_TEXTS])
            for other in part:
                text_tokens(other)
            rows = self._call(
                "GRAPH_WORDS compare", self._graph.compare_texts, self._conn, text, part
            )
            found += [Comparison(r["score"], r["covers"], r["covered"]) for r in rows]
        return found

    def info(self) -> StoreInfo | None:
        data = self._call("PAIR_GET ragdoll:kg", self._kv.get_json, self._conn, INFO_KEY)
        # A graph written in an older layout counts as none, so it is loaded again.
        if (
            data is None
            or data.get("layout") != LAYOUT
            or data.get("complete_chunks", False) != self.complete_chunks
        ):
            return None
        info = StoreInfo.from_dict(data)
        self._has_chunks = bool(info.counts.get("chunk"))
        return info

    def nodes(self, ids: Iterable[str]) -> dict[str, NodeRecord]:
        wanted = list(dict.fromkeys(ids))
        if not wanted:
            return {}
        if self._batched:
            try:
                records = self._graph.get_nodes(self._conn, wanted)
            except self._error as exc:
                # A server older than GRAPH_NODE_GET ids=… reads only "id=".
                if "requires_id" not in str(exc):
                    raise GraphStoreError(f"cheetah GRAPH_NODE_GET ids failed: {exc}") from exc
                self._batched = False
            else:
                return self._node_records(wanted, records)
        records = {}
        for node_id in wanted:
            node = self._call(
                f"GRAPH_NODE_GET {node_id}", self._graph.get_node, self._conn, node_id
            )
            if node is not None:
                records[node_id] = node
        return self._node_records(wanted, records)

    def _node_records(
        self, wanted: Sequence[str], records: dict[str, Any]
    ) -> dict[str, NodeRecord]:
        found: dict[str, NodeRecord] = {}
        for node_id in wanted:
            node = records.get(node_id)
            if node is None:
                continue
            props = node.get("props") or {}
            if "record" not in props or "kind" not in props:
                raise GraphStoreError(f"cheetah node {node_id!r} was not written by ragdoll")
            found[node_id] = NodeRecord(id=node_id, kind=props["kind"], data=props["record"])
        return found

    def edges(
        self,
        node_id: str,
        *,
        direction: str = "out",
        relation: str | None = None,
        limit: int = 64,
    ) -> list[Edge]:
        check_edge_request(direction, relation, limit)
        found: list[Edge] = []
        cursor = None
        while True:
            page, cursor = self._call(
                f"GRAPH_NEIGHBORS {node_id}",
                self._graph.neighbors,
                self._conn,
                node_id,
                direction=direction,
                edge_type=relation,
                limit=min(limit, 256),
                cursor=cursor,
            )
            found.extend(Edge(e["from"], e["to"], e["type"]) for e in page)
            if cursor is None or not page:
                break
        far = (lambda e: e.target) if direction == "out" else (lambda e: e.source)
        found.sort(key=lambda e: (far(e), e.relation))
        return found[:limit]

    def search(
        self, query_terms: Sequence[str], *, kinds: Sequence[str] = ITEM_KINDS, limit: int = 16
    ) -> list[Hit]:
        seeds = list(dict.fromkeys(t for t in query_terms if t))[:MAX_SEEDS]
        if not seeds:
            return []
        protocol = import_cheetah_db().protocol
        fields = {
            "seeds": ",".join(seeds),
            # The server insists on one hop; no edge has this type and the budget
            # ends the walk at once, so only the seeds' own matches come back.
            "hops": 1,
            "direction": "out",
            "type": _NO_RELATION,
            "budget": 1,
            "precision": "0.000001",
            "limit": _MAX_RECALL_LIMIT,
            "seed_limit": _SEED_LIMIT,
            "include_seeds": 1,
            "cache": "off",
            # The seeds are the words of one text: a learned phrase may span them.
            "phrases": 1,
        }
        response = self._conn.send(protocol.build_key_value_command("GRAPH_RECALL", fields))
        if not response.ok:
            raise GraphStoreError(f"cheetah GRAPH_RECALL failed: {response.reason}")
        payload = response.payload() or {}
        lengths = self._text_lengths()
        average = sum(lengths.values()) / max(1, len(lengths))
        wanted = set(kinds)
        resolved = payload.get("seeds") or ()
        candidates = {
            a["id"]
            for a in payload.get("associations") or ()
            if wanted & set(a.get("labels") or ())
        }
        if self.complete_chunks and self._has_chunks is not False:
            # GRAPH_RECALL omits unresolved seeds. A term may occur only in
            # the unindexed tail. Suppress typo guesses on passages, since
            # the reference training store matches spellings, not fuzzy hits.
            by_term = {s["term"]: s for s in resolved}
            resolved = [by_term.get(t, {"term": t}) for t in seeds]
            chunk_ids = {
                a["id"]
                for a in payload.get("associations") or ()
                if "chunk" in (a.get("labels") or ())
            }
            keys = [_chunk_key(t) for t in seeds]
            postings = self._call("BATCH chunk terms", self._kv.get_json_batch, self._conn, keys)
            for seed, extra in zip(resolved, postings, strict=True):
                seed["matches"] = [
                    row
                    for row in seed.get("matches") or ()
                    if row["id"] not in chunk_ids or row.get("match") != "fuzzy"
                ]
                chunks = self._complete_seed(seed, extra)
                if "chunk" in wanted:
                    candidates.update(chunks)
        scores = _scores(resolved, lengths, average)
        hits = [Hit(i, round(scores[i], 6)) for i in candidates if i in scores]
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[:limit]

    @staticmethod
    def _complete_seed(seed: dict[str, Any], extra: dict[str, dict[str, int]] | None) -> set[str]:
        """Merge by node before counting document frequency, preferring exact spellings."""
        term = seed["term"]
        if not extra:
            return set()
        matches = {row["id"]: row for row in seed.get("matches") or ()}
        added = set()
        for node, words in extra.items():
            if node not in matches and len(matches) >= _SEED_LIMIT:
                continue
            word = next(w for w in (term, spelling_key(term), *sorted(words)) if w in words)
            matches[node] = {
                "id": node,
                "count": words[word],
                "strength": 1.0 if word == term else 0.95,
            }
            added.add(node)
        seed["matches"] = list(matches.values())
        return added

    def _text_lengths(self) -> dict[str, int]:
        if self._lengths is None:
            what = "PAIR_GET ragdoll:lengths"
            self._lengths = self._call(what, self._kv.get_json, self._conn, LENGTHS_KEY) or {}
        return self._lengths


def _scores(
    seeds: Iterable[dict[str, Any]], lengths: dict[str, int], average: float
) -> dict[str, float]:
    """The memory store's BM25 over cheetah's matches, for the nodes ragdoll indexed.

    cheetah's own ``score`` weighs a match by the words of the node's *id*, which
    say nothing about a ragdoll node, and combines terms by noisy-OR, which
    saturates. So only the match counts here: the rarity of the word that was
    found (a learned word is as rare as it is itself, whatever was asked), the
    node's length, and ``strength``, how far that word stands for the asked one.
    Assume one occurrence unless the chunk index supplies a count.
    """
    scores: dict[str, float] = defaultdict(float)
    for seed in seeds:
        rows = [row for row in seed.get("matches") or () if row["id"] in lengths]
        found = Counter(row.get("word") for row in rows)
        for row in rows:
            length = lengths[row["id"]] / average
            score = bm25(row.get("count", 1), found[row.get("word")], len(lengths), length)
            scores[row["id"]] += score * float(row.get("strength", 1.0))
    return scores


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class LocalCheetahServer:
    """A private, headless cheetah-server on a free loopback port.

    Data lives in ``data_dir`` (a temporary directory when omitted, removed on
    ``stop``). The binary comes from ``ragdoll.paths.cheetah_server_path()``
    and is never built here: ``scripts/setup_env.sh`` builds it.
    """

    def __init__(self, data_dir: str | Path | None = None, *, binary: Path | None = None) -> None:
        import_cheetah_db()
        from cheetah_db.server import start_server

        self.binary = binary or paths.cheetah_server_path()
        if not self.binary.is_file():
            raise CheetahUnavailableError(
                f"cheetah-server not found at {self.binary}; build it with scripts/setup_env.sh "
                f"or set {paths.CHEETAH_SERVER_ENV}"
            )
        self._tmp = None
        if data_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="ragdoll-cheetah-")
            data_dir = self._tmp.name
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._server = start_server(
            port=free_port(),
            cwd=self.data_dir,
            data_dir=self.data_dir / "cheetah_data",
            binary_path=self.binary,
            build=False,
        )
        self.host = self._server.host
        self.port = self._server.port

    def stop(self) -> None:
        self._server.stop()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def logs(self) -> list[str]:
        return list(self._server.logs)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
