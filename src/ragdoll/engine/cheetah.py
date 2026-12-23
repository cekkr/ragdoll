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
  ``ragdoll:kg``.

``search`` is ``GRAPH_RECALL`` with the query terms as free-text seeds,
``cache=off`` (the association cache learns from every recall, which would make
results depend on earlier queries) and no walk along edges: only the seeds'
own matches (``distance == 0``) count, and hydrating their neighbours took
half of the time and of the reply.

Known limit: cheetah indexes at most ~12 tokens of a node's id and labels plus
20 property tokens plus 20 reference tokens (``graphNodeIndexTokens``), so only
the first ~40 distinct terms of a long chunk are searchable; keep ingestion
chunks short (``[engine] chunk_words``). The server finds which nodes each term
matches; ragdoll scores them (IDF-weighted sum, see :func:`_lexical_score`),
because the association's own noisy-OR ``score`` saturates.
"""

from __future__ import annotations

import math
import socket
import tempfile
from collections.abc import Iterable, Sequence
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
    check_edge_request,
    kg_edges,
    kg_info,
    kg_node_records,
)
from ragdoll.engine.text import node_texts, terms
from ragdoll.knowledge import KnowledgeGraph

#: Pair holding the JSON ``StoreInfo`` of the loaded graph.
INFO_KEY = "ragdoll:kg"

#: GRAPH_RECALL accepts at most this many seeds per call.
MAX_SEEDS = 32

_EDGE_BATCH = 256
#: Most nodes a single search term may match (cheetah caps candidates at 512).
_SEED_LIMIT = 512
_MAX_RECALL_LIMIT = 2048
#: An edge type ragdoll never writes: a search must not walk the graph.
_NO_RELATION = "none"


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
        self, host: str, port: int, database: str = "ragdoll", *, timeout: float = 30.0
    ) -> None:
        cheetah_db = import_cheetah_db()
        from cheetah_db import graph, kv

        self._graph = graph
        self._kv = kv
        self._error = cheetah_db.CheetahError
        self.database = database
        self._nodes: int | None = None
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
        self._nodes = None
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
        self._call(
            "PAIR_SET ragdoll:kg",
            self._kv.put_json,
            self._conn,
            INFO_KEY,
            kg_info(kg).to_dict(),
            upsert=True,
        )

    def info(self) -> StoreInfo | None:
        data = self._call("PAIR_GET ragdoll:kg", self._kv.get_json, self._conn, INFO_KEY)
        return None if data is None else StoreInfo.from_dict(data)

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
        }
        response = self._conn.send(protocol.build_key_value_command("GRAPH_RECALL", fields))
        if not response.ok:
            raise GraphStoreError(f"cheetah GRAPH_RECALL failed: {response.reason}")
        payload = response.payload() or {}
        matches = {s["term"]: len(s.get("matches") or ()) for s in payload.get("seeds") or ()}
        wanted = set(kinds)
        total = self._node_count()
        hits = [
            Hit(a["id"], round(_lexical_score(a, matches, total), 6))
            for a in payload.get("associations") or []
            if a.get("distance") == 0 and wanted & set(a.get("labels") or ())
        ]
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[:limit]

    def _node_count(self) -> int:
        if self._nodes is None:
            info = self.info()
            self._nodes = sum(info.counts.values()) if info is not None else 0
        return self._nodes


def _lexical_score(association: dict[str, Any], matches: dict[str, int], total: int) -> float:
    """IDF-weighted sum over the terms that matched a node directly.

    cheetah reports, per seed term, which nodes it matched (``seeds[].matches``)
    and, per node, the activation each term gave it. Its per-term activation
    hardly depends on how rare the term is, and the association's own
    ``score`` combines terms by noisy-OR, which saturates: a node matching five
    common terms would outrank one matching two rare ones. So each matched term
    counts ``activation x log(1 + N / df)``, ``df`` being the term's match
    count in this response and ``N`` the stored node count, and terms add up.
    """
    score = 0.0
    for source in association.get("sources") or ():
        if source.get("hops") != 0:
            continue
        df = max(matches.get(source.get("seed"), 1), 1)
        score += float(source["activation"]) * math.log(1 + max(total, df) / df)
    return score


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
