"""Open the configured graph store with the engine's graph loaded.

``open_store(settings, kg)`` is the one place that turns an ``[engine]``
section into a ready :class:`~ragdoll.engine.store.GraphStore`:

* ``memory`` — an in-process store loaded with ``kg``;
* ``cheetah`` without ``cheetah_port`` — a private cheetah-server started for
  the duration of the block, with its data under ``workdir/cheetah`` (or a
  temporary directory), loaded with ``kg``;
* ``cheetah`` with ``cheetah_port`` — an existing server. The graph is
  (re)loaded only when the database's stored ``content_hash`` differs from
  ``kg``'s; reloading resets ``cheetah_database``, so point it at a database
  that only ragdoll writes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ragdoll.config import EngineConfig
from ragdoll.engine.store import GraphStore, MemoryGraphStore
from ragdoll.knowledge import KnowledgeGraph


@contextmanager
def open_store(
    settings: EngineConfig, kg: KnowledgeGraph, *, workdir: Path | None = None
) -> Iterator[GraphStore]:
    """Yield a store holding ``kg``; servers and connections close on exit."""
    if settings.store == "memory":
        with MemoryGraphStore(kg) as store:
            yield store
        return

    from ragdoll.engine.cheetah import CheetahGraphStore, LocalCheetahServer

    with ExitStack() as stack:
        host, port = settings.cheetah_host, settings.cheetah_port
        if port is None:
            server = stack.enter_context(
                LocalCheetahServer(None if workdir is None else workdir / "cheetah")
            )
            host, port = server.host, server.port
        store = stack.enter_context(CheetahGraphStore(host, port, settings.cheetah_database))
        info = store.info()
        if info is None or info.content_hash != kg.content_hash():
            store.load(kg)
        yield store
