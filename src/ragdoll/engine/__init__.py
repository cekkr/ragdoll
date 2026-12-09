"""Runtime engine: knowledge-graph store, typed queries, retrieval and answering.

Modules:

* ``store`` — the ``GraphStore`` interface and the in-process ``MemoryGraphStore``;
* ``cheetah`` — ``CheetahGraphStore`` on a cheetah server, ``LocalCheetahServer``;
* ``session`` — ``open_store``: the configured store with the engine's graph loaded;
* ``text`` — the searchable text and terms every backend indexes;
* ``query`` — typed, validated, budgeted graph queries (``search``, ``about``,
  ``neighbors``, ``get``) with a trace;
* ``retrieval`` — hybrid retrieval and token-budgeted context assembly;
* ``ingest`` — documents to sources and chunks, merged with a KG file (CLI);
* ``answer`` — retrieval plus model, with citation checks (CLI);
* ``retrieval_eval`` — retrieval metrics on a dataset split (CLI).

Never imports ``ragdoll.dataset`` or ``ragdoll.finetune``. See ROADMAP.md,
phases 3-4.
"""
