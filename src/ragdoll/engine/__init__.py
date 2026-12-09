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
* ``planner`` — model query planning: bounded rounds of model-chosen graph
  queries that grow the context;
* ``answer`` — retrieval (and planning) plus model, with citation checks and
  cited sources (CLI);
* ``service`` — ``open_service``: a loaded, thread-safe engine with a
  per-request log, shared by the request interfaces;
* ``chat`` — interactive question session (CLI);
* ``serve`` — local JSON HTTP API (CLI);
* ``retrieval_eval`` — retrieval metrics on a dataset split (CLI).

Never imports ``ragdoll.dataset`` or ``ragdoll.finetune``. See ROADMAP.md,
phases 3-4.
"""
