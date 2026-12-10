"""Dataset generation, import, validation and curation.

Modules:
    ragdoll.dataset.synthetic  template records from a knowledge graph (no teacher LLM)
    ragdoll.dataset.worlds     fictional worlds and query traces over them
    ragdoll.dataset.importers  external datasets (MuSiQue) converted into records
    ragdoll.dataset.validate   grounding, licence, duplicate, leakage and trace checks
    ragdoll.dataset.manifest   manifest.json: files, hashes, counts, sources, provenance
    ragdoll.dataset.build      CLI: python -m ragdoll.dataset.build CONFIG
    ragdoll.dataset.curate     CLI: apply patch files, writing a new dataset version
    ragdoll.dataset.worklist   CLI: records that need work, and why

Records are written with the shared schema in ragdoll.records; consumers read
them through that module, never through this package. Query traces are
rendered into training conversations by replay (ragdoll.finetune.traces).
How agents improve datasets: docs/DATASETS.md.
"""
