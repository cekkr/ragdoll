"""Dataset generation and validation.

Modules:
    ragdoll.dataset.synthetic  template records from a knowledge graph (no teacher LLM)
    ragdoll.dataset.validate   grounding, licence, duplicate and leakage checks
    ragdoll.dataset.manifest   manifest.json: files, hashes, counts, provenance
    ragdoll.dataset.build      CLI: python -m ragdoll.dataset.build CONFIG

Records are written with the shared schema in ragdoll.records; consumers read
them through that module, never through this package. Planned: builders from
existing datasets and teacher LLMs (ROADMAP.md, phase 1).
"""
