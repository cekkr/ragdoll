"""Dataset manifest: what a dataset directory contains and how it was made.

``manifest.json`` sits next to the split files. ``dataset_version`` is a
content address (hash of the split file hashes), so two builds with identical
records get the same version whatever their run directory is called.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ragdoll.context import CONTEXT_FORMAT_VERSION, PROMPT_FORMAT_VERSION
from ragdoll.knowledge import KG_FORMAT_VERSION, KnowledgeGraph
from ragdoll.records import MANIFEST_FILE, RECORD_SCHEMA_VERSION, SPLITS, Record, split_path

__all__ = ["MANIFEST_FILE", "build_manifest", "file_sha256"]
MANIFEST_VERSION = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(
    dataset_dir: Path,
    *,
    name: str,
    records: list[Record],
    kg: KnowledgeGraph,
    kg_path: Path,
    generator: str,
    generator_version: str,
    seed: int,
    validation: dict[str, Any],
) -> dict[str, Any]:
    files = {}
    for split in SPLITS:
        path = split_path(dataset_dir, split)
        files[split] = {
            "path": path.name,
            "records": sum(1 for r in records if r.split == split),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    version = hashlib.sha256(
        "".join(files[s]["sha256"] for s in SPLITS).encode("ascii")
    ).hexdigest()[:16]
    counts: dict[str, dict[str, int]] = {}
    for record in records:
        split_counts = counts.setdefault(record.split, {})
        split_counts[record.task_type] = split_counts.get(record.task_type, 0) + 1
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "dataset_version": version,
        "formats": {
            "record_schema": RECORD_SCHEMA_VERSION,
            "context": CONTEXT_FORMAT_VERSION,
            "prompt": PROMPT_FORMAT_VERSION,
            "kg": KG_FORMAT_VERSION,
        },
        "generator": {"name": generator, "version": generator_version, "seed": seed},
        "source": {
            "kg_id": kg.id,
            "kg_version": kg.version,
            "kg_content_sha256": kg.content_hash(),
            "kg_path": str(kg_path),
            "licences": sorted({s.licence for s in kg.sources}),
        },
        "files": files,
        "counts": {s: dict(sorted(counts.get(s, {}).items())) for s in SPLITS},
        "validation": {k: validation[k] for k in ("ok", "errors", "warnings", "issues_by_code")},
    }
