"""Locate and open a built dataset directory (shared by ``finetune`` and ``engine``).

A dataset directory is a ``kind = "dataset"`` run directory: split files, a
``manifest.json`` and a ``validation.json``. Readers check here that the
dataset was built for the code's record, context and prompt formats and that
it passed validation; records themselves are read through
:mod:`ragdoll.records`. Never imports ``ragdoll.dataset`` (which builds them).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragdoll.config import EvalConfig
from ragdoll.context import CONTEXT_FORMAT_VERSION, PROMPT_FORMAT_VERSION
from ragdoll.knowledge import KnowledgeGraph
from ragdoll.records import MANIFEST_FILE, RECORD_SCHEMA_VERSION, Record, read_records, split_path
from ragdoll.runs import latest_run


class DatasetError(ValueError):
    """The dataset is missing, incompatible with the code, or with the graph."""


def resolve_dataset(settings: EvalConfig) -> Path:
    """The dataset directory an ``[eval]`` section names (``dataset_dir`` or latest run)."""
    if settings.dataset_dir is not None:
        path = settings.dataset_dir
    else:
        path = latest_run("dataset", settings.dataset_run)
        if path is None:
            raise DatasetError(
                f"no dataset run named {settings.dataset_run!r}; build it with "
                "python -m ragdoll.dataset.build"
            )
    if not (path / MANIFEST_FILE).is_file():
        raise DatasetError(f"{path} is not a dataset directory (no {MANIFEST_FILE})")
    return path


def load_dataset(path: Path, split: str) -> tuple[dict[str, Any], list[Record]]:
    """Manifest and records of one split, after checking format compatibility."""
    manifest = json.loads((path / MANIFEST_FILE).read_text())
    expected = {
        "record_schema": RECORD_SCHEMA_VERSION,
        "context": CONTEXT_FORMAT_VERSION,
        "prompt": PROMPT_FORMAT_VERSION,
    }
    found = {k: manifest.get("formats", {}).get(k) for k in expected}
    if found != expected:
        raise DatasetError(f"{path}: dataset formats {found} differ from this code's {expected}")
    if not manifest.get("validation", {}).get("ok", False):
        raise DatasetError(f"{path}: dataset failed validation; see validation.json")
    return manifest, read_records(split_path(path, split))


def check_graph(manifest: dict[str, Any], kg: KnowledgeGraph) -> None:
    """Fail unless ``kg`` extends the graph the dataset was generated from.

    Retrieval is scored against the records' gold item ids, which only mean
    something in the dataset's own graph (or that graph plus ingested
    documents). The graph id must match; versions may differ.
    """
    source = manifest.get("source", {})
    if source.get("kg_id") != kg.id:
        raise DatasetError(
            f"the dataset was generated from graph {source.get('kg_id')!r}, "
            f"the engine holds {kg.id!r}"
        )
