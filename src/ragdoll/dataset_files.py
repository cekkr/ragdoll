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
from ragdoll.context import PROMPT_FORMAT_VERSION, READABLE_CONTEXT_FORMATS
from ragdoll.knowledge import KnowledgeGraph
from ragdoll.planning import READABLE_PLANNING_FORMATS
from ragdoll.records import (
    MANIFEST_FILE,
    READABLE_SCHEMA_VERSIONS,
    Record,
    read_records,
    split_path,
)
from ragdoll.runs import latest_run


class DatasetError(ValueError):
    """The dataset is missing, incompatible with the code, or with the graph."""


def resolve_dataset(settings: EvalConfig) -> Path:
    """The dataset directory an ``[eval]`` section names (``dataset_dir`` or latest run)."""
    return locate_dataset(settings.dataset_dir, settings.dataset_run)


def locate_dataset(dataset_dir: Path | None, dataset_run: str | None) -> Path:
    """A dataset directory given directly, or the latest dataset run with a name."""
    if dataset_dir is not None:
        path = dataset_dir
    else:
        # A synth run (``ragdoll.dataset.synth``, kind teacher) is a dataset directory too.
        path = latest_run("dataset", dataset_run) or latest_run("teacher", dataset_run)
        if path is None:
            raise DatasetError(
                f"no dataset run named {dataset_run!r}; build it with "
                "python -m ragdoll.dataset.build"
            )
    if not (path / MANIFEST_FILE).is_file():
        raise DatasetError(f"{path} is not a dataset directory (no {MANIFEST_FILE})")
    return path


def check_formats(path: Path, manifest: dict[str, Any]) -> None:
    """Fail unless the dataset's record, context, prompt and planning formats are this code's.

    Record schemas in ``READABLE_SCHEMA_VERSIONS`` are accepted; the planning
    format is checked when the manifest names one (datasets built before it
    existed hold no traces).
    """
    formats = manifest.get("formats", {})
    expected = {"prompt": PROMPT_FORMAT_VERSION}
    if formats.get("context") not in READABLE_CONTEXT_FORMATS:
        raise DatasetError(f"{path}: unsupported context format {formats.get('context')!r}")
    if "planning" in formats and (
        type(formats["planning"]) is not int or formats["planning"] not in READABLE_PLANNING_FORMATS
    ):
        raise DatasetError(f"{path}: unsupported planning format {formats['planning']!r}")
    found = {k: formats.get(k) for k in expected}
    if found != expected or formats.get("record_schema") not in READABLE_SCHEMA_VERSIONS:
        raise DatasetError(
            f"{path}: dataset formats {formats} differ from this code's "
            f"{expected} (record schema in {READABLE_SCHEMA_VERSIONS})"
        )


def load_manifest(path: Path) -> dict[str, Any]:
    """The manifest of a dataset directory, after the format check."""
    manifest = json.loads((path / MANIFEST_FILE).read_text())
    check_formats(path, manifest)
    return manifest


def load_dataset(path: Path, split: str) -> tuple[dict[str, Any], list[Record]]:
    """Manifest and records of one split, after checking format compatibility."""
    manifest = load_manifest(path)
    if not manifest.get("validation", {}).get("ok", False):
        raise DatasetError(f"{path}: dataset failed validation; see validation.json")
    return manifest, read_records(split_path(path, split))


def check_graph(manifest: dict[str, Any], kg: KnowledgeGraph) -> None:
    """Fail unless ``kg`` extends the graph the dataset was generated from.

    Retrieval is scored against the records' gold item ids, which only mean
    something in the dataset's own graph (or that graph plus ingested
    documents). The graph id must match; versions may differ.
    """
    source = manifest.get("source")
    if source is None:
        raise DatasetError(
            "the dataset was not generated from one knowledge graph (no manifest source); "
            "graph-retrieval evaluation needs one"
        )
    if source.get("kg_id") != kg.id:
        raise DatasetError(
            f"the dataset was generated from graph {source.get('kg_id')!r}, "
            f"the engine holds {kg.id!r}"
        )
