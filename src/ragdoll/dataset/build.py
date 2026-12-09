"""Build a dataset from a knowledge graph.

    python -m ragdoll.dataset.build CONFIG     # e.g. configs/toy-dataset.toml

Reads a ``kind = "dataset"`` run config, generates records from the KG
(ragdoll.dataset.synthetic), validates them (ragdoll.dataset.validate), and
writes into a new run directory ``runs/dataset/<UTC>-<name>/``::

    run.json  train.jsonl  validation.jsonl  test.jsonl  validation.json  manifest.json

Exit status: 0 valid dataset, 1 validation errors (files are still written for
inspection, ``manifest.json`` says ``"ok": false``), 2 config or input error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ragdoll.config import ConfigError, RunConfig, load_run_config
from ragdoll.dataset.manifest import MANIFEST_FILE, build_manifest
from ragdoll.dataset.synthetic import GENERATOR, GENERATOR_VERSION, generate_records
from ragdoll.dataset.validate import validate_records
from ragdoll.knowledge import KnowledgeGraphError, load_kg
from ragdoll.records import SPLITS, split_path, write_records
from ragdoll.runs import create_run_dir, write_json

VALIDATION_FILE = "validation.json"


def build(config: RunConfig) -> tuple[Path, bool]:
    """Build the dataset described by ``config``; returns (dataset dir, valid)."""
    if config.dataset is None:
        raise ConfigError('dataset build needs kind = "dataset" and a [dataset] section')
    settings = config.dataset
    kg = load_kg(settings.kg_path)
    records = generate_records(kg, settings, config.seed)
    report = validate_records(
        records,
        allowed_licences=settings.allowed_licences,
        near_duplicate_threshold=settings.near_duplicate_threshold,
    )
    run_dir = create_run_dir(config)
    for split in SPLITS:
        write_records(split_path(run_dir, split), (r for r in records if r.split == split))
    validation = report.to_dict()
    write_json(run_dir / VALIDATION_FILE, validation)
    manifest = build_manifest(
        run_dir,
        name=config.name,
        records=records,
        kg=kg,
        kg_path=settings.kg_path,
        generator=GENERATOR,
        generator_version=GENERATOR_VERSION,
        seed=config.seed,
        validation=validation,
    )
    write_json(run_dir / MANIFEST_FILE, manifest)
    return run_dir, report.ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.build", description="Build a dataset from a KG."
    )
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        run_dir, ok = build(load_run_config(args.config))
    except (ConfigError, KnowledgeGraphError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    manifest = (run_dir / MANIFEST_FILE).read_text()
    print(f"dataset written to {run_dir}")
    print(manifest)
    if not ok:
        print(f"VALIDATION FAILED: see {run_dir / VALIDATION_FILE}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
