"""Build a dataset from its sources.

    python -m ragdoll.dataset.build CONFIG     # e.g. configs/toy-dataset.toml

Reads a ``kind = "dataset"`` run config and collects records from every
configured source — templates over a KG (``kg_path``, ragdoll.dataset.synthetic),
generated worlds (``[dataset.worlds]``, ragdoll.dataset.worlds), fictional histories
(``dataset.histories`` and ``dataset.history_contrasts``, ragdoll.dataset.histories) imported
datasets (``[[dataset.imports]]``, ragdoll.dataset.importers) and written questions about a
document (``[dataset.questions]``, ragdoll.dataset.questions, which names its splits) — assigns splits
by leakage group, validates them (ragdoll.dataset.validate), and writes into a
new run directory ``runs/dataset/<UTC>-<name>/``::

    run.json  train.jsonl  validation.jsonl  test.jsonl  validation.json  manifest.json

The manifest lists every source with its generator, licence and record count.

Exit status: 0 valid dataset, 1 validation errors (files are still written for
inspection, ``manifest.json`` says ``"ok": false``), 2 config or input error.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragdoll import config as config_module
from ragdoll.config import (
    ConfigError,
    DatasetConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.dataset import histories, synthetic, worlds
from ragdoll.dataset.importers import ImportFailed, import_records, listed_questions
from ragdoll.dataset.manifest import MANIFEST_FILE, build_manifest
from ragdoll.dataset.questions import QuestionError, question_records
from ragdoll.dataset.synthetic import assign_split, generate_records, kg_source_id
from ragdoll.dataset.validate import validate_records
from ragdoll.dataset.worlds import generate_worlds_records
from ragdoll.knowledge import KnowledgeGraph, KnowledgeGraphError, load_kg
from ragdoll.records import SPLITS, Record, split_path, write_records
from ragdoll.runs import create_run_dir, write_json

VALIDATION_FILE = "validation.json"
GENERATOR = "ragdoll.dataset.build"
#: Bump when the way sources are combined changes.
GENERATOR_VERSION = "2"


def collect(
    settings: DatasetConfig, seed: int
) -> tuple[list[Record], list[dict[str, Any]], KnowledgeGraph | None]:
    """Records of every configured source (splits assigned), source summaries, the KG."""
    records: list[Record] = []
    sources: list[dict[str, Any]] = []
    kg = None
    if settings.kg_path is not None:
        kg = load_kg(settings.kg_path)
        made = generate_records(kg, settings, seed)
        records += made
        sources.append(
            {
                "kind": "kg_templates",
                "generator": synthetic.GENERATOR,
                "generator_version": synthetic.GENERATOR_VERSION,
                "source": kg_source_id(kg),
                "task_types": list(settings.task_types),
                "records": len(made),
            }
        )
    if settings.worlds is not None:
        made = generate_worlds_records(settings.worlds, seed)
        records += [_split(r, settings, seed) for r in made]
        sources.append(
            {
                "kind": "worlds",
                "generator": worlds.GENERATOR,
                "generator_version": worlds.GENERATOR_VERSION,
                "licence": worlds.LICENCE,
                "settings": config_module.config_to_dict(settings.worlds),
                "records": len(made),
            }
        )
    for kind, count, generate, version in (
        ("histories", settings.histories, histories.histories, histories.VERSION),
        (
            "history_contrasts",
            settings.history_contrasts,
            histories.contrasts,
            histories.CONTRAST_VERSION,
        ),
    ):
        if count:
            made = list(generate(count, seed))
            records += [_split(r, settings, seed) for r in made]
            sources.append(
                {
                    "kind": kind,
                    "generator": histories.GENERATOR,
                    "generator_version": version,
                    "licence": histories.LICENCE,
                    "histories": count,
                    "records": len(made),
                }
            )
    for spec in settings.imports:
        made, stats = import_records(spec)
        records += [_split(r, settings, seed, spec.splits) for r in made]
        sources.append({"kind": "import", "splits": list(spec.splits), **stats})
    made_ids = {record.id for record in records}
    for path in dict.fromkeys(spec.records for spec in settings.imports if spec.records):
        missing = sorted(listed_questions(path).keys() - made_ids)
        if missing:
            raise ImportFailed(f"{path}: no import makes {len(missing)} records: {missing[:5]}")
    if settings.questions is not None:
        made, summary, kg = question_records(
            settings.questions, distractors=settings.distractors, seed=seed
        )
        records += made
        sources.append(summary)
    return records, sources, kg


def _split(
    record: Record, settings: DatasetConfig, seed: int, splits: Sequence[str] = SPLITS
) -> Record:
    split = assign_split(
        record.group, seed, settings.validation_fraction, settings.test_fraction, splits
    )
    return record if record.split == split else dataclasses.replace(record, split=split)


def build(config: RunConfig) -> tuple[Path, bool]:
    """Build the dataset described by ``config``; returns (dataset dir, valid)."""
    if config.dataset is None:
        raise ConfigError('dataset build needs kind = "dataset" and a [dataset] section')
    settings = config.dataset
    records, sources, kg = collect(settings, config.seed)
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
        kg_path=settings.questions.document if settings.questions else settings.kg_path,
        generator=GENERATOR,
        generator_version=GENERATOR_VERSION,
        seed=config.seed,
        validation=validation,
        sources=sources,
    )
    write_json(run_dir / MANIFEST_FILE, manifest)
    return run_dir, report.ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.build", description="Build a dataset from a KG."
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_dir, ok = build(load_run_config(args.config, args.overrides))
    except (ConfigError, KnowledgeGraphError, ImportFailed, QuestionError) as exc:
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
