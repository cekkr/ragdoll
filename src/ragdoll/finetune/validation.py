"""Fixed validation panels and random validation draws from a pool of query traces.

With ``[eval] validation_panel``, the stored order of questions and the
exact validation snapshot are verified by :func:`fixed_panel`.

A checkpoint scored on the same few records every time says little: one record
moves the score by several points, and nothing outside the sample is ever
looked at. With ``[eval] pool`` (e.g. 500) and ``limit`` (at least
:data:`~ragdoll.config.MIN_VALIDATION_DRAW`) each validation scores another
random part of a fixed pool instead:

* :func:`validation_pool` picks the pool from the validation split by id hash,
  each source and trace pattern in its share of the split. It depends only on
  the records and the seed, so every checkpoint is measured on the same pool.
* :func:`validation_draw` returns draw ``index``. The pool is shuffled once per
  cycle and cut into consecutive draws, so draws of one cycle never overlap and
  ``pool / limit`` of them cover the whole pool; the next cycle is a new
  shuffle. Strata are spread evenly over a shuffle, so a draw is close to the
  pool's mix. The same ``(seed, index)`` always gives the same draw.

Scores of different draws differ by chance as well: read them with the
intervals in ``metrics.json`` (``ragdoll.finetune.metrics.intervals``), and
compare two models on the same draw or on the whole pool (``limit = pool``).
``ragdoll.finetune.compare`` refuses runs that scored different records.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ragdoll.config import ConfigError, EvalConfig
from ragdoll.records import Record, split_path


def fixed_panel(
    path: Path, dataset: Path, manifest: Mapping[str, Any], records: Sequence[Record]
) -> tuple[list[Record], dict[str, Any]]:
    """Resolve the versioned panel against the exact held-out snapshot and question texts."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: cannot read validation panel: {exc}") from exc
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ConfigError(f"{path}: expected validation panel version 1")
    if not isinstance(data.get("dataset_version"), str) or data["dataset_version"] != manifest.get(
        "dataset_version"
    ):
        raise ConfigError(f"{path}: validation panel dataset_version does not match {dataset}")
    sha256 = hashlib.sha256(split_path(dataset, "validation").read_bytes()).hexdigest()
    if data.get("validation_sha256") != sha256:
        raise ConfigError(f"{path}: validation split checksum does not match {dataset}")
    entries = data.get("questions")
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{path}: validation panel needs a non-empty questions list")
    by_id = {r.id: r for r in records if r.split == "validation" and r.trace is not None}
    selected = []
    seen = set()
    for entry in entries:
        key = entry.get("id") if isinstance(entry, dict) else None
        record = by_id.get(key) if isinstance(key, str) else None
        if record is None or entry.get("question") != record.question:
            raise ConfigError(f"{path}: unknown validation trace or changed question for {key!r}")
        if record.id in seen:
            raise ConfigError(f"{path}: duplicate validation record {record.id!r}")
        selected.append(record)
        seen.add(record.id)
    return selected, {
        "panel": str(path),
        "size": len(selected),
        "validation_sha256": sha256,
        "records_sha256": ids_sha256(selected),
    }


def stratum(record: Record) -> str:
    """Source and trace pattern, e.g. ``ragdoll.dataset.worlds:chain``."""
    assert record.trace is not None
    return f"{record.provenance.generator}:{record.trace.pattern}"


def _spread(records: Sequence[Record], rng: random.Random) -> list[Record]:
    """A random order in which every stratum is spread evenly from start to end."""
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in sorted(records, key=lambda r: r.id):
        groups[stratum(record)].append(record)
    placed = []
    for name in sorted(groups):
        group = groups[name]
        rng.shuffle(group)
        start = rng.random()
        placed += [((i + start) / len(group), rng.random(), r) for i, r in enumerate(group)]
    placed.sort(key=lambda entry: entry[:2])
    return [record for _, _, record in placed]


def validation_pool(records: Sequence[Record], size: int, seed: int) -> list[Record]:
    """The fixed pool: ``size`` query traces of ``records``, strata in proportion."""
    traces = [record for record in records if record.trace is not None]
    if len(traces) < size:
        raise ConfigError(f"eval.pool is {size}, but the split has only {len(traces)} query traces")
    return _spread(traces, random.Random(f"pool:{seed}"))[:size]


def validation_draw(pool: Sequence[Record], count: int, seed: str, index: int) -> list[Record]:
    """Draw ``index`` (0, 1, ...) of ``count`` records; see the module docstring."""
    if index < 0 or count <= 0 or len(pool) % count:
        raise ValueError("a draw needs index >= 0 and a pool that is a multiple of count")
    cycle, part = divmod(index, len(pool) // count)
    order = _spread(pool, random.Random(f"draw:{seed}:{cycle}"))
    return order[part * count : (part + 1) * count]


def sample(
    records: Sequence[Record], settings: EvalConfig, seed: int, index: int, *, key: str = ""
) -> tuple[list[Record], dict[str, Any]]:
    """The records of draw ``index`` under ``settings``, and how to draw them again.

    ``key`` separates draw sequences that share a seed (e.g. two training runs).
    """
    assert settings.pool is not None and settings.limit is not None
    pool = validation_pool(records, settings.pool, seed)
    draw_seed = f"{seed}:{key}" if key else str(seed)
    drawn = validation_draw(pool, settings.limit, draw_seed, index)
    return drawn, {
        "pool": settings.pool,
        "pool_sha256": ids_sha256(pool),
        "size": settings.limit,
        "seed": draw_seed,
        "draw": index,
        "records_sha256": ids_sha256(drawn),
    }


def ids_sha256(records: Sequence[Record]) -> str:
    """Identity of a set of records, whatever their order."""
    return hashlib.sha256("\n".join(sorted(r.id for r in records)).encode()).hexdigest()
