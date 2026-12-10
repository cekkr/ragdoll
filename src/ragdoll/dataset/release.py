"""Publish a dataset version as a tracked release: the only data ragdoll commits.

    python -m ragdoll.dataset.release DATASET_DIR --replay REPLAY_JSON --out datasets/<name>

A release is a copy of one dataset run directory (``train``/``validation``/
``test.jsonl``, ``manifest.json``, ``validation.json``) plus ``release.json``,
made only when:

- the dataset's validation passed with no errors;
- ``REPLAY_JSON`` (``ragdoll.finetune.traces``) replayed exactly this dataset
  (same directory or ``dataset_version``) and every trace replayed;
- every file still has the SHA-256 its manifest records;
- ``--out`` does not exist yet (a release is never overwritten: publish a new
  name for a new version);
- the release stays under :data:`MAX_RELEASE_BYTES`.

The record files are copied byte for byte. In the copies of ``manifest.json``
and ``validation.json`` absolute paths inside the repository become
repository-relative (``runs/...``, ``thirds/...``), so no machine-specific path
is committed; the record files never contain any.

``release.json`` records the dataset version, the chain of parent versions
(read from the parents' manifests while they exist), the replay summary, the
licences with record counts and the git commit of the code that published it.
The data card (``README.md`` of the release) is written by hand: it states
what was checked and what was not. Exit status: 0 published, 2 refused.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragdoll.dataset.manifest import MANIFEST_FILE, file_sha256
from ragdoll.dataset_files import DatasetError, load_manifest
from ragdoll.paths import REPO_ROOT
from ragdoll.records import SPLITS, read_records, split_path
from ragdoll.runs import git_state, write_json

RELEASE_FILE = "release.json"
RELEASE_VERSION = 1
VALIDATION_FILE = "validation.json"
#: Largest release (all files); larger datasets stay in run directories.
MAX_RELEASE_BYTES = 32 * 1024 * 1024


class ReleaseError(ValueError):
    """The dataset cannot be published."""


def parent_chain(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Parent dataset versions, nearest first, as far as their manifests still exist."""
    chain = []
    seen: set[str] = set()
    parent = manifest.get("parent")
    while parent:
        chain.append({"dataset_version": parent.get("dataset_version")})
        path = Path(parent.get("dataset_dir", ""))
        key = str(path.resolve())
        if key in seen or not (path / MANIFEST_FILE).is_file():
            break
        seen.add(key)
        upper = load_manifest(path)
        chain[-1]["name"] = upper.get("name")
        parent = upper.get("parent")
    return chain


def check_release(dataset_dir: Path, replay_path: Path) -> tuple[dict, dict]:
    """The manifest and replay report, after every publishing condition is checked."""
    manifest = load_manifest(dataset_dir)
    validation = json.loads((dataset_dir / VALIDATION_FILE).read_text(encoding="utf-8"))
    if not validation.get("ok"):
        raise ReleaseError(f"{dataset_dir}: validation has errors")
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    same_dir = Path(replay.get("dataset_dir", "")).resolve() == dataset_dir.resolve()
    if not same_dir and replay.get("dataset_version") != manifest.get("dataset_version"):
        raise ReleaseError(f"{replay_path} replayed another dataset")
    if not replay.get("ok") or replay.get("failures"):
        raise ReleaseError(f"{replay_path}: some traces do not replay")
    for info in manifest.get("files", {}).values():
        if file_sha256(dataset_dir / info["path"]) != info.get("sha256"):
            raise ReleaseError(f"{dataset_dir / info['path']} differs from its manifest")
    return manifest, replay


def relative_paths(text: str, root: Path = REPO_ROOT) -> str:
    """``text`` (JSON) with absolute paths under ``root`` made relative to it."""
    prefix = json.dumps(str(root.resolve()) + "/")[1:-1]
    return text.replace(prefix, "")


def publish(dataset_dir: Path, replay_path: Path, out_dir: Path, root: Path = REPO_ROOT) -> Path:
    """Copy ``dataset_dir`` to ``out_dir`` with ``release.json``; see the module docstring."""
    if out_dir.exists():
        raise ReleaseError(f"{out_dir} exists; a release is never overwritten")
    manifest, replay = check_release(dataset_dir, replay_path)
    names = [split_path(dataset_dir, s).name for s in SPLITS] + [MANIFEST_FILE, VALIDATION_FILE]
    size = sum((dataset_dir / n).stat().st_size for n in names)
    if size > MAX_RELEASE_BYTES:
        raise ReleaseError(f"{size} bytes is more than a release may hold ({MAX_RELEASE_BYTES})")
    licences: Counter[str] = Counter()
    for split in SPLITS:
        for record in read_records(split_path(dataset_dir, split)):
            licences[record.provenance.licence] += 1
    out_dir.mkdir(parents=True)
    for name in names:
        if name in (MANIFEST_FILE, VALIDATION_FILE):
            text = (dataset_dir / name).read_text(encoding="utf-8")
            (out_dir / name).write_text(relative_paths(text, root), encoding="utf-8")
        else:
            shutil.copy2(dataset_dir / name, out_dir / name)
    steps = {s: c.get("steps", 0) for s, c in replay.get("counts", {}).items()}
    write_json(
        out_dir / RELEASE_FILE,
        {
            "release_version": RELEASE_VERSION,
            "name": out_dir.name,
            "dataset_version": manifest.get("dataset_version"),
            "dataset_name": manifest.get("name"),
            "parents": parent_chain(manifest),
            "paths_relative_to": "repository root",
            "counts": manifest.get("counts"),
            "licences": dict(sorted(licences.items())),
            "formats": manifest.get("formats"),
            "replay": {
                "ok": True,
                "conversation_format": replay.get("formats", {}).get("conversation"),
                "training_steps": steps,
            },
            "published_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "published_from": git_state(REPO_ROOT),
            "bytes": size,
        },
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.release",
        description="Publish a validated, fully replayed dataset version as a tracked release.",
    )
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--replay", type=Path, required=True, help="replay.json of its render")
    parser.add_argument("--out", type=Path, required=True, help="new directory, e.g. datasets/x")
    args = parser.parse_args(argv)
    try:
        out = publish(args.dataset_dir, args.replay, args.out)
    except (ReleaseError, DatasetError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"published {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
