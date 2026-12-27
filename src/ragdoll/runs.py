"""Run-output directories and their provenance record.

Every run writes into its own directory::

    <runs dir>/<kind>/<UTC timestamp>-<name>/
        run.json      provenance record written at creation (see create_run_dir)
        ...           whatever the run produces (reports, datasets, checkpoints)

``<runs dir>`` is ``ragdoll.paths.runs_dir()`` (``runs/`` in the repository,
ignored by git, or ``$RAGDOLL_RUNS_DIR``). A run directory is never reused: a
name collision raises instead of overwriting earlier results.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragdoll import __version__, paths
from ragdoll.config import RunConfig, config_to_dict

#: File name of the provenance record inside each run directory.
RUN_RECORD_FILE = "run.json"

#: Version of the run.json layout. Bump it on incompatible changes.
RUN_RECORD_VERSION = 1

_SUBMODULE_LINE = re.compile(r"[ +\-U]?(?P<sha>[0-9a-f]{40}(?:[0-9a-f]{24})?) (?P<path>\S+)")

#: Distributions whose installed versions are recorded (``None`` if absent).
#: Outputs can change with any of them, e.g. a new llama.cpp build.
TRACKED_PACKAGES = (
    "llama-cpp-python",
    "torch",
    "transformers",
    "accelerate",
    "safetensors",
    "peft",
    "bitsandbytes",
    "triton",
    "flash-linear-attention",
)


def create_run_dir(
    config: RunConfig, *, root: Path | None = None, now: datetime | None = None
) -> Path:
    """Create a fresh run directory for ``config`` and write its ``run.json``.

    The record holds the full resolved config, the ragdoll git commit (and
    whether the work tree was dirty), submodule commits, the model file and the
    git commit of its clone, the versions of :data:`TRACKED_PACKAGES`, and the
    Python and platform versions. Returns the new directory.
    """
    now = (now or datetime.now(UTC)).astimezone(UTC)
    root = root if root is not None else paths.runs_dir()
    run_dir = root / config.kind / f"{now:%Y%m%dT%H%M%SZ}-{config.name}"
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()  # FileExistsError on collision: never overwrite a run
    record = {
        "record_version": RUN_RECORD_VERSION,
        "created_utc": now.isoformat(),
        "config": config_to_dict(config),
        "git": git_state(paths.REPO_ROOT),
        "model": model_state(config.inference.resolved_gguf_path()),
        "words": words_state(config.retrieval.words_file),
        "ragdoll_version": __version__,
        "packages": package_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    write_json(run_dir / RUN_RECORD_FILE, record)
    return run_dir


def latest_run(kind: str, name: str, *, root: Path | None = None) -> Path | None:
    """Most recent run directory of ``kind`` named ``name``, or ``None``."""
    root = root if root is not None else paths.runs_dir()
    # Names are "<16-char UTC stamp>-<name>"; the stamp sorts chronologically.
    matches = sorted(
        d for d in (root / kind).glob(f"*-{name}") if d.is_dir() and d.name[17:] == name
    )
    return matches[-1] if matches else None


def write_json(path: Path, data: Any) -> None:
    """Write ``data`` as stable, human-readable JSON (sorted keys, UTF-8)."""
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def package_versions() -> dict[str, str | None]:
    """Installed versions of :data:`TRACKED_PACKAGES`, read without importing them."""
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_state(repo: Path) -> dict[str, Any]:
    """Return ``{"commit", "dirty", "submodules"}`` for ``repo`` (``None`` values if unknown)."""
    commit = _git(repo, "rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None, "submodules": {}}
    status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    submodules = parse_submodule_status(_git(repo, "submodule", "status") or "")
    return {"commit": commit, "dirty": bool(status), "submodules": submodules}


def parse_submodule_status(text: str) -> dict[str, str]:
    """Map path -> commit from ``git submodule status`` output.

    Lines look like ``<flag><sha> <path> (<describe>)`` with flag ' ', '+', '-'
    or 'U'; the flag may be missing on a first line whose whitespace was stripped.
    """
    submodules = {}
    for line in text.splitlines():
        match = _SUBMODULE_LINE.match(line)
        if match:
            submodules[match["path"]] = match["sha"]
    return submodules


def model_state(gguf_path: Path) -> dict[str, Any]:
    """Describe a GGUF file: path, size and the git commit of the clone holding it.

    ``repo_commit`` is set only when the file is tracked by the git repository
    it sits in (a Hugging Face clone made by scripts/setup_env.sh), so a file
    that merely lies inside some other work tree is not attributed to it.
    """
    exists = gguf_path.is_file()
    commit = None
    if exists:
        tracked = _git(gguf_path.parent, "ls-files", "--error-unmatch", "--", gguf_path.name)
        if tracked is not None:
            commit = _git(gguf_path.parent, "rev-parse", "HEAD")
    return {
        "gguf_path": str(gguf_path),
        "exists": exists,
        "size_bytes": gguf_path.stat().st_size if exists else None,
        "repo_commit": commit,
    }


def words_state(path: Path | None) -> dict[str, Any] | None:
    """The word file the graph store learns from, if one is configured."""
    if path is None:
        return None
    digest = None
    if path.is_file():
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def _git(repo: Path, *args: str) -> str | None:
    if not repo.is_dir():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None
