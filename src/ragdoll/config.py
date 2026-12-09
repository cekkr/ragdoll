"""Typed run configuration, loaded from TOML.

Every runnable task (smoke tests, dataset builds, training, evaluation, the
engine) is described by one TOML file parsed into a frozen :class:`RunConfig`.
The loader is strict: unknown keys, wrong types and out-of-range values raise
:class:`ConfigError`, so a typo never silently falls back to a default.
Relative paths are resolved against the directory of the TOML file.

Example::

    name = "gguf-smoke"
    kind = "smoke"
    seed = 0

    [inference]
    n_ctx = 4096
    max_tokens = 64

Sections: ``[inference]`` (all kinds), ``[dataset]`` (required for
``kind = "dataset"``), ``[eval]`` (required for ``kind = "eval"``). Sections for
fine-tuning and the engine are added here when those parts land, so every part
reads the same format. TOML arrays become tuples.
"""

from __future__ import annotations

import dataclasses
import re
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.records import SPLITS, TASK_TYPES

#: Version of the configuration format. Bump it on incompatible changes.
CONFIG_SCHEMA_VERSION = 1

#: Allowed values of ``RunConfig.kind``; also the first level under the runs dir.
RUN_KINDS = ("smoke", "dataset", "finetune", "eval", "engine")

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

#: Evaluation modes: answer without any context, or with the record's context.
EVAL_MODES = ("closed_book", "with_context")


class ConfigError(ValueError):
    """Raised for an unreadable, malformed or invalid run configuration."""


@dataclass(frozen=True)
class InferenceConfig:
    """Settings for local inference on a GGUF model (llama.cpp backend)."""

    #: GGUF file; ``None`` means ``ragdoll.paths.reference_gguf_path()``.
    gguf_path: Path | None = None
    #: Context window in tokens.
    n_ctx: int = 8192
    #: Layers offloaded to the GPU (Metal/CUDA); -1 offloads all of them.
    n_gpu_layers: int = -1
    #: CPU threads; ``None`` lets llama.cpp choose.
    n_threads: int | None = None
    #: Upper bound on generated tokens per request.
    max_tokens: int = 512
    #: Sampling temperature; 0 selects greedy decoding.
    temperature: float = 0.0
    #: Let the model emit a reasoning block before its answer.
    enable_thinking: bool = False

    def __post_init__(self) -> None:
        _check(self.n_ctx > 0, "inference.n_ctx must be > 0")
        _check(self.n_gpu_layers >= -1, "inference.n_gpu_layers must be >= -1")
        _check(self.n_threads is None or self.n_threads > 0, "inference.n_threads must be > 0")
        _check(self.max_tokens > 0, "inference.max_tokens must be > 0")
        _check(self.temperature >= 0, "inference.temperature must be >= 0")

    def resolved_gguf_path(self) -> Path:
        """Return the GGUF file to load: the configured one or the reference model."""
        return self.gguf_path if self.gguf_path is not None else paths.reference_gguf_path()


@dataclass(frozen=True)
class DatasetConfig:
    """Settings for building a dataset from a knowledge graph (ragdoll.dataset)."""

    #: Knowledge-graph JSON file (ragdoll.knowledge format).
    kg_path: Path
    #: Licences records may carry; any other licence is a validation error.
    allowed_licences: tuple[str, ...]
    #: Task types to generate (subset of ragdoll.records.TASK_TYPES).
    task_types: tuple[str, ...] = TASK_TYPES
    #: Unrelated context items added next to the relevant ones.
    distractors: int = 3
    #: Share of leakage groups assigned to the validation and test splits.
    validation_fraction: float = 0.15
    test_fraction: float = 0.25
    #: Character-shingle Jaccard similarity from which two questions in
    #: different splits are reported as near-duplicates.
    near_duplicate_threshold: float = 0.9

    def __post_init__(self) -> None:
        _check(bool(self.allowed_licences), "dataset.allowed_licences must not be empty")
        _check(bool(self.task_types), "dataset.task_types must not be empty")
        unknown = sorted(set(self.task_types) - set(TASK_TYPES))
        _check(not unknown, f"dataset.task_types: unknown {unknown}; known: {TASK_TYPES}")
        _check(self.distractors >= 0, "dataset.distractors must be >= 0")
        _check(
            0 <= self.validation_fraction < 1 and 0 <= self.test_fraction < 1,
            "dataset.validation_fraction and test_fraction must be in [0, 1)",
        )
        _check(
            self.validation_fraction + self.test_fraction < 1,
            "dataset.validation_fraction + test_fraction must be < 1",
        )
        _check(
            0 < self.near_duplicate_threshold <= 1,
            "dataset.near_duplicate_threshold must be in (0, 1]",
        )


@dataclass(frozen=True)
class EvalConfig:
    """Settings for evaluating a model on a dataset split (ragdoll.finetune.evaluate)."""

    #: Dataset directory (a dataset run directory); exclusive with dataset_run.
    dataset_dir: Path | None = None
    #: Name of a dataset run; its latest run directory is used.
    dataset_run: str | None = None
    split: str = "test"
    #: Subset of EVAL_MODES to run, in this order.
    modes: tuple[str, ...] = EVAL_MODES
    #: Evaluate only the first N records of the split.
    limit: int | None = None

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "eval: set exactly one of dataset_dir and dataset_run",
        )
        _check(self.split in SPLITS, f"eval.split must be one of {SPLITS}")
        _check(bool(self.modes), "eval.modes must not be empty")
        _check(len(set(self.modes)) == len(self.modes), "eval.modes must be unique")
        unknown = sorted(set(self.modes) - set(EVAL_MODES))
        _check(not unknown, f"eval.modes: unknown {unknown}; known: {EVAL_MODES}")
        _check(self.limit is None or self.limit > 0, "eval.limit must be > 0")


@dataclass(frozen=True)
class RunConfig:
    """Top-level configuration of one run."""

    #: Short identifier used in the run directory name.
    name: str
    #: One of :data:`RUN_KINDS`.
    kind: str
    #: Seed for every random number generator the run uses.
    seed: int = 0
    #: Configuration format version; must equal :data:`CONFIG_SCHEMA_VERSION`.
    schema_version: int = CONFIG_SCHEMA_VERSION
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    dataset: DatasetConfig | None = None
    eval: EvalConfig | None = None

    def __post_init__(self) -> None:
        _check(
            _NAME_RE.fullmatch(self.name) is not None,
            f"name {self.name!r} must be 1-64 characters of letters, digits, '.', '_' or '-' "
            "and start with a letter or digit",
        )
        _check(self.kind in RUN_KINDS, f"kind {self.kind!r} must be one of {RUN_KINDS}")
        _check(self.seed >= 0, "seed must be >= 0")
        _check(
            self.schema_version == CONFIG_SCHEMA_VERSION,
            f"schema_version {self.schema_version} is not supported "
            f"(expected {CONFIG_SCHEMA_VERSION})",
        )
        _check(
            self.kind != "dataset" or self.dataset is not None,
            'kind "dataset" requires a [dataset] section',
        )
        _check(
            self.kind != "eval" or self.eval is not None, 'kind "eval" requires an [eval] section'
        )


def load_run_config(path: str | Path) -> RunConfig:
    """Read and validate a run configuration from a TOML file."""
    path = Path(path).expanduser().resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
    try:
        return run_config_from_dict(data, base_dir=path.parent)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def run_config_from_dict(data: dict[str, Any], *, base_dir: Path | None = None) -> RunConfig:
    """Build a :class:`RunConfig` from parsed TOML data.

    Relative paths are resolved against ``base_dir`` (default: current directory).
    """
    return _build(RunConfig, data, "", (base_dir or Path.cwd()).resolve())


def config_to_dict(config: Any) -> dict[str, Any]:
    """Return a JSON-serializable dict of a config dataclass (paths as strings)."""
    return {f.name: _plain(getattr(config, f.name)) for f in dataclasses.fields(config)}


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return config_to_dict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _build(cls: type, data: Any, where: str, base_dir: Path) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a table")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown key(s): {', '.join(unknown)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        key = f"{where}.{f.name}" if where else f.name
        if f.name not in data:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise ConfigError(f"{key}: required key is missing")
            continue
        kwargs[f.name] = _coerce(hints[f.name], data[f.name], key, base_dir)
    return cls(**kwargs)


def _coerce(tp: Any, value: Any, key: str, base_dir: Path) -> Any:
    if isinstance(tp, types.UnionType) or typing.get_origin(tp) is typing.Union:
        # TOML has no null: an optional field is simply omitted.
        (inner,) = [arg for arg in typing.get_args(tp) if arg is not type(None)]
        return _coerce(inner, value, key, base_dir)
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, key, base_dir)
    if typing.get_origin(tp) is tuple:
        (item_type, _ellipsis) = typing.get_args(tp)
        if isinstance(value, list):
            return tuple(
                _coerce(item_type, v, f"{key}[{i}]", base_dir) for i, v in enumerate(value)
            )
        raise ConfigError(f"{key}: expected array, got {type(value).__name__} {value!r}")
    if tp is bool:
        if isinstance(value, bool):
            return value
    elif tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif tp is str:
        if isinstance(value, str):
            return value
    elif tp is Path:
        if isinstance(value, str) and value:
            path = Path(value).expanduser()
            return (path if path.is_absolute() else base_dir / path).resolve()
    else:  # pragma: no cover - a field type the loader does not handle yet
        raise TypeError(f"{key}: unsupported config field type {tp!r}")
    name = "path string" if tp is Path else getattr(tp, "__name__", str(tp))
    raise ConfigError(f"{key}: expected {name}, got {type(value).__name__} {value!r}")
