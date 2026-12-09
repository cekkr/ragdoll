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

Sections for the dataset, fine-tuning and engine parts are added here when
those parts land, so every part reads the same format.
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

#: Version of the configuration format. Bump it on incompatible changes.
CONFIG_SCHEMA_VERSION = 1

#: Allowed values of ``RunConfig.kind``; also the first level under the runs dir.
RUN_KINDS = ("smoke", "dataset", "finetune", "eval", "engine")

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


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
