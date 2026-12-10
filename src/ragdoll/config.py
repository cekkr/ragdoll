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

Sections: ``[inference]``, ``[retrieval]``, ``[planning]`` and ``[serve]``
(all kinds, defaults apply),
``[dataset]`` or ``[curate]`` (one of them for ``kind = "dataset"``: build a
dataset, or patch an existing one), ``[eval]`` (required for ``kind = "eval"``),
``[engine]`` (required for ``kind = "engine"`` and for the ``retrieved``
evaluation mode), ``[render]`` (``kind = "finetune"``: render training
conversations, ragdoll.finetune.traces). TOML arrays become tuples; arrays of tables
(``[[dataset.imports]]``) become tuples of sections.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import re
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.records import SPLITS

#: Version of the configuration format. Bump it on incompatible changes.
CONFIG_SCHEMA_VERSION = 1

#: Allowed values of ``RunConfig.kind``; also the first level under the runs dir.
RUN_KINDS = ("smoke", "dataset", "finetune", "eval", "engine", "teacher")

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

#: Evaluation modes: answer without any context, with the record's own context,
#: or with the context the engine retrieves from its graph store.
EVAL_MODES = ("closed_book", "with_context", "retrieved", "planned")

#: Graph store backends of the engine.
STORE_BACKENDS = ("memory", "cheetah")

#: Most planning rounds per request (a 4-hop trace needs 4 query rounds + 1 answer).
MAX_PLANNING_ROUNDS = 8

#: Task types the KG template builder (ragdoll.dataset.synthetic) generates.
TEMPLATE_TASK_TYPES = ("fact_qa", "multi_hop", "procedure", "unanswerable")

#: Trace patterns the world generator (ragdoll.dataset.worlds) produces.
WORLD_PATTERNS = ("known", "chain", "compare", "missing", "conflict")

#: External dataset formats ragdoll.dataset.importers reads.
IMPORT_FORMATS = ("musique",)

_DB_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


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
class WorldsConfig:
    """Procedurally generated fictional worlds and query traces over them (``[dataset.worlds]``)."""

    #: Worlds to generate; every world is one leakage group (all its records share a split).
    count: int = 40
    #: Entities per world.
    entities: int = 24
    #: Most facts with the same subject; keep it <= ``[planning] query_limit`` so one
    #: ``about`` query returns every fact about an entity.
    max_facts: int = 5
    #: Longest chain of ``about`` hops in ``chain`` and ``missing`` traces.
    max_hops: int = 3
    #: Trace patterns to generate (subset of :data:`WORLD_PATTERNS`).
    patterns: tuple[str, ...] = WORLD_PATTERNS
    #: Questions per pattern and world (fewer when the world has no fitting target).
    questions: int = 3
    #: Share of entities given a second, contradicting fact from another source.
    conflicts: float = 0.1
    #: Unrelated items in the first context of a trace.
    distractors: int = 2

    def __post_init__(self) -> None:
        _check(1 <= self.count <= 100_000, "dataset.worlds.count must be in [1, 100000]")
        _check(6 <= self.entities <= 500, "dataset.worlds.entities must be in [6, 500]")
        _check(2 <= self.max_facts <= 16, "dataset.worlds.max_facts must be in [2, 16]")
        _check(1 <= self.max_hops <= 3, "dataset.worlds.max_hops must be in [1, 3]")
        _check(bool(self.patterns), "dataset.worlds.patterns must not be empty")
        unknown = sorted(set(self.patterns) - set(WORLD_PATTERNS))
        _check(not unknown, f"dataset.worlds.patterns: unknown {unknown}; known: {WORLD_PATTERNS}")
        _check(1 <= self.questions <= 100, "dataset.worlds.questions must be in [1, 100]")
        _check(0 <= self.conflicts <= 0.5, "dataset.worlds.conflicts must be in [0, 0.5]")
        _check(0 <= self.distractors <= 16, "dataset.worlds.distractors must be in [0, 16]")


@dataclass(frozen=True)
class ImportConfig:
    """One external dataset file converted into records (``[[dataset.imports]]``)."""

    #: Source format: one of :data:`IMPORT_FORMATS`.
    format: str
    #: The downloaded file (never fetched by ragdoll).
    path: Path
    #: Licence of the data. Must equal the importer's verified licence when it has
    #: one; required (after you checked the terms) when it has none.
    licence: str | None = None
    #: Convert at most this many source examples, chosen by a hash of their ids
    #: (stable, independent of file order: source files are often sorted by type).
    limit: int | None = None
    #: Replace answer entities by invented names everywhere in the example, so
    #: the model cannot answer from what it memorized (lineage op ``counterfactual``).
    counterfactual: bool = False
    #: Splits the imported records may go to (by leakage group, fractions renormalized):
    #: e.g. ``["test"]`` for a source's own held-out set, ``["train", "validation"]``
    #: for its training set.
    splits: tuple[str, ...] = SPLITS

    def __post_init__(self) -> None:
        _check(self.format in IMPORT_FORMATS, f"dataset.imports.format must be in {IMPORT_FORMATS}")
        _check(
            bool(self.splits)
            and len(set(self.splits)) == len(self.splits)
            and set(self.splits) <= set(SPLITS),
            f"dataset.imports.splits must be distinct values of {SPLITS}",
        )
        _check(self.limit is None or self.limit > 0, "dataset.imports.limit must be > 0")
        _check(
            self.licence is None or self.licence.strip() != "",
            "dataset.imports.licence must not be empty",
        )


@dataclass(frozen=True)
class DatasetConfig:
    """Settings for building a dataset (ragdoll.dataset.build).

    Records come from any mix of three sources: templates over a knowledge
    graph (``kg_path``), generated worlds (``[dataset.worlds]``) and imported
    datasets (``[[dataset.imports]]``).
    """

    #: Licences records may carry; any other licence is a validation error.
    allowed_licences: tuple[str, ...]
    #: Knowledge-graph JSON file (ragdoll.knowledge format) for template records.
    kg_path: Path | None = None
    #: Template task types (subset of :data:`TEMPLATE_TASK_TYPES`).
    task_types: tuple[str, ...] = TEMPLATE_TASK_TYPES
    #: Unrelated context items added next to the relevant ones.
    distractors: int = 3
    #: Share of leakage groups assigned to the validation and test splits.
    validation_fraction: float = 0.15
    test_fraction: float = 0.25
    #: Character-shingle Jaccard similarity from which two questions in
    #: different splits are reported as near-duplicates.
    near_duplicate_threshold: float = 0.9
    worlds: WorldsConfig | None = None
    imports: tuple[ImportConfig, ...] = ()

    def __post_init__(self) -> None:
        _check(bool(self.allowed_licences), "dataset.allowed_licences must not be empty")
        _check(
            self.kg_path is not None or self.worlds is not None or bool(self.imports),
            "dataset: set kg_path, [dataset.worlds] and/or [[dataset.imports]]",
        )
        _check(bool(self.task_types), "dataset.task_types must not be empty")
        unknown = sorted(set(self.task_types) - set(TEMPLATE_TASK_TYPES))
        _check(not unknown, f"dataset.task_types: unknown {unknown}; known: {TEMPLATE_TASK_TYPES}")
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
class SelectConfig:
    """A stratified subset taken after patching (``ragdoll.dataset.select``)."""

    #: Records to keep (fewer only if the dataset is smaller).
    size: int
    #: Seed of the hash order records are picked in.
    seed: int = 0
    #: Shares of the splits (train, validation, test); renormalized to sum to 1.
    train_share: float = 0.7
    validation_share: float = 0.1
    test_share: float = 0.2

    def __post_init__(self) -> None:
        _check(self.size > 0, "curate.select.size must be > 0")
        shares = (self.train_share, self.validation_share, self.test_share)
        _check(all(x >= 0 for x in shares) and sum(shares) > 0, "curate.select shares must be >= 0")


@dataclass(frozen=True)
class TeacherConfig:
    """Model-written patches for a dataset (``ragdoll.dataset.teacher``)."""

    dataset_dir: Path | None = None
    dataset_run: str | None = None
    #: Splits to write patches for; never ``test`` (test records change only to fix defects).
    splits: tuple[str, ...] = ("train", "validation")
    #: Attempts per record: greedy first, then sampled at ``retry_temperature``.
    attempts: int = 2
    retry_temperature: float = 0.7
    #: At most this many records (in dataset order), for trial runs.
    limit: int | None = None
    #: Ask no model: check again the replies recorded by the latest teacher run of this
    #: name (on the same dataset) with the current checks.
    reuse_run: str | None = None

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "teacher: set exactly one of dataset_dir and dataset_run",
        )
        _check(
            bool(self.splits) and set(self.splits) <= {"train", "validation"},
            'teacher.splits must be "train" and/or "validation" (never test)',
        )
        _check(1 <= self.attempts <= 5, "teacher.attempts must be in 1..5")
        _check(0 <= self.retry_temperature <= 2, "teacher.retry_temperature must be in [0, 2]")
        _check(self.limit is None or self.limit > 0, "teacher.limit must be > 0")


@dataclass(frozen=True)
class CurateConfig:
    """Apply reviewed patch files to a dataset, producing a new one (ragdoll.dataset.curate)."""

    #: Licences records may carry after patching.
    allowed_licences: tuple[str, ...]
    #: Patch files (JSON Lines, ``ragdoll.dataset.curate`` format), applied in order.
    patches: tuple[Path, ...] = ()
    #: The dataset to patch: a directory, or the latest dataset run with this name.
    base_dir: Path | None = None
    base_run: str | None = None
    #: Latest finetune render run (``ragdoll.finetune.traces``) of the base dataset whose
    #: ``repairs.jsonl`` (and, with ``drops``, ``drops.jsonl``) are applied before ``patches``.
    render_run: str | None = None
    drops: bool = True
    #: Latest teacher run (``ragdoll.dataset.teacher``) of the base dataset whose
    #: ``patches.jsonl`` is applied after the render patches.
    teacher_run: str | None = None
    #: Keep a stratified subset after all patches.
    select: SelectConfig | None = None
    near_duplicate_threshold: float = 0.9

    def __post_init__(self) -> None:
        _check(
            (self.base_dir is None) != (self.base_run is None),
            "curate: set exactly one of base_dir and base_run",
        )
        _check(
            bool(self.patches)
            or self.render_run is not None
            or self.teacher_run is not None
            or self.select is not None,
            "curate: set patches, render_run, teacher_run and/or select",
        )
        _check(bool(self.allowed_licences), "curate.allowed_licences must not be empty")
        _check(
            0 < self.near_duplicate_threshold <= 1,
            "curate.near_duplicate_threshold must be in (0, 1]",
        )


@dataclass(frozen=True)
class RenderConfig:
    """Render a dataset as training conversations (ragdoll.finetune.traces)."""

    dataset_dir: Path | None = None
    dataset_run: str | None = None
    #: Splits to render.
    splits: tuple[str, ...] = SPLITS
    #: Render only the first N records of each split.
    limit: int | None = None

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "render: set exactly one of dataset_dir and dataset_run",
        )
        _check(bool(self.splits), "render.splits must not be empty")
        unknown = sorted(set(self.splits) - set(SPLITS))
        _check(not unknown, f"render.splits: unknown {unknown}; known: {SPLITS}")
        _check(self.limit is None or self.limit > 0, "render.limit must be > 0")


@dataclass(frozen=True)
class EvalConfig:
    """Settings for evaluating a model on a dataset split (ragdoll.finetune.evaluate)."""

    #: Dataset directory (a dataset run directory); exclusive with dataset_run.
    dataset_dir: Path | None = None
    #: Name of a dataset run; its latest run directory is used.
    dataset_run: str | None = None
    split: str = "test"
    #: Subset of EVAL_MODES to run, in this order (``retrieved`` needs ``[engine]``).
    modes: tuple[str, ...] = ("closed_book", "with_context")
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
class EngineConfig:
    """Knowledge sources and graph store of the engine (ragdoll.engine)."""

    #: Knowledge-graph JSON file loaded into the store.
    kg_path: Path | None = None
    #: Text/Markdown files or directories (``*.md``, ``*.txt``) ingested as chunks.
    documents: tuple[Path, ...] = ()
    #: Licence of the documents; required when ``documents`` is set.
    document_licence: str | None = None
    #: Target chunk length in words (paragraphs are never split below it).
    chunk_words: int = 60
    #: Store backend: one of :data:`STORE_BACKENDS`.
    store: str = "memory"
    #: cheetah server address; without a port a private local server is started.
    cheetah_host: str = "127.0.0.1"
    cheetah_port: int | None = None
    #: cheetah database the graph is written to (reset when the graph changes).
    cheetah_database: str = "ragdoll"

    def __post_init__(self) -> None:
        _check(
            self.kg_path is not None or bool(self.documents),
            "engine: set kg_path and/or documents",
        )
        _check(
            not self.documents or bool(self.document_licence),
            "engine.document_licence is required with engine.documents",
        )
        _check(10 <= self.chunk_words <= 1000, "engine.chunk_words must be in [10, 1000]")
        _check(self.store in STORE_BACKENDS, f"engine.store must be one of {STORE_BACKENDS}")
        _check(
            self.cheetah_port is None or 0 < self.cheetah_port < 65536,
            "engine.cheetah_port must be in [1, 65535]",
        )
        _check(
            _DB_NAME_RE.fullmatch(self.cheetah_database) is not None,
            "engine.cheetah_database must be 1-64 letters, digits, '_' or '-'",
        )


@dataclass(frozen=True)
class RetrievalConfig:
    """How the engine retrieves context (ragdoll.engine.retrieval)."""

    #: Lexical candidates fetched per question (at most 64, the query-layer limit).
    search_limit: int = 16
    #: Best lexical items whose entities seed the graph expansion.
    anchors: int = 4
    #: Graph expansion depth through entities; 0 retrieves lexically only.
    hops: int = 1
    #: Activation kept per hop (an item reached in one hop scores anchor x decay).
    hop_decay: float = 0.5
    #: Most items in the context.
    top_k: int = 8
    #: Most tokens of rendered context (``serialize_context``) handed to the model.
    token_budget: int = 1024

    def __post_init__(self) -> None:
        _check(1 <= self.search_limit <= 64, "retrieval.search_limit must be in [1, 64]")
        _check(0 <= self.anchors <= 64, "retrieval.anchors must be in [0, 64]")
        _check(0 <= self.hops <= 3, "retrieval.hops must be in [0, 3]")
        _check(0 < self.hop_decay <= 1, "retrieval.hop_decay must be in (0, 1]")
        _check(1 <= self.top_k <= 64, "retrieval.top_k must be in [1, 64]")
        _check(self.token_budget >= 16, "retrieval.token_budget must be >= 16")


@dataclass(frozen=True)
class PlanningConfig:
    """Model-driven query planning in the engine (ragdoll.engine.planner)."""

    #: Planning rounds after the first retrieval; 0 answers after retrieval alone.
    max_rounds: int = 0
    #: Largest ``limit`` of a planner ``search``/``about`` query (smaller ones are kept).
    query_limit: int = 5
    #: Most entities listed in a planning prompt.
    max_entities: int = 32

    def __post_init__(self) -> None:
        _check(
            0 <= self.max_rounds <= MAX_PLANNING_ROUNDS,
            f"planning.max_rounds must be in [0, {MAX_PLANNING_ROUNDS}]",
        )
        _check(1 <= self.query_limit <= 16, "planning.query_limit must be in [1, 16]")
        _check(1 <= self.max_entities <= 128, "planning.max_entities must be in [1, 128]")


def is_loopback(host: str) -> bool:
    """Whether ``host`` names this machine only (``localhost`` or a loopback address)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class ServeConfig:
    """The engine's local HTTP API (ragdoll.engine.serve)."""

    host: str = "127.0.0.1"
    #: TCP port; 0 picks a free one.
    port: int = 8765
    #: Allow a non-loopback ``host``. The API has no authentication.
    allow_remote: bool = False
    #: Largest request body accepted, in bytes.
    max_body_bytes: int = 65536

    def __post_init__(self) -> None:
        _check(bool(self.host), "serve.host must not be empty")
        _check(0 <= self.port < 65536, "serve.port must be in [0, 65535]")
        _check(
            self.allow_remote or is_loopback(self.host),
            f"serve.host {self.host!r} is not a loopback address; the API has no "
            "authentication, set serve.allow_remote = true to expose it anyway",
        )
        _check(
            1024 <= self.max_body_bytes <= 1 << 20,
            "serve.max_body_bytes must be in [1024, 1048576]",
        )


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
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)
    dataset: DatasetConfig | None = None
    curate: CurateConfig | None = None
    eval: EvalConfig | None = None
    engine: EngineConfig | None = None
    render: RenderConfig | None = None
    teacher: TeacherConfig | None = None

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
            self.kind != "dataset" or self.dataset is not None or self.curate is not None,
            'kind "dataset" requires a [dataset] or [curate] section',
        )
        _check(
            self.dataset is None
            or self.dataset.worlds is None
            or self.dataset.worlds.max_facts <= self.planning.query_limit,
            "dataset.worlds.max_facts must be <= planning.query_limit, or one about query "
            "cannot return every fact of an entity",
        )
        _check(
            self.dataset is None or self.curate is None,
            "[dataset] and [curate] are separate runs; use one of them",
        )

        _check(
            self.kind != "eval" or self.eval is not None, 'kind "eval" requires an [eval] section'
        )
        _check(
            self.kind != "teacher" or self.teacher is not None,
            'kind "teacher" requires a [teacher] section',
        )
        _check(
            self.kind != "engine" or self.engine is not None,
            'kind "engine" requires an [engine] section',
        )
        _check(
            self.eval is None or "retrieved" not in self.eval.modes or self.engine is not None,
            'eval mode "retrieved" requires an [engine] section',
        )
        _check(
            self.eval is None or "planned" not in self.eval.modes or self.planning.max_rounds > 0,
            'eval mode "planned" requires [planning] max_rounds > 0',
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
