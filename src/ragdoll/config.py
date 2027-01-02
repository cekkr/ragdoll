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
evaluation mode), ``[probe]`` (``kind = "eval"``: self-checking questions about what a
training run has learned, ragdoll.finetune.probe), ``[render]`` (``kind = "finetune"``: render training
conversations, ragdoll.finetune.traces). TOML arrays become tuples; arrays of tables
(``[[dataset.imports]]``) become tuples of sections.

Every CLI also takes ``--set KEY=VALUE`` (repeatable, :func:`add_override_argument`):
``KEY`` is a dotted path (``eval.limit``, ``planning.max_rounds``, ``name``) and
``VALUE`` a TOML value (``3``, ``true``, ``["test"]``, ``"text"``; anything that is
not valid TOML is taken as a plain string; an empty VALUE removes the key, so its
default applies: ``--set eval.dataset_run= --set eval.dataset_dir=datasets/x``).
Overrides are applied to the parsed
file before validation, so they are checked like the file; relative paths given
on the command line resolve against the current directory. ``run.json`` records
the resulting config.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import ipaddress
import math
import os
import re
import tomllib
import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.lexicon import LANGUAGES
from ragdoll.records import SPLITS, TRACE_PATTERNS

#: Version of the configuration format. Bump it on incompatible changes.
CONFIG_SCHEMA_VERSION = 1

#: Allowed values of ``RunConfig.kind``; also the first level under the runs dir.
#: File name of the GGUF an export run writes (``ragdoll.finetune.export``).
EXPORTED_GGUF = "model.gguf"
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
TEMPLATE_TASK_TYPES = ("fact_qa", "multi_hop", "procedure", "unanswerable", "not_in_graph")

#: Trace patterns the world generator (ragdoll.dataset.worlds) produces.
WORLD_PATTERNS = (
    "known",
    "chain",
    "compare",
    "missing",
    "conflict",
    "inverse",
    "lookup",
    "procedure",
)

#: External dataset formats ragdoll.dataset.importers reads.
IMPORT_FORMATS = ("musique", "kqapro", "opc-sft", "wordnet")
#: Import formats that read ``pitfalls`` and ``execute``.
CODE_IMPORT_FORMATS = ("opc-sft",)

_DB_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


class ConfigError(ValueError):
    """Raised for an unreadable, malformed or invalid run configuration."""


@dataclass(frozen=True)
class InferenceConfig:
    """Settings for local inference on a GGUF model (llama.cpp backend)."""

    #: GGUF file; ``None`` (and no ``gguf_run``) means ``ragdoll.paths.reference_gguf_path()``.
    gguf_path: Path | None = None
    #: Latest export run (``ragdoll.finetune.export``) of this name: its ``model.gguf``.
    gguf_run: str | None = None
    #: Context window in tokens.
    n_ctx: int = 8192
    #: Layers offloaded to the GPU (Metal/CUDA/ROCm); -1 offloads all of them, 0 keeps
    #: all work off the GPU.
    n_gpu_layers: int = -1
    #: Offload only if the model fits in free GPU memory when it is loaded, and run on
    #: the CPU otherwise (``ragdoll.backends.gpu``).
    gpu_when_free: bool = False
    #: With ``gpu_when_free``: GPU memory (GiB) that must stay free once the model is loaded.
    gpu_reserve_gib: float = 2.0
    #: With ``gpu_when_free``: the highest load (percent) other work may put on the GPU.
    gpu_max_busy: int = 50
    #: CPU threads; ``None`` lets llama.cpp choose.
    n_threads: int | None = None
    #: Upper bound on generated tokens per request.
    max_tokens: int = 512
    #: Sampling temperature; 0 selects greedy decoding.
    temperature: float = 0.0
    #: Let the model emit a reasoning block before its answer.
    enable_thinking: bool = False
    #: Try greedy guided plans first, retrying noncanonical replies with the grammar.
    fast_guided: bool = False

    def __post_init__(self) -> None:
        _check(self.n_ctx > 0, "inference.n_ctx must be > 0")
        _check(self.n_gpu_layers >= -1, "inference.n_gpu_layers must be >= -1")
        _check(
            not (self.gpu_when_free and self.n_gpu_layers == 0),
            "inference.gpu_when_free needs n_gpu_layers other than 0",
        )
        _check(
            math.isfinite(self.gpu_reserve_gib) and self.gpu_reserve_gib >= 0,
            "inference.gpu_reserve_gib must be finite and >= 0",
        )
        _check(0 <= self.gpu_max_busy <= 100, "inference.gpu_max_busy must be in [0, 100]")
        _check(self.n_threads is None or self.n_threads > 0, "inference.n_threads must be > 0")
        _check(self.max_tokens > 0, "inference.max_tokens must be > 0")
        _check(self.temperature >= 0, "inference.temperature must be >= 0")
        _check(
            self.gguf_path is None or self.gguf_run is None,
            "inference: set at most one of gguf_path and gguf_run",
        )

    def resolved_gguf_path(self) -> Path:
        """Return the GGUF file to load: the configured one, an export run's, or the reference."""
        if self.gguf_path is not None:
            return self.gguf_path
        if self.gguf_run is not None:
            from ragdoll.runs import latest_run  # runs imports this module

            run = latest_run("finetune", self.gguf_run)
            if run is None:
                raise ConfigError(f"inference.gguf_run: no finetune run named {self.gguf_run!r}")
            return run / EXPORTED_GGUF
        return paths.reference_gguf_path()


@dataclass(frozen=True)
class WorldsConfig:
    """Procedurally generated fictional worlds and query traces over them (``[dataset.worlds]``)."""

    #: Worlds to generate; every world is one leakage group (all its records share a split).
    count: int = 40
    #: First world index, to give additional batches unused ids and leakage groups.
    start_index: int = 0
    #: Entities per world.
    entities: int = 24
    #: Most facts with the same subject; keep it <= ``[planning] query_limit`` so one
    #: ``about`` query returns every fact about an entity.
    max_facts: int = 5
    #: Longest chain of ``about`` hops in ``chain`` and ``missing`` traces.
    max_hops: int = 3
    #: Trace patterns to generate. The opt-in ``evidence`` generates three related traces;
    #: the opt-in ``profile`` asks for two attributes, one of which may not be recorded.
    patterns: tuple[str, ...] = WORLD_PATTERNS
    #: Questions per pattern and world (fewer when the world has no fitting target).
    questions: int = 3
    #: Share of entities given a second, contradicting fact from another source.
    conflicts: float = 0.1
    #: Unrelated items in the first context of a trace.
    distractors: int = 2
    #: Prefer distractors that match a required or missing predicate on another entity.
    matched_distractors: bool = False
    #: Share of devices given a branching service procedure (``procedure`` traces).
    procedures: float = 0.5

    def __post_init__(self) -> None:
        _check(1 <= self.count <= 100_000, "dataset.worlds.count must be in [1, 100000]")
        _check(self.start_index >= 0, "worlds.start_index must be >= 0")
        _check(6 <= self.entities <= 500, "dataset.worlds.entities must be in [6, 500]")
        _check(2 <= self.max_facts <= 16, "dataset.worlds.max_facts must be in [2, 16]")
        _check(1 <= self.max_hops <= 5, "dataset.worlds.max_hops must be in [1, 5]")
        _check(bool(self.patterns), "dataset.worlds.patterns must not be empty")
        allowed = (*WORLD_PATTERNS, "evidence", "profile")
        unknown = sorted(set(self.patterns) - set(allowed))
        _check(not unknown, f"dataset.worlds.patterns: unknown {unknown}; known: {allowed}")
        _check(
            "evidence" not in self.patterns or self.max_hops >= 2,
            "dataset.worlds: evidence needs max_hops >= 2",
        )
        _check(1 <= self.questions <= 100, "dataset.worlds.questions must be in [1, 100]")
        _check(0 <= self.conflicts <= 0.5, "dataset.worlds.conflicts must be in [0, 0.5]")
        _check(0 <= self.distractors <= 16, "dataset.worlds.distractors must be in [0, 16]")
        _check(0 <= self.procedures <= 1, "dataset.worlds.procedures must be in [0, 1]")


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
    #: Convert exactly the examples of this reviewed list (``musique`` only): JSON with
    #: ``questions``, each with the record ``id`` and ``question``, e.g. a validation panel.
    #: Groups are still computed over the whole file. Ids of other files are left to their
    #: own import; the build fails if no import makes a listed record.
    records: Path | None = None
    #: Replace answer entities by invented names everywhere in the example, so
    #: the model cannot answer from what it memorized (lineage op ``counterfactual``).
    counterfactual: bool = False
    #: Splits the imported records may go to (by leakage group, fractions renormalized):
    #: e.g. ``["test"]`` for a source's own held-out set, ``["train", "validation"]``
    #: for its training set.
    splits: tuple[str, ...] = SPLITS
    #: Code imports (``opc-sft``): pitfall catalogue (KG JSON, ``ragdoll.pitfalls``) whose
    #: pitfalls the traces look up; without it the traces query only the function.
    pitfalls: Path | None = None
    #: Code imports: run each reference solution against its tests in a child Python
    #: (``ragdoll.code.run_tests``) and skip it unless all pass. Executes dataset code.
    execute: bool = False
    #: Code imports: example calls shown in the graph (the other tests stay hidden).
    visible_tests: int = 2

    def __post_init__(self) -> None:
        _check(self.format in IMPORT_FORMATS, f"dataset.imports.format must be in {IMPORT_FORMATS}")
        _check(
            self.format in CODE_IMPORT_FORMATS
            or (self.pitfalls is None and not self.execute and self.visible_tests == 2),
            f"dataset.imports: pitfalls, execute and visible_tests are for {CODE_IMPORT_FORMATS}",
        )
        _check(
            self.format != "wordnet" or not self.counterfactual,
            "wordnet does not support counterfactual",
        )
        _check(1 <= self.visible_tests <= 4, "dataset.imports.visible_tests must be in [1, 4]")
        _check(
            bool(self.splits)
            and len(set(self.splits)) == len(self.splits)
            and set(self.splits) <= set(SPLITS),
            f"dataset.imports.splits must be distinct values of {SPLITS}",
        )
        _check(self.limit is None or self.limit > 0, "dataset.imports.limit must be > 0")
        _check(
            self.records is None or (self.format == "musique" and self.limit is None),
            "dataset.imports.records is for musique and excludes limit",
        )
        _check(
            self.licence is None or self.licence.strip() != "",
            "dataset.imports.licence must not be empty",
        )


@dataclass(frozen=True)
class QuestionsConfig:
    """Written questions about one document (``ragdoll.dataset.questions``)."""

    #: JSON Lines file of questions with expected answers and quoted evidence.
    path: Path
    #: The document they are about, cut as the engine does with ``positions = true``.
    document: Path
    document_licence: str
    #: Licence of the questions themselves.
    licence: str
    #: Must equal ``[engine] chunk_words``, or gold citations name other passages.
    chunk_words: int = 60

    def __post_init__(self) -> None:
        _check(10 <= self.chunk_words <= 1000, "questions.chunk_words must be in [10, 1000]")


@dataclass(frozen=True)
class DatasetConfig:
    """Settings for building a dataset (ragdoll.dataset.build).

    Records come from fictional histories (histories and history_contrasts),
    templates over a knowledge graph (``kg_path``), generated worlds
    (``[dataset.worlds]``) and imported datasets (``[[dataset.imports]]``).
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
    #: Number of generated timelines. Zero disables this source.
    histories: int = 0
    #: Independent fictional projects with matched evidence pairs.
    history_contrasts: int = 0
    #: Written questions about a document (``[dataset.questions]``). Evaluation only.
    questions: QuestionsConfig | None = None

    def __post_init__(self) -> None:
        _check(bool(self.allowed_licences), "dataset.allowed_licences must not be empty")
        _check(
            self.kg_path is not None
            or self.worlds is not None
            or bool(self.imports)
            or self.histories > 0
            or self.history_contrasts > 0
            or self.questions is not None,
            "dataset: set kg_path, [dataset.worlds], [[dataset.imports]], [dataset.questions], "
            "histories or history_contrasts",
        )
        _check(
            self.questions is None or self.kg_path is None,
            "dataset: [dataset.questions] brings its own graph and excludes kg_path",
        )
        _check(0 <= self.histories <= 10000, "dataset.histories must be in [0, 10000]")
        _check(
            0 <= self.history_contrasts <= 10000, "dataset.history_contrasts must be in [0, 10000]"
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


#: Probe kinds ``ragdoll.probes`` composes, and what ``[probe]`` compares.
PROBE_KINDS = ("chain", "compare", "link", "bridge", "holders", "profile", "values")
PROBE_SLICES = ("old", "new", "unseen")
PROBE_WORDINGS = ("plain", "indirect", "both")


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
    #: Check again, with the current checks, the replies recorded by the latest teacher
    #: run of this name. On a rebuilt dataset, records whose text changed since (or that
    #: run did not try) are asked to the model; with none, no model is loaded.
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
class WordingsConfig:
    """Supervisor-written wordings of probe questions (``ragdoll.dataset.probes``)."""

    dataset_dir: Path | None = None
    dataset_run: str | None = None
    #: Splits whose graphs the probes come from; never ``test``.
    splits: tuple[str, ...] = ("train", "validation")
    kinds: tuple[str, ...] = PROBE_KINDS
    #: Probes to word, spread over splits, sources and kinds.
    count: int = 200
    #: Attempts per probe: greedy first, then sampled at ``retry_temperature``.
    attempts: int = 2
    retry_temperature: float = 0.7

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "wordings: set exactly one of dataset_dir and dataset_run",
        )
        _check(
            bool(self.splits) and set(self.splits) <= {"train", "validation"},
            'wordings.splits must be "train" and/or "validation" (never test)',
        )
        _check(
            bool(self.kinds) and set(self.kinds) <= set(PROBE_KINDS),
            f"wordings.kinds must be a subset of {PROBE_KINDS}",
        )
        _check(1 <= self.count <= 100_000, "wordings.count must be in [1, 100000]")
        _check(1 <= self.attempts <= 5, "wordings.attempts must be in 1..5")
        _check(0 <= self.retry_temperature <= 2, "wordings.retry_temperature must be in [0, 2]")


#: Knowledge sources :class:`SynthConfig` draws chains from.
SYNTH_SOURCES = ("worlds", "kqapro", "lessons")
#: Record variants of one synthesized chain (``counterfactual`` only for real entities).
SYNTH_VARIANTS = ("plain", "counterfactual", "absent")


@dataclass(frozen=True)
class SynthConfig:
    """LLM-guided step-by-step query traces (``ragdoll.dataset.synth``, ``kind = "teacher"``).

    Code draws a chain of facts from a knowledge source; the teacher model
    (``[inference]``) writes the sub-question of each step, the question and a
    cited step-by-step answer; code checks every step against the graph.
    """

    #: Sources, in order: ``worlds`` (fresh fictional worlds) and/or ``kqapro``
    #: (neighbourhoods of real Wikidata entities from the KQA Pro knowledge base).
    sources: tuple[str, ...] = ("worlds", "kqapro")
    #: Reviewed train JSONL for the standalone lessons source.
    lesson_path: Path | None = None
    #: First world index and number of worlds (indexes no other dataset uses).
    worlds_start: int = 90000
    worlds_count: int = 100
    #: Chains asked per world.
    chains_per_world: int = 2
    #: KQA Pro ``kb.json``; required with the ``kqapro`` source.
    kqapro_kb: Path | None = None
    #: Episodes (one chain each) drawn from the knowledge base.
    kqapro_episodes: int = 400
    #: Licence of the KQA Pro knowledge base (CC BY-SA 4.0, see ragdoll.dataset.kqapro).
    kqapro_licence: str = "CC-BY-SA-4.0"
    #: Facts per chain, the answer's fact included.
    min_hops: int = 2
    max_hops: int = 3
    #: Optional guided training depth cycle. Validation and test keep the uniform schedule.
    train_hops: tuple[int, ...] = ()
    #: Variants written per chain; ``counterfactual`` applies to real entities only.
    variants: tuple[str, ...] = SYNTH_VARIANTS
    #: Facts per entity in a knowledge-base episode (<= ``[planning] query_limit``).
    max_facts: int = 5
    #: Distractor facts in the first context (same predicate as the answer, other entity).
    distractors: int = 2
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    #: Model attempts per question and per answer: greedy, then sampled.
    attempts: int = 2
    retry_temperature: float = 0.7
    #: Entities of this dataset's test split are never used (no answer of a held-out
    #: question is changed or rehearsed); a directory or the latest dataset run of the name.
    exclude_dir: Path | None = None
    exclude_run: str | None = None
    #: More held-out sets whose test-split entities are never used: the latest dataset
    #: or synth run of each name (e.g. an earlier synth batch, whose test split is a probe).
    exclude_runs: tuple[str, ...] = ()
    #: At most this many chains in all, for trial runs.
    limit: int | None = None

    def __post_init__(self) -> None:
        if "lessons" in self.sources or self.lesson_path is not None:
            _check(
                self.sources == ("lessons",) and self.lesson_path is not None,
                'synth.lesson_path requires sources = ["lessons"] and vice versa',
            )
            _check(
                not (self.exclude_dir or self.exclude_run or self.exclude_runs or self.train_hops),
                "lessons require reviewed train inputs without exclusions or train_hops",
            )
            _check(self.max_facts >= 3, "lessons require synth.max_facts >= 3")
        _check(bool(self.sources), "synth.sources must not be empty")
        unknown = sorted(set(self.sources) - set(SYNTH_SOURCES))
        _check(not unknown, f"synth.sources: unknown {unknown}; known: {SYNTH_SOURCES}")
        _check(
            "kqapro" not in self.sources or self.kqapro_kb is not None,
            "synth.kqapro_kb is required with the kqapro source",
        )
        _check(self.worlds_start >= 0 and self.worlds_count >= 0, "synth.worlds_* must be >= 0")
        _check(1 <= self.chains_per_world <= 20, "synth.chains_per_world must be in 1..20")
        _check(self.kqapro_episodes >= 0, "synth.kqapro_episodes must be >= 0")
        _check(1 <= self.min_hops <= self.max_hops <= 5, "synth: 1 <= min_hops <= max_hops <= 5")
        if self.train_hops:
            _check(
                set(self.train_hops) == set(range(self.min_hops, self.max_hops + 1))
                and all(self.train_hops.count(h) <= 2 for h in self.train_hops),
                "synth.train_hops must cover each configured depth once or twice",
            )
        _check(bool(self.variants), "synth.variants must not be empty")
        unknown = sorted(set(self.variants) - set(SYNTH_VARIANTS))
        _check(not unknown, f"synth.variants: unknown {unknown}; known: {SYNTH_VARIANTS}")
        _check(2 <= self.max_facts <= 16, "synth.max_facts must be in 2..16")
        _check(0 <= self.distractors <= 8, "synth.distractors must be in 0..8")
        _check(
            0 <= self.validation_fraction < 1
            and 0 <= self.test_fraction < 1
            and self.validation_fraction + self.test_fraction < 1,
            "synth: validation_fraction + test_fraction must be in [0, 1)",
        )
        _check(1 <= self.attempts <= 5, "synth.attempts must be in 1..5")
        _check(0 <= self.retry_temperature <= 2, "synth.retry_temperature must be in [0, 2]")
        _check(
            self.exclude_dir is None or self.exclude_run is None,
            "synth: set at most one of exclude_dir and exclude_run",
        )
        _check(self.limit is None or self.limit > 0, "synth.limit must be > 0")


@dataclass(frozen=True)
class GroundingConfig:
    """Strict grounding of answers in the context (``ragdoll.grounding``).

    With ``strict``, an answer that cites nothing, cites an id outside its
    context, or states a name or number that neither the question nor the
    cited items contain is replaced by the refusal sentence: the answer must
    come from the graph, never from what the model remembers. Used by the
    engine (every interface) and by evaluation in the modes with context.
    """

    strict: bool = False


@dataclass(frozen=True)
class PitfallConfig:
    """Catching known mistakes in answers (``ragdoll.pitfalls``, ``[pitfalls]``).

    With ``check``, the engine looks for every pitfall of its graph (``[engine]
    pitfalls`` catalogues and any ``pitfall`` entity of ``kg_path``) in the
    Python code of each answer; when one is found it asks the model to revise
    the answer with the pitfall's facts added to the context, up to
    ``max_revisions`` times, and records the hits and drafts.
    """

    check: bool = False
    max_revisions: int = 1

    def __post_init__(self) -> None:
        _check(1 <= self.max_revisions <= 3, "pitfalls.max_revisions must be in [1, 3]")


@dataclass(frozen=True)
class ExpandConfig:
    """Add stratified train and validation records from a verified candidate pool."""

    pool_dir: Path | None = None
    pool_version: str = ""
    multiplier: int = 3
    #: Add this many records to each split instead of ``multiplier`` (set either or both;
    #: an unset one adds none).
    train_records: int | None = None
    validation_records: int | None = None
    #: Only pool records whose query-trace pattern is listed (records without a trace never).
    patterns: tuple[str, ...] = ()
    #: Only pool records whose selection stratum (``ragdoll.dataset.select.stratum``) starts
    #: with one of these, e.g. ``"kqapro:"``.
    strata: tuple[str, ...] = ()
    #: Only pool records changed by a patch whose id starts with one of these, e.g.
    #: ``"retry."`` (``[render] retry_searches``).
    lineage: tuple[str, ...] = ()
    pool_run: str | None = None

    def __post_init__(self) -> None:
        _check(
            (self.pool_dir is None) != (self.pool_run is None) and self.pool_run != "",
            "curate.expand: set exactly one of pool_dir and pool_run",
        )
        _check(bool(self.pool_version), "curate.expand.pool_version must not be empty")
        _check(self.multiplier >= 2, "curate.expand.multiplier must be >= 2")
        for key in ("train_records", "validation_records"):
            value = getattr(self, key)
            _check(value is None or value >= 0, f"curate.expand.{key} must be >= 0")
        counts = self.split_counts()
        _check(counts is None or any(counts.values()), "curate.expand adds no records")
        unknown = sorted(set(self.patterns) - set(TRACE_PATTERNS))
        _check(not unknown, f"curate.expand.patterns: unknown {unknown}")
        _check(all(self.strata), "curate.expand.strata must not contain empty strings")
        _check(all(self.lineage), "curate.expand.lineage must not contain empty strings")

    def split_counts(self) -> dict[str, int] | None:
        """Fixed additions per split, or None when ``multiplier`` applies."""
        if self.train_records is None and self.validation_records is None:
            return None
        return {"train": self.train_records or 0, "validation": self.validation_records or 0}


@dataclass(frozen=True)
class ReasoningConfig:
    """Unseen MuSiQue questions of the kinds the model gets wrong (``[curate.reasoning]``)."""

    pool_dir: Path | None = None
    pool_run: str | None = None
    pool_version: str = ""
    #: Most questions whose answer takes at least ``min_links`` passages.
    chains: int = 800
    min_links: int = 3
    #: Most questions that share their last passage with a question of another answer.
    contrasts: int = 200
    #: Most questions that end in the same single-hop question, and so in the same answer.
    per_answer: int = 4
    #: Competing passages shown next to the evidence.
    distractors: int = 4

    def __post_init__(self) -> None:
        _check(
            (self.pool_dir is None) != (self.pool_run is None) and self.pool_run != "",
            "curate.reasoning: set exactly one of pool_dir and pool_run",
        )
        _check(bool(self.pool_version), "curate.reasoning.pool_version must not be empty")
        _check(
            self.chains >= 0 and self.contrasts >= 0 and self.chains + self.contrasts > 0,
            "curate.reasoning: chains and contrasts must be >= 0 and not both 0",
        )
        _check(2 <= self.min_links <= 4, "curate.reasoning.min_links must be in [2, 4]")
        _check(self.per_answer >= 1, "curate.reasoning.per_answer must be >= 1")
        _check(1 <= self.distractors <= 8, "curate.reasoning.distractors must be in [1, 8]")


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
    #: Latest synth run (``ragdoll.dataset.synth``) whose ``patches.jsonl`` (``add`` patches of
    #: train and validation records) is applied after the teacher patches.
    synth_run: str | None = None
    #: Keep a stratified subset after all patches.
    select: SelectConfig | None = None
    #: Generate additional fictional records as add patches for train and validation.
    worlds: WorldsConfig | None = None
    worlds_validation_fraction: float = 0.2
    expand: ExpandConfig | None = None
    #: Several pools added one after the other (``[[curate.parts]]``, each like ``expand``).
    parts: tuple[ExpandConfig, ...] = ()
    #: Add matched guided stop, lookup and missing-evidence cases from training chains.
    guided_readiness: bool = False
    #: Pair complete and one-search-short passage contexts in training only.
    passage_readiness: bool = False
    #: Extra competing passages common to both views.
    passage_distractors: int = 0
    #: Include a lookup for the first support despite a visible answer.
    passage_bridge: bool = False
    #: Add unseen MuSiQue questions aimed at measured reasoning mistakes, training only.
    reasoning: ReasoningConfig | None = None
    near_duplicate_threshold: float = 0.9

    def __post_init__(self) -> None:
        _check(
            (self.base_dir is None) != (self.base_run is None),
            "curate: set exactly one of base_dir and base_run",
        )
        has_edits = (
            bool(self.patches)
            or self.render_run is not None
            or self.teacher_run is not None
            or self.synth_run is not None
            or self.select is not None
            or self.worlds is not None
        )
        _check(
            0 <= self.passage_distractors <= 4
            and (self.passage_readiness or not self.passage_distractors),
            "curate.passage_distractors requires passage_readiness and must be in [0, 4]",
        )
        _check(
            not self.passage_bridge or self.passage_readiness,
            "curate.passage_bridge requires passage_readiness",
        )
        readiness = self.guided_readiness or self.passage_readiness
        _check(
            has_edits
            or self.expand is not None
            or bool(self.parts)
            or readiness
            or self.reasoning is not None,
            "curate: set patches, render_run, teacher_run, synth_run, select, worlds, expand "
            "parts, guided_readiness, passage_readiness or reasoning",
        )
        _check(
            self.reasoning is None or not (has_edits or self.expand or self.parts or readiness),
            "curate.reasoning runs on its own",
        )
        _check(
            not (self.guided_readiness and self.passage_readiness)
            and not (readiness and (has_edits or self.expand or self.parts)),
            "curate.guided_readiness and passage_readiness each run on their own",
        )
        _check(
            not (has_edits and (self.expand is not None or self.parts)),
            "curate.expand and curate.parts must run on their own to preserve all base records",
        )
        _check(self.expand is None or not self.parts, "curate: set at most one of expand and parts")
        _check(bool(self.allowed_licences), "curate.allowed_licences must not be empty")
        _check(
            0 < self.worlds_validation_fraction < 1,
            "curate.worlds_validation_fraction must be in (0, 1)",
        )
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
    #: Repair a search that misses its paragraph with a second, shorter search
    #: (``ragdoll.finetune.traces.retry_rounds``) before giving the trace up.
    retry_searches: bool = False

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "render: set exactly one of dataset_dir and dataset_run",
        )
        _check(bool(self.splits), "render.splits must not be empty")
        unknown = sorted(set(self.splits) - set(SPLITS))
        _check(not unknown, f"render.splits: unknown {unknown}; known: {SPLITS}")
        _check(self.limit is None or self.limit > 0, "render.limit must be > 0")


#: Refusal steps ``[sft] empty_context_kinds`` may add.
EMPTY_CONTEXT_KINDS = ("closed_book", "empty_retrieval", "unrelated_context")
#: The refusals added when ``empty_context_kinds`` is not set.
DEFAULT_EMPTY_CONTEXT_KINDS = ("closed_book", "empty_retrieval")


@dataclass(frozen=True)
class SftConfig:
    """Token-exact supervised training data (``ragdoll.finetune.sft``, ``kind = "finetune"``).

    Steps are replayed with the run's ``[retrieval]`` and ``[planning]`` settings,
    rendered with the chat template of ``[inference]``'s GGUF and tokenized by
    llama.cpp, so training sees exactly the token ids inference sees.
    """

    dataset_dir: Path | None = None
    dataset_run: str | None = None
    splits: tuple[str, ...] = ("train", "validation")
    #: Longest prompt + completion in tokens; longer steps are left out and reported.
    max_tokens: int = 8192
    #: Prompt/completion texts kept in ``sft.json`` for the tokenizer parity check.
    parity_samples: int = 24
    #: Add answer examples with complete lexical/graph retrieval from train trace graphs.
    retrieved_answers: bool = False
    #: Fit augmented train answers by removing low-ranked, uncited retrieval items.
    fit_retrieved_answers: bool = False
    #: Train paired revise/keep decisions for lessons with an explicit wrong draft.
    lesson_reviews: bool = False
    #: Keep only the first copy of identical training prompt/target token pairs.
    deduplicate_train: bool = False
    #: Add distinct answers with the complete expected evidence of train traces.
    gold_answers: bool = False
    #: English graph questions with full evidence and with evidence removed.
    validation_pairs: bool = False
    #: Share of train questions (by id hash) that also get refusals with no or empty context.
    empty_context_share: float = 0.0
    #: Which of those refusals: ``closed_book`` (no context, ``I do not know.``),
    #: ``empty_retrieval`` (an empty context, the not-in-context sentence) and
    #: ``unrelated_context`` (only first-context facts about other entities, the
    #: not-in-context sentence with no citation).
    empty_context_kinds: tuple[str, ...] = DEFAULT_EMPTY_CONTEXT_KINDS

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "sft: set exactly one of dataset_dir and dataset_run",
        )
        _check(bool(self.splits), "sft.splits must not be empty")
        _check(
            not self.fit_retrieved_answers or self.retrieved_answers,
            "sft.fit_retrieved_answers requires retrieved_answers",
        )
        _check("test" not in self.splits, "sft.splits: the test split is never training data")
        unknown = sorted(set(self.splits) - set(SPLITS))
        _check(not unknown, f"sft.splits: unknown {unknown}; known: {SPLITS}")
        _check(256 <= self.max_tokens <= 262144, "sft.max_tokens must be in 256..262144")
        _check(0 <= self.parity_samples <= 1000, "sft.parity_samples must be in 0..1000")
        _check(0 <= self.empty_context_share <= 1, "sft.empty_context_share must be in 0..1")
        _check(bool(self.empty_context_kinds), "sft.empty_context_kinds must not be empty")
        unknown_kinds = sorted(set(self.empty_context_kinds) - set(EMPTY_CONTEXT_KINDS))
        _check(
            not unknown_kinds,
            f"sft.empty_context_kinds: unknown {unknown_kinds}; known: {EMPTY_CONTEXT_KINDS}",
        )


@dataclass(frozen=True)
class CheckpointEvalConfig:
    """Optional CPU generation scoring of the training run's rolling adapter."""

    config: Path
    every_hours: float = 1.5
    scratch_dir: Path | None = None

    def __post_init__(self) -> None:
        _check(
            1 <= self.every_hours * 3600 < float("inf"),
            "train.checkpoint_eval.every_hours must be finite and at least one second",
        )


@dataclass(frozen=True)
class TrainConfig:
    """LoRA fine-tuning of the BF16 base model (``ragdoll.finetune.train``)."""

    #: Token data: exactly one of an ``sft`` run directory or the latest run of that name.
    sft_dir: Path | None = None
    sft_run: str | None = None
    #: Prior training run supplying a recovery checkpoint or its saved validation adapter.
    resume_from: Path | None = None
    #: With ``resume_from``: learning rate at the resumed step. The rest of the schedule keeps
    #: its shape and still ends at zero. Leave it out when that run is itself resumed.
    resume_learning_rate: float | None = None
    #: With ``resume_from``: from the resumed step on, the share of the rate the schedule would
    #: still have is raised to this power. Above 1 the rate falls faster and still ends at zero.
    #: The checkpoint keeps it, so leave it out when that run is itself resumed.
    resume_lr_decay: float | None = None
    #: With ``resume_from``: accept other token data than the saved run used. The best adapter
    #: is scored again on the new validation split and earlier losses are set aside.
    resume_new_data: bool = False
    #: Warm start: a LoRA adapter directory, or a training run directory (its ``adapter/``),
    #: whose weights (and LoRA shape) initialize this run; AdamW starts fresh.
    init_adapter: Path | None = None
    #: Warm start from the latest finetune run of this name (its best ``adapter/``).
    init_run: str | None = None
    #: Write a rolling recovery checkpoint every N optimizer steps. Zero disables this trigger.
    checkpoint_every: int = 5
    #: Also write a rolling checkpoint at the next safe step boundary after each interval.
    checkpoint_interval_seconds: int = 0
    #: Generate on a fixed validation sample in a separate CPU process.
    checkpoint_eval: CheckpointEvalConfig | None = None
    #: Base model directory (Hugging Face layout); ``None`` = ``ragdoll.paths.reference_model_dir()``.
    base_model_dir: Path | None = None
    #: Regex (full match) of module names that get LoRA adapters.
    lora_targets: str = (
        r"model\.language_model\.layers\.\d+\."
        r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
        r"|mlp\.(gate|up|down)_proj)"
    )
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 2.0
    #: Optimizer steps limit (``None`` = from ``epochs``); for smoke runs.
    max_steps: int | None = None
    #: Examples (prompt + completion) per optimizer step; one sequence per forward pass.
    grad_accumulation: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    #: With ``gradient_checkpointing`` on a CUDA or ROCm GPU: keep the activations of as many
    #: layers as fit in the free memory instead of recomputing them. Never changes training.
    keep_activations: bool = True
    #: GPU memory in GiB that kept activations leave free, for the display and other programs.
    gpu_reserve_gib: float = 1.0
    #: ``auto`` (CUDA/ROCm, then MPS, then CPU), ``cuda``, ``mps`` or ``cpu``.
    device: str = "auto"
    #: Validation loss every N optimizer steps (0 = only at the end).
    eval_every: int = 50
    #: Stop after this many validation checks without a meaningful loss reduction. Zero disables it.
    early_stopping_patience: int = 0
    #: Minimum absolute loss reduction that resets the patience counter.
    early_stopping_min_delta: float = 0.0
    #: Minimum training passes before a validation plateau can stop the run.
    early_stopping_min_epochs: float = 0.0
    #: Wall-clock budget in hours for this process (``None`` = none): the step that crosses
    #: it is validated and training stops (``stop_reason`` ``time_limit``); the best adapter
    #: is kept as usual. Set ``max_steps`` near the budget so the learning rate decays in time.
    max_hours: float | None = None
    #: Score validation loss on this many validation examples (a fixed subset in hash order
    #: of record and step); ``None`` = all. A full pass over thousands costs most of an hour.
    validation_examples: int | None = None
    evaluate_before: bool = False
    #: Multiply the first completion token's contribution during training only.
    first_token_weight: float = 1.0
    #: Weight the first token distinguishing query from answer on planning steps.
    plan_action_weight: float = 1.0
    #: Weight the first token of the cited MuSiQue extraction.
    passage_answer_weight: float = 1.0
    #: Spread examples for each SFT objective across the epoch.
    mixed_batches: bool = False
    #: Reserve this many rows of each optimizer step for one SFT source.
    batch_source: str | None = None
    source_examples: int = 0
    #: Bound long completions' influence by averaging per example.
    average_examples: bool = False
    #: Run examples together, right-padded, up to this many padded tokens a pass
    #: (0: one example a pass). Speed and memory only: the loss stays the same.
    pass_tokens: int = 0
    #: Write a readable transcript of the whole batch (prompt, reference reply, loss, tokens
    #: the model would choose differently) at the first and every Nth optimizer step, of the
    #: worst examples of each validation, and one ``examples.jsonl`` line per example.
    #: Zero turns all of them off. Never changes training.
    transcript_every: int = 50
    #: Keep the adapter of every validation in ``adapters/step-<N>/`` (about 160 MB each at
    #: rank 16), so ``ragdoll.finetune.checkpoint_choice`` can choose one by its answers.
    keep_adapters: bool = False
    #: Greedy train and validation checks per source/objective/depth at each evaluation.
    feedback_per_group: int = 0
    #: Maximum additional relative loss weight. Zero measures without adapting.
    feedback_strength: float = 1.0
    #: Keep step zero unless a trained adapter reduces generated validation errors.
    feedback_keep_initial: bool = False
    #: Pin generated checks across training seeds, sampling query and stop separately.
    feedback_validation_seed: int | None = None
    #: Stratify pinned MuSiQue checks by support count and initial versus follow-up query.
    feedback_passage_stages: bool = False
    #: Compare generated graph answers and refusals against the initial model.
    guarded_selection: bool = False
    #: Existing loopback server for the reserved ragdoll_finetune database.
    #: Otherwise start a private server for the reset.
    cheetah_port: int | None = None
    #: Load the base in NF4 with BF16 compute (bitsandbytes QLoRA).
    load_in_4bit: bool = False

    def __post_init__(self) -> None:
        _check(
            (self.sft_dir is None) != (self.sft_run is None),
            "train: set exactly one of sft_dir and sft_run",
        )
        _check(
            self.init_adapter is None or self.init_run is None,
            "train: set at most one of init_adapter and init_run",
        )
        _check(
            self.validation_examples is None or self.validation_examples >= 1,
            "train.validation_examples must be >= 1",
        )
        _check(
            self.resume_from is not None
            or (
                self.resume_learning_rate is None
                and self.resume_lr_decay is None
                and not self.resume_new_data
            ),
            "train.resume_learning_rate, train.resume_lr_decay and train.resume_new_data "
            "require resume_from",
        )
        _check(
            self.resume_lr_decay is None or 0 < self.resume_lr_decay <= 10,
            "train.resume_lr_decay must be in (0, 10]",
        )
        _check(
            self.resume_learning_rate is None or 0 < self.resume_learning_rate < 1,
            "train.resume_learning_rate must be in (0, 1)",
        )
        _check(
            not self.resume_new_data
            or not (self.guarded_selection or self.early_stopping_patience),
            "train.resume_new_data does not work with guarded_selection or early stopping",
        )
        if self.batch_source is not None or self.source_examples:
            _check(
                bool(self.batch_source and self.batch_source.strip())
                and 0 < self.source_examples < self.grad_accumulation,
                "train.batch_source needs source_examples between 1 and grad_accumulation - 1",
            )
            _check(
                not self.mixed_batches and self.max_steps is not None,
                "train.batch_source requires max_steps and cannot use mixed_batches",
            )
        _check(
            not self.feedback_passage_stages or self.feedback_validation_seed is not None,
            "train.feedback_passage_stages requires feedback_validation_seed",
        )
        _check(0 <= self.feedback_per_group <= 32, "train.feedback_per_group must be in [0, 32]")
        _check(0 <= self.feedback_strength <= 1, "train.feedback_strength must be in [0, 1]")
        _check(
            not (self.feedback_keep_initial or self.feedback_validation_seed is not None)
            or self.feedback_per_group > 0,
            "train.feedback_keep_initial and feedback_validation_seed require feedback_per_group",
        )
        if self.feedback_per_group:
            _check(
                self.evaluate_before
                and self.eval_every > 0
                and not (self.guarded_selection or self.resume_new_data)
                and self.early_stopping_min_delta == 0,
                "train.feedback_per_group requires evaluate_before and periodic evaluation "
                "without guarded_selection, resume_new_data or a loss delta",
            )
        if self.guarded_selection:
            _check(
                self.mixed_batches
                and self.evaluate_before
                and (self.checkpoint_every > 0 or self.checkpoint_interval_seconds > 0)
                and self.validation_examples is None
                and not self.early_stopping_patience,
                "train.guarded_selection requires mixed_batches, evaluate_before, checkpoints "
                "and full validation without loss-based early stopping",
            )
        _check(1 <= self.first_token_weight <= 32, "train.first_token_weight must be in [1, 32]")
        _check(
            1 <= self.passage_answer_weight <= 32, "train.passage_answer_weight must be in [1, 32]"
        )
        _check(1 <= self.plan_action_weight <= 32, "train.plan_action_weight must be in [1, 32]")
        _check(self.transcript_every >= 0, "train.transcript_every must be >= 0")
        _check(0 <= self.pass_tokens <= 65536, "train.pass_tokens must be in [0, 65536]")
        _check(
            self.cheetah_port is None or 0 < self.cheetah_port < 65536,
            "train.cheetah_port must be in [1, 65535]",
        )
        _check(1 <= self.lora_r <= 512, "train.lora_r must be in 1..512")
        _check(
            0 <= self.gpu_reserve_gib < float("inf"),
            "train.gpu_reserve_gib must be finite and >= 0",
        )
        _check(self.lora_alpha > 0, "train.lora_alpha must be > 0")
        _check(0 <= self.lora_dropout < 1, "train.lora_dropout must be in [0, 1)")
        _check(0 < self.learning_rate < 1, "train.learning_rate must be in (0, 1)")
        _check(self.epochs > 0, "train.epochs must be > 0")
        _check(self.max_steps is None or self.max_steps > 0, "train.max_steps must be > 0")
        _check(
            self.max_hours is None or 0 < self.max_hours < float("inf"),
            "train.max_hours must be finite and > 0",
        )
        _check(self.grad_accumulation >= 1, "train.grad_accumulation must be >= 1")
        _check(0 <= self.warmup_ratio < 1, "train.warmup_ratio must be in [0, 1)")
        _check(self.weight_decay >= 0, "train.weight_decay must be >= 0")
        _check(self.max_grad_norm > 0, "train.max_grad_norm must be > 0")
        _check(self.device in ("auto", "cuda", "mps", "cpu"), "train.device: auto|cuda|mps|cpu")
        _check(self.eval_every >= 0, "train.eval_every must be >= 0")
        _check(self.checkpoint_every >= 0, "train.checkpoint_every must be >= 0")
        _check(
            self.checkpoint_interval_seconds >= 0, "train.checkpoint_interval_seconds must be >= 0"
        )
        _check(
            self.checkpoint_eval is None
            or self.checkpoint_every > 0
            or self.checkpoint_interval_seconds > 0,
            "train.checkpoint_eval requires rolling checkpoints",
        )
        _check(self.early_stopping_patience >= 0, "train.early_stopping_patience must be >= 0")
        _check(
            0 <= self.early_stopping_min_delta < float("inf"),
            "train.early_stopping_min_delta must be finite and >= 0",
        )
        _check(
            0 <= self.early_stopping_min_epochs < float("inf"),
            "train.early_stopping_min_epochs must be finite and >= 0",
        )
        _check(
            not self.early_stopping_patience or self.eval_every > 0,
            "train early stopping requires eval_every > 0",
        )
        try:
            re.compile(self.lora_targets)
        except re.error as exc:
            raise ConfigError(f"train.lora_targets is not a regex: {exc}") from exc


@dataclass(frozen=True)
class ExportConfig:
    """Merge a LoRA adapter and export a GGUF for the engine (``ragdoll.finetune.export``)."""

    #: Adapter: exactly one of a train run directory or the latest train run of that name.
    train_dir: Path | None = None
    train_run: str | None = None
    #: Export the adapter kept at this step (``[train] keep_adapters``) instead of the best one.
    step: int | None = None
    #: Export the unmodified base through the same pipeline (no adapter): the quantization-
    #: matched control a fine-tuned export is compared with. Needs ``sft_dir`` / ``sft_run``
    #: (template and parity samples) instead of a train run.
    control: bool = False
    sft_dir: Path | None = None
    sft_run: str | None = None
    base_model_dir: Path | None = None
    #: llama.cpp checkout with ``convert_hf_to_gguf.py`` and a built ``llama-quantize``.
    llama_cpp_dir: Path | None = None
    #: llama-quantize type of ``model.gguf``.
    quant: str = "Q4_K_M"
    #: Keep the merged Hugging Face model and the BF16 GGUF (large) in the run directory.
    keep_intermediate: bool = False
    #: Alternate filesystem for the large temporary BF16 GGUF, such as a RAM-backed mount.
    bf16_scratch_dir: Path | None = None
    #: Quantize with an importance matrix (``llama-imatrix`` on train-split SFT steps).
    imatrix: bool = False
    #: Calibration chunks of ``imatrix_ctx`` tokens.
    imatrix_chunks: int = 128
    imatrix_ctx: int = 512
    #: Permit evaluation of a candidate that failed guarded validation.
    allow_failed_guard: bool = False
    #: Word file (``ragdoll.engine.wordpack``) to ship next to ``model.gguf``.
    words_file: Path | None = None

    def __post_init__(self) -> None:
        if self.control:
            _check(not self.allow_failed_guard, "export.allow_failed_guard requires a training run")
            _check(
                self.train_dir is None and self.train_run is None,
                "export: control = true takes no train_dir / train_run",
            )
            _check(self.step is None, "export.step requires a training run")
            _check(
                (self.sft_dir is None) != (self.sft_run is None),
                "export: control = true needs exactly one of sft_dir and sft_run",
            )
        else:
            _check(
                (self.train_dir is None) != (self.train_run is None),
                "export: set exactly one of train_dir and train_run",
            )
            _check(
                self.sft_dir is None and self.sft_run is None,
                "export: sft_dir / sft_run only with control = true (the train run names its SFT run)",
            )
        _check(self.step is None or self.step >= 1, "export.step must be >= 1")
        _check(
            re.fullmatch(r"[A-Za-z0-9_]+", self.quant) is not None,
            "export.quant must be a llama-quantize type such as Q4_K_M",
        )
        _check(1 <= self.imatrix_chunks <= 10_000, "export.imatrix_chunks must be in [1, 10000]")
        _check(64 <= self.imatrix_ctx <= 8192, "export.imatrix_ctx must be in [64, 8192]")


#: Fewest records one random validation draw may score (``[eval] pool``).
MIN_VALIDATION_DRAW = 50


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
    #: Use each trace's graph for retrieval, starting with the question alone.
    trace_retrieval: bool = False
    #: Validation diagnostic only. Use each trace's training protocol for planned mode.
    match_trace_format: bool = False
    #: Optional round limit for legacy traces when matching trace formats.
    legacy_max_rounds: int | None = None
    #: Pin the validation dataset and the order and text of its selected questions.
    validation_panel: Path | None = None
    #: Evaluate only the first N records of the split.
    limit: int | None = None
    #: Validation only: score ``limit`` random query traces of a fixed pool this large
    #: (ragdoll.finetune.validation) instead of the first ``limit`` records.
    pool: int | None = None
    #: Which draw from the pool; ``None`` picks one at random and records it.
    draw: int | None = None
    #: Run the Python of answers to code records against their tests
    #: (``ragdoll.code.run_tests``: executes model output) and score ``tests_passed``.
    execute_code: bool = False
    #: Seconds one answer's test run may take.
    code_timeout: float = 10.0
    #: Optional Python-compatible executable, e.g. a trusted isolation wrapper.
    code_python: Path | None = None
    #: Pitfall catalogue: score ``pitfall_free`` (no catalogued mistake in the answer's code).
    pitfalls: Path | None = None

    def __post_init__(self) -> None:
        _check(
            (self.dataset_dir is None) != (self.dataset_run is None),
            "eval: set exactly one of dataset_dir and dataset_run",
        )
        _check(
            self.code_python is None or self.execute_code,
            "eval.code_python requires explicit eval.execute_code",
        )
        _check(0 < self.code_timeout <= 300, "eval.code_timeout must be in (0, 300]")
        _check(self.split in SPLITS, f"eval.split must be one of {SPLITS}")
        _check(
            not self.match_trace_format or (self.split == "validation" and "planned" in self.modes),
            "eval.match_trace_format requires planned validation",
        )
        _check(
            self.legacy_max_rounds is None
            or (self.match_trace_format and 1 <= self.legacy_max_rounds <= MAX_PLANNING_ROUNDS),
            f"eval.legacy_max_rounds needs match_trace_format and must be in [1, {MAX_PLANNING_ROUNDS}]",
        )
        _check(
            self.validation_panel is None
            or (self.split == "validation" and self.limit is None and self.pool is None),
            "eval.validation_panel requires validation without limit or pool",
        )
        _check(bool(self.modes), "eval.modes must not be empty")
        _check(len(set(self.modes)) == len(self.modes), "eval.modes must be unique")
        unknown = sorted(set(self.modes) - set(EVAL_MODES))
        _check(not unknown, f"eval.modes: unknown {unknown}; known: {EVAL_MODES}")
        _check(self.limit is None or self.limit > 0, "eval.limit must be > 0")
        if self.pool is None:
            _check(self.draw is None, "eval.draw needs eval.pool")
        else:
            _check(self.split == "validation", 'eval.pool needs eval.split = "validation"')
            _check(
                self.limit is not None and self.limit >= MIN_VALIDATION_DRAW,
                f"eval.pool needs eval.limit >= {MIN_VALIDATION_DRAW}",
            )
            _check(self.pool % self.limit == 0, "eval.pool must be a multiple of eval.limit")
            _check(self.draw is None or self.draw >= 0, "eval.draw must be >= 0")


@dataclass(frozen=True)
class ProbeConfig:
    """Self-checking questions about what a training run has learned (ragdoll.finetune.probe)."""

    #: Training run directory whose history is probed; exclusive with train_run. In a
    #: checkpoint-scoring config neither is set: the run being trained is probed.
    train_dir: Path | None = None
    #: Name of a finetune run; its latest run directory is used.
    train_run: str | None = None
    #: Optimizer step of the probed model (default: the step the run exported).
    step: int | None = None
    #: Local copies of SFT exports, datasets or runs recorded on another machine.
    copies: tuple[Path, ...] = ()
    slices: tuple[str, ...] = PROBE_SLICES
    kinds: tuple[str, ...] = PROBE_KINDS
    #: Probes per slice.
    per_slice: int = 12
    #: The last share of the steps counts as recent: ``new`` was first taught in it,
    #: ``old`` was last taught before it.
    recent_share: float = 0.2
    #: Facts, entities and sources in the shared graph, probes and background together.
    graph_nodes: int = 2000
    store: str = "cheetah"
    #: Port of a running local server; its ``ragdoll_probe`` database is overwritten.
    cheetah_port: int | None = None
    #: Check the graph store only; no model is loaded.
    store_only: bool = False
    #: Also ask every probe without the graph.
    closed_book: bool = False
    #: ``indirect`` and ``both`` need wordings from ``ragdoll.dataset.probes``.
    wording: str = "plain"
    wordings_dir: Path | None = None
    wordings_run: str | None = None
    #: Ask exactly the probes of this earlier probe run, on its graph.
    repeat_dir: Path | None = None
    repeat_run: str | None = None
    #: Checkpoint scoring: share of the probes taken from the previous scoring.
    repeat_share: float = 0.25

    def __post_init__(self) -> None:
        for first, second in (
            ("train_dir", "train_run"),
            ("wordings_dir", "wordings_run"),
            ("repeat_dir", "repeat_run"),
        ):
            _check(
                getattr(self, first) is None or getattr(self, second) is None,
                f"probe: set at most one of {first} and {second}",
            )
        for name, known in (("slices", PROBE_SLICES), ("kinds", PROBE_KINDS)):
            chosen = getattr(self, name)
            _check(
                bool(chosen) and set(chosen) <= set(known) and len(set(chosen)) == len(chosen),
                f"probe.{name} must be a non-empty subset of {known}",
            )
        _check(self.step is None or self.step >= 1, "probe.step must be >= 1")
        _check(1 <= self.per_slice <= 1000, "probe.per_slice must be in [1, 1000]")
        _check(0 < self.recent_share < 1, "probe.recent_share must be in (0, 1)")
        _check(50 <= self.graph_nodes <= 20_000, "probe.graph_nodes must be in [50, 20000]")
        _check(self.store in STORE_BACKENDS, f"probe.store must be one of {STORE_BACKENDS}")
        _check(
            self.cheetah_port is None or 1 <= self.cheetah_port <= 65535,
            "probe.cheetah_port must be in [1, 65535]",
        )
        _check(self.wording in PROBE_WORDINGS, f"probe.wording must be one of {PROBE_WORDINGS}")
        _check(
            self.repeats
            or (self.wording == "plain") != bool(self.wordings_dir or self.wordings_run),
            "probe.wording indirect or both needs wordings_dir or wordings_run, plain takes none",
        )
        _check(0 <= self.repeat_share <= 1, "probe.repeat_share must be in [0, 1]")

    @property
    def repeats(self) -> bool:
        """Whether the probes come from an earlier run."""
        return self.repeat_dir is not None or self.repeat_run is not None


@dataclass(frozen=True)
class JudgeConfig:
    """Grading the answers of an evaluation run with a judge model (ragdoll.finetune.judge)."""

    #: Evaluation run directory; exclusive with eval_run.
    eval_dir: Path | None = None
    #: Name of an evaluation run; its latest run directory is used.
    eval_run: str | None = None
    #: Modes to judge (default: every mode the run has).
    modes: tuple[str, ...] = ()
    #: Judge only the first N predictions of each mode.
    limit: int | None = None
    #: Disagreements with the key-containment score listed for human review.
    review_sample: int = 20

    def __post_init__(self) -> None:
        _check(
            (self.eval_dir is None) != (self.eval_run is None),
            "judge: set exactly one of eval_dir and eval_run",
        )
        unknown = sorted(set(self.modes) - set(EVAL_MODES))
        _check(not unknown, f"judge.modes: unknown {unknown}; known: {EVAL_MODES}")
        _check(self.limit is None or self.limit > 0, "judge.limit must be > 0")
        _check(0 <= self.review_sample <= 1000, "judge.review_sample must be in [0, 1000]")


@dataclass(frozen=True)
class EngineConfig:
    """Knowledge sources and graph store of the engine (ragdoll.engine)."""

    #: Knowledge-graph JSON file loaded into the store.
    kg_path: Path | None = None
    #: Name of an engine run whose ``kg.json`` is loaded (the latest one), e.g. a
    #: reading run (``ragdoll.engine.reading``). Not together with ``kg_path``.
    kg_run: str | None = None
    #: Text/Markdown files or directories (``*.md``, ``*.txt``) ingested as chunks.
    documents: tuple[Path, ...] = ()
    #: Record the section and line numbers of every chunk (``ragdoll.passages``), for
    #: books and other long texts. ``Procedure:`` sections are then not extracted.
    positions: bool = False
    #: Licence of the documents; required when ``documents`` is set.
    document_licence: str | None = None
    #: Reviewed lesson snapshots merged with the base graph at startup.
    lesson_graphs: tuple[Path, ...] = ()
    #: Pitfall catalogues (KG JSON, ``ragdoll.pitfalls``) merged into the engine graph.
    pitfalls: tuple[Path, ...] = ()
    #: Target chunk length in words (paragraphs are never split below it).
    chunk_words: int = 60
    #: Store backend: one of :data:`STORE_BACKENDS`.
    store: str = "memory"
    #: cheetah server address; without a port a private local server is started.
    cheetah_host: str = "127.0.0.1"
    cheetah_port: int | None = None
    #: cheetah database the graph is written to (reset when the graph changes).
    cheetah_database: str = "ragdoll"
    #: Index chunk terms beyond the graph's property budget and preserve repeats.
    cheetah_complete_chunks: bool = False

    def __post_init__(self) -> None:
        _check(
            self.kg_path is not None
            or self.kg_run is not None
            or bool(self.documents)
            or bool(self.lesson_graphs)
            or bool(self.pitfalls),
            "engine: set lesson_graphs, kg_path or kg_run, documents and/or pitfalls",
        )
        _check(
            self.kg_path is None or self.kg_run is None, "engine: set only one of kg_path, kg_run"
        )
        _check(not self.positions or bool(self.documents), "engine.positions needs documents")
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
class ReadingConfig:
    """A model reads documents in order and notes the situation (ragdoll.engine.reading)."""

    #: Words of consecutive chunks read in one step; a step never crosses a section.
    passage_words: int = 350
    #: Most tokens of one note.
    max_tokens: int = 220
    #: Read only the first passages (for trying it out); the rest keep no state.
    limit: int | None = None

    def __post_init__(self) -> None:
        _check(50 <= self.passage_words <= 4000, "reading.passage_words must be in [50, 4000]")
        _check(64 <= self.max_tokens <= 1000, "reading.max_tokens must be in [64, 1000]")
        _check(self.limit is None or self.limit > 0, "reading.limit must be > 0")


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
    #: Follow a complete, unambiguous factual path before broad graph expansion.
    focus: bool = False
    #: Optional word file of a model (``ragdoll.engine.wordpack``): the store
    #: learns its synonyms, translations and inflected forms.
    words_file: Path | None = None
    #: Optional pinned WordNet and OMW archives. Language codes are ISO 639-3.
    wordnet_dir: Path | None = None
    query_language: str = "eng"
    graph_language: str = "eng"

    def __post_init__(self) -> None:
        _check(
            self.query_language in LANGUAGES and self.graph_language in LANGUAGES,
            f"retrieval languages must be in {tuple(LANGUAGES)}",
        )
        _check(
            self.wordnet_dir is not None or self.query_language == self.graph_language == "eng",
            "retrieval.wordnet_dir is required for translation",
        )
        _check(1 <= self.search_limit <= 64, "retrieval.search_limit must be in [1, 64]")
        _check(0 <= self.anchors <= 64, "retrieval.anchors must be in [0, 64]")
        _check(0 <= self.hops <= 5, "retrieval.hops must be in [0, 5]")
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
    #: When a round finds nothing new, run its ``about`` queries again in the other
    #: direction (``relation`` subject <-> object) before planning stops.
    direction_fallback: bool = True
    #: Version 2 planning with retrieval notes and request-local context pruning.
    guided: bool = False
    #: End guided inference when one explicit factual path is already visible.
    stop_on_path: bool = False
    #: Preserve traversed links and recover literal names mistaken for entity ids.
    recover_guided: bool = False

    def __post_init__(self) -> None:
        _check(not self.stop_on_path or self.guided, "planning.stop_on_path requires guided")
        _check(not self.recover_guided or self.guided, "planning.recover_guided requires guided")
        _check(
            0 <= self.max_rounds <= MAX_PLANNING_ROUNDS,
            f"planning.max_rounds must be in [0, {MAX_PLANNING_ROUNDS}]",
        )
        _check(1 <= self.query_limit <= 16, "planning.query_limit must be in [1, 16]")
        _check(1 <= self.max_entities <= 128, "planning.max_entities must be in [1, 128]")


#: Environment variable names accepted by ``[serve] token_env``.
ENV_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]*")
#: Shortest bearer token :func:`serve_token` accepts.
MIN_TOKEN_CHARS = 16


def serve_token(serve: ServeConfig, environ: Mapping[str, str] | None = None) -> str | None:
    """The API token named by ``[serve] token_env`` (``None`` without one).

    Raises :class:`ConfigError` when the variable is unset or shorter than
    :data:`MIN_TOKEN_CHARS`: a server meant to be protected never starts open.
    """
    if serve.token_env is None:
        return None
    token = (os.environ if environ is None else environ).get(serve.token_env, "")
    _check(
        len(token) >= MIN_TOKEN_CHARS,
        f"serve.token_env: ${serve.token_env} must hold a token of at least "
        f"{MIN_TOKEN_CHARS} characters",
    )
    return token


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
    #: Allow a non-loopback ``host`` (needs ``token_env``).
    allow_remote: bool = False
    #: Largest request body accepted, in bytes.
    max_body_bytes: int = 65536
    #: Environment variable holding the bearer token every request must carry
    #: (``Authorization: Bearer <token>``); ``None``: no authentication (loopback only).
    token_env: str | None = None

    def __post_init__(self) -> None:
        _check(bool(self.host), "serve.host must not be empty")
        _check(0 <= self.port < 65536, "serve.port must be in [0, 65535]")
        _check(
            self.token_env is None or ENV_NAME_RE.fullmatch(self.token_env) is not None,
            "serve.token_env must be an environment variable name (A-Z, 0-9, _)",
        )
        if not is_loopback(self.host):
            _check(
                self.allow_remote,
                f"serve.host {self.host!r} is not a loopback address; set "
                "serve.allow_remote = true (and serve.token_env) to expose the API",
            )
            _check(
                self.token_env is not None,
                f"serve.host {self.host!r} is not a loopback address; the API needs "
                "authentication there: set serve.token_env",
            )
        _check(
            1024 <= self.max_body_bytes <= 1 << 20,
            "serve.max_body_bytes must be in [1024, 1048576]",
        )


@dataclass(frozen=True)
class LearningUser:
    id: str
    token_env: str

    def __post_init__(self) -> None:
        _check(bool(_NAME_RE.fullmatch(self.id)), "invalid learning user id")
        _check(bool(ENV_NAME_RE.fullmatch(self.token_env)), "invalid learning token_env")


@dataclass(frozen=True)
class EvidenceDocument:
    """An operator's assessment of a specific document edition."""

    path: Path
    origin: str
    licence: str
    priority: str = "unverified"
    sha256: str | None = None
    annotations: Path | None = None
    annotations_sha256: str | None = None

    def __post_init__(self) -> None:
        _check(
            (self.annotations is None and self.annotations_sha256 is None)
            or (
                self.annotations is not None
                and bool(re.fullmatch("[0-9a-f]{64}", self.annotations_sha256 or ""))
            ),
            "external annotations require a pinned annotations_sha256",
        )
        _check(bool(_NAME_RE.fullmatch(self.origin)), "invalid document origin")
        _check(bool(self.licence.strip()), "document licence required")
        _check(self.priority in ("unverified", "reviewed", "high"), "invalid document priority")
        _check(
            (self.priority == "unverified" and self.sha256 is None)
            or bool(re.fullmatch("[0-9a-f]{64}", self.sha256 or "")),
            "reviewed and high priority documents require a pinned sha256",
        )


@dataclass(frozen=True)
class LearningConfig:
    path: Path
    owner: str
    users: tuple[LearningUser, ...] = ()
    documents: tuple[EvidenceDocument, ...] = ()

    def __post_init__(self) -> None:
        _check(bool(_NAME_RE.fullmatch(self.owner)), "invalid learning owner")
        ids = [self.owner, *(u.id for u in self.users)]
        _check(len(set(ids)) == len(ids), "duplicate learning user")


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
    judge: JudgeConfig | None = None
    probe: ProbeConfig | None = None
    engine: EngineConfig | None = None
    reading: ReadingConfig | None = None
    learning: LearningConfig | None = None
    render: RenderConfig | None = None
    teacher: TeacherConfig | None = None
    synth: SynthConfig | None = None
    wordings: WordingsConfig | None = None
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    pitfalls: PitfallConfig = field(default_factory=PitfallConfig)
    sft: SftConfig | None = None
    train: TrainConfig | None = None
    export: ExportConfig | None = None

    def __post_init__(self) -> None:
        _check(
            _NAME_RE.fullmatch(self.name) is not None,
            f"name {self.name!r} must be 1-64 characters of letters, digits, '.', '_' or '-' "
            "and start with a letter or digit",
        )
        _check(self.learning is None or self.kind == "engine", "[learning] needs kind = engine")
        _check(
            self.reading is None
            or (self.kind == "engine" and self.engine is not None and self.engine.positions),
            '[reading] needs kind = "engine" and engine.positions = true',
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
            self.curate is None
            or self.curate.worlds is None
            or self.curate.worlds.max_facts <= self.planning.query_limit,
            "curate.worlds.max_facts must be <= planning.query_limit",
        )

        _check(
            self.kind != "eval"
            or (self.judge is None) == (self.eval is not None or self.probe is not None),
            'kind "eval" requires exactly one of [eval], [judge] and [probe] '
            "([probe] may stand next to [eval] for checkpoint scoring)",
        )
        _check(self.probe is None or self.kind == "eval", '[probe] needs kind = "eval"')
        _check(self.judge is None or self.kind == "eval", '[judge] needs kind = "eval"')
        _check(
            self.kind != "teacher"
            or sum(s is not None for s in (self.teacher, self.synth, self.wordings)) == 1,
            'kind "teacher" requires exactly one of [teacher], [synth] and [wordings]',
        )
        _check(
            (self.teacher is None and self.synth is None and self.wordings is None)
            or self.kind == "teacher",
            '[teacher], [synth] and [wordings] need kind = "teacher"',
        )
        _check(
            self.synth is None or not self.synth.train_hops or self.planning.guided,
            "synth.train_hops requires planning.guided",
        )
        _check(
            self.synth is None or self.synth.max_facts <= self.planning.query_limit,
            "synth.max_facts must be <= planning.query_limit",
        )
        finetune = [
            name for name in ("render", "sft", "train", "export") if getattr(self, name) is not None
        ]
        _check(
            not finetune or self.kind == "finetune",
            f'[{", ".join(finetune)}] need kind = "finetune"',
        )
        _check(len(finetune) <= 1, f"set only one of [{'], ['.join(finetune)}]")
        _check(
            self.kind != "engine" or self.engine is not None,
            'kind "engine" requires an [engine] section',
        )
        _check(
            self.eval is None
            or "retrieved" not in self.eval.modes
            or self.engine is not None
            or self.eval.trace_retrieval,
            'eval mode "retrieved" requires [engine] or eval.trace_retrieval',
        )
        _check(
            self.eval is None or not self.eval.trace_retrieval or self.engine is None,
            "eval.trace_retrieval uses the trace graphs and cannot be combined with [engine]",
        )
        _check(
            self.eval is None or "planned" not in self.eval.modes or self.planning.max_rounds > 0,
            'eval mode "planned" requires [planning] max_rounds > 0',
        )


def load_run_config(path: str | Path, overrides: Sequence[str] = ()) -> RunConfig:
    """Read and validate a run configuration from a TOML file.

    ``overrides`` are ``KEY=VALUE`` strings (``--set``), applied before validation.
    """
    path = Path(path).expanduser().resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
    try:
        data = apply_overrides(data, overrides)
        return run_config_from_dict(data, base_dir=path.parent)
    except ConfigError as exc:
        suffix = " (with --set " + ", ".join(overrides) + ")" if overrides else ""
        raise ConfigError(f"{path}{suffix}: {exc}") from exc


#: The value of an override that removes its key (``--set KEY=``).
UNSET = object()

_KEY_PART_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse_override(text: str) -> tuple[list[str], Any]:
    """``"eval.limit=5"`` → ``(["eval", "limit"], 5)``; a value that is not TOML is a string.

    An empty value gives :data:`UNSET` (remove the key).
    """
    key, sep, raw = text.partition("=")
    keys = [part.strip() for part in key.split(".")]
    if not sep or not all(_KEY_PART_RE.fullmatch(part) for part in keys):
        raise ConfigError(
            f"--set {text!r}: expected KEY=VALUE with a dotted KEY such as eval.limit"
        )
    raw = raw.strip()
    if not raw:
        return keys, UNSET
    try:
        value = tomllib.loads(f"value = {raw}")["value"]
    except tomllib.TOMLDecodeError:
        value = raw
    return keys, value


def apply_overrides(
    data: dict[str, Any], overrides: Sequence[str], *, cwd: Path | None = None
) -> dict[str, Any]:
    """A copy of parsed TOML ``data`` with ``overrides`` applied (see :func:`parse_override`).

    Relative paths in override values become absolute against ``cwd`` (default: the
    current directory), not against the config file's directory.
    """
    if not overrides:
        return data
    data = copy.deepcopy(data)
    base = (cwd or Path.cwd()).resolve()
    for text in overrides:
        keys, value = parse_override(text)
        node = data
        for part in keys[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {text!r}: {part} is not a table")
        if value is UNSET:
            node.pop(keys[-1], None)
        else:
            node[keys[-1]] = _absolute_paths(_field_type(keys), value, base)
    return data


def add_override_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--set KEY=VALUE`` option (``args.overrides``) to a CLI."""
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set eval.limit=5 (repeatable; VALUE is TOML)",
    )


def _field_type(keys: Sequence[str]) -> Any:
    """The declared type of the ``RunConfig`` field at ``keys`` (None if there is none)."""
    tp: Any = RunConfig
    for part in keys:
        tp = _optional_inner(tp)
        if not dataclasses.is_dataclass(tp):
            return None
        tp = typing.get_type_hints(tp).get(part)
        if tp is None:
            return None
    return tp


def _optional_inner(tp: Any) -> Any:
    if isinstance(tp, types.UnionType) or typing.get_origin(tp) is typing.Union:
        args = [arg for arg in typing.get_args(tp) if arg is not type(None)]
        return args[0] if len(args) == 1 else tp
    return tp


def _absolute_paths(tp: Any, value: Any, base: Path) -> Any:
    tp = _optional_inner(tp)
    if tp is Path and isinstance(value, str) and value:
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (base / path).resolve())
    if typing.get_origin(tp) is tuple and isinstance(value, list):
        (item_type, _ellipsis) = typing.get_args(tp)
        return [_absolute_paths(item_type, v, base) for v in value]
    return value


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


def updated(section: Any, changes: dict[str, Any], where: str) -> Any:
    """A copy of a flat config section (e.g. :class:`RetrievalConfig`) with ``changes``.

    The values are checked like the TOML file's (types, ranges); errors name ``where``.
    """
    data = config_to_dict(section)
    data = {k: v for k, v in {**data, **changes}.items() if v is not None}
    return _build(type(section), data, where, Path.cwd())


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
