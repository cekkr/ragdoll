"""Curate a dataset with reviewed patch files: the way agents (and people) improve it.

    python -m ragdoll.dataset.curate CONFIG     # kind = "dataset" with a [curate] section

A dataset is never edited in place. Proposed changes are written as *patch
files* (JSON Lines, format :data:`PATCH_FORMAT_VERSION`); this command applies
them, in order, to a base dataset and writes a **new** dataset run directory
whose manifest names its ``parent`` (the base ``dataset_version``) and the
patch files (with SHA-256). Every changed or added record carries the patch in
``provenance.lineage``, so any record can be traced back to who changed what
and why. Then the full validation runs again on the result.

One patch per line; every patch has ``patch`` (an id unique across the
files), ``op``, ``author`` (e.g. ``agent:<model id>`` or ``human:<name>``) and
``reason``. Operations:

``edit``     ``record`` (id) and ``set``: replace fields of an existing record
``variant``  ``record`` (id of the original), ``id`` (new record id) and ``set``:
             a copy with changed fields in the same leakage group and split —
             e.g. a paraphrased question
``drop``     ``record`` (id): remove a defective record
``add``      ``record``: a complete record object (``ragdoll.records`` schema);
             if its group exists in the base dataset it takes that group's split

Fields ``set`` may change: :data:`EDITABLE`. ``rounds`` replaces a trace's
planning rounds (``[{"reply": {...}, "expect": [...]}, ...]``); a trace graph
and first context are changed only by ``add``-ing a new record and
``drop``-ping the old one. A patch that names an unknown record, repeats a
patch id, or produces an invalid record is rejected and reported; the others
still apply. Exit status: 0 every patch applied and the result is valid, 1
some patch was rejected or validation failed (files are still written), 2
config or input error.

A synth batch (the ``add`` patches of one ``[curate] synth_run``) is model-written
data that costs hours to make; it is kept and may be applied by datasets of at
most :data:`SYNTH_MAX_USES` different names (the training it was made for and
one other). A third is refused: make a new batch (``ragdoll.dataset.synth``).
Uses are found by the batch's SHA-256 in the ``patches.json`` of the dataset
runs; datasets built on top of a curated one are not new uses.

Rules for agents (see docs/DATASETS.md): never derive new records from
evaluation failures on the test split (only ``edit``/``drop`` real defects
there); keep facts in the graph — a patch may rephrase questions and answers,
but every fact an answer states must stay cited from the record's context.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.config import (
    ConfigError,
    CurateConfig,
    ExpandConfig,
    ReasoningConfig,
    RunConfig,
    SelectConfig,
    WorldsConfig,
    add_override_argument,
    config_to_dict,
    load_run_config,
)
from ragdoll.context import ContextBundle
from ragdoll.dataset import worlds
from ragdoll.dataset.manifest import MANIFEST_FILE, build_manifest, file_sha256
from ragdoll.dataset.select import diversity_key, select_records, stratum
from ragdoll.dataset.synth import readiness_variants
from ragdoll.dataset.synthetic import assign_split
from ragdoll.dataset.validate import validate_records
from ragdoll.dataset_files import DatasetError, load_manifest, locate_dataset
from ragdoll.planning import LEGACY_PLANNING_FORMAT
from ragdoll.records import (
    PATCH_FORMAT_VERSION,
    SPLITS,
    Record,
    RecordError,
    TraceRound,
    read_records,
    split_path,
    write_records,
)
from ragdoll.runs import create_run_dir, latest_run, write_json

GENERATOR = "ragdoll.dataset.curate"
GENERATOR_VERSION = "6"
#: Dataset names that may apply one synth batch (see the module docstring).
SYNTH_MAX_USES = 2
VALIDATION_FILE = "validation.json"
PATCHES_FILE = "patches.json"

OPS = ("edit", "variant", "drop", "add")
#: Record fields a patch may ``set``.
EDITABLE = ("question", "answer", "answer_keys", "citations", "steps", "answerable", "rounds")
_PATCH_KEYS = {"patch", "op", "author", "reason", "record", "id", "set", "format"}


class PatchError(ValueError):
    """A patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class Patch:
    file: str
    line: int
    data: Mapping[str, Any]

    @property
    def id(self) -> str:
        return str(self.data.get("patch"))

    @property
    def op(self) -> str:
        return str(self.data.get("op"))


def read_patches(path: Path) -> list[Patch]:
    """Patches of one file, shape-checked (application is checked later)."""
    patches = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PatchError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            where = f"{path}:{number}"
            if not isinstance(data, dict):
                raise PatchError(f"{where}: a patch must be a JSON object")
            unknown = sorted(set(data) - _PATCH_KEYS)
            if unknown:
                raise PatchError(f"{where}: unknown key(s) {unknown}")
            if data.get("format", PATCH_FORMAT_VERSION) != PATCH_FORMAT_VERSION:
                raise PatchError(f"{where}: unsupported patch format {data.get('format')!r}")
            for key in ("patch", "author", "reason"):
                if not isinstance(data.get(key), str) or not data[key].strip():
                    raise PatchError(f"{where}: {key} must be a non-empty string")
            if data.get("op") not in OPS:
                raise PatchError(f"{where}: op must be one of {OPS}")
            patches.append(Patch(path.name, number, data))
    return patches


def apply_patches(
    records: Iterable[Record], patches: Iterable[Patch]
) -> tuple[list[Record], list[dict[str, Any]]]:
    """Apply patches in order; returns the records and one status entry per patch."""
    by_id: dict[str, Record] = {}
    for record in records:
        by_id[record.id] = record
    group_split = {r.group: r.split for r in by_id.values()}
    statuses: list[dict[str, Any]] = []
    seen: set[str] = set()
    for patch in patches:
        status = {"patch": patch.id, "op": patch.op, "file": patch.file, "line": patch.line}
        try:
            if patch.id in seen:
                raise PatchError(f"patch id {patch.id!r} used twice")
            seen.add(patch.id)
            touched = _apply(patch, by_id, group_split)
            status.update(status="applied", record=touched)
        except (PatchError, RecordError, KeyError, TypeError) as exc:
            status.update(status="rejected", error=str(exc))
        statuses.append(status)
    return list(by_id.values()), statuses


def _apply(patch: Patch, by_id: dict[str, Record], group_split: dict[str, str]) -> str:
    data = patch.data
    entry = {
        "op": patch.op,
        "patch": patch.id,
        "author": data["author"],
        "reason": data["reason"],
        "file": patch.file,
    }
    if patch.op == "add":
        raw = data.get("record")
        if not isinstance(raw, Mapping):
            raise PatchError("add needs a record object")
        record = Record.from_dict(raw)
        if record.id in by_id:
            raise PatchError(f"record {record.id!r} already exists")
        split = group_split.get(record.group, record.split)
        record = dataclasses.replace(
            record,
            split=split,
            provenance=_with_lineage(record, entry),
        )
        by_id[record.id] = record
        group_split.setdefault(record.group, split)
        return record.id

    target = data.get("record")
    if not isinstance(target, str) or target not in by_id:
        raise PatchError(f"unknown record {target!r}")
    base = by_id[target]
    if patch.op == "drop":
        del by_id[target]
        return target
    changes = data.get("set")
    if not isinstance(changes, Mapping) or not changes:
        raise PatchError(f"{patch.op} needs a non-empty set object")
    unknown = sorted(set(changes) - set(EDITABLE))
    if unknown:
        raise PatchError(f"fields {unknown} cannot be set (editable: {EDITABLE})")
    if patch.op == "variant":
        new_id = data.get("id")
        if not isinstance(new_id, str) or new_id in by_id:
            raise PatchError(f"variant needs a new, unused id, got {new_id!r}")
        entry["parent"] = target
        record = _changed(base, changes, entry, record_id=new_id)
        by_id[new_id] = record
        return new_id
    by_id[target] = _changed(base, changes, entry)
    return target


def _changed(
    base: Record, changes: Mapping[str, Any], entry: dict[str, Any], record_id: str | None = None
) -> Record:
    kwargs: dict[str, Any] = {}
    for key, value in changes.items():
        if key == "rounds":
            if base.trace is None:
                raise PatchError("rounds can only be set on query_trace records")
            if not isinstance(value, list):
                raise PatchError("rounds must be an array")
            rounds = tuple(
                TraceRound(reply=r["reply"], expect=tuple(r.get("expect", ()))) for r in value
            )
            kwargs["trace"] = dataclasses.replace(base.trace, rounds=rounds)
        elif key in ("answer_keys", "citations", "steps"):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise PatchError(f"{key} must be an array of strings")
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    if record_id is not None:
        kwargs["id"] = record_id
    kwargs["provenance"] = _with_lineage(base, entry)
    return dataclasses.replace(base, **kwargs)


def _with_lineage(record: Record, entry: dict[str, Any]):
    return dataclasses.replace(record.provenance, lineage=(*record.provenance.lineage, entry))


def render_patch_files(settings: CurateConfig, base_dir: Path) -> list[Path]:
    """Repair (and drop) patches of the latest ``render_run``, which must have replayed ``base_dir``."""
    if settings.render_run is None:
        return []
    run = latest_run("finetune", settings.render_run)
    if run is None:
        raise PatchError(f"no finetune run named {settings.render_run!r}")
    try:
        replayed = json.loads((run / "replay.json").read_text(encoding="utf-8"))["dataset_dir"]
    except (OSError, ValueError, KeyError) as exc:
        raise PatchError(f"{run}: no replay report: {exc}") from exc
    if Path(replayed).resolve() != base_dir.resolve():
        raise PatchError(f"{run} replayed {replayed}, not the base dataset {base_dir}")
    files = [run / "repairs.jsonl"]
    if settings.drops:
        files.append(run / "drops.jsonl")
    return files


def teacher_patch_files(settings: CurateConfig, base_dir: Path) -> list[Path]:
    """The patches of the latest ``teacher_run``, which must have read ``base_dir``."""
    if settings.teacher_run is None:
        return []
    run = latest_run("teacher", settings.teacher_run)
    if run is None:
        raise PatchError(f"no teacher run named {settings.teacher_run!r}")
    try:
        read = json.loads((run / "teacher.json").read_text(encoding="utf-8"))["dataset_dir"]
    except (OSError, ValueError, KeyError) as exc:
        raise PatchError(f"{run}: no teacher report: {exc}") from exc
    if Path(read).resolve() != base_dir.resolve():
        raise PatchError(f"{run} rewrote {read}, not the base dataset {base_dir}")
    return [run / "patches.jsonl"]


def synth_patch_files(settings: CurateConfig) -> list[Path]:
    """The ``add`` patches of the latest ``synth_run`` (``ragdoll.dataset.synth``)."""
    if settings.synth_run is None:
        return []
    run = latest_run("teacher", settings.synth_run)
    if run is None or not (run / "synth.json").is_file():
        raise PatchError(f"no synth run named {settings.synth_run!r}")
    return [run / "patches.jsonl"]


def synth_uses(patches_file: Path, *, root: Path | None = None) -> dict[str, list[str]]:
    """Dataset runs that applied this synth batch, by dataset name (matched by SHA-256)."""
    digest = file_sha256(patches_file)
    root = root if root is not None else paths.runs_dir()
    uses: dict[str, list[str]] = {}
    for report in sorted((root / "dataset").glob(f"*/{PATCHES_FILE}")):
        try:
            files = json.loads(report.read_text(encoding="utf-8"))["files"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if any(isinstance(f, dict) and f.get("sha256") == digest for f in files):
            uses.setdefault(report.parent.name[17:], []).append(report.parent.name)
    return uses


def synth_use(settings: CurateConfig, name: str) -> dict[str, Any] | None:
    """Check that dataset ``name`` may apply the synth batch; describe the use for the manifest.

    Raises :class:`PatchError` when datasets of :data:`SYNTH_MAX_USES` other names
    already applied it (re-running a dataset of the same name is not a new use).
    """
    files = synth_patch_files(settings)
    if not files:
        return None
    uses = synth_uses(files[0])
    names = sorted(set(uses) | {name})
    if len(names) > SYNTH_MAX_USES:
        others = sorted(set(uses) - {name})
        raise PatchError(
            f"synth batch {files[0].parent.name} was already applied by datasets {others}; "
            f"a batch serves at most {SYNTH_MAX_USES} different datasets: make a new one"
        )
    return {
        "kind": "synth",
        "run": str(files[0].parent),
        "patches_sha256": file_sha256(files[0]),
        "max_uses": SYNTH_MAX_USES,
        "used_by": names,
    }


def world_patches(
    config: WorldsConfig, seed: int, validation_fraction: float, base_groups: set[str]
) -> list[Patch]:
    """Make deterministic add patches for fresh worlds, all outside the test split."""
    patches = []
    for record in worlds.generate_worlds_records(config, seed):
        if record.group in base_groups:
            raise PatchError(f"generated world {record.group!r} exists in the base dataset")
        split = assign_split(record.group, seed, validation_fraction, 0, ("train", "validation"))
        patches.append(
            Patch(
                "[curate.worlds]",
                len(patches) + 1,
                {
                    "format": PATCH_FORMAT_VERSION,
                    "patch": f"worlds-add.{record.id}",
                    "op": "add",
                    "author": worlds.GENERATOR,
                    "reason": "Add a trace from a new fictional knowledge graph.",
                    "record": dataclasses.replace(record, split=split).to_dict(),
                },
            )
        )
    return patches


def _wanted(record: Record, config: ExpandConfig) -> bool:
    """Whether a pool record passes the ``patterns``, ``strata`` and ``lineage`` filters."""
    if config.lineage and not any(
        str(entry.get("patch", "")).startswith(config.lineage)
        for entry in record.provenance.lineage
    ):
        return False
    if config.patterns and (record.trace is None or record.trace.pattern not in config.patterns):
        return False
    return not config.strata or stratum(record).startswith(config.strata)


def expand_patches(
    records: Sequence[Record], config: ExpandConfig, seed: int
) -> tuple[list[Patch], dict[str, Any]]:
    """Select additions while preserving base records and candidate split assignments."""
    pool = locate_dataset(config.pool_dir, config.pool_run)
    manifest = load_manifest(pool)
    if manifest.get("dataset_version") != config.pool_version:
        raise PatchError(f"{pool}: expected pool dataset version {config.pool_version}")
    if not manifest.get("validation", {}).get("ok", False):
        raise PatchError(f"{pool}: pool failed dataset validation")

    counts = Counter(record.split for record in records)
    base_ids = {record.id for record in records}
    group_split = {record.group: record.split for record in records}
    used_twins = {key for record in records if (key := diversity_key(record)) is not None}
    used_questions = {" ".join(record.question.casefold().split()) for record in records}
    patches = []
    selections = {}
    fixed = config.split_counts()
    for split in ("train", "validation"):
        count = fixed[split] if fixed is not None else counts[split] * (config.multiplier - 1)
        if not count:
            continue
        path = split_path(pool, split)
        if not path.is_file() or file_sha256(path) != manifest.get("files", {}).get(split, {}).get(
            "sha256"
        ):
            raise PatchError(f"{path}: missing pool split or SHA-256 mismatch")
        candidates = [
            record
            for record in read_records(path)
            if record.split == split
            and record.id not in base_ids
            and group_split.get(record.group, split) == split
            and diversity_key(record) not in used_twins
            and " ".join(record.question.casefold().split()) not in used_questions
            and _wanted(record, config)
        ]
        selected, summary = select_records(
            candidates,
            SelectConfig(
                size=count,
                seed=seed,
                train_share=float(split == "train"),
                validation_share=float(split == "validation"),
                test_share=0,
            ),
        )
        if len(selected) != count:
            raise PatchError(f"{pool}: {split} needs {count} additions, found {len(selected)}")
        selections[split] = summary
        for record in selected:
            patches.append(
                Patch(
                    "[curate.expand]",
                    len(patches) + 1,
                    {
                        "format": PATCH_FORMAT_VERSION,
                        "patch": f"expand-add.{record.id}",
                        "op": "add",
                        "author": GENERATOR,
                        "reason": "Add a stratified record from a validated dataset pool.",
                        "record": record.to_dict(),
                    },
                )
            )
            used_questions.add(" ".join(record.question.casefold().split()))
            group_split[record.group] = split
            if (key := diversity_key(record)) is not None:
                used_twins.add(key)
    return patches, {
        "pool_version": config.pool_version,
        "pool_splits": {split: manifest["files"][split]["sha256"] for split in selections},
        "multiplier": config.multiplier if fixed is None else None,
        "split_counts": fixed,
        "patterns": list(config.patterns),
        "strata": list(config.strata),
        "lineage": list(config.lineage),
        "selections": selections,
    }


def passage_variants(
    record: Record, seed: int, distractor_count: int = 0, *, bridge: bool = False
) -> Iterable[Record]:
    """Swap one distractor for the final supporting passage at the same position.

    Reuse the parent's verified search. Require its words to be available before
    the lookup and the answer to occur in the withheld passage alone.
    """
    trace = record.trace
    params = record.provenance.params
    if (
        record.split != "train"
        or not record.answerable
        or len(record.answer_keys) != 1
        or len(record.citations) < 2
        or params.get("format") != "musique"
        or "readiness" in params
        or not trace
        or trace.pattern != "decomposed"
        or trace.planning_format != LEGACY_PLANNING_FORMAT
        or len(trace.rounds) < 2
    ):
        return
    search, stop = trace.rounds[-2:]
    last = record.citations[-1]
    if (
        search.expect != (last,)
        or len(search.queries) != 1
        or search.queries[0].get("op") != "search"
        or stop.action != "answer"
    ):
        return
    graph = trace.graph
    titles = {s.id: s.title for s in graph.sources}
    texts = {c.id: f"{titles[c.source]} {c.text}".casefold() for c in graph.chunks}
    if not set(record.citations) <= texts.keys():
        return
    query = search.queries[0]["text"].casefold()
    prefix = " ".join([record.question.casefold(), *(texts[i] for i in record.citations[:-1])])
    key = record.answer_keys[0].casefold()
    forms = [key, *(a.casefold() for a in params.get("answer_aliases", ()))]
    if key not in graph.node(last).text.casefold() or any(
        word in prefix or word in query for word in forms
    ):
        return
    if not set(re.findall(r"\w+", query)) <= set(re.findall(r"\w+", prefix)):
        return
    distractors = [
        i
        for i, text in texts.items()
        if i not in record.citations and not any(word in text for word in forms)
    ]
    if not distractors:
        return
    rng = random.Random(f"{seed}:passage:{record.id}")
    items = list(record.citations)
    if distractor_count:
        # Match the question and the visible bridge, never the hidden passage.
        clues = set(re.findall(r"\w{4,}", record.question.casefold() + " " + query))
        rng.shuffle(distractors)
        distractors.sort(key=lambda i: -len(clues.intersection(re.findall(r"\w+", texts[i]))))
        if len(distractors) <= distractor_count:
            return
        items.extend(distractors[1 : distractor_count + 1])
    rng.shuffle(items)
    partial = items.copy()
    partial[items.index(last)] = distractors[0] if distractor_count else rng.choice(distractors)
    views = [
        ("passage_query", partial, (search, stop)),
        ("passage_ready", items, (stop,)),
    ]
    if bridge:
        # Keep the answer in sight. Require the missing link's original search
        # to be expressible from the question alone, without any later passage.
        initial = trace.rounds[0]
        link = record.citations[0]
        if (
            initial.expect == (link,)
            and len(initial.queries) == 1
            and initial.queries[0].get("op") == "search"
            and set(re.findall(r"\w+", initial.queries[0]["text"].casefold()))
            <= set(re.findall(r"\w+", record.question.casefold()))
        ):
            missing = items.copy()
            missing[items.index(link)] = partial[items.index(last)]
            views.append(("passage_bridge", missing, (initial, stop)))
    for view, first, rounds in views:
        details = dict(params, readiness=view, parent=record.id, readiness_seed=seed)
        if distractor_count:
            details["passage_distractors"] = distractor_count
        yield dataclasses.replace(
            record,
            id=f"{record.id}.{view}",
            context=ContextBundle.from_graph(graph, first),
            trace=dataclasses.replace(trace, rounds=rounds),
            provenance=dataclasses.replace(record.provenance, params=details),
        )


#: Hops with several right answers: MuSiQue names one, another passage often names a second.
_MANY_ANSWERS = re.compile(r"\b(?:border|neighbou?r)", re.IGNORECASE)


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _evidence(record: Record) -> list[str]:
    """The text of each cited passage."""
    return [_words(record.trace.graph.node(i).text) for i in record.citations]


def _sound(record: Record) -> bool:
    """Whether the reference answer is the one a careful reader of the passages gives.

    A name or a number, short, written in the last passage as it stands, reached
    without a hop that has several right answers.
    """
    if record.trace is None or len(record.answer_keys) != 1 or len(record.citations) < 2:
        return False
    (key,) = record.answer_keys
    texts = [record.trace.graph.node(i).text for i in record.citations]
    asked = [q.get("text", "") for r in record.trace.rounds for q in r.queries]
    return (
        len(key.split()) <= 6
        and (key[0].isupper() or key[0].isdigit())
        and not key.endswith(".")
        and key in texts[-1]
        and not any(_MANY_ANSWERS.search(text) for text in (record.question, *asked))
    )


def reasoning_patches(
    records: Sequence[Record], config: ReasoningConfig, seed: int
) -> tuple[list[Patch], dict[str, Any]]:
    """Unseen MuSiQue questions aimed at two reasoning mistakes, as ``add`` patches.

    ``chain``: the answer takes at least ``min_links`` passages (the model stops at a
    middle link). ``contrast``: another question with a different answer ends in the same
    passage (the model takes the wrong value from it). At most ``per_answer`` questions
    end in the same single-hop question, so no answer can be learned by heart. Each question comes as its own
    search trace and as the two views of :func:`passage_variants`: every passage among
    competing ones, and the same without the last.

    Nothing held out is touched: no question, group or cited passage of the base's
    validation and test splits is used. The model's own mistakes do not pick questions,
    because about half of them are faults of the reference answer.
    """
    pool = locate_dataset(config.pool_dir, config.pool_run)
    manifest = load_manifest(pool)
    path = split_path(pool, "train")
    if manifest.get("dataset_version") != config.pool_version:
        raise PatchError(f"{pool}: expected pool dataset version {config.pool_version}")
    if not manifest.get("validation", {}).get("ok", False):
        raise PatchError(f"{pool}: pool failed dataset validation")
    if not path.is_file() or file_sha256(path) != manifest["files"]["train"]["sha256"]:
        raise PatchError(f"{path}: missing pool split or SHA-256 mismatch")

    def order(record: Record) -> str:
        return hashlib.sha256(f"{seed}:reasoning:{record.id}".encode()).hexdigest()

    used = {_words(record.question) for record in records}
    held_groups = {record.group for record in records if record.split != "train"}
    held_passages = {
        text
        for record in records
        if record.split != "train" and record.trace and record.trace.pattern == "decomposed"
        for text in _evidence(record)
    }
    views: dict[str, list[Record]] = {}
    candidates = []
    outcomes: Counter[str] = Counter()
    for record in sorted(read_records(path), key=order):
        if diversity_key(record) is None or _words(record.question) in used:
            outcomes["seen_or_not_musique"] += 1
        elif record.group in held_groups or held_passages.intersection(_evidence(record)):
            outcomes["held_out"] += 1
        elif not _sound(record):
            outcomes["unsound"] += 1
        else:
            views[record.id] = list(passage_variants(record, seed, config.distractors))
            if views[record.id]:
                candidates.append(record)
            else:
                outcomes["no_views"] += 1
    outcomes["candidates"] = len(candidates)

    chosen: list[tuple[str, Record]] = []

    endings: Counter[str] = Counter()

    def take(kind: str, record: Record) -> bool:
        question = _words(record.question)
        # MuSiQue ids list the single-hop questions: many chains end in the same one.
        ending = record.id.removesuffix(".cf").rsplit("_", 1)[-1]
        # The plain and the invented-name twin share their question.
        if question in used or endings[ending] >= config.per_answer:
            return False
        used.add(question)
        endings[ending] += 1
        chosen.append((kind, record))
        return True

    # The source passage, so that invented names do not split a contrast set.
    sets: dict[str, dict[str, list[Record]]] = {}
    for record in candidates:
        if not record.provenance.params.get("substitutions"):
            answers = sets.setdefault(_evidence(record)[-1], {})
            answers.setdefault(_words(record.answer_keys[0]), []).append(record)
    contrasts = 0
    for _, answers in sorted(sets.items()):
        if len(answers) < 2:
            continue
        for rank in range(config.per_answer):
            rows = [group[rank] for group in answers.values() if rank < len(group)]
            # Only rounds that still set two answers against each other.
            if len(rows) < 2 or contrasts + len(rows) > config.contrasts:
                break
            contrasts += sum(take("contrast", record) for record in rows)
    chains = 0
    long = [r for r in candidates if len(r.citations) >= config.min_links]
    for record in sorted(long, key=lambda r: -len(r.citations)):  # the longest are rarest
        if chains < config.chains:
            chains += take("chain", record)

    patches = []
    for kind, parent in chosen:
        for record in (parent, *views[parent.id]):
            params = dict(record.provenance.params, mistake=kind)
            row = dataclasses.replace(
                record, provenance=dataclasses.replace(record.provenance, params=params)
            )
            patches.append(
                Patch(
                    "[curate.reasoning]",
                    len(patches) + 1,
                    {
                        "format": PATCH_FORMAT_VERSION,
                        "patch": f"reasoning-add.{record.id}",
                        "op": "add",
                        "author": GENERATOR,
                        "reason": f"Train a measured MuSiQue reasoning mistake ({kind}).",
                        "record": row.to_dict(),
                    },
                )
            )
    if not patches:
        raise PatchError(f"{pool}: no unseen MuSiQue question fits [curate.reasoning]")
    return patches, {
        "pool_version": config.pool_version,
        "pool_train_sha256": manifest["files"]["train"]["sha256"],
        "outcomes": dict(sorted(outcomes.items())),
        "questions": dict(Counter(kind for kind, _ in chosen)),
        "links": dict(sorted(Counter(str(len(r.citations)) for _, r in chosen).items())),
        "invented_names": sum(1 for _, r in chosen if r.provenance.params.get("substitutions")),
    }


def curate(config: RunConfig) -> tuple[Path, bool]:
    """Apply ``[curate]`` patches; returns (new dataset dir, all applied and valid)."""
    if config.curate is None:
        raise ConfigError('curation needs kind = "dataset" and a [curate] section')
    settings: CurateConfig = config.curate
    base_dir = locate_dataset(settings.base_dir, settings.base_run)
    base_manifest = load_manifest(base_dir)
    synth = synth_use(settings, config.name)
    records: list[Record] = []
    for split in SPLITS:
        records += read_records(split_path(base_dir, split))
    patch_files = [
        *render_patch_files(settings, base_dir),
        *teacher_patch_files(settings, base_dir),
        *synth_patch_files(settings),
        *settings.patches,
    ]
    patches: list[Patch] = []
    for path in patch_files:
        if not path.is_file():
            raise PatchError(f"patch file {path} not found")
        patches += read_patches(path)
    generated = []
    if settings.guided_readiness or settings.passage_readiness:
        mode = "guided_readiness" if settings.guided_readiness else "passage_readiness"
        for parent in records:
            variants = (
                readiness_variants(parent, config.seed, config.planning)
                if settings.guided_readiness
                else passage_variants(
                    parent,
                    config.seed,
                    settings.passage_distractors,
                    bridge=settings.passage_bridge,
                )
            )
            for child in variants:
                patches.append(
                    Patch(
                        f"[curate.{mode}]",
                        len(patches) + 1,
                        {
                            "patch": f"readiness-add.{child.id}",
                            "op": "add",
                            "author": GENERATOR,
                            "reason": f"Vary the evidence available for {parent.id}.",
                            "record": child.to_dict(),
                        },
                    )
                )
        if not patches:
            if settings.passage_readiness:
                raise PatchError("passage_readiness needs eligible MuSiQue training traces")
            raise PatchError("guided_readiness needs plain guided synth training chains")
    if settings.worlds is not None:
        generated = world_patches(
            settings.worlds,
            config.seed,
            settings.worlds_validation_fraction,
            {record.group for record in records},
        )
        patches = [*generated, *patches]
    expansion = None
    if settings.expand is not None:
        patches, expansion = expand_patches(records, settings.expand, config.seed)
    reasoning = None
    if settings.reasoning is not None:
        patches, reasoning = reasoning_patches(records, settings.reasoning, config.seed)
    parts = []
    grown = records
    for part in settings.parts:  # each part sees the records the earlier ones added
        added, summary = expand_patches(grown, part, config.seed)
        grown, _ = apply_patches(grown, added)
        patches += added
        parts.append(summary)
    curated, statuses = apply_patches(records, patches)
    selection = None
    if settings.select is not None:
        curated, selection = select_records(curated, settings.select)
    report = validate_records(
        curated,
        allowed_licences=settings.allowed_licences,
        near_duplicate_threshold=settings.near_duplicate_threshold,
    )
    run_dir = create_run_dir(config)
    for split in SPLITS:
        write_records(split_path(run_dir, split), (r for r in curated if r.split == split))
    validation = report.to_dict()
    write_json(run_dir / VALIDATION_FILE, validation)
    applied = sum(1 for s in statuses if s["status"] == "applied")
    files = [{"path": str(p), "sha256": file_sha256(p)} for p in patch_files]
    write_json(run_dir / PATCHES_FILE, {"files": files, "patches": statuses})
    sources = [
        *base_manifest.get("sources", []),
        {
            "kind": "curation",
            "generator": GENERATOR,
            "generator_version": GENERATOR_VERSION,
            "patch_files": files,
            "applied": applied,
            "rejected": len(statuses) - applied,
            **({"guided_readiness": applied} if settings.guided_readiness else {}),
            **({"passage_readiness": applied} if settings.passage_readiness else {}),
            **({"select": selection} if selection is not None else {}),
            **({"expand": expansion} if expansion is not None else {}),
            **({"parts": parts} if parts else {}),
            **({"reasoning": reasoning} if reasoning is not None else {}),
        },
    ]
    if synth is not None:
        sources.append(synth)
    if settings.worlds is not None:
        sources.append(
            {
                "kind": "worlds",
                "generator": worlds.GENERATOR,
                "generator_version": worlds.GENERATOR_VERSION,
                "licence": worlds.LICENCE,
                "settings": config_to_dict(settings.worlds),
                "records": len(generated),
            }
        )
    manifest = build_manifest(
        run_dir,
        name=config.name,
        records=curated,
        kg=None,
        kg_path=None,
        generator=GENERATOR,
        generator_version=GENERATOR_VERSION,
        seed=config.seed,
        validation=validation,
        sources=sources,
        parent={
            "dataset_dir": str(base_dir),
            "dataset_version": base_manifest.get("dataset_version"),
        },
    )
    if "source" in base_manifest:
        manifest["source"] = base_manifest["source"]
    write_json(run_dir / MANIFEST_FILE, manifest)
    return run_dir, report.ok and applied == len(statuses)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.curate",
        description="Apply patch files to a dataset, writing a new dataset version.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_dir, ok = curate(load_run_config(args.config, args.overrides))
    except (ConfigError, DatasetError, PatchError, RecordError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    patches = json.loads((run_dir / PATCHES_FILE).read_text())["patches"]
    rejected = [p for p in patches if p["status"] != "applied"]
    print(f"curated dataset written to {run_dir}")
    print(f"patches applied: {len(patches) - len(rejected)}, rejected: {len(rejected)}")
    for status in rejected:
        print(
            f"  rejected {status['patch']} ({status['file']}:{status['line']}): {status['error']}"
        )
    if not ok:
        print(f"see {run_dir / PATCHES_FILE} and {run_dir / VALIDATION_FILE}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
