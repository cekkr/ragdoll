"""What a training run had learned from by a given step.

A probe about something the model never trained on does not measure retention,
and one about something it trained on an hour ago measures something else than
one from its first steps. ``train`` draws its batches from a seeded stream
(:func:`ragdoll.finetune.train.training_batches`), so the examples consumed by
step N can be listed exactly, without having logged them:

    train_data.json (or train.json) -> SFT exports -> first N batches
    -> records whose answer was trained -> the facts those answers rest on

:func:`exposure` returns, for every such fact, the first and the last step that
taught it. A resumed run continues the stream of the run it resumes, also when
its data changed on the way. A warm start puts the steps of the run it started
from before step 1 (positions of zero and below).

``train`` writes :data:`TRAIN_DATA` when it starts, so a run can be probed while
it trains. Runs from before that file are read from their ``train.json``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.config import RunConfig
from ragdoll.dataset_files import load_dataset
from ragdoll.finetune.sft import SFT_REPORT, sft_file
from ragdoll.finetune.train import (
    ADAPTER_DIR,
    TRAIN_REPORT,
    Example,
    kept_step,
    training_batches,
)
from ragdoll.knowledge import Fact
from ragdoll.probes import composable, taught_ids
from ragdoll.records import MANIFEST_FILE, Record, record_source
from ragdoll.runs import write_json

TRAIN_DATA = "train_data.json"
TRAIN_DATA_VERSION = 1


class ExposureError(RuntimeError):
    """A training run whose data cannot be reconstructed."""


# -- the record a training run leaves ------------------------------------------------


def write_training_data(
    run_dir: Path,
    config: RunConfig,
    sft_dir: Path,
    dataset_version: str | None,
    *,
    resume_step: int = 0,
    previous: Mapping[str, Any] | None = None,
    init_adapter: Path | None = None,
) -> None:
    """Write :data:`TRAIN_DATA`: which SFT export feeds which steps of this run.

    ``previous`` names the export a resumed run read before its data changed, for
    a source run that has no such record of its own.
    """
    settings = config.train
    if settings is None:
        raise ValueError("training data need a [train] config")
    segment = {"sft_dir": str(sft_dir), "dataset_version": dataset_version, "after_step": 0}
    segments, warm_start = [segment], None
    if settings.resume_from is not None:
        try:
            before = read_training_data(settings.resume_from)
        except ExposureError:
            before = {"segments": [{**(previous or segment), "after_step": 0}]}
        warm_start = before.get("warm_start")
        segments = [s for s in before["segments"] if s["after_step"] < max(resume_step, 1)]
        if settings.resume_new_data:
            segments.append({**segment, "after_step": resume_step})
    elif init_adapter is not None:
        warm_start = {"adapter": str(init_adapter), "step": _adapter_step(init_adapter)}
    write_json(
        run_dir / TRAIN_DATA,
        {
            "version": TRAIN_DATA_VERSION,
            "seed": config.seed,
            "grad_accumulation": settings.grad_accumulation,
            "mixed_batches": settings.mixed_batches,
            "batch_source": settings.batch_source,
            "source_examples": settings.source_examples,
            "segments": segments,
            "warm_start": warm_start,
        },
    )


def _adapter_step(adapter: Path) -> int | None:
    """The step an adapter directory was saved at."""
    if (step := kept_step(adapter)) is not None:
        return step
    report = _read_json(adapter.parent / TRAIN_REPORT)
    if report is None:
        return None
    return report.get("best_step" if adapter.name == ADAPTER_DIR else "steps")


def read_training_data(run_dir: Path) -> dict[str, Any]:
    """The content of :data:`TRAIN_DATA`, rebuilt from ``train.json`` for older runs."""
    data = _read_json(run_dir / TRAIN_DATA)
    if data is not None:
        if data.get("version") != TRAIN_DATA_VERSION:
            raise ExposureError(f"{run_dir}: {TRAIN_DATA} version {data.get('version')}")
        return data
    report = _read_json(run_dir / TRAIN_REPORT)
    if report is None:
        raise ExposureError(f"{run_dir} has neither {TRAIN_DATA} nor {TRAIN_REPORT}")
    settings = report["settings"]
    segments = [
        {
            "sft_dir": report["sft_dir"],
            "dataset_version": report.get("dataset_version"),
            "after_step": 0,
        }
    ]
    resume = report.get("resume") or {}
    if resume.get("previous_data"):
        segments[0]["after_step"] = resume["checkpoint_step"]
        segments.insert(0, {**resume["previous_data"], "after_step": 0})
    adapter = report.get("init_adapter")
    if resume and adapter:
        # A resumed warm start names the adapter it resumed, not the one it began with.
        try:
            adapter = (read_training_data(Path(settings["resume_from"]))["warm_start"] or {}).get(
                "adapter"
            )
        except ExposureError:
            adapter = settings.get("init_adapter") or f"{settings.get('init_run')}/{ADAPTER_DIR}"
    return {
        "version": TRAIN_DATA_VERSION,
        "seed": report["seed"],
        "grad_accumulation": settings["grad_accumulation"],
        "mixed_batches": bool(settings.get("mixed_batches")),
        "batch_source": settings.get("batch_source"),
        "source_examples": settings.get("source_examples", 0),
        "segments": segments,
        "warm_start": {"adapter": adapter, "step": _adapter_step(Path(adapter))}
        if adapter
        else None,
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# -- the steps behind a model ----------------------------------------------------------


@dataclass(frozen=True)
class Span:
    """Consecutive steps of one run that read one SFT export."""

    sft_dir: Path
    seed: int
    accumulation: int
    mixed: bool
    first: int
    last: int
    #: ``position = step + shift``: 1..N in the probed run, zero and below before it.
    shift: int
    batch_source: str | None = None
    source_examples: int = 0


@dataclass
class History:
    run: Path
    step: int
    spans: list[Span]
    #: Parts of the history that could not be read, in words.
    missing: list[str] = field(default_factory=list)


def history(train_run: Path, step: int | None = None, copies: Sequence[Path] = ()) -> History:
    """Every span of steps behind ``train_run`` at ``step`` (default: its exported step).

    ``copies`` are local directories for data and runs recorded under a path of
    another machine. They match by directory name, SFT exports and datasets also by
    dataset version.
    """
    report = _read_json(train_run / TRAIN_REPORT)
    if step is None:
        if report is not None:
            step = report.get("best_step")
            if step is None:
                step = report.get("steps")
        if step is None:
            raise ExposureError(f"{train_run} is not finished: say which step to probe")
    if step < 0 or (report is not None and step > (report.get("steps") or step)):
        raise ExposureError(f"{train_run} has no step {step}")
    result = History(train_run, step, [])
    run, last, shift, seen = train_run, step, 0, set()
    while True:
        seen.add(run.name)
        data = read_training_data(run)
        ends = [s["after_step"] for s in data["segments"][1:]] + [last]
        for segment, end in zip(data["segments"], ends, strict=True):
            first, end = segment["after_step"] + 1, min(end, last)
            if first > end:
                continue
            found = find_copy(segment.get("sft_dir"), segment.get("dataset_version"), copies)
            if found is None:
                result.missing.append(f"steps {first}-{end} of {run.name}: no local SFT export")
                continue
            result.spans.append(
                Span(
                    found,
                    data["seed"],
                    data["grad_accumulation"],
                    data["mixed_batches"],
                    first,
                    end,
                    shift,
                    data.get("batch_source"),
                    data.get("source_examples", 0),
                )
            )
        warm = data.get("warm_start")
        if not warm:
            return result
        adapter = Path(warm["adapter"])
        made_by = adapter.parent if kept_step(adapter) is None else adapter.parent.parent
        source = find_copy(str(made_by), None, copies)
        if source is None or source.name in seen:
            result.missing.append(f"the warm start from {made_by.name}: no local run")
            return result
        before = warm.get("step")
        if before is None:
            before = _adapter_step(source / adapter.name)
        if before is None:
            result.missing.append(f"the warm start from {source.name}: unknown step")
            return result
        run, last, shift = source, before, shift - before


def find_copy(recorded: str | None, version: str | None, copies: Sequence[Path]) -> Path | None:
    """``recorded`` if it is a directory here, else a local directory that holds the same."""
    if recorded is None:
        return None
    path = Path(recorded)
    if path.is_dir():
        return path
    for copy in copies:
        if copy.name == path.name:
            return copy
    for root in (paths.runs_dir(), paths.REPO_ROOT):
        for local in root.glob(f"*/{path.name}"):
            if local.is_dir():
                return local
    for copy in copies if version is not None else ():
        same_kind = any(
            (copy / name).is_file() and marker in path.parts
            for name, marker in ((SFT_REPORT, "finetune"), (MANIFEST_FILE, "dataset"))
        )
        meta = _read_json(copy / SFT_REPORT) or _read_json(copy / MANIFEST_FILE) or {}
        if same_kind and meta.get("dataset_version") == version:
            return copy
    return None


# -- what those steps taught -------------------------------------------------------------


@dataclass
class Exposure:
    history: History
    #: Facts an answer was trained on: position of the first and of the last such step.
    taught: dict[Fact, tuple[int, int]]
    #: Every fact of a graph any trained prompt came from.
    shown: set[Fact]
    #: Records with a trained answer.
    learned: int
    #: Records with facts by leakage group, from the training and the validation split.
    train: dict[str, list[Record]]
    held_out: dict[str, list[Record]]

    @property
    def step(self) -> int:
        return self.history.step

    def recent_from(self, share: float) -> int:
        """First step of the recent window: the last ``share`` of the run's steps."""
        return self.step - max(1, round(share * self.step)) + 1

    def slice_of(self, facts: Iterable[Fact], recent: int) -> str | None:
        """``old``, ``new`` or ``unseen``, or ``None`` when the facts are of several kinds.

        ``old``: every fact was taught and none since step ``recent``. ``new``: every
        fact was taught, at least one for the first time since then. ``unseen``: no
        trained prompt came from a graph with any of them.
        """
        facts = list(facts)
        if not any(fact in self.shown for fact in facts):
            return "unseen"
        times = [self.taught.get(fact) for fact in facts]
        known = [t for t in times if t is not None]
        if len(known) != len(times):
            return None
        if max(last for _, last in known) < recent:
            return "old"
        return "new" if max(first for first, _ in known) >= recent else None


def exposure(source: History, copies: Sequence[Path] = ()) -> Exposure:
    """Replay the data order of ``source`` and collect what its steps taught."""
    answered: dict[str, tuple[int, int]] = {}
    touched: set[str] = set()
    train: dict[str, Record] = {}
    held_out: dict[str, Record] = {}
    datasets: set[Path] = set()
    for span in source.spans:
        rows = _rows(span.sft_dir)
        stream = training_batches(
            [Example([], [], str(i), row[2], row[3]) for i, row in enumerate(rows)],
            span.accumulation,
            span.seed,
            mixed=span.mixed,
            batch_source=span.batch_source,
            source_examples=span.source_examples,
        )
        batches = islice(stream, span.first - 1, span.last)
        for position, batch in enumerate(batches, start=span.first + span.shift):
            for example in batch:
                record, kind, _, _ = rows[int(example.key)]
                touched.add(record)
                if kind == "answer":
                    first, last = answered.get(record, (position, position))
                    answered[record] = (min(first, position), max(last, position))
        dataset = _dataset(span.sft_dir, copies)
        if dataset not in datasets:
            datasets.add(dataset)
            for split, found in (("train", train), ("validation", held_out)):
                for record in load_dataset(dataset, split)[1]:
                    if composable(record):
                        found.setdefault(record.id, record)
    taught: dict[Fact, tuple[int, int]] = {}
    shown: set[Fact] = set()
    for record in train.values():
        graph = record.trace.graph if record.trace is not None else None
        if graph is None or record.id not in touched:
            continue
        shown.update(graph.facts)
        if record.id not in answered:
            continue
        first, last = answered[record.id]
        rests_on = taught_ids(record)
        for fact in graph.facts:
            if fact.id in rests_on:
                known = taught.get(fact, (first, last))
                taught[fact] = (min(known[0], first), max(known[1], last))
    return Exposure(
        source,
        taught,
        shown,
        len(answered),
        _by_group(train.values()),
        _by_group(held_out.values()),
    )


def _rows(sft_dir: Path) -> list[tuple[str, str, str, str]]:
    """``(record, kind, objective, source)`` of every training row, in file order."""
    rows = []
    with (sft_dir / sft_file("train")).open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            rows.append(
                (
                    row["record"],
                    row["kind"],
                    row.get("objective", ""),
                    row.get("source") or record_source(row["record"]),
                )
            )
    return rows


def _dataset(sft_dir: Path, copies: Sequence[Path]) -> Path:
    report = _read_json(sft_dir / SFT_REPORT) or {}
    found = find_copy(report.get("dataset_dir"), report.get("dataset_version"), copies)
    if found is None:
        raise ExposureError(f"{sft_dir}: its dataset {report.get('dataset_dir')} is not here")
    version = (_read_json(found / MANIFEST_FILE) or {}).get("dataset_version")
    if version != report.get("dataset_version"):
        raise ExposureError(
            f"{found} is dataset {version}, {sft_dir.name} was made from "
            f"{report.get('dataset_version')}"
        )
    return found


def _by_group(records: Iterable[Record]) -> dict[str, list[Record]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        groups[record.group].append(record)
    return dict(groups)
