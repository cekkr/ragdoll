"""Measure retrieval alone (no model) on a dataset split.

    python -m ragdoll.engine.retrieval_eval CONFIG     # e.g. configs/toy-retrieval.toml
    python -m ragdoll.engine.retrieval_eval CONFIG --set eval.split=validation \
        --grid retrieval.top_k=4,8 --grid retrieval.hops=0,1,2

Takes a ``kind = "eval"`` config with ``[eval]`` (dataset and split; ``modes``
is ignored) and ``[engine]`` (graph, documents, store), plus the optional
``[retrieval]`` settings. Every answerable record's question goes through
:class:`~ragdoll.engine.retrieval.Retriever`; its gold items are the record's
``citations`` (the fact, the two facts of a two-hop question, the procedure).
Records without an answer are skipped and counted (``skipped_unanswerable``):
an ``unanswerable`` record's withheld fact is in the graph, so a retriever that
finds it is right, not wrong, and a ``not_in_graph`` record has nothing to find.

Per record::

    recall         share of gold items in the assembled context
    found_all      every gold item is in the context
    ranked_recall  share of gold items among the best top_k candidates (before
                   the token budget)
    mrr            1 / rank of the first gold item in the full ranking (0 if absent)
    context_items  items in the context; context_tokens  its token count
    queries        store queries the retrieval made
    nodes          nodes those queries returned or read (the request budget's count)

``retrieval_metrics.json`` also holds ``budget``: how much of the per-request
:class:`~ragdoll.engine.query.QueryBudget` the questions used (mean, 95th
percentile and maximum of queries and nodes, the share of the budget the
maximum takes, and how many questions used more than half of it). A question
near the budget would fail once the graph grows (:func:`budget_report`).

Writes ``retrieval.jsonl`` (one line per record, with the ranking and query
trace) and ``retrieval_metrics.json`` (means per task type and overall) into
``runs/eval/<UTC>-<name>/``. Token counts use :func:`estimate_tokens`: this
command loads no model.

``--grid KEY=V1,V2,...`` (repeatable; ``retrieval.*`` keys only) sweeps the
retrieval settings instead: every combination is scored on the same loaded
store, and ``sweep.json`` lists them best first — by recall, then MRR, then
fewer context tokens — with the overall and per-task-type means of each
(:func:`sweep`). Tuning reads the validation (or train) split: the test split is
refused, because settings picked on it would make its numbers optimistic.

Exit status: 0 done, 2 config, dataset, graph or store error.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from ragdoll.config import (
    UNSET,
    ConfigError,
    RetrievalConfig,
    RunConfig,
    add_override_argument,
    config_to_dict,
    load_run_config,
    parse_override,
    updated,
)
from ragdoll.dataset_files import DatasetError, check_graph, load_dataset, resolve_dataset
from ragdoll.engine.ingest import IngestError, build_engine_kg
from ragdoll.engine.query import QueryBudget
from ragdoll.engine.retrieval import Retrieval, Retriever
from ragdoll.engine.session import open_store
from ragdoll.engine.store import GraphStore, GraphStoreError, kg_info
from ragdoll.engine.words import memory_store
from ragdoll.knowledge import KnowledgeGraph
from ragdoll.paths import REPO_ROOT
from ragdoll.records import Record, RecordError
from ragdoll.runs import create_run_dir, write_json

RESULTS_FILE = "retrieval.jsonl"
METRICS_FILE = "retrieval_metrics.json"
SWEEP_FILE = "sweep.json"
#: Most setting combinations one sweep runs.
MAX_COMBINATIONS = 256

METRICS = (
    "recall",
    "found_all",
    "ranked_recall",
    "mrr",
    "context_items",
    "context_tokens",
    "queries",
    "nodes",
)


def score_retrieval(
    record: Record, retrieval: Retrieval, top_k: int, nodes: int = 0
) -> dict[str, Any]:
    gold = list(record.citations)
    selected = set(retrieval.items)
    ranking = [r.id for r in retrieval.ranked]
    candidates = set(ranking[:top_k])
    first = next((i for i, item in enumerate(ranking, 1) if item in set(gold)), None)
    return {
        "recall": sum(g in selected for g in gold) / len(gold),
        "found_all": all(g in selected for g in gold),
        "ranked_recall": sum(g in candidates for g in gold) / len(gold),
        "mrr": 0.0 if first is None else 1 / first,
        "context_items": len(retrieval.items),
        "context_tokens": retrieval.context_tokens,
        "queries": len(retrieval.trace),
        "nodes": nodes,
    }


def percentile(values: Sequence[float], share: float) -> float:
    """Nearest-rank percentile (``share`` in (0, 1]) of a non-empty sequence."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def budget_report(
    rows: Sequence[tuple[str, dict[str, Any]]], budget: QueryBudget | None = None
) -> dict[str, Any]:
    """How much of the per-request query budget the questions used."""
    budget = budget or QueryBudget()
    report: dict[str, Any] = {"n": len(rows)}
    for metric, limit in (("queries", budget.max_queries), ("nodes", budget.max_nodes)):
        values = [float(scores[metric]) for _, scores in rows]
        if not values:
            report[metric] = {"limit": limit}
            continue
        report[metric] = {
            "limit": limit,
            "mean": round(sum(values) / len(values), 2),
            "p95": percentile(values, 0.95),
            "max": max(values),
            "max_share": round(max(values) / limit, 4),
            "over_half": sum(v > limit / 2 for v in values),
        }
    return report


def aggregate(rows: Sequence[tuple[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Mean of every metric per task type and over ``all`` (booleans as rates)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task_type, scores in rows:
        groups[task_type].append(scores)
        groups["all"].append(scores)
    result = {}
    for name in sorted(groups, key=lambda g: (g == "all", g)):
        scores = groups[name]
        cell: dict[str, Any] = {"n": len(scores)}
        for metric in METRICS:
            cell[metric] = round(sum(float(s[metric]) for s in scores) / len(scores), 4)
        result[name] = cell
    return result


def _load(config: RunConfig) -> tuple[Path, dict[str, Any], list[Record], KnowledgeGraph | None]:
    if config.eval is None:
        raise ConfigError('retrieval evaluation needs kind = "eval" and [eval]')
    if config.engine is None and not config.eval.trace_retrieval:
        raise ConfigError("retrieval evaluation needs [engine] or eval.trace_retrieval")
    dataset_dir = resolve_dataset(config.eval)
    manifest, records = load_dataset(dataset_dir, config.eval.split)
    if config.eval.limit is not None:
        records = records[: config.eval.limit]
    if config.eval.trace_retrieval:
        if not any(record.trace for record in records):
            raise DatasetError(
                "trace retrieval evaluation requires query traces in the selected split"
            )
        return dataset_dir, manifest, records, None
    assert config.engine is not None
    kg = build_engine_kg(config.engine, root=REPO_ROOT)
    check_graph(manifest, kg)
    return dataset_dir, manifest, records, kg


def parse_grid(items: Sequence[str]) -> dict[str, tuple[Any, ...]]:
    """``["retrieval.top_k=4,8"]`` → ``{"top_k": (4, 8)}`` (values are TOML scalars)."""
    grid: dict[str, tuple[Any, ...]] = {}
    fields = {f.name for f in dataclasses.fields(RetrievalConfig)}
    for item in items:
        key, sep, raw = item.partition("=")
        section, _, name = key.strip().partition(".")
        if not sep or section != "retrieval" or name not in fields:
            raise ConfigError(
                f"--grid {item!r}: expected retrieval.<setting>=V1,V2,... with a setting "
                f"of {sorted(fields)}"
            )
        values = []
        for text in raw.split(","):
            _keys, value = parse_override(f"{key}={text}")
            if value is UNSET:
                raise ConfigError(f"--grid {item!r}: empty value")
            values.append(value)
        if name in grid:
            raise ConfigError(f"--grid: {key} given twice")
        grid[name] = tuple(dict.fromkeys(values))
    return grid


def combinations(base: RetrievalConfig, grid: dict[str, tuple[Any, ...]]) -> list[RetrievalConfig]:
    """Every combination of ``grid`` values on top of ``base`` (each validated)."""
    names = list(grid)
    count = 1
    for values in grid.values():
        count *= len(values)
    if count > MAX_COMBINATIONS:
        raise ConfigError(f"--grid: {count} combinations, at most {MAX_COMBINATIONS}")
    return [
        updated(base, dict(zip(names, values, strict=True)), "--grid retrieval")
        for values in itertools.product(*(grid[n] for n in names))
    ]


def _score_all(
    store: GraphStore | None, records: Sequence[Record], settings: RetrievalConfig
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[Record, Retrieval, dict[str, Any]]]]:
    retriever = Retriever(store, settings) if store is not None else None
    rows, details = [], []
    for record in records:
        if not record.answerable:
            continue
        current = retriever
        if current is None:
            if record.trace is None:
                continue
            current = Retriever(memory_store(record.trace.graph, settings), settings)
        budget = QueryBudget()
        retrieval = current.retrieve(record.question, budget=budget)
        scores = score_retrieval(record, retrieval, settings.top_k, budget.nodes)
        group = record.trace.pattern if store is None and record.trace else record.report_group()
        rows.append((group, scores))
        details.append((record, retrieval, scores))
    return rows, details


def sweep(config: RunConfig, grid: dict[str, tuple[Any, ...]]) -> Path:
    """Score every combination of ``grid`` on the config's split; write :data:`SWEEP_FILE`."""
    assert config.eval is not None
    if config.eval.split == "test":
        raise ConfigError(
            "retrieval settings are tuned on validation (or train), never on test: "
            "--set eval.split=validation"
        )
    settings = combinations(config.retrieval, grid)
    dataset_dir, manifest, records, kg = _load(config)
    run_dir = create_run_dir(config)
    results = []
    session = (
        open_store(config.engine, kg, config.retrieval, workdir=run_dir)
        if kg is not None
        else nullcontext()
    )
    with session as store:
        for candidate in settings:
            rows, _details = _score_all(store, records, candidate)
            metrics = aggregate(rows)
            results.append({"retrieval": config_to_dict(candidate), "metrics": metrics})
    results.sort(key=_rank)
    write_json(
        run_dir / SWEEP_FILE,
        {
            "dataset": {
                "dir": str(dataset_dir),
                "name": manifest.get("name"),
                "dataset_version": manifest.get("dataset_version"),
                "split": config.eval.split,
                "records": len(records),
                "skipped_unanswerable": sum(not r.answerable for r in records),
            },
            "store": config.engine.store if config.engine is not None else "memory",
            "graph": kg_info(kg).to_dict() if kg is not None else None,
            "trace_retrieval": config.eval.trace_retrieval,
            "grid": {k: list(v) for k, v in grid.items()},
            "ranking": "recall, then mrr, then fewer context_tokens",
            "results": results,
        },
    )
    print(format_sweep(results, list(grid)))
    print(f"{len(results)} settings; best first in {run_dir / SWEEP_FILE}")
    return run_dir


def _rank(result: dict[str, Any]) -> tuple[float, float, float]:
    overall = result["metrics"].get("all", {})
    return (-overall.get("recall", 0.0), -overall.get("mrr", 0.0), overall.get("context_tokens", 0))


def format_sweep(results: Sequence[dict[str, Any]], names: Sequence[str]) -> str:
    columns = ("recall", "found_all", "mrr", "context_tokens")
    lines = ["".join(f"{n[:13]:>14}" for n in (*names, *columns))]
    for result in results:
        overall = result["metrics"].get("all", {})
        cells = [result["retrieval"][n] for n in names] + [overall.get(c, "") for c in columns]
        lines.append("".join(f"{c!s:>14}" for c in cells))
    return "\n".join(lines)


def run(config: RunConfig) -> Path:
    dataset_dir, manifest, records, kg = _load(config)
    assert config.eval is not None
    if config.planning.max_rounds:
        print(
            "note: [planning] is ignored here (planning needs the model); "
            "python -m ragdoll.finetune.evaluate measures it as context_recall",
            file=sys.stderr,
        )
    run_dir = create_run_dir(config)
    session = (
        open_store(config.engine, kg, config.retrieval, workdir=run_dir)
        if kg is not None
        else nullcontext()
    )
    with (
        session as store,
        (run_dir / RESULTS_FILE).open("w", encoding="utf-8") as out,
    ):
        skipped = sum(not r.answerable for r in records)
        rows, details = _score_all(store, records, config.retrieval)
        for record, retrieval, scores in details:
            line = {
                "record_id": record.id,
                "task_type": record.task_type,
                "gold": list(record.citations),
                "score": scores,
                "retrieval": retrieval.to_dict(),
            }
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
    metrics = aggregate(rows)
    budget = budget_report(rows)
    write_json(
        run_dir / METRICS_FILE,
        {
            "dataset": {
                "dir": str(dataset_dir),
                "name": manifest.get("name"),
                "dataset_version": manifest.get("dataset_version"),
                "split": config.eval.split,
                "records": len(records),
                "skipped_unanswerable": skipped,
            },
            "store": config.engine.store if config.engine is not None else "memory",
            "graph": kg_info(kg).to_dict() if kg is not None else None,
            "trace_retrieval": config.eval.trace_retrieval,
            "metrics": metrics,
            "budget": budget,
        },
    )
    print(format_table(metrics))
    print(
        "budget: queries max {q[max]:g}/{q[limit]} (p95 {q[p95]:g}), nodes max {n[max]:g}/{n[limit]}"
        " (p95 {n[p95]:g}); {over} question(s) over half".format(
            q=budget["queries"],
            n=budget["nodes"],
            over=max(budget["queries"]["over_half"], budget["nodes"]["over_half"]),
        )
        if rows
        else "budget: no questions"
    )
    print(f"skipped {skipped} unanswerable records; metrics: {run_dir / METRICS_FILE}")
    return run_dir


def format_table(metrics: dict[str, dict[str, Any]]) -> str:
    columns = ("n", *METRICS)
    lines = [f"{'task':<14}" + "".join(f"{c[:13]:>14}" for c in columns)]
    for task, cell in metrics.items():
        lines.append(f"{task:<14}" + "".join(f"{cell[c]:>14}" for c in columns))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.retrieval_eval",
        description="Measure retrieval on a dataset split (no model).",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    parser.add_argument(
        "--grid",
        action="append",
        default=[],
        metavar="retrieval.KEY=V1,V2",
        help="sweep retrieval settings (repeatable): score every combination, best first",
    )
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        if args.grid:
            sweep(config, parse_grid(args.grid))
        else:
            run(config)
    except (ConfigError, DatasetError, RecordError, IngestError, GraphStoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
