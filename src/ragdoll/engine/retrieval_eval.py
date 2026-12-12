"""Measure retrieval alone (no model) on a dataset split.

    python -m ragdoll.engine.retrieval_eval CONFIG     # e.g. configs/toy-retrieval.toml

Takes a ``kind = "eval"`` config with ``[eval]`` (dataset and split; ``modes``
is ignored) and ``[engine]`` (graph, documents, store), plus the optional
``[retrieval]`` settings. Every answerable record's question goes through
:class:`~ragdoll.engine.retrieval.Retriever`; its gold items are the record's
``citations`` (the fact, the two facts of a two-hop question, the procedure).
Unanswerable records are skipped and counted: their withheld fact is in the
graph, so a retriever that finds it is right, not wrong.

Per record::

    recall         share of gold items in the assembled context
    found_all      every gold item is in the context
    ranked_recall  share of gold items among the best top_k candidates (before
                   the token budget)
    mrr            1 / rank of the first gold item in the full ranking (0 if absent)
    context_items  items in the context; context_tokens  its token count
    queries        store queries the retrieval made

Writes ``retrieval.jsonl`` (one line per record, with the ranking and query
trace) and ``retrieval_metrics.json`` (means per task type and overall) into
``runs/eval/<UTC>-<name>/``. Token counts use :func:`estimate_tokens`: this
command loads no model. Exit status: 0 done, 2 config, dataset, graph or store
error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragdoll.config import ConfigError, RunConfig, add_override_argument, load_run_config
from ragdoll.dataset_files import DatasetError, check_graph, load_dataset, resolve_dataset
from ragdoll.engine.ingest import IngestError, build_engine_kg
from ragdoll.engine.retrieval import Retrieval, Retriever
from ragdoll.engine.session import open_store
from ragdoll.engine.store import GraphStoreError, kg_info
from ragdoll.paths import REPO_ROOT
from ragdoll.records import Record, RecordError
from ragdoll.runs import create_run_dir, write_json

RESULTS_FILE = "retrieval.jsonl"
METRICS_FILE = "retrieval_metrics.json"

METRICS = (
    "recall",
    "found_all",
    "ranked_recall",
    "mrr",
    "context_items",
    "context_tokens",
    "queries",
)


def score_retrieval(record: Record, retrieval: Retrieval, top_k: int) -> dict[str, Any]:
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
    }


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


def run(config: RunConfig) -> Path:
    if config.eval is None or config.engine is None:
        raise ConfigError('retrieval evaluation needs kind = "eval", [eval] and [engine]')
    dataset_dir = resolve_dataset(config.eval)
    manifest, records = load_dataset(dataset_dir, config.eval.split)
    if config.eval.limit is not None:
        records = records[: config.eval.limit]
    kg = build_engine_kg(config.engine, root=REPO_ROOT)
    check_graph(manifest, kg)
    if config.planning.max_rounds:
        print(
            "note: [planning] is ignored here (planning needs the model); "
            "python -m ragdoll.finetune.evaluate measures it as context_recall",
            file=sys.stderr,
        )
    run_dir = create_run_dir(config)
    rows = []
    skipped = 0
    with (
        open_store(config.engine, kg, workdir=run_dir) as store,
        (run_dir / RESULTS_FILE).open("w", encoding="utf-8") as out,
    ):
        retriever = Retriever(store, config.retrieval)
        for record in records:
            if not record.answerable:
                skipped += 1
                continue
            retrieval = retriever.retrieve(record.question)
            scores = score_retrieval(record, retrieval, config.retrieval.top_k)
            rows.append((record.task_type, scores))
            line = {
                "record_id": record.id,
                "task_type": record.task_type,
                "gold": list(record.citations),
                "score": scores,
                "retrieval": retrieval.to_dict(),
            }
            out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
    metrics = aggregate(rows)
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
            "store": config.engine.store,
            "graph": kg_info(kg).to_dict(),
            "metrics": metrics,
        },
    )
    print(format_table(metrics))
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
    args = parser.parse_args(argv)
    try:
        run(load_run_config(args.config, args.overrides))
    except (ConfigError, DatasetError, RecordError, IngestError, GraphStoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
