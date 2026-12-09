"""Evaluate a model on a dataset split.

    python -m ragdoll.finetune.evaluate CONFIG     # e.g. configs/toy-eval.toml

Reads a ``kind = "eval"`` run config, loads the dataset split through the
shared record schema (ragdoll.records; never ragdoll.dataset), runs every
record in each mode (``closed_book``: question only; ``with_context``: the
record's retrieved context, rendered by the shared serializer), scores the
answers (ragdoll.finetune.metrics) and writes into ``runs/eval/<UTC>-<name>/``::

    run.json  predictions.jsonl  metrics.json

The dataset's format versions must match the code's, otherwise the prompts
would differ from the ones the dataset was built for. Only the GGUF backend
exists so far; the model is any GGUF the ``[inference]`` section names.

Exit status: 0 done, 2 config, dataset or model error. Metrics never fail the
run: an evaluation reports numbers, it does not gate on them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, Completion, GGUFModel, ModelLoadError
from ragdoll.config import ConfigError, EvalConfig, RunConfig, load_run_config
from ragdoll.context import CONTEXT_FORMAT_VERSION, PROMPT_FORMAT_VERSION
from ragdoll.finetune.metrics import WITH_CONTEXT, aggregate, score_answer
from ragdoll.records import (
    MANIFEST_FILE,
    RECORD_SCHEMA_VERSION,
    Record,
    RecordError,
    read_records,
    split_path,
)
from ragdoll.runs import create_run_dir, latest_run, write_json

PREDICTIONS_FILE = "predictions.jsonl"
METRICS_FILE = "metrics.json"

ChatFn = Callable[[list[dict[str, str]]], Completion]


class DatasetError(ValueError):
    """The dataset to evaluate is missing or incompatible."""


def resolve_dataset(settings: EvalConfig) -> Path:
    if settings.dataset_dir is not None:
        path = settings.dataset_dir
    else:
        path = latest_run("dataset", settings.dataset_run)
        if path is None:
            raise DatasetError(
                f"no dataset run named {settings.dataset_run!r}; build it with "
                "python -m ragdoll.dataset.build"
            )
    if not (path / MANIFEST_FILE).is_file():
        raise DatasetError(f"{path} is not a dataset directory (no {MANIFEST_FILE})")
    return path


def load_dataset(path: Path, split: str) -> tuple[dict[str, Any], list[Record]]:
    """Manifest and records of one split, after checking format compatibility."""
    manifest = json.loads((path / MANIFEST_FILE).read_text())
    expected = {
        "record_schema": RECORD_SCHEMA_VERSION,
        "context": CONTEXT_FORMAT_VERSION,
        "prompt": PROMPT_FORMAT_VERSION,
    }
    found = {k: manifest.get("formats", {}).get(k) for k in expected}
    if found != expected:
        raise DatasetError(f"{path}: dataset formats {found} differ from this code's {expected}")
    if not manifest.get("validation", {}).get("ok", False):
        raise DatasetError(f"{path}: dataset failed validation; see validation.json")
    return manifest, read_records(split_path(path, split))


def evaluate_records(
    records: Sequence[Record],
    modes: Sequence[str],
    chat: ChatFn,
    *,
    on_prediction: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run and score every record in every mode; returns the aggregate metrics.

    ``chat`` maps prompt messages to a :class:`Completion` (``GGUFModel.chat``
    or a stand-in). Each prediction is passed to ``on_prediction`` as it is made.
    """
    rows = []
    for mode in modes:
        for record in records:
            messages = record.prompt_messages(with_context=mode == WITH_CONTEXT)
            started = time.perf_counter()
            completion = chat(messages)
            seconds = time.perf_counter() - started
            score = score_answer(record, completion.text, mode=mode)
            rows.append((mode, record.task_type, score))
            if on_prediction is not None:
                on_prediction(
                    {
                        "record_id": record.id,
                        "mode": mode,
                        "task_type": record.task_type,
                        "answer": completion.text,
                        "reasoning": completion.reasoning,
                        "finish_reason": completion.finish_reason,
                        "prompt_sha256": hashlib.sha256(completion.prompt.encode()).hexdigest(),
                        "prompt_tokens": completion.prompt_tokens,
                        "completion_tokens": completion.completion_tokens,
                        "seconds": round(seconds, 3),
                        "score": score.to_dict(),
                    }
                )
    return aggregate(rows)


def run(config: RunConfig, *, chat: ChatFn | None = None, verbose: bool = False) -> Path:
    """Evaluate as configured; ``chat`` overrides the model (tests)."""
    if config.eval is None:
        raise ConfigError('evaluation needs kind = "eval" and an [eval] section')
    settings = config.eval
    dataset_dir = resolve_dataset(settings)
    manifest, records = load_dataset(dataset_dir, settings.split)
    if settings.limit is not None:
        records = records[: settings.limit]

    model = None
    if chat is None:
        model = GGUFModel(config.inference, seed=config.seed, verbose=verbose)
        chat = model.chat
    try:
        run_dir = create_run_dir(config)
        print(f"evaluating {len(records)} {settings.split} records x {len(settings.modes)} modes")
        with (run_dir / PREDICTIONS_FILE).open("w", encoding="utf-8") as out:

            def save(prediction: dict[str, Any]) -> None:
                out.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                mark = {True: "ok", False: "x", None: "-"}[prediction["score"]["answer_correct"]]
                print(f"  [{prediction['mode']}] {prediction['record_id']}: {mark}")

            metrics = evaluate_records(records, settings.modes, chat, on_prediction=save)
    finally:
        if model is not None:
            model.close()
    write_json(
        run_dir / METRICS_FILE,
        {
            "dataset": {
                "dir": str(dataset_dir),
                "name": manifest.get("name"),
                "dataset_version": manifest.get("dataset_version"),
                "split": settings.split,
                "records": len(records),
            },
            "modes": list(settings.modes),
            "metrics": metrics,
        },
    )
    print(format_table(metrics))
    print(f"metrics: {run_dir / METRICS_FILE}")
    return run_dir


def format_table(metrics: dict[str, dict[str, dict[str, Any]]]) -> str:
    columns = (
        "n",
        "answer_correct",
        "refusal_correct",
        "refused",
        "citation_recall",
        "citation_precision",
        "invalid_citations",
        "step_order",
    )
    header = f"{'mode':<13}{'task':<14}" + "".join(f"{c[:12]:>13}" for c in columns)
    lines = [header]
    for mode, by_task in metrics.items():
        for task, cell in by_task.items():
            values = "".join(f"{'-' if cell[c] is None else cell[c]:>13}" for c in columns)
            lines.append(f"{mode:<13}{task:<14}{values}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.evaluate", description="Evaluate a model on a dataset."
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        run(load_run_config(args.config), verbose=args.verbose)
    except (ConfigError, DatasetError, RecordError, ModelLoadError, BackendUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
