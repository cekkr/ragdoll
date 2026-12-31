"""Evaluate a model on a dataset split.

    python -m ragdoll.finetune.evaluate CONFIG     # e.g. configs/toy-eval.toml

Reads a ``kind = "eval"`` run config, loads the dataset split through the
shared record schema (ragdoll.records; never ragdoll.dataset), runs every
record in each mode (``closed_book``: question only; ``with_context``: the
record's gold context plus distractors; ``retrieved``: what the engine
retrieves from the ``[engine]`` graph, answerable and ``not_in_graph`` records
only (an ``unanswerable`` record's withheld fact is in the graph); ``planned``:
``query_trace`` records only — the model runs the engine planner on the
record's trace graph from its first context, ``[planning] max_rounds`` rounds,
then answers from what it found; metrics are grouped by trace pattern — all
rendered by the shared serializer), scores the
answers (ragdoll.finetune.metrics) and writes into ``runs/eval/<UTC>-<name>/``::

    run.json  predictions.jsonl  metrics.json  transcript.md

``transcript.md`` shows every question step by step (ragdoll.finetune.transcript)
while the run goes on. The test split gets none: reading its failures would tune
on them.

The dataset's format versions must match the code's, otherwise the prompts
would differ from the ones the dataset was built for. Only the GGUF backend
exists so far; the model is any GGUF the ``[inference]`` section names.

Exit status: 0 done, 2 config, dataset or model error. Metrics never fail the
run: an evaluation reports numbers, it does not gate on them.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import secrets
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, Completion, GGUFModel, ModelLoadError
from ragdoll.config import (
    ConfigError,
    EvalConfig,
    PlanningConfig,
    RetrievalConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.context import ContextBundle, build_messages
from ragdoll.dataset_files import DatasetError, check_graph, load_dataset, resolve_dataset
from ragdoll.engine.answer import Engine
from ragdoll.engine.ingest import IngestError, build_engine_kg
from ragdoll.engine.planner import Planner
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.retrieval import Retrieval, Retriever, estimate_tokens
from ragdoll.engine.session import open_store
from ragdoll.engine.store import GraphStoreError, kg_info
from ragdoll.engine.words import memory_store
from ragdoll.finetune.metrics import (
    CLOSED_BOOK,
    PLANNED,
    RETRIEVED,
    WITH_CONTEXT,
    aggregate,
    contrast_metrics,
    intervals,
    score_answer,
    score_code,
    score_plan,
)
from ragdoll.finetune.validation import fixed_panel, sample
from ragdoll.grounding import GROUNDING_VERSION, enforce
from ragdoll.knowledge import KnowledgeGraphError, load_kg
from ragdoll.paths import REPO_ROOT
from ragdoll.pitfalls import Pitfall, PitfallError, pitfalls
from ragdoll.planning import LEGACY_PLANNING_FORMAT
from ragdoll.records import Record, RecordError
from ragdoll.runs import create_run_dir, write_json

PREDICTIONS_FILE = "predictions.jsonl"
METRICS_FILE = "metrics.json"
TRANSCRIPT_FILE = "transcript.md"

ChatFn = Callable[[list[dict[str, str]]], Completion]
RetrieveFn = Callable[[str], ContextBundle | Retrieval]
PlanFn = Callable[[Record], Retrieval]
#: Record, its prediction, the retrieval (if any) and the context the answer prompt showed.
TranscriptFn = Callable[[Record, dict[str, Any], Retrieval | None, ContextBundle | None], None]
CodeScoreFn = Callable[[Record, str], tuple[dict[str, Any], dict[str, Any]]]


def code_scorer(settings: EvalConfig) -> CodeScoreFn | None:
    """``score_code`` with the ``[eval]`` code settings, or None when none is set."""
    if not settings.execute_code and settings.pitfalls is None:
        return None
    catalogue: tuple[Pitfall, ...] = ()
    if settings.pitfalls is not None:
        try:
            catalogue = pitfalls(load_kg(settings.pitfalls))
        except (OSError, KnowledgeGraphError, PitfallError) as exc:
            raise ConfigError(f"eval.pitfalls: {settings.pitfalls}: {exc}") from exc

    def score(record: Record, answer: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return score_code(
            record,
            answer,
            execute=settings.execute_code,
            timeout=settings.code_timeout,
            python=str(settings.code_python) if settings.code_python is not None else None,
            catalogue=catalogue,
        )

    return score


def trace_planner(
    chat: ChatFn,
    retrieval: RetrievalConfig,
    planning: PlanningConfig,
    count_tokens: Callable[[str], int] = estimate_tokens,
    *,
    match_trace_format: bool = False,
    legacy_max_rounds: int | None = None,
) -> PlanFn:
    """A ``planned``-mode function: the model plans on each record's trace graph."""

    def plan(record: Record) -> Retrieval:
        if record.trace is None:
            raise ValueError(f"{record.id}: planned mode needs a query trace")
        store = memory_store(record.trace.graph, retrieval)
        retriever = Retriever(store, retrieval, count_tokens=count_tokens)
        settings = planning
        if match_trace_format:
            # Use configured budgets. Never infer a round budget from the solution.
            guided = record.trace.planning_format != LEGACY_PLANNING_FORMAT
            settings = dataclasses.replace(
                planning,
                guided=guided,
                stop_on_path=guided and planning.stop_on_path,
                recover_guided=guided and planning.recover_guided,
                max_rounds=planning.max_rounds
                if guided
                else legacy_max_rounds or planning.max_rounds,
            )
        planner = Planner(retriever, chat, settings)
        runner = QueryRunner(store, QueryBudget())
        return planner.plan(record.question, record.context.items, runner)

    return plan


def retrievable(record: Record) -> bool:
    """Whether ``retrieved`` mode scores ``record``: answerable records and
    ``not_in_graph`` ones (the graph lacks the answer, so the model must refuse),
    not ``unanswerable`` ones (they withhold a fact the graph holds)."""
    return record.answerable or record.task_type == "not_in_graph"


def evaluate_records(
    records: Sequence[Record],
    modes: Sequence[str],
    chat: ChatFn,
    *,
    retrieve: RetrieveFn | None = None,
    trace_retrieve: PlanFn | None = None,
    plan: PlanFn | None = None,
    on_prediction: Callable[[dict[str, Any]], None] | None = None,
    on_transcript: TranscriptFn | None = None,
    strict_grounding: bool = False,
    code_score: CodeScoreFn | None = None,
) -> dict[str, Any]:
    """Run and score every record in every mode; returns the aggregate metrics.

    ``chat`` maps prompt messages to a :class:`Completion` (``GGUFModel.chat``
    or a stand-in). ``retrieve`` maps a question to the context bundle the
    engine retrieves (or the whole :class:`Retrieval`, whose context size and
    planning rounds then go into the prediction); ``retrieved`` mode needs it
    and skips ``unanswerable`` records (their withheld fact is in the graph, so
    retrieval finds it); ``not_in_graph`` records stay, the model must refuse
    from what retrieval found. ``plan`` (``trace_planner``) runs ``planned`` mode, which
    takes only ``query_trace`` records and groups metrics by trace pattern. Each
    prediction is passed to ``on_prediction`` as it is made, then to
    ``on_transcript`` with its record, retrieval and context. With
    ``strict_grounding`` (``[grounding] strict``) an answer that is not grounded
    in the context it was shown becomes the refusal (``ragdoll.grounding``)
    before scoring, in every mode with a context; the model's own answer is kept
    as ``original_answer``. ``code_score`` (``metrics.score_code`` with the
    ``[eval]`` settings) adds the code scores of ``code`` traces and their
    details (``code`` in the prediction).
    """
    if RETRIEVED in modes and retrieve is None and trace_retrieve is None:
        raise ValueError("retrieved mode needs a retrieve function")
    if PLANNED in modes and plan is None:
        raise ValueError("planned mode needs a plan function")
    rows = []
    histories = []
    for mode in modes:
        for record in records:
            context = retrieval = None
            request_started = time.perf_counter()
            group = record.report_group()
            if mode == PLANNED:
                if record.trace is None:
                    continue
                assert plan is not None
                retrieval = plan(record)
                context, group = retrieval.bundle, record.trace.pattern
                messages = build_messages(record.question, context)
            elif mode == RETRIEVED:
                if trace_retrieve is not None:
                    if record.trace is None:
                        continue
                    retrieved = trace_retrieve(record)
                else:
                    if not retrievable(record):
                        continue
                    assert retrieve is not None
                    retrieved = retrieve(record.question)
                if isinstance(retrieved, Retrieval):
                    retrieval, context = retrieved, retrieved.bundle
                else:
                    context = retrieved
                messages = build_messages(record.question, context)
            else:
                messages = record.prompt_messages(with_context=mode == WITH_CONTEXT)
            started = time.perf_counter()
            completion = chat(messages)
            seconds = time.perf_counter() - started
            answer, problems = completion.text, None
            shown = record.gold_context() if mode == WITH_CONTEXT else context
            if strict_grounding and mode != CLOSED_BOOK:
                answer, problems = enforce(completion.text, shown, record.question)
            score = score_answer(record, answer, mode=mode, context=context)
            code_fields, code_details = code_score(record, answer) if code_score else ({}, {})
            if code_fields:
                score = dataclasses.replace(score, **code_fields)
            if mode == PLANNED:
                assert retrieval is not None
                score = dataclasses.replace(
                    score, **score_plan(record, retrieval.rounds, ready=bool(retrieval.ready_path))
                )
            rows.append((mode, group, score))
            if mode == WITH_CONTEXT and record.provenance.generator == "ragdoll.dataset.histories":
                histories.append((record, answer, score))
            if on_prediction is not None or on_transcript is not None:
                prediction = {
                    "record_id": record.id,
                    "mode": mode,
                    "task_type": record.task_type,
                    "answer": answer,
                    "reasoning": completion.reasoning,
                    "finish_reason": completion.finish_reason,
                    "prompt_sha256": hashlib.sha256(completion.prompt.encode()).hexdigest(),
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                    "mean_logprob": completion.mean_logprob,
                    "min_logprob": completion.min_logprob,
                    "seconds": round(seconds, 3),
                    "score": score.to_dict(),
                }
                if code_details:
                    prediction["code"] = code_details
                if problems is not None:
                    prediction["grounding"] = {"version": GROUNDING_VERSION, "problems": problems}
                    if problems:
                        prediction["original_answer"] = completion.text
                if context is not None:
                    prediction["context_items"] = list(context.items)
                if retrieval is not None:
                    prediction["context_tokens"] = retrieval.context_tokens
                    prediction["planning_rounds"] = len(retrieval.rounds)
                    if retrieval.ready_path:
                        prediction["ready_path"] = list(retrieval.ready_path)
                        prediction["pruned"] = list(retrieval.pruned)
                    if retrieval.rounds:
                        prediction["rounds"] = list(retrieval.rounds)
                    discarded = [i for r in retrieval.rounds for i in r["discarded"]]
                    prediction["discarded_items"] = discarded
                    prediction["discarded_citations"] = [
                        i for i in discarded if i in record.citations
                    ]
                    prediction["retrieval_seconds"] = round(started - request_started, 3)
                    prediction["total_seconds"] = round(seconds + started - request_started, 3)
                if mode == PLANNED and retrieval is not None:
                    prediction["pattern"] = group
                    prediction["plan_replies"] = [r["reply"] for r in retrieval.rounds]
                    prediction["plan_errors"] = [e for r in retrieval.rounds for e in r["errors"]]
                    prediction["plan_fallbacks"] = [
                        q for r in retrieval.rounds for q in r["fallback"]
                    ]
                if on_prediction is not None:
                    on_prediction(prediction)
                if on_transcript is not None:
                    on_transcript(record, prediction, retrieval, shown)
    metrics = aggregate(rows)
    for group, cell in contrast_metrics(histories).items():
        if group == "all":
            # A dataset may mix contrasts with other tasks.
            for key in ("paired_exact", "n_paired_exact"):
                metrics[WITH_CONTEXT]["all"][key] = cell[key]
        else:
            metrics[WITH_CONTEXT][group] = cell
    return metrics


def run(config: RunConfig, *, chat: ChatFn | None = None, verbose: bool = False) -> Path:
    """Evaluate as configured; ``chat`` overrides the model (tests)."""
    if config.eval is None:
        raise ConfigError('evaluation needs kind = "eval" and an [eval] section')
    settings = config.eval
    dataset_dir = resolve_dataset(settings)
    manifest, records = load_dataset(dataset_dir, settings.split)
    drawn = None
    if settings.validation_panel is not None:
        records, drawn = fixed_panel(settings.validation_panel, dataset_dir, manifest, records)
    elif settings.pool is not None:
        index = settings.draw if settings.draw is not None else secrets.randbelow(2**31)
        records, drawn = sample(records, settings, config.seed, index)
        print(f"validation draw {index}: {len(records)} of a pool of {settings.pool}")
    elif settings.limit is not None:
        records = records[: settings.limit]

    kg = None
    if RETRIEVED in settings.modes and not settings.trace_retrieval:
        assert config.engine is not None  # RunConfig requires [engine] for this mode
        kg = build_engine_kg(config.engine, root=REPO_ROOT)
        check_graph(manifest, kg)
    elif RETRIEVED in settings.modes and not any(record.trace for record in records):
        raise DatasetError("trace retrieval evaluation requires query traces in the selected split")

    model = None
    if chat is None:
        model = GGUFModel(config.inference, seed=config.seed, verbose=verbose)
        chat = model.chat
    with ExitStack() as stack:
        if model is not None:
            stack.callback(model.close)
        run_dir = create_run_dir(config)
        count = model.count_tokens if model is not None else estimate_tokens
        retrieve = None
        if kg is not None:
            store = stack.enter_context(
                open_store(config.engine, kg, config.retrieval, workdir=run_dir)
            )
            retriever = Retriever(store, config.retrieval, count_tokens=count)
            retrieve = Engine(retriever, chat, config.planning).retrieve
        trace_retrieve = None
        if RETRIEVED in settings.modes and settings.trace_retrieval:

            def trace_retrieve(record: Record) -> Retrieval:
                assert record.trace is not None
                store = memory_store(record.trace.graph, config.retrieval)
                retriever = Retriever(store, config.retrieval, count_tokens=count)
                return Engine(retriever, chat, config.planning).retrieve(record.question)

        plan = None
        if PLANNED in settings.modes:
            plan = trace_planner(
                chat,
                config.retrieval,
                config.planning,
                count,
                match_trace_format=settings.match_trace_format,
                legacy_max_rounds=settings.legacy_max_rounds,
            )

        from ragdoll.finetune.transcript import Transcript, progress

        transcript = None
        if settings.split != "test":
            path = run_dir / TRANSCRIPT_FILE
            title = f"{config.name}: {settings.split} answers step by step"
            transcript = stack.enter_context(
                Transcript(path, title, max_rounds=config.planning.max_rounds)
            )
            print(f"transcript: {path}")
        print(f"evaluating {len(records)} {settings.split} records x {len(settings.modes)} modes")
        with (run_dir / PREDICTIONS_FILE).open("w", encoding="utf-8") as out:

            def save(prediction: dict[str, Any]) -> None:
                out.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                print(progress(prediction), flush=True)

            metrics = evaluate_records(
                records,
                settings.modes,
                chat,
                retrieve=retrieve,
                trace_retrieve=trace_retrieve,
                plan=plan,
                on_prediction=save,
                on_transcript=None if transcript is None else transcript.add,
                strict_grounding=config.grounding.strict,
                code_score=code_scorer(settings),
            )
    write_json(
        run_dir / METRICS_FILE,
        {
            "dataset": {
                "dir": str(dataset_dir),
                "name": manifest.get("name"),
                "dataset_version": manifest.get("dataset_version"),
                "split": settings.split,
                "records": len(records),
                **({"sample": drawn} if drawn is not None else {}),
            },
            "device": None if model is None else model.placement.to_dict(),
            "modes": list(settings.modes),
            "trace_retrieval": settings.trace_retrieval,
            "match_trace_format": settings.match_trace_format,
            "legacy_max_rounds": settings.legacy_max_rounds,
            "grounding": {"strict": config.grounding.strict, "version": GROUNDING_VERSION},
            "graph": None if kg is None else kg_info(kg).to_dict(),
            "metrics": metrics,
            "intervals": intervals(metrics),
        },
    )
    print(format_table(metrics))
    print(f"95% intervals: {json.dumps(intervals(metrics))}")
    print(f"metrics: {run_dir / METRICS_FILE}")
    return run_dir


def format_table(metrics: dict[str, dict[str, dict[str, Any]]]) -> str:
    columns = (
        "n",
        "answer_correct",
        "grounded_correct",
        "refusal_correct",
        "refused",
        "refused_with_evidence",
        "citation_recall",
        "citation_precision",
        "invalid_citations",
        "step_order",
        "context_recall",
        "first_action_correct",
        "plan_valid",
        "query_errors",
        "repeated_queries",
        "extra_rounds",
        "found_expected",
        "parametric_leak",
    )
    if any(groups["all"].get("code_entry_point") is not None for groups in metrics.values()):
        columns += ("code_entry_point", "pitfall_free", "tests_passed", "code_correct")
    if "paired_exact" in metrics.get(WITH_CONTEXT, {}).get("all", {}):
        columns += ("paired_exact",)
    header = f"{'mode':<13}{'task':<14}" + "".join(f"{c[:12]:>13}" for c in columns)
    lines = [header]
    for mode, by_task in metrics.items():
        for task, cell in by_task.items():
            values = "".join(f"{'-' if cell.get(c) is None else cell[c]:>13}" for c in columns)
            lines.append(f"{mode:<13}{task:<14}{values}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.evaluate", description="Evaluate a model on a dataset."
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        run(load_run_config(args.config, args.overrides), verbose=args.verbose)
    except (
        ConfigError,
        DatasetError,
        RecordError,
        IngestError,
        GraphStoreError,
        ModelLoadError,
        BackendUnavailableError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
