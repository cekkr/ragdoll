"""Readable step-by-step samples of a model's planning and answers, for debugging.

``python -m ragdoll.finetune.samples CONFIG PREDICTIONS --out FILE.md [--count 50]
[--label TEXT]`` turns the ``planned`` predictions of an evaluation run into a
Markdown document. ``CONFIG`` is the evaluation's run configuration (dataset,
split, retrieval and planning settings); ``PREDICTIONS`` is its run directory or
``predictions.jsonl``.

Predictions hold the model's planning replies and its answer, not the prompts.
Each reply is therefore replayed through the engine planner on the record's trace
graph, which gives back every prompt, query result and context. A record whose
replay ends with another context than the prediction recorded is an error: the
document would show something the model never saw.

Samples are spread over sources and trace patterns, and wrong answers are taken
before right ones, alternating. The share of wrong samples is therefore higher
than the model's error rate; the document says so. Test splits are refused:
reading their failures would tune on them.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import Completion
from ragdoll.config import ConfigError, RunConfig, add_override_argument, load_run_config
from ragdoll.context import ContextBundle, build_messages, serialize_context
from ragdoll.dataset_files import DatasetError, load_dataset, resolve_dataset
from ragdoll.engine.retrieval import Retrieval
from ragdoll.finetune.confidence import ConfidenceError, outcome, read_predictions
from ragdoll.finetune.evaluate import trace_planner
from ragdoll.finetune.metrics import PLANNED
from ragdoll.finetune.validation import stratum
from ragdoll.planning import (
    LEGACY_PLANNING_FORMAT,
    PlanError,
    format_plan,
    format_query,
    parse_plan,
)
from ragdoll.records import Record

FENCE = "~~~~"


class SampleError(ValueError):
    """The samples cannot be written."""


@dataclass(frozen=True)
class Sample:
    record: Record
    prediction: Mapping[str, Any]
    retrieval: Retrieval
    #: The planning prompt of each round, then the answer prompt (empty: not kept).
    prompts: tuple[list[dict[str, str]], ...]

    @property
    def wrong(self) -> bool:
        return outcome(dict(self.prediction)) is False


def replay(record: Record, prediction: Mapping[str, Any], config: RunConfig) -> Sample:
    """Run the recorded replies through the planner again; see the module docstring."""
    replies = iter(prediction["plan_replies"])
    prompts: list[list[dict[str, str]]] = []

    def scripted(messages: list[dict[str, str]]) -> Completion:
        prompts.append(messages)
        text = next(replies, None)
        if text is None:
            raise SampleError(f"{record.id}: the replay needs more planning replies")
        return Completion(text, None, text, "", 0, 0, "stop")

    retrieval = trace_planner(
        scripted,
        config.retrieval,
        config.planning,
        match_trace_format=bool(config.eval and config.eval.match_trace_format),
        legacy_max_rounds=config.eval.legacy_max_rounds if config.eval else None,
    )(record)
    if list(retrieval.bundle.items) != prediction["context_items"] or next(replies, None):
        raise SampleError(
            f"{record.id}: the replay differs from the prediction; use the evaluation's "
            "dataset, retrieval and planning settings"
        )
    prompts.append(build_messages(record.question, retrieval.bundle))
    return Sample(record, prediction, retrieval, tuple(prompts))


def select(
    records: Mapping[str, Record], predictions: Sequence[Mapping[str, Any]], count: int
) -> list[Mapping[str, Any]]:
    """``count`` predictions, one stratum after the other, wrong and right alternating."""
    groups: dict[str, dict[bool, list[Mapping[str, Any]]]] = defaultdict(
        lambda: {True: [], False: []}
    )
    for row in sorted(
        predictions, key=lambda r: hashlib.sha256(f"sample:{r['record_id']}".encode()).digest()
    ):
        groups[stratum(records[row["record_id"]])][outcome(dict(row)) is False].append(row)
    queues = [
        [row for pair in zip_longest(groups[g][True], groups[g][False]) for row in pair if row]
        for g in sorted(groups)
    ]
    chosen = [row for turn in zip_longest(*queues) for row in turn if row][:count]
    if len(chosen) < count:
        raise SampleError(f"only {len(chosen)} planned predictions, {count} samples wanted")
    return sorted(chosen, key=lambda r: (stratum(records[r["record_id"]]), r["record_id"]))


def block(text: str, language: str = "text") -> list[str]:
    return [f"{FENCE}{language}", text, FENCE, ""]


def reasoning_lines(reply: str) -> list[str]:
    """The note a guided planning reply gives before its queries, if it has one."""
    try:
        note = parse_plan(reply).note
    except PlanError:
        return []
    return [f"**Reasoning:** {note}", ""] if note else []


def _canonical(reply: str) -> str:
    try:
        return format_plan(parse_plan(reply))
    except PlanError:
        return reply


def stop_reason(sample: Sample, max_rounds: int) -> str:
    """Why planning ended, in words."""
    if sample.retrieval.ready_path:
        path = " → ".join(f"`{item}`" for item in sample.retrieval.ready_path)
        return f"the visible facts completed the path {path}"
    if not sample.retrieval.rounds:
        return "planning was disabled"
    last = sample.retrieval.rounds[-1]
    if last["plan"] is None:
        return "the reply was not a valid plan"
    if last["plan"]["action"] == "answer":
        return "the model chose to answer"
    if not (last["new_items"] or last["new_entities"]):
        return "the last round found nothing new, so the planner stopped without asking again"
    return f"the limit of {max_rounds} rounds was reached"


def reading(sample: Sample) -> str:
    """What the scores and the final context say about the outcome."""
    record, score = sample.record, sample.prediction["score"]
    missing = [c for c in record.citations if c not in sample.retrieval.bundle.citable_ids()]
    absent = ", ".join(f"`{c}`" for c in missing)
    lost = set(missing).intersection(sample.prediction.get("discarded_items", ()))
    if lost:
        outcome = "Wrong" if sample.wrong else "Right"
        return f"**{outcome}.** The planner discarded reference evidence {', '.join(sorted(lost))}."
    if not record.answerable:
        if sample.wrong:
            return "**Wrong.** The graph lacks the answer, but the model did not refuse."
        return "**Right.** The graph lacks the answer and the model refused."
    if not sample.wrong:
        note = f" It never retrieved {absent}, which the reference cites." if missing else ""
        return f"**Right.**{note}"
    kind = "The model refused" if score["refused"] else "The answer lacks the expected value"
    if missing:
        return f"**Wrong: evidence not found.** {kind}; {absent} never reached the context."
    return f"**Wrong: evidence was in the context.** {kind}."


def render_sample(number: int, sample: Sample, max_rounds: int) -> list[str]:
    record, prediction = sample.record, sample.prediction
    assert record.trace is not None and record.context is not None
    graph = record.trace.graph
    lines = [
        f'<a id="s{number}"></a>',
        "",
        f"## {number}. {stratum(record).removeprefix('ragdoll.dataset.')} — `{record.id}`",
        "",
        reading(sample),
        "",
        f"**Question:** {record.question}",
        "",
        "**Context before planning:**",
        "",
        *block(serialize_context(record.context)),
    ]
    entities = [f"`{e.id}` {e.name} ({e.type})" for e in record.context.graph.entities]
    lines += [f"Entities it can query: {'; '.join(entities) or 'none'}.", ""]
    for index, step in enumerate(sample.retrieval.rounds):
        expected = record.trace.rounds[index].text() if index < len(record.trace.rounds) else None
        lines += [f"**Round {index + 1}, model reply:**", ""]
        if step.get("reasoning"):
            lines += ["Thinking:", "", *block(step["reasoning"])]
        lines += [*reasoning_lines(step["reply"]), *block(step["reply"], "json")]
        if expected is None:
            lines += ["The reference trace has no such round.", ""]
        elif _canonical(step["reply"]) != expected:
            lines += ["The reference trace replies here:", "", *block(expected, "json")]
        for query in step["queries"]:
            ids = ", ".join(f"`{i}`" for i in query["ids"]) or "nothing"
            more = " (cut at the limit)" if query.get("truncated") else ""
            lines.append(f"- `{format_query(query['query'])}` → {ids}{more}")
        lines += [f"- Error: {error}" for error in step["errors"]]
        for fallback in step["fallback"]:
            mode = "recover_guided" if fallback["op"] == "search" else "direction_fallback"
            lines.append(f"- Added by `{mode}` → `{format_query(fallback)}`")
        if step["discarded"]:
            removed = ", ".join(f"`{i}`" for i in step["discarded"])
            lines.append(f"- Discarded from context: {removed}")
        if step.get("protected"):
            kept = ", ".join(f"`{i}`" for i in step["protected"])
            lines.append(f"- Kept on the path despite a requested discard of {kept}")
        if step["new_entities"]:
            found = ", ".join(f"`{e}`" for e in step["new_entities"])
            lines.append(f"- New entities: {found}")
        if step["queries"] or step["errors"] or step["new_entities"] or step["discarded"]:
            lines.append("")
        if step["new_items"]:
            added = serialize_context(ContextBundle.from_graph(graph, step["new_items"]))
            lines += ["Added to the context:", "", *block(added)]
    left_out = record.trace.rounds[len(sample.retrieval.rounds) :]
    if left_out:
        lines += [
            "**Rounds of the reference trace the model never reached:**",
            "",
            *block("\n".join(r.text() for r in left_out), "json"),
        ]
    lines += [
        (
            f"Planning ended because {stop_reason(sample, max_rounds)}. The final context has "
            f"{len(sample.retrieval.bundle.items)} items."
        ),
        "",
        *_answer_lines(record, prediction),
    ]
    return [*lines, *_articles(sample.retrieval.bundle)]


def _answer_lines(record: Record, prediction: Mapping[str, Any]) -> list[str]:
    lines = []
    if prediction.get("reasoning"):
        lines += ["**Model thinking:**", "", *block(prediction["reasoning"])]
    lines += ["**Model answer:**", "", *block(prediction["answer"])]
    if "original_answer" in prediction:
        problems = "; ".join(prediction["grounding"]["problems"])
        lines += [
            f"Strict grounding replaced the model's own answer ({problems}):",
            "",
            *block(prediction["original_answer"]),
        ]
    return [
        *lines,
        "**Reference answer:**",
        "",
        *block(record.answer),
        (
            f"Checks: {_checks(prediction['score'])}. Source: {record.provenance.source}, "
            f"{record.provenance.licence}."
        ),
        "",
    ]


def render_prediction(
    number: int,
    record: Record,
    prediction: Mapping[str, Any],
    retrieval: Retrieval | None,
    context: ContextBundle | None,
    *,
    max_rounds: int,
) -> list[str]:
    """One prediction of any mode as it was made; ``context`` is what the answer prompt showed."""
    if prediction["mode"] == PLANNED and retrieval is not None:
        return render_sample(number, Sample(record, prediction, retrieval, ()), max_rounds)
    verdict = {True: "**Right.**", False: "**Wrong.**", None: "Not scored."}
    lines = [
        f"## {number}. {prediction['mode']} — `{record.id}`",
        "",
        verdict[outcome(dict(prediction))],
        "",
        f"**Question:** {record.question}",
        "",
    ]
    if context is not None:
        lines += ["**Context:**", "", *block(serialize_context(context))]
    lines += _answer_lines(record, prediction)
    return [*lines, *(_articles(context) if context is not None else [])]


def _articles(bundle: ContextBundle) -> list[str]:
    """Credit for quoted excerpts: the title and address of each chunk's source."""
    sources = {s.id: s for s in bundle.graph.sources}
    used = dict.fromkeys(chunk.source for chunk in bundle.graph.chunks)
    links = [f"[{sources[i].title}](<{sources[i].uri}>)" for i in used if sources[i].uri]
    return [f"Excerpts from: {', '.join(links)}.", ""] if links else []


def _checks(score: Mapping[str, Any]) -> str:
    names = (
        "answer_correct",
        "refusal_correct",
        "citation_precision",
        "citation_recall",
        "context_recall",
        "first_action_correct",
        "query_errors",
        "extra_rounds",
    )
    return ", ".join(f"`{n}` {_value(score[n])}" for n in names if score.get(n) is not None)


def _value(value: Any) -> str:
    return ("yes" if value else "no") if isinstance(value, bool) else f"{value:g}"


def render(
    samples: Sequence[Sample],
    *,
    max_rounds: int,
    facts: Sequence[str],
    legacy_max_rounds: int | None = None,
) -> str:
    """The whole document; ``facts`` are lines about the model, data and selection."""
    first = samples[0]
    lines = ["# Current reasoning samples", "", *[f"- {fact}" for fact in facts], ""]
    lines += [
        "## Overview",
        "",
        "| # | Source and pattern | Question | Rounds | Outcome |",
        "| --- " * 5 + "|",
    ]
    for number, sample in enumerate(samples, 1):
        verdict = reading(sample).split("**")[1].rstrip(".")
        name = stratum(sample.record).removeprefix("ragdoll.dataset.")
        question = sample.record.question.replace("|", "\\|")
        lines.append(
            f"| [{number}](#s{number}) | {name} | {question} | {len(sample.retrieval.rounds)} "
            f"| {verdict} |"
        )
    lines += [
        "",
        "## The exact prompts",
        "",
        (
            "For sample 1, the first planning prompt appears if the model was asked to plan. "
            "The answer prompt follows. The model's chat template wraps these messages."
        ),
        "",
    ]
    prompts = [("Answer prompt", first.prompts[-1])]
    if first.retrieval.rounds:
        prompts.insert(0, ("Planning prompt, round 1", first.prompts[0]))
    for title, messages in prompts:
        for message in messages:
            lines += [f"**{title}, {message['role']} message:**", "", *block(message["content"])]
    for number, sample in enumerate(samples, 1):
        legacy = sample.record.trace.planning_format == LEGACY_PLANNING_FORMAT
        limit = legacy_max_rounds if legacy and legacy_max_rounds is not None else max_rounds
        lines += render_sample(number, sample, limit)
    return "\n".join(lines).rstrip() + "\n"


def build(config: RunConfig, predictions: Path, count: int, label: str) -> str:
    if config.eval is None:
        raise ConfigError('samples need the evaluation config (kind = "eval" with [eval])')
    if config.eval.split == "test":
        raise ConfigError("samples of the test split are refused: reading them would tune on it")
    if count <= 0:
        raise SampleError("count must be positive")
    manifest, loaded = load_dataset(resolve_dataset(config.eval), config.eval.split)
    records = {r.id: r for r in loaded if r.trace is not None}
    rows = [r for r in read_predictions(predictions) if r["mode"] == PLANNED]
    unknown = [r["record_id"] for r in rows if r["record_id"] not in records]
    if unknown:
        raise SampleError(f"not traces of the {config.eval.split} split: {unknown[:3]}")
    samples = [replay(records[r["record_id"]], r, config) for r in select(records, rows, count)]
    wrong = sum(s.wrong for s in samples)
    all_wrong = sum(outcome(r) is False for r in rows)
    planning = config.planning
    facts = [
        f"**Model:** {label or 'not stated'}",
        (
            f"**Data:** {config.eval.split} split of `{manifest.get('name')}` "
            f"(`{manifest.get('dataset_version')}`), mode `{PLANNED}`"
        ),
        (
            f"**Settings:** up to {planning.max_rounds} planning rounds, {planning.query_limit} "
            f"results a query, `direction_fallback` {'on' if planning.direction_fallback else 'off'}, "
            f"`guided` {'on' if planning.guided else 'off'}, "
            f"`stop_on_path` {'on' if planning.stop_on_path else 'off'}, "
            f"`recover_guided` {'on' if planning.recover_guided else 'off'}, "
            f"{config.retrieval.token_budget} context tokens"
        ),
        (
            f"**Selection:** {len(samples)} of {len(rows)} scored traces, spread over sources and "
            f"patterns, wrong answers first. {wrong} of the {len(samples)} samples are wrong, "
            f"against {all_wrong} of all {len(rows)}, so do not read a score from this file"
        ),
        "**Licences:** each sample names its source and licence; excerpts are Wikipedia text",
    ]
    if config.eval.match_trace_format:
        facts.append(
            "Each trace uses its own planning format. Legacy traces allow up to "
            f"{config.eval.legacy_max_rounds or planning.max_rounds} rounds."
        )
    return render(
        samples,
        max_rounds=planning.max_rounds,
        facts=facts,
        legacy_max_rounds=config.eval.legacy_max_rounds,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.samples",
        description="Write step-by-step planning samples of an evaluation run as Markdown.",
    )
    parser.add_argument("config", type=Path, help="run config of the evaluation")
    parser.add_argument("predictions", type=Path, help="evaluation run or predictions.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--label", default="", help="the model, as the document should name it")
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        text = build(config, args.predictions, args.count, args.label)
        args.out.write_text(text, encoding="utf-8")
    except (ConfigError, DatasetError, ConfidenceError, SampleError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{args.count} samples: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
