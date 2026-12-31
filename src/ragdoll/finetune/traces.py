"""Render a dataset as training conversations, replaying query traces through the engine.

    python -m ragdoll.finetune.traces CONFIG     # e.g. configs/toy-worlds-render.toml

A ``query_trace`` record stores the planning *replies*, not the prompts: what
the model sees in round 2 depends on what round 1's queries returned. This
module replays each trace through the engine's own code — the record's trace
graph in a :class:`~ragdoll.engine.store.MemoryGraphStore`, the
:class:`~ragdoll.engine.retrieval.Retriever` packing under ``[retrieval]
token_budget``, and :meth:`ragdoll.engine.planner.Planner.plan` with a scripted
model that gives the recorded replies — so every planning prompt is
byte-identical to the one the engine renders at inference, and the final
answer prompt holds exactly the context the planner reached.

Replay is also the full check of a trace (``ragdoll.dataset.validate`` checks
what it can without a store). A trace fails when:

* the planner runs a different number of rounds than the trace has (it stops
  after a round that adds nothing, or the trace is longer than ``max_rounds``);
* a round's queries are rejected or skipped (``errors`` in the round);
* a round does not return an id it ``expect``s;
* the first context does not fit the token budget;
* the answer cites an id the final context does not hold.

Repairs: a trace imported from elsewhere often asks for something an earlier
search already returned, so the planner stops early. :func:`repair_rounds`
drops query rounds whose expected ids are already in the context and cuts
rounds the planner never reaches, until the trace replays. Each repair is
written as an ``edit`` patch to ``repairs.jsonl`` (``ragdoll.dataset.curate``
format): review it and apply it with ``python -m ragdoll.dataset.curate``.
Traces it cannot repair (typically a query that does not find what it should)
get a ``drop`` patch in ``drops.jsonl``: apply it to get a dataset that
replays, or replace it with an ``edit`` that rewrites the query.

With ``[render] retry_searches``, a search that misses its paragraph is repaired
before it is dropped (:func:`retry_rounds`): the search stays, with nothing
expected of it, and a second round asks again with only the names of the
question. The trace then shows what to do when a step was not answered. The
patch id starts with ``retry.`` so ``[curate.expand] lineage`` can pick these.

Every record whose trace replays (and every record without a trace) becomes
one line of ``conversations-<split>.jsonl`` with its ``steps``: ``plan`` steps (planning prompt → canonical plan reply) and
one ``answer`` step (answer prompt → reference answer). Each step is one
supervised example. ``replay.json`` lists failures; exit status 0 when every
trace replays, 1 when some fail (files are still written), 2 on config or
dataset errors.

Token counts use the engine's estimate (no model is loaded); keep
``token_budget`` generous enough that packing never depends on the tokenizer.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import Completion
from ragdoll.config import (
    ConfigError,
    PlanningConfig,
    RetrievalConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.context import (
    PROMPT_FORMAT_VERSION,
    build_messages,
    extract_citations,
)
from ragdoll.dataset_files import DatasetError, load_manifest, locate_dataset
from ragdoll.engine.planner import Planner
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.retrieval import Retriever, estimate_tokens
from ragdoll.engine.text import terms
from ragdoll.engine.words import memory_store
from ragdoll.planning import LEGACY_PLANNING_FORMAT
from ragdoll.records import (
    PATCH_FORMAT_VERSION,
    Record,
    RecordError,
    TraceRound,
    iter_records,
    split_path,
)
from ragdoll.runs import create_run_dir, write_json

#: Layout of a conversations line.
CONVERSATION_VERSION = 1
REPLAY_FILE = "replay.json"
REPAIRS_FILE = "repairs.jsonl"
DROPS_FILE = "drops.jsonl"
REPAIR_AUTHOR = "ragdoll.finetune.traces"

_NAME_WORD = r"[A-Z0-9][\w.'’&-]*"
#: Runs of capitalised words and numbers, joined by the small words names contain.
_NAME_RUN_RE = re.compile(
    rf"{_NAME_WORD}(?:\s+(?:(?:of|the|and|de|la|von|van|for|in)\s+){{0,2}}{_NAME_WORD})*"
)
_OPENING_RE = re.compile(
    r"^(?:who|what|where|when|which|how|in|on|the|is|was|did|does)\b"
    r"(?:\s+(?:is|was|did|does|the|what|which)\b)*",
    re.IGNORECASE,
)


def conversations_file(split: str) -> str:
    return f"conversations-{split}.jsonl"


@dataclass
class Replay:
    """A record rendered as training steps, and what went wrong if it is a trace."""

    record: Record
    steps: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    rounds: list[dict[str, Any]] = field(default_factory=list)
    final_items: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.problems

    def conversation(self) -> dict[str, Any]:
        record = self.record
        return {
            "version": CONVERSATION_VERSION,
            "record": record.id,
            "split": record.split,
            "group": record.group,
            "task_type": record.task_type,
            "pattern": record.trace.pattern if record.trace is not None else None,
            "answerable": record.answerable,
            "steps": self.steps,
        }


def replay_record(
    record: Record,
    retrieval: RetrievalConfig,
    planning: PlanningConfig,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> Replay:
    """Training steps of ``record``; traces are replayed through the engine planner."""
    result = Replay(record)
    if record.trace is None:
        result.steps.append(
            {"kind": "answer", "messages": record.prompt_messages(), "target": record.answer}
        )
        return result

    trace = record.trace
    replies = [step.text() for step in trace.rounds]
    prompts: list[list[dict[str, str]]] = []

    def scripted(messages: list[dict[str, str]]) -> Completion:
        prompts.append(messages)
        index = len(prompts) - 1
        text = replies[index] if index < len(replies) else '{"action": "answer"}'
        prompt = messages[-1]["content"]
        return Completion(text, None, text, prompt, count_tokens(prompt), 0, "stop")

    store = memory_store(trace.graph, retrieval)
    retriever = Retriever(store, retrieval, count_tokens=count_tokens)
    planner = Planner(
        retriever,
        scripted,
        dataclasses.replace(
            planning,
            max_rounds=len(replies),
            guided=trace.planning_format != LEGACY_PLANNING_FORMAT,
            stop_on_path=False,  # Replay every supervised decision, even an immediate stop.
            recover_guided=False,  # Invalid lookups and lost citations must fail replay.
        ),
    )
    _bundle, skipped, _tokens = retriever.pack(list(record.context.items))
    if skipped:
        result.problems.append(f"first context does not fit the token budget: {list(skipped)}")
    retrieved = planner.plan(
        record.question, record.context.items, QueryRunner(store, QueryBudget())
    )
    result.rounds = list(retrieved.rounds)
    result.final_items = retrieved.bundle.items

    if len(prompts) != len(replies):
        result.problems.append(
            f"the planner ran {len(prompts)} round(s), the trace has {len(replies)}"
        )
    for number, (step, planned) in enumerate(zip(trace.rounds, retrieved.rounds, strict=False), 1):
        for error in planned["errors"]:
            result.problems.append(f"round {number}: {error}")
        if note := step.reply.get("note"):
            unseen = sorted(set(extract_citations(note)) - set(planned["visible_items"]))
            if unseen:
                result.problems.append(
                    f"round {number}: retrieval note cites unseen items {unseen}"
                )
        returned = {i for q in planned["queries"] for i in q["ids"]}
        missing = [i for i in step.expect if i not in returned]
        if missing:
            result.problems.append(f"round {number}: queries did not return {missing}")
    missing = sorted(set(record.citations) - retrieved.bundle.citable_ids())
    if missing:
        result.problems.append(f"the final context lacks cited ids {missing}")

    for number, (messages, reply) in enumerate(zip(prompts, replies, strict=False), 1):
        result.steps.append(
            {"kind": "plan", "round": number, "messages": messages, "target": reply}
        )
    result.steps.append(
        {
            "kind": "answer",
            "messages": build_messages(record.question, retrieved.bundle),
            "target": record.answer,
        }
    )
    return result


def repair_rounds(
    record: Record,
    retrieval: RetrievalConfig,
    planning: PlanningConfig,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> tuple[TraceRound, ...] | None:
    """Rounds that make ``record``'s trace replay, or None when that takes more than pruning.

    Repeatedly drops the first query round whose expected ids are already in
    the context when it would run, or else the rounds after the planner
    stopped, and replays again.
    """
    if record.trace is None:
        return None
    original = tuple(record.trace.rounds)
    rounds = list(original)
    for _attempt in range(len(original) + 1):
        if not rounds:
            return None
        try:
            trace = dataclasses.replace(record.trace, rounds=tuple(rounds))
            candidate = dataclasses.replace(record, trace=trace)
        except RecordError:
            return None
        replay = replay_record(candidate, retrieval, planning, count_tokens)
        if replay.ok:
            return tuple(rounds) if tuple(rounds) != original else None
        known = list(record.context.items)
        changed = False
        for index, (step, planned) in enumerate(zip(rounds, replay.rounds, strict=False)):
            if step.action == "query" and step.expect and all(e in known for e in step.expect):
                del rounds[index]
                changed = True
                break
            known += planned["new_items"]
        if not changed and len(replay.rounds) < len(rounds):
            rounds = rounds[: len(replay.rounds)]
            changed = True
        if not changed:
            return None
    return None


def shorter_searches(text: str) -> list[str]:
    """Other searches for a question ``text``, built only from its own words: its names
    together, each name alone (longest first), then the names with one other word.
    Nothing when it names nothing: a lone common word would find a paragraph by luck."""
    body = _OPENING_RE.sub("", text).strip(" ?")
    names = [m.group(0).rstrip(".") for m in _NAME_RUN_RE.finditer(body)]
    # A bare number ("1", "1860") finds a paragraph by luck; it only counts next to a name.
    names = [n for n in dict.fromkeys(names) if re.search(r"[A-Z]", n)]
    if not names:
        return []
    named = set(terms(" ".join(names)))
    others = [w for w in dict.fromkeys(terms(body)) if w not in named]
    candidates = [" ".join(names), *sorted(names, key=len, reverse=True)]
    candidates += [" ".join([*names, word]) for word in others]
    seen = {frozenset(terms(text))}
    result = []
    for candidate in candidates:
        key = frozenset(terms(candidate))
        if key and key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def retry_rounds(
    record: Record,
    retrieval: RetrievalConfig,
    planning: PlanningConfig,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> tuple[TraceRound, ...] | None:
    """Rounds that search again after a search that missed, or None when none replay.

    The missed search is kept (expecting nothing) while the rounds fit
    ``planning.max_rounds``; otherwise the better search replaces it. Rounds whose
    paragraph an earlier search already returned are dropped, as in
    :func:`repair_rounds`.
    """
    if record.trace is None:
        return None

    def replay(rounds: list[TraceRound]) -> Replay | None:
        try:
            trace = dataclasses.replace(record.trace, rounds=tuple(rounds))
            candidate = dataclasses.replace(record, trace=trace)
        except RecordError:
            return None
        return replay_record(candidate, retrieval, planning, count_tokens)

    limit = max(planning.max_rounds, len(record.trace.rounds))
    rounds = list(record.trace.rounds)
    retried = False
    for _attempt in range(2 * len(rounds)):
        current = replay(rounds)
        if current is None:
            return None
        if current.ok:
            return tuple(rounds) if retried else None
        known = set(record.context.items)
        failed = None
        for index, (step, planned) in enumerate(zip(rounds, current.rounds, strict=False)):
            if step.action != "query":
                continue
            if step.expect and set(step.expect) <= known:
                failed = (index, True)
                break
            if not set(step.expect) <= {i for q in planned["queries"] for i in q["ids"]}:
                failed = (index, False)
                break
            known.update(planned["new_items"])
        if failed is None:
            return None
        index, redundant = failed
        if redundant:
            del rounds[index]
            continue
        step = rounds[index]
        queries = step.reply["queries"]
        if len(queries) != 1 or queries[0].get("op") != "search":
            return None
        fixed = None
        for text in shorter_searches(queries[0]["text"]):
            again = TraceRound(
                {"action": "query", "queries": [{"op": "search", "text": text}]}, step.expect
            )
            missed = [TraceRound(step.reply, ())] if len(rounds) < limit else []
            for before in ([missed] if missed else []) + [[]]:
                trial = [*rounds[:index], *before, again, *rounds[index + 1 :]]
                played = replay(trial)
                at = index + len(before)
                if played is None or len(played.rounds) <= at:
                    continue
                returned = {i for q in played.rounds[at]["queries"] for i in q["ids"]}
                if set(step.expect) <= returned:
                    fixed = trial
                    break
            if fixed is not None:
                break
        if fixed is None:
            return None
        rounds, retried = fixed, True
    return None


def repair_patch(
    record: Record, rounds: tuple[TraceRound, ...], problems: list[str], kind: str = "repair"
) -> dict:
    """An ``edit`` patch setting ``rounds`` (``ragdoll.dataset.curate`` format); ``kind``
    (``repair`` or ``retry``) starts its id."""
    return {
        "format": PATCH_FORMAT_VERSION,
        "patch": f"{kind}.{record.id}",
        "op": "edit",
        "record": record.id,
        "author": REPAIR_AUTHOR,
        "reason": "replay: " + "; ".join(problems),
        "set": {"rounds": [{"reply": dict(r.reply), "expect": list(r.expect)} for r in rounds]},
    }


def drop_patch(record: Record, problems: list[str]) -> dict:
    """A ``drop`` patch for a trace that does not replay (``ragdoll.dataset.curate`` format)."""
    return {
        "format": PATCH_FORMAT_VERSION,
        "patch": f"drop.{record.id}",
        "op": "drop",
        "record": record.id,
        "author": REPAIR_AUTHOR,
        "reason": "replay (no automatic repair): " + "; ".join(problems),
    }


def render(config: RunConfig) -> tuple[Path, bool]:
    """Render the dataset ``[render]`` names; returns (run dir, every trace replayed)."""
    if config.render is None:
        raise ConfigError("rendering needs a [render] section")
    settings = config.render
    dataset_dir = locate_dataset(settings.dataset_dir, settings.dataset_run)
    manifest = load_manifest(dataset_dir)
    run_dir = create_run_dir(config)
    failures: list[dict[str, Any]] = []
    counts: dict[str, Counter[str]] = {}
    repairs = (run_dir / REPAIRS_FILE).open("w", encoding="utf-8")
    drops = (run_dir / DROPS_FILE).open("w", encoding="utf-8")
    for split in settings.splits:
        path = split_path(dataset_dir, split)
        split_counts = counts.setdefault(split, Counter())
        with (run_dir / conversations_file(split)).open("w", encoding="utf-8") as out:
            for index, record in enumerate(iter_records(path)):
                if settings.limit is not None and index >= settings.limit:
                    break
                replay = replay_record(record, config.retrieval, config.planning)
                kind = record.trace.pattern if record.trace is not None else record.task_type
                split_counts[kind] += 1
                if not replay.ok:
                    split_counts["failed"] += 1
                    failure = {"record": record.id, "split": split, "problems": replay.problems}
                    kind = "repair"
                    fixed = repair_rounds(record, config.retrieval, config.planning)
                    if fixed is None and settings.retry_searches:
                        kind = "retry"
                        fixed = retry_rounds(record, config.retrieval, config.planning)
                    if fixed is not None:
                        patch = repair_patch(record, fixed, replay.problems, kind)
                        repairs.write(json.dumps(patch, ensure_ascii=False, sort_keys=True) + "\n")
                        failure["repair"] = patch["patch"]
                        split_counts["repairable"] += 1
                        split_counts["retried"] += kind == "retry"
                    else:
                        patch = drop_patch(record, replay.problems)
                        drops.write(json.dumps(patch, ensure_ascii=False, sort_keys=True) + "\n")
                        failure["drop"] = patch["patch"]
                    failures.append(failure)
                    continue  # never train on a trace that does not replay
                split_counts["steps"] += len(replay.steps)
                out.write(json.dumps(replay.conversation(), ensure_ascii=False, sort_keys=True))
                out.write("\n")
    repairs.close()
    drops.close()
    report = {
        "ok": not failures,
        "dataset_dir": str(dataset_dir),
        "dataset_version": manifest.get("dataset_version"),
        "formats": {
            "conversation": CONVERSATION_VERSION,
            "context": manifest["formats"]["context"],
            "prompt": PROMPT_FORMAT_VERSION,
            "planning": manifest["formats"].get("planning", LEGACY_PLANNING_FORMAT),
        },
        "counts": {split: dict(sorted(c.items())) for split, c in counts.items()},
        "failures": failures,
    }
    write_json(run_dir / REPLAY_FILE, report)
    return run_dir, not failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.traces",
        description="Render a dataset as training conversations; replay its query traces.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_dir, ok = render(load_run_config(args.config, args.overrides))
    except (ConfigError, DatasetError, RecordError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = json.loads((run_dir / REPLAY_FILE).read_text())
    print(f"conversations written to {run_dir}")
    print(json.dumps(report["counts"], indent=2, sort_keys=True))
    if not ok:
        repairable = sum(1 for f in report["failures"] if "repair" in f)
        dropped = len(report["failures"]) - repairable
        print(
            f"REPLAY FAILED for {len(report['failures'])} record(s), left out of the "
            f"conversations: see {run_dir / REPLAY_FILE}; {repairable} repair patch(es) in "
            f"{run_dir / REPAIRS_FILE}, {dropped} drop patch(es) in {run_dir / DROPS_FILE}",
            file=sys.stderr,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
