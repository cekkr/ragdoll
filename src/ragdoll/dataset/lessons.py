"""Reviewed corrections and syntax-derived Python examples for retrieval and trace replay."""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite
from ragdoll.dataset.importers import ImportFailed
from ragdoll.graph_query import About, reference_ids
from ragdoll.knowledge import ID_RE, Entity, Fact, KnowledgeGraph, Source
from ragdoll.planning import LEGACY_PLANNING_FORMAT, PLANNING_FORMAT_VERSION
from ragdoll.records import Provenance, Record, Trace, TraceRound

GENERATOR = "ragdoll.dataset.lessons"
VERSION = "2"

# Only describe syntax we can identify without evaluating the snippet or resolving names.
_CONCEPTS = {
    ast.With: ("context management", "Use with to enter and exit a context manager."),
    ast.Try: (
        "exception handling",
        "Use try to protect a block with exception or cleanup clauses.",
    ),
    ast.For: ("iteration", "Use for to iterate over an iterable."),
    ast.ListComp: ("list comprehension", "Build a list from an expression for each selected item."),
    ast.DictComp: ("dictionary comprehension", "Build a mapping from key and value expressions."),
    ast.SetComp: ("set comprehension", "Collect distinct results in a set."),
    ast.GeneratorExp: ("generator expression", "Produce values lazily as the generator advances."),
    ast.Yield: ("generators", "Yield a value and suspend execution until resumed."),
    ast.Await: ("asynchronous calls", "Use await to wait for an awaitable result."),
    ast.Match: ("pattern matching", "Select a case by matching a value against patterns."),
    ast.Lambda: ("anonymous functions", "Define a function with a single expression."),
}


@dataclass(frozen=True)
class _Piece:
    category: str
    detail: str
    result: str
    symbol: str = ""


def _pieces(row: dict[str, Any]) -> list[_Piece]:
    """One correction and/or one independently searchable example per syntax category."""
    pieces = []
    if "mistake" in row:
        pieces.append(_Piece("correction", row["mistake"], row["fix"]))
    if "python" not in row:
        return pieces
    code = row["python"]
    tree = ast.parse(code)
    for definition in tree.body:
        if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        category = "class" if isinstance(definition, ast.ClassDef) else "function"
        example = ast.get_source_segment(code, definition)
        if not example or len(example) > 800 or definition.decorator_list:
            continue
        description = ast.get_docstring(definition) or ""
        summary = description.splitlines()[0].strip() if description else ""
        if not summary or len(summary) > 300 or not summary.isprintable():
            summary = f"Python {category} for {row['topic']}"
        pieces.append(_Piece(category, summary, example, definition.name))
    seen = set()
    for node in ast.walk(tree):
        if type(node) not in _CONCEPTS or type(node) in seen:
            continue
        category, rule = _CONCEPTS[type(node)]
        example = ast.get_source_segment(code, node)
        if example and len(example) <= 800:
            seen.add(type(node))
            pieces.append(_Piece(category, rule, example))
    if not any(piece.category != "correction" for piece in pieces):
        if len(code) > 800 or not tree.body:
            raise ValueError("no supported Python example within 800 characters")
        pieces.append(_Piece("example", "Python example for " + row["topic"], code))
    return pieces


def _check(row: Any) -> None:
    required = {"id", "source", "licence", "topic", "trigger", "reviewed", "split"}
    if (
        not isinstance(row, dict)
        or not required <= row.keys()
        or row.keys() - required - {"mistake", "fix", "python", "wrong_answer"}
    ):
        raise ValueError(f"expected {sorted(required)} and a mistake/fix pair or python")
    if row["reviewed"] is not True or row["split"] != "train":
        raise ValueError("only reviewed train lessons are allowed")
    if ("mistake" in row) != ("fix" in row) or not ("mistake" in row or "python" in row):
        raise ValueError("supply mistake and fix together or python")
    for key, value in row.items():
        if key == "reviewed":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"empty or invalid {key}")
        if key != "python" and (not value.isprintable() or len(value) > 500):
            raise ValueError(f"{key} must be a single line of at most 500 characters")
    if not ID_RE.fullmatch(row["id"]) or len(row["id"]) > 64:
        raise ValueError("invalid lesson id")
    if "wrong_answer" in row and (
        "fix" not in row or row["wrong_answer"].strip() == row["fix"].strip()
    ):
        raise ValueError("wrong_answer needs a distinct reviewed fix")
    if "fix" in row and row["mistake"].strip() == row["fix"].strip():
        raise ValueError("fix repeats the mistake")
    if len(row.get("python", "")) > 32000 or "```" in row.get("python", ""):
        raise ValueError("Python must be at most 32000 characters without code fences")


def _lookup(entity: Entity, expected: tuple[Fact, ...], note: str = "") -> TraceRound:
    reply = {"action": "query", "queries": [{"op": "about", "entity": entity.id}]}
    if note:
        reply["note"] = note
    return TraceRound(reply, tuple(f.id for f in expected))


def _record(
    row: dict[str, Any], source: Source, piece: _Piece, digest: str, guided: bool
) -> Record:
    group = "lesson-" + row["id"]
    eid = group + "." + piece.category.replace(" ", "-")
    correction = piece.category == "correction"
    kind = "correction" if correction else "concept"
    title = row["topic"] if correction else f"Python {piece.category} for {row['topic']}"
    if piece.symbol:
        title = f"Python {piece.category} {piece.symbol} for {row['topic']}"
        eid += "-" + hashlib.sha256(piece.symbol.encode()).hexdigest()[:16]
    entity = Entity(eid, kind, title, (source.id,))
    detail, result = piece.detail, piece.result
    values = [
        ("applies to", row["trigger"]),
        ("mistake" if correction else "rule", detail),
        (
            "fix" if correction else "example",
            result if correction else json.dumps(result, ensure_ascii=False),
        ),
    ]
    items = tuple(
        Fact(f"{eid}.{pred.split()[0]}", eid, pred, (source.id,), value=value)
        for pred, value in values
    )
    trigger, why, what = items
    entities = (entity,)
    rounds = []
    stop = {"action": "answer"}
    if guided:
        # Keep the second endpoint out of the initial context. The first lookup
        # establishes the diagnosis/rule and reveals where to get the remedy/example.
        target = Entity(
            eid + ".result", "lesson_result", f"{what.predicate} for {title}", (source.id,)
        )
        link = Fact(eid + ".link", eid, "documented in", (source.id,), object=target.id)
        what = replace(what, subject=target.id)
        entities += (target,)
        items = (trigger, why, link, what)
        rounds.append(
            _lookup(
                entity, (why, link), f"Check the {why.predicate} and locate the {what.predicate}."
            )
        )
        rounds.append(
            _lookup(
                target,
                (what,),
                f"The {why.predicate} is visible. Follow {cite(link.id)} for the {what.predicate}.",
            )
        )
        stop["note"] = f"The {why.predicate} and {what.predicate} are both available."
    else:
        rounds.append(_lookup(entity, (why, what)))
    graph = KnowledgeGraph(group, VERSION, (source,), entities, items)
    for step in rounds:
        ids, cut = reference_ids(graph, About(step.queries[0]["entity"], limit=3))
        if cut or not set(step.expect) <= set(ids):
            raise ValueError(f"incomplete lookup for {eid}")
    rounds.append(TraceRound(stop))
    if correction:
        question = f"{row['trigger']} How can I avoid this mistake with {title}?"
        answer = f"Avoid this mistake: {detail} {cite(why.id)}\nFix: {result} {cite(what.id)}"
    else:
        question = f"How can I use {title}? Show an example."
        answer = f"{detail} {cite(why.id)}\nExample {cite(what.id)}\n```python\n{result}\n```"
    return Record(
        id="ls." + eid,
        task_type="query_trace",
        split="train",
        group=group,
        question=question,
        answer=answer,
        answerable=True,
        context=ContextBundle.from_graph(graph, [items[0].id]),
        citations=(why.id, what.id),
        answer_keys=(result if correction else detail,),
        provenance=Provenance(
            GENERATOR,
            VERSION,
            source.title,
            source.licence,
            {
                "lesson": row["id"],
                "variant": kind,
                "sha256": digest,
                **(
                    {"wrong_answer": row["wrong_answer"]}
                    if correction and "wrong_answer" in row
                    else {}
                ),
            },
        ),
        trace=Trace(
            "chain",
            graph,
            tuple(rounds),
            PLANNING_FORMAT_VERSION if guided else LEGACY_PLANNING_FORMAT,
        ),
    )


def _evidence_views(record: Record) -> tuple[Record, Record]:
    """Teach both an immediate stop and a failed lookup without changing the serving KG."""
    trace = record.trace
    assert trace is not None
    graph = trace.graph
    why, what = record.citations
    missing = replace(graph, facts=tuple(f for f in graph.facts if f.id != what))
    first, lookup, stop = trace.rounds

    def provenance(view: str) -> Provenance:
        params = dict(record.provenance.params, readiness=view)
        params.pop("wrong_answer", None)
        return replace(record.provenance, params=params)

    ready = replace(
        record,
        id=record.id + ".ready",
        context=record.gold_context(),
        trace=replace(trace, pattern="evidence_ready", rounds=(stop,)),
        provenance=provenance("ready"),
    )
    # The query targets must be identical until the store reveals the absence.
    absent = replace(
        record,
        id=record.id + ".missing",
        answerable=False,
        answer=NOT_IN_CONTEXT,
        citations=(),
        answer_keys=(),
        provenance=provenance("missing"),
        trace=replace(
            trace,
            pattern="evidence_missing",
            graph=missing,
            rounds=(
                first,
                replace(lookup, expect=()),
                TraceRound(
                    {
                        "action": "answer",
                        "note": f"The linked lookup returned no {graph.node(what).predicate}. The {graph.node(why).predicate} alone is insufficient.",
                    }
                ),
            ),
        ),
    )
    return ready, absent


def build_lessons(
    path: Path, *, guided: bool, limit: int | None = None
) -> tuple[KnowledgeGraph, list[Record]]:
    sources, entities, facts, records = [], [], [], []
    seen = set()
    number = 0
    try:
        with path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                _check(row)
                group = "lesson-" + row["id"]
                if group in seen:
                    raise ValueError("duplicate lesson id")
                seen.add(group)
                source = Source("src-" + group, row["source"], row["licence"])
                sources.append(source)
                digest = hashlib.sha256(line.strip().encode()).hexdigest()
                for piece in _pieces(row):
                    record = _record(row, source, piece, digest, guided)
                    records.append(record)
                    if guided:
                        records.extend(_evidence_views(record))
                    assert record.trace is not None
                    entities.extend(record.trace.graph.entities)
                    facts.extend(record.trace.graph.facts)
                if len(seen) == limit:
                    break
        if not records:
            raise ValueError("no lessons")
        return KnowledgeGraph(
            "lessons", VERSION, tuple(sources), tuple(entities), tuple(facts)
        ), records
    except (OSError, ValueError, SyntaxError, RecursionError) as exc:
        raise ImportFailed(f"{path}:{number}: {exc}") from exc
