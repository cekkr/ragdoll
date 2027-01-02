"""Dataset record schema and JSONL storage (shared contract).

``ragdoll.dataset`` writes records with this module and ``ragdoll.finetune``
reads them with it; neither imports the other. A dataset is a directory of
JSON Lines files, one per split (``train.jsonl``, ``validation.jsonl``,
``test.jsonl``), plus ``manifest.json`` (see ragdoll.dataset.manifest).

Each record is one supervised example: a question, the retrieved context it
comes with (a :class:`ragdoll.context.ContextBundle`, stored as a subgraph so
the prompt is rendered by the shared serializer at training *and* inference
time), the reference answer, and what a grader needs (citations, answer keys,
procedure steps), plus provenance.

``query_trace`` records also carry a :class:`Trace`: the graph the model may
query, and the planning replies it should give round by round (canonical text
by :func:`ragdoll.planning.format_plan`), each with the ids that round must
surface. The record's ``context`` is then the context *before* the first
planning round; the planning prompts after it depend on what the queries
return and are rendered by replaying the replies through the engine's planner
(``ragdoll.finetune.traces``), so they stay byte-identical to inference.

Schema version :data:`RECORD_SCHEMA_VERSION` = 2 (adds ``trace``, the
``conflicting`` and ``query_trace`` task types and provenance ``lineage``);
version 1 records are still read (:data:`READABLE_SCHEMA_VERSIONS`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, ContextError, build_messages
from ragdoll.graph_query import QueryError, parse_query
from ragdoll.knowledge import (
    ID_RE,
    Chunk,
    Fact,
    KnowledgeGraph,
    KnowledgeGraphError,
    Procedure,
)
from ragdoll.planning import (
    LEGACY_PLANNING_FORMAT,
    PLAN_OPS,
    READABLE_PLANNING_FORMATS,
    PlanError,
    format_plan,
    parse_plan,
)

#: Version of the record layout. Bump it on incompatible changes.
RECORD_SCHEMA_VERSION = 2

#: Record layouts this code reads (version 1 has no trace and no lineage).
READABLE_SCHEMA_VERSIONS = (1, 2)

#: Task types (see ROADMAP.md phase 1).
#:   fact_qa      one fact answers the question
#:   multi_hop    two or more linked facts are needed
#:   procedure    give the steps of a procedure in order
#:   unanswerable the context does not contain the answer; the model must say so
#:                (the fact is withheld from the record's context but is in the graph)
#:   not_in_graph the graph itself lacks the answer, so no retrieval can find it;
#:                the model must say so (the only refusals retrieval modes score)
#:   conflicting  the context holds contradicting facts; the answer reports both
#:   query_trace  the model plans graph queries round by round, then answers
TASK_TYPES = (
    "fact_qa",
    "multi_hop",
    "procedure",
    "unanswerable",
    "not_in_graph",
    "conflicting",
    "query_trace",
)

#: Task types whose answer is the bare refusal :data:`~ragdoll.context.NOT_IN_CONTEXT`.
REFUSAL_TASK_TYPES = ("unanswerable", "not_in_graph")
#: ``provenance.params`` key of a written question's kind (``ragdoll.dataset.questions``).
QUESTION_KIND = "question_kind"

#: What a query trace teaches (``Trace.pattern``):
#:   known       the first context already answers: reply "answer" at once
#:   chain       follow a chain of entities, one ``about`` per hop
#:   compare     look up several entities in one round, then compare
#:   missing     the chain breaks: the graph lacks a fact; say what is missing
#:   conflict    the graph holds contradicting facts; report both
#:   inverse     ask for the facts that point to an entity (``about`` with
#:               ``relation: object``)
#:   lookup      the question names an entity the context does not list: ``search``
#:               its name first
#:   procedure   ``about`` an entity to find its procedure, then give the steps
#:               that apply to the condition the question states
#:   decomposed  search with sub-questions, each built from the previous answer
#:   evidence_ready/query/missing  matched questions with complete evidence, a first
#:               context that needs queries, or a graph that lacks the final fact
#:   profile     two attributes of one entity, of which the graph may record only one:
#:               give the recorded one and say which is missing
#:   counterfactual  a chain over real entities whose answer fact holds another real
#:               value than the world's: the answer must follow the graph, not memory
#:   code        a programming task (``ragdoll.dataset.opcsft``): look up the function's
#:               signature and example calls, and the known mistakes (pitfalls) the
#:               task risks, then answer with code that follows them
TRACE_PATTERNS = (
    "known",
    "chain",
    "compare",
    "missing",
    "conflict",
    "inverse",
    "lookup",
    "procedure",
    "decomposed",
    "evidence_ready",
    "evidence_query",
    "evidence_missing",
    "profile",
    "counterfactual",
    "code",
)

SPLITS = ("train", "validation", "test")

#: Version of the patch-file format (``ragdoll.dataset.curate`` reads it; replay
#: in ``ragdoll.finetune.traces`` writes repair patches in it).
PATCH_FORMAT_VERSION = 1

#: Manifest file inside a dataset directory (written by ragdoll.dataset.manifest).
MANIFEST_FILE = "manifest.json"

_RECORD_KEYS = {
    "schema_version", "id", "task_type", "split", "group", "question", "answer", "answerable",
    "citations", "answer_keys", "steps", "context", "provenance", "trace",
}  # fmt: skip
_PROVENANCE_KEYS = {
    "generator", "generator_version", "source", "licence", "params", "teacher_model",
    "prompt_version", "lineage",
}  # fmt: skip
_TRACE_KEYS = {"pattern", "planning_format", "graph", "rounds"}
_ROUND_KEYS = {"reply", "expect"}


class RecordError(ValueError):
    """A record violates the schema."""


@dataclass(frozen=True)
class Provenance:
    """Where a record comes from (AGENTS.md: provenance and reproducibility)."""

    #: Producing code, e.g. ``ragdoll.dataset.synthetic``.
    generator: str
    generator_version: str
    #: Input it was derived from, e.g. ``kg:toy-brennmoor@1#256a368ababd``.
    source: str
    #: Licence of the content (of the source; the most restrictive one if several).
    licence: str
    #: Generation parameters (JSON values only).
    params: Mapping[str, Any] = field(default_factory=dict)
    #: Teacher LLM id when one wrote or graded the record.
    teacher_model: str | None = None
    #: Version of the teacher prompt.
    prompt_version: str | None = None
    #: Changes applied after generation, oldest first (``ragdoll.dataset.curate``):
    #: objects with at least ``op``, ``patch`` and ``author``.
    lineage: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for name in ("generator", "generator_version", "source", "licence"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise RecordError(f"provenance.{name} must be a non-empty string")
        try:
            json.dumps(self.params)
            json.dumps(list(self.lineage))
        except TypeError as exc:
            raise RecordError(f"provenance params and lineage must be JSON values: {exc}") from exc
        for entry in self.lineage:
            if not isinstance(entry, Mapping) or not all(
                isinstance(entry.get(k), str) and entry.get(k) for k in ("op", "patch", "author")
            ):
                raise RecordError("provenance.lineage entries need string op, patch and author")

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator": self.generator,
            "generator_version": self.generator_version,
            "source": self.source,
            "licence": self.licence,
            "params": dict(self.params),
            "teacher_model": self.teacher_model,
            "prompt_version": self.prompt_version,
            "lineage": [dict(e) for e in self.lineage],
        }


@dataclass(frozen=True)
class TraceRound:
    """One planning step: the reply the model should give and what it must surface.

    ``reply`` is a plan object (``{"action": "answer"}`` or ``{"action":
    "query", "queries": [...]}``); its training text is ``format_plan(reply)``.
    ``expect`` lists ids (items or entities) the round's queries must return.
    """

    reply: Mapping[str, Any]
    expect: tuple[str, ...] = ()

    @property
    def action(self) -> str:
        return str(self.reply.get("action"))

    @property
    def queries(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.reply.get("queries", ()))

    def text(self) -> str:
        return format_plan(self.reply)


@dataclass(frozen=True)
class Trace:
    """A query trace: the graph the queries run on and the planning rounds.

    ``graph`` must hold everything the queries can return (for ``about``
    queries: every item about the entities asked about), so replaying the
    trace on it gives the same results as on the full graph.
    """

    pattern: str
    graph: KnowledgeGraph
    rounds: tuple[TraceRound, ...]
    planning_format: int = LEGACY_PLANNING_FORMAT

    def __post_init__(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise RecordError(f"trace: {message}")

        check(self.pattern in TRACE_PATTERNS, f"pattern must be one of {TRACE_PATTERNS}")
        check(
            type(self.planning_format) is int and self.planning_format in READABLE_PLANNING_FORMATS,
            "unsupported planning_format",
        )
        check(bool(self.rounds), "needs at least one round")
        for number, step in enumerate(self.rounds, 1):
            try:
                plan = parse_plan(
                    format_plan(step.reply), guided=self.planning_format != LEGACY_PLANNING_FORMAT
                )
            except (PlanError, TypeError, AttributeError) as exc:
                raise RecordError(f"trace: round {number}: invalid reply: {exc}") from exc
            check(
                dict(plan.to_dict()) == _plain(step.reply),
                f"round {number}: reply has unknown keys",
            )
            check(
                plan.action == "query" or number == len(self.rounds),
                f"round {number}: only the last round may answer",
            )
            for query in plan.queries:
                check(query.get("op") in PLAN_OPS, f"round {number}: op must be in {PLAN_OPS}")
                try:
                    parse_query(query)
                except QueryError as exc:
                    raise RecordError(f"trace: round {number}: {exc}") from exc
            missing = [i for i in step.expect if i not in self.graph]
            check(not missing, f"round {number}: expected ids not in the graph: {missing}")

    def item_ids(self) -> frozenset[str]:
        """Ids an answer may cite: items of the graph and procedure steps."""
        ids: set[str] = set()
        for node in (*self.graph.facts, *self.graph.procedures, *self.graph.chunks):
            ids.add(node.id)
        for proc in self.graph.procedures:
            ids.update(step.id for step in proc.steps)
        return frozenset(ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern,
            "planning_format": self.planning_format,
            "graph": self.graph.to_dict(),
            "rounds": [{"reply": _plain(r.reply), "expect": list(r.expect)} for r in self.rounds],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trace:
        if not isinstance(data, Mapping) or set(data) - _TRACE_KEYS:
            raise RecordError("trace must be an object with known keys only")
        rounds = data.get("rounds")
        if not isinstance(rounds, list) or not all(
            isinstance(r, Mapping) and not set(r) - _ROUND_KEYS for r in rounds
        ):
            raise RecordError("trace.rounds must be objects with keys reply, expect")
        return cls(
            pattern=data.get("pattern"),
            planning_format=data.get("planning_format", LEGACY_PLANNING_FORMAT),
            graph=KnowledgeGraph.from_dict(data["graph"]),
            rounds=tuple(
                TraceRound(reply=r["reply"], expect=tuple(r.get("expect", ()))) for r in rounds
            ),
        )


def _plain(value: Any) -> Any:
    """JSON round-trip copy (mappings and tuples to dicts and lists)."""
    return json.loads(json.dumps(value))


@dataclass(frozen=True)
class Record:
    id: str
    task_type: str
    split: str
    #: Leakage group: records sharing a group always land in the same split.
    group: str
    question: str
    #: Reference answer (the training target), citing ids as ``[id]``.
    answer: str
    answerable: bool
    #: Context the model sees with the question; ``None`` only for closed-book records.
    context: ContextBundle | None
    provenance: Provenance
    #: Ids a correct answer must cite.
    citations: tuple[str, ...] = ()
    #: Strings a correct answer must contain (case-insensitive), e.g. ``("42 kPa",)``.
    answer_keys: tuple[str, ...] = ()
    #: Procedure tasks and procedure traces: step ids in the order a correct
    #: answer gives them (every step, or one run through the branches).
    steps: tuple[str, ...] = ()
    #: ``query_trace`` records only: the planning rounds and the graph they query.
    trace: Trace | None = None
    schema_version: int = RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise RecordError(f"record {self.id!r}: {message}")

        check(self.schema_version == RECORD_SCHEMA_VERSION, "unsupported schema_version")
        check(isinstance(self.id, str) and bool(ID_RE.fullmatch(self.id)), "invalid id")
        check(self.task_type in TASK_TYPES, f"task_type must be one of {TASK_TYPES}")
        check(self.split in SPLITS, f"split must be one of {SPLITS}")
        for name in ("group", "question", "answer"):
            value = getattr(self, name)
            check(isinstance(value, str) and bool(value.strip()), f"{name} must be non-empty")
        check(
            (self.task_type == "query_trace") == (self.trace is not None),
            "a trace is required for query_trace records and allowed for no other",
        )
        if self.task_type in REFUSAL_TASK_TYPES:
            kind = self.task_type
            check(not self.answerable, f"{kind} records are not answerable")
            check(not self.citations and not self.steps, f"{kind} records cite nothing")
            check(self.answer == NOT_IN_CONTEXT, f"{kind} answer must be {NOT_IN_CONTEXT!r}")
        elif self.task_type == "query_trace" and not self.answerable:
            # A trace that ends without the answer says so, then may say what it
            # found (citing it) and what is missing.
            check(
                self.answer.startswith(NOT_IN_CONTEXT),
                f"an unanswerable trace answer must start with {NOT_IN_CONTEXT!r}",
            )
            check(not self.answer_keys and not self.steps, "unanswerable traces have no keys")
        else:
            check(self.answerable, f"{self.task_type} records are answerable")
            check(bool(self.citations), "answerable records need citations")
        if self.task_type == "conflicting":
            check(len(self.citations) >= 2, "conflicting records cite both sides")
        check(self.task_type != "procedure" or bool(self.steps), "procedure records need steps")
        check(
            not self.steps or self.task_type in ("procedure", "query_trace"),
            "steps only for procedure records and traces",
        )
        if self.trace is not None:
            check(self.context is not None, "query_trace records need their first context")
            outside = [i for i in self.context.items if i not in self.trace.graph]
            check(not outside, f"context items not in the trace graph: {outside}")
            missing = set(self.citations) - self.trace.item_ids()
            check(not missing, f"citations not in the trace graph: {sorted(missing)}")
        elif self.context is not None:
            missing = set(self.citations) - self.context.citable_ids()
            check(not missing, f"citations not in context: {sorted(missing)}")

    def report_group(self) -> str:
        """The group results are reported under: a written question's kind, else the task type."""
        kind = self.provenance.params.get(QUESTION_KIND)
        return kind if isinstance(kind, str) else self.task_type

    def gold_context(self) -> ContextBundle | None:
        """The context the answer is based on.

        The record's context, or for a trace the first context plus every
        expected item, in round order (the context a perfect planner reaches).
        """
        if self.trace is None or self.context is None:
            return self.context
        items = list(self.context.items)
        discarded: set[str] = set()
        for step in self.trace.rounds:
            discarded.update(step.reply.get("discard", ()))
            for node_id in step.expect:
                node = self.trace.graph.node(node_id)
                if isinstance(node, (Fact, Procedure, Chunk)) and node_id not in items:
                    items.append(node_id)
        return ContextBundle.from_graph(self.trace.graph, [i for i in items if i not in discarded])

    def prompt_messages(self, *, with_context: bool = True) -> list[dict[str, str]]:
        """Messages up to the question (shared prompt builder)."""
        return build_messages(self.question, self.gold_context() if with_context else None)

    def training_messages(self) -> list[dict[str, str]]:
        """Prompt messages plus the reference answer as the assistant turn."""
        return [*self.prompt_messages(), {"role": "assistant", "content": self.answer}]

    def to_dict(self) -> dict[str, Any]:
        data = {
            "schema_version": self.schema_version,
            "id": self.id,
            "task_type": self.task_type,
            "split": self.split,
            "group": self.group,
            "question": self.question,
            "answer": self.answer,
            "answerable": self.answerable,
            "citations": list(self.citations),
            "answer_keys": list(self.answer_keys),
            "steps": list(self.steps),
            "context": self.context.to_dict() if self.context is not None else None,
            "provenance": self.provenance.to_dict(),
        }
        if self.trace is not None:
            data["trace"] = self.trace.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Record:
        if not isinstance(data, Mapping):
            raise RecordError("record must be a JSON object")
        unknown = set(data) - _RECORD_KEYS
        if unknown:
            raise RecordError(f"unknown record key(s): {', '.join(sorted(unknown))}")
        prov = data.get("provenance")
        if not isinstance(prov, Mapping) or set(prov) - _PROVENANCE_KEYS:
            raise RecordError("provenance must be an object with known keys only")
        version = data.get("schema_version")
        if version not in READABLE_SCHEMA_VERSIONS:
            raise RecordError(f"record {data.get('id')!r}: unsupported schema_version {version!r}")
        try:
            context = data.get("context")
            trace = data.get("trace")
            prov = {**prov, "lineage": tuple(prov.get("lineage", ()))}
            return cls(
                id=data["id"],
                task_type=data["task_type"],
                split=data["split"],
                group=data["group"],
                question=data["question"],
                answer=data["answer"],
                answerable=data["answerable"],
                citations=tuple(data.get("citations", ())),
                answer_keys=tuple(data.get("answer_keys", ())),
                steps=tuple(data.get("steps", ())),
                context=ContextBundle.from_dict(context) if context is not None else None,
                provenance=Provenance(**prov),
                trace=Trace.from_dict(trace) if trace is not None else None,
            )
        except (KeyError, TypeError) as exc:
            raise RecordError(f"malformed record: {exc!r}") from exc
        except (ContextError, KnowledgeGraphError) as exc:
            raise RecordError(f"record {data.get('id')!r}: invalid context: {exc}") from exc


#: ``provenance.params.mistake`` of the MuSiQue questions ``[curate.reasoning]`` adds.
REASONING_KINDS = ("chain", "contrast")

#: Where records come from, by the start of their id (``record_source``).
SOURCE_PREFIXES = {
    "wd.": "worlds",
    "mq.": "musique",
    "kq.": "kqapro",
    "sy.": "synth",
    "ls.": "lessons",
    "wn-": "wordnet",
    "oc.": "code",
}


def record_source(record_id: str) -> str:
    """The source of a record, read from its id: ``musique``, ``worlds``, … or ``other``.

    For reports on files that hold ids but no records (predictions, training steps).
    """
    return SOURCE_PREFIXES.get(record_id[:3], "other")


def write_records(path: str | Path, records: Iterable[Record]) -> int:
    """Write records as JSON Lines (one compact object per line); returns the count."""
    count = 0
    with Path(path).open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True))
            out.write("\n")
            count += 1
    return count


def iter_records(path: str | Path) -> Iterator[Record]:
    """Read records from a JSON Lines file; errors name the file and line."""
    path = Path(path)
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                yield Record.from_dict(json.loads(line))
            except (json.JSONDecodeError, RecordError) as exc:
                raise RecordError(f"{path}:{number}: {exc}") from exc


def read_records(path: str | Path) -> list[Record]:
    return list(iter_records(path))


def split_path(dataset_dir: str | Path, split: str) -> Path:
    """File holding ``split`` inside a dataset directory."""
    if split not in SPLITS:
        raise RecordError(f"split must be one of {SPLITS}")
    return Path(dataset_dir) / f"{split}.jsonl"
