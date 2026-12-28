"""Query-planning prompt and reply format (shared contract).

The engine asks the model, between retrieval and answering, whether the
context is enough or which graph queries to run next. This module owns that
exchange so that query-generation training records (ROADMAP phase 1,
``query_trace``) and the engine render byte-identical planning prompts, the
same way :mod:`ragdoll.context` owns the answer prompt. Any change to the
output of :func:`build_planning_messages` or to the reply format MUST bump
:data:`PLANNING_FORMAT_VERSION`.

The model sees the question, the context retrieved so far (rendered by
:func:`ragdoll.context.serialize_context`), the entities it may query and the
queries already run, and replies with one JSON object::

    {"action": "answer"}
    {"action": "query", "queries": [{"op": "search", "text": "..."}, ...]}

In format 2, both actions can also include a short retrieval ``note`` and
``discard``, a list of visible item ids. Only the ids affect context assembly.

:func:`parse_plan` reads that reply. It checks the reply's shape only; each
query is validated with the shared query schema (:mod:`ragdoll.graph_query`)
by whoever runs it. :func:`format_plan` writes the canonical reply text — the
training target of a planning step in ``query_trace`` records; it is one of
the replies :func:`parse_plan` accepts, so it does not change the format.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ragdoll.context import ContextBundle, serialize_context
from ragdoll.graph_query import QueryError, parse_query
from ragdoll.knowledge import ID_RE, Entity

#: Version of the planning prompt and of the reply format.
PLANNING_FORMAT_VERSION = 2
LEGACY_PLANNING_FORMAT = 1
READABLE_PLANNING_FORMATS = (LEGACY_PLANNING_FORMAT, PLANNING_FORMAT_VERSION)
MAX_NOTE_CHARS = 384
MAX_DISCARD = 32

#: Query operations the planner may emit (a subset of ragdoll.graph_query).
PLAN_OPS = ("search", "about", "get")

#: Most queries one planning reply may contain.
PLAN_MAX_QUERIES = 4

PLAN_ACTIONS = ("answer", "query")

GUIDED_SYSTEM_PROMPT = (
    "Choose the next knowledge-graph lookup. Return one JSON object only. "
    'Use {"action": "query", "note": "...", "discard": ["item-id"], "queries": [...]} '
    'or {"action": "answer", "note": "...", "discard": [...]}. '
    f"Write a short retrieval note (up to {MAX_NOTE_CHARS} characters) before the queries. "
    "Identify the relevant link among alternatives in the question and visible facts. "
    "Say what evidence is missing and which direction to check. Never guess unseen names or values. "
    f"Optionally discard up to {MAX_DISCARD} irrelevant Context item ids. Keep every supporting "
    "link and any conflicting evidence. Discarded items stay out. Never repeat a query. "
    "Choose answer when the evidence is complete or no useful lookup remains, even if a fact "
    f"is missing. Use up to {PLAN_MAX_QUERIES} queries with listed entity ids:\n"
    '{"op": "about", "entity": "<id>"} finds facts with this subject and its procedures\n'
    '{"op": "about", "entity": "<id>", "relation": "object"} finds facts pointing to it\n'
    '{"op": "search", "text": "<keywords>"} finds matching entities and items\n'
    '{"op": "get", "ids": ["<id>"]} fetches items by id'
)

# Keep the published model's prompt byte-for-byte.
PLANNER_SYSTEM_PROMPT = (
    "You decide which knowledge-graph queries are needed to answer a question. You see the "
    "question, the context retrieved so far, the entities you may query and the queries already "
    "run. If the context contains everything needed to answer, or no query can help, reply "
    'exactly: {"action": "answer"}\n'
    'Otherwise reply with one JSON object {"action": "query", "queries": [...]} holding '
    f"at most {PLAN_MAX_QUERIES} new queries from this list:\n"
    '{"op": "search", "text": "<keywords>"} finds facts, procedures and excerpts by keywords\n'
    '{"op": "about", "entity": "<entity id>"} lists the facts and procedures about an entity\n'
    '{"op": "about", "entity": "<entity id>", "relation": "object"} lists the facts that point '
    "to an entity\n"
    '{"op": "get", "ids": ["<id>"]} fetches items by id\n'
    "Use only entity ids from the Entities list. Reply with the JSON object only."
)


# The canonical guided subset. Shape constraints keep prose and bare operations
# out of the protocol. Python still validates values, visibility and budgets.
GUIDED_PLAN_GRAMMAR = r"""
root ::= "{\"action\": " (answer | request) "}"
answer ::= "\"answer\"" note discard?
request ::= "\"query\"" note discard? ", \"queries\": [" query (", " query){0,3} "]"
note ::= ", \"note\": \"" char{1,384} "\""
discard ::= ", \"discard\": [" (id (", " id){0,31})? "]"
query ::= "{\"op\": " (about | search | get) "}"
about ::= "\"about\", \"entity\": " id (", \"relation\": \"object\"")?
search ::= "\"search\", \"text\": " text
get ::= "\"get\", \"ids\": [" id (", " id)* "]"
id ::= "\"" [a-zA-Z0-9] [a-zA-Z0-9._-]* "\""
char ::= [^"\\\x00-\x1f] | "\\" ["\\/]
text ::= "\"" char+ "\""
"""


class PlanError(ValueError):
    """A planning reply is not a valid plan."""


@dataclass(frozen=True)
class Plan:
    """A parsed planning reply: ``answer``, or ``query`` with its raw JSON queries."""

    action: str
    queries: tuple[Mapping[str, Any], ...] = ()
    note: str | None = None
    discard: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"action": self.action}
        if self.note is not None:
            data["note"] = self.note
        if self.discard:
            data["discard"] = list(self.discard)
        if self.action == "query":
            data["queries"] = [dict(q) for q in self.queries]
        return data


def _ordered_query(query: Mapping[str, Any]) -> dict[str, Any]:
    return {"op": query.get("op"), **query}


def format_query(query: Mapping[str, Any]) -> str:
    """One query as compact JSON, keys in a fixed order (``op`` first)."""
    return json.dumps(_ordered_query(query), ensure_ascii=False)


def format_plan(plan: Plan | Mapping[str, Any]) -> str:
    """Canonical reply text of a plan: compact JSON, ``action`` first, queries as
    :func:`format_query` writes them (``op`` first)."""
    data = plan.to_dict() if isinstance(plan, Plan) else plan
    ordered = {k: data[k] for k in ("action", "note", "discard") if k in data}
    if "queries" in data:
        ordered["queries"] = [_ordered_query(q) for q in data["queries"]]
    return json.dumps(ordered, ensure_ascii=False)


def canonical_guided_reply(text: str) -> bool:
    """Accept only a complete canonical subset of GUIDED_PLAN_GRAMMAR for greedy decoding."""
    try:
        plan = parse_plan(text, guided=True)
        if not plan.note:
            return False
        for raw in plan.queries:
            op = raw["op"]
            if op == "about":
                keys = (
                    ("op", "entity", "relation")
                    if raw.get("relation") == "object"
                    else ("op", "entity")
                )
            elif op == "search":
                keys = ("op", "text")
                if not isinstance(raw.get("text"), str) or not raw["text"].isprintable():
                    return False
            else:
                keys = ("op", "ids")
            if tuple(raw) != keys:
                return False
            parse_query(raw)
        return text == format_plan(plan)
    except (PlanError, QueryError):
        return False


def build_planning_messages(
    question: str,
    context: ContextBundle,
    entities: Iterable[Entity],
    queries_run: Sequence[Mapping[str, Any]] = (),
    *,
    guided: bool = False,
    discarded: Sequence[str] = (),
    stalled: bool = False,
) -> list[dict[str, str]]:
    """Chat messages for one planning step (format :data:`PLANNING_FORMAT_VERSION`).

    ``entities`` are listed in the given order as ``- <id>: <name> (<type>)``;
    ``queries_run`` are the planner's earlier queries, one JSON object a line.
    """
    entity_lines = [f"- {e.id}: {e.name} ({e.type})" for e in entities] or ["(none)"]
    query_lines = [format_query(q) for q in queries_run] or ["(none)"]
    history = ""
    if guided:
        history = "Discarded item ids: " + (", ".join(discarded) or "(none)") + "\n"
        if stalled:
            history += "Last lookup added nothing. Try a different lead or finish.\n"
        history += "\n"
    user = (
        f"Context:\n{serialize_context(context)}\n\n"
        f"Entities:\n" + "\n".join(entity_lines) + "\n\n"
        "Queries already run:\n" + "\n".join(query_lines) + "\n\n"
        f"{history}Question: {question}"
    )
    return [
        {"role": "system", "content": GUIDED_SYSTEM_PROMPT if guided else PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


_FENCE_RE = re.compile(r"^```[A-Za-z]*\s*|\s*```$")


def parse_plan(text: str, *, guided: bool = True) -> Plan:
    """Read a planning reply; raises :class:`PlanError`.

    The reply must hold one JSON object, optionally inside a Markdown code
    fence; text around the object is ignored. ``action`` must be ``answer`` or
    ``query``; a ``query`` plan needs a non-empty ``queries`` array of objects,
    each with an ``op`` from :data:`PLAN_OPS`. Plans longer than
    :data:`PLAN_MAX_QUERIES` are rejected, not cut.
    """
    stripped = _FENCE_RE.sub("", text.strip())
    start = stripped.find("{")
    if start < 0:
        raise PlanError("the reply holds no JSON object")
    try:
        data, _ = json.JSONDecoder().raw_decode(stripped, start)
    except (ValueError, RecursionError) as exc:
        raise PlanError(f"the reply is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):  # pragma: no cover - raw_decode at "{" yields an object
        raise PlanError("the reply must be a JSON object")
    action = data.get("action")
    if action not in PLAN_ACTIONS:
        raise PlanError(f"action must be one of {PLAN_ACTIONS}, got {action!r}")
    allowed = {"action"} if action == "answer" else {"action", "queries"}
    if guided:
        allowed.update(("note", "discard"))
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise PlanError(f"unknown key(s) {unknown}")
    note = data.get("note")
    if "note" in data and (
        not isinstance(note, str)
        or not note.strip()
        or len(note) > MAX_NOTE_CHARS
        or not note.isprintable()
    ):
        raise PlanError(f"note must be one printable line of 1..{MAX_NOTE_CHARS} characters")
    discard = data.get("discard", [])
    if (
        not isinstance(discard, list)
        or len(discard) > MAX_DISCARD
        or any(not isinstance(i, str) or not ID_RE.fullmatch(i) for i in discard)
        or len(set(discard)) != len(discard)
    ):
        raise PlanError(f"discard must list at most {MAX_DISCARD} distinct item ids")
    if action == "answer":
        return Plan("answer", note=note, discard=tuple(discard))
    queries = data.get("queries")
    if not isinstance(queries, list) or not queries:
        raise PlanError("a query plan needs a non-empty queries array")
    if len(queries) > PLAN_MAX_QUERIES:
        raise PlanError(f"a plan may hold at most {PLAN_MAX_QUERIES} queries, got {len(queries)}")
    for query in queries:
        if not isinstance(query, dict):
            raise PlanError("every query must be a JSON object")
        if query.get("op") not in PLAN_OPS:
            raise PlanError(f"query op must be one of {PLAN_OPS}, got {query.get('op')!r}")
    return Plan("query", tuple(queries), note, tuple(discard))
