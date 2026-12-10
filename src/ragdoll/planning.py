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
from ragdoll.knowledge import Entity

#: Version of the planning prompt and of the reply format.
PLANNING_FORMAT_VERSION = 1

#: Query operations the planner may emit (a subset of ragdoll.graph_query).
PLAN_OPS = ("search", "about", "get")

#: Most queries one planning reply may contain.
PLAN_MAX_QUERIES = 4

PLAN_ACTIONS = ("answer", "query")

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


class PlanError(ValueError):
    """A planning reply is not a valid plan."""


@dataclass(frozen=True)
class Plan:
    """A parsed planning reply: ``answer``, or ``query`` with its raw JSON queries."""

    action: str
    queries: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"action": self.action}
        if self.action == "query":
            data["queries"] = [dict(q) for q in self.queries]
        return data


def format_query(query: Mapping[str, Any]) -> str:
    """One query as compact JSON, keys in a fixed order (``op`` first)."""
    ordered = {"op": query.get("op"), **{k: v for k, v in query.items() if k != "op"}}
    return json.dumps(ordered, ensure_ascii=False)


def format_plan(plan: Plan | Mapping[str, Any]) -> str:
    """Canonical reply text of a plan: compact JSON, ``action`` first, queries as
    :func:`format_query` writes them (``op`` first)."""
    data = plan.to_dict() if isinstance(plan, Plan) else plan
    if data.get("action") == "answer":
        return json.dumps({"action": "answer"})
    queries = ", ".join(format_query(q) for q in data.get("queries", ()))
    return f'{{"action": "query", "queries": [{queries}]}}'


def build_planning_messages(
    question: str,
    context: ContextBundle,
    entities: Iterable[Entity],
    queries_run: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, str]]:
    """Chat messages for one planning step (format :data:`PLANNING_FORMAT_VERSION`).

    ``entities`` are listed in the given order as ``- <id>: <name> (<type>)``;
    ``queries_run`` are the planner's earlier queries, one JSON object a line.
    """
    entity_lines = [f"- {e.id}: {e.name} ({e.type})" for e in entities] or ["(none)"]
    query_lines = [format_query(q) for q in queries_run] or ["(none)"]
    user = (
        f"Context:\n{serialize_context(context)}\n\n"
        f"Entities:\n" + "\n".join(entity_lines) + "\n\n"
        "Queries already run:\n" + "\n".join(query_lines) + "\n\n"
        f"Question: {question}"
    )
    return [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


_FENCE_RE = re.compile(r"^```[A-Za-z]*\s*|\s*```$")


def parse_plan(text: str) -> Plan:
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
    except json.JSONDecodeError as exc:
        raise PlanError(f"the reply is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):  # pragma: no cover - raw_decode at "{" yields an object
        raise PlanError("the reply must be a JSON object")
    action = data.get("action")
    if action not in PLAN_ACTIONS:
        raise PlanError(f"action must be one of {PLAN_ACTIONS}, got {action!r}")
    allowed = {"action"} if action == "answer" else {"action", "queries"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise PlanError(f"unknown key(s) {unknown}")
    if action == "answer":
        return Plan("answer")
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
    return Plan("query", tuple(queries))
