"""Model-driven query planning: retrieve, let the model ask for more, repeat.

``Planner.retrieve(question)`` starts like :meth:`Retriever.retrieve` (hybrid
ranking, then the best ``top_k`` items packed under ``token_budget``) and then
runs up to ``[planning] max_rounds`` planning rounds. In each round the model
gets the planning prompt (:func:`ragdoll.planning.build_planning_messages`:
question, current context, entities it may query, its earlier queries) and
replies with a plan (:func:`ragdoll.planning.parse_plan`):

* ``{"action": "answer"}`` ends planning;
* ``{"action": "query", "queries": [...]}`` runs the queries through the same
  :class:`~ragdoll.engine.query.QueryRunner` as the first retrieval, so one
  :class:`~ragdoll.engine.query.QueryBudget` bounds the whole request.

Query results grow the context: facts, procedures and chunks found are added
after the items already there (still packed under ``token_budget``, so an item
that does not fit is skipped); entities found by ``search`` are listed in the
next prompt so the model can ask ``about`` them. Planner searches also match
entities unless the query names ``kinds``; ``search`` and ``about`` limits are
capped at ``[planning] query_limit``.

Guided plans can discard visible items before the next prompt or the answer.
Their ids remain excluded for the request, even on a different lookup. A bad
discard is ignored and reported, and the rest of the plan runs: an item outside
the context, or evidence the same reply relies on (see :func:`_relied_on`). After
one unproductive lookup the guided model may change tack or explicitly finish.
With ``recover_guided``, a cited link followed to new visible evidence stays
protected on later turns. An unlisted entity copied from a word of the question
may be searched as text under the same query limits. The error stays logged.

Legacy planning stops at ``answer``, after ``max_rounds``, when a reply is not a valid
plan, when a round finds nothing new, or when the query budget runs out. With
``[planning] direction_fallback`` (on by default) a round that found nothing new
first repeats its ``about`` queries in the other direction (``relation`` ``subject`` <->
``object``): a fact is stored one way round, and a model that guessed the wrong
way would otherwise lose its remaining rounds. The fallback needs no model call,
is charged to the same budget, and shows up in the round's ``queries`` and
``fallback`` and in the next prompt's list of queries already run. Bad
queries inside a valid plan are skipped and reported; nothing a model replies
raises. Every round is recorded in :attr:`Retrieval.rounds` (prompt and reply
tokens, the reply, the plan, the queries run, errors and new items).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from typing import Any

from ragdoll.backends.gguf import Completion
from ragdoll.config import PlanningConfig
from ragdoll.context import ContextBundle, extract_citations
from ragdoll.engine.focus import visible_path
from ragdoll.engine.query import (
    MAX_TERMS,
    MAX_TEXT,
    About,
    BudgetExceeded,
    Get,
    QueryBudget,
    QueryError,
    QueryResult,
    QueryRunner,
    Search,
    parse_query,
)
from ragdoll.engine.retrieval import Retrieval, Retriever, ScoredItem
from ragdoll.engine.store import ITEM_KINDS
from ragdoll.engine.text import spelling_key, terms
from ragdoll.graph_query import query_key
from ragdoll.knowledge import Entity
from ragdoll.planning import Plan, PlanError, build_planning_messages, parse_plan

ChatFn = Callable[[list[dict[str, str]]], Completion]


class Planner:
    """Retrieval with model planning rounds; see the module docstring."""

    def __init__(
        self, retriever: Retriever, chat: ChatFn, settings: PlanningConfig | None = None
    ) -> None:
        self.retriever = retriever
        self.chat = chat
        self.settings = settings or PlanningConfig()

    def retrieve(self, question: str, *, budget: QueryBudget | None = None) -> Retrieval:
        runner = QueryRunner(self.retriever.store, budget or QueryBudget())
        ranked, pruned = self.retriever.initial(question, runner)
        candidates = [r.id for r in ranked[: self.retriever.settings.top_k]]
        return self.plan(question, candidates, runner, ranked=ranked, pruned=pruned)

    def plan(
        self,
        question: str,
        candidates: Sequence[str],
        runner: QueryRunner,
        *,
        ranked: Sequence[ScoredItem] = (),
        pruned: tuple[str, ...] = (),
    ) -> Retrieval:
        """Planning rounds starting from ``candidates`` (the first context, in order).

        :meth:`retrieve` calls it after ranking; replaying a recorded trace
        (``ragdoll.finetune.traces``) calls it with the trace's first context.
        """
        candidates = list(candidates)
        bundle, skipped, tokens = self.retriever.pack(candidates)
        found_entities: dict[str, Entity] = {}
        queries_run: list[dict[str, Any]] = []
        seen_queries: set[str] = set()
        rounds: list[dict[str, Any]] = []
        discarded: dict[str, None] = {}
        stalled = False
        guided = self.settings.guided
        ready_path: tuple[str, ...] = ()
        traversed: set[str] = set()

        # Check the context produced by the last allowed query as well.
        limit = self.settings.max_rounds
        for number in range(1, limit + 2):
            support: tuple[str, ...] = ()
            if limit and self.settings.stop_on_path and not skipped:
                support, complete = visible_path(question, bundle, self.retriever.settings)
                if complete:
                    focused, omitted, size = self.retriever.pack(list(support))
                    if not omitted:
                        ready_path = support
                        pruned = (*pruned, *(i for i in bundle.items if i not in support))
                        bundle, tokens = focused, size
                        break
            if number > limit:
                break
            listed = self._entities(bundle, found_entities)
            listed_ids = {e.id for e in listed}
            messages = build_planning_messages(
                question,
                bundle,
                listed,
                queries_run,
                guided=guided,
                discarded=tuple(discarded),
                stalled=stalled,
            )
            completion = self.chat(messages)
            record: dict[str, Any] = {
                "round": number,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "reply": completion.text,
                "plan": None,
                "queries": [],
                "errors": [],
                "fallback": [],
                "discarded": [],
                "new_items": [],
                "new_entities": [],
            }
            if completion.reasoning:
                record["reasoning"] = completion.reasoning
            if guided:
                record["visible_items"] = list(bundle.items)
            rounds.append(record)
            try:
                plan = parse_plan(completion.text, guided=guided)
            except PlanError as exc:
                record["errors"].append(f"plan: {exc}")
                break
            record["plan"] = plan.to_dict()
            before = set(bundle.items)
            relied_on = _relied_on(plan, bundle)
            keep = traversed.union(support)
            if protected := [i for i in plan.discard if i in keep]:
                record["protected"] = protected
            discard = [
                i for i in plan.discard if i in before and i not in relied_on and i not in keep
            ]
            for reason, ignored in (
                ("outside the context", set(plan.discard) - before),
                ("the reply relies on it", relied_on.intersection(plan.discard)),
            ):
                if ignored:
                    record["errors"].append(f"plan: ignored discard, {reason}: {sorted(ignored)}")
            if plan.action == "answer":
                if discard:
                    record["discarded"] = discard
                    # Do not silently add unseen, previously skipped candidates on answer.
                    kept = [i for i in bundle.items if i not in discard]
                    bundle, _, tokens = self.retriever.pack(kept)
                break

            out_of_budget = False
            followed: dict[str, set[str]] = {}
            reversals: list[dict[str, Any]] = []
            # The model's queries, then their reversals if those found nothing new.
            for falling_back, batch in ((False, plan.queries), (True, reversals)):
                if falling_back and (
                    out_of_budget or record["new_items"] or record["new_entities"]
                ):
                    break
                for raw in batch:
                    recovered = False
                    try:
                        query = self._query(raw)
                    except QueryError as exc:
                        record["errors"].append(f"{json.dumps(raw, ensure_ascii=False)}: {exc}")
                        continue
                    if guided and isinstance(query, About) and query.entity not in listed_ids:
                        record["errors"].append(f"unlisted entity: {query.entity}")
                        # A name copied from the question is a search term, never
                        # authority to dereference an unlisted graph id.
                        if not self.settings.recover_guided:
                            continue
                        term = _question_term(query.entity, question)
                        if term is None:
                            continue
                        raw = {"op": "search", "text": term, "limit": query.limit}
                        query = self._query(raw)
                        recovered = True
                    key = _lookup_key(query) if guided else query_key(query)
                    if key in seen_queries:
                        if not falling_back:
                            record["errors"].append(f"{key}: already run")
                        continue
                    seen_queries.add(key)
                    queries_run.append(dict(raw))
                    try:
                        result = runner.run(query)
                        items, entities = self._classify(result, runner)
                    except BudgetExceeded as exc:
                        record["errors"].append(str(exc))
                        out_of_budget = True
                        break
                    record["queries"].append(result.to_dict())
                    if falling_back or recovered:
                        record["fallback"].append(dict(raw))
                    elif self.settings.direction_fallback and isinstance(query, About):
                        reversals.append(_reversed(raw, query))
                    for item in items:
                        if item not in candidates and item not in discarded and item not in pruned:
                            candidates.append(item)
                            record["new_items"].append(item)
                            if self.settings.recover_guided and isinstance(query, About):
                                followed.setdefault(query.entity, set()).add(item)
                    for entity in entities:
                        if entity.id not in found_entities and entity.id not in bundle.graph:
                            found_entities[entity.id] = entity
                            record["new_entities"].append(entity.id)
            if discard and record["queries"]:
                discarded.update(dict.fromkeys(discard))
                record["discarded"] = discard
                candidates = [i for i in candidates if i not in discarded]
            if record["new_items"] or record["discarded"]:
                bundle, skipped, tokens = self.retriever.pack(candidates)
            if followed and relied_on:
                # Only a cited relation leading to a productive lookup counts.
                # Ignore side facts, scalar values, failed and over-budget hits.
                reached = {e for e, ids in followed.items() if ids.intersection(bundle.items)}
                traversed.update(
                    f.id
                    for f in bundle.graph.facts
                    if f.id in relied_on
                    and f.object
                    and reached.intersection((f.subject, f.object))
                )
            if out_of_budget or not record["queries"]:
                break
            progress = bool(record["new_items"] or record["new_entities"])
            if guided:
                # A skipped item or a discard alone is not progress.
                now_listed = {e.id for e in self._entities(bundle, found_entities)}
                progress = bool(
                    set(bundle.items) - before or now_listed.intersection(record["new_entities"])
                )
            if not progress and (not guided or stalled):
                break
            stalled = not progress

        return Retrieval(
            question=question,
            bundle=bundle,
            ranked=tuple(ranked),
            pruned=pruned,
            ready_path=ready_path,
            skipped=skipped,
            context_tokens=tokens,
            trace=tuple(r.to_dict() for r in runner.trace),
            rounds=tuple(rounds),
        )

    def _query(self, raw: Any) -> Search | About | Get:
        """Validate one planned query; default and cap its kinds and limit."""
        query = parse_query(raw)
        if isinstance(query, Search) and "kinds" not in raw:
            query = dataclasses.replace(query, kinds=("entity", *ITEM_KINDS))
        if isinstance(query, (Search, About)):
            return dataclasses.replace(query, limit=min(query.limit, self.settings.query_limit))
        if isinstance(query, Get):
            return query
        raise QueryError(f"the planner may not run {query.op!r} queries")

    @staticmethod
    def _classify(result: QueryResult, runner: QueryRunner) -> tuple[list[str], list[Entity]]:
        """Context items and entities among a query's result ids, in result order."""
        if not result.ids:
            return [], []
        if isinstance(result.query, About):
            return list(result.ids), []
        records = result.records or runner.run(Get(ids=result.ids)).records
        items, entities = [], []
        for node_id in result.ids:
            node = records.get(node_id)
            if node is None:
                continue
            if node.kind in ITEM_KINDS:
                items.append(node_id)
            elif node.kind == "entity":
                data = node.data
                entities.append(
                    Entity(
                        id=data["id"],
                        type=data["type"],
                        name=data["name"],
                        sources=tuple(data.get("sources", ())),
                    )
                )
        return items, entities

    def _entities(self, bundle: ContextBundle, found: dict[str, Entity]) -> Sequence[Entity]:
        """Entities of the context, then those found by searches, capped."""
        listed = list(bundle.graph.entities)
        listed.extend(e for e in found.values() if e.id not in bundle.graph)
        return listed[: self.settings.max_entities]


def _question_term(entity: str, question: str) -> str | None:
    """Resolve an ASCII id to one question term, preserving accents for search."""
    if len(entity) > MAX_TEXT:
        return None
    key = entity.lower()
    matches = [
        word for word in terms(question) if len(word) <= MAX_TEXT and spelling_key(word) == key
    ]
    if len(matches) != 1:
        return None
    return entity if matches[0] == key else matches[0]


def _relied_on(plan: Plan, bundle: ContextBundle) -> set[str]:
    """Context items cited in the plan's note that its next step depends on.

    Before an answer that is every cited item. Before a query it is a cited fact
    about an entity the plan asks about next: the link that led there. A note may
    also cite a side fact in order to discard it, and that discard stands.
    """
    cited = set(extract_citations(plan.note or "")).intersection(bundle.items)
    if plan.action == "answer":
        return cited
    asked = {q["entity"] for q in plan.queries if isinstance(q.get("entity"), str)}
    return {
        f.id
        for f in bundle.graph.facts
        if f.id in cited and asked.intersection((f.subject, f.object))
    }


def _lookup_key(query: Search | About | Get) -> str:
    """Compare equivalent guided requests without changing their execution order."""
    if isinstance(query, Search):
        words = sorted(terms(query.text)[:MAX_TERMS])
        return json.dumps([query.op, words, sorted(set(query.kinds)), query.limit])
    if isinstance(query, Get):
        return json.dumps([query.op, sorted(set(query.ids))])
    if query.predicate:
        return json.dumps(
            [query.op, query.entity, query.relation, query.predicate.strip().lower(), query.limit]
        )
    return query_key(query)


def _reversed(raw: Any, query: About) -> dict[str, Any]:
    """``raw`` (an ``about`` query as planned) asking for the opposite ``relation``.

    ``subject`` is the default and is left out, as in canonical plans.
    """
    data = {k: v for k, v in raw.items() if k != "relation"}
    if query.relation == "subject":
        data["relation"] = "object"
    return data
