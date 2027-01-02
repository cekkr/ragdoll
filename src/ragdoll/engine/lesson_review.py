"""Recall a complete reviewed correction and check a draft against it once."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ragdoll.backends.gguf import Completion
from ragdoll.context import (
    LESSON_REVIEW_VERSION,
    NOT_IN_CONTEXT,
    build_lesson_review_messages,
    extract_citations,
)
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.retrieval import Retrieval, Retriever
from ragdoll.engine.text import terms
from ragdoll.graph_query import Get


def recall(
    retrieval: Retrieval, retriever: Retriever, budget: QueryBudget
) -> tuple[Retrieval, str | None]:
    """Complete one ranked correction using the same store, query budget and context cap."""
    # Do not bring back evidence the guided planner explicitly retired.
    discarded = {i for step in retrieval.rounds for i in step.get("discarded", ())}
    prefixes = dict.fromkeys(
        item.rsplit(".", 1)[0]
        for item in (*retrieval.items, *(r.id for r in retrieval.ranked[:24]))
        if item.startswith("lesson-") and item.rsplit(".", 1)[0].endswith(".correction")
    )
    candidates = []
    for prefix in prefixes:
        ids = tuple(f"{prefix}.{part}" for part in ("applies", "mistake", "fix"))
        if not discarded.intersection((*ids, prefix + ".link")):
            candidates.append(ids)
        if len(candidates) == 4:
            break
    if not candidates or budget.queries >= budget.max_queries:
        return retrieval, None
    requested = tuple(i for ids in candidates for i in ids)
    if budget.nodes + len(requested) > budget.max_nodes:
        return retrieval, None
    result = QueryRunner(retriever.store, budget).run(Get(requested))
    retrieval = replace(retrieval, trace=(*retrieval.trace, result.to_dict()))
    words = set(terms(retrieval.question))
    best = None
    score = 0.0
    tied = False
    for ids in candidates:
        if not all(i in result.records and result.records[i].kind == "fact" for i in ids):
            continue
        trigger = result.records[ids[0]].data.get("value")
        if not isinstance(trigger, str):
            continue
        cues = set(terms(trigger))
        overlap = len(words & cues)
        if not cues or (overlap < 2 and trigger.casefold() != retrieval.question.casefold()):
            continue
        similarity = overlap / len(cues)
        if similarity >= 0.4 and similarity > score:
            best, score, tied = ids, similarity, False
        elif similarity == score:
            tied = True
    if best is None or tied:
        return retrieval, None
    # Keep every original item or skip the extra check. Never lose a conflicting fact.
    items = list(dict.fromkeys((*retrieval.items, *best)))
    bundle, skipped, size = retriever.pack(items)
    if skipped:
        return retrieval, None
    return replace(retrieval, bundle=bundle, context_tokens=size), best[-1]


def review(
    retrieval: Retrieval,
    fix: str,
    draft: Completion,
    chat: Callable[[list[dict[str, str]]], Completion],
    count: Callable[[str], int],
    prompt_budget: int | None,
) -> tuple[Completion, dict[str, Any]]:
    """One bounded model check. Only accept a complete revision citing the retrieved remedy."""
    report = {"version": LESSON_REVIEW_VERSION, "fix": fix}
    messages = build_lesson_review_messages(retrieval.question, retrieval.bundle, fix, draft.text)
    if (
        prompt_budget is not None
        and sum(count(m["content"]) for m in messages) + 128 > prompt_budget
    ):
        return draft, {**report, "outcome": "over_budget"}
    candidate = chat(messages)
    citations = set(extract_citations(candidate.text))
    if candidate.finish_reason == "stop" and candidate.text.strip() == "KEEP":
        return draft, {**report, "outcome": "kept"}
    if candidate.text.strip() == NOT_IN_CONTEXT:
        return candidate, {**report, "outcome": "refused"}
    if (
        candidate.finish_reason != "stop"
        or not {fix, fix.removesuffix(".fix") + ".mistake"} <= citations
        or not citations <= retrieval.bundle.citable_ids()
    ):
        refusal = replace(candidate, text=NOT_IN_CONTEXT, raw_text=NOT_IN_CONTEXT, reasoning=None)
        return refusal, {**report, "outcome": "invalid_revision"}
    return candidate, {**report, "outcome": "revised"}
