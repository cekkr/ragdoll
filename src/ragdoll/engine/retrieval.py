"""Hybrid retrieval and token-budgeted context assembly.

``Retriever.retrieve(question)`` turns a question into a
:class:`~ragdoll.context.ContextBundle` in four steps, every store access going
through the typed query layer (``ragdoll.engine.query``) so the whole request
is bounded and traced:

1. **Lexical search** — ``search`` over entities, facts, procedures and chunks;
   scores are divided by the best one, so both backends land in ``[0, 1]``.
2. **Graph expansion** — the entities of the best ``anchors`` lexical items
   (their ``subject``/``object``), plus entities matched directly, become
   anchors with the item's score. Each hop, the items about an anchor
   (``about``, both relations) receive ``anchor score x hop_decay``; their
   entities become the next hop's anchors. This is what finds the second fact
   of a two-hop question, whose middle entity the question never names.
3. **Re-ranking** — an item's score is the noisy-OR of its lexical and graph
   scores, ``1 - (1 - lexical)(1 - graph)``: lexical evidence alone or graph
   evidence alone ranks it, both together rank it higher. Ties break by id.
4. **Assembly** — the best ``top_k`` items are added in rank order while the
   rendered context (``serialize_context``, the training-time serializer) fits
   ``token_budget``; an item that does not fit is skipped, a smaller one after
   it may still fit.

Tokens are counted with the ``count_tokens`` callable given to the retriever:
the model's tokenizer (``GGUFModel.count_tokens``) when a model is loaded,
:func:`estimate_tokens` (a conservative character estimate) otherwise.

With focus enabled, try an explicit fact path first. A complete unambiguous
path bypasses broad ranking. Optional WordNet expansion enriches search
terms but cannot supply answer items.

Dense (embedding) similarity is not part of the ranking yet: no embedding model
has been chosen (decision open in ROADMAP.md).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from ragdoll.config import ConfigError, RetrievalConfig
from ragdoll.context import ContextBundle, serialize_context
from ragdoll.engine.focus import resolve_path
from ragdoll.engine.query import (
    MAX_IDS,
    MAX_TERMS,
    MAX_TEXT,
    About,
    Get,
    QueryBudget,
    QueryRunner,
    Search,
)
from ragdoll.engine.store import ITEM_KINDS, GraphStore
from ragdoll.engine.text import terms
from ragdoll.lexicon import load_lexicon

TokenCounter = Callable[[str], int]

#: Characters per token assumed by :func:`estimate_tokens` (Qwen averages ~4
#: on English text; 3 over-counts on purpose so the real count stays in budget).
CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    """Conservative token estimate without a tokenizer."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


@dataclass(frozen=True)
class ScoredItem:
    """A ranked candidate: combined, lexical and graph scores (all in ``[0, 1]``)."""

    id: str
    score: float
    lexical: float
    graph: float

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "score": self.score, "lexical": self.lexical, "graph": self.graph}


@dataclass(frozen=True)
class Retrieval:
    """What one question retrieved: the bundle and how it was chosen."""

    question: str
    bundle: ContextBundle
    ranked: tuple[ScoredItem, ...]
    #: Items considered for the context but left out by the token budget.
    skipped: tuple[str, ...]
    context_tokens: int
    trace: tuple[dict[str, Any], ...]
    #: Model planning rounds (``ragdoll.engine.planner``); empty without planning.
    rounds: tuple[dict[str, Any], ...] = ()

    #: Sibling items excluded when the complete question resolved to one path.
    pruned: tuple[str, ...] = ()

    @property
    def items(self) -> tuple[str, ...]:
        return self.bundle.items

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "items": list(self.items),
            "skipped": list(self.skipped),
            "pruned": list(self.pruned),
            "context_tokens": self.context_tokens,
            "ranked": [r.to_dict() for r in self.ranked],
            "trace": list(self.trace),
            "rounds": list(self.rounds),
        }


def _entities(data: Any) -> list[str]:
    """Subject and object entities of a fact or procedure record (chunks have none)."""
    return [v for key in ("subject", "object") if (v := data.get(key))]


class Retriever:
    """Retrieves context for questions from one store; see the module docstring."""

    def __init__(
        self,
        store: GraphStore,
        settings: RetrievalConfig | None = None,
        *,
        count_tokens: TokenCounter = estimate_tokens,
    ) -> None:
        self.store = store
        self.settings = settings or RetrievalConfig()
        self.count_tokens = count_tokens
        try:
            self.lexicon = (
                load_lexicon(self.settings.wordnet_dir) if self.settings.wordnet_dir else None
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    def expanded(self, query: Search) -> Search:
        """Append local lexical hints without displacing the caller's terms."""
        if not self.lexicon:
            return query
        original = terms(query.text)[:MAX_TERMS]
        s = self.settings
        hints = self.lexicon.expand(original, s.query_language, s.graph_language)
        text = query.text
        for hint in hints:
            trial = f"{text} {hint}"
            if len(trial) <= MAX_TEXT and len(terms(trial)) <= MAX_TERMS:
                text = trial
        return replace(query, text=text)

    def initial(
        self, question: str, runner: QueryRunner
    ) -> tuple[list[ScoredItem], tuple[str, ...]]:
        if self.settings.focus and self.settings.hops:
            resolved = resolve_path(question, self.settings, runner, self.lexicon)
            if resolved:
                support, pruned = resolved
                return [ScoredItem(i, 1.0, 0.0, 1.0) for i in support], tuple(pruned)
        return self.rank(question, runner), ()

    def rank(self, question: str, runner: QueryRunner) -> list[ScoredItem]:
        s = self.settings
        hits = runner.run(
            self.expanded(
                Search(text=question, kinds=("entity", *ITEM_KINDS), limit=s.search_limit)
            )
        )
        if not hits.ids:
            return []
        best = max(hits.scores) or 1.0
        lexical = {i: score / best for i, score in zip(hits.ids, hits.scores, strict=True)}
        records = self._records(list(hits.ids), runner)
        kinds = {i: r.kind for i, r in records.items()}

        anchors: dict[str, float] = {}
        items = [i for i in hits.ids if kinds.get(i) in ITEM_KINDS]
        for item in items[: s.anchors]:
            for entity in _entities(records[item].data):
                anchors[entity] = max(anchors.get(entity, 0.0), lexical[item])
        for node_id in hits.ids:
            if kinds.get(node_id) == "entity":
                anchors[node_id] = max(anchors.get(node_id, 0.0), lexical[node_id])

        graph: dict[str, float] = {}
        seen_anchors: set[str] = set()
        for _hop in range(s.hops):
            frontier = {e: a for e, a in anchors.items() if e not in seen_anchors}
            if not frontier:
                break
            # Limit breadth for deep walks. Preserve budget for later hops and planning.
            ordered = sorted(frontier.items(), key=lambda kv: (-kv[1], kv[0]))
            if s.hops > 3:
                ordered = ordered[: max(1, s.anchors)]
            reached: dict[str, float] = {}
            for entity, activation in ordered:
                seen_anchors.add(entity)
                for relation in ("subject", "object"):
                    for item in runner.run(About(entity=entity, relation=relation)).ids:
                        value = activation * s.hop_decay
                        if value > reached.get(item, 0.0):
                            reached[item] = value
            for item, value in reached.items():
                graph[item] = max(graph.get(item, 0.0), value)
            anchors = {}
            if _hop + 1 < s.hops:
                reached_records = self._records(sorted(reached), runner)
                for item, value in reached.items():
                    for entity in _entities(reached_records[item].data):
                        anchors[entity] = max(anchors.get(entity, 0.0), value)

        scored = []
        for item in set(items) | set(graph):
            lex, gra = lexical.get(item, 0.0), graph.get(item, 0.0)
            combined = 1 - (1 - lex) * (1 - gra)
            scored.append(ScoredItem(item, round(combined, 6), round(lex, 6), round(gra, 6)))
        scored.sort(key=lambda r: (-r.score, r.id))
        return scored

    @staticmethod
    def _records(ids: list[str], runner: QueryRunner) -> dict[str, Any]:
        """Records of ``ids`` through ``get`` queries (at most MAX_IDS per query)."""
        records: dict[str, Any] = {}
        for start in range(0, len(ids), MAX_IDS):
            records.update(runner.run(Get(ids=tuple(ids[start : start + MAX_IDS]))).records)
        return records

    def assemble(self, ranked: list[ScoredItem]) -> tuple[ContextBundle, tuple[str, ...], int]:
        """Pack the best ``top_k`` items into the token budget, in rank order."""
        return self.pack([r.id for r in ranked[: self.settings.top_k]])

    def pack(self, candidates: list[str]) -> tuple[ContextBundle, tuple[str, ...], int]:
        """Add ``candidates`` in order while the rendered context fits ``token_budget``.

        Returns the bundle, the candidates left out and the context's tokens.
        """
        if not candidates:
            empty = ContextBundle.from_graph(self.store.subgraph([]), ())
            return empty, (), self.count_tokens(serialize_context(empty))
        full = self.store.subgraph(candidates)
        chosen: list[str] = []
        skipped: list[str] = []
        tokens = 0
        for item in candidates:
            trial = ContextBundle.from_graph(full, (*chosen, item))
            count = self.count_tokens(serialize_context(trial))
            if count <= self.settings.token_budget:
                chosen.append(item)
                tokens = count
            else:
                skipped.append(item)
        bundle = ContextBundle.from_graph(full, chosen)
        if not chosen:
            tokens = self.count_tokens(serialize_context(bundle))
        return bundle, tuple(skipped), tokens

    def retrieve(self, question: str, *, budget: QueryBudget | None = None) -> Retrieval:
        runner = QueryRunner(self.store, budget or QueryBudget())
        ranked, pruned = self.initial(question, runner)
        bundle, skipped, tokens = self.assemble(ranked)
        return Retrieval(
            question=question,
            bundle=bundle,
            ranked=tuple(ranked),
            pruned=pruned,
            skipped=skipped,
            context_tokens=tokens,
            trace=tuple(r.to_dict() for r in runner.trace),
        )
