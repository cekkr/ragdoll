"""Answer questions: retrieve context from the graph, then ask the model.

    python -m ragdoll.engine.answer CONFIG "QUESTION" [--json] [--verbose]

``Engine.answer(question)`` retrieves a context bundle — with
:class:`~ragdoll.engine.retrieval.Retriever` alone, or, when ``[planning]
max_rounds`` is above 0, with :class:`~ragdoll.engine.planner.Planner`, which
lets the model ask for more graph queries first — renders the prompt with the
shared builder (:func:`ragdoll.context.build_messages`, byte-identical to
training) and returns the model's answer with its citations checked against
what the model was shown and resolved to their sources. The model is any
``chat`` callable returning a :class:`~ragdoll.backends.gguf.Completion`.

With an evidence decision, the engine uses the complete scoped context and
only serves a model report that agrees exactly with the evidence policy.

With ``[pitfalls] check`` the engine looks for the known mistakes of its
graph (``ragdoll.pitfalls``) in the Python code of the answer. On a hit it
adds the pitfall's facts to the context and asks the model to rewrite the
answer (:func:`ragdoll.pitfalls.build_revision_messages`), up to
``max_revisions`` times; ``EngineAnswer.pitfalls`` records every hit, the
drafts and the mistakes still left.

The CLI takes a ``kind = "engine"`` config, loads the ``[inference]`` GGUF
(:func:`ragdoll.engine.service.open_service`), writes nothing to ``runs/`` and
prints the answer with its sources (or, with ``--json``, the whole result
including the retrieval and planning trace). Exit status: 0 answered, 2
config, graph, store or model error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import Completion
from ragdoll.config import GroundingConfig, PitfallConfig, PlanningConfig
from ragdoll.context import ContextBundle, build_messages, extract_citations, serialize_context
from ragdoll.engine import lesson_review
from ragdoll.engine.planner import Planner
from ragdoll.engine.query import QueryBudget
from ragdoll.engine.retrieval import Retrieval, Retriever
from ragdoll.evidence import POLICY_VERSION, Decision
from ragdoll.grounding import GROUNDING_VERSION, enforce
from ragdoll.knowledge import Chunk, Fact, Procedure
from ragdoll.pitfalls import (
    PITFALLS_VERSION,
    REVISION_FORMAT_VERSION,
    Pitfall,
    build_revision_messages,
    detect,
)

ChatFn = Callable[[list[dict[str, str]]], Completion]


def cited_sources(bundle: ContextBundle, citations: Iterable[str]) -> list[dict[str, Any]]:
    """Sources behind ``citations`` (ids not in the bundle are ignored), in citation order.

    Each entry: ``id``, ``title``, ``licence``, ``uri`` and ``cited_by`` (the
    cited ids it supports), plus ``places`` (cited id to chapter and lines) for
    passages that record where they stand. A cited procedure step resolves through its procedure.
    """
    kg = bundle.graph
    citable = bundle.citable_ids()
    entries: dict[str, dict[str, Any]] = {}
    for cited in citations:
        if cited not in citable:
            continue
        node = kg.node(cited) if cited in bundle.items else kg.procedure_of_step(cited)
        if isinstance(node, (Fact, Procedure)):
            source_ids = node.sources
        elif isinstance(node, Chunk):
            source_ids = (node.source,)
        else:  # pragma: no cover - bundle items are facts, procedures or chunks
            continue
        for source_id in source_ids:
            source = kg.node(source_id)
            entry = entries.setdefault(
                source_id,
                {
                    "id": source.id,
                    "title": source.title,
                    "licence": source.licence,
                    "uri": source.uri,
                    "cited_by": [],
                },
            )
            if cited not in entry["cited_by"]:
                entry["cited_by"].append(cited)
                if isinstance(node, Chunk) and node.place:
                    entry.setdefault("places", {})[cited] = node.place.label()
    return list(entries.values())


@dataclass(frozen=True)
class EngineAnswer:
    question: str
    text: str
    #: Cited ids in order of first appearance.
    citations: tuple[str, ...]
    #: Cited ids that were not in the retrieved context.
    invalid_citations: tuple[str, ...]
    retrieval: Retrieval
    completion: Completion
    #: Sources of the valid citations (:func:`cited_sources`).
    sources: tuple[dict[str, Any], ...] = ()
    #: Seconds spent retrieving (planning included) and generating the answer.
    timings: dict[str, float] = field(default_factory=dict)
    #: With ``[grounding] strict``: ``version``, ``problems`` and, when the model's
    #: answer was replaced by the refusal, its ``original`` text.
    grounding: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    lesson_review: dict[str, Any] | None = None
    #: With ``[pitfalls] check``: ``version``, ``found`` (hits per draft), ``drafts``,
    #: ``revisions`` and ``remaining`` (hits in the served answer).
    pitfalls: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.text,
            "citations": list(self.citations),
            "invalid_citations": list(self.invalid_citations),
            "sources": [dict(s) for s in self.sources],
            "reasoning": self.completion.reasoning,
            "prompt_tokens": self.completion.prompt_tokens,
            "completion_tokens": self.completion.completion_tokens,
            "finish_reason": self.completion.finish_reason,
            "mean_logprob": self.completion.mean_logprob,
            "min_logprob": self.completion.min_logprob,
            "timings": dict(self.timings),
            "grounding": self.grounding,
            **({"evidence": self.evidence} if self.evidence is not None else {}),
            **({"lesson_review": self.lesson_review} if self.lesson_review else {}),
            **({"pitfalls": self.pitfalls} if self.pitfalls is not None else {}),
            "retrieval": self.retrieval.to_dict(),
        }


class Engine:
    """Retrieval (with optional model planning) plus model: one :meth:`answer` per question."""

    def __init__(
        self,
        retriever: Retriever,
        chat: ChatFn,
        planning: PlanningConfig | None = None,
        grounding: GroundingConfig | None = None,
        pitfalls: PitfallConfig | None = None,
        catalogue: Sequence[Pitfall] = (),
        *,
        review_lessons: bool = False,
    ) -> None:
        self.retriever = retriever
        self.chat = chat
        self.planning = planning or PlanningConfig()
        self.grounding = grounding or GroundingConfig()
        self.pitfalls = pitfalls or PitfallConfig()
        #: The pitfalls of the engine graph (``ragdoll.pitfalls.pitfalls``).
        self.catalogue = tuple(catalogue)
        self.review_lessons = review_lessons

    def retrieve(self, question: str, *, budget: QueryBudget | None = None) -> Retrieval:
        if self.planning.max_rounds > 0:
            return Planner(self.retriever, self.chat, self.planning).retrieve(
                question, budget=budget
            )
        return self.retriever.retrieve(question, budget=budget)

    def answer(
        self, question: str, *, decision: Decision | None = None, prompt_budget: int | None = None
    ) -> EngineAnswer:
        question = question.strip()
        if not question:
            raise ValueError("empty question")
        started = time.perf_counter()
        evidence = None
        grounding = None
        pitfall_report = None
        lesson_report = None
        if decision is None:
            budget = QueryBudget()
            retrieval = self.retrieve(question, budget=budget)
            fix = None
            if self.review_lessons:
                retrieval, fix = lesson_review.recall(retrieval, self.retriever, budget)
            retrieved = time.perf_counter()
            completion = self.chat(build_messages(question, retrieval.bundle))
            if fix:
                completion, lesson_report = lesson_review.review(
                    retrieval,
                    fix,
                    completion,
                    self.chat,
                    self.retriever.count_tokens,
                    prompt_budget,
                )
            if self.pitfalls.check:
                retrieval, completion, pitfall_report = self._intercept(
                    question, retrieval, completion
                )
            text = completion.text
        else:
            # Compare the complete set. Never let a top-k or token cutoff hide a conflict.
            bundle = decision.bundle
            count = self.retriever.count_tokens
            size = count(serialize_context(bundle))
            retrieval = Retrieval(question, bundle, (), (), size, ())
            messages = build_messages(decision.question, bundle)
            fits = size <= self.retriever.settings.token_budget and (
                prompt_budget is None
                or sum(count(m["content"]) for m in messages) + 128 <= prompt_budget
            )
            retrieved = time.perf_counter()
            text = decision.answer
            completion = self.chat(messages) if fits else None
            matched = completion is not None and completion.text.strip() == text
            if not matched:
                # An incorrect generation (including forged citations) is never served or logged.
                completion = Completion(text, None, text, "", 0, 0, "policy")
            else:
                completion = replace(completion, reasoning=None, raw_text=text)
            evidence = {
                "policy": POLICY_VERSION,
                "reason": decision.reason,
                "status": decision.status,
                "preferred": decision.preferred,
                "basis": list(decision.basis),
                "active": list(decision.active),
                "claims": [asdict(c) for c in decision.evidence],
                "selection": decision.question,
                "generation": "matched" if matched else "replaced" if fits else "over_budget",
            }
        finished = time.perf_counter()
        if self.grounding.strict and decision is None:
            text, problems = enforce(completion.text, retrieval.bundle, question)
            grounding = {
                "version": GROUNDING_VERSION,
                "problems": problems,
                "original": completion.text if problems else None,
            }
        citations = tuple(dict.fromkeys(extract_citations(text)))
        citable = retrieval.bundle.citable_ids()
        return EngineAnswer(
            question=question,
            text=text,
            citations=citations,
            invalid_citations=tuple(c for c in citations if c not in citable),
            retrieval=retrieval,
            completion=completion,
            sources=tuple(cited_sources(retrieval.bundle, citations)),
            timings={
                "retrieve_s": round(retrieved - started, 3),
                "generate_s": round(finished - retrieved, 3),
                "total_s": round(finished - started, 3),
            },
            grounding=grounding,
            evidence=evidence,
            pitfalls=pitfall_report,
            lesson_review=lesson_report,
        )

    def _intercept(
        self, question: str, retrieval: Retrieval, completion: Completion
    ) -> tuple[Retrieval, Completion, dict[str, Any]]:
        """Revise ``completion`` while its code makes a known mistake (``[pitfalls]``).

        Returns the retrieval with the context the last answer was given (the
        hit pitfalls' facts added), the served completion and the report.
        """
        by_id = {p.id: p for p in self.catalogue}
        found: list[list[dict[str, Any]]] = []
        drafts: list[str] = []
        hits = detect(completion.text, self.catalogue)
        while hits and len(drafts) < self.pitfalls.max_revisions:
            found.append([h.to_dict() for h in hits])
            drafts.append(completion.text)
            items = list(retrieval.items)
            for hit in hits:
                items += [i for i in by_id[hit.pitfall].shown_items() if i not in items]
            bundle = ContextBundle.from_graph(self.retriever.store.subgraph(items), items)
            retrieval = replace(
                retrieval,
                bundle=bundle,
                context_tokens=self.retriever.count_tokens(serialize_context(bundle)),
            )
            completion = self.chat(build_revision_messages(question, bundle, completion.text, hits))
            hits = detect(completion.text, self.catalogue)
        report = {
            "version": PITFALLS_VERSION,
            "revision_format": REVISION_FORMAT_VERSION,
            "found": found,
            "drafts": drafts,
            "revisions": len(drafts),
            "remaining": [h.to_dict() for h in hits],
        }
        return retrieval, completion, report


def format_answer(result: EngineAnswer) -> str:
    """Human-readable answer: text, sources, context and citation problems."""
    lines = [result.text, ""]
    if result.evidence:
        lines.append(result.evidence["reason"])
    for source in result.sources:
        where = f" <{source['uri']}>" if source.get("uri") else ""
        lines.append(f"[{', '.join(source['cited_by'])}] {source['title']}{where}")
    lines.append(f"context: {', '.join(result.retrieval.items) or '(none)'}")
    if result.retrieval.rounds:
        lines.append(f"planning rounds: {len(result.retrieval.rounds)}")
    if result.invalid_citations:
        lines.append(f"citations not in the context: {', '.join(result.invalid_citations)}")
    if result.lesson_review:
        lines.append(
            f"lesson review: {result.lesson_review['outcome']} ({result.lesson_review['fix']})"
        )
    if result.pitfalls and result.pitfalls["revisions"]:
        names = sorted({h["name"] for hits in result.pitfalls["found"] for h in hits})
        lines.append(f"revised for known mistakes: {', '.join(names)}")
    if result.pitfalls and result.pitfalls["remaining"]:
        names = sorted({h["name"] for h in result.pitfalls["remaining"]})
        lines.append(f"known mistakes still in the code: {', '.join(names)}")
    if result.grounding and result.grounding.get("problems"):
        lines.append(f"refused, not grounded: {'; '.join(result.grounding['problems'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from ragdoll.config import ConfigError, add_override_argument, load_run_config
    from ragdoll.engine.service import SERVICE_ERRORS, open_service

    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.answer",
        description="Answer a question from the knowledge graph with the local model.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        if config.engine is None:
            raise ConfigError("answering needs an [engine] section")
        with open_service(config, verbose=args.verbose) as service:
            result = service.answer(args.question).answer
    except (*SERVICE_ERRORS, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_answer(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
