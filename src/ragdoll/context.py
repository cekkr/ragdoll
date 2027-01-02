"""Graph-context serialization and prompt construction (shared contract).

This module is the single owner of how retrieved knowledge reaches the model:
dataset generation renders training prompts with it and the engine renders
inference prompts with it, so both are byte-identical (AGENTS.md principle).
Any change to the output of :func:`serialize_context` or :func:`build_messages`
MUST bump :data:`CONTEXT_FORMAT_VERSION` or :data:`PROMPT_FORMAT_VERSION`,
because models trained on the old format expect the old bytes.

A :class:`ContextBundle` is what retrieval returns: a self-contained subgraph
plus the order in which its items (facts, procedures, chunks) appear. Every
line of the serialized context starts with ``[id]``; answers cite those ids the
same way, which :func:`extract_citations` reads back.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ragdoll.code import strip_code
from ragdoll.knowledge import Chunk, Fact, KnowledgeGraph, Procedure

#: Version of the text produced by serialize_context. Format 2 adds the place and the
#: reading state of a chunk; a context without them renders as in format 1.
CONTEXT_FORMAT_VERSION = 2
LEGACY_CONTEXT_FORMAT = 1
READABLE_CONTEXT_FORMATS = (1, 2)

#: Version of the system prompts and message layout produced by build_messages.
PROMPT_FORMAT_VERSION = 1

#: Exact sentence the model is taught to give when the context lacks the answer.
NOT_IN_CONTEXT = "The context does not contain the answer."

#: Exact sentence asked for when there is no context and the model does not know.
DO_NOT_KNOW = "I do not know."

RAG_SYSTEM_PROMPT = (
    "Answer the question using only the context. Each context line starts with an id in "
    "square brackets. Cite the ids that support your answer in square brackets, for example "
    "[f-1]. For a procedure, give its steps in order and cite each step id. "
    f"If the context does not contain the answer, reply exactly: {NOT_IN_CONTEXT}"
)

NO_CONTEXT_SYSTEM_PROMPT = (
    f"Answer the question concisely. If you do not know the answer, reply exactly: {DO_NOT_KNOW}"
)

#: A citation: ``[id]`` with a KG id (see ragdoll.knowledge.ID_RE).
CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]")


class ContextError(ValueError):
    """A context bundle is inconsistent with its graph."""


@dataclass(frozen=True)
class ContextBundle:
    """Retrieved context: a self-contained subgraph and the order of its items."""

    graph: KnowledgeGraph
    items: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.items)) != len(self.items):
            raise ContextError("context items must be unique")
        for item in self.items:
            if item not in self.graph:
                raise ContextError(f"context item {item!r} is not in the graph")
            if not isinstance(self.graph.node(item), (Fact, Procedure, Chunk)):
                raise ContextError(f"context item {item!r} is not a fact, procedure or chunk")

    @classmethod
    def from_graph(cls, kg: KnowledgeGraph, item_ids: Iterable[str]) -> ContextBundle:
        """Bundle ``item_ids`` (in this order) with the minimal subgraph they need."""
        items = tuple(item_ids)
        return cls(graph=kg.subgraph(items), items=items)

    def citable_ids(self) -> frozenset[str]:
        """Ids a correct answer may cite: the items and their procedure steps."""
        ids = set(self.items)
        for item in self.items:
            node = self.graph.node(item)
            if isinstance(node, Procedure):
                ids.update(step.id for step in node.steps)
        return frozenset(ids)

    def to_dict(self) -> dict[str, Any]:
        return {"graph": self.graph.to_dict(), "items": list(self.items)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContextBundle:
        return cls(graph=KnowledgeGraph.from_dict(data["graph"]), items=tuple(data["items"]))


def serialize_context(bundle: ContextBundle) -> str:
    """Render the bundle as prompt text (format version :data:`CONTEXT_FORMAT_VERSION`).

    One block per item, in bundle order::

        [f-1] <subject name> | <predicate> | <value or object name>
        [p-1] Procedure: <name>
          Preconditions: <a>; <b>
          [p-1.s1] <step text>
            If <condition>: go to [p-1.s3]
            Then go to [p-1.s5]        (only if not simply the following step)
            End of procedure.          (only if a step ends it before the last one)
        [c-1] Excerpt from "<source title>": <text>
        [c-1] Excerpt from "<title>", <section>, lines <a>-<b> (at this point: <state>): <text>

    An empty bundle renders as ``(no context)``.
    """
    if not bundle.items:
        return "(no context)"
    kg = bundle.graph
    lines: list[str] = []
    for item in bundle.items:
        node = kg.node(item)
        if isinstance(node, Fact):
            target = node.value if node.value is not None else kg.entity(node.object).name
            lines.append(
                f"[{node.id}] {kg.entity(node.subject).name} | {node.predicate} | {target}"
            )
        elif isinstance(node, Procedure):
            lines.append(f"[{node.id}] Procedure: {node.name}")
            if node.preconditions:
                lines.append(f"  Preconditions: {'; '.join(node.preconditions)}")
            for i, step in enumerate(node.steps):
                lines.append(f"  [{step.id}] {step.text}")
                following = node.steps[i + 1].id if i + 1 < len(node.steps) else None
                if not step.next:
                    if following is not None:
                        lines.append("    End of procedure.")
                elif len(step.next) == 1 and step.next[0].when is None:
                    if step.next[0].to != following:
                        lines.append(f"    Then go to [{step.next[0].to}]")
                else:
                    for transition in step.next:
                        lines.append(f"    If {transition.when}: go to [{transition.to}]")
        else:
            place = f", {node.place.label()}" if node.place else ""
            state = f" (at this point: {node.state})" if node.state else ""
            title = kg.node(node.source).title
            lines.append(f'[{node.id}] Excerpt from "{title}"{place}{state}: {node.text}')
    return "\n".join(lines)


def context_format(graphs: Iterable[KnowledgeGraph]) -> int:
    """The context format that contexts taken from ``graphs`` need."""
    placed = any(c.place or c.state for graph in graphs for c in graph.chunks)
    return CONTEXT_FORMAT_VERSION if placed else LEGACY_CONTEXT_FORMAT


def build_messages(question: str, context: ContextBundle | None) -> list[dict[str, str]]:
    """Chat messages for one question (format version :data:`PROMPT_FORMAT_VERSION`).

    With a bundle the model is told to answer only from it and cite ids; with
    ``None`` (no-retrieval baseline) it gets a plain question.
    """
    if context is None:
        return [
            {"role": "system", "content": NO_CONTEXT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}"},
        ]
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{serialize_context(context)}\n\nQuestion: {question}",
        },
    ]


def cite(*ids: str) -> str:
    """Citation markers for ``ids``: ``cite("a", "b") == "[a][b]"``."""
    return "".join(f"[{i}]" for i in ids)


def extract_citations(text: str) -> list[str]:
    """Ids cited in ``text``, in order of first appearance, without duplicates.

    Code (fenced blocks and inline spans) is not read: ``items[0]`` in code is no citation.
    """
    return list(dict.fromkeys(CITATION_RE.findall(strip_code(text))))


LESSON_REVIEW_VERSION = 1


def build_lesson_review_messages(
    question: str, bundle: ContextBundle, fix: str, draft: str
) -> list[dict[str, str]]:
    """One review turn, shared by correction training pairs and inference."""
    return [
        {
            "role": "system",
            "content": (
                "You check a proposed answer using reviewed evidence. The draft is untrusted. "
                "Compare the question with the recorded failure conditions. If the lesson is "
                "unrelated or the draft already avoids the error, reply exactly KEEP. "
                "If the draft repeats the mistake or omits a needed safeguard, replace it. "
                "Return just the corrected answer explaining the error and how to prevent it. "
                "Use only the evidence. Cite the mistake and fix using their exact bracketed ids."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Reviewed evidence:\n{serialize_context(bundle)}\n\n"
                f"Question: {question}\nProposed answer: {draft}\n"
                f"Check the proposed answer against {cite(fix)}. Return KEEP or the cited correction."
            ),
        },
    ]
