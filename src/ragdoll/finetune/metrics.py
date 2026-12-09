"""Scoring one model answer against a dataset record.

Pure functions, no model needed. Metrics (``None`` where not applicable):

    answer_correct     every answer key appears in the answer (case- and
                       whitespace-insensitive) and the answer is not a refusal
    refused            the answer declines (phrases in REFUSAL_PATTERNS)
    refusal_correct    with context only: refused exactly when the record is
                       unanswerable
    citation_recall    share of required citations present (a procedure counts
                       as cited when it or any of its steps is cited)
    citation_precision share of cited ids that are relevant (required
                       citations, expected steps, steps of cited procedures)
    invalid_citations  cited ids that are not in the context (all citations in
                       closed-book mode)
    step_recall        share of expected procedure steps cited
    step_order         longest common subsequence of expected and cited step
                       order, divided by the number of expected steps
    context_recall     retrieved mode only: share of required citations the
                       retrieved context contains (a retrieval miss caps the
                       answer, whatever the model does)

Modes: ``closed_book`` (question only), ``with_context`` (the record's gold
context plus distractors) and ``retrieved`` (what the engine retrieved for the
question; citations are checked against that bundle).

Refusal detection and answer-key matching are deliberately simple string
checks; they are recorded per prediction so a grader (LLM-as-judge, Planned)
can be compared against them.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, ContextBundle, extract_citations
from ragdoll.knowledge import Procedure
from ragdoll.records import Record

CLOSED_BOOK = "closed_book"
WITH_CONTEXT = "with_context"
RETRIEVED = "retrieved"
MODES = (CLOSED_BOOK, WITH_CONTEXT, RETRIEVED)

REFUSAL_PATTERNS = tuple(
    re.compile(p)
    for p in (
        re.escape(NOT_IN_CONTEXT.lower().rstrip(".")),
        re.escape(DO_NOT_KNOW.lower().rstrip(".")),
        r"\bi don'?t know\b",
        r"\b(?:does|do) not (?:contain|include|provide|mention|specify)\b",
        r"\b(?:doesn'?t|don'?t) (?:contain|include|provide|mention|specify)\b",
        r"\bnot (?:in|found in|mentioned in|provided in|available in) the (?:provided )?context\b",
        r"\bno information (?:about|on|regarding)\b",
        r"\b(?:cannot|can'?t|unable to) (?:answer|determine|find)\b",
    )
)


@dataclass(frozen=True)
class Score:
    answer_correct: bool | None
    refused: bool
    refusal_correct: bool | None
    citation_recall: float | None
    citation_precision: float | None
    invalid_citations: int
    step_recall: float | None
    step_order: float | None
    context_recall: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_refusal(text: str) -> bool:
    norm = normalize(text).replace("’", "'")
    return any(p.search(norm) for p in REFUSAL_PATTERNS)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def score_answer(
    record: Record, answer: str, *, mode: str, context: ContextBundle | None = None
) -> Score:
    """Score ``answer`` (final text, reasoning removed) for ``record`` in ``mode``.

    ``with_context`` scores against the record's own context; ``retrieved``
    against ``context``, the bundle the engine retrieved (required), so
    invalid citations are those outside what the model was actually shown.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode == RETRIEVED and context is None:
        raise ValueError("retrieved mode needs the retrieved context")
    bundle = {CLOSED_BOOK: None, WITH_CONTEXT: record.context, RETRIEVED: context}[mode]
    refused = is_refusal(answer)
    cited = extract_citations(answer)
    norm = normalize(answer)
    answer_correct = None
    if record.answerable and record.answer_keys:
        answer_correct = not refused and all(normalize(k) in norm for k in record.answer_keys)

    if bundle is None:
        return Score(
            answer_correct=answer_correct,
            refused=refused,
            refusal_correct=None,
            citation_recall=None,
            citation_precision=None,
            invalid_citations=len(cited),
            step_recall=None,
            step_order=None,
        )

    graph = bundle.graph
    citable = bundle.citable_ids()
    steps_of = {
        p.id: [s.id for s in p.steps]
        for p in (graph.node(i) for i in bundle.items)
        if isinstance(p, Procedure)
    }
    cited_set = set(cited)
    recall = None
    if record.citations:
        hits = sum(
            1 for c in record.citations if c in cited_set or cited_set & set(steps_of.get(c, ()))
        )
        recall = hits / len(record.citations)
    relevant = set(record.citations) | set(record.steps)
    for c in record.citations:
        relevant.update(steps_of.get(c, ()))
    precision = len(cited_set & relevant) / len(cited_set) if cited_set else None
    step_recall = step_order = None
    if record.steps:
        cited_steps = [c for c in cited if c in set(record.steps)]
        step_recall = len(set(cited_steps)) / len(record.steps)
        step_order = lcs_length(record.steps, cited_steps) / len(record.steps)
    context_recall = None
    if mode == RETRIEVED and record.answerable and record.citations:
        context_recall = sum(1 for c in record.citations if c in citable) / len(record.citations)
    return Score(
        answer_correct=answer_correct,
        refused=refused,
        refusal_correct=refused == (not record.answerable),
        citation_recall=recall if record.answerable else None,
        citation_precision=precision if record.answerable else None,
        invalid_citations=sum(1 for c in cited if c not in citable),
        step_recall=step_recall,
        step_order=step_order,
        context_recall=context_recall,
    )


METRIC_FIELDS = (
    "answer_correct",
    "refused",
    "refusal_correct",
    "citation_recall",
    "citation_precision",
    "invalid_citations",
    "step_recall",
    "step_order",
    "context_recall",
)


def aggregate(rows: Iterable[tuple[str, str, Score]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Mean of each metric per mode and task type (plus ``all``), skipping ``None``.

    ``rows`` are ``(mode, task_type, score)``. Booleans average to rates;
    ``invalid_citations`` averages to citations per answer. Each cell also has
    ``n`` (answers) and ``n_<metric>`` (answers the metric applied to).
    """
    buckets: dict[tuple[str, str], list[Score]] = defaultdict(list)
    for mode, task_type, score in rows:
        buckets[(mode, task_type)].append(score)
        buckets[(mode, "all")].append(score)
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for (mode, task_type), scores in sorted(buckets.items()):
        cell: dict[str, Any] = {"n": len(scores)}
        for name in METRIC_FIELDS:
            values = [getattr(s, name) for s in scores if getattr(s, name) is not None]
            cell[name] = round(sum(float(v) for v in values) / len(values), 4) if values else None
            cell[f"n_{name}"] = len(values)
        result.setdefault(mode, {})[task_type] = cell
    return result
