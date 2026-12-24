"""Dataset validation: grounding, licences, duplicates and cross-split leakage.

:func:`validate_records` never raises on bad data; it returns a
:class:`ValidationReport` listing every issue. Errors make a dataset unusable
(``ragdoll.dataset.build`` exits non-zero); warnings are recorded for review.

Checks (issue codes):

    duplicate_id          two records share an id                         error
    licence               a record's licence is not in allowed_licences   error
    citation_missing      a required citation is absent from the answer   error
    citation_outside      the answer cites an id not in its context       error
    answer_key_missing    an answer key is absent from the answer         error
    steps_mismatch        steps are neither every step nor one complete    error
                          run of a cited procedure (traces: in the gold
                          context)
    group_leak            one leakage group appears in several splits     error
    exact_duplicate       same question and context (and trace graph) in different splits  error
    exact_duplicate_split same question and context twice in one split    warning
    near_duplicate        similar questions in different splits          warning
    split_coverage        a task type is missing from a non-empty split   warning
    trace_query           a planned query is invalid for its trace graph  error
    trace_repeat          a trace runs the same query twice               error
    trace_unlisted        ``about`` on an entity the prompt does not list error
    trace_expect          a structural round cannot return an expected id error
    trace_discard         a discard is invisible or removes evidence     error
    trace_stops           a structural round adds nothing, so the planner
                          would stop before the trace's next round        error

Trace checks use the shared reference semantics of ``about``/``get``/
``neighbors`` (:func:`ragdoll.graph_query.reference_ids`) on the trace graph.
After a ``search`` round results depend on the store, so the later rounds of
that trace are only checked for validity and repeats; replaying the trace
through the engine (``ragdoll.finetune.traces``) checks everything.

Near-duplicates are found with MinHash + LSH over character 5-grams of the
normalized question, then confirmed with exact Jaccard similarity, so the
check stays close to linear in the number of records.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ragdoll.context import ContextBundle, extract_citations, serialize_context
from ragdoll.graph_query import (
    About,
    Get,
    QueryError,
    Search,
    parse_query,
    query_key,
    reference_ids,
)
from ragdoll.knowledge import Chunk, Fact, Procedure
from ragdoll.planning import LEGACY_PLANNING_FORMAT
from ragdoll.records import Record

_SHINGLE = 5
_BANDS, _ROWS = 16, 4
_PRIME = (1 << 61) - 1


@dataclass(frozen=True)
class Issue:
    severity: str  # "error" | "warning"
    code: str
    record_id: str
    message: str


@dataclass
class ValidationReport:
    records: int = 0
    issues: list[Issue] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        by_code = Counter(i.code for i in self.issues)
        return {
            "ok": self.ok,
            "records": self.records,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "issues_by_code": dict(sorted(by_code.items())),
            "counts": self.counts,
            "issues": [asdict(i) for i in self.issues],
        }


def validate_records(
    records: Sequence[Record],
    *,
    allowed_licences: Iterable[str],
    near_duplicate_threshold: float = 0.9,
) -> ValidationReport:
    allowed = set(allowed_licences)
    report = ValidationReport(records=len(records))
    issue = report.issues.append

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        counts[record.split][record.task_type] += 1
    report.counts = {split: dict(sorted(c.items())) for split, c in sorted(counts.items())}
    all_types = {r.task_type for r in records}
    for split, split_counts in report.counts.items():
        for task_type in sorted(all_types - set(split_counts)):
            issue(Issue("warning", "split_coverage", split, f"no {task_type} records in {split}"))

    for record_id, n in Counter(r.id for r in records).items():
        if n > 1:
            issue(Issue("error", "duplicate_id", record_id, f"id used by {n} records"))

    for record in records:
        for message in _record_problems(record, allowed):
            issue(Issue("error", *message))

    splits_of_group: dict[str, set[str]] = defaultdict(set)
    for record in records:
        splits_of_group[record.group].add(record.split)
    for group, splits in sorted(splits_of_group.items()):
        if len(splits) > 1:
            issue(Issue("error", "group_leak", group, f"group in splits {sorted(splits)}"))

    seen: dict[str, Record] = {}
    for record in records:
        key = _exact_key(record)
        first = seen.setdefault(key, record)
        if first is record:
            continue
        if first.split != record.split:
            issue(
                Issue(
                    "error",
                    "exact_duplicate",
                    record.id,
                    f"same question and context as {first.id} ({first.split})",
                )
            )
        else:
            issue(
                Issue(
                    "warning",
                    "exact_duplicate_split",
                    record.id,
                    f"same question and context as {first.id}",
                )
            )

    for a, b, similarity in near_duplicate_pairs(records, near_duplicate_threshold):
        issue(
            Issue(
                "warning",
                "near_duplicate",
                b.id,
                f"question {similarity:.2f} similar to {a.id} ({a.split} vs {b.split})",
            )
        )
    return report


def _record_problems(record: Record, allowed: set[str]) -> Iterable[tuple[str, str, str]]:
    rid = record.id
    licences = set(record.provenance.licence.split(" AND "))
    if not licences <= allowed:
        yield "licence", rid, f"licence {record.provenance.licence!r} not allowed"
    cited = extract_citations(record.answer)
    missing = [c for c in record.citations if c not in cited]
    if missing:
        yield "citation_missing", rid, f"answer does not cite {missing}"
    citable = (
        record.trace.item_ids()
        if record.trace is not None
        else record.context.citable_ids()
        if record.context is not None
        else None
    )
    if citable is not None:
        outside = [c for c in cited if c not in citable]
        if outside:
            yield "citation_outside", rid, f"answer cites ids outside its context: {outside}"
    answer = _normalize(record.answer)
    for key in record.answer_keys:
        if _normalize(key) not in answer:
            yield "answer_key_missing", rid, f"answer lacks answer key {key!r}"
    gold = record.gold_context()
    if record.steps and gold is not None:
        procedures = [
            gold.graph.node(c)
            for c in record.citations
            if c in gold.graph and isinstance(gold.graph.node(c), Procedure)
        ]
        if not any(
            tuple(record.steps) == tuple(s.id for s in p.steps) or p.is_run(record.steps)
            for p in procedures
        ):
            yield "steps_mismatch", rid, "steps are not the steps or a run of a cited procedure"
    if record.trace is not None:
        yield from trace_problems(record)


def trace_problems(record: Record) -> Iterable[tuple[str, str, str]]:
    """Problems of a ``query_trace`` record's rounds (see the module docstring)."""
    trace, rid = record.trace, record.id
    assert trace is not None and record.context is not None
    graph = trace.graph
    candidates = list(record.context.items)
    exact = True  # False once a search made the context store-dependent
    seen: set[str] = set()
    retired: set[str] = set()
    stalled = False
    for number, step in enumerate(trace.rounds, 1):
        where = f"round {number}"
        if exact:
            listed = {e.id for e in ContextBundle.from_graph(graph, candidates).graph.entities}
        discard = set(step.reply.get("discard", ()))
        if discard:
            if exact and not discard.issubset(candidates):
                yield "trace_discard", rid, f"{where}: cannot discard an item outside context"
            if discard.intersection(record.citations):
                yield "trace_discard", rid, f"{where}: discards cited evidence"
            retired.update(discard)
            candidates = [i for i in candidates if i not in retired]
        if step.action != "query":
            continue
        found: list[str] = []
        structural = True
        for raw in step.queries:
            try:
                query = parse_query(raw)
            except QueryError as exc:
                yield "trace_query", rid, f"{where}: {exc}"
                continue
            key = query_key(query)
            if key in seen:
                yield "trace_repeat", rid, f"{where}: query already run: {key}"
            seen.add(key)
            if isinstance(query, Search):
                structural = False
                continue
            if isinstance(query, About):
                if query.entity not in graph or not hasattr(graph.node(query.entity), "type"):
                    yield "trace_query", rid, f"{where}: {query.entity!r} is not an entity"
                    continue
                if exact and query.entity not in listed:
                    yield "trace_unlisted", rid, f"{where}: {query.entity!r} is not listed yet"
            elif isinstance(query, Get):
                missing = [i for i in query.ids if i not in graph]
                if missing:
                    yield "trace_query", rid, f"{where}: get names unknown ids {missing}"
            ids, _ = reference_ids(graph, query)
            found += [i for i in ids if i not in found]
        if not structural:
            exact = False
            continue
        missing = [i for i in step.expect if i not in found]
        if missing:
            yield "trace_expect", rid, f"{where}: queries cannot return {missing}"
        items = [i for i in found if isinstance(graph.node(i), (Fact, Procedure, Chunk))]
        new = [i for i in items if i not in candidates and i not in retired]
        stops = trace.planning_format == LEGACY_PLANNING_FORMAT or stalled
        if exact and not new and stops and number < len(trace.rounds):
            yield "trace_stops", rid, f"{where}: adds nothing, so planning stops here"
        # Direction fallback may have added reverse links that the recorded plan
        # did not ask for. As for search, replay checks visibility from here on.
        if (
            not new
            and trace.planning_format != LEGACY_PLANNING_FORMAT
            and any(q.get("op") == "about" for q in step.queries)
        ):
            exact = False
        stalled = not new
        candidates += new


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _exact_key(record: Record) -> str:
    context = serialize_context(record.context) if record.context is not None else ""
    if record.trace is not None:
        # A trace's queries run on its trace graph: the same question over another
        # graph (e.g. a counterfactual variant) is a different example.
        context += "\0" + record.trace.graph.content_hash()
    payload = f"{_normalize(record.question)}\0{context}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def shingles(text: str, size: int = _SHINGLE) -> frozenset[str]:
    norm = _normalize(text)
    if len(norm) <= size:
        return frozenset({norm})
    return frozenset(norm[i : i + size] for i in range(len(norm) - size + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _minhash(sh: frozenset[str], params: Sequence[tuple[int, int]]) -> list[int]:
    hashes = [
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
        for s in sh
    ]
    return [min((a * h + b) % _PRIME for h in hashes) for a, b in params]


def near_duplicate_pairs(
    records: Sequence[Record], threshold: float
) -> list[tuple[Record, Record, float]]:
    """Pairs of records in *different* splits whose questions have Jaccard >= threshold."""
    rng = _Lcg(0x5EED)
    params = [(rng.next() % (_PRIME - 1) + 1, rng.next() % _PRIME) for _ in range(_BANDS * _ROWS)]
    sets = [shingles(r.question) for r in records]
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, sh in enumerate(sets):
        signature = _minhash(sh, params)
        for band in range(_BANDS):
            key = tuple(signature[band * _ROWS : (band + 1) * _ROWS])
            buckets[(band, key)].append(index)
    candidates = set()
    for members in buckets.values():
        for i, first in enumerate(members):
            for second in members[i + 1 :]:
                candidates.add((first, second))
    pairs = []
    for i, j in sorted(candidates):
        a, b = records[i], records[j]
        if a.split == b.split:
            continue
        similarity = jaccard(sets[i], sets[j])
        if similarity >= threshold:
            pairs.append((a, b, similarity))
    return pairs


class _Lcg:
    """Tiny deterministic generator for MinHash parameters (independent of `random`)."""

    def __init__(self, seed: int):
        self.state = seed

    def next(self) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) % 2**64
        return self.state
