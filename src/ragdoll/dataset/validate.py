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
    steps_mismatch        procedure steps differ from the cited procedure  error
    group_leak            one leakage group appears in several splits     error
    exact_duplicate       same question and context in different splits  error
    exact_duplicate_split same question and context twice in one split    warning
    near_duplicate        similar questions in different splits          warning
    split_coverage        a task type is missing from a non-empty split   warning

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

from ragdoll.context import extract_citations, serialize_context
from ragdoll.knowledge import Procedure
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
    if record.context is not None:
        outside = [c for c in cited if c not in record.context.citable_ids()]
        if outside:
            yield "citation_outside", rid, f"answer cites ids outside its context: {outside}"
    answer = _normalize(record.answer)
    for key in record.answer_keys:
        if _normalize(key) not in answer:
            yield "answer_key_missing", rid, f"answer lacks answer key {key!r}"
    if record.steps and record.context is not None:
        procedures = [
            record.context.graph.node(c)
            for c in record.citations
            if c in record.context.graph and isinstance(record.context.graph.node(c), Procedure)
        ]
        expected = [tuple(s.id for s in p.steps) for p in procedures]
        if tuple(record.steps) not in expected:
            yield "steps_mismatch", rid, "steps are not the step list of a cited procedure"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _exact_key(record: Record) -> str:
    context = serialize_context(record.context) if record.context is not None else ""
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
