"""Dated assertions and the common training and serving policy for a single topic."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time

from ragdoll.context import NOT_IN_CONTEXT, ContextBundle
from ragdoll.knowledge import Chunk, KnowledgeGraph, Source

POLICY_VERSION = "2"
# Only server policy assigns these roles. Other users' testimony is never a vote.
PRIORITY = {"high": 4, "reviewed": 3, "personal": 2, "own": 2, "peer": 1, "unverified": 1}


@dataclass(frozen=True)
class Claim:
    id: str
    subject: str
    predicate: str
    context: str
    value: str
    effective: str
    origin: str
    role: str
    licence: str
    recorded: str
    quote: str
    uri: str | None = None
    action: str = "assert"
    replaces: str | None = None

    @property
    def topic(self) -> tuple[str, str, str]:
        return self.subject.casefold(), self.predicate.casefold(), self.context.casefold()

    def description(self) -> str:
        # Keep original quotations out of instruction text. They remain available for audit.
        revision = f" {self.replaces}" if self.replaces else ""
        return (
            f"{self.subject} | {self.predicate} | {self.context} | effective {self.effective} "
            f"| recorded {self.recorded} | {self.action}{revision} | "
            f"{json.dumps(self.value, ensure_ascii=False)}"
        )


@dataclass(frozen=True)
class Decision:
    status: str
    question: str
    bundle: ContextBundle
    answer: str
    evidence: tuple[Claim, ...]
    active: tuple[str, ...]
    preferred: str | None
    basis: tuple[str, ...]

    @property
    def reason(self) -> str:
        if self.status == "unknown":
            return "No active claim matches the requested context and dates."
        if self.status == "unverified":
            return "Only peer or unverified reports are available. No value was selected."
        if self.status == "conflict":
            return "The highest-priority sources disagree. No value was selected."
        role = next(c.role for c in self.evidence if c.id in self.basis)
        if role in {"personal", "own"}:
            return "Your account takes precedence over peers. It is a personal report."
        if self.status == "corroborated":
            return "Distinct source origins at the highest applicable priority agree."
        if self.status == "disputed":
            label = "High-priority" if role == "high" else "Reviewed"
            return f"{label} sources take precedence. Lower-priority reports disagree."
        return f"The highest applicable priority is {role}. No other active value conflicts."


def instant(value: str, *, end: bool = False) -> datetime:
    """Dates start at midnight when asserted and include the whole day when queried."""
    if isinstance(value, str):
        if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
            return datetime.combine(date.fromisoformat(value), time.max if end else time.min, UTC)
        if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", value):
            return datetime.fromisoformat(value)
    raise ValueError("expected YYYY-MM-DD or a UTC timestamp")


def _order(claim: Claim) -> tuple[datetime, datetime, str]:
    return instant(claim.effective), instant(claim.recorded), claim.id


def check_revision(claim: Claim, prior: list[Claim]) -> None:
    """Only explicit revisions in the same source stream may retire a claim."""
    effective = instant(claim.effective)
    if claim.role not in PRIORITY:
        raise ValueError("unknown source role")
    if claim.action == "assert" and claim.replaces is None:
        return
    if claim.action not in {"change", "correct", "retract"} or not claim.replaces:
        raise ValueError("a revision needs an action and a previous claim id")
    old = next((c for c in prior if c.id == claim.replaces), None)
    if (
        old is None
        or old.topic != claim.topic
        or old.role != claim.role
        or old.origin != claim.origin
        or old.action == "retract"
        or any(c.replaces == old.id for c in prior)
    ):
        raise ValueError("revision must reference a live claim from this topic and origin")
    if claim.action == "retract" and claim.value != old.value:
        raise ValueError("a retraction must name the withdrawn value")
    if effective < instant(old.effective) or (
        claim.action == "correct" and effective != instant(old.effective)
    ):
        raise ValueError("corrections keep the original date, changes cannot precede it")


def decide(
    claims: list[Claim],
    subject: str,
    predicate: str,
    context: str,
    *,
    as_of: str,
    known_on: str,
    view: str = "shared",
    history: bool = False,
) -> Decision:
    """Compare all visible assertions. Neither repetition nor recency breaks a tie."""
    at = instant(as_of, end=True)
    known = instant(known_on, end=True)
    if view not in ("personal", "shared", "compare"):
        raise ValueError("choose personal, shared or compare")
    topic = subject.casefold(), predicate.casefold(), context.casefold()
    visible = sorted(
        (
            c
            for c in claims
            if c.topic == topic
            and instant(c.recorded) <= known
            and instant(c.effective) <= at
            and (
                view == "compare"
                or (view == "personal" and c.role in {"personal", "own"})
                or (view == "shared" and c.role != "personal")
            )
        ),
        key=_order,
    )
    retired = {c.replaces for c in visible}
    live = [c for c in visible if c.id not in retired and c.action != "retract"]
    rank = max((PRIORITY[c.role] for c in live), default=0)
    basis = [c for c in live if PRIORITY[c.role] == rank and rank > 1]
    values = {c.value for c in basis}
    if not live:
        status = "unknown"
    elif not basis:
        status = "unverified"
    elif len(values) > 1:
        status = "conflict"
    elif any(c.value not in values for c in live):
        status = "disputed"
    elif len({c.origin for c in basis}) > 1:
        status = "corroborated"
    else:
        status = "reported"
    preferred = next(iter(values)) if len(values) == 1 else None
    question = (
        f"{'Trace' if history else 'Assess'} the {predicate} of {subject} in {context} "
        f"as of {as_of}, known on {known_on} ({view}). "
        "Report the status and cite each value. Prefer high, then reviewed, then your own reports. "
        "Peer and unverified reports cannot decide. Leave ties unresolved."
    )
    graph = KnowledgeGraph(
        "evidence",
        POLICY_VERSION,
        sources=tuple(
            Source(f"src-{c.id}", f"{c.role} / {c.origin}", c.licence, c.uri) for c in visible
        ),
        chunks=tuple(Chunk(c.id, f"src-{c.id}", c.description()) for c in visible),
    )
    bundle = ContextBundle(graph, tuple(c.id for c in visible))
    lines = []
    ordered = sorted(live, key=lambda c: -PRIORITY[c.role])
    for c in visible if history else ordered:
        when = f"{c.effective} {c.action} " if history else ""
        lines.append(f"{when}{c.role} {json.dumps(c.value, ensure_ascii=False)} [{c.id}]")
    verdict = status.capitalize()
    if preferred is not None and status == "disputed":
        verdict += f" (preferred {json.dumps(preferred, ensure_ascii=False)})"
    answer = f"{verdict}. " + ". ".join(lines) + "." if lines else NOT_IN_CONTEXT
    return Decision(
        status,
        question,
        bundle,
        answer,
        tuple(visible),
        tuple(c.id for c in live),
        preferred,
        tuple(c.id for c in basis),
    )
