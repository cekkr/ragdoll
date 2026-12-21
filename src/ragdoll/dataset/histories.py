"""Fictional, group-disjoint timelines for supervised evidence comparisons."""

from __future__ import annotations

import random
from collections.abc import Iterator

from ragdoll.context import NOT_IN_CONTEXT, extract_citations
from ragdoll.evidence import POLICY_VERSION, Claim, check_revision, decide
from ragdoll.records import Provenance, Record

GENERATOR = "ragdoll.dataset.histories"
VERSION = "2"
LICENCE = "Apache-2.0"


def histories(count: int, seed: int) -> Iterator[Record]:
    for i in range(count):
        yield from _timeline(i, seed)


def _timeline(i: int, seed: int) -> Iterator[Record]:
    rng = random.Random(f"{seed}:history:{i}")
    group = f"history-{i}"
    name = f"Project {rng.getrandbits(44):011x}"
    predicate = rng.choice(("design", "route", "palette", "proposal"))
    first, second, third = rng.sample(("Amber", "Elm", "Quartz", "Pine", "Cobalt", "Rose"), 3)
    claims: list[Claim] = []

    def add(
        origin: str,
        role: str,
        month: int,
        value: str,
        action: str = "assert",
        previous: int | None = None,
        recorded: int | None = None,
    ) -> None:
        c = Claim(
            f"m{rng.getrandbits(32):08x}",
            name,
            predicate,
            "pilot",
            value,
            f"2025-{month:02d}-01",
            origin,
            role,
            LICENCE,
            f"2025-{recorded or month:02d}-01T00:00:00Z",
            f"{name} uses {value}.",
            action=action,
            replaces=None if previous is None else claims[previous].id,
        )
        check_revision(c, claims)
        claims.append(c)

    add("minutes", "reviewed", 2, first)
    add("minutes", "reviewed", 3, second, "change", 0)
    add("minutes", "reviewed", 3, third, "correct", 1, recorded=4)
    add("circular", "unverified", 5, first)
    add("register", "reviewed", 6, second)
    add("owner", "personal", 2, second)
    add("owner", "personal", 7, first, "change", 5)
    add("register", "reviewed", 8, third, "change", 4)
    add("circular", "unverified", 8, third, "change", 3)
    add("member-b", "peer", 1, first, recorded=8)
    add("member-a", "own", 1, third, recorded=9)
    add("journal", "high", 10, second)
    add("review", "high", 11, first)
    for case, month, known, view in (
        ("owner", 1, 9, "personal"),
        ("ranked", 10, 10, "compare"),
        ("opinion", 1, 8, "shared"),
        ("peer", 1, 9, "shared"),
        ("papers", 11, 11, "shared"),
        ("before", 2, 8, "shared"),
        ("then", 3, 3, "shared"),
        ("correction", 3, 4, "shared"),
        ("bias", 5, 5, "shared"),
        ("conflict", 6, 6, "shared"),
        ("compare", 5, 5, "compare"),
        ("history", 7, 7, "personal"),
        ("personal", 7, 7, "personal"),
        ("absent", 1, 8, "personal"),
        ("agreement", 8, 8, "shared"),
    ):
        result = decide(
            claims,
            name,
            predicate,
            "pilot",
            as_of=f"2025-{month:02d}-01",
            known_on=f"2025-{known:02d}-01",
            view=view,
            history=case == "history",
        )
        answerable = result.answer != NOT_IN_CONTEXT
        yield Record(
            id=f"{group}.{case}",
            task_type=(
                "conflicting"
                if result.status == "conflict"
                else "fact_qa"
                if answerable
                else "unanswerable"
            ),
            split="train",
            group=group,
            question=result.question,
            answer=result.answer,
            answerable=answerable,
            context=result.bundle,
            citations=tuple(extract_citations(result.answer)),
            answer_keys=(result.status,) if answerable else (),
            provenance=Provenance(
                GENERATOR,
                VERSION,
                group,
                LICENCE,
                {"case": case, "seed": seed, "policy": POLICY_VERSION},
            ),
        )
