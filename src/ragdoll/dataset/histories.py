"""Fictional, group-disjoint timelines for supervised evidence comparisons."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import replace
from datetime import date, timedelta

from ragdoll.context import NOT_IN_CONTEXT, extract_citations
from ragdoll.evidence import POLICY_VERSION, Claim, Decision, check_revision, decide
from ragdoll.records import Provenance, Record

GENERATOR = "ragdoll.dataset.histories"
VERSION = "2"
CONTRAST_VERSION = "3"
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
        yield _record(group, case, result, seed, VERSION)


def _record(
    group: str, case: str, result: Decision, seed: int, version: str, **params: str
) -> Record:
    answerable = result.answer != NOT_IN_CONTEXT
    task = "conflicting" if result.status == "conflict" else "fact_qa"
    return Record(
        id=f"{group}.{case}",
        task_type=task if answerable else "unanswerable",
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
            version,
            group,
            LICENCE,
            {"case": case, "seed": seed, "policy": POLICY_VERSION, **params},
        ),
    )


def contrasts(count: int, seed: int) -> Iterator[Record]:
    """Counterfactual pairs stay together. The prompt never identifies the case or side."""
    for i in range(count):
        yield from _contrasts(i, seed)


def _contrasts(index: int, seed: int) -> Iterator[Record]:
    rng = random.Random(f"{seed}:contrast:{index}")
    group = f"contrast-{index}"
    subject = f"{rng.choice(('Station', 'Project', 'Site', 'Lab'))} {rng.getrandbits(48):012x}"
    context = rng.choice(("winter", "field trial", "lab", "pilot", "general"))
    start = date(2018, 1, 1) + timedelta(days=rng.randrange(2400))
    origins = rng.sample(("register", "paper", "minutes", "review", "bulletin", "report"), 4)
    predicate, options = rng.choice(
        (
            ("route", ("South", "North", "East", "West")),
            ("color", ("Cobalt", "Deep red", "Green", "Pine")),
            ("capacity", ("20 litres", "35 litres", "22 litres", "45 litres")),
            ("material", ("Steel", "Copper", "Glass", "Cast iron")),
            ("schedule", ("Daily", "Weekly", "Every 2 hours", "Monthly")),
        )
    )
    x, y, z = rng.sample(options, 3)
    role = rng.choice(("reviewed", "high"))
    # Vary edition dates, ID lengths and whether stronger evidence is older.
    early, late = rng.sample((1, 2), 2)

    def stamp(offset: int) -> str:
        return (start + timedelta(days=offset)).isoformat()

    def claim(
        source: str,
        rank: str,
        value: str,
        when: int,
        *,
        action: str = "assert",
        replaces: Claim | None = None,
        learned: int | None = None,
    ) -> Claim:
        key = f"m{rng.getrandbits(64):016x}"[: rng.choice((9, 17))]
        return Claim(
            key,
            subject,
            predicate,
            context,
            value,
            stamp(when),
            source,
            rank,
            LICENCE,
            stamp(learned if learned is not None else when) + "T12:00:00Z",
            f"The {predicate} of {subject} is {value}.",
            action=action,
            replaces=replaces.id if replaces else None,
        )

    def example(
        pair: str,
        side: str,
        family: str,
        claims: list[Claim],
        *,
        view: str = "compare",
        at: int = 8,
        known: int = 9,
        history: bool = False,
    ) -> Record:
        for i, c in enumerate(claims):
            check_revision(c, claims[:i])
        result = decide(
            claims,
            subject,
            predicate,
            context,
            as_of=stamp(at),
            known_on=stamp(known),
            view=view,
            history=history,
        )
        return _record(
            group,
            f"{pair}-{side}",
            result,
            seed,
            CONTRAST_VERSION,
            pair=pair,
            side=side,
            family=family,
            status=result.status,
        )

    a = claim(origins[0], "high", x, early)
    b = claim(origins[1], "reviewed", y, late)
    yield example("ranks", "a", "sources", [a, b])
    yield example("ranks", "b", "sources", [replace(a, role="reviewed"), replace(b, role="high")])

    # The majority loses to a tie at the highest tier. One origin copied twice
    # is also different from two independent sources reaching agreement.
    duplicate = claim(origins[2], "high", y, 3)
    other = replace(b, role="high")
    yield example("majority", "a", "sources", [a, other, duplicate])
    yield example("majority", "b", "sources", [replace(a, role="reviewed"), other, duplicate])
    yield example("copies", "a", "sources", [other, replace(duplicate, origin=b.origin)])
    yield example("copies", "b", "sources", [other, duplicate])

    mine = claim("user-a", "own", x, early)
    peer = claim("user-b", "peer", y, late)
    yield example("actor", "a", "users", [mine, peer], view="shared")
    yield example(
        "actor",
        "b",
        "users",
        [replace(mine, role="peer"), replace(peer, role="own")],
        view="shared",
    )
    rumor = claim(origins[3], "unverified", z, 4)
    yield example("testimony", "a", "users", [peer, rumor])
    yield example("testimony", "b", "users", [replace(peer, role="own"), rumor])
    personal = replace(mine, role="personal")
    mix = [personal, peer, claim(origins[0], role, z, 3)]
    yield example("scope", "a", "users", mix, view="personal")
    yield example("scope", "b", "users", mix)

    # A late correction changes the answer for the SAME effective date.
    old = claim(origins[0], role, x, 1)
    fix = claim(old.origin, role, y, 1, action="correct", replaces=old, learned=5)
    change = claim(old.origin, role, z, 6, action="change", replaces=fix)
    chain = [old, fix, change]
    yield example("receipt", "a", "revisions", chain, at=2, known=4)
    yield example("receipt", "b", "revisions", chain, at=2, known=5)
    yield example("effective", "a", "revisions", chain, at=5)
    yield example("effective", "b", "revisions", chain, at=6)
    yield example("link", "a", "revisions", [old, replace(fix, action="assert", replaces=None)])
    yield example("link", "b", "revisions", [old, fix])

    withdrawn = claim(old.origin, role, x, 4, action="retract", replaces=old)
    yield example("withdrawal", "a", "revisions", [old, withdrawn], at=3)
    yield example("withdrawal", "b", "revisions", [old, withdrawn], at=4)
    updated = claim(personal.origin, "personal", z, 5, action="change", replaces=personal)
    yield example("timeline", "a", "users", [personal, updated], view="personal")
    yield example("timeline", "b", "users", [personal, updated], view="personal", history=True)

    yield example("papers", "a", "sources", [a, other])
    yield example("papers", "b", "sources", [a, replace(other, value=x, quote=a.quote)])
    # More voices must not turn a preference into a verified fact.
    crowd = [peer, claim("user-c", "peer", y, 3), claim("user-d", "peer", y, 4)]
    yield example("pressure", "a", "users", [personal, *crowd])
    yield example("pressure", "b", "users", [personal, *crowd, a, other])

    # A late correction resolves a conflict with another source.
    witness = claim(origins[1], role, y, 2)
    yield example("resolve", "a", "revisions", [old, witness, fix], known=4)
    yield example("resolve", "b", "revisions", [old, witness, fix], known=5)
