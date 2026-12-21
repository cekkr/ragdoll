from __future__ import annotations

from dataclasses import replace

import pytest

from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.evidence import Claim, check_revision, decide

FIRST = Claim(
    "a",
    "Station",
    "route",
    "winter",
    "East",
    "2024-01-01",
    "study",
    "high",
    "Apache-2.0",
    "2024-01-02T00:00:00Z",
    "East",
)


def result(*claims, as_of="2024-05-01", known_on="2024-05-01", **options):
    return decide(
        list(claims), "Station", "route", "winter", as_of=as_of, known_on=known_on, **options
    )


def test_late_correction_change_and_retraction():
    fix = replace(
        FIRST, id="b", value="West", action="correct", replaces="a", recorded="2024-03-01T10:00:00Z"
    )
    change = replace(
        fix, id="c", value="North", action="change", replaces="b", effective="2024-04-01"
    )
    drop = replace(change, id="d", action="retract", replaces="c", effective="2024-05-01")
    claims = [FIRST, fix, change, drop]
    for i, c in enumerate(claims):
        check_revision(c, claims[:i])
    then = result(*claims, known_on="2024-02-01")
    assert then.preferred == "East" and then.bundle.items == ("a",)
    assert result(*claims, as_of="2024-02-01").preferred == "West"
    assert result(*claims, as_of="2024-04-01").preferred == "North"
    assert result(*claims).answer == NOT_IN_CONTEXT
    timeline = result(*claims, history=True)
    assert timeline.status == "unknown"
    assert (
        timeline.answer.index("East")
        < timeline.answer.index("West")
        < timeline.answer.index("North")
    )
    assert "retract" in timeline.answer
    with pytest.raises(ValueError):
        check_revision(replace(fix, origin="other"), [FIRST])
    with pytest.raises(ValueError):
        check_revision(replace(fix, effective="2024-01-02"), [FIRST])


def test_authority_cannot_be_outvoted_or_break_a_real_tie():
    papers = [FIRST, replace(FIRST, id="b", origin="other")]
    assert result(*papers).status == "corroborated"
    duplicate = replace(FIRST, id="copy")
    assert result(FIRST, duplicate).status == "reported"
    dissent = replace(FIRST, id="c", origin="article", value="South")
    peers = [replace(dissent, origin=f"reader-{i}", id=f"p{i}", role="peer") for i in range(20)]
    assert result(*peers).preferred is None
    own = replace(dissent, id="own", role="personal", value="North")
    assert result(*peers, own, view="compare").preferred == "North"
    assert result(*papers, *peers, own, view="compare").preferred == "East"
    tie = result(*papers, *peers, dissent, own, view="compare")
    assert tie.status == "conflict" and tie.preferred is None
    assert set(tie.basis) == {"a", "b", "c"}
    assert result(*papers, own, view="personal").bundle.items == ("own",)
    assert result(replace(FIRST, context="summer")).answer == NOT_IN_CONTEXT
