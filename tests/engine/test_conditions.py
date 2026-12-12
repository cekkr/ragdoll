from __future__ import annotations

import pytest

from ragdoll.config import WorldsConfig
from ragdoll.dataset.worlds import generate_worlds_records
from ragdoll.engine.conditions import Constraint, Quantity, parse_constraint, parse_reading
from ragdoll.engine.query import Branch, QueryRunner
from ragdoll.engine.store import MemoryGraphStore


@pytest.mark.parametrize(
    ("text", "constraint"),
    [
        ("the pressure is above 5 kPa", Constraint("gt", 5, "kpa")),
        ("the pressure is 5 kPa or below", Constraint("le", 5, "kpa")),
        ("the pressure is not above 5 kPa", Constraint("le", 5, "kpa")),
        ("no less than 3 bar", Constraint("ge", 3, "bar")),
        ("fewer than 4", Constraint("lt", 4)),
        ("the level is 2.5 m or more", Constraint("ge", 2.5, "m")),
        ("the temperature is between 40 and 20 °C", Constraint("between", 20, "°c", 40)),
        ("the load exceeds 80 %", Constraint("gt", 80, "%")),
        ("it is below -3 °C", Constraint("lt", -3, "°c")),
        ("the seal is damaged", None),
        ("above 5 kPa and below 9 kPa", None),  # two comparisons: undecided
        ("Read the PS-4 sensor", None),
    ],
)
def test_parse_constraint(text, constraint):
    assert parse_constraint(text) == constraint


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        ("Pressure reads 3 kPa, below the limit", Quantity(3, "kpa")),
        ("The PS-4 reads 7 kPa now", Quantity(7, "kpa")),
        ("the gauge shows 12", Quantity(12)),
        ("3 kPa, then 3 kPa again", Quantity(3, "kpa")),
        ("pressure above 5 kPa", None),  # a threshold, not a reading
        ("between 3 and 5 kPa", None),
        ("3 kPa or 4 kPa", None),
        ("Pump P2 tripped", None),
    ],
)
def test_parse_reading(text, reading):
    assert parse_reading(text) == reading


def test_decide_needs_matching_units():
    assert Constraint("gt", 5, "kpa").decide(Quantity(6, "kpa")) is True
    assert Constraint("gt", 5, "kpa").decide(Quantity(5, "kpa")) is False
    assert Constraint("gt", 5, "kpa").decide(Quantity(6)) is True
    assert Constraint("gt", 5).decide(Quantity(6, "bar")) is True
    assert Constraint("gt", 5, "kpa").decide(Quantity(6, "bar")) is None
    assert Constraint("between", 2, "m", 4).decide(Quantity(4, "m")) is True


def test_branch_picks_the_run_of_every_world_procedure_question():
    """A world procedure question states a reading; ``branch`` finds the step its run takes."""
    records = generate_worlds_records(
        WorldsConfig(count=8, procedures=1.0, patterns=("procedure",)), seed=3
    )
    checked = 0
    for record in records:
        if record.trace is None or record.trace.pattern != "procedure":
            continue
        graph = record.trace.graph
        (procedure,) = [p for p in graph.procedures if p.id in record.citations]
        runner = QueryRunner(MemoryGraphStore(graph))
        result = runner.run(Branch(procedure=procedure.id, condition=record.question))
        assert len(result.ids) == 1 and result.ids[0] in record.steps, record.question
        checked += 1
    assert checked >= 8
