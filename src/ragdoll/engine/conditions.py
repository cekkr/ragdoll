"""Numeric branch conditions: "the pressure is above 5 kPa" against "it reads 3 kPa".

A procedure's conditional transition (``Transition.when``) often states a
threshold. :func:`parse_constraint` reads one comparison from such a text — a
comparison word before the number ("above 5 kPa", "at most 3", "not less
than 2 bar"), an "or below"/"or more" after it ("5 kPa or below"), or
"between A and B" — into a :class:`Constraint`. :func:`parse_reading` reads the
value a ``branch`` condition states ("Pressure reads 3 kPa"): the one number in
it that no comparison word governs. A condition that is itself a threshold
("pressure above 5 kPa") has no reading and is matched by words alone.

:meth:`Constraint.decide` compares a reading with the constraint when their
units agree (case-insensitive; a side without a unit agrees with any unit) and
returns ``None`` when it cannot decide, so the caller falls back to words.
Numbers are decimal with an optional sign and ``.`` fraction; thousands
separators and unit conversion are not supported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Comparison words before a number, longest first within each meaning.
_PREFIX = (
    ("ge", ("not below", "not under", "not less than", "no less than", "at least")),
    ("le", ("not above", "not over", "not more than", "no more than", "at most", "up to")),
    (
        "gt",
        ("more than", "greater than", "higher than", "exceeding", "exceeds", "above", "over"),
    ),
    ("lt", ("less than", "lower than", "fewer than", "below", "under")),
)
#: Comparison words after a number (and its unit).
_SUFFIX = (
    ("le", ("or below", "or less", "or lower", "or under", "or fewer")),
    ("ge", ("or above", "or more", "or higher", "or over", "or greater")),
)
#: Every word of a comparison phrase (``ragdoll.engine.query`` leaves them out
#: when it compares what a condition is about).
COMPARISON_WORDS = frozenset(
    word for _, phrases in (*_PREFIX, *_SUFFIX) for phrase in phrases for word in phrase.split()
) | {"between"}
_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_UNIT = r"%|°\s?[a-z]+|[a-zµ]+(?:/[a-z]+)?"
#: Words that look like a unit after a number but are not one.
_NOT_UNITS = frozenset(
    [
        "or",
        "and",
        "to",
        "the",
        "a",
        "an",
        "is",
        "are",
        "at",
        "in",
        "on",
        "of",
        "for",
        "with",
        "now",
        "then",
        "than",
        "if",
        "when",
        "but",
        "so",
    ]
)
_QUANTITY_RE = re.compile(rf"(?<![\w.-])(?P<num>{_NUMBER})(?:\s*(?P<unit>{_UNIT}))?(?![\w])")

_OPS = {
    "gt": lambda x, a, b: x > a,
    "lt": lambda x, a, b: x < a,
    "ge": lambda x, a, b: x >= a,
    "le": lambda x, a, b: x <= a,
    "between": lambda x, a, b: a <= x <= b,
}


@dataclass(frozen=True)
class Quantity:
    """A number with an optional unit (lower-cased, inner spaces removed)."""

    value: float
    unit: str | None = None


@dataclass(frozen=True)
class Constraint:
    """``value op bound`` (``op`` in ``gt``, ``lt``, ``ge``, ``le``, ``between``)."""

    op: str
    bound: float
    unit: str | None = None
    upper: float | None = None

    def decide(self, reading: Quantity) -> bool | None:
        """Whether ``reading`` satisfies the constraint; ``None`` if the units differ."""
        if self.unit and reading.unit and self.unit != reading.unit:
            return None
        return _OPS[self.op](reading.value, self.bound, self.upper)


def _unit(raw: str | None) -> str | None:
    if raw is None:
        return None
    unit = re.sub(r"\s+", "", raw.lower())
    return None if unit in _NOT_UNITS else unit


def _quantities(text: str) -> list[tuple[int, int, Quantity]]:
    """``(start, end, quantity)`` of every number in ``text`` (lower-cased)."""
    found = []
    for match in _QUANTITY_RE.finditer(text):
        unit = _unit(match.group("unit"))
        end = match.end() if unit is not None else match.end("num")
        found.append((match.start(), end, Quantity(float(match.group("num")), unit)))
    return found


def _ends_with_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?:^|\W){re.escape(p)}\s*$", text) for p in phrases)


def _starts_with_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(re.match(rf"\s*,?\s*{re.escape(p)}(?:\W|$)", text) for p in phrases)


def _comparisons(text: str) -> tuple[list[Constraint], list[Quantity]]:
    """The constraints ``text`` states and the numbers no comparison governs."""
    text = text.lower()
    quantities = _quantities(text)
    constraints: list[Constraint] = []
    free: list[Quantity] = []
    skip = set()
    for i, (start, end, quantity) in enumerate(quantities):
        if i in skip:
            continue
        before, after = text[:start], text[end:]
        if i + 1 < len(quantities) and re.search(r"(?:^|\W)between\s*$", before):
            next_start, _, upper = quantities[i + 1]
            if re.fullmatch(r"\s*and\s*", text[end:next_start]):
                skip.add(i + 1)
                unit = upper.unit or quantity.unit
                low, high = sorted((quantity.value, upper.value))
                constraints.append(Constraint("between", low, unit, high))
                continue
        op = next((op for op, words in _PREFIX if _ends_with_phrase(before, words)), None)
        if op is None:
            op = next((op for op, words in _SUFFIX if _starts_with_phrase(after, words)), None)
        if op is None:
            free.append(quantity)
        else:
            constraints.append(Constraint(op, quantity.value, quantity.unit))
    return constraints, free


def parse_constraint(text: str) -> Constraint | None:
    """The one numeric comparison ``text`` states, or ``None`` (none, or several)."""
    constraints, _ = _comparisons(text)
    return constraints[0] if len(constraints) == 1 else None


def parse_reading(text: str) -> Quantity | None:
    """The one value ``text`` states outside any comparison, or ``None``.

    "Pressure reads 3 kPa" gives 3 kPa; "pressure above 5 kPa" (a threshold, not
    a reading) and "between 3 and 5" give ``None``, as does a text with several
    free numbers of different value or unit.
    """
    _, free = _comparisons(text)
    return free[0] if len(set(free)) == 1 else None
