from __future__ import annotations

import pytest

from ragdoll.context import ContextBundle
from ragdoll.knowledge import Entity, Fact, KnowledgeGraph, Source, load_kg
from ragdoll.paths import REPO_ROOT
from ragdoll.pitfalls import (
    APPLIES,
    DETECTION,
    FIX,
    REVISION_SYSTEM_PROMPT,
    RIGHT,
    WRONG,
    Hit,
    PitfallError,
    add_pitfall,
    build_revision_messages,
    catalogue_problems,
    detect,
    example_code,
    pitfalls,
    without_comments,
)

CATALOGUE = REPO_ROOT / "examples" / "pitfalls" / "python-pitfalls.json"


@pytest.fixture(scope="module")
def kg():
    return load_kg(CATALOGUE)


def test_shipped_catalogue_is_sound(kg):
    assert catalogue_problems(kg) == []
    found = pitfalls(kg)
    assert len(found) == 23
    assert all(p.id.startswith("pit-") for p in found)


@pytest.mark.parametrize("pitfall_id", [p.id for p in pitfalls(load_kg(CATALOGUE))])
def test_each_pitfall_catches_its_wrong_example_only(kg, pitfall_id):
    pitfall = next(p for p in pitfalls(kg) if p.id == pitfall_id)
    assert pitfall.find(example_code(pitfall.values[WRONG]))
    assert not pitfall.find(example_code(pitfall.values[RIGHT]))


def test_detect_reads_only_python_blocks_of_an_answer(kg):
    catalogue = pitfalls(kg)
    answer = (
        "Never write `def f(x=[])` [pit-mutable-default.fix].\n\n"
        "```python\ndef add(item, items=[]):\n    items.append(item)\n    return items\n```"
    )
    hits = detect(answer, catalogue)
    assert [h.pitfall for h in hits] == ["pit-mutable-default"]
    assert hits[0].line == 1 and hits[0].text == "def add(item, items=[]):"
    assert hits[0].fix == "pit-mutable-default.fix"
    assert detect("Use `x == None` carefully.", catalogue) == []
    assert detect("x = 1\nif x == None:\n    pass\n", catalogue, code=True)


def test_comments_are_not_mistakes(kg):
    code = "x = 1  # never write: if x == None\nif x is None:\n    pass\n"
    assert without_comments(code).startswith("x = 1  " + " " * 10)
    assert detect(code, pitfalls(kg), code=True) == []
    assert without_comments("def broken(:\n  # c\n") == "def broken(:\n  # c\n"


def _catalogue(**values: str) -> KnowledgeGraph:
    source = Source("src-t", "test catalogue", "Apache-2.0")
    facts = tuple(
        Fact(f"pit-t.{i}", "pit-t", predicate, value=value, sources=("src-t",))
        for i, (predicate, value) in enumerate(values.items())
    )
    return KnowledgeGraph(
        id="t",
        version="1",
        sources=(source,),
        entities=(Entity("pit-t", "pitfall", "Test pitfall", ("src-t",)),),
        facts=facts,
    )


def test_pitfalls_refuses_incomplete_or_invalid_entries():
    with pytest.raises(PitfallError, match="missing"):
        pitfalls(_catalogue(**{APPLIES: "a", FIX: "b"}))
    bad = {
        APPLIES: "a",
        "mistake": "b",
        FIX: "c",
        DETECTION: "(",
        WRONG: "x",
        RIGHT: "y",
    }
    with pytest.raises(PitfallError, match="invalid regular expression"):
        pitfalls(_catalogue(**bad))
    assert catalogue_problems(_catalogue(**bad))
    misses = {**bad, DETECTION: "never-there"}
    assert catalogue_problems(_catalogue(**misses)) == [
        "pit-t: the detection pattern misses the wrong example"
    ]


def test_add_pitfall_extends_a_sound_catalogue(kg):
    new = add_pitfall(
        kg,
        name="Integer division by len of an empty list",
        applies_to="averages of lists that may be empty",
        mistake="`sum(xs) / len(xs)` raises ZeroDivisionError for an empty list",
        fix="return a default or raise a clear error when the list is empty",
        detection=r"/\s*len\((\w+)\)(?![^\n]*\bif\s+\1\b)",
        wrong="mean = sum(xs) / len(xs)",
        right="mean = sum(xs) / len(xs) if xs else 0.0",
    )
    assert new.version == "2"
    assert "pit-integer-division-by-len-of-an-empty-list" in new
    assert catalogue_problems(new) == []
    with pytest.raises(PitfallError, match="already exists"):
        add_pitfall(
            new,
            name="Integer division by len of an empty list",
            applies_to="a",
            mistake="b",
            fix="c",
            detection="x",
            wrong="x",
            right="y",
        )


def test_add_pitfall_refuses_a_pattern_that_fires_on_right_examples(kg):
    with pytest.raises(PitfallError, match="right example"):
        add_pitfall(
            kg,
            name="Any assignment",
            applies_to="everything",
            mistake="too broad",
            fix="none",
            detection=r"=",
            wrong="x = 1",
            right="print(1)",
        )


def test_revision_messages_golden(kg):
    graph = kg.subgraph(["pit-mutable-default.mistake", "pit-mutable-default.fix"])
    bundle = ContextBundle.from_graph(
        graph, ["pit-mutable-default.mistake", "pit-mutable-default.fix"]
    )
    hit = Hit(
        "pit-mutable-default",
        "Mutable default argument",
        1,
        "def f(x=[]):",
        "pit-mutable-default.fix",
    )
    messages = build_revision_messages(
        "Write f.", bundle, "```python\ndef f(x=[]):\n    pass\n```\n", [hit]
    )
    assert messages[0] == {"role": "system", "content": REVISION_SYSTEM_PROMPT}
    assert messages[1]["content"] == (
        "Context:\n"
        "[pit-mutable-default.mistake] Mutable default argument | mistake | a list, dict or set "
        "used as a default value is created once, when the function is defined, so every call "
        "that relies on the default shares and changes the same object\n"
        "[pit-mutable-default.fix] Mutable default argument | fix | use `None` as the default and "
        "create a new object inside the function when the argument is `None`\n\n"
        "Question: Write f.\n\n"
        "Draft answer:\n```python\ndef f(x=[]):\n    pass\n```\n\n"
        "Known mistakes in the draft:\n"
        "- Mutable default argument [pit-mutable-default.fix]: line 1: def f(x=[]):"
    )
