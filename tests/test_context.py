from __future__ import annotations

import dataclasses

import pytest

from ragdoll import paths
from ragdoll.context import (
    CONTEXT_FORMAT_VERSION,
    NO_CONTEXT_SYSTEM_PROMPT,
    NOT_IN_CONTEXT,
    PROMPT_FORMAT_VERSION,
    RAG_SYSTEM_PROMPT,
    ContextBundle,
    ContextError,
    build_messages,
    cite,
    context_format,
    extract_citations,
    serialize_context,
)
from ragdoll.knowledge import KnowledgeGraph, KnowledgeGraphError, Place, load_kg


@pytest.fixture(scope="module")
def kg():
    return load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")


# Golden output. If this test fails because the format changed on purpose,
# bump CONTEXT_FORMAT_VERSION and update the expected text together.
GOLDEN = """\
[f-zorvex7-open] Zorvex-7 relief valve | opening pressure | 42 kPa
[f-zorvex7-maker] Zorvex-7 relief valve | manufacturer | Kaltra Fluidics
[p-replace-seal] Procedure: Replace the seal of the Zorvex-7 relief valve
  Preconditions: Pump P2 is stopped; A K-40 seal kit is available
  [p-replace-seal.s1] Close the inlet isolation valve.
  [p-replace-seal.s2] Read the PS-4 pressure sensor.
    If the pressure is above 5 kPa: go to [p-replace-seal.s3]
    If the pressure is 5 kPa or below: go to [p-replace-seal.s4]
  [p-replace-seal.s3] Open the bleed screw and vent until the pressure is below 5 kPa.
  [p-replace-seal.s4] Remove the four bonnet bolts and lift the bonnet.
  [p-replace-seal.s5] Replace the seal with the one from the K-40 seal kit.
  [p-replace-seal.s6] Refit the bonnet and torque the bolts to 25 N·m in a cross pattern.
  [p-replace-seal.s7] Reopen the inlet isolation valve and check the bonnet for leaks.
[c-valve-intro] Excerpt from "Zorvex-7 relief valve service manual (fictional)": \
The Zorvex-7 is a spring-loaded relief valve for clean-water service. \
It must be inspected every 6 months and its seal replaced every 18 months."""


def test_serialize_context_golden(kg):
    assert CONTEXT_FORMAT_VERSION == 2
    bundle = ContextBundle.from_graph(
        kg, ["f-zorvex7-open", "f-zorvex7-maker", "p-replace-seal", "c-valve-intro"]
    )
    assert serialize_context(bundle) == GOLDEN


def test_serialize_jumps_and_early_end(kg):
    from ragdoll.knowledge import KnowledgeGraph

    data = kg.subgraph(["p-calibrate-ps4"]).to_dict()
    steps = data["procedures"][0]["steps"]
    steps[0]["next"] = [
        {"to": "p-calibrate-ps4.s2", "when": "a"},
        {"to": "p-calibrate-ps4.s3", "when": "b"},
    ]
    steps[1]["next"] = [{"to": "p-calibrate-ps4.s4"}]
    steps[2]["next"] = []
    sub = KnowledgeGraph.from_dict(data)
    text = serialize_context(ContextBundle(sub, ("p-calibrate-ps4",)))
    assert (
        "  [p-calibrate-ps4.s2] Apply 0 kPa and set the zero offset.\n    Then go to "
        "[p-calibrate-ps4.s4]\n" in text
    )
    assert "  [p-calibrate-ps4.s3] Apply 100 kPa and set the span.\n    End of procedure.\n" in text
    assert "Preconditions: Pump P2 is stopped" in text


def test_place_and_state_need_format_2(kg):
    chunk = dataclasses.replace(
        kg.chunks[0], text="Text.", place=Place(4, 9, "Chapter IV. X", 4), state="Ada leads"
    )
    placed = dataclasses.replace(kg, chunks=(chunk,))
    title = kg.node(chunk.source).title
    assert serialize_context(ContextBundle.from_graph(placed, [chunk.id])) == (
        f'[{chunk.id}] Excerpt from "{title}", Chapter IV. X, lines 4-9 '
        "(at this point: Ada leads): Text."
    )
    assert (context_format([kg]), context_format([kg, placed])) == (1, 2)
    again = KnowledgeGraph.from_dict(placed.to_dict())
    assert again.chunks == placed.chunks
    # Graphs without places keep their JSON, so stored content hashes still match.
    assert set(kg.to_dict()["chunks"][0]) == {"id", "source", "text"}
    for bad in (Place(5, 4), Place(0, 1), Place(1, 1, "two\nlines")):
        with pytest.raises(KnowledgeGraphError):
            dataclasses.replace(kg, chunks=(dataclasses.replace(chunk, place=bad),))


def test_empty_bundle(kg):
    assert serialize_context(ContextBundle(kg.subgraph([]), ())) == "(no context)"


def test_bundle_validation_and_round_trip(kg):
    bundle = ContextBundle.from_graph(kg, ["p-start-p2", "f-kaltra-hq"])
    assert ContextBundle.from_dict(bundle.to_dict()) == bundle
    assert "p-start-p2.s3" in bundle.citable_ids()
    assert "e-kaltra" not in bundle.citable_ids()
    with pytest.raises(ContextError, match="unique"):
        ContextBundle(bundle.graph, ("f-kaltra-hq", "f-kaltra-hq"))
    with pytest.raises(ContextError, match="not in the graph"):
        ContextBundle(bundle.graph, ("f-zorvex7-open",))
    with pytest.raises(ContextError, match="not a fact"):
        ContextBundle(bundle.graph, ("e-kaltra",))


def test_build_messages(kg):
    assert PROMPT_FORMAT_VERSION == 1
    bundle = ContextBundle.from_graph(kg, ["f-zorvex7-open"])
    rag = build_messages("When does it open?", bundle)
    assert rag == [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Context:\n[f-zorvex7-open] Zorvex-7 relief valve | opening pressure | "
            "42 kPa\n\nQuestion: When does it open?",
        },
    ]
    assert NOT_IN_CONTEXT in RAG_SYSTEM_PROMPT
    plain = build_messages("When does it open?", None)
    assert plain[0]["content"] == NO_CONTEXT_SYSTEM_PROMPT
    assert plain[1]["content"] == "Question: When does it open?"


def test_citations():
    assert cite("a", "b.c") == "[a][b.c]"
    text = "Open at 42 kPa [f-1]. Then [p-2.s1] and [f-1] again; not [a b] or [-x]."
    assert extract_citations(text) == ["f-1", "p-2.s1"]


def test_citations_inside_code_are_not_read():
    text = "```python\nx = items[0] + table[row-1]\n```\nUses `grid[i]` as [f-1] says [f-2]."
    assert extract_citations(text) == ["f-1", "f-2"]
