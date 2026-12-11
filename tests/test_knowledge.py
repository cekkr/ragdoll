from __future__ import annotations

import copy
import json

import pytest

from ragdoll import paths
from ragdoll.knowledge import (
    Fact,
    KnowledgeGraph,
    KnowledgeGraphError,
    Procedure,
    Transition,
    load_kg,
    save_kg,
)

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


@pytest.fixture(scope="module")
def raw() -> dict:
    return json.loads(TOY_KG.read_text())


@pytest.fixture(scope="module")
def kg() -> KnowledgeGraph:
    return load_kg(TOY_KG)


def test_toy_kg_loads(kg):
    assert kg.id == "toy-brennmoor"
    assert isinstance(kg.node("f-zorvex7-open"), Fact)
    assert kg.node("f-zorvex7-open").value == "42 kPa"
    assert "p-replace-seal.s3" in kg
    assert kg.procedure_of_step("p-replace-seal.s3").id == "p-replace-seal"
    assert [f.id for f in kg.facts_about("e-kaltra")] == ["f-kaltra-founded", "f-kaltra-hq"]


def test_implicit_and_explicit_transitions(kg):
    proc = kg.node("p-replace-seal")
    assert isinstance(proc, Procedure)
    steps = {s.id: s for s in proc.steps}
    assert steps["p-replace-seal.s1"].next == (Transition("p-replace-seal.s2"),)
    assert [t.to for t in steps["p-replace-seal.s2"].next] == [
        "p-replace-seal.s3",
        "p-replace-seal.s4",
    ]
    assert steps["p-replace-seal.s7"].next == ()


def test_round_trip_and_hash(kg, tmp_path):
    again = KnowledgeGraph.from_dict(kg.to_dict())
    assert again == kg
    assert again.content_hash() == kg.content_hash()
    out = tmp_path / "kg.json"
    save_kg(kg, out)
    assert load_kg(out) == kg
    # Implicit "next" is not written back out.
    first_step = json.loads(out.read_text())["procedures"][0]["steps"][0]
    assert "next" not in first_step


def test_subgraph_pulls_in_entities_and_sources(kg):
    sub = kg.subgraph(["f-kaltra-hq", "p-start-p2", "c-valve-intro"])
    assert [f.id for f in sub.facts] == ["f-kaltra-hq"]
    assert [e.id for e in sub.entities] == ["e-kaltra", "e-varnhollow", "e-pump-p2"]
    assert {s.id for s in sub.sources} == {
        "src-supplier-sheet",
        "src-station-handbook",
        "src-valve-manual",
    }
    with pytest.raises(KnowledgeGraphError, match="not a fact"):
        kg.subgraph(["e-kaltra"])
    with pytest.raises(KeyError):
        kg.subgraph(["nope"])


def _mutate(raw: dict, fn) -> dict:
    data = copy.deepcopy(raw)
    fn(data)
    return data


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda d: d.update(format_version=2), "format_version 2"),
        (lambda d: d.update(extra=1), "unknown key(s): extra"),
        (lambda d: d["facts"].append(dict(d["facts"][0])), "duplicate id 'f-zorvex7-open'"),
        (lambda d: d["facts"][0].update(id="bad id"), "invalid id 'bad id'"),
        (lambda d: d["facts"][0].update(subject="e-none"), "subject 'e-none'"),
        (lambda d: d["facts"][0].update(object="e-kaltra"), "exactly one of value and object"),
        (lambda d: d["facts"][0].pop("value"), "exactly one of value and object"),
        (lambda d: d["facts"][0].update(sources=[]), "at least one source"),
        (lambda d: d["facts"][0].update(sources=["src-none"]), "source 'src-none'"),
        (lambda d: d["facts"][0].update(predicate="Opening"), "lower-case phrase"),
        (lambda d: d["sources"][0].update(licence=" "), "licence must be a non-empty"),
        (lambda d: d["chunks"][0].update(source="e-zorvex7"), "not a known source"),
        (lambda d: d["procedures"][0].update(steps=[]), "at least one step"),
        (
            lambda d: d["procedures"][0]["steps"][0].update(next=[{"to": "p-start-p2.s1"}]),
            "unknown step 'p-start-p2.s1'",
        ),
        (
            lambda d: d["procedures"][0]["steps"][1]["next"].append({"to": "p-replace-seal.s5"}),
            "mixes branches",
        ),
        (
            lambda d: d["procedures"][1]["steps"][0].update(next=[{"to": "p-calibrate-ps4.s3"}]),
            "unreachable step(s) p-calibrate-ps4.s2",
        ),
        (
            lambda d: d["procedures"][1]["steps"][3].update(next=[{"to": "p-calibrate-ps4.s1"}]),
            "no step ends the procedure",
        ),
        (lambda d: d["entities"].__setitem__(0, "x"), "must be a JSON object"),
    ],
)
def test_invalid_graphs(raw, mutation, message):
    with pytest.raises(KnowledgeGraphError) as info:
        KnowledgeGraph.from_dict(_mutate(raw, mutation))
    assert message in str(info.value)


def test_load_errors_name_the_file(tmp_path):
    bad = tmp_path / "kg.json"
    bad.write_text("{")
    with pytest.raises(KnowledgeGraphError, match="cannot read"):
        load_kg(bad)
    bad.write_text('{"format_version": 1, "id": "x"}')
    with pytest.raises(KnowledgeGraphError) as info:
        load_kg(bad)
    assert str(bad) in str(info.value) and "version must be" in str(info.value)


def test_procedure_runs():
    proc = load_kg(TOY_KG).node("p-replace-seal")
    s = [f"p-replace-seal.s{i}" for i in range(1, 8)]
    assert proc.is_run([s[0], s[1], s[2], s[3], s[4], s[5], s[6]])  # vent first
    assert proc.is_run([s[0], s[1], s[3], s[4], s[5], s[6]])  # pressure already low
    assert not proc.is_run([s[0], s[1], s[4], s[5], s[6]])  # skips the branch target
    assert not proc.is_run([s[1], s[3], s[4], s[5], s[6]])  # does not start at the start
    assert not proc.is_run([s[0], s[1], s[3]])  # stops before the end
    assert not proc.is_run([])
