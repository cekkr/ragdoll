from __future__ import annotations

import json

import pytest

from ragdoll.context import ContextBundle
from ragdoll.graph_query import reference_ids
from ragdoll.knowledge import KnowledgeGraph
from ragdoll.probes import (
    KINDS,
    PROBE_COMPOSER_VERSION,
    PROBE_FORMAT_VERSION,
    PROBE_SYSTEM_PROMPT,
    FactIndex,
    GraphUnion,
    Part,
    Probe,
    ProbeError,
    build_probe_messages,
    check,
    compose,
    derive,
    lookups,
    matches,
    parse_reply,
    path_query,
    read_probes,
    reply_grammar,
    resolve,
    spread,
    write_probes,
)


def graph(facts, name="g"):
    """A graph from ``(subject, predicate, target)``; targets starting with ``e-`` are entities."""
    entities = {
        "e-ada": ("person", "Ada Quill"),
        "e-ben": ("person", "Ben Marr"),
        "e-cara": ("person", "Cara Penn"),
        "e-forge": ("organization", "Hale Forge"),
        "e-mill": ("organization", "Pellworth Mill"),
        "e-trust": ("organization", "Oakmere Trust"),
        "e-low": ("settlement", "Lowfen"),
        "e-high": ("settlement", "Highfen"),
    }
    rows = []
    for number, (subject, predicate, target) in enumerate(facts):
        slot = "object" if target.startswith("e-") else "value"
        rows.append(
            {
                "id": f"f-{number}",
                "subject": subject,
                "predicate": predicate,
                slot: target,
                "sources": ["s"],
            }
        )
    return KnowledgeGraph.from_dict(
        {
            "format_version": 1,
            "id": name,
            "version": "1",
            "sources": [{"id": "s", "title": "Notes", "licence": "MIT"}],
            "entities": [
                {"id": i, "type": kind, "name": label, "sources": ["s"]}
                for i, (kind, label) in entities.items()
            ],
            "facts": rows,
        }
    )


FACTS = (
    ("e-ada", "employer", "e-mill"),
    ("e-ben", "employer", "e-mill"),
    ("e-mill", "headquarters", "e-low"),
    ("e-trust", "headquarters", "e-high"),
    ("e-low", "population", "1200"),
    ("e-high", "population", "4,100"),
    ("e-mill", "staff count", "80"),
    ("e-mill", "staff count", "95"),
    ("e-ada", "birth year", "1961"),
    ("e-ada", "isni", "0000 0001"),
)


def by_kind(kg, **settings):
    probes = {}
    for probe in compose(kg, group="g1", **settings):
        probes.setdefault(probe.kind, []).append(probe)
    return probes


def test_compose_builds_every_kind_with_answers_from_the_graph():
    kg = graph(FACTS)
    probes = by_kind(kg)
    assert set(probes) == set(KINDS) - {"bridge"}  # nobody works for the other organization
    chains = {p.question(): p for p in probes["chain"]}
    chain = chains[
        "1. What is the employer of Ada Quill?\n"
        "2. What is the headquarters of that organization?\n"
        "3. What is the population of that settlement?"
    ]
    assert chain.answers == ("Pellworth Mill", "Lowfen", "1200")
    assert chain.facts == ("f-0", "f-2", "f-4")
    (compare,) = probes["compare"]
    assert compare.answers[2] == "Highfen"
    assert compare.question().endswith("has the higher population?")
    assert {p.answers[-1] for p in probes["link"]} == {True, False}
    holders = probes["holders"][0]  # the longer list first
    assert holders.question().startswith("1. List every person whose employer is Pellworth Mill.")
    assert holders.answers == (("Ada Quill", "Ben Marr"), 2)
    (values,) = probes["values"]
    assert values.answers == (("80", "95"), False)
    assert any(None in p.answers for p in probes["profile"])
    assert all(p.group == "g1" and not check(FactIndex(kg), p, 5) for ps in probes.values()
               for p in ps)  # fmt: skip
    assert "isni" not in " ".join(p.question() for ps in probes.values() for p in ps)


def test_bridge_joins_two_chains_no_fact_connects():
    facts = (
        ("e-ada", "employer", "e-mill"),
        ("e-ben", "employer", "e-trust"),
        ("e-cara", "employer", "e-forge"),
        ("e-mill", "headquarters", "e-low"),
        ("e-trust", "headquarters", "e-low"),
        ("e-forge", "headquarters", "e-high"),
    )
    index = FactIndex(graph(facts))
    bridges = by_kind(index.kg)["bridge"]
    assert [p.answers[-1] for p in bridges] == [True, False]
    same = bridges[0]
    assert {p.entity for p in same.parts[:2]} == {"e-ada", "e-ben"}
    assert same.question().split("\n")[2:] == [
        "3. What is the headquarters of the answer of part 1?",
        "4. What is the headquarters of the answer of part 2?",
        "5. Are the answers of parts 3 and 4 the same?",
    ]
    assert same.answers[2:4] == ("Lowfen", "Lowfen")
    assert len(same.facts) == 4
    assert {path_query(index, same).start, path_query(index, same).end} == {"e-ada", "e-ben"}
    assert reference_ids(index.kg, path_query(index, same))[0]


def test_compose_is_deterministic_and_uses_only_the_given_facts():
    kg = graph(FACTS)
    assert compose(kg) == compose(kg)
    probes = compose(kg, usable=["f-0", "f-2"])
    assert probes
    assert all(set(p.facts) <= {"f-0", "f-2"} for p in probes)
    # Who else works there is known to the graph, so the list may not be asked half.
    assert "holders" not in {p.kind for p in probes if "f-0" in p.facts}


def test_check_finds_what_a_larger_graph_spoils():
    probes = by_kind(graph(FACTS))
    more = FactIndex(graph((*FACTS, ("e-trust", "employer", "e-mill"))))
    holders = probes["holders"][0]
    assert [p.split(":")[0] for p in check(more, holders, 5)] == ["changed"]
    # One lookup returns at most ``limit`` facts of an entity.
    (compare,) = probes["compare"]
    assert check(FactIndex(graph(FACTS)), compare, 1) == []
    chain = next(p for p in probes["chain"] if p.facts[0] == "f-0")
    profile = next(p for p in probes["profile"] if {"f-0", "f-8"} <= set(p.facts))
    assert any("unreachable" in p for p in check(FactIndex(graph(FACTS)), profile, 1))
    twice = GraphUnion()
    assert twice.add(graph(FACTS))
    other = graph(FACTS).to_dict()
    other["entities"].append({"id": "e-x", "type": "person", "name": "Ada Quill", "sources": ["s"]})
    assert twice.add(KnowledgeGraph.from_dict(other))
    spoiled = FactIndex(twice.graph("u"))
    assert any("ambiguous" in p for p in check(spoiled, chain, 5))
    leaked = Part("lookup", "Is the employer of Ada Quill Pellworth Mill?", "e-ada", "employer")
    probe = Probe("p", "chain", (leaked,), ("f-0",), ("Pellworth Mill",))
    assert check(FactIndex(graph(FACTS)), probe, 5) == ["leak: the question holds an answer"]


def test_union_takes_a_graph_whole_or_not_at_all():
    union = GraphUnion()
    assert union.add(graph(FACTS[:3]))
    size = len(union)
    changed = list(FACTS[:3])
    changed[0] = ("e-ada", "employer", "e-trust")
    assert not union.add(graph([*changed, FACTS[4]]))
    assert len(union) == size
    assert union.add(graph(FACTS))
    assert len(union.graph("u").facts) == len(FACTS)


def test_queries_that_answer_a_probe():
    index = FactIndex(graph(FACTS))
    probes = by_kind(index.kg)
    chain = next(p for p in probes["chain"] if len(p.parts) == 3 and p.facts[0] == "f-0")
    assert [q.entity for q in lookups(index, chain, 5)] == ["e-ada", "e-mill", "e-low"]
    path = path_query(index, chain)
    assert (path.start, path.end) == ("e-ada", "e-low")
    (query,) = lookups(index, probes["holders"][0], 5)
    assert query.relation == "object"
    linked = next(p for p in probes["link"] if p.answers[-1])
    assert {path_query(index, linked).start, path_query(index, linked).end} == {"e-ada", "e-ben"}
    assert path_query(index, probes["compare"][0]) is None


@pytest.mark.parametrize(
    ("expected", "given", "same"),
    [
        ("Lowfen", " lowfen. ", True),
        ("The Mill", "mill", True),
        ("Lowfen", "Highfen", False),
        ("4,100", "4100", True),
        ("4100", 4100, True),
        ("328 km", "328", True),
        ("328 km", "328 mile", False),
        ("1984/9/3", "1984-09-03", True),
        ("1984/9/3", "1984", False),
        (None, None, True),
        (None, "unknown", True),
        (None, "Lowfen", False),
        ("Lowfen", None, False),
        (("a", "b"), ["b", "A"], True),
        (("a", "b"), ["a"], False),
        (("a", "b"), ["a", "b", "b"], False),
        (("a",), "a", False),
        (2, 2, True),
        (2, "2", True),
        (2, 3, False),
        (1, True, False),
        (True, True, True),
        (True, "yes", True),
        (False, True, False),
    ],
)
def test_matches(expected, given, same):
    assert matches(expected, given) is same


def test_derived_answers_work_on_a_models_own_answers():
    assert derive("count", [["x", "y"]], [""]) == 2
    assert derive("agree", [["80", "95"]], [""]) is False
    assert derive("same", ["Lowfen", "lowfen"], ["", ""]) is True
    assert derive("greater", ["1200", "4,100"], ["Lowfen", "Highfen"]) == "Highfen"
    assert derive("greater", ["12 km", "5 mile"], ["a", "b"]) is None
    assert derive("same", ["Lowfen", None], ["", ""]) is None
    with pytest.raises(ProbeError):
        resolve(FactIndex(graph(FACTS)), [Part("lookup", "?", "e-mill", "staff count")])


def test_prompt_golden():
    """Any change here needs a new PROBE_FORMAT_VERSION."""
    kg = graph(FACTS)
    probe = by_kind(kg)["compare"][0]
    bundle = ContextBundle.from_graph(kg, ["f-4", "f-5"])
    messages = build_probe_messages(probe.question(), bundle)
    assert PROBE_FORMAT_VERSION == 4
    assert messages[0] == {"role": "system", "content": PROBE_SYSTEM_PROMPT}
    assert messages[1]["content"].startswith(
        "Context:\n[f-4] Lowfen | population | 1200\n[f-5] Highfen | population | 4,100\n\n"
        "Question:\n1. What is the population of "
    )
    assert PROBE_SYSTEM_PROMPT.startswith("Answer every numbered part of the question, in order")
    assert PROBE_SYSTEM_PROMPT.endswith("give it no facts and the value null.")
    memory = build_probe_messages(probe.question(), None)
    assert memory[1]["content"] == f"Question:\n{probe.question()}"
    first = reply_grammar(probe).split("\n")[0]
    assert first == (
        r'root ::= "{\"answers\": [" "{\"facts\": " facts ", \"value\": " text "}" ", " '
        r'"{\"facts\": " facts ", \"value\": " text "}" ", " '
        r'"{\"facts\": " facts ", \"value\": " text "}" "]}"'
    )


def test_composer_golden():
    """Any change to ids or plain wording needs a new PROBE_COMPOSER_VERSION."""
    (values,) = by_kind(graph(FACTS))["values"]
    assert PROBE_COMPOSER_VERSION == "1"
    assert values.id == "pb-" + values.id[3:] and len(values.id) == 15
    assert values.question() == (
        "1. List every staff count recorded for Pellworth Mill.\n"
        "2. Do the recorded values of part 1 agree with each other?"
    )


def test_parse_reply():
    probe = by_kind(graph(FACTS))["holders"][0]
    entries = [{"facts": ["f-0", "f-1"], "value": ["Ada Quill", "Ben Marr"]}, {"value": 2}]
    replies = parse_reply("Sure: " + json.dumps({"answers": entries}), probe)
    assert replies[0].facts == ("f-0", "f-1")
    assert (replies[1].value, replies[1].facts) == (2, ())
    for text, message in (
        ("no json", "no JSON object"),
        ('{"answers": [', "not valid JSON"),
        ('{"answers": [{"value": 1}]}', "must hold 2 answers"),
        ('{"answers": [1, 2]}', "object with a value"),
        ('{"answers": [{"value": {}}, {"value": 1}]}', "unsupported type"),
        ('{"answers": [{"value": 1, "facts": ["[x]"]}, {"value": 1}]}', "facts must list ids"),
    ):
        with pytest.raises(ProbeError, match=message):
            parse_reply(text, probe)


def test_probes_round_trip_with_wordings(tmp_path):
    from dataclasses import replace

    probes = compose(graph(FACTS))
    first = probes[0]
    parts = (replace(first.parts[0], indirect="Where does Ada Quill work?"), *first.parts[1:])
    probes[0] = replace(first, parts=parts)
    path = tmp_path / "probes.jsonl"
    assert write_probes(path, probes) == len(probes)
    assert read_probes(path) == probes
    assert probes[0].has_indirect and not probes[1].has_indirect
    assert probes[0].question("indirect").startswith("1. Where does Ada Quill work?\n2. ")
    assert probes[0].question() == first.question()
    path.write_text('{"id": "x"}\n')
    with pytest.raises(ProbeError, match=r"probes.jsonl:1"):
        read_probes(path)


def test_spread_varies_features_before_repeating_one():
    probes = compose(graph(FACTS))
    picked = spread(probes, len(KINDS), lambda p: (p.kind,), lambda p: p.id)
    assert {p.kind for p in picked} == {p.kind for p in probes} == set(KINDS) - {"bridge"}
    picked = picked[: len(KINDS) - 1]
    rest = spread(probes, 1, lambda p: (p.kind,), lambda p: p.id, already=picked[1:])
    assert rest[0].kind == picked[0].kind
    assert len(spread(probes, 10_000, lambda p: (p.kind,), lambda p: p.id)) == len(probes)


def test_replies_may_hold_bare_numbers():
    """Formats 1 to 3 forced quotes: ``"}, {"``, ``"> 1676"``, or the number in words."""
    from ragdoll.probes import _GRAMMAR_TAIL

    assert 'text ::= item | number | "null"\n' in _GRAMMAR_TAIL
    assert 'first ::= [a-zA-Z0-9] | [^\\x00-\\x7f] | "-" [0-9]\n' in _GRAMMAR_TAIL
    probe = by_kind(graph(FACTS))["values"][0]
    text = '{"answers": [{"facts": ["f-1"], "value": [1676, 2.5, "26274 km2"]}, {"value": false}]}'
    given = parse_reply(text, probe)[0].value
    assert matches(["2.5", "1676", "26274 km2"], given)
    assert not matches(["1677", "2.5", "26274 km2"], given)
    assert matches("26274 km2", 26274) and not matches("26274 km2", 26275)
