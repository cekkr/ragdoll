"""Self-checking probes: a question in short parts whose answers code derives from a graph.

A free-text answer needs a judge. A probe does not. It asks a **series of simple
parts** about one small piece of a knowledge graph, the model replies with one
JSON entry per part, and code compares each entry with what the graph says::

    1. What is the director of Salzel Foundry?
    2. What is the employer of that person?
    3. What is the sector of that organization?

    {"answers": [{"facts": ["f-1"], "value": "Sudun Netor"}, ...]}

The parts of a probe build on each other, so the list of small answers is also
the reasoning: a right last answer after a wrong first one is visible.

**A part is an operation, not a stored answer** (:class:`Part`). :func:`resolve`
runs the operations on a graph, so expected answers always come from the graph
that is loaded and never from a model. Operations:

==========  ======================================================  ==========
``lookup``  the value of a predicate of an entity (or of the entity  text
            an earlier part found); ``null`` when the graph has none
``holders`` every entity whose predicate is the entity               list
``values``  every value recorded for a predicate of the entity       list
``count``   the length of an earlier list                            integer
``agree``   whether the values of an earlier list are all the same   yes or no
``same``    whether two earlier answers are the same                 yes or no
``greater`` which of two entities has the larger earlier answer      text
==========  ======================================================  ==========

The last four (:data:`DERIVED`) depend only on earlier answers. :func:`derive`
computes them for the graph's answers and for the model's own, which shows
whether a reply contradicts itself without knowing the right answer.

:func:`compose` builds probes of seven :data:`KINDS`: ``chain`` (follow links),
``compare``, ``link`` (do two entities lead to the same third one), ``bridge`` (the
same with one more step on each side, so no fact names both ends),
``holders`` (links pointing to an entity), ``profile`` (several attributes, one
of which the graph lacks) and ``values`` (everything recorded for one attribute,
conflicts included). Every part has a plain wording from a template and may have
an ``indirect`` one that a supervisor model wrote earlier
(``ragdoll.dataset.probes``). A supervisor only words questions.

Shared by ``ragdoll.dataset.probes`` (writes them) and ``ragdoll.finetune.probe``
(asks and scores them). The prompt and the reply format are versioned by
:data:`PROBE_FORMAT_VERSION`; they are for measurement and are not the engine's
answer format.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from ragdoll.config import PROBE_KINDS
from ragdoll.context import ContextBundle, serialize_context
from ragdoll.graph_query import MAX_PATH_HOPS, About, FindPath, reference_ids
from ragdoll.knowledge import ID_RE, Entity, Fact, KnowledgeGraph
from ragdoll.records import Record

#: Version of the prompt, the reply format and its grammar.
PROBE_FORMAT_VERSION = 4
#: Version of what :func:`compose` builds and of its plain wording.
PROBE_COMPOSER_VERSION = "1"

KINDS = PROBE_KINDS
#: Operations that read the graph, and those that only combine earlier answers.
GRAPH_OPS = ("lookup", "holders", "values")
DERIVED = ("count", "agree", "same", "greater")
#: What each operation answers with.
ANSWER_TYPES = {
    "lookup": "text",
    "holders": "list",
    "values": "list",
    "count": "integer",
    "agree": "boolean",
    "same": "boolean",
    "greater": "text",
}
#: The wordings a question can have (``[probe] wording = "both"`` asks both).
WORDINGS = ("plain", "indirect")
#: Longest list a part may expect.
MAX_LIST = 5
#: Room for a reply: four parts with lists and long fact ids.
PROBE_MAX_TOKENS = 768

PROBE_SYSTEM_PROMPT = (
    "Answer every numbered part of the question, in order, using only the context. Each context "
    "line starts with an id in square brackets. Parts may build on the answers of earlier parts. "
    'Reply with one JSON object {"answers": [...]} that holds one entry per part, in the same '
    'order. Each entry is {"facts": [...], "value": ...}. facts lists the ids of the context '
    "lines the answer rests on, without brackets. value is a string for a name or a value, an "
    "array of strings for a part that asks for a list, a whole number for a count, and true or "
    "false for a yes-or-no part. Copy names and values exactly as the context writes them. If "
    "the context does not contain the answer of a part, give it no facts and the value null."
)
CLOSED_BOOK_SYSTEM_PROMPT = (
    "Answer every numbered part of the question, in order. Parts may build on the answers of "
    'earlier parts. Reply with one JSON object {"answers": [...]} that holds one entry per part, '
    'in the same order. Each entry is {"facts": [], "value": ...}. value is a string for a name '
    "or a value, an array of strings for a part that asks for a list, a whole number for a "
    "count, and true or false for a yes-or-no part. If you do not know the answer of a part, "
    "its value is null."
)

#: Predicates that name catalogue entries. Asking for them tests nothing but copying.
_IDENTIFIER_RE = re.compile(
    r"\b(ids?|code|codes|identifier|username|uri|url|isni|website|classification|notation|audio"
    r"|tag|subreddit|hashtag|permid|woeid|iba|fips|person-institution|actor-id|[a-z]+-id)\b"
    r"|\bnumber$|\bnumber \("
)
#: Predicates that do not read as "the X of Y" are quoted in the plain wording.
_ODD_PREDICATE_RE = re.compile(
    r"\b(at|by|to|with|in|from|for|based|follows|found|has|contains|shares|different)\b"
)
_QUANTITY_RE = re.compile(r"(-?\d+(?:\.\d+)?)(?:\s*([^\d\s].*))?")
_DATE_RE = re.compile(r"(\d{3,4})[-/](\d{1,2})[-/](\d{1,2})")
_LATER_RE = re.compile(r"\b(year|date|inception|time)\b")
_WORD_RE = re.compile(r"\w+")
_NULL_TEXTS = frozenset({"", "null", "none", "unknown", "not recorded", "not in the context"})


class ProbeError(ValueError):
    """A probe does not fit a graph, or a reply does not fit a probe."""


# -- probes ------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """One small question: an operation on the graph or on earlier answers."""

    op: str
    #: Plain wording, from a template.
    question: str
    #: The entity the question names (graph operations; ``None`` when ``of`` gives it).
    entity: str | None = None
    predicate: str | None = None
    #: Earlier parts (0-based) this one builds on.
    of: tuple[int, ...] = ()
    #: The same question worded by a supervisor model, if it passed the checks.
    indirect: str | None = None

    def __post_init__(self) -> None:
        if self.op not in ANSWER_TYPES:
            raise ProbeError(f"unknown operation {self.op!r}")
        if self.op in GRAPH_OPS:
            if not self.predicate or (self.entity is None) != (len(self.of) == 1):
                raise ProbeError(f"{self.op} needs a predicate and one entity or earlier part")
        elif len(self.of) != (1 if self.op in ("count", "agree") else 2) or self.entity:
            raise ProbeError(f"{self.op} needs earlier parts")

    @property
    def answer_type(self) -> str:
        return ANSWER_TYPES[self.op]

    def to_dict(self) -> dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        data["of"] = list(self.of)
        return {k: v for k, v in data.items() if v not in (None, [])}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Part:
        return cls(**{**data, "of": tuple(data.get("of", ()))})


#: A part's answer: text, a list, a count, yes or no, or ``None`` (the graph lacks it).
Value = str | bool | int | tuple[str, ...] | None


@dataclass(frozen=True)
class Answer:
    """What the graph says about one part."""

    value: Value
    #: The facts that say it (for a derived part, those of the parts it builds on).
    facts: tuple[str, ...] = ()
    #: The entity a ``lookup`` found, which a later part may ask about.
    entity: str | None = None


@dataclass(frozen=True)
class Probe:
    id: str
    kind: str
    parts: tuple[Part, ...]
    #: Every fact the answers rest on, in order of use.
    facts: tuple[str, ...]
    #: The answers on the graph it was composed from (:func:`check` compares them).
    answers: tuple[Value, ...]
    #: Leakage group of the records whose graph it came from.
    group: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ProbeError(f"unknown probe kind {self.kind!r}")
        if not self.parts or len(self.parts) != len(self.answers):
            raise ProbeError("a probe needs parts, and one answer per part")
        for number, part in enumerate(self.parts):
            if any(not 0 <= i < number for i in part.of):
                raise ProbeError("a part may only build on earlier parts")

    @property
    def has_indirect(self) -> bool:
        return any(part.indirect for part in self.parts)

    def question(self, wording: str = "plain") -> str:
        """The numbered parts, one a line; parts without an indirect wording stay plain."""
        if wording not in WORDINGS:
            raise ProbeError(f"wording must be one of {WORDINGS}")
        return "\n".join(
            f"{i}. {(part.indirect if wording == 'indirect' else None) or part.question}"
            for i, part in enumerate(self.parts, 1)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "group": self.group,
            "parts": [part.to_dict() for part in self.parts],
            "facts": list(self.facts),
            "answers": [list(a) if isinstance(a, tuple) else a for a in self.answers],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Probe:
        try:
            return cls(
                id=data["id"],
                kind=data["kind"],
                group=data.get("group", ""),
                parts=tuple(Part.from_dict(p) for p in data["parts"]),
                facts=tuple(data["facts"]),
                answers=tuple(tuple(a) if isinstance(a, list) else a for a in data["answers"]),
            )
        except (KeyError, TypeError) as exc:
            raise ProbeError(f"malformed probe: {exc!r}") from exc


def write_probes(path: Path, probes: Iterable[Probe]) -> int:
    rows = [json.dumps(p.to_dict(), ensure_ascii=False, sort_keys=True) for p in probes]
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return len(rows)


def read_probes(path: Path) -> list[Probe]:
    probes = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                probes.append(Probe.from_dict(json.loads(line)))
            except ValueError as exc:
                raise ProbeError(f"{path}:{number}: {exc}") from exc
    return probes


# -- graphs ------------------------------------------------------------------------


class GraphUnion:
    """Joins graphs that describe the same things under the same ids.

    :meth:`add` takes a graph whole or not at all: a node that exists with other
    content means the graphs disagree (two fictional worlds that drew the same
    name, a counterfactual copy of a real fact), and mixing them would make
    questions ambiguous.
    """

    _KINDS = ("sources", "entities", "facts", "procedures", "chunks")

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {kind: {} for kind in self._KINDS}

    def add(self, kg: KnowledgeGraph) -> bool:
        for kind in self._KINDS:
            for node in getattr(kg, kind):
                for other, known in self._nodes.items():
                    if node.id in known and (other != kind or known[node.id] != node):
                        return False
        for kind in self._KINDS:
            self._nodes[kind].update({node.id: node for node in getattr(kg, kind)})
        return True

    def graph(self, name: str) -> KnowledgeGraph:
        nodes = {k: tuple(v[i] for i in sorted(v)) for k, v in self._nodes.items()}
        return KnowledgeGraph(id=name, version="1", **nodes)

    def __len__(self) -> int:
        return sum(len(nodes) for nodes in self._nodes.values())


def source_name(record: Record) -> str:
    """Where a record's facts come from: ``worlds``, ``kqapro``, ``synth``, …"""
    name = record.provenance.generator.rsplit(".", 1)[-1]
    return record.group.split("-")[0] if name == "importers" else name


def composable(record: Record) -> bool:
    """Whether probes can be composed from the record's trace graph.

    It needs facts about entities: MuSiQue graphs hold text chunks only, and the
    facts of code traces are signatures and example calls.
    """
    trace = record.trace
    return trace is not None and trace.pattern != "code" and bool(trace.graph.facts)


def group_graph(records: Iterable[Record], name: str = "group") -> KnowledgeGraph:
    """The joined trace graphs of one leakage group.

    Graphs that contradict the ones before them are left out; counterfactual ones,
    which replace a real value, come last.
    """
    union = GraphUnion()
    for record in sorted(records, key=lambda r: (_counterfactual(r), r.id)):
        if record.trace is not None:
            union.add(record.trace.graph)
    return union.graph(name)


def taught_ids(record: Record) -> set[str]:
    """What the record's answer rests on: its citations and what its queries had to find."""
    rounds = record.trace.rounds if record.trace is not None else ()
    return set(record.citations).union(*(r.expect for r in rounds))


def _counterfactual(record: Record) -> bool:
    pattern = record.trace.pattern if record.trace is not None else ""
    return pattern == "counterfactual" or record.provenance.params.get("variant") == (
        "counterfactual"
    )


class FactIndex:
    """A graph with its facts indexed the way the operations read them."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg
        self.by_subject: dict[tuple[str, str], list[Fact]] = defaultdict(list)
        self.by_object: dict[tuple[str, str], list[Fact]] = defaultdict(list)
        self.predicates: dict[str, set[str]] = defaultdict(set)
        self.named: dict[str, set[str]] = defaultdict(set)
        for entity in kg.entities:
            self.named[plain(entity.name)].add(entity.id)
        for fact in sorted(kg.facts, key=lambda f: f.id):
            self.by_subject[fact.subject, fact.predicate].append(fact)
            self.predicates[fact.subject].add(fact.predicate)
            if fact.object is not None:
                self.by_object[fact.object, fact.predicate].append(fact)

    def entity(self, entity_id: str) -> Entity:
        try:
            return self.kg.entity(entity_id)
        except KeyError as exc:
            raise ProbeError(str(exc)) from exc

    def target(self, fact: Fact) -> str:
        """What a fact says: its value, or the name of its object."""
        return fact.value if fact.value is not None else self.entity(str(fact.object)).name


def resolve(index: FactIndex, parts: Sequence[Part]) -> list[Answer]:
    """The graph's answer to every part; :class:`ProbeError` if one has no single answer."""
    answers: list[Answer] = []
    for part in parts:
        if part.op in DERIVED:
            earlier = [answers[i] for i in part.of]
            names = [
                index.entity(str(parts[i].entity)).name if parts[i].entity else "" for i in part.of
            ]
            value = derive(part.op, [a.value for a in earlier], names)
            if value is None:
                raise ProbeError(f"{part.op} has no answer here")
            facts = dict.fromkeys(f for a in earlier for f in a.facts)
            answers.append(Answer(value, tuple(facts)))
            continue
        entity = part.entity or answers[part.of[0]].entity
        if entity is None:
            raise ProbeError("a part builds on an answer that is no entity")
        index.entity(entity)
        key = (entity, str(part.predicate))
        if part.op == "lookup":
            facts = index.by_subject.get(key, [])
            if len(facts) > 1:
                raise ProbeError(f"{key[0]} has several values for {key[1]!r}")
            answers.append(
                Answer(index.target(facts[0]), (facts[0].id,), facts[0].object)
                if facts
                else Answer(None)
            )
            continue
        facts = (index.by_object if part.op == "holders" else index.by_subject).get(key, [])
        found = [index.entity(f.subject).name if part.op == "holders" else index.target(f)
                 for f in facts]  # fmt: skip
        if not 1 <= len(found) <= MAX_LIST or len({plain(v) for v in found}) != len(found):
            raise ProbeError(f"{part.op} of {key} gives {len(found)} answers")
        answers.append(Answer(tuple(found), tuple(f.id for f in facts)))
    return answers


def derive(op: str, earlier: Sequence[Any], names: Sequence[str]) -> Value:
    """A derived answer from earlier ones (the graph's or a model's); ``None`` if it has none.

    ``names`` are the entities the earlier parts asked about, for ``greater``.
    """
    if any(is_null(value) for value in earlier):
        return None
    if op in ("count", "agree"):
        if not isinstance(earlier[0], (list, tuple)):
            return None
        if op == "count":
            return len(earlier[0])
        return all(matches(earlier[0][0], value) for value in earlier[0][1:])
    if op == "same":
        return matches(earlier[0], earlier[1])
    left, right = (quantity(str(value)) for value in earlier)
    if left is None or right is None or left[1] != right[1] or left[0] == right[0]:
        return None
    return names[0] if left[0] > right[0] else names[1]


def lookups(index: FactIndex, probe: Probe, limit: int) -> list[About]:
    """The ``about`` queries that answer ``probe``, in order, as a planner would ask them."""
    answers = resolve(index, probe.parts)
    queries = []
    for part in probe.parts:
        if part.op in GRAPH_OPS:
            entity = part.entity or answers[part.of[0]].entity
            relation = "object" if part.op == "holders" else "subject"
            queries.append(About(str(entity), relation=relation, limit=limit))
    return list(dict.fromkeys(queries))


def path_query(index: FactIndex, probe: Probe) -> FindPath | None:
    """A ``path`` query along the links of a probe that follows some, if it has one."""
    answers = resolve(index, probe.parts)
    start = probe.parts[0].entity
    if probe.kind == "chain":
        ends = [a.entity for a in answers if a.entity is not None]
        end = ends[-1] if ends else None
    elif probe.kind in ("link", "bridge") and answers[-1].value is True:
        end = probe.parts[1].entity
    else:
        return None
    return (
        None
        if start is None or end is None or start == end
        else FindPath(start, end, MAX_PATH_HOPS)
    )


def check(index: FactIndex, probe: Probe, limit: int) -> list[str]:
    """Why ``probe`` cannot be asked on this graph (empty: it can).

    The graph must still give the answers it was composed with, the names in the
    question must be unambiguous, no answer may stand in the question, and one
    ``about`` query of at most ``limit`` results must reach every fact it needs
    (and show the whole list where a missing entry matters).
    """
    try:
        answers = resolve(index, probe.parts)
        queries = lookups(index, probe, limit)
    except ProbeError as exc:
        return [f"unanswerable: {exc}"]
    problems = []
    if tuple(a.value for a in answers) != probe.answers:
        problems.append("changed: the graph gives other answers")
    for part in probe.parts:
        if part.entity and len(index.named[plain(index.entity(part.entity).name)]) != 1:
            problems.append(f"ambiguous: several entities are called like {part.entity}")
    if answer_in_question(probe):
        problems.append("leak: the question holds an answer")
    reached: set[str] = set()
    cut = False
    for query in queries:
        ids, truncated = reference_ids(index.kg, query)
        reached.update(ids)
        cut = cut or truncated
    if not set(probe.facts) <= reached:
        problems.append("unreachable: a lookup cuts off a fact")
    elif cut and any(p.op in ("holders", "values") or a.value is None
                     for p, a in zip(probe.parts, answers, strict=True)):  # fmt: skip
        problems.append("unreachable: a lookup is cut off")
    return problems


def answer_in_question(probe: Probe, wording: str = "plain") -> bool:
    """Whether the question states an answer that has to be looked up."""
    text = probe.question(wording)
    for part, answer in zip(probe.parts, probe.answers, strict=True):
        if part.op not in GRAPH_OPS or answer is None:
            continue
        values = answer if isinstance(answer, tuple) else (answer,)
        if any(mentions(text, str(value)) for value in values):
            return True
    return False


# -- composing ---------------------------------------------------------------------


def compose(
    kg: KnowledgeGraph,
    *,
    group: str = "",
    usable: Collection[str] | None = None,
    per_kind: int = 8,
    limit: int = MAX_LIST,
) -> list[Probe]:
    """Up to ``per_kind`` probes of every kind whose evidence is in ``usable``.

    ``usable`` are the facts a probe may rest on (default: all). Uniqueness and
    absence are always judged on the whole graph. The result depends only on the
    arguments. Every probe passes :func:`check` with ``limit``.
    """
    index = FactIndex(kg)
    facts = [
        f
        for f in kg.facts
        if (usable is None or f.id in usable) and not _IDENTIFIER_RE.search(f.predicate)
    ]
    single = [f for f in facts if len(index.by_subject[f.subject, f.predicate]) == 1]
    allowed = {f.id for f in facts}
    probes = []
    for kind, candidates in (
        ("chain", _chains(index, single)),
        ("compare", _comparisons(index, single)),
        ("link", _links(index, single)),
        ("bridge", _bridges(index, single)),
        ("holders", _holders(index, allowed)),
        ("profile", _profiles(index, single)),
        ("values", _values(index, allowed)),
    ):
        built = []
        for parts in candidates:
            try:
                answers = resolve(index, parts)
            except ProbeError:
                continue
            built.append(_probe(kind, parts, answers, group))
        if kind in ("link", "bridge"):
            built = _balanced(built)
        else:  # a list of one entry tests less than a longer one
            built.sort(key=lambda p: (p.answers[0:2] == (p.answers[0], 1), p.id))
        chosen = (p for p in built if not check(index, p, limit))
        probes += [p for p, _ in zip(chosen, range(per_kind), strict=False)]
    return probes


def spread(
    candidates: Iterable[Probe],
    count: int,
    features: Callable[[Probe], tuple[str, ...]],
    rank: Callable[[Probe], str],
    already: Iterable[Probe] = (),
) -> list[Probe]:
    """Pick up to ``count`` probes so that no feature repeats more often than it must.

    Earlier features weigh more; ``rank`` breaks ties. ``already`` were picked before.
    """
    buckets: dict[tuple[str, ...], list[Probe]] = defaultdict(list)
    for probe in sorted(candidates, key=rank, reverse=True):
        buckets[features(probe)].append(probe)
    used: Counter[tuple[int, str]] = Counter()
    for probe in already:
        used.update(enumerate(features(probe)))
    picked: list[Probe] = []
    while buckets and len(picked) < count:
        best = min(
            buckets,
            key=lambda f: (*(used[key] for key in enumerate(f)), rank(buckets[f][-1])),
        )
        picked.append(buckets[best].pop())
        used.update(enumerate(best))
        if not buckets[best]:
            del buckets[best]
    return picked


def _probe(kind: str, parts: Sequence[Part], answers: Sequence[Answer], group: str) -> Probe:
    facts = tuple(dict.fromkeys(f for a in answers for f in a.facts))
    values = tuple(a.value for a in answers)
    content = [kind, [[p.op, p.entity, p.predicate, p.of] for p in parts], facts, values]
    digest = hashlib.sha256(json.dumps(content).encode()).hexdigest()[:12]
    return Probe(f"pb-{digest}", kind, tuple(parts), facts, values, group)


def _balanced(probes: list[Probe]) -> list[Probe]:
    """As many probes answered no as yes, alternating."""
    probes = sorted(probes, key=lambda p: p.id)
    sides = [[p for p in probes if p.answers[-1] is side] for side in (True, False)]
    return [p for pair in zip(*sides, strict=False) for p in pair]


def _order(*ids: str) -> str:
    return hashlib.sha256("|".join(ids).encode()).hexdigest()


def _phrase(predicate: str) -> str:
    return f'"{predicate}"' if _ODD_PREDICATE_RE.search(predicate) else predicate


def _sentence(text: str) -> str:
    return text if text.endswith(".") else f"{text}."


def _ask(index: FactIndex, fact: Fact) -> Part:
    name = index.entity(fact.subject).name
    question = f"What is the {_phrase(fact.predicate)} of {name}?"
    return Part("lookup", question, entity=fact.subject, predicate=fact.predicate)


def _chains(index: FactIndex, single: Sequence[Fact]) -> Iterator[list[Part]]:
    """Two or three lookups, each about the entity the one before found."""
    of_subject: dict[str, list[Fact]] = defaultdict(list)
    for fact in single:
        of_subject[fact.subject].append(fact)

    def follow(path: list[Fact]) -> Iterator[list[Fact]]:
        if len(path) >= 2:
            yield path
        last = path[-1]
        if len(path) == 3 or last.object is None:
            return
        seen = {f.subject for f in path}
        for fact in of_subject[last.object]:
            if fact.subject not in seen and fact.object not in seen:
                yield from follow([*path, fact])

    for first in single:
        for path in follow([first]):
            parts = [_ask(index, path[0])]
            for number, fact in enumerate(path[1:]):
                kind = index.entity(fact.subject).type
                parts.append(
                    Part(
                        "lookup",
                        f"What is the {_phrase(fact.predicate)} of that {kind}?",
                        predicate=fact.predicate,
                        of=(number,),
                    )
                )
            yield parts


def _comparisons(index: FactIndex, single: Sequence[Fact]) -> Iterator[list[Part]]:
    """A number of two entities of one type, and which is larger."""
    groups: dict[tuple[str, str, str], list[Fact]] = defaultdict(list)
    for fact in single:
        number = quantity(fact.value) if fact.value is not None else None
        if number is not None:
            kind = index.entity(fact.subject).type
            groups[kind, fact.predicate, number[1]].append(fact)
    for (_, predicate, _), facts in sorted(groups.items()):
        for pair in combinations(facts, 2):
            left, right = sorted(pair, key=lambda f: _order(f.id, *sorted(p.id for p in pair)))
            names = [index.entity(f.subject).name for f in (left, right)]
            word = "later" if _LATER_RE.search(predicate) else "higher"
            yield [
                _ask(index, left),
                _ask(index, right),
                Part(
                    "greater",
                    f"Which of the two, {names[0]} or {names[1]}, has the {word} "
                    f"{_phrase(predicate)}?",
                    of=(0, 1),
                ),
            ]


def _links(index: FactIndex, single: Sequence[Fact]) -> Iterator[list[Part]]:
    """Two entities, one link each, and whether both lead to the same place."""
    to_object: dict[str, list[Fact]] = defaultdict(list)
    by_predicate: dict[str, list[Fact]] = defaultdict(list)
    for fact in single:
        if fact.object is not None:
            to_object[fact.object].append(fact)
            by_predicate[fact.predicate].append(fact)
    shared = [pair for facts in to_object.values() for pair in combinations(facts, 2)]
    apart = [
        pair
        for facts in by_predicate.values()
        for pair in combinations(facts, 2)
        if pair[0].object != pair[1].object
    ]
    for pair in (*shared, *apart):
        if pair[0].subject == pair[1].subject:
            continue
        left, right = sorted(pair, key=lambda f: _order(f.id, *sorted(p.id for p in pair)))
        yield [
            _ask(index, left),
            _ask(index, right),
            Part("same", "Are the answers of parts 1 and 2 the same?", of=(0, 1)),
        ]


def _bridges(index: FactIndex, single: Sequence[Fact]) -> Iterator[list[Part]]:
    """Two entities, two steps each, and whether both end in the same place."""
    into: dict[str, list[Fact]] = defaultdict(list)
    ends: dict[str, list[Fact]] = defaultdict(list)
    for fact in single:
        if fact.object is not None:
            into[fact.object].append(fact)
            ends[fact.predicate].append(fact)
    for predicate, facts in sorted(ends.items()):
        for pair in combinations([f for f in facts if into[f.subject]], 2):
            far = sorted(pair, key=lambda f: _order(f.id, *sorted(p.id for p in pair)))
            near = [min(into[f.subject], key=lambda n: _order(n.id, *(p.id for p in far)))
                    for f in far]  # fmt: skip
            touched = [near[0].subject, near[1].subject, far[0].subject, far[1].subject]
            if len({*touched, far[0].object, far[1].object}) < (
                5 if far[0].object == far[1].object else 6
            ):
                continue  # two steps that meet earlier, or lead back
            yield [
                _ask(index, near[0]),
                _ask(index, near[1]),
                *(
                    Part(
                        "lookup",
                        f"What is the {_phrase(predicate)} of the answer of part {i + 1}?",
                        predicate=predicate,
                        of=(i,),
                    )
                    for i in (0, 1)
                ),
                Part("same", "Are the answers of parts 3 and 4 the same?", of=(2, 3)),
            ]


def _holders(index: FactIndex, allowed: Collection[str]) -> Iterator[list[Part]]:
    """Everything that points to an entity through one predicate, and how many."""
    for (entity, predicate), facts in sorted(index.by_object.items()):
        if len(facts) > MAX_LIST or not all(f.id in allowed for f in facts):
            continue
        kinds = {index.entity(f.subject).type for f in facts}
        what = kinds.pop() if len(kinds) == 1 else "entry"
        name = index.entity(entity).name
        yield [
            Part(
                "holders",
                _sentence(f"List every {what} whose {_phrase(predicate)} is {name}"),
                entity=entity,
                predicate=predicate,
            ),
            Part("count", "How many entries does the list of part 1 have?", of=(0,)),
        ]


def _profiles(index: FactIndex, single: Sequence[Fact]) -> Iterator[list[Part]]:
    """Up to two attributes of an entity and one that only others of its type have."""
    by_type: dict[str, set[str]] = defaultdict(set)
    for entity in index.kg.entities:
        by_type[entity.type] |= index.predicates.get(entity.id, set())
    of_subject: dict[str, list[Fact]] = defaultdict(list)
    for fact in single:
        of_subject[fact.subject].append(fact)
    for subject, facts in sorted(of_subject.items()):
        entity = index.entity(subject)
        known = sorted(facts, key=lambda f: _order(subject, f.id))[:2]
        parts = [_ask(index, f) for f in known]
        lacking = [
            p
            for p in by_type[entity.type] - index.predicates[subject]
            if not _IDENTIFIER_RE.search(p)
        ]
        if lacking:
            predicate = min(lacking, key=lambda p: _order(subject, p))
            question = f"What is the {_phrase(predicate)} of {entity.name}?"
            absent = Part("lookup", question, entity=subject, predicate=predicate)
            parts.insert(int(_order(subject, "at"), 16) % (len(parts) + 1), absent)
        if len(parts) >= 2:
            yield parts


def _values(index: FactIndex, allowed: Collection[str]) -> Iterator[list[Part]]:
    """Every value recorded for one attribute, and whether they agree (or how many)."""
    for (entity, predicate), facts in sorted(index.by_subject.items()):
        if not 2 <= len(facts) <= MAX_LIST or not all(f.id in allowed for f in facts):
            continue
        name = index.entity(entity).name
        literal = all(f.value is not None for f in facts)
        yield [
            Part(
                "values",
                _sentence(f"List every {_phrase(predicate)} recorded for {name}"),
                entity=entity,
                predicate=predicate,
            ),
            Part("agree", "Do the recorded values of part 1 agree with each other?", of=(0,))
            if literal
            else Part("count", "How many entries does the list of part 1 have?", of=(0,)),
        ]


# -- comparing ---------------------------------------------------------------------


def plain(text: str) -> str:
    """``text`` for comparison: case, spacing, quotes and a leading article do not count."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = " ".join(text.split()).strip(" .,;:\"'“”‘’")
    return text.removeprefix("the ")


def mentions(text: str, phrase: str) -> bool:
    """Whether ``text`` holds the words of ``phrase`` in order (case and marks aside)."""
    phrase = _words(phrase)
    return bool(phrase) and f" {phrase} " in f" {_words(text)} "


def _words(text: str) -> str:
    return " ".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold()))


def quantity(text: str) -> tuple[float, str] | None:
    """``(number, unit)`` of a text that is one number, thousands separators allowed."""
    compact = re.sub(r"(?<=\d),(?=\d{3}\b)", "", plain(text))
    match = _QUANTITY_RE.fullmatch(compact)
    if match is None or _DATE_RE.fullmatch(compact):
        return None
    return float(match.group(1)), (match.group(2) or "").strip()


def is_null(value: Any) -> bool:
    return value is None or (isinstance(value, str) and plain(value) in _NULL_TEXTS)


def matches(expected: Any, given: Any) -> bool:
    """Whether two answers say the same: a graph's and a model's, or two of either.

    Lists match in any order. Numbers match by value; a unit may be left out but
    must not be another one. Dates match in either ``1988-06-09`` or ``1988/6/9`` form.
    """
    if is_null(expected) or is_null(given):
        return is_null(expected) and is_null(given)
    if isinstance(expected, (list, tuple)) or isinstance(given, (list, tuple)):
        if not (isinstance(expected, (list, tuple)) and isinstance(given, (list, tuple))):
            return False
        left = list(given)
        for value in expected:
            hit = next((i for i, other in enumerate(left) if matches(value, other)), None)
            if hit is None:
                return False
            left.pop(hit)
        return not left
    if isinstance(expected, bool) or isinstance(given, bool):
        return _truth(expected) is not None and _truth(expected) == _truth(given)
    first, second = plain(str(expected)), plain(str(given))
    if first == second:
        return True
    dates = [_DATE_RE.fullmatch(text) for text in (first, second)]
    if all(dates):
        return len({tuple(int(g) for g in d.groups()) for d in dates if d}) == 1
    numbers = [quantity(text) for text in (first, second)]
    if numbers[0] is None or numbers[1] is None or numbers[0][0] != numbers[1][0]:
        return False
    return numbers[0][1] == numbers[1][1] or "" in (numbers[0][1], numbers[1][1])


def _truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return {"yes": True, "true": True, "no": False, "false": False}.get(plain(str(value)))


# -- asking ------------------------------------------------------------------------


def build_probe_messages(question: str, context: ContextBundle | None) -> list[dict[str, str]]:
    """Chat messages of a probe (:data:`PROBE_FORMAT_VERSION`); ``None``: from memory."""
    if context is None:
        return [
            {"role": "system", "content": CLOSED_BOOK_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question:\n{question}"},
        ]
    return [
        {"role": "system", "content": PROBE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{serialize_context(context)}\n\n"
                                    f"Question:\n{question}"},
    ]  # fmt: skip


_GRAMMAR_TAIL = r"""
facts ::= "[" (id (", " id){0,15})? "]"
id ::= "\"" [a-zA-Z0-9] [a-zA-Z0-9._-]{0,127} "\""
text ::= item | number | "null"
list ::= "[" (entry (", " entry){0,15})? "]" | "null"
entry ::= item | number
number ::= "-"? ("0" | [1-9] [0-9]{0,15}) ("." [0-9]{1,9})?
item ::= "\"" first char{0,255} "\""
integer ::= [0-9]{1,6} | "null"
boolean ::= "true" | "false" | "null"
first ::= [a-zA-Z0-9] | [^\x00-\x7f] | "-" [0-9]
char ::= [^"\\\x00-\x1f] | "\\" ["\\/]
"""


def reply_grammar(probe: Probe) -> str:
    """The GBNF grammar of a reply: one entry of the right type per part.

    It fixes the shape, so a score never depends on JSON slips. Evidence comes
    before the value, so the model points at its source before it answers. A value
    may be a bare number, which formats 1 to 3 forced into quotes: models then wrote
    ``"}, {"``, ``"> 1676"`` or the number in words. A quoted value starts with a letter,
    a digit or a negative number.
    """
    entries = ' ", " '.join(
        rf'"{{\"facts\": " facts ", \"value\": " {part.answer_type} "}}"' for part in probe.parts
    )
    return rf'root ::= "{{\"answers\": [" {entries} "]}}"' + _GRAMMAR_TAIL


@dataclass(frozen=True)
class Reply:
    """The model's entry for one part."""

    value: Any
    facts: tuple[str, ...] = ()


def parse_reply(text: str, probe: Probe) -> list[Reply]:
    """One :class:`Reply` per part; :class:`ProbeError` if the reply is anything else."""
    start = text.find("{")
    if start < 0:
        raise ProbeError("the reply holds no JSON object")
    try:
        data, _ = json.JSONDecoder(parse_float=str).raw_decode(text, start)
    except (ValueError, RecursionError) as exc:
        raise ProbeError(f"the reply is not valid JSON: {exc}") from exc
    entries = data.get("answers")
    if not isinstance(entries, list) or len(entries) != len(probe.parts):
        raise ProbeError(f"the reply must hold {len(probe.parts)} answers")
    replies = []
    for entry in entries:
        if not isinstance(entry, dict) or "value" not in entry:
            raise ProbeError("every answer must be an object with a value")
        value, facts = entry["value"], entry.get("facts") or []
        if isinstance(value, (dict, float)) or not isinstance(facts, list):
            raise ProbeError("an answer has an unsupported type")
        if any(not isinstance(i, str) or not ID_RE.fullmatch(i) for i in facts):
            raise ProbeError("facts must list ids")
        replies.append(Reply(value, tuple(dict.fromkeys(facts))))
    return replies
