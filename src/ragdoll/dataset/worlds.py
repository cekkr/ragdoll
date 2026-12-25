"""Procedurally generated fictional worlds and query traces over them.

Every world is a small knowledge graph of invented entities (settlements,
regions, rivers, organizations, people, devices) with typed relations and
attributes, cited to invented sources. Nothing in it can be recalled from
pretraining, so a model trained on these traces must *ask the graph*: the
records teach when to query, which entity to query next, when the context is
already enough, when the graph lacks a fact, and when two sources disagree.

Trace patterns (``ragdoll.records.TRACE_PATTERNS``) produced here:

    known     the first context already holds the answer: reply "answer" at once
    chain     one ``about`` query per hop along a relation chain, then answer
    compare   ``about`` two entities in one round, then compare a number
    missing   the chain ends at an entity without the asked attribute: the answer
              says what was found and what is missing (what the graph must learn)
    conflict  the last fact has a contradicting twin from another source: the
              answer reports both (what the graph must fix)
    inverse   "which X has <entity> as its <relation>?": one ``about`` with
              ``"relation": "object"`` (the facts that point to the entity),
              optionally followed by an ``about`` on the entity it finds
    lookup    the question names an entity the context does not list: ``search``
              its name, then follow the chain with ``about`` queries
    procedure ``about`` a device to find its branching service procedure, then
              give the run of steps that applies to the reading the question
              states (``steps`` holds that run)

``conflict`` targets also give a gold-context ``conflicting`` record.
The opt-in ``evidence`` pattern gives three traces for the same two-hop question:
answer with all evidence visible, query for missing evidence, and query then
state the gap when the graph lacks the final fact. Each contains a plausible
value for the requested attribute on the wrong entity.
The opt-in ``profile`` pattern asks for two attributes of one entity, named or one
hop away. In two of three questions the graph records only one: the answer gives it
and says that no fact gives the other, instead of inventing a value or refusing.

Every ``about`` query names an entity listed in the prompt, and every entity
has at most ``max_facts`` facts as subject, so one query returns all of them
(``ragdoll.config`` checks ``max_facts <= [planning] query_limit``); inverse
questions are only asked about entities with at most ``max_facts`` facts
pointing to them. The generator simulates the planner's stop rule (a round that
adds nothing ends planning) with the shared reference semantics of
:func:`ragdoll.graph_query.reference_ids`, so a trace's rounds are exactly the
rounds the engine runs; ``ragdoll.finetune.traces`` replays them to prove it.

``search`` ranking is store-specific and has no reference result, so a
``lookup`` trace searches only words of the entity's name that no other name,
type, predicate or value of the world contains, and only for entities that at
most ``max_facts`` nodes mention (the entity, its facts, the facts pointing to
it). Every node of the trace graph that matches is then returned, whatever the
ranking. Generated lookups must still replay (``tests/dataset/test_worlds.py``).

A trace's graph is the closure the queries need: the first context, plus every
item each query returns. Records of one world share a leakage group, so
test worlds are wholly unseen in training.

Deterministic for a given seed and :class:`~ragdoll.config.WorldsConfig`.
"""

from __future__ import annotations

import dataclasses
import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ragdoll.config import WorldsConfig
from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite
from ragdoll.graph_query import About, Search, reference_ids
from ragdoll.knowledge import Entity, Fact, KnowledgeGraph, Procedure, Source, Step, Transition
from ragdoll.records import Provenance, Record, Trace, TraceRound

GENERATOR = "ragdoll.dataset.worlds"
#: Bump when generated worlds, questions or answers change (7: adds the opt-in ``profile``
#: pattern; other output unchanged).
GENERATOR_VERSION = "7"
#: Generated content is part of this repository's output.
LICENCE = "Apache-2.0"


@dataclass(frozen=True)
class _Attr:
    predicate: str
    low: int = 0
    high: int = 0
    unit: str = ""
    choices: tuple[str, ...] = ()

    @property
    def numeric(self) -> bool:
        return not self.choices

    def value(self, rng: random.Random) -> str:
        if self.choices:
            return rng.choice(self.choices)
        number = rng.randint(self.low, self.high)
        return f"{number} {self.unit}".strip()


_CLIMATES = ("arid", "temperate", "humid", "subarctic", "monsoonal", "alpine")
_TERRAINS = ("marshland", "highland", "steppe", "forest", "coastal plain", "karst")
_SECTORS = ("shipbuilding", "glassmaking", "cartography", "brewing", "textiles", "mining")
_PROFESSIONS = ("surveyor", "engineer", "archivist", "physician", "navigator", "glazier")

#: Entity type -> (attributes, relations as (predicate, target type)).
SCHEMA: dict[str, tuple[tuple[_Attr, ...], tuple[tuple[str, str], ...]]] = {
    "settlement": (
        (_Attr("population", 200, 90000), _Attr("founding year", 1100, 1990),
         _Attr("climate", choices=_CLIMATES)),
        (("region", "region"), ("river", "river")),
    ),
    "region": (
        (_Attr("area", 300, 40000, "km2"), _Attr("terrain", choices=_TERRAINS)),
        (("capital", "settlement"), ("governor", "person")),
    ),
    "river": (
        (_Attr("length", 20, 2400, "km"), _Attr("mean depth", 1, 40, "m")),
        (("source region", "region"), ("mouth settlement", "settlement")),
    ),
    "organization": (
        (_Attr("founding year", 1100, 2020), _Attr("staff count", 5, 20000),
         _Attr("sector", choices=_SECTORS)),
        (("headquarters", "settlement"), ("director", "person")),
    ),
    "person": (
        (_Attr("birth year", 1890, 2005), _Attr("profession", choices=_PROFESSIONS)),
        (("employer", "organization"), ("home town", "settlement")),
    ),
    "device": (
        (_Attr("mass", 1, 900, "kg"), _Attr("release year", 1900, 2030)),
        (("maker", "organization"), ("designer", "person")),
    ),
}  # fmt: skip

_SYLLABLES = (
    "ar", "bel", "cor", "dra", "el", "fen", "gor", "hal", "ist", "jor", "kel", "lun", "mar",
    "nor", "ost", "pel", "quin", "ros", "sal", "tor", "ul", "val", "wen", "xan", "yr", "zel",
    "bri", "dun", "ka", "mo", "ne", "ri", "su", "ta", "vo", "the",
)  # fmt: skip
_DECOR = {
    "region": ("Reach", "Vale", "March", "Downs"),
    "river": ("River",),
    "organization": ("Guild", "Works", "Collective", "Foundry", "Company"),
}

_QUESTION_TEMPLATES = (
    "What is the {p} of {path}?",
    "Find the {p} of {path}.",
    "I need to know the {p} of {path}.",
)

_INVERSE_TEMPLATES = (
    "Which {type} has {target} as {its} {p}?",
    "Name the {type} whose {p} is {target}.",
)
_INVERSE_HOP_TEMPLATES = (
    "What is the {attr} of the {type} whose {p} is {target}?",
    "Find the {attr} of the {type} whose {p} is {target}.",
)

_WORD_RE = re.compile(r"[^\W_]+")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def generate_worlds_records(config: WorldsConfig, seed: int) -> list[Record]:
    """All world records, world by world, pattern by pattern."""
    records: list[Record] = []
    for index in range(config.start_index, config.start_index + config.count):
        world = build_world(index, config, seed)
        records.extend(_Questions(world, config, seed).records())
    return records


class _Skip(Exception):
    """A candidate question does not fit the planner's rules; try another."""


@dataclass(frozen=True)
class World:
    id: str
    kg: KnowledgeGraph
    #: (subject, predicate) pairs that have a contradicting twin.
    conflicts: frozenset[tuple[str, str]]
    #: Procedure id -> (gauge, threshold, unit, lowest, highest reading).
    readings: dict[str, tuple[str, int, str, int, int]] = dataclasses.field(default_factory=dict)


def build_world(index: int, config: WorldsConfig, seed: int) -> World:
    """One fictional world (a valid knowledge graph)."""
    rng = random.Random(f"{seed}:world:{index}")
    world_id = f"w{index:05d}"
    sources = tuple(
        Source(id=f"src-{world_id}-{tag}", title=title, licence=LICENCE)
        for tag, title in (
            ("registry", "Civic registry (fictional)"),
            ("survey", "Survey notes (fictional)"),
            ("ledger", "Trade ledger (fictional)"),
        )
    )
    types = list(SCHEMA)
    kinds = [types[i % len(types)] for i in range(config.entities)]
    rng.shuffle(kinds)
    used: set[str] = set()
    entities = []
    for kind in kinds:
        name = _name(rng, kind, used)
        entities.append(
            Entity(id=f"e-{slug(name)}", type=kind, name=name, sources=(sources[0].id,))
        )
    entities.sort(key=lambda e: e.id)
    by_type: dict[str, list[Entity]] = {}
    for entity in entities:
        by_type.setdefault(entity.type, []).append(entity)

    facts: list[Fact] = []
    conflicts: set[tuple[str, str]] = set()
    for entity in entities:
        attrs, relations = SCHEMA[entity.type]
        options: list[tuple[str, object]] = [("attr", a) for a in attrs]
        options += [("rel", r) for r in relations if any(t.id != entity.id for t in by_type[r[1]])]
        rng.shuffle(options)
        # Leave room for one contradicting fact, so no subject exceeds max_facts.
        count = rng.randint(2, max(2, min(len(options), config.max_facts - 1)))
        own: list[Fact] = []
        for kind, option in options[:count]:
            source = rng.choice(sources).id
            if kind == "attr":
                attr: _Attr = option  # type: ignore[assignment]
                fact = Fact(
                    id=f"f-{slug(entity.name)}-{slug(attr.predicate)}",
                    subject=entity.id,
                    predicate=attr.predicate,
                    value=attr.value(rng),
                    sources=(source,),
                )
            else:
                predicate, target_type = option  # type: ignore[misc]
                target = rng.choice([t for t in by_type[target_type] if t.id != entity.id])
                fact = Fact(
                    id=f"f-{slug(entity.name)}-{slug(predicate)}",
                    subject=entity.id,
                    predicate=predicate,
                    object=target.id,
                    sources=(source,),
                )
            own.append(fact)
        valued = [f for f in own if f.value is not None]
        if valued and rng.random() < config.conflicts and len(own) < config.max_facts:
            first = rng.choice(valued)
            attr = next(a for a in attrs if a.predicate == first.predicate)
            other = first.value
            while other == first.value:
                other = attr.value(rng)
            twin_source = rng.choice([s.id for s in sources if s.id != first.sources[0]])
            own.append(
                Fact(
                    id=f"{first.id}-b",
                    subject=entity.id,
                    predicate=first.predicate,
                    value=other,
                    sources=(twin_source,),
                )
            )
            conflicts.add((entity.id, first.predicate))
        facts.extend(own)
    facts.sort(key=lambda f: f.id)
    procedures, readings = _procedures(index, entities, facts, sources, config, seed)
    kg = KnowledgeGraph(
        id=f"world-{world_id}",
        version="1",
        sources=sources,
        entities=tuple(entities),
        facts=tuple(facts),
        procedures=tuple(procedures),
    )
    return World(id=world_id, kg=kg, conflicts=frozenset(conflicts), readings=readings)


_GAUGES = (
    ("pressure", "kPa", 100, 900),
    ("temperature", "degrees", 20, 300),
    ("vibration", "mm/s", 2, 40),
    ("voltage", "V", 12, 480),
)
_PARTS = ("valve", "rotor", "coil", "filter", "bearing", "gasket", "lens", "spring", "belt")
_HIGH_ACTIONS = ("Replace the {part}", "Vent the {part}", "Remove the {part}")
_LOW_ACTIONS = ("Tighten the {part}", "Clean the {part}", "Oil the {part}")
_TASKS = ("Service", "Inspect", "Recalibrate")


def _procedures(
    index: int,
    entities: Sequence[Entity],
    facts: Sequence[Fact],
    sources: Sequence[Source],
    config: WorldsConfig,
    seed: int,
) -> tuple[list[Procedure], dict[str, tuple[str, int, str, int, int]]]:
    """Branching service procedures for a share of the devices.

    Five steps: switch off, read a gauge (branch on a threshold), one action
    per branch, switch back on. A device gets one only if it has room under
    ``max_facts`` (``about`` must return everything about it). Drawn from a
    separate random stream, so the facts of a world do not depend on it.
    """
    rng = random.Random(f"{seed}:procedures:{index}")
    held: dict[str, int] = {}
    for fact in facts:
        held[fact.subject] = held.get(fact.subject, 0) + 1
    procedures: list[Procedure] = []
    readings: dict[str, tuple[str, int, str, int, int]] = {}
    for entity in entities:
        if entity.type != "device" or rng.random() >= config.procedures:
            continue
        if held.get(entity.id, 0) >= config.max_facts:
            continue
        gauge, unit, low, high = rng.choice(_GAUGES)
        threshold = rng.randint(low + 1, high - 1)
        read_at, act_on = rng.sample(_PARTS, 2)
        task = rng.choice(_TASKS)
        pid = f"p-{slug(entity.name)}-{slug(task)}"
        ids = [f"{pid}.s{i}" for i in range(1, 6)]
        above = rng.choice(_HIGH_ACTIONS).format(part=act_on)
        below = rng.choice(_LOW_ACTIONS).format(part=act_on)
        steps = (
            Step(
                ids[0],
                f"Switch off {entity.name} and wait {rng.randint(2, 30)} minutes.",
                (Transition(ids[1]),),
            ),
            Step(
                ids[1],
                f"Read the {gauge} at the {read_at}.",
                (
                    Transition(ids[2], f"the {gauge} is above {threshold} {unit}"),
                    Transition(ids[3], f"the {gauge} is {threshold} {unit} or below"),
                ),
            ),
            Step(ids[2], f"{above} and log the reading.", (Transition(ids[4]),)),
            Step(ids[3], f"{below}.", (Transition(ids[4]),)),
            Step(ids[4], f"Switch {entity.name} back on."),
        )
        procedures.append(
            Procedure(
                id=pid,
                name=f"{task} {entity.name}",
                steps=steps,
                sources=(rng.choice(sources).id,),
                subject=entity.id,
            )
        )
        readings[pid] = (gauge, threshold, unit, low, high)
    return procedures, readings


def _name(rng: random.Random, kind: str, used: set[str]) -> str:
    while True:
        base = "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()
        if kind == "person":
            last = "".join(rng.choice(_SYLLABLES) for _ in range(2)).capitalize()
            name = f"{base} {last}"
        elif kind == "device":
            name = f"{base}-{rng.randint(2, 99)}"
        elif kind in _DECOR:
            name = f"{base} {rng.choice(_DECOR[kind])}"
        else:
            name = base
        if slug(name) not in used:
            used.add(slug(name))
            return name


_PROFILE_TEMPLATES = (
    "What are the {a} and the {b} of {path}?",
    "Give the {a} and the {b} of {path}.",
    "What is the {a} of {path}, and what is the {b}?",
    "I need two details of {path}: the {a} and the {b}. What are they?",
)


class _Questions:
    def __init__(self, world: World, config: WorldsConfig, seed: int):
        self.world = world
        self.kg = world.kg
        self.config = config
        self.seed = seed
        self.rng = random.Random(f"{seed}:questions:{world.id}")
        self.group = f"world-{world.id}"
        self.about: dict[str, list[Fact]] = {}
        for fact in self.kg.facts:
            self.about.setdefault(fact.subject, []).append(fact)
        self.pointing: dict[str, list[Fact]] = {}
        for fact in self.kg.facts:
            if fact.object is not None:
                self.pointing.setdefault(fact.object, []).append(fact)
        self.procedures: dict[str, list[Procedure]] = {}
        for proc in self.kg.procedures:
            if proc.subject is not None:
                self.procedures.setdefault(proc.subject, []).append(proc)
        self.names = {e.id: e.name for e in self.kg.entities}
        self.numbers: dict[str, int] = {}
        self._name_words = _name_word_counts(self.kg)

    def records(self) -> Iterator[Record]:
        builders = {
            "known": self._known,
            "chain": lambda: self._chain("chain"),
            "conflict": lambda: self._chain("conflict"),
            "missing": self._missing,
            "compare": self._compare,
            "inverse": self._inverse,
            "lookup": self._lookup,
            "procedure": self._procedure,
            "evidence": self._evidence,
            "profile": self._profile,
        }
        for pattern in self.config.patterns:
            made = 0
            seen: set[str] = set()
            for _attempt in range(self.config.questions * 20):
                if made >= self.config.questions:
                    break
                try:
                    built = builders[pattern]()
                except _Skip:
                    continue
                if built is None or built[0].question in seen:
                    continue
                seen.add(built[0].question)
                yield from built
                made += 1

    # -- patterns -------------------------------------------------------------

    def _known(self) -> tuple[Record, ...] | None:
        found = self._find_chain(self.rng.randint(1, min(2, self.config.max_hops)), "value")
        if found is None:
            return None
        start, path = found
        first = self._first_context(path, [start], include=path)
        return (
            self._record(
                "known",
                question=self._question(start, path[:-1], path[-1].predicate),
                answer=self._chain_answer(start, path),
                first=first,
                rounds=[TraceRound({"action": "answer"})],
                queried=[],
                needed=path,
                answer_keys=(path[-1].value,),
            ),
        )

    def _chain(self, pattern: str) -> tuple[Record, ...] | None:
        found = self._find_chain(self.rng.randint(1, self.config.max_hops), pattern)
        if found is None:
            return None
        start, path = found
        first = self._first_context(path, [start])
        queried = [start, *(f.object for f in path[:-1])]
        rounds = self._rounds(queried, path, first)
        question = self._question(start, path[:-1], path[-1].predicate)
        if pattern == "chain":
            answer = self._chain_answer(start, path)
            record = self._record(
                "chain",
                question=question,
                answer=answer,
                first=first,
                rounds=rounds,
                queried=queried,
                needed=path,
                answer_keys=(path[-1].value,),
            )
            return (record,)
        last = path[-1]
        twin = self.kg.node(f"{last.id}-b")
        clause = (
            f"The sources disagree about the {last.predicate} of {self.names[last.subject]}: "
            f"{last.value} {cite(last.id)} or {twin.value} {cite(twin.id)}."
        )
        answer = f"{self._chain_answer(start, path[:-1])} {clause}" if path[:-1] else clause
        record = self._record(
            "conflict",
            question=question,
            answer=answer,
            first=first,
            rounds=rounds,
            queried=queried,
            needed=[*path, twin],
            answer_keys=(last.value, twin.value),
        )
        return record, self._gold_conflict(record, [*path, twin])

    def _missing(self) -> tuple[Record, ...] | None:
        found = self._find_chain(self.rng.randint(1, self.config.max_hops), "missing")
        if found is None:
            return None
        start, path = found
        end = path[-1].object if path else start
        absent = self._missing_attr(end)
        if absent is None:
            return None
        first = self._first_context(path, [start], extra_predicate=absent)
        queried = [start, *(f.object for f in path)]
        rounds = self._rounds(queried, path, first)
        parts = [NOT_IN_CONTEXT]
        if path:
            parts.append(self._chain_answer(start, path))
        parts.append(f"No fact gives the {absent} of {self.names[end]}.")
        return (
            self._record(
                "missing",
                question=self._question(start, path, absent),
                answer=" ".join(parts),
                first=first,
                rounds=rounds,
                queried=queried,
                needed=path,
                answerable=False,
            ),
        )

    def _compare(self) -> tuple[Record, ...] | None:
        for _attempt in range(50):
            kind = self.rng.choice(list(SCHEMA))
            attr = self.rng.choice([a for a in SCHEMA[kind][0] if a.numeric])
            holders = [
                f
                for f in self.kg.facts
                if f.predicate == attr.predicate
                and self.kg.entity(f.subject).type == kind
                and (f.subject, f.predicate) not in self.world.conflicts
            ]
            if len(holders) < 2:
                continue
            a, b = self.rng.sample(holders, 2)
            if _number(a.value) == _number(b.value):
                continue
            higher = self.rng.random() < 0.5
            word = "higher" if higher else "lower"
            win, lose = (a, b) if (_number(a.value) > _number(b.value)) == higher else (b, a)
            na, nb = self.names[a.subject], self.names[b.subject]
            question = self.rng.choice(
                (
                    f"Which has the {word} {attr.predicate}, {na} or {nb}?",
                    f"Of {na} and {nb}, which one has the {word} {attr.predicate}?",
                )
            )
            first = self._first_context([a, b], [a.subject, b.subject])
            rounds = [
                TraceRound(
                    {
                        "action": "query",
                        "queries": [
                            {"op": "about", "entity": a.subject},
                            {"op": "about", "entity": b.subject},
                        ],
                    },
                    (a.id, b.id),
                ),
                TraceRound({"action": "answer"}),
            ]
            answer = (
                f"{self.names[win.subject]} has the {word} {attr.predicate}: {win.value} "
                f"{cite(win.id)}, against {lose.value} {cite(lose.id)} for "
                f"{self.names[lose.subject]}."
            )
            return (
                self._record(
                    "compare",
                    question=question,
                    answer=answer,
                    first=first,
                    rounds=rounds,
                    queried=[a.subject, b.subject],
                    needed=[a, b],
                    answer_keys=(self.names[win.subject],),
                ),
            )
        return None

    def _inverse(self) -> tuple[Record, ...] | None:
        """``about`` the facts pointing to a named entity, maybe one hop further."""
        two = self.config.max_hops > 1 and self.rng.random() < 0.5
        for _attempt in range(50):
            link = self.rng.choice([f for f in self.kg.facts if f.object is not None])
            target, holder = link.object, link.subject
            same = [f for f in self.pointing[target] if f.predicate == link.predicate]
            if len(same) != 1:
                continue  # the answer must be unique
            path = [link]
            if two:
                values = [
                    f
                    for f in self.about.get(holder, [])
                    if f.value is not None and (holder, f.predicate) not in self.world.conflicts
                ]
                if not values:
                    continue
                path.append(self.rng.choice(values))
            first = self._first_context(path, [target])
            inverse = About(entity=target, relation="object")
            steps = [(inverse, (link.id,))]
            if two:
                steps.append((About(entity=holder), (path[1].id,)))
            try:
                rounds, found = self._query_rounds(steps, first)
            except _Skip:
                continue
            kind = self.kg.entity(holder).type
            fill = {
                "type": kind,
                "p": link.predicate,
                "target": self.names[target],
                "its": "their" if kind == "person" else "its",
            }
            answer = (
                f"The {kind} whose {link.predicate} is {self.names[target]} is "
                f"{self.names[holder]} {cite(link.id)}"
            )
            if two:
                fact = path[1]
                question = self.rng.choice(_INVERSE_HOP_TEMPLATES).format(
                    attr=fact.predicate, **fill
                )
                answer += f", and the {fact.predicate} of {self.names[holder]} is {fact.value} "
                answer += cite(fact.id)
                keys = (fact.value,)
            else:
                question = self.rng.choice(_INVERSE_TEMPLATES).format(**fill)
                keys = (self.names[holder],)
            return (
                self._record(
                    "inverse",
                    question=question,
                    answer=answer + ".",
                    first=first,
                    rounds=rounds,
                    queried=[],
                    found=found,
                    needed=path,
                    answer_keys=keys,
                ),
            )
        return None

    def _evidence(self) -> tuple[Record, ...]:
        """One two-hop question with sufficient, recoverable, and absent evidence."""
        reverse = self.rng.random() < 0.5
        link = self.rng.choice([f for f in self.kg.facts if f.object is not None])
        target, holder = (link.object, link.subject) if reverse else (link.subject, link.object)
        if target == holder:
            raise _Skip("the link must lead to a different entity")
        if reverse and sum(f.predicate == link.predicate for f in self.pointing[target]) != 1:
            raise _Skip("the inverse relation is ambiguous")
        values = [
            f
            for f in self.about.get(holder, [])
            if f.value is not None and (holder, f.predicate) not in self.world.conflicts
        ]
        if not values:
            raise _Skip("the holder has no unambiguous attribute")
        value = self.rng.choice(values)
        decoys = [
            f
            for f in self.kg.facts
            if f.predicate == value.predicate
            and f.value is not None
            and f.value != value.value
            and f.subject not in (holder, target)
        ]
        if not decoys:
            raise _Skip("no plausible value on a different entity")

        first = self._first_context([link, value], [target])
        if all(self.kg.node(i).subject != target for i in first):
            raise _Skip("the named entity needs an anchor fact")
        decoy = self.rng.choice(decoys).id
        if decoy not in first:
            first.insert(self.rng.randrange(len(first) + 1), decoy)
        required_steps: list[tuple[object, tuple[str, ...]]] = []
        if self.rng.random() < 0.5:
            first.insert(self.rng.randrange(len(first) + 1), link.id)
        else:
            relation = "object" if reverse else "subject"
            required_steps.append((About(entity=target, relation=relation), (link.id,)))
        required_steps.append((About(entity=holder), (value.id,)))
        rounds, found = self._query_rounds(required_steps, first)

        if reverse:
            kind = self.kg.entity(holder).type
            question = self.rng.choice(_INVERSE_HOP_TEMPLATES).format(
                type=kind,
                p=link.predicate,
                target=self.names[target],
                its="their" if kind == "person" else "its",
                attr=value.predicate,
            )
        else:
            question = self._question(target, [link], value.predicate)
        query = self._record(
            "evidence_query",
            question=question,
            answer=f"{self._chain_answer(link.subject, [link])} {self._chain_answer(holder, [value])}",
            first=first,
            rounds=rounds,
            queried=[],
            found=found,
            needed=[link, value],
            answer_keys=(value.value,),
        )
        assert query.trace is not None
        graph = query.trace.graph
        ready_items = list(dict.fromkeys([*first, link.id, value.id]))
        self.rng.shuffle(ready_items)
        ready = dataclasses.replace(
            query,
            id=query.id.replace(".evidence_query.", ".evidence_ready."),
            context=ContextBundle.from_graph(graph, ready_items),
            trace=Trace("evidence_ready", graph, (TraceRound({"action": "answer"}),)),
            provenance=self._provenance("evidence_ready", 1),
        )
        missing_graph = graph.subgraph(i for i in (*first, *found) if i != value.id)
        missing_rounds, _ = self._query_rounds(
            [*required_steps[:-1], (required_steps[-1][0], ())], first, graph=missing_graph
        )
        missing = dataclasses.replace(
            query,
            id=query.id.replace(".evidence_query.", ".evidence_missing."),
            answer=(
                f"{NOT_IN_CONTEXT} {self._chain_answer(link.subject, [link])} "
                f"No fact gives the {value.predicate} of {self.names[holder]}."
            ),
            answerable=False,
            citations=(link.id,),
            answer_keys=(),
            context=ContextBundle.from_graph(missing_graph, first),
            trace=Trace("evidence_missing", missing_graph, tuple(missing_rounds)),
            provenance=self._provenance("evidence_missing", len(missing_rounds)),
        )
        return ready, query, missing

    def _profile(self) -> tuple[Record, ...]:
        """Two attributes of one entity; often the graph records only one of them."""
        path: list[Fact] = []
        if self.rng.random() < 0.5:
            link = self.rng.choice([f for f in self.kg.facts if f.object is not None])
            if link.subject == link.object or (link.subject, link.predicate) in (
                self.world.conflicts
            ):
                raise _Skip("the link must lead to one other entity")
            path, start, end = [link], link.subject, link.object
        else:
            start = end = self.rng.choice(self.kg.entities).id
        values = [
            f
            for f in self.about.get(end, [])
            if f.value is not None and (end, f.predicate) not in self.world.conflicts
        ]
        absent = self._missing_attr(end)
        complete = self.rng.random() < 1 / 3
        if len(values) < (2 if complete else 1) or not (complete or absent):
            raise _Skip("not enough attributes")
        given = self.rng.sample(values, 2 if complete else 1)
        asked = [f.predicate for f in given] + ([] if complete else [str(absent)])
        self.rng.shuffle(asked)
        needed = [*path, *sorted(given, key=lambda f: asked.index(f.predicate))]
        first = self._first_context(
            needed, [start], extra_predicate=None if complete else str(absent)
        )
        if all(self.kg.node(i).subject != start for i in first):
            raise _Skip("the named entity needs an anchor fact")
        steps: list[tuple[object, tuple[str, ...]]] = [
            (About(entity=fact.subject), (fact.id,)) for fact in path
        ]
        steps.append((About(entity=end), tuple(f.id for f in given)))
        rounds, found = self._query_rounds(steps, first)
        phrase = self.names[start]
        for fact in path:
            phrase = f"the {fact.predicate} of {phrase}"
        question = self.rng.choice(_PROFILE_TEMPLATES).format(a=asked[0], b=asked[1], path=phrase)
        parts = [self._chain_answer(start, path)] if path else []
        clauses = {f.predicate: self._chain_answer(end, [f]) for f in given}
        gap = f"No fact gives the {absent} of {self.names[end]}."
        parts += [clauses.get(predicate, gap) for predicate in asked]
        return (
            self._record(
                "profile",
                question=question,
                answer=" ".join(parts),
                first=first,
                rounds=rounds,
                queried=[],
                found=found,
                needed=needed,
                answer_keys=(
                    *(str(f.value) for f in needed[len(path) :]),
                    *(() if complete else (f"no fact gives the {absent}",)),
                ),
            ),
        )

    def _lookup(self) -> tuple[Record, ...] | None:
        """``search`` the name of an entity the context does not list, then follow a chain."""
        found_chain = self._find_chain(self.rng.randint(1, min(2, self.config.max_hops)), "value")
        if found_chain is None:
            return None
        start, path = found_chain
        text = self._search_text(start)
        mentions = [start, *(f.id for f in self.about.get(start, []))]
        mentions += [f.id for f in self.pointing.get(start, [])]
        mentions += [p.id for p in self.procedures.get(start, [])]
        if text is None or len(mentions) > self.config.max_facts:
            raise _Skip("the search result would depend on the ranking")
        first = self._first_context(path, [])
        steps: list[tuple[object, tuple[str, ...]]] = [(Search(text=text), (path[0].id,))]
        steps += [(About(entity=f.subject), (f.id,)) for f in path[1:]]
        rounds, found = self._query_rounds(steps, first, search_hits=mentions)
        return (
            self._record(
                "lookup",
                question=self._question(start, path[:-1], path[-1].predicate),
                answer=self._chain_answer(start, path),
                first=first,
                rounds=rounds,
                queried=[],
                found=found,
                needed=path,
                answer_keys=(path[-1].value,),
            ),
        )

    def _procedure(self) -> tuple[Record, ...] | None:
        """``about`` a device, then the run of its procedure that a stated reading selects."""
        if not self.kg.procedures:
            return None
        proc = self.rng.choice(self.kg.procedures)
        device = proc.subject
        assert device is not None
        gauge, threshold, unit, low, high = self.world.readings[proc.id]
        above = self.rng.random() < 0.5
        reading = (
            self.rng.randint(threshold + 1, high) if above else self.rng.randint(low, threshold)
        )
        first_step, check, if_above, if_below, last = proc.steps
        taken = if_above if above else if_below
        condition = check.next[0 if above else 1].when
        first = self._first_context([], [device])
        rounds, found = self._query_rounds([(About(entity=device), (proc.id,))], first)
        verb = proc.name.split()[0].lower()
        name = self.names[device]
        question = self.rng.choice(
            (
                f"What are the steps to {verb} {name} when its {gauge} reads {reading} {unit}?",
                f"The {gauge} of {name} reads {reading} {unit}. How do I {verb} it?",
            )
        )
        answer = "\n".join(
            (
                f"To {verb} {name} {cite(proc.id)} with a {gauge} of {reading} {unit}:",
                f"1. {first_step.text} {cite(first_step.id)}",
                f"2. {check.text} {cite(check.id)} At {reading} {unit}, {condition}.",
                f"3. {taken.text} {cite(taken.id)}",
                f"4. {last.text} {cite(last.id)}",
            )
        )
        return (
            self._record(
                "procedure",
                question=question,
                answer=answer,
                first=first,
                rounds=rounds,
                queried=[],
                found=found,
                needed=[proc],
                answer_keys=(taken.text.split(" and ")[0].rstrip("."),),
                steps=(first_step.id, check.id, taken.id, last.id),
            ),
        )

    # -- building blocks ------------------------------------------------------

    def _query_rounds(
        self,
        steps: Sequence[tuple[object, tuple[str, ...]]],
        first: Sequence[str],
        *,
        search_hits: Sequence[str] = (),
        graph: KnowledgeGraph | None = None,
    ) -> tuple[list[TraceRound], list[str]]:
        """One round per ``(query, expected ids)``, then ``answer``; and every item found.

        A ``search`` finds ``search_hits`` (the caller proved the result does
        not depend on ranking). Each round must add an item (the stop rule) and
        return its expected ids, and no ``about`` may be truncated. A final query
        with no expected ids can end a trace through the planner's stop rule.
        """
        if graph is None:
            graph = self.kg
        rounds: list[TraceRound] = []
        known = set(first)
        found: list[str] = []
        for index, (query, expect) in enumerate(steps):
            if isinstance(query, Search):
                ids = list(search_hits)
            else:
                assert isinstance(query, About)
                result, truncated = reference_ids(
                    graph, dataclasses.replace(query, limit=self.config.max_facts)
                )
                if truncated:
                    raise _Skip("an about query would be truncated")
                ids = list(result)
            items = [i for i in ids if not isinstance(graph.node(i), Entity)]
            if any(e not in ids for e in expect):
                raise _Skip("a round does not return what it expects")
            reply = {"action": "query", "queries": [_query_json(query)]}
            rounds.append(TraceRound(reply, expect))
            if not any(i not in known for i in items):
                if index == len(steps) - 1 and not expect:
                    return rounds, found
                raise _Skip("every intermediate round must add an item")
            known.update(items)
            found += [i for i in items if i not in found]
        rounds.append(TraceRound({"action": "answer"}))
        return rounds, found

    def _search_text(self, entity: str) -> str | None:
        """Words of the entity's name that nothing else in the world contains."""
        words = [
            w for w in _WORD_RE.findall(self.names[entity]) if self._name_words.get(w.lower()) == 1
        ]
        return " ".join(words) or None

    def _find_chain(self, hops: int, final: str) -> tuple[str, list[Fact]] | None:
        """A start entity and the facts along a chain of ``hops`` entities.

        ``final`` is ``value``/``chain`` (the last fact is a plain value),
        ``conflict`` (a value with a contradicting twin) or ``missing`` (only the
        ``hops - 1`` relation facts; the last entity lacks an attribute of its
        type).
        """
        relations = [f for f in self.kg.facts if f.object is not None]
        for _attempt in range(50):
            start = self.rng.choice(self.kg.entities).id
            path: list[Fact] = []
            current = start
            visited = {start}
            for _hop in range(hops - 1):
                options = [f for f in relations if f.subject == current and f.object not in visited]
                if not options:
                    break
                step = self.rng.choice(options)
                path.append(step)
                current = step.object
                visited.add(current)
            if len(path) != hops - 1:
                continue
            if final == "missing":
                if self._missing_attr(current) is not None:
                    return start, path
                continue
            values = [f for f in self.about.get(current, []) if f.value is not None]
            conflicted = [(f.subject, f.predicate) in self.world.conflicts for f in values]
            if final == "conflict":
                values = [f for f, c in zip(values, conflicted) if c and not f.id.endswith("-b")]
            else:
                values = [f for f, c in zip(values, conflicted) if not c]
            if values:
                return start, [*path, self.rng.choice(values)]
        return None

    def _rounds(
        self, queried: Sequence[str], path: Sequence[Fact], first: Sequence[str]
    ) -> list[TraceRound]:
        """One ``about`` round per queried entity, then ``answer``.

        Checks the planner's stop rule: each round must add an item.
        """
        rounds = []
        known = set(first)
        for index, entity in enumerate(queried):
            found = self._about(entity)
            if not any(i not in known for i in found):
                raise _Skip("every round must add an item")
            known.update(found)
            expect: list[str] = []
            if index < len(path) and path[index].subject == entity:
                expect.append(path[index].id)
                if f"{path[index].id}-b" in self.kg:
                    expect.append(f"{path[index].id}-b")
            rounds.append(TraceRound(_about_plan(entity), tuple(expect)))
        rounds.append(TraceRound({"action": "answer"}))
        return rounds

    def _about(self, entity: str) -> list[str]:
        ids, truncated = reference_ids(self.kg, About(entity=entity, limit=self.config.max_facts))
        if truncated:
            raise _Skip("an entity has more facts than max_facts")
        return list(ids)

    def _missing_attr(self, entity: str) -> str | None:
        node = self.kg.entity(entity)
        have = {f.predicate for f in self.about.get(entity, [])}
        absent = [a.predicate for a in SCHEMA[node.type][0] if a.predicate not in have]
        return self.rng.choice(absent) if absent else None

    def _first_context(
        self,
        path: Sequence[Fact],
        named: Sequence[str],
        *,
        include: Sequence[Fact] = (),
        extra_predicate: str | None = None,
    ) -> list[str]:
        """First context: ``include``, an anchor fact per named entity, distractors.

        Anchors are other facts about the entities the question names (what
        lexical retrieval finds for a name), never a fact the question needs.
        Distractors touch no entity of the path. Matched distractors give the
        same predicate on another entity, including an attribute that is missing.
        """
        needed = {f.id for f in path} | {f"{f.id}-b" for f in path}
        items = [f.id for f in include]
        for entity in named:
            anchors = [f for f in self.about.get(entity, []) if f.id not in needed]
            if anchors:
                items.append(self.rng.choice(anchors).id)
        touched = set(named) | {f.subject for f in path}
        touched |= {f.object for f in path if f.object is not None}
        pool = [
            f
            for f in self.kg.facts
            if f.subject not in touched and f.object not in touched and f.id not in items
        ]
        if self.config.matched_distractors:
            predicates = {f.predicate for f in path}
            if extra_predicate is not None:
                predicates.add(extra_predicate)
            # Randomize ties without changing how the default configuration samples.
            self.rng.shuffle(pool)
            pool.sort(key=lambda f: f.predicate not in predicates)
            chosen = pool[: self.config.distractors]
        else:
            chosen = self.rng.sample(pool, min(self.config.distractors, len(pool)))
        items += [f.id for f in chosen]
        self.rng.shuffle(items)
        return list(dict.fromkeys(items))

    def _chain_answer(self, start: str, path: Sequence[Fact]) -> str:
        clauses = []
        subject = self.names[start]
        for fact in path:
            target = fact.value if fact.value is not None else self.names[fact.object]
            clauses.append(f"the {fact.predicate} of {subject} is {target} {cite(fact.id)}")
            subject = target
        return _sentence(", and ".join(clauses))

    def _question(self, start: str, path: Sequence[Fact], predicate: str) -> str:
        phrase = self.names[start]
        for fact in path:
            phrase = f"the {fact.predicate} of {phrase}"
        return self.rng.choice(_QUESTION_TEMPLATES).format(p=predicate, path=phrase)

    def _record(
        self,
        pattern: str,
        *,
        question: str,
        answer: str,
        first: Sequence[str],
        rounds: Sequence[TraceRound],
        queried: Sequence[str],
        needed: Sequence[Fact | Procedure],
        answer_keys: tuple[str, ...] = (),
        answerable: bool = True,
        found: Sequence[str] = (),
        steps: tuple[str, ...] = (),
    ) -> Record:
        closure = list(first)
        for entity in queried:
            closure += [i for i in self._about(entity) if i not in closure]
        closure += [i for i in found if i not in closure]
        closure += [f.id for f in needed if f.id not in closure]
        graph = self.kg.subgraph(closure)
        self.numbers[pattern] = self.numbers.get(pattern, 0) + 1
        return Record(
            id=f"wd.{self.world.id}.{pattern}.{self.numbers[pattern]:02d}",
            task_type="query_trace",
            split="train",
            group=self.group,
            question=question,
            answer=answer,
            answerable=answerable,
            context=ContextBundle.from_graph(graph, first),
            provenance=self._provenance(pattern, len(rounds)),
            citations=tuple(f.id for f in needed),
            answer_keys=answer_keys,
            steps=steps,
            trace=Trace(pattern=pattern, graph=graph, rounds=tuple(rounds)),
        )

    def _gold_conflict(self, trace_record: Record, facts: Sequence[Fact]) -> Record:
        items = [f.id for f in facts]
        pool = [f.id for f in self.kg.facts if f.id not in items and f.subject != facts[-1].subject]
        items += self.rng.sample(pool, min(self.config.distractors, len(pool)))
        self.rng.shuffle(items)
        return Record(
            id=trace_record.id.replace(".conflict.", ".conflicting."),
            task_type="conflicting",
            split=trace_record.split,
            group=self.group,
            question=trace_record.question,
            answer=trace_record.answer,
            answerable=True,
            context=ContextBundle.from_graph(self.kg, items),
            provenance=self._provenance("conflicting", 0),
            citations=trace_record.citations,
            answer_keys=trace_record.answer_keys,
        )

    def _provenance(self, pattern: str, rounds: int) -> Provenance:
        return Provenance(
            generator=GENERATOR,
            generator_version=GENERATOR_VERSION,
            source=f"world:{self.world.id}@seed{self.seed}",
            licence=LICENCE,
            params={
                "seed": self.seed,
                "world": self.world.id,
                "pattern": pattern,
                "rounds": rounds,
                "entities": self.config.entities,
                "max_facts": self.config.max_facts,
                **({"matched_distractors": True} if self.config.matched_distractors else {}),
            },
        )


def _about_plan(entity: str) -> dict:
    return {"action": "query", "queries": [{"op": "about", "entity": entity}]}


def _query_json(query: object) -> dict:
    """The reply form of a generated query: only the keys a model writes."""
    if isinstance(query, Search):
        return {"op": "search", "text": query.text}
    assert isinstance(query, About)
    data = {"op": "about", "entity": query.entity}
    if query.relation != "subject":
        data["relation"] = query.relation
    return data


def _name_word_counts(kg: KnowledgeGraph) -> dict[str, int]:
    """How often each lower-cased word occurs in the world's searchable text.

    Entity names count once per entity; a word of any type, predicate, value
    or source title, or of a procedure (apart from its subject's name), counts
    as common (2), so it is never a search word.
    """
    counts: dict[str, int] = {}
    for entity in kg.entities:
        for word in set(_WORD_RE.findall(entity.name.lower())):
            counts[word] = counts.get(word, 0) + 1
    common = [e.type for e in kg.entities] + [s.title for s in kg.sources]
    common += [f.predicate for f in kg.facts] + [f.value for f in kg.facts if f.value]
    names = {e.id: e.name for e in kg.entities}
    for proc in kg.procedures:
        own = set(_WORD_RE.findall(names[proc.subject].lower())) if proc.subject else set()
        texts = [proc.name, *proc.preconditions]
        texts += [s.text for s in proc.steps] + [
            t.when for s in proc.steps for t in s.next if t.when
        ]
        common += [" ".join(w for w in _WORD_RE.findall(t.lower()) if w not in own) for t in texts]
    for text in common:
        for word in _WORD_RE.findall(text.lower()):
            counts[word] = 2
    return counts


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


def _number(value: str | None) -> int:
    return int(str(value).split()[0])
