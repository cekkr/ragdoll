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

``conflict`` targets also give a gold-context ``conflicting`` record.

Every query is an ``about`` on an entity listed in the prompt, and every
entity has at most ``max_facts`` facts as subject, so one query returns all of
them (``ragdoll.config`` checks ``max_facts <= [planning] query_limit``). The
generator simulates the planner's stop rule (a round that adds nothing ends
planning) with the shared reference semantics of
:func:`ragdoll.graph_query.reference_ids`, so a trace's rounds are exactly the
rounds the engine runs; ``ragdoll.finetune.traces`` replays them to prove it.

A trace's graph is the closure the queries need: the first context, plus every
fact about each queried entity. Records of one world share a leakage group, so
test worlds are wholly unseen in training.

Deterministic for a given seed and :class:`~ragdoll.config.WorldsConfig`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ragdoll.config import WorldsConfig
from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite
from ragdoll.graph_query import About, reference_ids
from ragdoll.knowledge import Entity, Fact, KnowledgeGraph, Source
from ragdoll.records import Provenance, Record, Trace, TraceRound

GENERATOR = "ragdoll.dataset.worlds"
#: Bump when generated worlds, questions or answers change.
GENERATOR_VERSION = "1"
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


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def generate_worlds_records(config: WorldsConfig, seed: int) -> list[Record]:
    """All world records, world by world, pattern by pattern."""
    records: list[Record] = []
    for index in range(config.count):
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
    kg = KnowledgeGraph(
        id=f"world-{world_id}",
        version="1",
        sources=sources,
        entities=tuple(entities),
        facts=tuple(facts),
    )
    return World(id=world_id, kg=kg, conflicts=frozenset(conflicts))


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
        self.names = {e.id: e.name for e in self.kg.entities}
        self.numbers: dict[str, int] = {}

    def records(self) -> Iterator[Record]:
        builders = {
            "known": self._known,
            "chain": lambda: self._chain("chain"),
            "conflict": lambda: self._chain("conflict"),
            "missing": self._missing,
            "compare": self._compare,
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
        first = self._first_context(path, [start])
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

    # -- building blocks ------------------------------------------------------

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
        self, path: Sequence[Fact], named: Sequence[str], *, include: Sequence[Fact] = ()
    ) -> list[str]:
        """First context: ``include``, an anchor fact per named entity, distractors.

        Anchors are other facts about the entities the question names (what
        lexical retrieval finds for a name), never a fact the question needs.
        Distractors touch no entity of the path.
        """
        needed = {f.id for f in path} | {f"{f.id}-b" for f in path}
        items = [f.id for f in include]
        for entity in named:
            anchors = [f for f in self.about.get(entity, []) if f.id not in needed]
            if anchors:
                items.append(self.rng.choice(anchors).id)
        touched = set(named) | {f.subject for f in path} | {f.object for f in path}
        pool = [
            f
            for f in self.kg.facts
            if f.subject not in touched and f.object not in touched and f.id not in items
        ]
        items += [f.id for f in self.rng.sample(pool, min(self.config.distractors, len(pool)))]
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
        needed: Sequence[Fact],
        answer_keys: tuple[str, ...] = (),
        answerable: bool = True,
    ) -> Record:
        closure = list(first)
        for entity in queried:
            closure += [i for i in self._about(entity) if i not in closure]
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
            },
        )


def _about_plan(entity: str) -> dict:
    return {"action": "query", "queries": [{"op": "about", "entity": entity}]}


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


def _number(value: str | None) -> int:
    return int(str(value).split()[0])
