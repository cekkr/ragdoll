"""LLM-guided step-by-step query traces over knowledge sources, checked against the graph.

    python -m ragdoll.dataset.synth CONFIG     # kind = "teacher" with a [synth] section

The template generators (``ragdoll.dataset.worlds``, the importers) write
questions from fixed patterns. Here a teacher model (``[inference]``; by default
the local reference GGUF) writes the reasoning a person would follow, while
code keeps every step true to the graph:

1. code draws a **chain of facts** from a knowledge source: a start entity,
   ``min_hops - 1`` to ``max_hops - 1`` relation facts (followed forwards or
   backwards: "the company whose headquarters is X") and a value fact of the
   last entity, the answer;
2. the teacher writes the **sub-question of each step** and one natural
   **question** that needs them all, naming only the start entity (or refuses
   a chain that makes no sensible question); code checks the question: one
   question, the start name verbatim, no intermediate name, no answer, no new
   name or number, the asked attribute kept;
3. code derives the **graph queries** of each step (``about`` the current
   entity, ``"relation": "object"`` for a backward hop) with the shared
   reference semantics (:func:`ragdoll.graph_query.reference_ids`), so each
   round provably returns the fact the next step needs, and builds the trace
   graph and a first context (an anchor fact naming the start entity plus
   distractors: the asked attribute on other entities);
4. the teacher writes a **step-by-step answer**: one sentence per fact with its
   citation, then the answer; code checks it like teacher rewrites
   (``ragdoll.dataset.teacher.check_answer``: exactly the chain's citations, the
   answer key, no unsupported names or numbers) plus the citation order; a
   template answer is used when no reply passes.

Sources (``[synth] sources``):

``worlds``  fresh fictional worlds (``worlds_start``...), as in
            ``ragdoll.dataset.worlds``: nothing can come from pretraining;
``kqapro``  neighbourhoods of **real** Wikidata entities from the KQA Pro
            knowledge base (``kqapro_kb``), which the reference model may know.

Variants of one chain (same question, same leakage group, so same split):

``plain``           the graph as it is (pattern ``chain``, ``inverse`` when a hop
                    goes backwards);
``counterfactual``  real entities only: the answer fact holds another real value
                    of the same attribute (pattern ``counterfactual``); the real
                    value is ``provenance.params.real_answer``;
``absent``          the answer fact is removed from the graph (pattern
                    ``missing``): the model must say the graph lacks it, even
                    when it remembers the real value (``real_answer`` again).

Together they teach that the answer follows the graph, never the model's
memory, and :mod:`ragdoll.finetune.metrics` scores ``parametric_leak`` on them.

Output in ``runs/teacher/<UTC>-<name>/``: the records as a dataset directory
(``train/validation/test.jsonl``, ``manifest.json``, ``validation.json``; its
test split is a held-out probe), ``patches.jsonl`` (``add`` patches of the train
and validation records, for ``[curate] synth_run``), ``results.jsonl`` (every
model reply and its problems) and ``synth.json``. Entities of
``exclude_dir``/``exclude_run``'s test split are never used. Exit status: 0
done, 1 the dataset failed validation, 2 config, dataset or model error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, Completion, GGUFModel, ModelLoadError
from ragdoll.config import (
    ConfigError,
    PlanningConfig,
    RunConfig,
    SynthConfig,
    WorldsConfig,
    add_override_argument,
    config_to_dict,
    load_run_config,
)
from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite
from ragdoll.dataset import kqapro, lessons, reasoning, teacher, worlds
from ragdoll.dataset.importers import ImportFailed
from ragdoll.dataset.manifest import MANIFEST_FILE, build_manifest
from ragdoll.dataset.synthetic import assign_split
from ragdoll.dataset.validate import validate_records
from ragdoll.dataset_files import DatasetError, load_dataset, locate_dataset
from ragdoll.graph_query import About, reference_ids
from ragdoll.grounding import unsupported
from ragdoll.knowledge import (
    PREDICATE_RE,
    Entity,
    Fact,
    KnowledgeGraph,
    KnowledgeGraphError,
    Source,
    save_kg,
)
from ragdoll.planning import (
    LEGACY_PLANNING_FORMAT,
    MAX_DISCARD,
    MAX_NOTE_CHARS,
    PLANNING_FORMAT_VERSION,
)
from ragdoll.records import (
    PATCH_FORMAT_VERSION,
    SPLITS,
    Provenance,
    Record,
    RecordError,
    Trace,
    TraceRound,
    split_path,
    write_records,
)
from ragdoll.runs import create_run_dir, latest_run, model_state, write_json

GENERATOR = "ragdoll.dataset.synth"
GENERATOR_VERSION = "5"
#: Version of the two teacher prompts (question, answer).
SYNTH_PROMPT_VERSION = f"3+references{reasoning.REFERENCES_VERSION}"
#: Version of the question and answer checks.
SYNTH_CHECKS_VERSION = "4"
PATCHES_FILE = "patches.jsonl"
RESULTS_FILE = "results.jsonl"
REPORT_FILE = "synth.json"
VALIDATION_FILE = "validation.json"
WORLDS_LICENCE = worlds.LICENCE

ChatFn = Callable[..., Completion]

QUESTION_SYSTEM = (
    "You write questions of one to five steps for a dataset that teaches a model to answer by "
    "querying a knowledge graph step by step. You get a chain of facts in reasoning order: the first fact "
    "is about the start entity, and each next fact is about the entity the previous step found. "
    "Follow each stated direction exactly. For a reverse link ask which subject points to the "
    "current object. Each line says which endpoint is known and gives its type. "
    "Preserve entity types and all relations in the combined question. "
    "In the sub-questions refer to previous results by role, without revealing their names. "
    "First write the sub-question each fact answers, in order, each building on the previous "
    "answer. Then write one natural question a person would ask whose answer needs every step. "
    "The question must name the start entity exactly as written and must not name any other "
    "entity of the chain or the answer. Use no names or numbers that are not in the facts. If "
    'the chain cannot make a sensible question, reply {"skip": true}. Otherwise reply with one '
    'JSON object: {"steps": ["...", ...], "question": "..."}.'
)
ANSWER_SYSTEM = (
    "You answer a question step by step from a chain of facts. Write one short "
    "sentence per fact, in the given order, that states it and puts its id in square brackets "
    "right after it, then one final sentence that gives the answer. Use only the facts given and "
    "include both endpoints in each sentence. Keep names and values exactly as written. "
    "No lists, no markdown. Reply with the answer only."
)

#: Words of a question that need no support (question words and grammar).
_QUESTION_WORDS = (
    "what which who whom whose where when how many much is was are were does did do the of "
    "for in on at by to from that and a an its their his her has have had"
)
#: Predicate words a question may say differently ("born" for "date of birth").
#: KQA Pro attributes a person would ask about. Identifiers, codes, user names and
#: catalogue numbers (most attribute keys of the knowledge base) never end a chain.
ASKABLE_ATTRIBUTES = frozenset(
    {
        *("population", "nominal gdp", "nominal gdp per capita", "ppp gdp per capita"),
        *("gdp (ppp)", "inflation rate", "unemployment rate", "life expectancy"),
        *("total fertility rate", "human development index", "area", "water as percent of area"),
        *("elevation above sea level", "height", "length", "width", "mass", "duration"),
        *("number of children", "number of episodes", "number of seasons", "employees"),
        *("students count", "number of households", "number of speakers", "mains voltage"),
        *("marriageable age", "age of majority", "box office", "cost", "total revenue"),
        *("net profit", "total assets", "inception", "publication date", "date of birth"),
        *("date of death", "dissolved, abolished or demolished", "point in time"),
        *("demonym", "birth name", "nickname", "pseudonym"),
        *("number of out-of-school children", "real gross domestic product growth rate"),
    }
)
_DATE_RE = re.compile(r"\d{3,4}(?:[-/]\d{1,2}[-/]\d{1,2})?")


def _measured(attr: Any) -> bool:
    """A quantity, year or date (``kqapro._Attribute``), not a name string."""
    return attr.number is not None or bool(_DATE_RE.fullmatch(attr.text))


_PREDICATE_SYNONYMS = {
    "builder": ("built", "build"),
    "birth": ("born",),
    "death": ("died", "die"),
    "population": ("people", "inhabit", "resident", "live"),
    "height": ("tall", "high"),
    "elevation": ("high", "altitude"),
    "area": ("large", "big", "size"),
    "length": ("long",),
    "inception": ("found", "establish", "creat", "start", "began", "begin"),
    "founding": ("found", "establish"),
    "publication": ("publish", "release"),
    "release": ("released", "came out"),
    "located": ("where", "locat"),
    "country": ("nation",),
    "mass": ("heavy", "weigh"),
    "staff": ("employ", "worker", "people"),
    "headquarters": ("based",),
    "employer": ("work",),
    "maker": ("made", "make", "manufactur", "produc", "built", "build"),
    "demonym": ("people", "called", "resident", "inhabitant", "native"),
    "box": ("gross", "earn", "box office"),
    "duration": ("long", "last", "minute", "run"),
    "dissolved": ("dissol", "abolish", "demolish", "closed", "end"),
    "voltage": ("volt",),
    "expectancy": ("life", "expect"),
    "children": ("child", "kids"),
    "students": ("student", "pupil", "enrol"),
    "employees": ("employ", "staff", "worker", "people"),
    "nickname": ("nickname", "called", "known as"),
    "pseudonym": ("pen name", "pseudonym", "known as", "called"),
    "motto": ("motto",),
    "point": ("when", "year", "date", "time"),
    "designer": ("design",),
    "director": ("direct", "lead", "head", "run"),
    "governor": ("govern",),
}
#: Relations that hold both ways: "the spouse of X" is right from either end.
_SYMMETRIC = frozenset(
    {
        *("spouse", "sibling", "partner", "unmarried partner", "relative", "different from"),
        *("shares border with", "diplomatic relation", "twinned administrative body"),
    }
)
#: Active and passive verbs of role predicates: the object does it to the subject.
_ROLE_VERBS = {
    "employer": ("employs|employed", "employed"),
    "director": ("directs|directed", "directed"),
    "governor": ("governs|governed", "governed"),
    "maker": ("makes|made|manufactures|manufactured|produces|produced", "made|manufactured"),
    "designer": ("designs|designed", "designed"),
}
#: A predicate with one of these is no noun ("located in the …"): "… of X" does not turn it.
_PREPOSITIONS = frozenset(["in", "at", "by", "from", "after", "with", "on", "to", "for"])
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_WORD_RE = re.compile(r"[a-z0-9]+")


class _Skip(Exception):
    """A chain does not fit the planner's rules; the message is the outcome."""


# -- episodes and chains ----------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    """A bounded knowledge graph to draw chains from, and where it comes from."""

    id: str
    kg: KnowledgeGraph
    group: str
    source: str
    licence: str
    #: Real-world entities: the counterfactual variant applies.
    real: bool
    #: Start entity (a knowledge-base seed), or any entity when ``None``.
    start: str | None = None
    #: Answer predicate → facts of other entities (distractors), built on demand.
    distractors: Callable[[Fact, set[str]], list[Fact]] | None = None
    #: Answer fact → another real value of its attribute (counterfactual), or None.
    alternative: Callable[[Fact], str | None] | None = None
    #: Values of the real knowledge base, never shown: what the model may remember.
    params: dict[str, Any] = field(default_factory=dict)
    #: (relation fact, direction) → whether the hop leads to one entity in the whole source,
    #: not only in the episode's bounded graph; ``None``: the episode is the whole source.
    unique_hop: Callable[[Fact, str], bool] | None = None


@dataclass(frozen=True)
class Chain:
    start: str
    #: Relation facts in reasoning order, then the answer's value fact.
    facts: tuple[Fact, ...]
    #: Per relation fact: ``subject`` (followed forwards) or ``object`` (backwards).
    directions: tuple[str, ...]
    #: The entities queried in turn: the start, then each one a hop found.
    entities: tuple[str, ...]

    @property
    def answer(self) -> Fact:
        return self.facts[-1]

    @property
    def pattern(self) -> str:
        return "inverse" if "object" in self.directions else "chain"


def find_chain(
    kg: KnowledgeGraph,
    rng: random.Random,
    hops: int,
    start: str | None = None,
    unique_hop: Callable[[Fact, str], bool] | None = None,
) -> Chain | None:
    """A chain of ``hops`` facts (the last a single-valued value fact), or None.

    ``unique_hop`` also checks each hop against the whole source the graph was cut from.
    """
    by_subject: dict[str, list[Fact]] = {}
    by_object: dict[str, list[Fact]] = {}
    for fact in kg.facts:
        by_subject.setdefault(fact.subject, []).append(fact)
        if fact.object is not None:
            by_object.setdefault(fact.object, []).append(fact)
    starts = [e.id for e in kg.entities if by_subject.get(e.id) or by_object.get(e.id)]
    if not starts:
        return None
    for _attempt in range(60):
        first = start or rng.choice(starts)
        path: list[Fact] = []
        directions: list[str] = []
        entities = [first]
        current = first
        for _hop in range(hops - 1):
            # A hop must lead to one entity: "the maker of X" only when X has one maker in
            # the graph, "the region whose capital is X" only when one region names X.
            out = Counter(f.predicate for f in by_subject.get(current, []))
            into = Counter(f.predicate for f in by_object.get(current, []))
            options = [
                (f, "subject")
                for f in by_subject.get(current, [])
                if f.object is not None
                and f.object not in entities
                and out[f.predicate] == 1
                and (unique_hop is None or unique_hop(f, "subject"))
            ]
            options += [
                (f, "object")
                for f in by_object.get(current, [])
                if f.subject not in entities
                and into[f.predicate] == 1
                and (unique_hop is None or unique_hop(f, "object"))
            ]
            if not options:
                break
            fact, direction = rng.choice(options)
            path.append(fact)
            directions.append(direction)
            current = fact.object if direction == "subject" else fact.subject
            entities.append(current)
        if len(path) != hops - 1:
            continue
        own = by_subject.get(current, [])
        counts = Counter(f.predicate for f in own)
        values = [
            f
            for f in own
            if f.value is not None
            and counts[f.predicate] == 1
            and not f.id.endswith("-b")
            and f"{f.id}-b" not in kg
        ]
        if not values:
            continue
        return Chain(first, (*path, rng.choice(values)), tuple(directions), tuple(entities))
    return None


def fact_line(kg: KnowledgeGraph, fact: Fact) -> str:
    names = {e.id: e.name for e in kg.entities}
    target = fact.value if fact.value is not None else names[str(fact.object)]
    return f"[{fact.id}] {names[fact.subject]} | {fact.predicate} | {target}"


def fact_clause(kg: KnowledgeGraph, fact: Fact) -> str:
    names = {e.id: e.name for e in kg.entities}
    target = fact.value if fact.value is not None else names[str(fact.object)]
    return f"The {fact.predicate} of {names[fact.subject]} is {target} {cite(fact.id)}"


def template_answer(kg: KnowledgeGraph, facts: Sequence[Fact]) -> str:
    return " ".join(f"{fact_clause(kg, f)}." for f in facts)


# -- traces ---------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    name: str
    kg: KnowledgeGraph
    #: The answer as the graph states it (None: the graph lacks it).
    value: str | None
    real_answer: tuple[str, ...] = ()


def variants(chain: Chain, episode: Episode, kinds: Sequence[str]) -> list[Variant]:
    """The graph of each variant (same fact ids, so the same question and queries)."""
    out = []
    answer = chain.answer
    for kind in kinds:
        if kind == "plain":
            out.append(Variant("plain", episode.kg, answer.value))
        elif kind == "counterfactual" and episode.real and episode.alternative is not None:
            other = episode.alternative(answer)
            if other is None or other == answer.value:
                continue
            changed = dataclasses.replace(answer, value=other)
            kg = dataclasses.replace(
                episode.kg,
                facts=tuple(changed if f.id == answer.id else f for f in episode.kg.facts),
            )
            out.append(Variant("counterfactual", kg, other, (str(answer.value),)))
        elif kind == "absent":
            kg = dataclasses.replace(
                episode.kg, facts=tuple(f for f in episode.kg.facts if f.id != answer.id)
            )
            real = (str(answer.value),) if episode.real else ()
            out.append(Variant("absent", kg, None, real))
    return out


def query_rounds(
    kg: KnowledgeGraph, chain: Chain, first: Sequence[str], max_facts: int, absent: bool
) -> tuple[list[TraceRound], list[str]]:
    """One ``about`` round per queried entity, then ``answer``; and every item found.

    Each round must return the fact its step needs and add an item (the
    planner's stop rule); no result may be cut by ``max_facts``. In the absent
    variant the last round expects nothing and may end the trace by adding nothing.
    """
    queries = [
        About(entity=e, relation=d) for e, d in zip(chain.entities, chain.directions, strict=False)
    ]
    queries.append(About(entity=chain.entities[-1]))
    expects = [(f.id,) for f in chain.facts[:-1]] + [() if absent else (chain.answer.id,)]
    rounds: list[TraceRound] = []
    known = set(first)
    found: list[str] = []
    for index, (query, expect) in enumerate(zip(queries, expects, strict=True)):
        ids, truncated = reference_ids(kg, dataclasses.replace(query, limit=max_facts))
        if truncated:
            raise _Skip("truncated")
        if any(e not in ids for e in expect):
            raise _Skip("expect")
        data: dict[str, Any] = {"op": "about", "entity": query.entity}
        if query.relation != "subject":
            data["relation"] = query.relation
        rounds.append(TraceRound({"action": "query", "queries": [data]}, expect))
        items = [i for i in ids if not isinstance(kg.node(i), Entity)]
        if not any(i not in known for i in items):
            if index == len(queries) - 1 and not expect:
                return rounds, found
            raise _Skip("stops")
        known.update(items)
        found += [i for i in items if i not in found]
    rounds.append(TraceRound({"action": "answer"}))
    return rounds, found


def inverse_world_question(kg: KnowledgeGraph, chain: Chain) -> dict[str, Any]:
    """Compose the direction of each fictional link without reversing nested clauses."""
    subject = kg.entity(chain.start).name
    steps, clauses = [], []
    for fact, direction, next_id in zip(
        chain.facts[:-1], chain.directions, chain.entities[1:], strict=True
    ):
        kind = kg.entity(next_id).type
        if direction == "object":
            target = f"the {kind} whose {fact.predicate} is {subject}"
            steps.append(f"Which {kind} has {subject} as its {fact.predicate}?")
        else:
            target = f"the {fact.predicate} of {subject}"
            steps.append(f"What is {target}?")
        clauses.append(f"{'Then' if clauses else 'First'} find {target}.")
        subject = f"that {kind}"
    steps.append(f"What is the {chain.answer.predicate} of {subject}?")
    if len(clauses) == 1:
        question = f"What is the {chain.answer.predicate} of {target}?"
    else:
        question = " ".join([*clauses, steps[-1]])
    return {"question": question, "steps": steps}


def _lookup_goal(question: str, step: str, predicate: str, final: bool) -> str:
    """Only reuse a sub-question if its vocabulary is already in the question."""
    words = set(_norm(question + " " + _QUESTION_WORDS).split())
    if (
        0 < len(step) <= 100
        and step.endswith("?")
        and step.count("?") == 1
        and re.fullmatch(r"[A-Za-z0-9 ,.'?-]+", step)
        and set(_norm(step).split()) <= words
        and asks_for(step, predicate)
    ):
        return step
    if _contains(question, predicate):
        return f"Look for “{predicate}”."
    return "Find the requested attribute." if final else "Identify the next link."


def guided_rounds(
    kg: KnowledgeGraph,
    chain: Chain,
    first: Sequence[str],
    max_facts: int,
    absent: bool,
    question: str,
    direction_fallback: bool,
    steps: Sequence[str],
) -> tuple[list[TraceRound], list[str]]:
    """Build retrieval notes from visible links, never from a future endpoint or value.

    On inverse paths with competing outgoing evidence, inspect that branch first.
    After each observation, keep the path and retire distractors. The retained graph
    still contains *all* results, including the ones discarded during replay.
    """
    visible = list(first)
    found: list[str] = []
    rounds: list[TraceRound] = []
    support = {f.id for f in chain.facts}
    supplied = support.intersection(first)

    def lookup(query: About) -> tuple[str, ...]:
        ids, cut = reference_ids(kg, dataclasses.replace(query, limit=max_facts))
        if cut:
            raise _Skip("truncated")
        return ids

    def emit(note: str, query: About | None = None, expect: tuple[str, ...] = ()) -> None:
        note = " ".join(note.split())
        if len(note) > MAX_NOTE_CHARS or not note.isprintable():
            raise _Skip("note")
        reply: dict[str, Any] = {"action": "answer" if query is None else "query", "note": note}
        # Keep the anchor until at least one path fact or a lookup is available.
        discard = (
            [i for i in visible if i not in support][:MAX_DISCARD] if rounds or supplied else []
        )
        if discard:
            reply["discard"] = discard
            visible[:] = [i for i in visible if i not in discard]
        if query is not None:
            raw = {"op": "about", "entity": query.entity}
            if query.relation == "object":
                raw["relation"] = "object"
            reply["queries"] = [raw]
            ids = lookup(query)
            if not set(expect) <= set(ids):
                raise _Skip("expect")
            if not set(ids).difference(first, found):
                if expect:
                    raise _Skip("stops")
                # The engine tries the reverse direction before reporting a dead end.
                if direction_fallback:
                    ids += lookup(About(query.entity, relation="object"))
            for item in ids:
                if item not in found:
                    found.append(item)
                    if item not in first:
                        visible.append(item)
        rounds.append(TraceRound(reply, expect))

    for index, entity in enumerate(chain.entities):
        name = kg.entity(entity).name
        if chain.facts[index].id in supplied:
            continue
        final = index == len(chain.entities) - 1
        direction = "subject" if final else chain.directions[index]
        if index == 0:
            focus = f"The question starts with {name}."
        else:
            link = chain.facts[index - 1]
            if link.id not in visible:
                raise _Skip("missing_link")
            previous = chain.entities[index - 1]
            focus = f"The “{link.predicate}” link [{link.id}] identifies {name}."
            for item in visible:
                other = kg.node(item)
                if not isinstance(other, Fact) or item in support or other.object is None:
                    continue
                if previous in (other.subject, other.object):
                    peer = other.object if previous == other.subject else other.subject
                    if peer != entity:
                        focus += (
                            f" {kg.entity(peer).name} is linked by “{other.predicate}” [{item}]."
                        )
                        break

        if index == 0 and direction == "object":
            probe = About(entity)
            ids, cut = reference_ids(kg, dataclasses.replace(probe, limit=max_facts))
            if not cut and set(ids).difference(first):
                emit(
                    f"{name} could be the source or the target of the link. "
                    "Check its own facts first.",
                    probe,
                )
                focus = f"The facts about {name} do not establish the requested link."

        goal = _lookup_goal(question, steps[index], chain.facts[index].predicate, final)
        if direction == "object":
            goal += f" Check facts pointing to {name} as their object."
        else:
            goal += f" Check facts with {name} as their subject."
        expect = () if final and absent else (chain.facts[index].id,)
        emit(f"{focus} {goal}", About(entity, relation=direction), expect)

    if absent:
        emit(
            f"The lookup for {name} did not supply the requested attribute. Stop and report the gap."
        )
    else:
        emit(
            f"[{chain.answer.id}] supplies the requested attribute for {name}. The chain is complete."
        )
    return rounds, found


def readiness_variants(record: Record, seed: int, planning: PlanningConfig) -> Iterator[Record]:
    """Matched views of a plain guided train chain, using only its original trace graph.

    The unresolved twins have identical prompts and targets through the last lookup.
    Remove the value from the graph itself for the negative, so a retry cannot find it.
    """
    trace = record.trace
    params = record.provenance.params
    if (
        record.split != "train"
        or record.provenance.generator != GENERATOR
        or trace is None
        or trace.planning_format != PLANNING_FORMAT_VERSION
        or trace.pattern not in ("chain", "inverse")
        or params.get("variant") != "plain"
        or not record.answerable
    ):
        return
    assert record.context is not None
    graph = trace.graph
    chain = chain_of(graph, record.citations, params["directions"])
    value = chain.answer
    if value.value is None or any(
        f.id != value.id and f.subject == value.subject and f.predicate == value.predicate
        for f in graph.facts
    ):
        return
    # Interleave the evidence with same-attribute distractors. Removing one item
    # preserves the order of every other item across the views.
    items = list(dict.fromkeys((*record.context.items, *record.citations)))
    random.Random(f"{seed}:readiness:{record.id}").shuffle(items)
    partial = [i for i in items if i != value.id]
    if tuple(partial) == record.context.items:
        # A direct question already starts one fact short. Do not copy its prompt.
        if len(partial) < 2:
            return
        left, right = items.index(partial[0]), items.index(partial[1])
        items[left], items[right] = items[right], items[left]
        partial[0], partial[1] = partial[1], partial[0]
    missing = dataclasses.replace(graph, facts=tuple(f for f in graph.facts if f.id != value.id))
    views = [
        ("evidence_ready", graph, items),
        ("evidence_query", graph, partial),
        ("evidence_missing", missing, partial),
    ]
    # A visible value alone does not establish that it belongs to the answer.
    # Leave a connected prefix to query from and a disconnected suffix to keep.
    if len(chain.facts) >= 3:
        gap = random.Random(f"{seed}:bridge:{record.id}").choice(chain.facts[1:-1])
        views.append(("bridge", graph, [i for i in items if i != gap.id]))
    for view, kg, first in views:
        pattern = "evidence_query" if view == "bridge" else view
        absent = pattern == "evidence_missing"
        try:
            rounds, _ = guided_rounds(
                kg,
                chain,
                first,
                planning.query_limit,
                absent,
                record.question,
                planning.direction_fallback,
                params["steps"],
            )
        except _Skip as exc:
            raise ConfigError(f"{record.id}: cannot build {pattern}: {exc}") from exc
        details = dict(params, readiness=view, parent=record.id, readiness_seed=seed)
        answer = record.answer
        if absent:
            answer = missing_answer(kg, chain)
            details.update(variant="absent", answer_writer="template")
            if params["source"] == "kqapro":
                details["real_answer"] = [value.value]
        yield dataclasses.replace(
            record,
            id=f"{record.id}.{view}",
            context=ContextBundle.from_graph(kg, first),
            trace=dataclasses.replace(trace, graph=kg, pattern=pattern, rounds=tuple(rounds)),
            answer=answer,
            answerable=not absent,
            citations=record.citations[:-1] if absent else record.citations,
            answer_keys=() if absent else record.answer_keys,
            provenance=dataclasses.replace(record.provenance, params=details),
        )


def missing_answer(kg: KnowledgeGraph, chain: Chain) -> str:
    """Report the supported prefix and name the missing attribute without giving its value."""
    parts = [NOT_IN_CONTEXT]
    if len(chain.facts) > 1:
        parts.append(template_answer(kg, chain.facts[:-1]))
    subject = kg.entity(chain.answer.subject).name
    parts.append(f"No fact gives the {chain.answer.predicate} of {subject}.")
    return " ".join(parts)


def first_context(
    kg: KnowledgeGraph, chain: Chain, distractors: Sequence[Fact], rng: random.Random
) -> list[str]:
    """An anchor fact naming the start entity (not one the chain needs), then distractors."""
    needed = {f.id for f in chain.facts}
    anchors = [
        f
        for f in kg.facts
        if f.id not in needed and chain.start in (f.subject, f.object) and f.subject != f.object
    ]
    # Prefer an anchor that names no other entity of the chain.
    clean = [f for f in anchors if not ({f.subject, f.object} & set(chain.entities[1:]))]
    if not (clean or anchors):
        raise _Skip("no_anchor")
    items = [rng.choice(clean or anchors).id, *(f.id for f in distractors)]
    rng.shuffle(items)
    return list(dict.fromkeys(items))


# -- teacher prompts and checks -------------------------------------------------


def chain_of(kg: KnowledgeGraph, fact_ids: Sequence[str], directions: Sequence[str]) -> Chain:
    """The :class:`Chain` of ``fact_ids`` in ``kg`` (relation facts, then the value fact)."""
    facts = tuple(kg.node(i) for i in fact_ids)
    first = facts[0]
    start = first.subject if (directions or ("subject",))[0] == "subject" else str(first.object)
    entities = [start]
    for fact, direction in zip(facts, directions, strict=False):
        entities.append(str(fact.object) if direction == "subject" else fact.subject)
    return Chain(start, facts, tuple(directions), tuple(entities))  # type: ignore[arg-type]


def reference_chain(ref: reasoning.Reference) -> tuple[KnowledgeGraph, Chain]:
    kg = ref.graph()
    return kg, chain_of(kg, ref.chain, ref.directions)


def _question_user(kg: KnowledgeGraph, chain: Chain) -> str:
    names = {e.id: e.name for e in kg.entities}
    lines = "\n".join(
        f"{i}. Known {direction} ({kg.entity(entity).type}): {fact_line(kg, fact)}"
        for i, (direction, entity, fact) in enumerate(
            zip((*chain.directions, "subject"), chain.entities, chain.facts, strict=True), 1
        )
    )
    return (
        f"Start entity: {names[chain.start]}\nFacts:\n{lines}\n"
        f"Answer: {chain.answer.value}\n\nJSON:"
    )


def _answer_user(kg: KnowledgeGraph, chain: Chain, question: str) -> str:
    lines = "\n".join(fact_line(kg, f) for f in chain.facts)
    return f"Question: {question}\nFacts:\n{lines}\nAnswer: {chain.answer.value}\n\nAnswer:"


#: References shown to the teacher (``ragdoll.dataset.reasoning``), as earlier turns.
QUESTION_EXAMPLES = ("forward-two-hops", "inverse-hop", "three-hops-mixed", "skip-meaningless")
ANSWER_EXAMPLES = ("forward-two-hops", "inverse-hop", "counterfactual")


def question_messages(kg: KnowledgeGraph, chain: Chain) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": QUESTION_SYSTEM}]
    for name in QUESTION_EXAMPLES:
        ref = reasoning.reference(name)
        ref_kg, ref_chain = reference_chain(ref)
        messages.append({"role": "user", "content": _question_user(ref_kg, ref_chain)})
        messages.append({"role": "assistant", "content": json.dumps(ref.reply())})
    messages.append({"role": "user", "content": _question_user(kg, chain)})
    return messages


def answer_messages(kg: KnowledgeGraph, chain: Chain, question: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": ANSWER_SYSTEM}]
    for name in ANSWER_EXAMPLES:
        ref = reasoning.reference(name)
        ref_kg, ref_chain = reference_chain(ref)
        messages.append({"role": "user", "content": _answer_user(ref_kg, ref_chain, ref.question)})
        messages.append({"role": "assistant", "content": ref.answer})
    messages.append({"role": "user", "content": _answer_user(kg, chain, question)})
    return messages


def parse_reply(text: str) -> dict[str, Any] | None:
    """The first JSON object of a reply (code fences ignored), or None."""
    match = _JSON_RE.search(text.replace("```json", "").replace("```", ""))
    if match is None:
        return None
    raw = match.group(0)
    for end in range(len(raw), 0, -1):
        if raw[end - 1] != "}":
            continue
        try:
            value = json.loads(raw[:end])
        except ValueError:
            continue
        return value if isinstance(value, dict) else None
    return None


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _contains(text: str, phrase: str) -> bool:
    phrase = _norm(phrase)
    return bool(phrase) and f" {phrase} " in f" {_norm(text)} "


def asks_for(question: str, predicate: str) -> bool:
    """Whether ``question`` still asks for ``predicate`` (a word of it or a known synonym)."""
    said = _norm(question).split()
    for word in _WORD_RE.findall(predicate.lower()):
        if len(word) < 4 or word in ("than", "with", "from", "into"):
            continue
        stems = (word[:5], *_PREDICATE_SYNONYMS.get(word, ()))
        if any(w.startswith(stem) for stem in stems for w in said):
            return True
        if any(" " in stem and stem in " ".join(said) for stem in stems):
            return True
    return not any(len(w) >= 4 for w in _WORD_RE.findall(predicate.lower()))


def _directed(predicate: str) -> bool:
    return predicate not in _SYMMETRIC and not (
        _PREPOSITIONS & set(predicate.split()) or predicate.endswith(" of")
    )


def asks_reversed(text: str, predicate: str, others: Sequence[str] = ()) -> bool:
    """Whether ``text`` asks for the ``predicate`` of something whose subject is unknown.

    For a link followed from its object: "the employer of X" and "who employs X" ask for
    X's employer, but the step looks for the one whose employer is X. ``others`` are the
    chain's predicates: "the source region of" does not ask for a "region".
    """
    if not _directed(predicate):
        return False
    for other in others:
        if predicate in other and predicate != other:
            text = re.sub(rf"\b{re.escape(other)}\b", "", text, flags=re.IGNORECASE)
    noun = re.escape(predicate)
    # "the series that X is a derivative work of" is the right way round.
    dangling = r"(?!\s*(?:\?|$|(?:have|has|had|is|was|did|does)\b))"
    patterns = [rf"\b{noun} of\b{dangling}", rf"['’]s? {noun}\b"]
    if predicate in _ROLE_VERBS:
        patterns.append(rf"\b(?:who|that|which) (?:{_ROLE_VERBS[predicate][0]})\b(?! by\b)")
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def states_reversed(clause: str, predicate: str, subject: str, obj: str) -> bool:
    """Whether ``clause`` states the fact ``subject | predicate | obj`` the wrong way round."""
    if not _directed(predicate) or subject == obj:
        return False
    # Longer name first: one endpoint can be part of the other's name.
    marks = {subject: "\x01", obj: "\x02"}
    for name in sorted(marks, key=len, reverse=True):
        clause = re.sub(re.escape(name), marks[name], clause, flags=re.IGNORECASE)
    noun, the = re.escape(predicate), r"(?:the |an? )?"
    patterns = [
        rf"\x01 (?:is|was) {the}{noun} of {the}\x02",
        rf"\b{noun} of {the}\x02 (?:is|was) {the}\x01",
        rf"\x02['’]s? {noun} (?:is|was) {the}\x01",
        rf"\x02 (?:has|had) {the}\x01 as (?:its|their|his|her|the) {noun}\b",
    ]
    if predicate in _ROLE_VERBS:
        active, passive = _ROLE_VERBS[predicate]
        patterns.append(rf"\x01 (?:{active}) {the}\x02")
        patterns.append(rf"\x02 (?:is|was) (?:{passive}) by {the}\x01")
    return any(re.search(p, clause, re.IGNORECASE) for p in patterns)


def check_question(
    kg: KnowledgeGraph,
    chain: Chain,
    reply: dict[str, Any] | None,
    answers: Sequence[str],
    *,
    guided: bool = False,
) -> tuple[str | None, list[str], list[str]]:
    """``(question, steps, problems)`` of a parsed teacher reply."""
    if reply is None:
        return None, [], ["not one JSON object"]
    if reply.get("skip") is True:
        return None, [], ["skipped by the teacher"]
    question, steps = reply.get("question"), reply.get("steps")
    problems = []
    if not isinstance(question, str) or not isinstance(steps, list):
        return None, [], ["no question or steps"]
    question = " ".join(question.split())
    steps = [" ".join(str(s).split()) for s in steps]
    names = {e.id: e.name for e in kg.entities}
    if len(steps) != len(chain.facts) or not all(s.endswith("?") for s in steps):
        problems.append(f"{len(steps)} steps for {len(chain.facts)} facts, or not questions")
    if not question.endswith("?") or question.count("?") != 1:
        problems.append("not exactly one question ending in '?'")
    if not 15 <= len(question) <= 300:
        problems.append(f"length {len(question)}")
    start = names[chain.start]
    if start not in question:
        problems.append(f"start entity {start!r} not named verbatim")
    hidden = [names[e] for e in chain.entities[1:] if names[e] != start]
    hidden += [names[str(f.object)] for f in chain.facts if f.object is not None]
    # A name inside the start name ("Liechtenstein" in "Liechtenstein national football
    # team") is said by naming the start entity, which the question must do.
    named = sorted({n for n in hidden if not _contains(start, n) and _contains(question, n)})
    if named:
        problems.append(f"names an intermediate entity: {named}")
    leaked = sorted({a for a in answers if a and _contains(question, a)})
    if leaked:
        problems.append(f"answer in the question: {leaked}")
    allowed = " ".join(
        [start, _QUESTION_WORDS, *(f.predicate for f in chain.facts)]
        + [kg.entity(e).type for e in chain.entities]
    )
    extra = [w for w in unsupported(question, allowed) if not _contains(start, w)]
    if extra:
        problems.append(f"names or numbers not in the facts: {extra}")
    if not asks_for(question, chain.answer.predicate):
        problems.append(f"does not ask for the {chain.answer.predicate}")
    asked = [f.predicate for f in chain.facts]
    forward = {
        f.predicate
        for f, d in zip(chain.facts, (*chain.directions, "subject"), strict=True)
        if d == "subject"
    }
    for n, (fact, direction) in enumerate(zip(chain.facts, chain.directions, strict=False), 1):
        if direction == "subject":
            continue
        # A predicate followed both ways may be named as "the … of" for its forward link.
        if fact.predicate not in forward and asks_reversed(question, fact.predicate, asked):
            problems.append(f"turns {fact.predicate!r} around")
        # Only guided traces train on the sub-questions.
        if guided and len(steps) >= n and asks_reversed(steps[n - 1], fact.predicate, asked):
            problems.append(f"step {n} turns {fact.predicate!r} around")
    if guided and not problems:
        protected = [*answers, *(name for name in hidden if not _contains(start, name))]
        for n, (step, fact) in enumerate(zip(steps, chain.facts, strict=True), 1):
            if not asks_for(step, fact.predicate) or not asks_for(question, fact.predicate):
                problems.append(f"missing relation at step {n}")
            if any(_contains(step, value) for value in protected):
                problems.append(f"step {n} reveals a hidden endpoint")
    return (question if not problems else None), steps, problems


def answer_record(
    kg: KnowledgeGraph, chain: Chain, question: str, answer: str, value: str
) -> Record:
    """A throwaway record for :func:`ragdoll.dataset.teacher.check_answer`."""
    facts = [f.id for f in chain.facts]
    return Record(
        id="synth.check",
        task_type="fact_qa",
        split="train",
        group="synth.check",
        question=question,
        answer=answer,
        answerable=True,
        context=ContextBundle.from_graph(kg, facts),
        provenance=Provenance(GENERATOR, GENERATOR_VERSION, "check", WORLDS_LICENCE),
        citations=tuple(facts),
        answer_keys=(value,),
    )


def check_answer(kg: KnowledgeGraph, chain: Chain, question: str, text: str) -> list[str]:
    value = str(chain.answer.value)
    draft = template_answer(kg, chain.facts)
    problems = teacher.check_answer(answer_record(kg, chain, question, draft, value), text)
    # Bind each citation to the statement immediately before it. Merely
    # mentioning all endpoints somewhere can still teach a broken chain.
    parts = re.split(r"\[([^\]]+)\]", text)
    order = parts[1::2]
    for fact, clause in zip(chain.facts, parts[::2], strict=False):
        target = fact.value if fact.value is not None else kg.entity(fact.object).name
        if not all(
            endpoint.casefold() in clause.casefold()
            for endpoint in (kg.entity(fact.subject).name, target)
        ):
            problems.append(f"missing endpoint before [{fact.id}]")
        elif fact.object is not None and states_reversed(
            clause, fact.predicate, kg.entity(fact.subject).name, target
        ):
            problems.append(f"turns {fact.predicate!r} around before [{fact.id}]")
    if order and order != [f.id for f in chain.facts]:
        problems.append("citations not in the chain's order")
    return [p for p in problems if p != "unchanged"]


# -- knowledge sources ----------------------------------------------------------


def world_episodes(settings: SynthConfig, seed: int) -> Iterator[Episode]:
    config = WorldsConfig(count=1, max_facts=settings.max_facts)
    for index in range(settings.worlds_start, settings.worlds_start + settings.worlds_count):
        world = worlds.build_world(index, config, seed)
        rng = random.Random(f"{seed}:synth-distractors:{world.id}")

        def distract(answer: Fact, touched: set[str], kg=world.kg, rng=rng) -> list[Fact]:
            pool = [
                f
                for f in kg.facts
                if f.subject not in touched and (f.object is None or f.object not in touched)
            ]
            rng.shuffle(pool)
            pool.sort(key=lambda f: f.predicate != answer.predicate)
            return pool[: settings.distractors]

        for number in range(settings.chains_per_world):
            yield Episode(
                id=f"{world.id}.{number}",
                kg=world.kg,
                group=f"synth-world-{world.id}",
                source=f"world:{world.id}@seed{seed}",
                licence=WORLDS_LICENCE,
                real=False,
                distractors=distract,
            )


class KBEpisodes:
    """Bounded neighbourhoods of real entities in the KQA Pro knowledge base."""

    def __init__(self, settings: SynthConfig, seed: int, excluded: set[str]) -> None:
        assert settings.kqapro_kb is not None
        path = settings.kqapro_kb
        if not path.is_file():
            raise ImportFailed(f"{path}: KQA Pro kb.json not found")
        self.kb = kqapro.load_kb(path, path.stat().st_mtime_ns)
        self.settings = settings
        self.seed = seed
        self.excluded = excluded
        self.rng = random.Random(f"{seed}:synth-kb")
        self.by_key: dict[str, list[str]] = {}
        for node, attrs in sorted(self.kb.attributes.items()):
            keys = Counter(a.key for a in attrs)
            for key, count in keys.items():
                if count == 1 and key.lower() in ASKABLE_ATTRIBUTES:
                    self.by_key.setdefault(key, []).append(node)
        self.nodes = {self.eid(n): n for n in self.kb.names}
        self.seeds = sorted(
            n
            for n in self.kb.names
            if len(self.kb.out.get(n, ())) >= 2
            and self.kb.attributes.get(n)
            and self.eid(n) not in excluded
        )

    @staticmethod
    def key(node: str) -> str:
        return worlds.slug(node.lower())

    def eid(self, node: str) -> str:
        return f"e-{self.key(node)}"

    def unique_hop(self, fact: Fact, direction: str) -> bool:
        """Whether the hop has one value in the whole knowledge base.

        An episode keeps one object per predicate, so "the capital of Italy" would look
        unique there although the knowledge base lists several capitals.
        """
        if direction == "subject":
            links = self.kb.out.get(self.nodes.get(fact.subject, ""), ())
        else:
            links = self.kb.into.get(self.nodes.get(str(fact.object), ""), ())
        return sum(1 for raw, _ in links if _kb_predicate(raw) == fact.predicate) == 1

    def episodes(self) -> Iterator[Episode]:
        for number in range(self.settings.kqapro_episodes):
            for _attempt in range(20):
                seed_node = self.rng.choice(self.seeds)
                episode = self.episode(seed_node, number)
                if episode is not None:
                    yield episode
                    break

    def episode(self, seed_node: str, number: int) -> Episode | None:
        builder = _KBGraph(self, random.Random(f"{self.seed}:synth-kb:{number}:{seed_node}"))
        builder.expand(seed_node, incoming=2)
        # Grow only as far as the longest requested chain. Final nodes need values only.
        seen = {seed_node}
        frontier = [seed_node]
        for distance in range(1, self.settings.max_hops):
            frontier = list(
                dict.fromkeys(
                    other
                    for node in frontier
                    for other in builder.neighbours(node)
                    if other not in seen
                )
            )
            seen.update(frontier)
            for node in frontier:
                builder.expand(node, incoming=0, relations=distance < self.settings.max_hops - 1)
        try:
            kg = builder.graph(f"synth-kq-{self.key(seed_node)}-{number:05d}")
        except KnowledgeGraphError:
            return None
        return Episode(
            id=f"kq{number:05d}",
            kg=kg,
            group=f"synth-kq-{self.key(seed_node)}",
            source=f"kqapro-kb:{seed_node}",
            licence=self.settings.kqapro_licence,
            real=True,
            start=self.eid(seed_node),
            distractors=builder.distractors,
            alternative=builder.alternative,
            unique_hop=self.unique_hop,
        )


def _kb_predicate(text: str) -> str | None:
    predicate = " ".join(text.strip().lower().split())
    return predicate if PREDICATE_RE.fullmatch(predicate) else None


class _KBGraph:
    """One episode's facts, at most ``max_facts`` per entity as subject and as object."""

    def __init__(self, owner: KBEpisodes, rng: random.Random) -> None:
        self.owner = owner
        self.kb = owner.kb
        self.rng = rng
        self.limit = owner.settings.max_facts
        self.facts: dict[str, Fact] = {}
        self.nodes: dict[str, None] = {}
        self.names: set[str] = set()
        self.as_subject: Counter[str] = Counter()
        self.as_object: Counter[str] = Counter()
        self.extra: list[Fact] = []

    def _predicate(self, text: str) -> str | None:
        return _kb_predicate(text)

    def _usable(self, node: str) -> bool:
        if node not in self.kb.names or self.owner.eid(node) in self.owner.excluded:
            return False
        name = self.kb.names[node]
        return node in self.nodes or name not in self.names

    def _node(self, node: str) -> None:
        if node not in self.nodes:
            self.nodes[node] = None
            self.names.add(self.kb.names[node])

    def add_value(self, node: str, attr: Any) -> Fact | None:
        predicate = self._predicate(attr.key)
        if predicate is None or self.as_subject[node] >= self.limit:
            return None
        fact = Fact(
            id=f"f-{self.owner.key(node)}-{worlds.slug(predicate)}",
            subject=self.owner.eid(node),
            predicate=predicate,
            value=attr.text,
            sources=(f"s-{self.owner.key(node)}",),
        )
        if fact.id in self.facts:
            return None
        self._node(node)
        self.facts[fact.id] = fact
        self.as_subject[node] += 1
        return fact

    def add_relation(self, subject: str, raw: str, obj: str) -> Fact | None:
        predicate = self._predicate(raw)
        if predicate is None or subject == obj:
            return None
        if not (self._usable(subject) and self._usable(obj)):
            return None
        if self.as_subject[subject] >= self.limit or self.as_object[obj] >= self.limit:
            return None
        fact = Fact(
            id=f"f-{self.owner.key(subject)}-{worlds.slug(predicate)}-{self.owner.key(obj)}",
            subject=self.owner.eid(subject),
            predicate=predicate,
            object=self.owner.eid(obj),
            sources=(f"s-{self.owner.key(subject)}",),
        )
        if fact.id in self.facts:
            return None
        self._node(subject)
        self._node(obj)
        self.facts[fact.id] = fact
        self.as_subject[subject] += 1
        self.as_object[obj] += 1
        return fact

    def expand(self, node: str, *, incoming: int, relations: bool = True) -> None:
        if not self._usable(node):
            return
        self._node(node)
        # Check uniqueness locally instead of scanning the full corpus for every new hop.
        attributes = self.kb.attributes.get(node, ())
        counts = Counter(a.key for a in attributes)
        attrs = [
            a for a in attributes if counts[a.key] == 1 and a.key.lower() in ASKABLE_ATTRIBUTES
        ]
        options: list[tuple[str, Any]] = [("value", a) for a in attrs]
        if relations:
            seen: set[str] = set()
            for predicate, other in self.kb.out.get(node, ()):
                if predicate not in seen:
                    seen.add(predicate)
                    options.append(("out", (predicate, other)))
        self.rng.shuffle(options)
        # At least one value and, with relations, at least one relation when there are some.
        options.sort(key=lambda o: 0 if o[0] == "value" else 1)
        if relations:
            outs = [o for o in options if o[0] == "out"][:2]
            options = outs + [o for o in options if o not in outs]
        for kind, option in options:
            if self.as_subject[node] >= self.limit - (1 if incoming else 0):
                break
            if kind == "value":
                self.add_value(node, option)
            else:
                self.add_relation(node, option[0], option[1])
        pointing = list(self.kb.into.get(node, ()))
        self.rng.shuffle(pointing)
        added = 0
        for predicate, other in pointing:
            if added >= incoming:
                break
            if self.add_relation(other, predicate, node) is not None:
                added += 1

    def neighbours(self, node: str) -> list[str]:
        eid = self.owner.eid(node)
        found = []
        for fact in self.facts.values():
            if fact.object is None:
                continue
            if fact.subject == eid:
                found.append(fact.object)
            elif fact.object == eid:
                found.append(fact.subject)
        by_eid = {self.owner.eid(n): n for n in self.nodes}
        return list(dict.fromkeys(by_eid[e] for e in found if e in by_eid))

    def distractors(self, answer: Fact, touched: set[str]) -> list[Fact]:
        """The answer's attribute on real entities outside the episode."""
        key = next(
            (
                a.key
                for n in self.nodes
                if self.owner.eid(n) == answer.subject
                for a in self.kb.attributes.get(n, ())
                if self._predicate(a.key) == answer.predicate
            ),
            None,
        )
        candidates = list(self.owner.by_key.get(key, ())) if key else []
        chosen: list[Fact] = []
        for _attempt in range(40):
            if len(chosen) >= self.owner.settings.distractors or not candidates:
                break
            node = self.rng.choice(candidates)
            if node in self.nodes or not self._usable(node) or self.owner.eid(node) in touched:
                continue
            attr = next(a for a in self.kb.attributes[node] if a.key == key)
            fact = self.add_value(node, attr)
            if fact is not None:
                chosen.append(fact)
        return chosen

    def alternative(self, answer: Fact) -> str | None:
        """Another real value of the answer's attribute (same unit for quantities).

        Only quantities, years and dates are swapped: another entity's name string in
        a name field ("the official name of Gabon is Mauritius") teaches nonsense.
        """
        node = next((n for n in self.nodes if self.owner.eid(n) == answer.subject), None)
        if node is None:
            return None
        attr = next(
            (
                a
                for a in self.kb.attributes.get(node, ())
                if self._predicate(a.key) == answer.predicate
            ),
            None,
        )
        if attr is None or not _measured(attr):
            return None
        candidates = self.owner.by_key.get(attr.key, [])
        for _attempt in range(40):
            other = self.rng.choice(candidates)
            alt = next(a for a in self.kb.attributes[other] if a.key == attr.key)
            if (
                _measured(alt)
                and alt.text != attr.text
                and alt.unit == attr.unit
                and alt.text not in attr.text
            ):
                return alt.text
        return None

    def graph(self, graph_id: str) -> KnowledgeGraph:
        return self.build(graph_id, ())

    def build(self, graph_id: str, extra: Sequence[Fact]) -> KnowledgeGraph:
        facts = {**self.facts, **{f.id: f for f in extra}}
        used = {f.subject for f in facts.values()} | {
            f.object for f in facts.values() if f.object is not None
        }
        entities = []
        sources = []
        for node in sorted(self.nodes, key=self.owner.eid):
            eid = self.owner.eid(node)
            if eid not in used:
                continue
            sid = f"s-{self.owner.key(node)}"
            entities.append(
                Entity(id=eid, type=self.kb.kind(node), name=self.kb.names[node], sources=(sid,))
            )
            sources.append(
                Source(
                    id=sid,
                    title=f"Wikidata: {self.kb.names[node]}",
                    licence=self.owner.settings.kqapro_licence,
                    uri=kqapro.WIKIDATA_ITEM + node if re.fullmatch(r"Q\d+", node) else None,
                )
            )
        return KnowledgeGraph(
            id=graph_id,
            version="1",
            sources=tuple(sources),
            entities=tuple(entities),
            facts=tuple(facts[i] for i in sorted(facts)),
        )


# -- records --------------------------------------------------------------------


@dataclass
class Synthesizer:
    settings: SynthConfig
    seed: int
    chat: ChatFn
    teacher_model: str
    max_facts: int
    guided: bool = False
    direction_fallback: bool = True
    attempts_by_source: Counter[str] = field(default_factory=Counter)
    numbers: Counter[str] = field(default_factory=Counter)

    def ask(self, messages: list[dict[str, str]], number: int) -> Completion:
        temperature = 0.0 if number == 0 else self.settings.retry_temperature
        return self.chat(messages, temperature=temperature)

    def split(self, episode: Episode) -> str:
        return assign_split(
            episode.group, self.seed, self.settings.validation_fraction, self.settings.test_fraction
        )

    def chain_records(self, episode: Episode, rng: random.Random) -> tuple[list[Record], dict]:
        """The records of one chain of ``episode`` and a result row for ``results.jsonl``."""
        if self.guided:
            # Cycle independently per source so even a short run exercises each level.
            source = "kqapro" if episode.real else "worlds"
            span = self.settings.max_hops - self.settings.min_hops + 1
            hops = self.settings.min_hops + self.attempts_by_source[source] % span
            self.attempts_by_source[source] += 1
            cycle = self.settings.train_hops
            if cycle and self.split(episode) == "train":
                key = f"train:{source}"
                hops = cycle[self.attempts_by_source[key] % len(cycle)]
                self.attempts_by_source[key] += 1
        else:
            hops = rng.randint(self.settings.min_hops, self.settings.max_hops)
        chain = find_chain(episode.kg, rng, hops, episode.start, episode.unique_hop)
        result: dict[str, Any] = {"episode": episode.id, "hops": hops}
        if chain is None:
            result["outcome"] = "no_chain"
            return [], result
        touched = set(chain.entities) | {f.object for f in chain.facts if f.object}
        distractors = episode.distractors(chain.answer, touched) if episode.distractors else []
        kg = episode.kg
        if episode.real and distractors:
            builder = getattr(episode.distractors, "__self__", None)
            if isinstance(builder, _KBGraph):
                kg = builder.build(episode.kg.id, ())
        episode = dataclasses.replace(episode, kg=kg)
        kinds = [k for k in self.settings.variants if k != "counterfactual" or episode.real]
        made = variants(chain, episode, kinds)
        answers = [str(chain.answer.value), *(v.value for v in made if v.value)]
        result["facts"] = [fact_line(kg, f) for f in chain.facts]
        # Every variant's trace must hold before the teacher is asked.
        traces = {}
        try:
            shared_first = first_context(kg, chain, distractors, rng) if self.guided else None
            for variant in made:
                first = shared_first or first_context(variant.kg, chain, distractors, rng)
                rounds, found = query_rounds(
                    variant.kg, chain, first, self.max_facts, variant.value is None
                )
                traces[variant.name] = (first, rounds, found)
        except _Skip as exc:
            result["outcome"] = f"skipped_{exc}"
            return [], result

        question = None
        steps: list[str] = []
        attempts = []
        typed = self.guided and not episode.real and (chain.pattern == "inverse" or hops == 1)
        for number in range(1 if typed else self.settings.attempts):
            if typed:
                raw = json.dumps(inverse_world_question(kg, chain))
            else:
                raw = self.ask(question_messages(kg, chain), number).text
            question, steps, problems = check_question(
                kg, chain, parse_reply(raw), answers, guided=self.guided
            )
            attempts.append({"text": raw, "problems": problems})
            if question is not None or "skipped by the teacher" in problems:
                break
        if (
            not question
            and self.guided
            and not episode.real
            and not typed
            and "skipped by the teacher" not in problems
        ):
            # Recover a dropped link with the same direction-preserving construction.
            typed = True
            raw = inverse_world_question(kg, chain)
            question, steps, problems = check_question(kg, chain, raw, answers, guided=True)
            attempts.append({"text": json.dumps(raw), "problems": problems})
        result["question_writer"] = "typed" if typed else "teacher"
        result["question_attempts"] = attempts
        if question is None:
            skipped = "skipped by the teacher" in attempts[-1]["problems"]
            result["outcome"] = "teacher_skipped" if skipped else "question_rejected"
            return [], result

        if self.guided:
            try:
                for variant in made:
                    first = traces[variant.name][0]
                    rounds, found = guided_rounds(
                        variant.kg,
                        chain,
                        first,
                        self.max_facts,
                        variant.value is None,
                        question,
                        self.direction_fallback,
                        steps,
                    )
                    traces[variant.name] = (first, rounds, found)
            except _Skip as exc:
                result["outcome"] = f"skipped_{exc}"
                return [], result

        answer = None
        answer_attempts = []
        for number in range(self.settings.attempts):
            text = teacher.clean(self.ask(answer_messages(kg, chain, question), number).text)
            problems = check_answer(kg, chain, question, text)
            answer_attempts.append({"text": text, "problems": problems})
            if not problems:
                answer = text
                break
        result["answer_attempts"] = answer_attempts
        writer = "teacher" if answer is not None else "template"
        if answer is None:
            answer = template_answer(kg, chain.facts)

        records = []
        for variant in made:
            first, rounds, found = traces[variant.name]
            text, keys, answerable, citations = self.variant_answer(
                variant, chain, question, answer, writer
            )
            closure = list(dict.fromkeys([*first, *found, *citations]))
            graph = variant.kg.subgraph(closure)
            pattern = {"plain": chain.pattern, "counterfactual": "counterfactual"}.get(
                variant.name, "missing"
            )
            self.numbers[episode.id] += 1
            params = {
                "seed": self.seed,
                "source": "kqapro" if episode.real else "worlds",
                "episode": episode.id,
                "variant": variant.name,
                "hops": len(chain.facts),
                "directions": list(chain.directions),
                "steps": steps,
                "question_writer": result["question_writer"],
                "answer_writer": writer if variant.name != "absent" else "template",
                "checks_version": SYNTH_CHECKS_VERSION,
            }
            if self.settings.train_hops and self.split(episode) == "train":
                params["train_hops"] = list(self.settings.train_hops)
            if variant.real_answer:
                params["real_answer"] = list(variant.real_answer)
            records.append(
                Record(
                    # Episode numbers start again in every batch, the seed tells batches apart.
                    id=f"sy.s{self.seed}.{episode.id}.{variant.name}.{self.numbers[episode.id]:02d}",
                    task_type="query_trace",
                    split=self.split(episode),
                    group=episode.group,
                    question=question,
                    answer=text,
                    answerable=answerable,
                    context=ContextBundle.from_graph(graph, first),
                    provenance=Provenance(
                        generator=GENERATOR,
                        generator_version=GENERATOR_VERSION,
                        source=episode.source,
                        licence=episode.licence,
                        params=params,
                        teacher_model=self.teacher_model,
                        prompt_version=SYNTH_PROMPT_VERSION,
                    ),
                    citations=tuple(citations),
                    answer_keys=keys,
                    trace=Trace(
                        pattern=pattern,
                        graph=graph,
                        rounds=tuple(rounds),
                        planning_format=PLANNING_FORMAT_VERSION
                        if self.guided
                        else LEGACY_PLANNING_FORMAT,
                    ),
                )
            )
        result["outcome"] = "ok"
        result["question"] = question
        result["writer"] = writer
        return records, result

    def variant_answer(
        self, variant: Variant, chain: Chain, question: str, answer: str, writer: str
    ) -> tuple[str, tuple[str, ...], bool, list[str]]:
        """Answer text, answer keys, answerable and citations of one variant."""
        ids = [f.id for f in chain.facts]
        if variant.value is None:
            return missing_answer(variant.kg, chain), (), False, ids[:-1]
        if variant.name == "plain":
            return answer, (str(variant.value),), True, ids
        real = str(chain.answer.value)
        text = answer.replace(real, str(variant.value)) if writer == "teacher" else ""
        if not text or check_answer(variant.kg, _with_value(chain, variant), question, text):
            text = template_answer(variant.kg, _with_value(chain, variant).facts)
        return text, (str(variant.value),), True, ids


def _with_value(chain: Chain, variant: Variant) -> Chain:
    answer = dataclasses.replace(chain.answer, value=variant.value)
    return dataclasses.replace(chain, facts=(*chain.facts[:-1], answer))


def excluded_entities(settings: SynthConfig) -> set[str]:
    """Entity ids of the test splits of ``exclude_dir``/``exclude_run`` and ``exclude_runs``."""
    directories = [locate_dataset(None, name) for name in settings.exclude_runs]
    if settings.exclude_dir is not None or settings.exclude_run is not None:
        directories.insert(0, locate_dataset(settings.exclude_dir, settings.exclude_run))
    ids: set[str] = set()
    for directory in directories:
        for record in load_dataset(directory, "test")[1]:
            graph = record.trace.graph if record.trace is not None else record.context.graph
            ids.update(e.id for e in graph.entities)
    return ids


def _lesson_batch(
    config: RunConfig, on_result: Callable[[dict], None]
) -> tuple[KnowledgeGraph, list[Record], dict[str, Any]]:
    settings = config.synth
    assert settings is not None and settings.lesson_path is not None
    graph, records = lessons.build_lessons(
        settings.lesson_path, guided=config.planning.guided, limit=settings.limit
    )
    for source in graph.sources:
        on_result({"episode": source.id, "outcome": "ok"})
    return (
        graph,
        records,
        {
            "lessons": len(graph.sources),
            "records": len(records),
            "by_variant": dict(Counter(r.provenance.params["variant"] for r in records)),
        },
    )


def synthesize(
    config: RunConfig, chat: ChatFn, teacher_model: str, on_result: Callable[[dict], None]
) -> tuple[list[Record], dict[str, Any]]:
    settings = config.synth
    assert settings is not None
    if settings.lesson_path is not None:
        _, records, summary = _lesson_batch(config, on_result)
        return records, summary
    synth = Synthesizer(
        settings,
        config.seed,
        chat,
        teacher_model,
        config.planning.query_limit,
        guided=config.planning.guided,
        direction_fallback=config.planning.direction_fallback,
    )
    excluded = excluded_entities(settings)
    episodes: list[Iterator[Episode]] = []
    for source in settings.sources:
        if source == "worlds":
            episodes.append(world_episodes(settings, config.seed))
        else:
            episodes.append(KBEpisodes(settings, config.seed, excluded).episodes())
    records: list[Record] = []
    outcomes: Counter[str] = Counter()
    chains = 0
    for stream in episodes:
        for episode in stream:
            if settings.limit is not None and chains >= settings.limit:
                break
            chains += 1
            rng = random.Random(f"{config.seed}:synth-chain:{episode.id}")
            made, result = synth.chain_records(episode, rng)
            outcomes[result["outcome"]] += 1
            records += made
            on_result(result)
    summary = {
        "chains": chains,
        "outcomes": dict(outcomes.most_common()),
        "records": len(records),
        "by_variant": dict(Counter(r.provenance.params["variant"] for r in records)),
        "by_split": dict(Counter(r.split for r in records)),
        "answer_writer": dict(Counter(r.provenance.params["answer_writer"] for r in records)),
        "excluded_entities": len(excluded),
        "by_hops": dict(Counter(r.provenance.params["hops"] for r in records)),
        "by_rounds": dict(Counter(len(r.trace.rounds) for r in records)),
        "discarded_items": sum(
            len(step.reply.get("discard", ())) for r in records for step in r.trace.rounds
        ),
    }
    return records, summary


def add_patches(records: Sequence[Record], author: str) -> list[dict[str, Any]]:
    """``add`` patches of the train and validation records (never test)."""
    return [
        {
            "format": PATCH_FORMAT_VERSION,
            "patch": f"synth-add.{record.id}",
            "op": "add",
            "author": author,
            "reason": "Reviewed lesson with graph-checked retrieval."
            if record.provenance.generator == lessons.GENERATOR
            else (
                f"LLM-guided step-by-step trace (synth prompt v{SYNTH_PROMPT_VERSION}, "
                f"checks v{SYNTH_CHECKS_VERSION}); every round checked against its graph."
            ),
            "record": record.to_dict(),
        }
        for record in records
        if record.split in ("train", "validation")
    ]


def run(config: RunConfig, *, chat: ChatFn | None = None) -> tuple[Path, bool]:
    """Synthesize records as ``[synth]`` says; ``chat`` overrides the model (tests)."""
    if config.synth is None:
        raise ConfigError('synthesis needs kind = "teacher" and a [synth] section')
    model = None
    lesson_path = config.synth.lesson_path
    graph = None
    generator, version = GENERATOR, GENERATOR_VERSION
    teacher_model = "stand-in"
    if lesson_path is not None:
        generator, version = lessons.GENERATOR, lessons.VERSION
        teacher_model = None
    elif chat is None:
        model = GGUFModel(config.inference, seed=config.seed)
        gguf = config.inference.resolved_gguf_path()
        commit = model_state(gguf).get("repo_commit")
        teacher_model = gguf.name + (f"@{commit[:8]}" if commit else "")

        def chat(messages: Sequence[dict[str, str]], temperature: float = 0.0) -> Completion:
            return model.chat(list(messages), temperature=temperature, max_tokens=400)

    try:
        run_dir = create_run_dir(config)
        with (run_dir / RESULTS_FILE).open("w", encoding="utf-8") as out:

            def save(result: dict[str, Any]) -> None:
                out.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                print(f"  {result['episode']}: {result['outcome']}", flush=True)

            if lesson_path is not None:
                graph, records, summary = _lesson_batch(config, save)
            else:
                assert chat is not None and teacher_model is not None
                records, summary = synthesize(config, chat, teacher_model, save)
    finally:
        if model is not None:
            model.close()
    author = f"agent:{teacher_model}" if teacher_model else generator
    metadata = (
        {
            "teacher_model": teacher_model,
            "prompt_version": SYNTH_PROMPT_VERSION,
            "checks_version": SYNTH_CHECKS_VERSION,
        }
        if teacher_model
        else {"lesson_version": version}
    )
    allowed = {WORLDS_LICENCE, config.synth.kqapro_licence}
    if graph is not None:
        allowed = {lic for src in graph.sources for lic in src.licence.split(" AND ")}
    for split in SPLITS:
        write_records(split_path(run_dir, split), (r for r in records if r.split == split))
    report = validate_records(
        records,
        allowed_licences=sorted(allowed),
        near_duplicate_threshold=0.9,
    )
    write_json(run_dir / VALIDATION_FILE, report.to_dict())
    if graph is not None and report.ok:
        save_kg(graph, run_dir / "kg.json")
    manifest = build_manifest(
        run_dir,
        name=config.name,
        records=records,
        kg=graph if report.ok else None,
        kg_path=run_dir / "kg.json" if graph else None,
        generator=generator,
        generator_version=version,
        seed=config.seed,
        validation=report.to_dict(),
        sources=[
            {
                "kind": "synth",
                "generator": generator,
                "generator_version": version,
                **metadata,
                "settings": config_to_dict(config)["synth"],
                "licences": sorted({r.provenance.licence for r in records}),
            }
        ],
    )
    write_json(run_dir / MANIFEST_FILE, manifest)
    patches = add_patches(records, author) if graph is None or report.ok else []
    with (run_dir / PATCHES_FILE).open("w", encoding="utf-8") as out:
        for patch in patches:
            out.write(json.dumps(patch, ensure_ascii=False, sort_keys=True) + "\n")
    write_json(
        run_dir / REPORT_FILE,
        {
            **summary,
            "patches": len(patches),
            **metadata,
            "validation_ok": report.ok,
        },
    )
    print(json.dumps(summary, indent=2))
    print(f"{len(records)} records, {len(patches)} patches: {run_dir}")
    return run_dir, report.ok


def latest_synth_patches(name: str) -> Path:
    """``patches.jsonl`` of the latest synth run named ``name`` (``[curate] synth_run``)."""
    run_dir = latest_run("teacher", name)
    if run_dir is None or not (run_dir / REPORT_FILE).is_file():
        raise DatasetError(f"no synth run named {name!r}")
    return run_dir / PATCHES_FILE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.synth",
        description="Write LLM-guided step-by-step query traces checked against the graph.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        _run_dir, ok = run(load_run_config(args.config, args.overrides))
    except (
        ConfigError,
        DatasetError,
        RecordError,
        ImportFailed,
        ModelLoadError,
        BackendUnavailableError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
