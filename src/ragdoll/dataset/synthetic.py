"""Template-based records generated from a knowledge graph (no teacher LLM).

Deterministic for a given graph, :class:`~ragdoll.config.DatasetConfig` and
seed. The questions are plain templates ("What is the <predicate> of
<subject>?"); they exercise the pipeline and give a first baseline, and are
the input that teacher-LLM paraphrasing (Planned) will diversify.

Task types produced (see ragdoll.records.TASK_TYPES):

    fact_qa       one fact with a literal value or an object entity
    multi_hop     fact A points at entity X, fact B gives a value of X
    procedure     all steps of a procedure, in order, branches spelled out
    unanswerable  a fact_qa question whose fact is missing from the context
    not_in_graph  a question about a fact the whole graph lacks: a predicate
                  other entities of the subject's type have, asked about the
                  subject directly or through one hop ("What is the <p> of the
                  <q> of <X>?"); the context holds what retrieval would find
                  (the hop and the subject's other facts), never the answer

Context = the needed items plus ``distractors`` other facts/procedures, in a
seeded order. A distractor is never a fact with the same subject and predicate
as a needed or withheld fact, and for withheld facts (unanswerable records)
never an item whose rendered text mentions the withheld answer — e.g. a
procedure naming the "K-40 seal kit" would answer "What is the seal kit of the
Zorvex-7?". Chunks are never used as distractors: free text may state the
answer in words this check cannot see.

Split assignment hashes the record's *group* with the seed, so every record
about the same target (fact, fact pair, procedure) lands in the same split;
fact_qa and unanswerable records of one fact share a group because they share
the question text.

Unlike ``unanswerable`` records, ``not_in_graph`` records stay unanswerable under
real retrieval from the same graph, so retrieval modes score them. A question
is skipped when any fact, procedure or chunk mentions both the subject's name
and the predicate (free text might answer it). Documents ingested into the
engine graph later are not checked: they may answer such a question.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Sequence

from ragdoll.config import DatasetConfig
from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite, serialize_context
from ragdoll.knowledge import Fact, KnowledgeGraph, Procedure
from ragdoll.records import REFUSAL_TASK_TYPES, SPLITS, Provenance, Record

GENERATOR = "ragdoll.dataset.synthetic"
#: Bump when generated text or selection logic changes. 2: ``not_in_graph``
#: records (the other task types are unchanged).
GENERATOR_VERSION = "2"


def kg_source_id(kg: KnowledgeGraph) -> str:
    """Provenance source string of a graph: ``kg:<id>@<version>#<hash prefix>``."""
    return f"kg:{kg.id}@{kg.version}#{kg.content_hash()[:12]}"


def assign_split(
    group: str,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
    splits: Sequence[str] = SPLITS,
) -> str:
    """Deterministic split for a leakage group (stable when other groups change).

    ``splits`` restricts the choice; the fractions of the allowed splits are
    renormalized (all splits: test below ``test_fraction``, then validation).
    """
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    weights = {
        "test": test_fraction,
        "validation": validation_fraction,
        "train": 1 - test_fraction - validation_fraction,
    }
    allowed = [s for s in ("test", "validation", "train") if s in splits]
    total = sum(weights[s] for s in allowed)
    edge = 0.0
    for split in allowed:
        edge += weights[split] / total if total > 0 else 1 / len(allowed)
        if u < edge:
            return split
    return allowed[-1]


def generate_records(kg: KnowledgeGraph, config: DatasetConfig, seed: int) -> list[Record]:
    """All records for ``kg``, ordered by task type then graph order."""
    generator = _Generator(kg, config, seed)
    records: list[Record] = []
    for task_type in config.task_types:
        records.extend(getattr(generator, task_type)())
    return records


class _Generator:
    def __init__(self, kg: KnowledgeGraph, config: DatasetConfig, seed: int):
        self.kg = kg
        self.config = config
        self.seed = seed
        self.source = kg_source_id(kg)
        self.pool = [*kg.facts, *kg.procedures]
        self._text = {
            n.id: serialize_context(ContextBundle.from_graph(kg, [n.id])).lower() for n in self.pool
        }
        self._chunk_text = [c.text.lower() for c in kg.chunks]

    # -- task types -----------------------------------------------------------

    def fact_qa(self) -> Iterator[Record]:
        for fact in self.kg.facts:
            subject = self._name(fact.subject)
            target = self._target(fact)
            yield self._record(
                task_type="fact_qa",
                group=fact.id,
                question=self._fact_question(fact),
                answer=f"The {fact.predicate} of {subject} is {target} {cite(fact.id)}.",
                needed=[fact],
                citations=(fact.id,),
                answer_keys=(target,),
            )

    def unanswerable(self) -> Iterator[Record]:
        for fact in self.kg.facts:
            yield self._record(
                task_type="unanswerable",
                group=fact.id,
                question=self._fact_question(fact),
                answer=NOT_IN_CONTEXT,
                needed=[],
                exclude=[fact],
            )

    def not_in_graph(self) -> Iterator[Record]:
        for entity_id, predicate in self._absent_facts():
            yield self._absent_record(entity_id, predicate, hop=None)
            for hop in self.kg.facts:
                if hop.object == entity_id:
                    yield self._absent_record(entity_id, predicate, hop=hop)

    def multi_hop(self) -> Iterator[Record]:
        for first in self.kg.facts:
            if first.object is None:
                continue
            middle = self._name(first.object)
            for second in self.kg.facts_about(first.object):
                if second.value is None:
                    continue
                subject = self._name(first.subject)
                yield self._record(
                    task_type="multi_hop",
                    group=f"{first.id}.{second.id}",
                    question=(
                        f"What is the {second.predicate} of the {first.predicate} of {subject}?"
                    ),
                    answer=(
                        f"The {first.predicate} of {subject} is {middle} {cite(first.id)}, and "
                        f"the {second.predicate} of {middle} is {second.value} {cite(second.id)}."
                    ),
                    needed=[first, second],
                    citations=(first.id, second.id),
                    answer_keys=(second.value,),
                )

    def procedure(self) -> Iterator[Record]:
        for proc in self.kg.procedures:
            yield self._record(
                task_type="procedure",
                group=proc.id,
                question=f"What are the steps to {proc.name[0].lower()}{proc.name[1:]}?",
                answer=procedure_answer(proc),
                needed=[proc],
                citations=(proc.id,),
                steps=tuple(step.id for step in proc.steps),
            )

    # -- helpers --------------------------------------------------------------

    def _absent_facts(self) -> list[tuple[str, str]]:
        """(entity, predicate) pairs no node answers, predicates from the entity's type."""
        of_type: dict[str, set[str]] = {}
        for fact in self.kg.facts:
            of_type.setdefault(self.kg.entity(fact.subject).type, set()).add(fact.predicate)
        texts = [*self._text.values(), *self._chunk_text]
        pairs = []
        for entity in self.kg.entities:
            has = {f.predicate for f in self.kg.facts_about(entity.id)}
            name = entity.name.lower()
            for predicate in sorted(of_type.get(entity.type, set()) - has):
                if not any(name in text and predicate in text for text in texts):
                    pairs.append((entity.id, predicate))
        return pairs

    def _absent_record(self, entity_id: str, predicate: str, hop: Fact | None) -> Record:
        slug = "-".join(predicate.replace("/", " ").replace(",", " ").replace("'", "").split())
        slug = "".join(ch for ch in slug if ch.isalnum() or ch == "-")
        if hop is None:
            group = f"{entity_id}.no-{slug}"
            question = f"What is the {predicate} of {self._name(entity_id)}?"
            needed: list[Fact] = []
        else:
            group = f"{hop.id}.no-{slug}"
            question = (
                f"What is the {predicate} of the {hop.predicate} of {self._name(hop.subject)}?"
            )
            needed = [hop]
        # What retrieval would find: the subject's other facts (a seeded few).
        rng = random.Random(f"{self.seed}:not_in_graph.{group}:near")
        near = list(self.kg.facts_about(entity_id))
        near = rng.sample(near, min(self.config.distractors, len(near)))
        return self._record(
            task_type="not_in_graph",
            group=group,
            question=question,
            answer=NOT_IN_CONTEXT,
            needed=[*needed, *near],
            params={"absent": {"entity": entity_id, "predicate": predicate}},
        )

    def _record(
        self,
        *,
        task_type: str,
        group: str,
        question: str,
        answer: str,
        needed: Sequence[Fact | Procedure],
        exclude: Sequence[Fact] = (),
        citations: tuple[str, ...] = (),
        answer_keys: tuple[str, ...] = (),
        steps: tuple[str, ...] = (),
        params: dict | None = None,
    ) -> Record:
        record_id = f"{task_type}.{group}"
        rng = random.Random(f"{self.seed}:{record_id}")
        blocked = {n.id for n in (*needed, *exclude)}
        # A distractor must not answer the question: skip facts with the same
        # subject and predicate as any needed or excluded fact.
        blocked_keys = {
            (f.subject, f.predicate) for f in (*needed, *exclude) if isinstance(f, Fact)
        }
        withheld = [self._target(f).lower() for f in exclude]
        candidates = [
            n
            for n in self.pool
            if n.id not in blocked
            and not (isinstance(n, Fact) and (n.subject, n.predicate) in blocked_keys)
            and not any(answer in self._text[n.id] for answer in withheld)
        ]
        distractors = rng.sample(candidates, min(self.config.distractors, len(candidates)))
        items = [n.id for n in (*needed, *distractors)]
        rng.shuffle(items)
        context = ContextBundle.from_graph(self.kg, items)
        return Record(
            id=record_id,
            task_type=task_type,
            split=assign_split(
                group, self.seed, self.config.validation_fraction, self.config.test_fraction
            ),
            group=group,
            question=question,
            answer=answer,
            answerable=task_type not in REFUSAL_TASK_TYPES,
            context=context,
            provenance=Provenance(
                generator=GENERATOR,
                generator_version=GENERATOR_VERSION,
                source=self.source,
                licence=" AND ".join(sorted({s.licence for s in context.graph.sources})) or "none",
                params={
                    "seed": self.seed,
                    "distractors": self.config.distractors,
                    **(params or {}),
                },
            ),
            citations=citations,
            answer_keys=answer_keys,
            steps=steps,
        )

    def _name(self, entity_id: str) -> str:
        return self.kg.entity(entity_id).name

    def _target(self, fact: Fact) -> str:
        return fact.value if fact.value is not None else self._name(fact.object)

    def _fact_question(self, fact: Fact) -> str:
        return f"What is the {fact.predicate} of {self._name(fact.subject)}?"


def procedure_answer(proc: Procedure) -> str:
    """Reference answer for a procedure: preconditions, then numbered, cited steps."""
    number = {step.id: i for i, step in enumerate(proc.steps, 1)}
    lines = [f"To {proc.name[0].lower()}{proc.name[1:]} {cite(proc.id)}:"]
    if proc.preconditions:
        lines.append(f"Before you start: {'; '.join(proc.preconditions)}.")
    for i, step in enumerate(proc.steps, 1):
        text = f"{i}. {step.text} {cite(step.id)}"
        following = proc.steps[i].id if i < len(proc.steps) else None
        if len(step.next) > 1 or (step.next and step.next[0].when is not None):
            branches = "; ".join(f"if {t.when}, go to step {number[t.to]}" for t in step.next)
            text += f" Then: {branches}."
        elif step.next and step.next[0].to != following:
            text += f" Then go to step {number[step.next[0].to]}."
        elif not step.next and following is not None:
            text += " The procedure ends here."
        lines.append(text)
    return "\n".join(lines)
