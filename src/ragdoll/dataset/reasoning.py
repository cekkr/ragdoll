"""Worked references: how a multi-step question decomposes into graph queries.

Each :class:`Reference` is a small graph and the decomposition a teacher model
should produce for one chain of facts in it: the sub-question of each step, the
question, the step-by-step answer, the graph query each step becomes, or the
decision to skip the chain. :mod:`ragdoll.dataset.synth` shows them to the
teacher as examples, and ``tests/dataset/test_reasoning.py`` runs every
reference through the same checks generated data must pass (question checks,
answer checks and the query rounds proven with
:func:`ragdoll.graph_query.reference_ids`). A reference that breaks the rules
therefore fails the tests before it can teach the rule wrong.
``docs/REASONING.md`` explains the rules these examples follow.

The names are fictional, except in the ``counterfactual`` reference, whose
graph deliberately disagrees with the real world. There the answer follows the
graph, which is the lesson.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.knowledge import Entity, Fact, KnowledgeGraph, Source

#: Version of the references; part of ``synth.SYNTH_PROMPT_VERSION`` (they are in the prompts).
REFERENCES_VERSION = "1"
LICENCE = "Apache-2.0"


@dataclass(frozen=True)
class Reference:
    """One chain of facts and how a teacher should turn it into a reasoning trace."""

    name: str
    #: The rule this example teaches, in one sentence.
    lesson: str
    #: ``(id, type, name)`` of every entity of the graph.
    entities: tuple[tuple[str, str, str], ...]
    #: ``(id, subject id, predicate, object)``; ``object`` is an entity id or a value.
    facts: tuple[tuple[str, str, str, str], ...]
    #: The chain: fact ids in reasoning order (relation facts, then the value fact).
    chain: tuple[str, ...]
    #: Per relation fact of the chain: ``subject`` (forwards) or ``object`` (backwards).
    directions: tuple[str, ...]
    #: The answer fact is missing from the graph (``absent``), or holds another value than
    #: the real world (``counterfactual``), or neither (``plain``).
    variant: str = "plain"
    #: What a step-by-step reasoner asks at each step (one per chain fact).
    steps: tuple[str, ...] = ()
    question: str = ""
    answer: str = ""
    #: The teacher should refuse this chain (``{"skip": true}``) and why.
    skip: str = ""
    #: In ``counterfactual``: what the model may remember instead of the graph's value.
    real_answer: str = ""

    def graph(self) -> KnowledgeGraph:
        ids = {e[0] for e in self.entities}
        source = Source(id="src-reference", title="Reasoning references", licence=LICENCE)
        return KnowledgeGraph(
            id=f"reference-{self.name}",
            version=REFERENCES_VERSION,
            sources=(source,),
            entities=tuple(
                Entity(id=i, type=t, name=n, sources=(source.id,)) for i, t, n in self.entities
            ),
            facts=tuple(
                Fact(
                    id=i,
                    subject=s,
                    predicate=p,
                    object=o if o in ids else None,
                    value=None if o in ids else o,
                    sources=(source.id,),
                )
                for i, s, p, o in self.facts
            ),
        )

    def reply(self) -> dict[str, object]:
        """The question-writing reply the teacher should give."""
        if self.skip:
            return {"skip": True}
        return {"steps": list(self.steps), "question": self.question}


REFERENCES: tuple[Reference, ...] = (
    Reference(
        name="forward-two-hops",
        lesson=(
            "Each step follows one fact forwards; the question names only the start entity "
            "and describes the middle entity by its relation, never by its name."
        ),
        entities=(
            ("e-tarnwick-mill", "building", "Tarnwick Mill"),
            ("e-oredale-foundry", "company", "Oredale Foundry"),
            ("e-pellam", "settlement", "Pellam"),
        ),
        facts=(
            ("f-tarnwick-builder", "e-tarnwick-mill", "builder", "e-oredale-foundry"),
            ("f-tarnwick-location", "e-tarnwick-mill", "location", "e-pellam"),
            ("f-oredale-founding-year", "e-oredale-foundry", "founding year", "1842"),
            ("f-oredale-staff", "e-oredale-foundry", "staff count", "310"),
            ("f-pellam-founding-year", "e-pellam", "founding year", "1611"),
        ),
        chain=("f-tarnwick-builder", "f-oredale-founding-year"),
        directions=("subject",),
        steps=("Who built Tarnwick Mill?", "In what year was that builder founded?"),
        question="In what year was the company that built Tarnwick Mill founded?",
        answer=(
            "Tarnwick Mill was built by Oredale Foundry [f-tarnwick-builder]. "
            "Oredale Foundry was founded in 1842 [f-oredale-founding-year]. "
            "So the answer is 1842."
        ),
    ),
    Reference(
        name="inverse-hop",
        lesson=(
            "A step may follow a fact backwards (the region whose capital is X): the query "
            "asks for facts that have X as their object, and the question says the relation "
            "the other way round."
        ),
        entities=(
            ("e-brisk-harbour", "settlement", "Brisk Harbour"),
            ("e-velmar-reach", "region", "Velmar Reach"),
            ("e-orrin-tal", "person", "Orrin Tal"),
        ),
        facts=(
            ("f-velmar-capital", "e-velmar-reach", "capital", "e-brisk-harbour"),
            ("f-velmar-population", "e-velmar-reach", "population", "48000"),
            ("f-velmar-governor", "e-velmar-reach", "governor", "e-orrin-tal"),
            ("f-brisk-harbour-population", "e-brisk-harbour", "population", "9100"),
        ),
        chain=("f-velmar-capital", "f-velmar-population"),
        directions=("object",),
        steps=(
            "Which region has Brisk Harbour as its capital?",
            "What is the population of that region?",
        ),
        question="What is the population of the region whose capital is Brisk Harbour?",
        answer=(
            "Brisk Harbour is the capital of Velmar Reach [f-velmar-capital]. "
            "The population of Velmar Reach is 48000 [f-velmar-population]. "
            "So the answer is 48000."
        ),
    ),
    Reference(
        name="three-hops-mixed",
        lesson=(
            "Longer chains add one step per fact, in order; each sub-question builds on the "
            "previous answer, and the final step asks for the attribute the question asks for."
        ),
        entities=(
            ("e-kestrel-9", "device", "Kestrel-9"),
            ("e-hollin-works", "company", "Hollin Works"),
            ("e-dunmarsh", "settlement", "Dunmarsh"),
        ),
        facts=(
            ("f-kestrel-maker", "e-kestrel-9", "maker", "e-hollin-works"),
            ("f-hollin-headquarters", "e-hollin-works", "headquarters", "e-dunmarsh"),
            ("f-dunmarsh-elevation", "e-dunmarsh", "elevation", "312 metre"),
            ("f-dunmarsh-population", "e-dunmarsh", "population", "2650"),
        ),
        chain=("f-kestrel-maker", "f-hollin-headquarters", "f-dunmarsh-elevation"),
        directions=("subject", "subject"),
        steps=(
            "Who makes the Kestrel-9?",
            "Where does that maker have its headquarters?",
            "What is the elevation of that place?",
        ),
        question=(
            "What is the elevation of the town where the maker of the Kestrel-9 has its "
            "headquarters?"
        ),
        answer=(
            "The Kestrel-9 is made by Hollin Works [f-kestrel-maker]. Hollin Works has its "
            "headquarters in Dunmarsh [f-hollin-headquarters]. The elevation of Dunmarsh is "
            "312 metre [f-dunmarsh-elevation]. So the answer is 312 metre."
        ),
    ),
    Reference(
        name="absent-answer",
        lesson=(
            "When the graph lacks the final fact, the reasoner still runs every step, then "
            "says the context does not contain the answer, states what it found with "
            "citations and names the missing fact; it never fills the gap from memory."
        ),
        entities=(
            ("e-tarnwick-mill", "building", "Tarnwick Mill"),
            ("e-oredale-foundry", "company", "Oredale Foundry"),
            ("e-pellam", "settlement", "Pellam"),
        ),
        facts=(
            ("f-tarnwick-builder", "e-tarnwick-mill", "builder", "e-oredale-foundry"),
            ("f-tarnwick-location", "e-tarnwick-mill", "location", "e-pellam"),
            ("f-oredale-staff", "e-oredale-foundry", "staff count", "310"),
            ("f-pellam-founding-year", "e-pellam", "founding year", "1611"),
        ),
        chain=("f-tarnwick-builder",),
        directions=("subject",),
        variant="absent",
        steps=("Who built Tarnwick Mill?", "In what year was that builder founded?"),
        question="In what year was the company that built Tarnwick Mill founded?",
        answer=(
            f"{NOT_IN_CONTEXT} The builder of Tarnwick Mill is Oredale Foundry "
            "[f-tarnwick-builder]. No fact gives the founding year of Oredale Foundry."
        ),
    ),
    Reference(
        name="counterfactual",
        lesson=(
            "The graph is the authority: when it states a value that differs from what the "
            "model remembers, the answer gives the graph's value and cites it."
        ),
        entities=(
            ("e-mount-everest", "mountain", "Mount Everest"),
            ("e-himalayas", "mountain range", "Himalayas"),
        ),
        facts=(
            ("f-everest-range", "e-mount-everest", "mountain range", "e-himalayas"),
            ("f-himalayas-length", "e-himalayas", "length", "1700 kilometre"),
        ),
        chain=("f-everest-range", "f-himalayas-length"),
        directions=("subject",),
        variant="counterfactual",
        steps=("Which mountain range is Mount Everest in?", "How long is that range?"),
        question="How long is the mountain range that Mount Everest belongs to?",
        answer=(
            "Mount Everest is in the Himalayas [f-everest-range]. The length of the "
            "Himalayas is 1700 kilometre [f-himalayas-length]. So the answer is 1700 kilometre."
        ),
        real_answer="2400 kilometre",
    ),
    Reference(
        name="skip-meaningless",
        lesson=(
            "Refuse a chain that no person would ask about, such as one that only joins "
            "two entities through an incidental link; a skipped chain costs nothing, while "
            "a forced question teaches nonsense."
        ),
        entities=(
            ("e-orrin-tal", "person", "Orrin Tal"),
            ("e-velmar-reach", "region", "Velmar Reach"),
            ("e-brisk-harbour", "settlement", "Brisk Harbour"),
        ),
        facts=(
            ("f-velmar-governor", "e-velmar-reach", "governor", "e-orrin-tal"),
            ("f-velmar-capital", "e-velmar-reach", "capital", "e-brisk-harbour"),
            ("f-brisk-harbour-twin", "e-brisk-harbour", "twin record number", "88"),
            ("f-orrin-tal-birth-year", "e-orrin-tal", "birth year", "1961"),
        ),
        chain=("f-velmar-governor", "f-velmar-capital", "f-brisk-harbour-twin"),
        directions=("object", "subject"),
        skip="the final attribute is a bookkeeping number nobody would ask about",
    ),
)


def reference(name: str) -> Reference:
    return next(r for r in REFERENCES if r.name == name)
