"""Every reasoning reference passes the checks generated data must pass."""

from __future__ import annotations

import pytest

from ragdoll.dataset import reasoning, synth
from ragdoll.dataset.synth import Episode, reference_chain

PLAIN = [r for r in reasoning.REFERENCES if r.variant != "absent" and not r.skip]


@pytest.mark.parametrize("ref", PLAIN, ids=lambda r: r.name)
def test_reference_questions_and_answers_pass_the_checks(ref):
    kg, chain = reference_chain(ref)
    assert len(ref.steps) == len(chain.facts)
    question, steps, problems = synth.check_question(kg, chain, ref.reply(), [])
    assert problems == [] and question == ref.question and steps == list(ref.steps)
    assert synth.check_answer(kg, chain, ref.question, ref.answer) == []
    assert str(chain.answer.value) in ref.answer
    if ref.real_answer:
        assert ref.real_answer not in ref.answer


@pytest.mark.parametrize("ref", PLAIN, ids=lambda r: r.name)
def test_reference_steps_become_provable_query_rounds(ref):
    kg, chain = reference_chain(ref)
    rounds, found = synth.query_rounds(kg, chain, [], max_facts=5, absent=False)
    queries = [r.reply["queries"][0] for r in rounds[:-1]]
    assert [q["entity"] for q in queries] == list(chain.entities)
    backwards = [q.get("relation") == "object" for q in queries[:-1]]
    assert backwards == [d == "object" for d in chain.directions]
    assert rounds[-1].reply == {"action": "answer"}
    assert set(ref.chain) <= set(found)


def test_absent_reference_is_what_the_synthesizer_writes():
    plain = reasoning.reference("forward-two-hops")
    absent = reasoning.reference("absent-answer")
    kg, chain = reference_chain(plain)
    episode = Episode(id="r", kg=kg, group="g", source="s", licence="Apache-2.0", real=False)
    (variant,) = synth.variants(chain, episode, ["absent"])
    assert {f.id for f in variant.kg.facts} == {f[0] for f in absent.facts}
    rounds, _ = synth.query_rounds(variant.kg, chain, [], max_facts=5, absent=True)
    assert len(rounds) == len(chain.entities) + 1  # every step runs, then the answer
    maker = synth.Synthesizer(None, 0, None, "", 5)
    text, keys, answerable, citations = maker.variant_answer(
        variant, chain, absent.question, plain.answer, "teacher"
    )
    assert text == absent.answer and not answerable and keys == ()
    assert citations == list(absent.chain)


def test_skip_reference_and_prompt_examples():
    skip = reasoning.reference("skip-meaningless")
    assert skip.reply() == {"skip": True} and skip.skip
    kg, chain = reference_chain(skip)
    messages = synth.question_messages(kg, chain)
    assert messages[0]["role"] == "system" and messages[-1]["role"] == "user"
    assert len(messages) == 2 + 2 * len(synth.QUESTION_EXAMPLES)
    assert '{"skip": true}' in [m["content"] for m in messages]
    answers = synth.answer_messages(kg, chain, "Q?")
    assert reasoning.reference("counterfactual").answer in [m["content"] for m in answers]
    assert synth.SYNTH_PROMPT_VERSION.endswith(reasoning.REFERENCES_VERSION)


def test_guided_inverse_question_preserves_direction_and_type():
    ref = reasoning.reference("inverse-hop")
    kg, chain = reference_chain(ref)
    typed = synth.inverse_world_question(kg, chain)
    assert typed["question"] == ref.question
    assert typed["steps"][0] == ref.steps[0]


def test_guided_choice_names_only_observed_alternatives():
    ref = reasoning.reference("forward-two-hops")
    kg, chain = reference_chain(ref)
    rounds, found = synth.guided_rounds(
        kg,
        chain,
        ["f-tarnwick-location", "f-pellam-founding-year"],
        5,
        False,
        ref.question,
        True,
        ref.steps,
    )
    first, second, finish = rounds
    assert "Oredale" not in first.text() and "1842" not in first.text()
    assert "Oredale Foundry" in second.reply["note"] and "Pellam" in second.reply["note"]
    assert "1842" not in second.text()
    assert second.reply["discard"] == ["f-tarnwick-location", "f-pellam-founding-year"]
    assert "f-oredale-staff" in found and finish.reply["discard"] == ["f-oredale-staff"]
