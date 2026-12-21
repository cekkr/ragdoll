from __future__ import annotations

from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, ContextBundle
from ragdoll.grounding import enforce, grounding_problems, item_texts, unsupported
from ragdoll.knowledge import load_kg
from ragdoll.paths import REPO_ROOT

KG = load_kg(REPO_ROOT / "examples" / "toy-kg.json")


def bundle(*ids):
    return ContextBundle.from_graph(KG, ids)


def a_fact():
    return next(f for f in KG.facts if f.value is not None and any(c.isdigit() for c in f.value))


def test_unsupported_names_and_numbers():
    assert unsupported("Anna Berg was born in 1931 [f1].", "anna berg born 1931") == []
    assert unsupported("Anna Berg was born in 1931.", "anna berg") == ["1931"]
    assert unsupported("It has 3 pumps, says Oskar.", "pumps") == ["Oskar"]
    assert unsupported("The pump's valve.", "pump valve") == []
    assert unsupported("Then the value is 1,200.", "1200") == []


def test_grounded_answer_passes_and_ungrounded_is_replaced():
    fact = a_fact()
    names = {e.id: e.name for e in KG.entities}
    good = f"The {fact.predicate} of {names[fact.subject]} is {fact.value} [{fact.id}]."
    context = bundle(fact.id)
    assert grounding_problems(good, context, "question?") == []
    assert enforce(good, context, "question?") == (good, [])

    remembered = good[:-1] + ", as reported by Wikipedia in 2019."
    text, problems = enforce(remembered, context, "question?")
    assert text == NOT_IN_CONTEXT
    assert "2019" in problems[0] and "Wikipedia" in problems[0]

    uncited = f"The answer is {fact.value}."
    # Without a citation nothing supports the value either.
    assert grounding_problems(uncited, context, "q?")[0] == "no citation of the context"
    assert "citations not in the context" in grounding_problems(good + " [zz-9]", context, "?")[0]


def test_question_words_count_as_support():
    fact = a_fact()
    answer = f"Velmora uses it [{fact.id}]."
    assert grounding_problems(answer, bundle(fact.id), "Where does Velmora use it?") == []


def test_refusals_are_checked_after_the_refusal_sentence():
    fact = a_fact()
    context = bundle(fact.id)
    assert grounding_problems(NOT_IN_CONTEXT, context, "q?") == []
    assert grounding_problems(DO_NOT_KNOW, None, "q?") == []
    leak = f"{NOT_IN_CONTEXT} From memory, it opened in 1887."
    assert "1887" in grounding_problems(leak, context, "q?")[0]
    names = {e.id: e.name for e in KG.entities}
    partial = (
        f"{NOT_IN_CONTEXT} The {fact.predicate} of {names[fact.subject]} is known [{fact.id}]."
    )
    assert grounding_problems(partial, context, "q?") == []


def test_item_texts_cover_steps_and_chunks():
    procedure = KG.procedures[0]
    step = procedure.steps[0]
    texts = item_texts(bundle(procedure.id), [step.id])
    assert step.text in texts[0]
    chunk = KG.chunks[0]
    assert chunk.text in item_texts(bundle(chunk.id), [chunk.id])[0]


def test_echoed_sub_questions_possessives_and_elisions_are_not_flagged():
    fact = a_fact()
    names = {e.id: e.name for e in KG.entities}
    subject = names[fact.subject]
    echo = f"What is the {fact.predicate} of {subject}? {fact.value} [{fact.id}]. His answer."
    assert grounding_problems(echo, bundle(fact.id), "q?") == []
    assert unsupported("Wilson led it.", "Jim Wilson's team") == []
    assert unsupported("San Pietro in Ciel d'Oro.", "san pietro in ciel d'oro") == []
    assert unsupported("Based on it, Rome.", "it") == ["Rome"]


def test_code_is_not_checked_but_the_prose_around_it_is():
    fact = a_fact()
    context = bundle(fact.id)
    code = "```python\ndef Total(Values):\n    return sum(Values[0:1999])\n```"
    answer = f"{code}\nIt uses `Counter` from the context [{fact.id}]."
    assert grounding_problems(answer, context, "question?") == []
    claims = f"{code}\nIt was written by Grace Hopper in 1959 [{fact.id}]."
    problems = grounding_problems(claims, context, "question?")
    assert "Grace" in problems[0] and "1959" in problems[0] and "Total" not in problems[0]
