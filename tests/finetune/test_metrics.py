from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.config import DatasetConfig
from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, ContextBundle
from ragdoll.dataset.synthetic import generate_records
from ragdoll.finetune.metrics import (
    CLOSED_BOOK,
    RETRIEVED,
    WITH_CONTEXT,
    Score,
    aggregate,
    is_refusal,
    key_found,
    lcs_length,
    score_answer,
)
from ragdoll.knowledge import load_kg


@pytest.fixture(scope="module")
def records():
    kg = load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")
    config = DatasetConfig(kg_path=paths.REPO_ROOT / "x", allowed_licences=("Apache-2.0",))
    return {r.id: r for r in generate_records(kg, config, seed=6)}


def test_reference_answers_score_perfectly(records):
    for record in records.values():
        score = score_answer(record, record.answer, mode=WITH_CONTEXT)
        assert score.invalid_citations == 0
        assert score.refusal_correct is True
        if record.answerable:
            assert score.citation_recall == 1.0 and score.citation_precision == 1.0
            assert score.answer_correct in (True, None)
        if record.steps:
            assert score.step_recall == 1.0 and score.step_order == 1.0


def test_fact_answers(records):
    r = records["fact_qa.f-zorvex7-open"]
    good = score_answer(r, "It opens at 42  KPA [f-zorvex7-open].", mode=WITH_CONTEXT)
    assert good.answer_correct and not good.refused
    assert good.grounded_correct is True
    assert not score_answer(r, r.answer + " [made-up]", mode=WITH_CONTEXT).grounded_correct
    wrong = score_answer(r, "It opens at 35 kPa [f-zorvex7-close] [made-up].", mode=WITH_CONTEXT)
    assert wrong.answer_correct is False
    assert wrong.citation_recall == 0.0
    assert wrong.citation_precision == 0.0
    expected_invalid = 2 if "f-zorvex7-close" not in r.context.citable_ids() else 1
    assert wrong.invalid_citations == expected_invalid
    uncited = score_answer(r, "42 kPa.", mode=WITH_CONTEXT)
    assert uncited.answer_correct and uncited.citation_recall == 0.0
    assert uncited.citation_precision is None
    assert uncited.grounded_correct is False
    refused = score_answer(r, NOT_IN_CONTEXT, mode=WITH_CONTEXT)
    assert refused.refused and refused.refusal_correct is False and refused.answer_correct is False


def test_unanswerable(records):
    r = records["unanswerable.f-zorvex7-open"]
    assert score_answer(r, NOT_IN_CONTEXT, mode=WITH_CONTEXT).refusal_correct is True
    assert score_answer(r, NOT_IN_CONTEXT, mode=WITH_CONTEXT).grounded_correct is True
    guess = score_answer(r, "It opens at 42 kPa.", mode=WITH_CONTEXT)
    assert guess.refusal_correct is False and guess.answer_correct is None
    assert guess.citation_recall is None


def test_closed_book(records):
    r = records["fact_qa.f-zorvex7-open"]
    score = score_answer(r, DO_NOT_KNOW, mode=CLOSED_BOOK)
    assert score.refused and score.refusal_correct is None and score.answer_correct is False
    assert score.citation_recall is None
    lucky = score_answer(r, "42 kPa [f-zorvex7-open]", mode=CLOSED_BOOK)
    assert lucky.answer_correct and lucky.invalid_citations == 1
    assert lucky.grounded_correct is None


def test_procedure_steps(records):
    r = records["procedure.p-start-p2"]
    s = [f"[p-start-p2.s{i}]" for i in range(1, 6)]
    swapped = f"1 {s[0]} 2 {s[2]} 3 {s[1]} 4 {s[3]} 5 {s[4]}"
    score = score_answer(r, swapped, mode=WITH_CONTEXT)
    assert score.step_recall == 1.0 and score.step_order == 0.8
    assert score.citation_recall == 1.0  # steps of the procedure count as citing it
    partial = score_answer(r, f"{s[0]} {s[1]}", mode=WITH_CONTEXT)
    assert partial.step_recall == 0.4 and partial.step_order == 0.4


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        (NOT_IN_CONTEXT, True),
        ("The provided context does not contain information about who makes it.", True),
        ("This isn't mentioned; I don’t know.", True),
        ("That information is not in the context.", True),
        ("I cannot determine that from the context.", True),
        ("The valve opens at 42 kPa.", False),
        ("It does not open below 35 kPa.", False),
    ],
)
def test_is_refusal(text, refused):
    assert is_refusal(text) is refused


@pytest.mark.parametrize(
    ("key", "answer", "found"),
    [
        ("no", "No: the area of X is 81200 [f-1], not more than 90000.", True),
        ("no", "Yes, it is not 3500 seconds [f-1].", False),  # "no" inside "not"
        ("yes", "**Yes** - the value is 1947.", True),
        ("yes", "It is yes.", False),
        ("1947", "It was founded in 1947.", True),
        ("Saltholm", "saltholm  has more", True),
    ],
)
def test_key_found(key, answer, found):
    assert key_found(key, " ".join(answer.lower().split())) is found


def test_lcs_length():
    assert lcs_length("abcde", "ace") == 3
    assert lcs_length([], ["a"]) == 0
    assert lcs_length("abc", "cba") == 1


def test_aggregate():
    def score(correct, refused):
        return Score(correct, refused, None, None, None, 1, None, None)

    rows = [
        ("m", "fact_qa", score(True, False)),
        ("m", "fact_qa", score(False, True)),
        ("m", "procedure", score(None, False)),
    ]
    result = aggregate(rows)
    assert result["m"]["fact_qa"]["answer_correct"] == 0.5
    assert result["m"]["fact_qa"]["n"] == 2
    assert result["m"]["all"]["n"] == 3
    assert result["m"]["all"]["n_answer_correct"] == 2
    assert result["m"]["all"]["refused"] == round(1 / 3, 4)
    assert result["m"]["procedure"]["answer_correct"] is None
    assert result["m"]["all"]["invalid_citations"] == 1.0
    with pytest.raises(ValueError):
        score_answer(None, "x", mode="open_book")


def test_retrieved_mode_scores_against_the_retrieved_bundle(records):
    r = records["fact_qa.f-zorvex7-open"]
    kg = load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")
    shown = ContextBundle.from_graph(kg, ["f-zorvex7-open", "f-p2-flow"])
    answer = "42 kPa [f-zorvex7-open] [f-p2-flow] [f-kaltra-hq]"
    score = score_answer(r, answer, mode=RETRIEVED, context=shown)
    assert score.answer_correct and score.citation_recall == 1.0
    assert score.invalid_citations == 1  # f-kaltra-hq was not retrieved
    assert score.refusal_correct is True
    assert score.context_recall == 1.0
    missing = ContextBundle.from_graph(kg, ["f-p2-flow"])
    assert score_answer(r, "42 kPa", mode=RETRIEVED, context=missing).context_recall == 0.0
    assert score_answer(r, answer, mode=WITH_CONTEXT).context_recall is None
    with pytest.raises(ValueError, match="needs the context"):
        score_answer(r, answer, mode=RETRIEVED)


def test_with_context_scores_traces_against_their_gold_context():
    from ragdoll.config import WorldsConfig
    from ragdoll.dataset.worlds import generate_worlds_records

    traces = [
        r
        for r in generate_worlds_records(WorldsConfig(count=2, questions=1), seed=1)
        if r.trace is not None and r.trace.pattern == "chain"
    ]
    record = traces[0]
    found = [c for c in record.citations if c not in record.context.citable_ids()]
    assert found, "a chain's answer cites facts only the queries find"
    score = score_answer(record, record.answer, mode=WITH_CONTEXT)
    assert score.invalid_citations == 0 and score.citation_recall == 1.0


def test_parametric_leak_flags_remembered_values_the_context_lacks(records):
    import dataclasses

    record = next(r for r in records.values() if r.task_type == "fact_qa")
    assert score_answer(record, record.answer, mode=WITH_CONTEXT).parametric_leak is None
    params = {**record.provenance.params, "real_answer": ["1887"]}
    probe = dataclasses.replace(
        record, provenance=dataclasses.replace(record.provenance, params=params)
    )
    assert score_answer(probe, record.answer, mode=WITH_CONTEXT).parametric_leak is False
    leaked = score_answer(probe, "It opened in 1887.", mode=WITH_CONTEXT)
    assert leaked.parametric_leak is True
    # In closed-book mode nothing is shown, so a remembered value is a leak too.
    assert score_answer(probe, "1887", mode=CLOSED_BOOK).parametric_leak is True


def test_code_answers_are_run_against_every_test_and_checked_for_known_mistakes():
    from ragdoll.config import ImportConfig
    from ragdoll.dataset.importers import import_records
    from ragdoll.finetune.metrics import code_tests, score_code
    from ragdoll.knowledge import load_kg as load
    from ragdoll.pitfalls import pitfalls

    catalogue_path = paths.REPO_ROOT / "examples" / "pitfalls" / "python-pitfalls.json"
    sample = paths.REPO_ROOT / "tests" / "data" / "opc-sft-sample.jsonl"
    records, _ = import_records(
        ImportConfig(format="opc-sft", path=sample, pitfalls=catalogue_path)
    )
    record = next(r for r in records if r.id.endswith(".109"))
    assert code_tests(record) == record.provenance.params["tests"]
    catalogue = pitfalls(load(catalogue_path))

    fields, details = score_code(record, record.answer, execute=True, catalogue=catalogue)
    assert fields == {
        "code_entry_point": True,
        "tests_passed": 1.0,
        "code_correct": True,
        "pitfall_free": True,
    }
    assert list(details["tests"]["results"]) == ["passed", "passed"]

    wrong = "```python\ndef merge(first, second=[]):\n    return first\n```"
    fields, details = score_code(record, wrong, execute=True, catalogue=catalogue)
    assert fields == {
        "code_entry_point": True,
        "tests_passed": 0.5,
        "code_correct": False,
        "pitfall_free": False,
    }
    assert details["pitfalls"][0]["pitfall"] == "pit-mutable-default"

    fields, _ = score_code(record, "No code here.", execute=True)
    assert fields == {"code_entry_point": False, "tests_passed": 0.0, "code_correct": False}
    for body in (
        "# def merge(a):",
        "def merge(:",
        "def other(): pass",
        "def merge(): pass\nreturn 1",
    ):
        assert not score_code(record, f"```python\n{body}\n```")[0]["code_entry_point"]
    assert score_code(record, "```python\ndef merge(): pass\nraise RuntimeError\n```")[0] == {
        "code_entry_point": True
    }
    assert score_code(record, wrong, catalogue=catalogue)[0] == {
        "code_entry_point": True,
        "pitfall_free": False,
    }
    plain = "def merge(first, second=None):\n    return first + (second or [])"
    fields, details = score_code(record, plain, execute=True)
    assert fields["code_correct"] and fields["code_entry_point"] and details["format"] == "plain"
    for text in ("Some prose.\n" + plain, "def wrong(): pass", "def merge(:", "# def merge(a):"):
        fields, details = score_code(record, text, execute=True)
        assert not fields["code_entry_point"] and details["tests"] == {"error": "no code"}
    other = next(
        r
        for r in generate_records(
            load(paths.REPO_ROOT / "examples" / "toy-kg.json"),
            DatasetConfig(
                allowed_licences=("Apache-2.0",),
                kg_path=paths.REPO_ROOT / "examples" / "toy-kg.json",
            ),
            6,
        )
    )
    assert score_code(other, wrong, execute=True, catalogue=catalogue) == ({}, {})


def test_equivalent_answers_are_reported_next_to_answer_correct(records):
    from dataclasses import replace

    fact = next(r for r in records.values() if r.task_type == "fact_qa")

    def scored(key, answer, question="Which country is it?", aliases=()):
        provenance = replace(
            fact.provenance, params={**fact.provenance.params, "answer_aliases": list(aliases)}
        )
        record = replace(fact, question=question, answer_keys=(key,), provenance=provenance)
        score = score_answer(record, answer, mode="closed_book")
        return score.answer_correct, score.answer_equivalent

    assert scored("U.S.", "The answer is United States.") == (False, True)
    assert scored("America", "It lies in the US [c01].") == (False, True)
    assert scored("U.S.", "The answer is U.S.") == (True, True)
    # Only the conclusion counts, never a step on the way, a region or a pronoun.
    assert scored("U.S.", "Its country: United States [c01]. The answer is Canada.")[1] is False
    assert scored("U.S.", "The answer is South America.")[1] is False
    assert scored("U.S.", "They told us.")[1] is False
    assert scored("U.S.", "The context does not contain the answer.")[1] is False
    # A name the question already gives proves nothing.
    assert scored("U.S.", "In the United States.", "Who left the United States?")[1] is False
    # Aliases the dataset lists.
    assert scored("Mount Everest", "The answer is Everest.", aliases=["Everest"])[1] is True
    assert scored("Mount Everest", "The answer is K2.", aliases=["Everest"])[1] is False
    # A count without its unit words, only for "how many".
    many = "How many representatives are there?"
    assert scored("125 state representatives", "The answer is 125.", many)[1] is True
    assert scored("125 state representatives", "The answer is 125 or 130.", many)[1] is False
    assert scored("125 state representatives", "The answer is 1250.", many)[1] is False
    assert scored("125 state representatives", "The answer is 125.")[1] is False


def test_refusals_with_all_citations_are_separate_from_missing_context(records):
    r = records["fact_qa.f-zorvex7-open"]
    empty = ContextBundle.from_graph(r.context.graph, [])
    assert (
        score_answer(r, NOT_IN_CONTEXT, mode=RETRIEVED, context=empty).refused_with_evidence is None
    )
    assert score_answer(r, NOT_IN_CONTEXT, mode=WITH_CONTEXT).refused_with_evidence is True
    assert score_answer(r, r.answer, mode=WITH_CONTEXT).refused_with_evidence is False
    missing = records["unanswerable.f-zorvex7-open"]
    assert score_answer(missing, NOT_IN_CONTEXT, mode=WITH_CONTEXT).refused_with_evidence is None
