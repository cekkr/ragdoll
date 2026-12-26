from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.config import RetrievalConfig
from ragdoll.context import serialize_context
from ragdoll.engine.query import BudgetExceeded, QueryBudget
from ragdoll.engine.retrieval import Retriever, estimate_tokens
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


@pytest.fixture(scope="module")
def store():
    return MemoryGraphStore(load_kg(TOY_KG))


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 2


def test_single_fact(store):
    result = Retriever(store).retrieve("What is the opening pressure of Zorvex-7 relief valve?")
    assert result.items[0] == "f-zorvex7-open"
    assert result.ranked[0].lexical == 1.0
    assert result.context_tokens == estimate_tokens(serialize_context(result.bundle))
    assert result.trace[0]["query"]["op"] == "search"


def test_two_hop_finds_the_unnamed_fact(store):
    """The question never names Kaltra; graph expansion through the maker fact finds it."""
    question = "What is the founding year of the manufacturer of Zorvex-7 relief valve?"
    graph_only = Retriever(store, RetrievalConfig(hops=0)).retrieve(question)
    result = Retriever(store, RetrievalConfig(top_k=4)).retrieve(question)
    assert {"f-zorvex7-maker", "f-kaltra-founded"} <= set(result.items)
    scored = {r.id: r for r in result.ranked}
    assert scored["f-kaltra-founded"].graph > 0
    assert all(r.graph == 0 for r in graph_only.ranked)


def test_procedure_and_chunks(store):
    result = Retriever(store, RetrievalConfig(top_k=3)).retrieve(
        "How do I calibrate the PS-4 pressure sensor?"
    )
    assert "p-calibrate-ps4" in result.items
    chunk = Retriever(store, RetrievalConfig(top_k=2)).retrieve(
        "Which reservoir does the station lift water to?"
    )
    assert "c-station-intro" in chunk.items


def test_ranking_is_deterministic_and_bounded(store):
    retriever = Retriever(store, RetrievalConfig(top_k=5))
    a = retriever.retrieve("Pump P2 pressure sensor")
    b = retriever.retrieve("Pump P2 pressure sensor")
    assert a.to_dict() == b.to_dict()
    assert len(a.items) <= 5
    scores = [(-r.score, r.id) for r in a.ranked]
    assert scores == sorted(scores)
    for r in a.ranked:
        assert r.score == pytest.approx(1 - (1 - r.lexical) * (1 - r.graph), abs=1e-5)


def test_token_budget_skips_and_continues(store):
    question = "How do I replace the seal of the Zorvex-7 relief valve with the K-40 seal kit?"
    full = Retriever(store, RetrievalConfig(top_k=6, token_budget=4096)).retrieve(question)
    assert "p-replace-seal" in full.items
    tight = Retriever(store, RetrievalConfig(top_k=6, token_budget=120)).retrieve(question)
    assert "p-replace-seal" in tight.skipped  # the long procedure does not fit
    assert tight.items  # but smaller items after it still do
    assert tight.context_tokens <= 120
    nothing = Retriever(store, RetrievalConfig(token_budget=16)).retrieve(question)
    assert nothing.items == () and nothing.skipped


def test_no_match_gives_empty_context(store):
    result = Retriever(store).retrieve("Quixotic zebras?")
    assert result.items == () and result.ranked == ()
    assert serialize_context(result.bundle) == "(no context)"


def test_query_budget_applies(store):
    with pytest.raises(BudgetExceeded):
        Retriever(store).retrieve("Zorvex-7 relief valve", budget=QueryBudget(max_queries=2))


def test_model_tokenizer_is_used(store):
    calls = []

    def count(text):
        calls.append(text)
        return 1

    result = Retriever(store, count_tokens=count).retrieve("Pump P2 rated flow")
    assert calls and result.context_tokens == 1


def test_wordnet_expands_planned_and_initial_search_without_overflow(store, tmp_path, monkeypatch):
    from ragdoll.engine import retrieval
    from ragdoll.engine.planner import Planner
    from ragdoll.engine.query import MAX_TERMS, MAX_TEXT, Search
    from ragdoll.lexicon import Lexicon

    lexicon = Lexicon()
    lexicon.add("company-n", "eng", "maker")
    lexicon.add("company-n", "eng", "manufacturer")
    monkeypatch.setattr(retrieval, "load_lexicon", lambda path: lexicon)
    retriever = Retriever(store, RetrievalConfig(wordnet_dir=tmp_path, hops=0))
    assert retriever.retrieve("maker").items == ("f-zorvex7-maker",)
    query = Planner(retriever, lambda _: None)._query({"op": "search", "text": "maker"})
    assert query.text == "maker manufacturer"
    for text in ("maker".ljust(MAX_TEXT), "maker " + " ".join(map(str, range(MAX_TERMS - 1)))):
        assert retriever.expanded(Search(text)) == Search(text)
