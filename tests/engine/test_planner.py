from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import PlanningConfig, RetrievalConfig
from ragdoll.engine.planner import Planner
from ragdoll.engine.query import QueryBudget
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg
from ragdoll.planning import PLANNER_SYSTEM_PROMPT

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"
QUESTION = "What is the founding year of the manufacturer of Zorvex-7 relief valve?"


@pytest.fixture(scope="module")
def store():
    return MemoryGraphStore(load_kg(TOY_KG))


class Script:
    """A chat stand-in replying with scripted texts and recording the prompts."""

    def __init__(self, *replies):
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.prompts = []

    def __call__(self, messages):
        self.prompts.append(messages)
        text = self.replies.pop(0)
        return Completion(text, None, text, "prompt", 50 + len(self.prompts), 7, "stop")


def narrow(store):
    """A retriever that keeps only the best item, so the two-hop fact is missing."""
    return Retriever(store, RetrievalConfig(top_k=1, hops=0))


def test_about_query_adds_the_missing_hop(store):
    chat = Script(
        {"action": "query", "queries": [{"op": "about", "entity": "e-kaltra"}]},
        {"action": "answer"},
    )
    result = Planner(narrow(store), chat, PlanningConfig(max_rounds=3)).retrieve(QUESTION)
    assert "f-kaltra-founded" in result.items
    assert result.items[0] == "f-zorvex7-maker"
    assert len(chat.prompts) == 2
    assert chat.prompts[0][0]["content"] == PLANNER_SYSTEM_PROMPT
    first, second = chat.prompts[0][1]["content"], chat.prompts[1][1]["content"]
    assert "- e-kaltra: Kaltra Fluidics (company)" in first
    assert "Queries already run:\n(none)" in first
    assert '{"op": "about", "entity": "e-kaltra"}' in second
    assert "[f-kaltra-founded]" in second
    one, two = result.rounds
    assert one["plan"]["action"] == "query"
    assert "f-kaltra-founded" in one["new_items"]
    assert one["queries"][0]["query"]["limit"] == 5  # capped at query_limit
    assert one["prompt_tokens"] == 51
    assert two["plan"] == {"action": "answer"}
    assert any(t["query"]["op"] == "about" for t in result.trace)
    assert result.to_dict()["rounds"] == list(result.rounds)


def test_search_lists_found_entities(store):
    chat = Script(
        {"action": "query", "queries": [{"op": "search", "text": "Varnhollow", "limit": 40}]},
        {"action": "answer"},
    )
    result = Planner(narrow(store), chat, PlanningConfig(max_rounds=2)).retrieve(QUESTION)
    first_round = result.rounds[0]
    assert first_round["queries"][0]["query"]["kinds"][0] == "entity"
    assert first_round["queries"][0]["query"]["limit"] == 5
    assert "e-varnhollow" in first_round["new_entities"]
    assert "- e-varnhollow: Varnhollow (city)" in chat.prompts[1][1]["content"]


def test_invalid_reply_stops_planning(store):
    chat = Script("I would look up the manufacturer.")
    planner = Planner(narrow(store), chat, PlanningConfig(max_rounds=3))
    result = planner.retrieve(QUESTION)
    assert result.items == narrow(store).retrieve(QUESTION).items
    (only,) = result.rounds
    assert only["plan"] is None
    assert only["errors"][0].startswith("plan: ")


def test_bad_and_repeated_queries_are_skipped(store):
    chat = Script(
        {
            "action": "query",
            "queries": [
                {"op": "about", "entity": "not an id"},
                {"op": "about", "entity": "e-kaltra"},
                {"op": "about", "entity": "e-kaltra", "limit": 5},
                {"op": "search", "text": "x", "bogus": 1},
            ],
        },
        {"action": "answer"},
    )
    result = Planner(narrow(store), chat, PlanningConfig(max_rounds=2)).retrieve(QUESTION)
    errors = result.rounds[0]["errors"]
    assert len(errors) == 3
    assert "entity must be a node id" in errors[0]
    assert errors[1].endswith("already run")
    assert "unknown key" in errors[2]
    assert len(result.rounds[0]["queries"]) == 1


def test_round_without_news_stops(store):
    chat = Script({"action": "query", "queries": [{"op": "get", "ids": ["f-zorvex7-maker"]}]})
    result = Planner(narrow(store), chat, PlanningConfig(max_rounds=4)).retrieve(QUESTION)
    assert len(result.rounds) == 1
    assert result.rounds[0]["new_items"] == []


def test_budget_exhaustion_is_reported(store):
    chat = Script({"action": "query", "queries": [{"op": "about", "entity": "e-kaltra"}]})
    planner = Planner(narrow(store), chat, PlanningConfig(max_rounds=2))
    first = narrow(store).retrieve(QUESTION)
    result = planner.retrieve(QUESTION, budget=QueryBudget(max_queries=len(first.trace)))
    assert "query budget exhausted" in result.rounds[0]["errors"][0]
    assert result.items == first.items


def test_zero_rounds_is_plain_retrieval(store):
    chat = Script()
    result = Planner(narrow(store), chat, PlanningConfig(max_rounds=0)).retrieve(QUESTION)
    assert chat.prompts == []
    assert result.rounds == ()
    assert result.items == narrow(store).retrieve(QUESTION).items


@pytest.mark.model
def test_reference_model_plans_valid_queries(reference_inference_config, store):
    """The unmodified reference model produces a parsable plan for a missing hop."""
    from ragdoll.backends.gguf import GGUFModel

    with GGUFModel(reference_inference_config) as model:
        planner = Planner(
            Retriever(store, RetrievalConfig(top_k=1, hops=0), count_tokens=model.count_tokens),
            model.chat,
            PlanningConfig(max_rounds=2),
        )
        result = planner.retrieve(QUESTION)
    assert result.rounds
    assert result.rounds[0]["plan"] is not None, result.rounds[0]["reply"]
