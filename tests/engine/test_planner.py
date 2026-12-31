from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import PlanningConfig, RetrievalConfig
from ragdoll.engine.planner import Planner
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import KnowledgeGraph, load_kg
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


def about(entity, **extra):
    return {"action": "query", "queries": [{"op": "about", "entity": entity, **extra}]}


@pytest.fixture
def one_way_store():
    """``e-song`` points to ``e-band``; nothing is stated about ``e-band`` itself."""
    source = {"id": "s1", "title": "Notes", "licence": "Apache-2.0"}
    return MemoryGraphStore(
        KnowledgeGraph.from_dict(
            {
                "format_version": 1,
                "id": "one-way",
                "version": "1",
                "sources": [source],
                "entities": [
                    {"id": "e-band", "type": "band", "name": "Velk Trio", "sources": ["s1"]},
                    {"id": "e-song", "type": "song", "name": "Ondral", "sources": ["s1"]},
                    {"id": "e-town", "type": "city", "name": "Brask", "sources": ["s1"]},
                ],
                "facts": [
                    {
                        "id": "f-song-performer",
                        "subject": "e-song",
                        "predicate": "performer",
                        "object": "e-band",
                        "sources": ["s1"],
                    },
                    {
                        "id": "f-town-population",
                        "subject": "e-town",
                        "predicate": "population",
                        "value": "900",
                        "sources": ["s1"],
                    },
                ],
            }
        )
    )


def plan_from_nothing(store, chat, budget=None, **settings):
    planner = Planner(Retriever(store, RetrievalConfig()), chat, PlanningConfig(**settings))
    return planner.plan(
        "What did Velk Trio perform?", [], QueryRunner(store, budget or QueryBudget())
    )


def test_direction_fallback_is_on_by_default(one_way_store):
    chat = Script(about("e-band"), {"action": "answer"})
    result = plan_from_nothing(one_way_store, chat, max_rounds=3)
    assert result.items == ("f-song-performer",)
    assert len(result.rounds[0]["fallback"]) == 1


def test_direction_fallback_can_be_turned_off(one_way_store):
    chat = Script(about("e-band"))
    result = plan_from_nothing(one_way_store, chat, max_rounds=3, direction_fallback=False)
    assert result.items == ()
    assert len(result.rounds) == 1
    assert result.rounds[0]["fallback"] == []


@pytest.mark.parametrize(
    ("entity", "planned", "reverse", "found"),
    [
        ("e-band", {}, {"relation": "object"}, "f-song-performer"),
        ("e-song", {"relation": "object"}, {}, "f-song-performer"),
        ("e-town", {"relation": "object", "limit": 3}, {"limit": 3}, "f-town-population"),
    ],
)
def test_direction_fallback_reverses_an_empty_about(one_way_store, entity, planned, reverse, found):
    chat = Script(about(entity, **planned), {"action": "answer"})
    result = plan_from_nothing(one_way_store, chat, max_rounds=3, direction_fallback=True)
    first = result.rounds[0]
    assert result.items == (found,)
    assert first["fallback"] == [{"op": "about", "entity": entity, **reverse}]
    assert [q["ids"] for q in first["queries"]] == [[], [found]]
    assert first["errors"] == []
    # The next prompt lists both queries, so the model does not ask the second again.
    run = chat.prompts[1][1]["content"].split("Queries already run:")[1]
    assert run.count('"op": "about"') == 2


def test_direction_fallback_leaves_a_productive_round_alone(one_way_store):
    chat = Script(about("e-song"), {"action": "answer"})
    result = plan_from_nothing(one_way_store, chat, max_rounds=3, direction_fallback=True)
    assert result.rounds[0]["fallback"] == []
    assert len(result.trace) == 1


def test_direction_fallback_that_finds_nothing_stops(one_way_store):
    chat = Script(about("e-song"), about("e-song", relation="object"))
    result = plan_from_nothing(one_way_store, chat, max_rounds=4, direction_fallback=True)
    # Round 2 reverses to round 1's query: not run twice, not an error of the model.
    assert len(result.rounds) == 2
    assert result.rounds[1]["fallback"] == []
    assert result.rounds[1]["errors"] == []


def test_direction_fallback_is_charged_to_the_budget(one_way_store):
    result = plan_from_nothing(
        one_way_store,
        Script(about("e-band")),
        QueryBudget(max_queries=1),
        max_rounds=3,
        direction_fallback=True,
    )
    assert "query budget exhausted" in result.rounds[0]["errors"][0]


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


def test_guided_prunes_before_next_prompt_and_answer_without_resurrection(store):
    from ragdoll.engine.answer import Engine

    chat = Script(
        about("e-kaltra"),
        {
            "action": "query",
            "note": "The headquarters is unrelated.",
            "discard": ["f-kaltra-hq"],
            "queries": [{"op": "get", "ids": ["f-kaltra-hq"]}],
        },
        {
            "action": "answer",
            "note": "The founding year is present.",
            "discard": ["f-zorvex7-maker"],
        },
        "Founded [f-kaltra-founded].",
    )
    engine = Engine(narrow(store), chat, PlanningConfig(guided=True, max_rounds=6))
    result = engine.answer(QUESTION)
    one, two, three = result.retrieval.rounds
    assert "f-kaltra-hq" in one["new_items"]
    assert two["discarded"] == ["f-kaltra-hq"] and not two["new_items"]
    assert three["discarded"] == ["f-zorvex7-maker"]
    third = chat.prompts[2][-1]["content"]
    assert "Discarded item ids: f-kaltra-hq" in third and "[f-kaltra-hq]" not in third
    assert "Last lookup added nothing" in third
    answer = chat.prompts[3][-1]["content"]
    assert "f-kaltra-hq" not in answer and "f-zorvex7-maker" not in answer
    assert "The headquarters is unrelated." not in answer
    assert "[f-kaltra-founded]" in answer
    assert result.retrieval.context_tokens == narrow(store).pack(list(result.retrieval.items))[2]
    chat.replies.append('{"action": "answer"}')
    assert engine.retrieve(QUESTION).items == ("f-zorvex7-maker",)


def test_guided_ignores_a_discard_outside_the_context_and_runs_the_plan(store):
    chat = Script(
        {**about("e-kaltra"), "discard": ["f-unknown", "f-zorvex7-maker"]},
        {"action": "answer", "discard": ["f-unknown"]},
    )
    result = Planner(narrow(store), chat, PlanningConfig(guided=True, max_rounds=3)).retrieve(
        QUESTION
    )
    one, two = result.rounds
    assert one["errors"] == ["plan: ignored discard, outside the context: ['f-unknown']"]
    assert one["queries"] and one["discarded"] == ["f-zorvex7-maker"]
    assert one["plan"]["discard"] == ["f-unknown", "f-zorvex7-maker"]
    assert "Discarded item ids: f-zorvex7-maker\n" in chat.prompts[1][-1]["content"]
    assert two["errors"] and two["discarded"] == []
    assert "f-kaltra-founded" in result.items and "f-zorvex7-maker" not in result.items


def test_guided_keeps_the_link_it_follows(store):
    link = {
        **about("e-kaltra"),
        "note": "The maker link [f-zorvex7-maker] identifies Kaltra.",
        "discard": ["f-zorvex7-maker"],
    }
    side = {
        **about("e-zorvex7"),
        "note": "Kaltra has a headquarters [f-kaltra-hq].",
        "discard": ["f-kaltra-hq"],
    }
    answer = {
        "action": "answer",
        "note": "[f-kaltra-founded] supplies the year.",
        "discard": ["f-kaltra-founded"],
    }
    result = Planner(
        narrow(store),
        Script(link, side, answer),
        PlanningConfig(guided=True, max_rounds=4),
    ).retrieve(QUESTION)
    one, two, three = result.rounds
    assert one["errors"] == ["plan: ignored discard, the reply relies on it: ['f-zorvex7-maker']"]
    assert one["discarded"] == []
    # A cited side fact that does not lead to the next lookup may be discarded.
    assert two["discarded"] == ["f-kaltra-hq"]
    assert not any("discard" in error for error in two["errors"])
    assert three["discarded"] == []
    assert {"f-zorvex7-maker", "f-kaltra-founded"} <= set(result.items)
    assert "f-kaltra-hq" not in result.items


def test_guided_discard_frees_budget_for_skipped_evidence(store):
    # A one-item budget lets the planner promote previously skipped evidence.
    retriever = Retriever(
        store, RetrievalConfig(token_budget=32), count_tokens=lambda s: 32 * s.count("[")
    )
    chat = Script(
        {
            "action": "query",
            "discard": ["f-zorvex7-maker"],
            "queries": [{"op": "get", "ids": ["f-kaltra-founded"]}],
        },
        {"action": "answer"},
    )
    planner = Planner(retriever, chat, PlanningConfig(guided=True, max_rounds=3))
    result = planner.plan(QUESTION, ["f-zorvex7-maker", "f-kaltra-founded"], QueryRunner(store))
    assert result.items == ("f-kaltra-founded",) and not result.skipped
    assert "[f-kaltra-founded]" in chat.prompts[1][-1]["content"]


def test_guided_search_equivalence_and_stall_limit(store):
    def search(text):
        return {"action": "query", "queries": [{"op": "search", "text": text}]}

    cfg = PlanningConfig(guided=True, max_rounds=8)
    for second, repeated in [("MISSING  imaginary", True), ("nowhere", False)]:
        chat = Script(search("imaginary missing"), search(second))
        result = Planner(narrow(store), chat, cfg).retrieve(QUESTION)
        assert len(result.rounds) == 2
        assert bool(result.rounds[1]["errors"]) == repeated
        assert bool(result.rounds[1]["queries"]) != repeated


def test_recovery_keeps_cited_bridge_across_rounds_and_releases_side_fact(store):
    start = {**about("e-kaltra"), "note": "Follow [f-zorvex7-maker] to Kaltra."}
    answer = {"action": "answer", "discard": ["f-zorvex7-maker", "f-kaltra-hq"]}
    for enabled in (False, True):
        settings = PlanningConfig(guided=True, recover_guided=enabled, max_rounds=3)
        result = Planner(narrow(store), Script(start, answer), settings).retrieve(QUESTION)
        assert ("f-zorvex7-maker" in result.items) == enabled
        assert result.rounds[-1].get("protected", []) == (["f-zorvex7-maker"] if enabled else [])
        assert "f-kaltra-founded" in result.items and "f-kaltra-hq" not in result.items
        assert not result.ready_path

    # A stalled lookup cannot permanently pin the link.
    start = {**about("e-kaltra", predicate="unknown"), "note": "Try [f-zorvex7-maker]."}
    answer = {"action": "answer", "discard": ["f-zorvex7-maker"]}
    result = Planner(narrow(store), Script(start, answer), settings).retrieve(QUESTION)
    assert not result.items


def test_recovery_searches_literal_question_word_without_dereferencing_unlisted_ids(store):
    settings = PlanningConfig(guided=True, recover_guided=True, max_rounds=2, query_limit=2)
    chat = Script(about("Kaltra"), {"action": "answer"})
    result = Planner(narrow(store), chat, settings).plan(
        "Where is «Kaltra»?", (), QueryRunner(store, QueryBudget())
    )
    first = result.rounds[0]
    assert first["errors"] == ["unlisted entity: Kaltra"]
    assert first["fallback"] == [{"op": "search", "text": "Kaltra", "limit": 2}]
    assert first["queries"][0]["query"]["op"] == "search"
    assert first["new_items"] or first["new_entities"]
    assert '"op": "search"' in chat.prompts[1][-1]["content"]
    for raw in ("e-kaltra", "Kalt", "is", "a" * 1001):
        result = Planner(narrow(store), Script(about(raw)), settings).plan(
            "Where is Kaltra? " + "a" * 1001, (), QueryRunner(store, QueryBudget())
        )
        assert not result.trace and not result.rounds[0]["fallback"]


def test_recovery_restores_only_unambiguous_accents(store):
    settings = PlanningConfig(guided=True, recover_guided=True, max_rounds=1)
    for question in ("¿Qué significa «caña»?", "¿Qué significa «can\u0303a»?"):
        result = Planner(narrow(store), Script(about("cana")), settings).plan(
            question, (), QueryRunner(store, QueryBudget())
        )
        assert result.rounds[0]["queries"][0]["query"]["text"] == "caña"
    result = Planner(narrow(store), Script(about("cana")), settings).plan(
        "¿Cana o caña?", (), QueryRunner(store, QueryBudget())
    )
    assert not result.trace and not result.rounds[0]["fallback"]
