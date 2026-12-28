from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.context import ContextBundle
from ragdoll.knowledge import load_kg
from ragdoll.planning import (
    GUIDED_SYSTEM_PROMPT,
    PLAN_MAX_QUERIES,
    PLANNER_SYSTEM_PROMPT,
    PLANNING_FORMAT_VERSION,
    Plan,
    PlanError,
    build_planning_messages,
    format_plan,
    format_query,
    parse_plan,
)

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"

GOLDEN_SYSTEM = (
    "You decide which knowledge-graph queries are needed to answer a question. You see the "
    "question, the context retrieved so far, the entities you may query and the queries already "
    "run. If the context contains everything needed to answer, or no query can help, reply "
    'exactly: {"action": "answer"}\n'
    'Otherwise reply with one JSON object {"action": "query", "queries": [...]} holding '
    "at most 4 new queries from this list:\n"
    '{"op": "search", "text": "<keywords>"} finds facts, procedures and excerpts by keywords\n'
    '{"op": "about", "entity": "<entity id>"} lists the facts and procedures about an entity\n'
    '{"op": "about", "entity": "<entity id>", "relation": "object"} lists the facts that point '
    "to an entity\n"
    '{"op": "get", "ids": ["<id>"]} fetches items by id\n'
    "Use only entity ids from the Entities list. Reply with the JSON object only."
)


def test_planning_prompt_golden():
    """Any change here must bump PLANNING_FORMAT_VERSION."""
    assert PLANNING_FORMAT_VERSION == 2
    assert PLAN_MAX_QUERIES == 4
    assert PLANNER_SYSTEM_PROMPT == GOLDEN_SYSTEM
    kg = load_kg(TOY_KG)
    bundle = ContextBundle.from_graph(kg, ["f-zorvex7-maker"])
    messages = build_planning_messages(
        "When was the maker of Zorvex-7 relief valve founded?",
        bundle,
        bundle.graph.entities,
        [{"text": "zorvex maker", "op": "search"}],
    )
    assert messages[0] == {"role": "system", "content": GOLDEN_SYSTEM}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == (
        "Context:\n"
        "[f-zorvex7-maker] Zorvex-7 relief valve | manufacturer | Kaltra Fluidics\n\n"
        "Entities:\n"
        "- e-zorvex7: Zorvex-7 relief valve (valve)\n"
        "- e-kaltra: Kaltra Fluidics (company)\n\n"
        "Queries already run:\n"
        '{"op": "search", "text": "zorvex maker"}\n\n'
        "Question: When was the maker of Zorvex-7 relief valve founded?"
    )


def test_planning_prompt_empty_parts():
    kg = load_kg(TOY_KG)
    content = build_planning_messages("Q?", ContextBundle.from_graph(kg, []), [])[1]["content"]
    assert content == (
        "Context:\n(no context)\n\nEntities:\n(none)\n\nQueries already run:\n(none)\n\n"
        "Question: Q?"
    )


def test_format_query_puts_op_first():
    assert format_query({"ids": ["a"], "op": "get"}) == '{"op": "get", "ids": ["a"]}'


@pytest.mark.parametrize(
    "reply",
    [
        '{"action": "answer"}',
        '  ```json\n{"action": "answer"}\n```',
        'Sure. {"action": "answer"} That is all.',
    ],
)
def test_parse_answer(reply):
    assert parse_plan(reply) == Plan("answer")


def test_parse_query_plan():
    plan = parse_plan(
        '{"action": "query", "queries": [{"op": "search", "text": "kaltra"},'
        ' {"op": "about", "entity": "e-kaltra"}]}'
    )
    assert plan.action == "query"
    assert [q["op"] for q in plan.queries] == ["search", "about"]
    assert plan.to_dict()["queries"][1] == {"op": "about", "entity": "e-kaltra"}


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("I think we can answer.", "no JSON object"),
        ('{"action": "answer"', "not valid JSON"),
        ('{"action": "think"}', "action must be one of"),
        ('{"action": "answer", "queries": []}', "unknown key"),
        ('{"action": "query"}', "non-empty queries"),
        ('{"action": "query", "queries": []}', "non-empty queries"),
        ('{"action": "query", "queries": ["search"]}', "JSON object"),
        ('{"action": "query", "queries": [{"op": "neighbors", "node": "x"}]}', "op must be"),
        (
            '{"action": "query", "queries": ['
            + ", ".join(['{"op": "search", "text": "a"}'] * 5)
            + "]}",
            "at most 4",
        ),
    ],
)
def test_parse_errors(reply, message):
    with pytest.raises(PlanError, match=message):
        parse_plan(reply)


def test_format_plan_is_canonical_and_parses():
    plan = {"queries": [{"entity": "e-x", "op": "about"}], "action": "query"}
    text = format_plan(plan)
    assert text == '{"action": "query", "queries": [{"op": "about", "entity": "e-x"}]}'
    assert format_plan(parse_plan(text)) == text
    assert format_plan({"action": "answer"}) == '{"action": "answer"}'


GOLDEN_GUIDED = (
    "Choose the next knowledge-graph lookup. Return one JSON object only. "
    'Use {"action": "query", "note": "...", "discard": ["item-id"], "queries": [...]} '
    'or {"action": "answer", "note": "...", "discard": [...]}. '
    "Write a short retrieval note (up to 384 characters) before the queries. "
    "Identify the relevant link among alternatives in the question and visible facts. "
    "Say what evidence is missing and which direction to check. Never guess unseen names or values. "
    "Optionally discard up to 32 irrelevant Context item ids. Keep every supporting "
    "link and any conflicting evidence. Discarded items stay out. Never repeat a query. "
    "Choose answer when the evidence is complete or no useful lookup remains, even if a fact "
    "is missing. Use up to 4 queries with listed entity ids:\n"
    '{"op": "about", "entity": "<id>"} finds facts with this subject and its procedures\n'
    '{"op": "about", "entity": "<id>", "relation": "object"} finds facts pointing to it\n'
    '{"op": "search", "text": "<keywords>"} finds matching entities and items\n'
    '{"op": "get", "ids": ["<id>"]} fetches items by id'
)


def test_guided_prompt_and_reply_golden():
    kg = load_kg(TOY_KG)
    assert GUIDED_SYSTEM_PROMPT == GOLDEN_GUIDED
    msgs = build_planning_messages(
        "Q?", ContextBundle.from_graph(kg, []), [], guided=True, discarded=["a", "b"], stalled=True
    )
    assert msgs[0]["content"] == GOLDEN_GUIDED
    assert msgs[1]["content"] == (
        "Context:\n(no context)\n\nEntities:\n(none)\n\nQueries already run:\n(none)\n\n"
        "Discarded item ids: a, b\nLast lookup added nothing. Try a different lead or finish.\n\n"
        "Question: Q?"
    )
    reply = (
        '{"action": "query", "note": "Check the maker.", "discard": ["f-a"], '
        '"queries": [{"op": "about", "entity": "e-x"}]}'
    )
    assert format_plan(parse_plan(reply)) == reply
    with pytest.raises(PlanError, match="unknown"):
        parse_plan(reply, guided=False)


@pytest.mark.parametrize(
    "extra",
    [
        {"note": " "},
        {"note": 1},
        {"note": "x" * 385},
        {"note": "x\ny"},
        {"discard": "a"},
        {"discard": ["a", "a"]},
        {"discard": [["a"]]},
        {"discard": ["[fact]"]},
        {"discard": [str(i) for i in range(33)]},
    ],
)
def test_bad_guided_fields(extra):
    import json

    with pytest.raises(PlanError):
        parse_plan(json.dumps({"action": "answer", **extra}))


def test_canonical_guided_reply_accepts_only_a_complete_grammar_subset():
    from ragdoll.planning import canonical_guided_reply

    answer = format_plan(Plan("answer", note="Enough.", discard=("f1",)))
    assert canonical_guided_reply(answer)
    assert not canonical_guided_reply(answer + " more")
    assert not canonical_guided_reply(format_plan(Plan("answer")))
    for query, valid in (
        ({"op": "search", "text": 'a "phrase"'}, True),
        ({"op": "about", "entity": "e1", "relation": "object"}, True),
        ({"op": "get", "ids": ["f1", "f2"]}, True),
        ({"op": "get", "ids": ["bad id"]}, False),
        ({"op": "about", "entity": "e1", "relation": "subject"}, False),
        ({"op": "search", "text": "a\nb"}, False),
        ({"op": "search", "text": "a", "limit": 1}, False),
        ({"op": "get", "ids": []}, False),
    ):
        reply = format_plan(Plan("query", (query,), note="Look it up."))
        assert canonical_guided_reply(reply) is valid
