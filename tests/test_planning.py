from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.context import ContextBundle
from ragdoll.knowledge import load_kg
from ragdoll.planning import (
    PLAN_MAX_QUERIES,
    PLANNER_SYSTEM_PROMPT,
    PLANNING_FORMAT_VERSION,
    Plan,
    PlanError,
    build_planning_messages,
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
    assert PLANNING_FORMAT_VERSION == 1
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
    from ragdoll.planning import format_plan

    plan = {"queries": [{"entity": "e-x", "op": "about"}], "action": "query"}
    text = format_plan(plan)
    assert text == '{"action": "query", "queries": [{"op": "about", "entity": "e-x"}]}'
    assert format_plan(parse_plan(text)) == text
    assert format_plan({"action": "answer"}) == '{"action": "answer"}'
