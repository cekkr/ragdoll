from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.context import RAG_SYSTEM_PROMPT, build_messages
from ragdoll.engine import answer
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


@pytest.fixture(scope="module")
def retriever():
    return Retriever(MemoryGraphStore(load_kg(TOY_KG)))


def test_answer_renders_shared_prompt_and_checks_citations(retriever):
    seen = []

    def chat(messages):
        seen.append(messages)
        text = "It opens at 42 kPa [f-zorvex7-open] [f-zorvex7-open] [not-shown]."
        return Completion(text, None, text, "prompt", 100, 12, "stop")

    question = "What is the opening pressure of Zorvex-7 relief valve?"
    result = answer.Engine(retriever, chat).answer(f"  {question} ")
    assert seen == [build_messages(question, result.retrieval.bundle)]
    assert seen[0][0]["content"] == RAG_SYSTEM_PROMPT
    assert result.citations == ("f-zorvex7-open", "not-shown")
    assert result.invalid_citations == ("not-shown",)
    data = result.to_dict()
    assert data["retrieval"]["items"][0] == "f-zorvex7-open"
    assert data["prompt_tokens"] == 100


def test_answer_resolves_cited_sources(retriever):
    def chat(messages):
        text = "Step one [p-replace-seal.s1], valve [f-zorvex7-open], bogus [nope]."
        return Completion(text, None, text, "prompt", 10, 5, "stop")

    engine = answer.Engine(retriever, chat)
    result = engine.answer("How do I replace the seal of the Zorvex-7 relief valve?")
    assert "p-replace-seal" in result.retrieval.items
    by_id = {s["id"]: s for s in result.sources}
    assert by_id["src-valve-manual"]["cited_by"][0] == "p-replace-seal.s1"
    assert "nope" not in str(result.sources)
    assert set(result.timings) == {"retrieve_s", "generate_s", "total_s"}
    assert result.to_dict()["sources"] == [dict(s) for s in result.sources]


def test_answer_with_planning(retriever):
    from ragdoll.config import PlanningConfig
    from ragdoll.planning import PLANNER_SYSTEM_PROMPT

    calls = []

    def chat(messages):
        calls.append(messages[0]["content"])
        text = '{"action": "answer"}' if len(calls) == 1 else "1987 [f-kaltra-founded]"
        return Completion(text, None, text, "prompt", 10, 5, "stop")

    engine = answer.Engine(retriever, chat, PlanningConfig(max_rounds=2))
    result = engine.answer(
        "What is the founding year of the manufacturer of Zorvex-7 relief valve?"
    )
    assert calls == [PLANNER_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT]
    assert result.retrieval.rounds[0]["plan"] == {"action": "answer"}
    assert "planning rounds: 1" in answer.format_answer(result)


def test_empty_question(retriever):
    with pytest.raises(ValueError, match="empty"):
        answer.Engine(retriever, lambda m: None).answer("   ")


def test_cli_config_errors(tmp_path, capsys):
    config = tmp_path / "e.toml"
    config.write_text('name = "e"\nkind = "smoke"\n')
    assert answer.main([str(config), "What?"]) == 2
    assert "needs an [engine] section" in capsys.readouterr().err


@pytest.mark.model
def test_answer_with_reference_model(reference_inference_config, retriever):
    from ragdoll.backends.gguf import GGUFModel

    with GGUFModel(reference_inference_config) as model:
        engine = answer.Engine(
            Retriever(retriever.store, count_tokens=model.count_tokens), model.chat
        )
        result = engine.answer("What is the opening pressure of Zorvex-7 relief valve?")
    assert "42" in result.text
    assert "f-zorvex7-open" in result.citations
    assert result.invalid_citations == ()


def test_strict_grounding_refuses_unsupported_answers(retriever):
    from ragdoll.config import GroundingConfig
    from ragdoll.context import NOT_IN_CONTEXT

    def chat(messages):
        text = "It opens at 42 kPa [f-zorvex7-open], set by Hans Weber in 1974."
        return Completion(text, None, text, "prompt", 100, 12, "stop")

    question = "What is the opening pressure of Zorvex-7 relief valve?"
    loose = answer.Engine(retriever, chat).answer(question)
    assert loose.text.startswith("It opens") and loose.grounding is None
    strict = answer.Engine(retriever, chat, grounding=GroundingConfig(strict=True)).answer(question)
    assert strict.text == NOT_IN_CONTEXT and strict.citations == ()
    assert "1974" in strict.grounding["problems"][0] and "Hans" in strict.grounding["problems"][0]
    assert strict.grounding["original"].startswith("It opens")
    assert strict.to_dict()["grounding"]["version"]
