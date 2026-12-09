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
