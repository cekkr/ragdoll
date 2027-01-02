"""Inference review through the production service, with a scripted local model."""

from __future__ import annotations

import json

import pytest

from ragdoll.backends.gguf import Completion
from ragdoll.config import run_config_from_dict
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset.lessons import build_lessons
from ragdoll.engine.lesson_review import recall
from ragdoll.engine.query import QueryBudget
from ragdoll.engine.service import open_service
from ragdoll.knowledge import save_kg

QUESTION = "How do I recover the amber import after a timeout?"
DRAFT = "Start the whole batch again."
FIX = "lesson-retry.correction.fix"
REVISED = (
    f"Restarting duplicates rows [lesson-retry.correction.mistake]. Resume the import [{FIX}]."
)


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "input.jsonl"
    row = {
        "id": "retry",
        "split": "train",
        "reviewed": True,
        "topic": "amber batch",
        "trigger": "Amber import failed after a timeout.",
        "source": "Review",
        "licence": "MIT",
        "mistake": "Restarting duplicates rows.",
        "fix": "Resume the import.",
    }
    path.write_text(json.dumps(row))
    graph, _ = build_lessons(path, guided=True)
    save_kg(graph, tmp_path / "kg.json")
    return run_config_from_dict(
        {
            "name": "review",
            "kind": "engine",
            "engine": {"lesson_graphs": [str(tmp_path / "kg.json")]},
            "retrieval": {"top_k": 1, "hops": 0},
        }
    )


def scripted(calls, revision):
    def chat(messages):
        calls.append(messages)
        text = revision if len(calls) > 1 else DRAFT
        return Completion(text, None, text, "", 10, 5, "stop")

    return chat


@pytest.mark.parametrize(
    ("review", "outcome"),
    [
        (REVISED, "revised"),
        ("KEEP", "kept"),
        (NOT_IN_CONTEXT, "refused"),
        ("Guess again.", "invalid_revision"),
        (REVISED + " [invented]", "invalid_revision"),
    ],
)
def test_review(config, review, outcome, tmp_path):
    calls = []
    with open_service(config, run_dir=tmp_path, chat=scripted(calls, review)) as service:
        response = service.answer(QUESTION)
    assert len(calls) == 2
    assert "Resume the import." in calls[0][-1]["content"]
    assert DRAFT in calls[1][-1]["content"]
    assert FIX in calls[1][-1]["content"]
    assert response.answer.text == {"revised": REVISED, "kept": DRAFT}.get(outcome, NOT_IN_CONTEXT)
    assert response.payload()["lesson_review"]["outcome"] == outcome
    assert response.answer.retrieval.trace[-1]["query"]["op"] == "get"
    assert json.loads((tmp_path / "requests.jsonl").read_text())["lesson_review"]["fix"] == FIX


def test_weak_match_and_budget(config):
    calls = []
    with open_service(config, chat=scripted(calls, "KEEP")) as service:
        assert service.answer("What color is amber?").answer.lesson_review is None
        assert len(calls) == 1
        engine = service.engine
        retrieval = engine.retrieve(QUESTION)
        assert recall(retrieval, engine.retriever, QueryBudget(max_queries=0))[1] is None
        assert engine.answer(QUESTION, prompt_budget=10).lesson_review["outcome"] == "over_budget"
        assert len(calls) == 2


@pytest.mark.cheetah
def test_repeated_failure_on_cheetah(config, cheetah_server):
    from dataclasses import replace

    cfg = replace(
        config,
        engine=replace(
            config.engine,
            store="cheetah",
            cheetah_host=cheetah_server.host,
            cheetah_port=cheetah_server.port,
            cheetah_database="t-lessons-review",
        ),
    )
    for question in (QUESTION, "Timeout during amber import. Should I restart?"):
        calls = []
        with open_service(cfg, chat=scripted(calls, REVISED)) as service:
            answer = service.answer(question).answer
            assert answer.text == REVISED and not answer.invalid_citations
            assert FIX in calls[0][-1]["content"]


def test_tied_triggers_do_not_choose_a_fix_by_id(config, tmp_path):
    from dataclasses import replace

    path = tmp_path / "input.jsonl"
    row = json.loads(path.read_text())
    path.write_text(json.dumps(row | {"id": "second", "fix": "Stop the import."}))
    extra, _ = build_lessons(path, guided=True)
    save_kg(extra, tmp_path / "other.json")
    cfg = replace(
        config,
        engine=replace(
            config.engine, lesson_graphs=(*config.engine.lesson_graphs, tmp_path / "other.json")
        ),
    )
    calls = []
    with open_service(cfg, chat=scripted(calls, "KEEP")) as service:
        assert service.answer(QUESTION).answer.lesson_review is None
        assert len(calls) == 1
