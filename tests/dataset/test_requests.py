from __future__ import annotations

import json

import pytest

from ragdoll.backends.gguf import Completion
from ragdoll.dataset import requests
from ragdoll.engine.service import REQUESTS_FILE, open_service


def scripted_chat(messages):
    """Answers by the question: a refusal, an uncited answer, a bad citation, a cut-off."""
    prompt = messages[-1]["content"]
    question = prompt.rsplit("Question:", 1)[-1]
    if "explode" in question:
        raise RuntimeError("model crashed")
    if "flow" in question:
        text, finish = "The context does not contain the answer.", "stop"
    elif "inlet" in question:
        text, finish = "It is high.", "stop"
    elif "sensor" in question:
        text, finish = "See [f-not-there].", "stop"
    elif "relief" in question:
        text, finish = "The relief valve of Pump P2 is", "length"
    else:
        text, finish = "See [f-p2-location].", "stop"
    return Completion(text, None, text, prompt, len(prompt) // 4, 5, finish)


@pytest.fixture
def log(toy_engine_config, tmp_path):
    with open_service(toy_engine_config, run_dir=tmp_path, chat=scripted_chat) as service:
        for question in (
            "Where is Pump P2?",
            "What is the rated flow of Pump P2?",
            "what is the rated  flow of pump p2?",  # the same question again
            "What is the maximum inlet pressure of Pump P2?",
            "Which sensor watches Pump P2?",
            "What is the relief valve of Pump P2?",
        ):
            service.answer(question)
        with pytest.raises(RuntimeError):
            service.answer("Will Pump P2 explode?")
    return tmp_path


def test_worklist_lists_what_went_wrong(log):
    items, summary = requests.worklist([log])
    by_question = {i["question"]: i for i in items}
    assert summary == {
        "requests": 7,
        "listed": 5,
        "by_reason": {
            "error": 1,
            "refused": 2,
            "invalid_citations": 1,
            "no_citations": 2,  # the cut-off answer too
            "truncated": 1,
        },
    }
    assert "Where is Pump P2?" not in by_question
    refused = by_question["What is the rated flow of Pump P2?"]
    assert refused["reasons"] == ["refused"] and refused["asked"] == 2
    assert refused["context_items"] and refused["log"].endswith(REQUESTS_FILE)
    assert by_question["What is the maximum inlet pressure of Pump P2?"]["reasons"] == [
        "no_citations"
    ]
    assert by_question["Which sensor watches Pump P2?"]["invalid_citations"] == ["f-not-there"]
    # A cut-off answer cites nothing either.
    assert by_question["What is the relief valve of Pump P2?"]["reasons"] == [
        "no_citations",
        "truncated",
    ]
    assert by_question["Will Pump P2 explode?"]["error"] == "RuntimeError: model crashed"


def test_reasons_filter_and_planning_errors(log):
    items, _ = requests.worklist([log / REQUESTS_FILE], wanted=("refused",))
    assert [i["question"] for i in items] == ["What is the rated flow of Pump P2?"]
    entry = {
        "question": "q",
        "answer": "See [a].",
        "citations": ["a"],
        "retrieval": {"rounds": [{"errors": []}, {"errors": ['{"op": "about"}: already run']}]},
    }
    assert requests.reasons(entry) == ["planning_errors"]
    assert requests.planning_errors(entry) == ['{"op": "about"}: already run']


def test_cli(log, tmp_path, capsys):
    out = tmp_path / "worklist.jsonl"
    assert requests.main([str(log), "--out", str(out), "--limit", "2"]) == 0
    assert len(out.read_text().splitlines()) == 2
    assert json.loads(capsys.readouterr().err)["listed"] == 5
    assert requests.main([str(log), "--reason", "error"]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    assert json.loads(line)["reasons"] == ["error"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n")
    assert requests.main([str(bad)]) == 2
    assert "bad.jsonl:1: invalid JSON" in capsys.readouterr().err
