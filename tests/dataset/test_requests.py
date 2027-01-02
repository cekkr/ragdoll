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
    return Completion(text, None, text, prompt, len(prompt) // 4, 5, finish, -0.02, -0.5)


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
    # The answer's token log-probabilities travel with the entry, for the reviewer.
    assert (refused["mean_logprob"], refused["min_logprob"]) == (-0.02, -0.5)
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


def test_drafts_must_be_reviewed_before_they_apply(log, toy_engine_config, tmp_path, capsys):
    from ragdoll.dataset.curate import PatchError, apply_patches, read_patches
    from ragdoll.engine.ingest import build_engine_kg
    from ragdoll.knowledge import save_kg
    from ragdoll.paths import REPO_ROOT
    from ragdoll.records import Record

    kg = build_engine_kg(toy_engine_config.engine, root=REPO_ROOT)
    kg_path = tmp_path / "kg.json"
    save_kg(kg, kg_path)
    drafts = tmp_path / "drafts.jsonl"
    args = [str(log), "--drafts", str(drafts), "--kg", str(kg_path), "--author", "human:test"]
    assert requests.main(args) == 0
    assert json.loads(capsys.readouterr().err)["drafts"] == 4  # the failed request has no context
    lines = [json.loads(line) for line in drafts.read_text().splitlines()]
    refused = next(d for d in lines if d["review"]["reasons"] == ["refused"])
    assert refused["record"]["answer"] == ""  # the refusal is not kept as an answer
    assert refused["review"]["model_answer"].startswith("The context does not contain")
    bad = next(d for d in lines if d["review"]["invalid_citations"])
    assert bad["record"]["citations"] == []  # f-not-there is not in the context
    # Unreviewed drafts never reach curation.
    with pytest.raises(PatchError, match="review"):
        read_patches(drafts)
    # A reviewer fixes one and removes the review object.
    fixed = dict(refused)
    del fixed["review"]
    context = refused["record"]["context"]["items"]
    flow = next(i for i in context if i == "f-p2-flow")
    fact = kg.node(flow)
    fixed["record"] = {
        **refused["record"],
        "answer": f"The rated flow of Pump P2 is {fact.value} [{flow}].",
        "citations": [flow],
        "answer_keys": [fact.value],
    }
    reviewed = tmp_path / "reviewed.jsonl"
    reviewed.write_text(json.dumps(fixed) + "\n")
    records, statuses = apply_patches([], read_patches(reviewed))
    assert [s["status"] for s in statuses] == ["applied"]
    (record,) = records
    assert isinstance(record, Record) and record.split == "train"
    assert record.provenance.generator == "ragdoll.dataset.requests"
    assert record.provenance.lineage[0]["author"] == "human:test"
    # Drafts need a graph and an author.
    with pytest.raises(SystemExit):
        requests.main([str(log), "--drafts", str(drafts)])


def test_redacted_learning_requests_are_never_candidates(tmp_path):
    log = tmp_path / REQUESTS_FILE
    log.write_text('{"redacted": true, "evidence": true}\n{"redacted":true,"error":"ValueError"}\n')
    assert requests.worklist([log])[0] == []


def test_private_lesson_draft_needs_review(tmp_path):
    from ragdoll import paths
    from ragdoll.dataset.importers import ImportFailed
    from ragdoll.dataset.lessons import build_lessons

    log = tmp_path / "requests.jsonl"
    log.write_text(
        '{"redacted": true}\n'
        + json.dumps(
            {
                "question": "How do I check if x is None?",
                "answer": "```python\nif x is None: pass\n```",
                "request_id": "r7",
                "pitfalls": {"found": [[{"pitfall": "pit-none-equality"}]], "revisions": 1},
            }
        )
    )
    out = tmp_path / "draft.jsonl"
    kg = paths.REPO_ROOT / "examples/pitfalls/python-pitfalls.json"
    assert requests.main([str(log), "--lesson-drafts", str(out), "--kg", str(kg)]) == 0
    draft = json.loads(out.read_text())
    assert not draft["reviewed"] and not draft["licence"]
    assert "is None" in draft["fix"] and "if x is None" in draft["python"]
    with pytest.raises(ImportFailed, match="reviewed"):
        build_lessons(out, guided=True)
    out.write_text(json.dumps(draft | {"reviewed": True, "licence": "Apache-2.0"}))
    graph, records = build_lessons(out, guided=True)
    assert len(records) == 6 and graph.sources[0].title == "request r7 / pit-none-equality"
