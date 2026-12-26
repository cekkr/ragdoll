from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import run_config_from_dict
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset import build
from ragdoll.finetune import evaluate, transcript
from ragdoll.finetune.train import Example
from ragdoll.records import read_records, split_path


@pytest.fixture
def worlds(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    dataset = {
        "allowed_licences": ["Apache-2.0"],
        "validation_fraction": 0.4,
        "test_fraction": 0.3,
        "worlds": {"count": 12, "patterns": ["chain"]},
    }
    run_dir, ok = build.build(
        run_config_from_dict({"name": "worlds", "kind": "dataset", "seed": 11, "dataset": dataset})
    )
    assert ok
    return run_dir


def settings(split, **more):
    return run_config_from_dict(
        {
            "name": "t",
            "kind": "eval",
            "eval": {"dataset_run": "worlds", "split": split, "modes": ["planned"], "limit": 1},
            "planning": {"max_rounds": 5, "guided": True},
            "retrieval": {"token_budget": 4096},
            **more,
        }
    )


def guided_chat(record, answer):
    """Follows the record's trace, giving a reason before each group of queries."""
    replies = []
    for number, step in enumerate(record.trace.rounds, 1):
        plan = json.loads(step.text())
        if plan["action"] == "query":
            plan = {"action": "query", "note": f"Reason {number}.", "queries": plan["queries"]}
        replies.append(json.dumps(plan))
    queue = iter([*replies, answer])

    def chat(messages):
        text = next(queue)
        return Completion(text, None, text, messages[-1]["content"], 1, 1, "stop")

    return chat


def test_evaluation_shows_reasoning_queries_answer_and_scores(worlds, capsys):
    record = read_records(split_path(worlds, "validation"))[0]
    run_dir = evaluate.run(settings("validation"), chat=guided_chat(record, record.answer))
    text = (run_dir / evaluate.TRANSCRIPT_FILE).read_text()
    order = [
        f"**Question:** {record.question}",
        "**Context before planning:**",
        "**Reasoning:** Reason 1.",
        '"op": "about"',
        "Added to the context:",
        "**Model answer:**",
        "**Reference answer:**",
        "Checks: `answer_correct` yes",
    ]
    places = [text.index(part) for part in order]
    assert places == sorted(places)

    (line,) = (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    rounds = json.loads(line)["rounds"]
    assert rounds[0]["plan"]["note"] == "Reason 1."
    assert rounds[0]["queries"][0]["ids"] and rounds[0]["errors"] == []
    assert f"[planned] {record.id}: ok, {len(rounds)} rounds," in capsys.readouterr().out


def test_strict_grounding_keeps_the_models_own_answer_visible(worlds):
    record = read_records(split_path(worlds, "validation"))[0]
    config = settings("validation", grounding={"strict": True})
    run_dir = evaluate.run(config, chat=guided_chat(record, "It is Atlantis."))
    text = (run_dir / evaluate.TRANSCRIPT_FILE).read_text()
    assert NOT_IN_CONTEXT in text and "It is Atlantis." in text
    assert "Strict grounding replaced" in text and "**Wrong" in text


def test_test_split_gets_no_transcript(worlds):
    record = read_records(split_path(worlds, "test"))[0]
    run_dir = evaluate.run(settings("test"), chat=guided_chat(record, record.answer))
    assert (run_dir / evaluate.PREDICTIONS_FILE).is_file()
    assert not (run_dir / evaluate.TRANSCRIPT_FILE).exists()


def test_transcript_is_readable_before_the_run_ends(tmp_path, worlds):
    record = read_records(split_path(worlds, "validation"))[0]
    path = tmp_path / "live.md"
    with transcript.Transcript(path, "Live", max_rounds=5) as out:
        evaluate.evaluate_records(
            [record],
            ["with_context"],
            lambda messages: Completion("No idea.", "Let me think.", "", "", 1, 1, "stop"),
            on_transcript=out.add,
        )
        text = path.read_text()
    assert "Let me think." in text and "No idea." in text and "**Wrong.**" in text


def test_planning_examples_show_their_note_and_decisions_put_wrong_answers_first(tmp_path):
    reply = (
        '{"action": "query", "note": "Find the city.", "queries": [{"op": "get", "ids": ["a"]}]}'
    )
    words = {1: "PROMPT", 2: reply, 3: "<end>", 4: "other"}
    tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens=False: "".join(words[i] for i in ids)
    )
    example = Example([1], [2, 3], "rec:with:colons:4", "plan")
    log = transcript.ExampleLog(tmp_path, tokenizer, 10)
    log.training(10, [transcript.Seen(example, 0.5, [2, 4])])
    text = transcript.transcript_path(tmp_path, "learning", 10).read_text()
    assert "**Reasoning:** Find the city." in text
    assert 'expected "<end>", predicted "other"' in text

    log.decisions(
        10,
        [
            transcript.Decision(example, "fine", "fine", True, {}),
            transcript.Decision(example, "bad", "good", False, {}),
        ],
    )
    text = transcript.transcript_path(tmp_path, "decisions", 10).read_text()
    assert "1 of 2 are wrong" in text and text.index("bad") < text.index("fine")
    rows = [json.loads(line) for line in (tmp_path / transcript.EXAMPLES_FILE).open()]
    assert rows[0]["record"] == "rec:with:colons" and rows[0]["sft_step"] == 4
    assert [row["phase"] for row in rows] == ["train", "decision", "decision"]
