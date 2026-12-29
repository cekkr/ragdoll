from __future__ import annotations

import json

import pytest

from ragdoll import knowledge, paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import run_config_from_dict
from ragdoll.context import ContextBundle
from ragdoll.dataset import build
from ragdoll.finetune import evaluate, judge
from ragdoll.records import read_records, split_path

TOY_DATASET = paths.REPO_ROOT / "configs" / "toy-dataset.toml"


@pytest.fixture
def eval_dir(monkeypatch, tmp_path):
    """An evaluation run whose with-context answers are the references (closed book: refusals)."""
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    dataset_dir, ok = build.build(build.load_run_config(TOY_DATASET))
    assert ok
    answers = {
        r.prompt_messages()[1]["content"]: r.answer
        for r in read_records(split_path(dataset_dir, "test"))
    }

    def chat(messages):
        text = answers.get(messages[1]["content"], "I do not know.")
        return Completion(text, None, text, messages[1]["content"], 10, 5, "stop")

    config = run_config_from_dict(
        {"name": "toy-eval", "kind": "eval", "eval": {"dataset_run": "toy-dataset"}}
    )
    return evaluate.run(config, chat=chat)


def scripted_judge(messages):
    """Correct when the graded answer repeats the reference; garbage for one question."""
    prompt = messages[1]["content"]
    reference = prompt.split("Reference answer: ", 1)[1].split("\n\nAnswer to grade: ", 1)[0]
    answer = prompt.rsplit("Answer to grade: ", 1)[1]
    if "maximum inlet pressure" in prompt:
        text = "I think it is fine."
    else:
        faithful = "true" if prompt.startswith("Context:") else "null"
        correct = "true" if answer == reference else "false"
        text = f'Verdict: {{"correct": {correct}, "faithful": {faithful}, "reason": "checked"}}'
    return Completion(text, None, text, prompt, 50, 10, "stop")


def judge_config(**section):
    return run_config_from_dict({"name": "toy-judge", "kind": "eval", "judge": section})


def test_judge_run(eval_dir):
    run_dir = judge.run(judge_config(eval_run="toy-eval"), chat=scripted_judge)
    lines = [json.loads(x) for x in (run_dir / judge.JUDGMENTS_FILE).read_text().splitlines()]
    predictions = (eval_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
    assert len(lines) == len(predictions)
    summary = json.loads((run_dir / judge.JUDGE_METRICS_FILE).read_text())
    assert summary["prompt_version"] == judge.JUDGE_PROMPT_VERSION
    with_context = summary["metrics"]["with_context"]["all"]
    unparsed = with_context["unparsed"]
    assert unparsed >= 1 and with_context["judge_correct"] == 1.0
    assert with_context["judge_faithful"] == 1.0 and with_context["agreement"] == 1.0
    closed = summary["metrics"]["closed_book"]["all"]
    assert closed["judge_faithful"] is None  # no context, nothing to be faithful to
    # Closed-book refusals of unanswerable records: the key score and the judge differ.
    assert closed["agreement"] is not None
    assert all(r["mode"] in ("closed_book", "with_context") for r in summary["review"])
    bad = next(x for x in lines if x["correct"] is None)
    assert bad["error"] == "no JSON object in the reply" and not bad["disagrees"]


def test_modes_limit_and_errors(eval_dir, tmp_path, capsys):
    run_dir = judge.run(
        judge_config(eval_dir=str(eval_dir), modes=["with_context"], limit=2, review_sample=0),
        chat=scripted_judge,
    )
    lines = (run_dir / judge.JUDGMENTS_FILE).read_text().splitlines()
    assert len(lines) == 2
    assert json.loads((run_dir / judge.JUDGE_METRICS_FILE).read_text())["review"] == []
    with pytest.raises(judge.JudgeError, match="no evaluation run"):
        judge.run(judge_config(eval_run="nope"), chat=scripted_judge)
    with pytest.raises(judge.JudgeError, match="no predictions"):
        judge.run(judge_config(eval_dir=str(eval_dir), modes=["planned"]), chat=scripted_judge)
    config = tmp_path / "judge.toml"
    config.write_text('name = "j"\nkind = "eval"\n[judge]\neval_run = "nope"\n')
    assert judge.main([str(config)]) == 2
    assert "no evaluation run" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ("no object", "no JSON object"),
        ('{"correct": "yes"}', "true or false"),
        ('{"correct": true, "faithful": 1}', "faithful"),
        ('{"correct": true, "score": 3}', "only correct"),
        ('{"correct": true,}', "invalid JSON"),
    ],
)
def test_parse_verdict_errors(reply, error):
    with pytest.raises(judge.JudgeError, match=error):
        judge.parse_verdict(reply, has_context=True)


def test_parse_verdict_and_prompt():
    reply = '```json\n{"correct": false, "faithful": true, "reason": " wrong year "}\n```'
    assert judge.parse_verdict(reply, has_context=True) == {
        "correct": False,
        "faithful": True,
        "reason": "wrong year",
    }
    assert judge.parse_verdict(reply, has_context=False)["faithful"] is None
    messages = judge.judge_messages("Q?", "Ref [f1].", "  ", None)
    assert messages[0]["content"] == judge.JUDGE_SYSTEM_PROMPT
    assert messages[1]["content"] == (
        "Question: Q?\n\nReference answer: Ref.\n\nAnswer to grade: (empty)"
    )


def test_citations_are_shown_only_next_to_a_context():
    answer = "Use `a[0]` as said [f2][f3]; then stop [f2]."
    assert judge.without_citations(answer) == "Use `a[0]` as said; then stop."
    hidden = judge.judge_messages("Q?", "Ref [f1].", answer, None)[1]["content"]
    assert "[f" not in hidden
    kg = knowledge.load_kg(paths.REPO_ROOT / "examples" / "toy-kg.json")
    context = ContextBundle.from_graph(kg, [kg.facts[0].id])
    shown = judge.judge_messages("Q?", "Ref [f1].", answer, context)[1]["content"]
    assert "Reference answer: Ref [f1]." in shown and answer in shown


def test_planned_context_is_rebuilt_from_the_trace_graph(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    dataset = run_config_from_dict(
        {
            "name": "worlds",
            "kind": "dataset",
            "seed": 1,
            "dataset": {"allowed_licences": ["Apache-2.0"], "worlds": {"count": 2}},
        }
    )
    dataset_dir, ok = build.build(dataset)
    assert ok
    records = [
        r
        for split in ("train", "validation", "test")
        for r in read_records(split_path(dataset_dir, split))
    ]
    record = next(r for r in records if r.trace is not None and r.trace.rounds)
    items = list(record.gold_context().items)
    context = judge.shown_context(record, {"mode": "planned", "context_items": items})
    assert context is not None and list(context.items) == items
    missing = {"mode": "planned", "context_items": ["not-in-graph"]}
    assert judge.shown_context(record, missing) is None
    assert judge.shown_context(record, {"mode": "retrieved"}) is None
