from __future__ import annotations

import json

import pytest

from ragdoll.finetune import confidence


def prediction(mode, low, mean, *, correct=None, refused=False, refusal_correct=True):
    return {
        "mode": mode,
        "min_logprob": low,
        "mean_logprob": mean,
        "score": {
            "answer_correct": correct,
            "refused": refused,
            "refusal_correct": refusal_correct,
        },
    }


def test_outcome():
    assert confidence.outcome(prediction("m", 0, 0, correct=True)) is True
    assert confidence.outcome(prediction("m", 0, 0, correct=False)) is False
    assert confidence.outcome(prediction("m", 0, 0, refused=True, refusal_correct=False)) is False
    assert confidence.outcome(prediction("m", 0, 0, refused=True)) is True  # right refusal
    assert confidence.outcome({"score": {}}) is None


def test_auroc():
    assert confidence.auroc([3, 4], [1, 2]) == 1.0
    assert confidence.auroc([1, 2], [3, 4]) == 0.0
    assert confidence.auroc([1, 1], [1]) == 0.5
    assert confidence.auroc([1, 3], [2]) == 0.5
    assert confidence.auroc([1], []) is None


def test_threshold_rows():
    pairs = [(-0.01, True), (-0.3, True), (-0.6, False), (-2.0, False)]
    (row,) = confidence.threshold_rows(pairs, [-0.5])
    assert row == {"threshold": -0.5, "flagged": 0.5, "precision": 1.0, "recall": 1.0}
    (row,) = confidence.threshold_rows(pairs, [-0.1])
    assert row == {"threshold": -0.1, "flagged": 0.75, "precision": 0.6667, "recall": 1.0}
    (row,) = confidence.threshold_rows(pairs, [-5])
    assert row["flagged"] == 0.0 and row["precision"] is None


def test_analyze_and_cli(tmp_path, capsys):
    predictions = [
        prediction("with_context", -0.01, -0.001, correct=True),
        prediction("with_context", -0.2, -0.02, correct=True),
        prediction("with_context", -1.5, -0.3, correct=False),
        prediction("with_context", -0.8, -0.1, refused=True, refusal_correct=False),
        prediction("with_context", None, None, correct=True),  # older run: left out
        prediction("planned", -0.1, -0.01, correct=True),
    ]
    report = confidence.analyze(predictions)
    cell = report["with_context"]["all"]
    assert (cell["n"], cell["wrong"]) == (4, 2)
    assert cell["min_logprob"]["auroc"] == 1.0
    assert report["with_context"]["refusals"]["n"] == 1
    assert report["with_context"]["answers"]["n"] == 3
    assert report["planned"]["all"]["min_logprob"]["auroc"] is None  # nothing wrong
    run = tmp_path / "run"
    run.mkdir()
    (run / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in predictions))
    out = tmp_path / "report.json"
    assert confidence.main([str(run), "--json", str(out), "--threshold", "-0.5"]) == 0
    assert "with_context / all: n 4, wrong 2" in capsys.readouterr().out
    saved = json.loads(out.read_text())
    assert [r["threshold"] for r in saved["with_context"]["all"]["min_logprob"]["thresholds"]] == [
        -0.5
    ]


def test_cli_refuses_runs_without_logprobs(tmp_path, capsys):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(prediction("m", None, None, correct=True)) + "\n")
    assert confidence.main([str(path)]) == 2
    assert "log-probabilities" in capsys.readouterr().err
    assert confidence.main([str(tmp_path / "missing")]) == 2


def test_read_predictions_names_the_bad_line(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text("{}\nnot json\n")
    with pytest.raises(confidence.ConfidenceError, match=":2:"):
        confidence.read_predictions(path)
