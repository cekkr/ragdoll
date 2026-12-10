from __future__ import annotations

import json

from ragdoll import paths
from ragdoll.config import run_config_from_dict
from ragdoll.dataset import build, worklist


def test_worklist_reasons(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    config = run_config_from_dict(
        {
            "name": "w",
            "kind": "dataset",
            "seed": 2,
            "dataset": {"allowed_licences": ["Apache-2.0"], "worlds": {"count": 2, "questions": 1}},
        }
    )
    run_dir, _ = build.build(config)
    items = list(worklist.worklist(run_dir))
    assert items and all(i["reasons"] == [{"reason": "template_text"}] for i in items)
    target = items[0]["record"]
    replay = {"failures": [{"record": target, "problems": ["round 1: x"]}]}
    predictions = [
        {
            "record_id": target,
            "mode": "with_context",
            "answer": "no",
            "score": {"answer_correct": False},
        }
    ]
    first = next(worklist.worklist(run_dir, replay=replay, predictions=predictions))
    assert [r["reason"] for r in first["reasons"]] == ["replay", "eval_failure", "template_text"]
    for item in items:
        expected = (
            ["edit", "drop"] if item["split"] == "test" else ["edit", "variant", "drop", "add"]
        )
        assert item["allowed_ops"] == expected

    assert worklist.main([str(run_dir), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["record"] == target
