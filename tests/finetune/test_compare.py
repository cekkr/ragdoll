from __future__ import annotations

import json

import pytest

from ragdoll.finetune import compare


def metrics(version="v1", answer=0.5, errors=0.2):
    return {
        "dataset": {"dataset_version": version, "split": "test"},
        "metrics": {
            "planned": {
                "all": {"n": 10, "answer_correct": answer, "query_errors": errors},
                "known": {"n": 2, "answer_correct": 1.0},
            },
            "with_context": {"all": {"n": 10, "answer_correct": 0.9}},
        },
    }


def test_rows_and_verdicts():
    rows = compare.compare(metrics(), metrics(answer=0.7, errors=0.1))
    by_key = {(r["mode"], r["group"], r["metric"]): r for r in rows}
    assert by_key[("planned", "all", "answer_correct")]["verdict"] == "better"
    assert by_key[("planned", "all", "answer_correct")]["delta"] == pytest.approx(0.2)
    assert by_key[("planned", "all", "query_errors")]["verdict"] == "better"
    assert by_key[("planned", "known", "answer_correct")]["verdict"] == ""
    assert by_key[("with_context", "all", "answer_correct")]["n"] == 10
    worse = compare.compare(metrics(), metrics(errors=0.5))
    assert {r["verdict"] for r in worse if r["metric"] == "query_errors"} == {"worse"}


def test_different_datasets_are_refused(tmp_path, capsys):
    with pytest.raises(compare.CompareError):
        compare.compare(metrics(), metrics(version="v2"))
    for name, data in (("a", metrics()), ("b", metrics(version="v2"))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(data))
    assert compare.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 2
    out = tmp_path / "rows.json"
    assert (
        compare.main(
            [str(tmp_path / "a"), str(tmp_path / "a" / "metrics.json"), "--json", str(out)]
        )
        == 0
    )
    assert "answer_correct" in capsys.readouterr().out and json.loads(out.read_text())
