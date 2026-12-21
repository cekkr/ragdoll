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


def test_gate_fails_on_drops_beyond_the_tolerance():
    base = metrics(answer=0.5, errors=0.2)
    assert compare.gate(base, metrics(answer=0.49, errors=0.21)) == []  # within 0.02
    failures = compare.gate(base, metrics(answer=0.4, errors=0.3))
    assert [f.split(":")[0] for f in failures] == [
        "planned answer_correct",
        "planned query_errors",  # lower is better: a rise is a drop
    ]
    assert compare.gate(base, metrics(answer=0.4), tolerance=0.2) == []
    assert compare.gate(base, metrics(answer=0.4), metrics=("query_errors",)) == []
    # Groups are not gated: "known" falls from 1.0 to 0.0 without failing.
    small = metrics()
    small["metrics"]["planned"]["known"]["answer_correct"] = 0.0
    assert compare.gate(base, small) == []


def test_gate_fails_when_the_candidate_lacks_a_mode_or_metric():
    partial = metrics()
    del partial["metrics"]["with_context"]
    del partial["metrics"]["planned"]["all"]["query_errors"]
    assert compare.gate(metrics(), partial) == [
        "planned query_errors: missing in the candidate",
        "with_context: missing in the candidate",
    ]


def test_gate_cli_exit_codes(tmp_path, capsys):
    for name, data in (("a", metrics()), ("b", metrics(answer=0.3)), ("c", metrics(answer=0.6))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(data))
    a, b, c = (str(tmp_path / n) for n in "abc")
    assert compare.main([a, b]) == 0  # no gate: a report only
    assert compare.main([a, b, "--gate"]) == 1
    assert "gate FAILED" in capsys.readouterr().out
    assert compare.main([a, c, "--gate"]) == 0
    assert "gate passed" in capsys.readouterr().out
    assert compare.main([a, b, "--gate", "--tolerance", "0.3"]) == 0
    assert compare.main([a, b, "--gate", "--gate-metric", "query_errors"]) == 0
    assert compare.main([a, b, "--gate", "--tolerance", "-1"]) == 2


def test_code_gate_requires_functional_coverage_when_measured():
    from ragdoll.finetune.compare import gate

    def metrics(values):
        return {
            "dataset": {"dataset_version": "v", "split": "test"},
            "metrics": {"planned": {"all": values}},
        }

    baseline = metrics({"code_entry_point": 0.9, "code_correct": 0.5})
    candidate = metrics({"code_entry_point": 0.7, "answer_correct": 1})
    failures = gate(baseline, candidate)
    assert len(failures) == 2
    assert "code_entry_point" in failures[0] and "code_correct" in failures[1]
    assert gate(metrics({"code_correct": None}), candidate) == []
