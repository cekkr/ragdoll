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


def prediction(record, answer=None, refusal=None, mode="planned"):
    score = {"answer_correct": answer, "refusal_correct": refusal}
    return {"mode": mode, "record_id": record, "score": score}


def test_paired_counts_gained_and_lost_questions_per_source():
    old = [
        prediction("mq.2hop__1", True, True),
        prediction("mq.2hop__2", False, True),
        prediction("wd.w1.known.01", True, True),
        prediction("sy.w1.0.absent.01", None, True),
        prediction("kq.val.1", True, True),  # only the baseline scored it
    ]
    new = [
        prediction("mq.2hop__1", False, True),
        prediction("mq.2hop__2", True, True),
        prediction("wd.w1.known.01", False, False),
        prediction("sy.w1.0.absent.01", None, False),
    ]
    rows = {(r["kind"], r["source"]): r for r in compare.paired(old, new)}
    assert next(iter(rows)) == ("answer", "all")
    total = rows["answer", "all"]
    assert (total["n"], total["baseline"], total["candidate"]) == (3, 2, 1)
    assert (total["gained"], total["lost"], total["p"]) == (1, 2, 1.0)
    assert (rows["answer", "musique"]["gained"], rows["answer", "musique"]["lost"]) == (1, 1)
    assert rows["refusal", "synth"]["lost"] == 1
    assert ("answer", "kqapro") not in rows


def test_sign_test():
    assert compare.sign_test(0, 0) == 1.0
    assert compare.sign_test(6, 11) == pytest.approx(0.3323, abs=1e-4)
    assert compare.sign_test(11, 0) == pytest.approx(2 / 2**11)


def test_notes_name_other_code_and_settings():
    def run(commit, rounds, dirty=False, **extra):
        return {
            "git": {"commit": commit, "dirty": dirty},
            "config": {"planning": {"max_rounds": rounds, **extra}},
        }

    assert compare.run_notes(run("a" * 40, 5), run("a" * 40, 5, guided=True)) == []
    matched = run("a", 5)
    matched["config"]["eval"] = {"match_trace_format": True}
    assert compare.run_notes(run("a", 5), matched) == ["eval.match_trace_format: False vs True"]
    notes = compare.run_notes(run("a" * 40, 5), run("b" * 40, 7))
    assert notes == [
        "ragdoll code may differ: aaaaaaa vs bbbbbbb",
        "planning.max_rounds: 5 vs 7",
    ]
    assert "unknown code" in compare.run_notes(run(None, 5), run(None, 5))[0]
    assert "local changes" in compare.run_notes(run("a", 5, True), run("a", 5, True))[0]


def test_cli_prints_the_paired_table(tmp_path, capsys):
    for name, right in (("a", True), ("b", False)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics()))
        (tmp_path / name / "predictions.jsonl").write_text(
            json.dumps(prediction("mq.2hop__1", right, True)) + "\n"
        )
    assert compare.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "gained" in out and "musique" in out and "note: ragdoll code may differ" in out


def test_require_pairs_checks_identity_counts_and_baseline_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    data = metrics()
    data["metrics"] = {"planned": {"all": {"n": 2, "answer_correct": 0.5}}}
    for path in (a, b):
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps(data))
    (a / "run.json").write_text(json.dumps({"model": {"gguf_path": str(model), "size_bytes": 4}}))

    def save(path, *ids):
        (path / "predictions.jsonl").write_text(
            "".join(json.dumps(prediction(i, True)) + "\n" for i in ids)
        )

    args = [str(a), str(b), "--require-pairs", "--baseline-model", str(model)]
    save(a, "a", "b")
    for ids in ((), ("a",), ("a", "a"), ("a", "c")):
        save(b, *ids)
        assert compare.main(args) == 2
    save(b, "b", "a")
    assert compare.main(args) == 0
    model.write_bytes(b"changed")
    assert compare.main(args) == 2
