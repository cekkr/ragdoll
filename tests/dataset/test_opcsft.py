from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragdoll.config import ConfigError, ImportConfig, PlanningConfig, RetrievalConfig
from ragdoll.context import extract_citations
from ragdoll.dataset.importers import ImportFailed, import_records
from ragdoll.dataset.opcsft import task_groups
from ragdoll.dataset.validate import validate_records
from ragdoll.finetune.traces import replay_record
from ragdoll.grounding import grounding_problems
from ragdoll.paths import REPO_ROOT

SAMPLE = REPO_ROOT / "tests" / "data" / "opc-sft-sample.jsonl"
CATALOGUE = REPO_ROOT / "examples" / "pitfalls" / "python-pitfalls.json"


def _import(**changes):
    settings = {"format": "opc-sft", "path": SAMPLE, "pitfalls": CATALOGUE, **changes}
    return import_records(ImportConfig(**settings))


def test_import_converts_and_reports_skips():
    records, stats = _import()
    assert stats["licence"] == "MIT" and stats["licence_verified"]
    assert stats["outcomes"] == {
        "converted": 5,
        "skipped_no_entry_point": 1,
        "skipped_no_tests": 1,
        "skipped_pitfall_pit-mutable-default": 1,
        "skipped_syntax": 1,
    }
    ids = [r.id for r in records]
    assert ids == [
        "oc.opc-sft-sample.101",
        "oc.opc-sft-sample.102",
        "oc.opc-sft-sample.107",
        "oc.opc-sft-sample.108",
        "oc.opc-sft-sample.109",
    ]
    report = validate_records(records, allowed_licences=("MIT",))
    assert [i for i in report.issues if i.severity == "error"] == []


def test_code_trace_looks_up_the_function_and_the_risked_pitfall():
    records, _ = _import()
    record = next(r for r in records if r.id.endswith(".109"))
    assert record.trace.pattern == "code"
    assert record.question.endswith("Name the function merge.")
    (query_round, answer_round) = record.trace.rounds
    assert query_round.reply == {
        "action": "query",
        "queries": [
            {"op": "about", "entity": "fn-merge"},
            {"op": "about", "entity": "pit-mutable-default"},
            {"op": "about", "entity": "pit-none-equality"},
        ],
    }
    assert answer_round.reply == {"action": "answer"}
    assert set(query_round.expect) == {
        "fn-merge.example-1",
        "fn-merge.example-2",
        "pit-mutable-default.mistake",
        "pit-mutable-default.fix",
        "pit-none-equality.mistake",
        "pit-none-equality.fix",
    }
    params = record.provenance.params
    assert params["pitfalls"] == ["pit-mutable-default", "pit-none-equality"]
    assert len(params["distractor_pitfalls"]) == 2
    assert params["tests"] == ["assert merge([1], [2]) == [1, 2]", "assert merge([3]) == [3]"]
    assert record.trace.graph.node("fn-merge.signature").value == "def merge(first, second=None)"
    assert record.trace.graph.node("fn-merge.example-1").value == "merge([1], [2]) == [1, 2]"
    # The first context lists the signature and what each pitfall applies to, no more.
    assert "fn-merge.signature" in record.context.items
    assert "pit-mutable-default.applies-to" in record.context.items
    assert "pit-mutable-default.fix" not in record.context.items
    # The answer is the code, then sentences citing the signature, examples and fix.
    assert record.answer.startswith("```python\ndef merge(first, second=None):")
    assert extract_citations(record.answer) == [
        "fn-merge.signature",
        "fn-merge.example-1",
        "fn-merge.example-2",
        "pit-mutable-default.fix",
        "pit-none-equality.fix",
    ]
    assert record.answer_keys == ("def merge(",)
    assert grounding_problems(record.answer, record.gold_context(), record.question) == []


def test_tasks_without_risk_query_only_the_function():
    records, _ = _import()
    record = next(r for r in records if r.id.endswith(".107"))
    assert record.provenance.params["pitfalls"] == []
    assert record.trace.rounds[0].reply["queries"] == [{"op": "about", "entity": "fn-count_vowels"}]
    assert record.provenance.params["visible_tests"] == 2


def test_every_code_trace_replays_through_the_planner():
    records, _ = _import()
    for record in records:
        replay = replay_record(record, RetrievalConfig(token_budget=4096), PlanningConfig())
        assert replay.problems == [], record.id


def test_groups_join_tasks_with_the_same_text_or_name():
    records, _ = _import()
    groups = {r.id.rsplit(".", 1)[1]: r.group for r in records}
    assert groups["101"] == groups["102"] == "opc-fn-is_palindrome"
    assert groups["107"] == "opc-fn-count_vowels"
    rows = [
        {"entry_point": "b", "instruction": "Task one."},
        {"entry_point": "a", "instruction": "Task  ONE"},
        {"entry_point": "b", "instruction": "Task two."},
        {"entry_point": "c", "instruction": "Task three."},
    ]
    assert task_groups(rows) == ["opc-fn-a", "opc-fn-a", "opc-fn-a", "opc-fn-c"]


def test_execute_runs_reference_solutions_against_their_tests():
    records, stats = _import(execute=True)
    assert stats["outcomes"]["skipped_tests_fail"] == 1  # mean() uses floor division
    assert not any(r.id.endswith(".108") for r in records)
    assert all(r.provenance.params["executed"] for r in records)


def test_without_a_catalogue_traces_have_no_pitfalls():
    records, stats = import_records(ImportConfig(format="opc-sft", path=SAMPLE))
    assert stats["outcomes"]["converted"] == 6  # the mutable default is not caught
    assert all(not r.provenance.params["pitfalls"] for r in records)
    assert all(e.type == "function" for r in records for e in r.trace.graph.entities)


def test_parquet_files_are_read_with_pyarrow(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [json.loads(line) for line in SAMPLE.read_text().splitlines()]
    path = tmp_path / "educational_instruct" / "train-00000-of-00001.parquet"
    path.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), path)
    records, stats = _import(path=path)
    assert stats["outcomes"]["converted"] == 5
    assert records[0].id == "oc.educational_instruct.101"
    pq.write_table(pa.Table.from_pylist([{"instruction": "x", "output": "y"}]), path)
    with pytest.raises(ImportFailed, match="only educational_instruct"):
        _import(path=path)


def test_code_import_settings_are_refused_for_other_formats():
    with pytest.raises(ConfigError, match="pitfalls, execute and visible_tests"):
        ImportConfig(format="musique", path=SAMPLE, pitfalls=CATALOGUE)
    with pytest.raises(ConfigError, match="visible_tests"):
        ImportConfig(format="opc-sft", path=SAMPLE, visible_tests=9)
