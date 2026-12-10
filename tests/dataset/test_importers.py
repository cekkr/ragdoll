from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragdoll.config import ImportConfig, PlanningConfig, RetrievalConfig
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset.importers import IMPORTERS, ImportFailed, import_records
from ragdoll.dataset.validate import validate_records
from ragdoll.finetune.traces import repair_rounds, replay_record

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "musique-sample.jsonl"


def musique(**kwargs):
    return import_records(ImportConfig(format="musique", path=SAMPLE, **kwargs))


def test_registry_matches_config_formats():
    from ragdoll.config import IMPORT_FORMATS

    assert set(IMPORTERS) == set(IMPORT_FORMATS)


def test_musique_conversion():
    records, stats = musique()
    assert stats["outcomes"] == {"converted": 2, "converted_unanswerable": 1}
    assert stats["licence"] == "CC-BY-4.0" and stats["licence_verified"]
    first = records[0]
    assert first.task_type == "query_trace" and first.trace.pattern == "decomposed"
    assert first.context.items == ()
    texts = [q["text"] for r in first.trace.rounds for q in r.queries]
    assert texts == ["Who designed the Halvor Bridge?", "Where was Mirela Dovan born?"]
    assert [r.expect for r in first.trace.rounds] == [("c00",), ("c02",), ()]
    assert first.citations == ("c00", "c02") and first.answer_keys == ("Carvo",)
    hops = records[1].trace.rounds[0].queries[0]["text"]
    assert hops == "Orrin Lake drains into"
    assert not records[2].answerable and records[2].answer == NOT_IN_CONTEXT
    report = validate_records(records, allowed_licences=["CC-BY-4.0"])
    assert report.ok, report.to_dict()["issues"]


def test_counterfactual_replaces_names_everywhere():
    records, _ = musique(counterfactual=True)
    first = records[0]
    subs = first.provenance.params["substitutions"]
    assert set(subs) >= {"Mirela Dovan", "Carvo"}
    graph_text = " ".join(c.text for c in first.trace.graph.chunks)
    assert "Mirela Dovan" not in graph_text and subs["Mirela Dovan"] in graph_text
    assert first.answer_keys == (subs["Carvo"],)
    assert first.provenance.lineage[0]["op"] == "counterfactual"
    assert first.id.endswith(".cf") and first.group == musique()[0][0].group


def test_licence_must_match_or_be_given(tmp_path):
    with pytest.raises(ImportFailed, match="differs from the verified"):
        musique(licence="MIT")
    with pytest.raises(ImportFailed, match="not found"):
        import_records(ImportConfig(format="musique", path=tmp_path / "missing.jsonl"))


def test_malformed_input_names_the_line(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x"}) + "\n")
    with pytest.raises(ImportFailed, match="bad.jsonl:1"):
        import_records(ImportConfig(format="musique", path=bad))


def test_replay_finds_redundant_rounds_and_repair_fixes_them():
    records, _ = musique()
    settings = RetrievalConfig(), PlanningConfig()
    assert replay_record(records[0], *settings).ok
    assert repair_rounds(records[0], *settings) is None  # nothing to repair
    for record in records[1:]:
        replay = replay_record(record, *settings)
        assert not replay.ok and "the planner ran" in replay.problems[0]
        fixed = repair_rounds(record, *settings)
        assert fixed is not None and len(fixed) < len(record.trace.rounds)
        trace = record.trace.__class__(record.trace.pattern, record.trace.graph, fixed)
        repaired = record.__class__(**{**record.__dict__, "trace": trace})
        assert replay_record(repaired, *settings).ok
