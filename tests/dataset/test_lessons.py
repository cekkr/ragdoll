from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.config import ConfigError, EngineConfig, RetrievalConfig, run_config_from_dict
from ragdoll.dataset import lessons, synth
from ragdoll.dataset.importers import ImportFailed
from ragdoll.dataset_files import load_dataset
from ragdoll.engine.ingest import build_engine_kg
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.session import open_store
from ragdoll.finetune.traces import replay_record
from ragdoll.knowledge import load_kg

ROW = {
    "id": "lines",
    "reviewed": True,
    "split": "train",
    "topic": "reading a file",
    "source": "Review 7",
    "licence": "MIT",
    "trigger": "File handles leak after exceptions.",
    "mistake": "Closing the file only on success.",
    "fix": "Use a context manager for cleanup.",
    "python": "with open(path) as stream:\n    lines = [line.strip() for line in stream]",
}


@pytest.fixture
def lesson_file(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(ROW))
    return path


@pytest.mark.parametrize("guided", [False, True])
def test_synth_and_replay(monkeypatch, tmp_path, lesson_file, guided):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    cfg = run_config_from_dict(
        {
            "name": "review",
            "kind": "teacher",
            "planning": {"guided": guided},
            "synth": {"sources": ["lessons"], "lesson_path": str(lesson_file)},
        }
    )
    directory, ok = synth.run(cfg)
    assert ok
    graph = load_kg(directory / "kg.json")
    assert len(graph.entities) == (6 if guided else 3)
    assert (
        graph.node("lesson-lines.list-comprehension.example").value
        == '"[line.strip() for line in stream]"'
    )
    records = load_dataset(directory, "train")[1]
    assert len(records) == (9 if guided else 3)
    for record in records:
        assert record.group == "lesson-lines"
        if record.trace.pattern == "chain":
            assert not set(record.citations).intersection(record.context.items)
        assert not replay_record(record, RetrievalConfig(), cfg.planning).problems
    assert not load_dataset(directory, "test")[1]
    assert len((directory / "patches.jsonl").read_text().splitlines()) == len(records)


@pytest.mark.parametrize(
    "change",
    [
        {"split": "validation"},
        {"split": "test"},
        {"reviewed": 1},
        {"python": "if :"},
        {"fix": ""},
        {"licence": " "},
        {"id": "bad id"},
        {"unexpected": True},
    ],
)
def test_reject(lesson_file, change):
    lesson_file.write_text(json.dumps(ROW | change))
    with pytest.raises(ImportFailed, match="input.jsonl:1"):
        lessons.build_lessons(lesson_file, guided=True)


def test_missing_path():
    with pytest.raises(ConfigError, match="lesson_path"):
        run_config_from_dict({"kind": "teacher", "name": "bad", "synth": {"sources": ["lessons"]}})


@pytest.mark.cheetah
def test_reconnect(lesson_file, cheetah_server, tmp_path):
    from ragdoll.knowledge import save_kg

    graph, _ = lessons.build_lessons(lesson_file, guided=True)
    path = tmp_path / "kg.json"
    save_kg(graph, path)
    cfg = EngineConfig(
        lesson_graphs=(path,),
        store="cheetah",
        cheetah_host=cheetah_server.host,
        cheetah_port=cheetah_server.port,
        cheetah_database="t-lessons",
    )
    with open_store(cfg, build_engine_kg(cfg)) as store:
        assert store.info().content_hash == graph.content_hash()
    with open_store(cfg, build_engine_kg(cfg)) as store:
        retriever = Retriever(store, RetrievalConfig(top_k=5))
        assert (
            "lesson-lines.correction.fix"
            in retriever.retrieve("reading a file cleanup").bundle.items
        )
        assert (
            "lesson-lines.list-comprehension.example"
            in retriever.retrieve("Python list comprehension").bundle.items
        )


def test_merge_and_retrieve_without_model(lesson_file, tmp_path):
    from ragdoll.knowledge import save_kg

    correction = {k: v for k, v in ROW.items() if k != "python"}
    snippet = {k: v for k, v in ROW.items() if k not in ("mistake", "fix")}
    snippet["id"] = "examples"
    graphs = []
    for row in (correction, snippet):
        lesson_file.write_text(json.dumps(row))
        graph, _ = lessons.build_lessons(lesson_file, guided=False)
        path = tmp_path / (row["id"] + ".json")
        save_kg(graph, path)
        graphs.append(path)
    cfg = EngineConfig(
        kg_path=paths.REPO_ROOT / "examples/toy-kg.json", lesson_graphs=tuple(graphs)
    )
    kg = build_engine_kg(cfg)
    assert "f-p2-location" in kg
    with open_store(cfg, kg) as store:
        hit = Retriever(store, RetrievalConfig()).retrieve("File handles leak after exceptions")
        assert "lesson-lines.correction.fix" in hit.bundle.items


def test_named_definitions_keep_separate_examples(lesson_file):
    code = '''def parse(text):
    """Split a record into fields."""
    return text.split(",")

def save(rows):
    raise RuntimeError("never execute")

save([])
'''
    lesson_file.write_text(json.dumps(ROW | {"python": code}))
    graph, records = lessons.build_lessons(lesson_file, guided=True)
    records = [r for r in records if r.trace.pattern == "chain"]
    assert len(records) == 3
    assert "Split a record into fields." in records[1].answer
    assert "def save" not in records[1].answer
    assert "def save" in records[2].answer
    assert graph.entities[1].id != graph.entities[2].id


def test_duplicate_ids_and_input_limit(lesson_file):
    lesson_file.write_text((json.dumps(ROW) + "\n") * 2)
    with pytest.raises(ImportFailed, match="duplicate lesson id"):
        lessons.build_lessons(lesson_file, guided=True)
    graph, _ = lessons.build_lessons(lesson_file, guided=True, limit=1)
    assert len(graph.sources) == 1


def test_guided_decisions_depend_on_retrieved_evidence(lesson_file):
    from ragdoll.config import PlanningConfig
    from ragdoll.context import NOT_IN_CONTEXT

    graph, records = lessons.build_lessons(lesson_file, guided=True)
    for i in range(0, len(records), 3):
        full, ready, missing = records[i : i + 3]
        positive, immediate, negative = [
            replay_record(r, RetrievalConfig(), PlanningConfig(guided=True))
            for r in (full, ready, missing)
        ]
        assert positive.ok and immediate.ok and negative.ok
        assert len(positive.steps) == 4 and len(immediate.steps) == 2
        assert positive.steps[:2] == negative.steps[:2]
        assert positive.steps[2]["messages"] != negative.steps[2]["messages"]
        assert negative.steps[-1]["target"] == NOT_IN_CONTEXT
        assert full.citations[-1] in graph and full.citations[-1] not in missing.trace.graph
        assert full.trace.rounds[1].queries[0]["entity"] not in full.context.graph
