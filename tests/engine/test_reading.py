from __future__ import annotations

import json
import re

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import EngineConfig, ReadingConfig, run_config_from_dict
from ragdoll.context import ContextBundle, serialize_context
from ragdoll.engine import reading
from ragdoll.engine.answer import cited_sources
from ragdoll.engine.ingest import IngestError, build_engine_kg
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.words import memory_store
from ragdoll.knowledge import load_kg

TEXT = """\
Chapter 1. Morning

Ada was captain of the boat.

Chapter 2. Evening

The captain slept. Bo had taken the boat from Ada.
"""


def reply(**note):
    text = json.dumps({"place": "", "present": [], "happening": "", "for_now": [], **note})
    return Completion(text, None, text, "", 10, 5, "stop")


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    (tmp_path / "boat.txt").write_text(TEXT)
    return run_config_from_dict(
        {
            "name": "boat-reading",
            "kind": "engine",
            "engine": {
                "documents": [str(tmp_path / "boat.txt")],
                "document_licence": "CC0-1.0",
                "positions": True,
            },
            "reading": {"passage_words": 50},
        }
    )


def test_reading_notes_the_state_in_order(config):
    prompts = []

    def chat(messages, *, max_tokens, grammar):
        prompts.append(messages[1]["content"])
        if len(prompts) == 1:
            return reply(place="the boat", present=["Ada"], for_now=["Ada is captain."])
        # Zed is named nowhere: refused. Ada comes from the last note: allowed.
        return reply(place="Zedland", present=["Bo", "Zed"], for_now=["Bo leads, not Ada."])

    run_dir = reading.run(config, chat=chat)
    assert len(prompts) == 2  # a step never crosses a chapter
    assert "Bo" not in prompts[0] and '"for_now": ["Ada is captain."]' in prompts[1]
    kg = load_kg(run_dir / "kg.json")
    assert [c.state for c in kg.chunks] == [
        "in the boat; with Ada; Ada is captain",
        "in the boat; with Bo; Bo leads, not Ada",
    ]
    log = [json.loads(x) for x in (run_dir / reading.STEPS_FILE).read_text().splitlines()]
    assert log[1]["refused"] == ["present: Zed", "place: Zedland"]
    assert json.loads((run_dir / reading.REPORT_FILE).read_text())["refused_parts"] == 2

    # The engine loads the noted graph; the state and the chapter are searchable and shown.
    noted = build_engine_kg(EngineConfig(kg_run="boat-reading"))
    assert noted.content_hash() == kg.content_hash()
    retriever = Retriever(memory_store(noted, config.retrieval), config.retrieval)
    assert retriever.retrieve("Who leads in chapter 2?").items[0] == "doc-boat.c002"
    bundle = ContextBundle.from_graph(noted, ["doc-boat.c002"])
    assert serialize_context(bundle).startswith(
        '[doc-boat.c002] Excerpt from "boat.txt", Chapter 2. Evening, line 7 '
        "(at this point: in the boat; with Bo; Bo leads, not Ada): The captain slept."
    )
    assert cited_sources(bundle, ["doc-boat.c002"])[0]["places"] == {
        "doc-boat.c002": "Chapter 2. Evening, line 7"
    }


def test_a_malformed_reply_keeps_the_last_note_and_limit_stops(config):
    kg = build_engine_kg(config.engine)
    replies = iter([reply(present=["Ada"]), Completion('{"pla', None, "", "", 1, 1, "length")])
    noted, summary = reading.read(kg, lambda *_a, **_k: next(replies), ReadingConfig(50))
    assert summary["malformed"] == 1
    assert [c.state for c in noted.chunks] == ["with Ada", None]
    noted, summary = reading.read(
        kg, lambda *_a, **_k: reply(present=["Ada"]), ReadingConfig(50, limit=1)
    )
    assert (summary["steps"], summary["chunks_with_state"]) == (1, 1)


def test_settings_and_missing_run(config):
    with pytest.raises(ValueError, match="positions"):
        run_config_from_dict(
            {"name": "x", "kind": "engine", "engine": {"kg_path": "a"}, "reading": {}}
        )
    with pytest.raises(ValueError, match="only one of"):
        EngineConfig(kg_run="a", kg_path=paths.REPO_ROOT)
    with pytest.raises(IngestError, match="no engine run named"):
        build_engine_kg(EngineConfig(kg_run="nowhere"))


def test_grammar_accepts_the_canonical_note():
    pytest.importorskip("llama_cpp")
    from llama_cpp import LlamaGrammar

    LlamaGrammar.from_string(reading.READING_GRAMMAR, verbose=False)
    keys = re.findall(r'\\"(\w+)\\": ', reading.READING_GRAMMAR)
    assert keys == list(json.loads(reading.Note().to_json()))
