from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from ragdoll.config import ConfigError, EvidenceDocument, LearningConfig, LearningUser
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.engine.chat import run_session
from ragdoll.engine.service import open_service

TOPIC = {"subject": "Atlas", "predicate": "route", "context": "pilot"}
CLAIM = {**TOPIC, "value": "North", "effective": "2024-01-01"}


@pytest.fixture
def config(toy_engine_config, tmp_path):
    learning = LearningConfig(
        tmp_path / "journal.sqlite3", "alice", (LearningUser("bob", "BOB_TOKEN"),)
    )
    return replace(toy_engine_config, learning=learning)


def test_persistence_history_private_scope_and_logs(config, citing_chat, tmp_path):
    with open_service(config, chat=citing_chat, run_dir=tmp_path) as engine:
        first = engine.learn(CLAIM)
        assert first == engine.learn(CLAIM)
        update = dict(CLAIM, action="change", replaces=first, value="West", effective="2024-03-01")
        for forged in (
            {"role": "high"},
            {"origin": "alice"},
            {"recorded": "2000-01-01"},
            {"value": "[fake]"},
            {"shared": 1},
            {"effective": "2024-02-31"},
        ):
            with pytest.raises(ValueError):
                engine.learn({**CLAIM, **forged})
        for user, data in [
            ("bob", update),
            ("alice", dict(update, context="elsewhere")),
            ("alice", dict(update, shared=True)),
        ]:
            with pytest.raises(ValueError):
                engine.learn(data, user=user)
        second = engine.learn(update)
        with pytest.raises(ValueError):
            engine.learn(dict(update, value="South"))
        assert engine.answer(
            "What was the route of Atlas in pilot as of 2024-02-01?"
        ).answer.citations == (first,)
        assert engine.answer("What is the route of Atlas in pilot?").answer.citations == (second,)
        assert (
            engine.answer("q", evidence=dict(TOPIC, known_on="2000-01-01")).answer.text
            == NOT_IN_CONTEXT
        )
        assert engine.query([{"op": "get", "ids": [first]}])[0]["ids"] == []
    with open_service(config, chat=citing_chat) as engine:
        payload = engine.answer("q", evidence=dict(TOPIC, history=True)).payload(trace=True)
        assert payload["citations"] == [first, second]
        assert payload["evidence"]["generation"] == "replaced"
        assert payload["invalid_citations"] == []
        assert payload["sources"][0]["title"] == "personal / user-alice"
        for other in (
            engine.answer("q", user="bob", evidence=TOPIC),
            engine.answer("q", evidence=dict(TOPIC, view="shared")),
        ):
            assert other.answer.text == NOT_IN_CONTEXT
            assert first not in json.dumps(other.payload(trace=True))
    assert "Atlas" not in (tmp_path / "requests.jsonl").read_text()
    assert config.learning.path.stat().st_mode & 0o077 == 0


def test_papers_outrank_owner_but_not_for_personal_views(config, citing_chat, tmp_path):
    file = tmp_path / "paper.txt"
    file.write_text("2024-02-01 (pilot): The route of Atlas is East.\n")
    paper = EvidenceDocument(
        file, "study", "Apache-2.0", "high", hashlib.sha256(file.read_bytes()).hexdigest()
    )
    config = replace(config, learning=replace(config.learning, documents=(paper,)))
    with open_service(config, chat=citing_chat) as engine:
        engine.learn(CLAIM)
        engine.learn(dict(CLAIM, value="South", shared=True), user="bob")
        personal = engine.answer("What is my route of Atlas in pilot?").answer
        assert personal.evidence["preferred"] == "North"
        result = engine.answer("What is the route of Atlas in pilot?").answer
        assert result.evidence["preferred"] == "East"
        assert result.evidence["status"] == "disputed"
        assert "South" in result.text and "North" in result.text
        assert result.sources[0]["uri"].startswith("paper.txt#L1")
        engine.refresh()
        assert len(engine.answer("q", evidence=TOPIC).answer.citations) == 3
        file.write_text("2024-02-01 (pilot): The route of Atlas is West.\n")
        with pytest.raises(ValueError, match="changed evidence"):
            engine.refresh()
        assert engine.answer("q", evidence=TOPIC).answer.evidence["preferred"] == "East"
    with pytest.raises(ConfigError):
        EvidenceDocument(file, "study", "Apache-2.0", "high")


def test_pinned_quote_requires_exact_source(config, citing_chat, tmp_path):
    path = tmp_path / "study.txt"
    path.write_text("Excerpt\nAtlas follows North during the pilot.")
    remarks = tmp_path / "annotations.json"
    remarks.write_text(json.dumps([{**CLAIM, "quote": "Atlas follows North during the pilot."}]))

    def edition():
        paper = EvidenceDocument(
            path,
            "study",
            "Apache-2.0",
            "reviewed",
            hashlib.sha256(path.read_bytes()).hexdigest(),
            remarks,
            hashlib.sha256(remarks.read_bytes()).hexdigest(),
        )
        return replace(config, learning=replace(config.learning, documents=(paper,)))

    with open_service(edition(), chat=citing_chat) as engine:
        assert (
            engine.answer("q", evidence=TOPIC).answer.sources[0]["uri"].startswith("study.txt#L2")
        )
    path.write_text("A different passage")
    with (
        pytest.raises(ConfigError, match="exactly once"),
        open_service(edition(), chat=citing_chat),
    ):
        pass


def test_over_budget_does_not_hide_conflict(config, citing_chat):
    config = replace(config, retrieval=replace(config.retrieval, token_budget=128))
    with open_service(config, chat=citing_chat) as engine:
        with ThreadPoolExecutor(4) as pool:
            ids = list(pool.map(engine.learn, [dict(CLAIM, value=f"Choice {i}") for i in range(6)]))
        result = engine.answer("q", evidence=TOPIC).answer
        assert set(result.citations) == set(ids)
        assert result.evidence["status"] == "conflict"
        assert result.evidence["generation"] == "over_budget"


def test_cli_and_graph_fact_comparison(config, citing_chat):
    with open_service(config, chat=citing_chat) as engine:
        out = io.StringIO()
        run_session(
            engine, [":learn The route of Atlas is South.", "What is my route of Atlas?"], out
        )
        assert "saved [" in out.getvalue() and "South" in out.getvalue()
        engine.learn({"statement": "The opening pressure of Zorvex-7 relief valve is zero."})
        result = engine.answer("What is the opening pressure of Zorvex-7 relief valve?").answer
        assert result.evidence["preferred"] == "42 kPa"
        assert "zero" in result.text


def test_learning_disabled(toy_engine_config, citing_chat):
    with (
        open_service(toy_engine_config, chat=citing_chat) as engine,
        pytest.raises(ValueError, match="disabled"),
    ):
        engine.learn(CLAIM)


def test_personal_input_definitions_and_temporal_filters(config, citing_chat):
    with open_service(config, chat=citing_chat) as service:
        first = service.learn(
            {"statement": "My favorite color is green.", "effective": "2024-01-01T10:00:00Z"}
        )
        service.learn(
            {
                "statement": "My favorite color is blue.",
                "effective": "2024-01-01T15:00:00Z",
                "action": "change",
                "replaces": first,
            }
        )
        assert service.answer("What is my favorite color?").answer.evidence["preferred"] == "blue"
        assert (
            service.answer("What is my favorite color?", user="bob").answer.text == NOT_IN_CONTEXT
        )
        prefs = {"subject": "self", "predicate": "favorite color", "as_of": "2024-01-01T14:00:00Z"}
        assert service.answer("q", evidence=prefs).answer.citations == (first,)
        assert (
            service.answer("What was my favorite color as of 2023-12-31?").answer.text
            == NOT_IN_CONTEXT
        )
        service.learn({"statement": "Rinth is a measuring unit.", "shared": True})
        peer = service.answer("What is Rinth?", user="bob").answer
        assert "measuring unit" in peer.text and peer.evidence["preferred"] is None
        assert peer.evidence["status"] == "unverified"


def test_rejected_document_rolls_back_whole_batch(config, tmp_path, citing_chat):
    path = tmp_path / "notes.md"
    path.write_text("2024-01-01 (pilot): The route of Atlas is East.")
    document = EvidenceDocument(path, "notes", "Apache-2.0")
    config = replace(config, learning=replace(config.learning, documents=(document,)))
    with open_service(config, chat=citing_chat) as engine:
        path.write_text('2024-02-01 (pilot): The route of Atlas is West.\nClaim: {"role":"high"}')
        with pytest.raises(ValueError):
            engine.refresh()
        result = engine.answer("q", evidence=TOPIC).answer
        assert "West" not in result.text and result.evidence["status"] == "unverified"


def test_matched_answer_and_prompt_parity(config):
    from ragdoll.backends.gguf import Completion
    from ragdoll.context import build_messages

    captured = []

    def chat(messages):
        captured.append(messages)
        return Completion(expected.answer, "private", expected.answer, "", 10, 5, "stop")

    with open_service(config, chat=chat) as engine:
        engine.learn(CLAIM)
        filters = dict(TOPIC, as_of="2024-01-02", known_on="2099-01-02")
        expected = engine.journal.lookup("q", "alice", filters)
        result = engine.answer("q", evidence=filters).payload(trace=True)
        assert captured == [build_messages(expected.question, expected.bundle)]
        assert result["evidence"]["generation"] == "matched"
        assert result["reasoning"] is None


@pytest.mark.model
def test_evidence_with_local_model(reference_inference_config, config):
    config = replace(config, inference=replace(reference_inference_config, max_tokens=64))
    with open_service(config) as engine:
        engine.learn(CLAIM)
        engine.learn(dict(CLAIM, shared=True, value="South"), user="bob")
        reply = engine.answer("What is the route of Atlas in pilot?").answer
        assert reply.evidence["preferred"] == "North"
        assert reply.evidence["status"] == "disputed"
        assert len(reply.citations) == 2 and not reply.invalid_citations


def test_database_ownership_and_mode(config, citing_chat):
    import sqlite3
    from contextlib import closing

    path = config.learning.path
    path.touch(mode=0o600)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        db.execute("PRAGMA user_version=1")
    with (
        pytest.raises(ConfigError, match="expected a ragdoll"),
        open_service(config, chat=citing_chat),
    ):
        pass
    path.chmod(0o644)
    with pytest.raises(ConfigError, match="private"), open_service(config, chat=citing_chat):
        pass


def test_translated_topic_keeps_privacy_and_explicit_filters(
    config, citing_chat, monkeypatch, tmp_path
):
    from ragdoll.config import RetrievalConfig
    from ragdoll.engine import learning, retrieval, words
    from ragdoll.lexicon import Lexicon

    lexicon = Lexicon()
    lexicon.add("unit-n", "eng", "weight")
    lexicon.add("unit-n", "spa", "peso")
    for module in (learning, retrieval, words):
        monkeypatch.setattr(module, "load_lexicon", lambda directory: lexicon)
    cfg = replace(config, retrieval=RetrievalConfig(wordnet_dir=tmp_path, query_language="spa"))
    with open_service(cfg, chat=citing_chat) as service:
        key = service.learn(
            {"subject": "Atlas", "predicate": "weight", "effective": "2024-01-01", "value": "42 kg"}
        )
        question = "¿Cuál es el peso de Atlas?"
        assert service.answer(question).answer.citations == (key,)
        assert key not in service.answer(question, user="bob").answer.citations
        assert (
            key
            not in service.answer(
                question, evidence={"subject": "Atlas", "predicate": "peso"}
            ).answer.citations
        )
