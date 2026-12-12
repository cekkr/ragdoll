from __future__ import annotations

import json
import threading

import pytest

from ragdoll.config import ConfigError, RunConfig
from ragdoll.engine.query import QueryError
from ragdoll.engine.service import MAX_QUESTION_CHARS, REQUESTS_FILE, open_service

QUESTION = "What happens if Pump P2 trips?"


def test_answer_payload_and_request_log(tmp_path, toy_engine_config, citing_chat):
    with open_service(toy_engine_config, run_dir=tmp_path, chat=citing_chat) as service:
        served = service.answer(QUESTION)
        health = service.health()
    payload = served.payload()
    assert payload["request_id"] == served.request_id
    cited = payload["citations"][0]
    assert payload["answer"] == f"See [{cited}]."
    assert payload["context_items"][0] == cited
    assert payload["invalid_citations"] == []
    (source,) = payload["sources"]
    assert source["cited_by"] == [cited]
    assert source["licence"]
    assert set(payload["timings"]) == {"retrieve_s", "generate_s", "total_s"}
    assert (payload["mean_logprob"], payload["min_logprob"]) == (-0.1, -0.5)
    assert "retrieval" not in payload
    assert served.payload(trace=True)["retrieval"]["trace"][0]["query"]["op"] == "search"
    assert health["status"] == "ok"
    assert health["requests"] == 1
    assert health["graph"]["kg_id"] == "toy-brennmoor"
    assert health["model"] == {"backend": "stand-in"}
    (line,) = (tmp_path / REQUESTS_FILE).read_text().splitlines()
    logged = json.loads(line)
    assert logged["request_id"] == served.request_id
    assert logged["answer"] == payload["answer"]
    assert logged["retrieval"]["items"] == payload["context_items"]


def test_bad_questions(toy_engine_config, citing_chat):
    with open_service(toy_engine_config, chat=citing_chat) as service:
        with pytest.raises(ValueError, match="empty"):
            service.answer("  ")
        with pytest.raises(ValueError, match="longer than"):
            service.answer("x" * (MAX_QUESTION_CHARS + 1))
        assert service.requests == 0


def test_engine_errors_are_logged(tmp_path, toy_engine_config):
    def broken(messages):
        raise RuntimeError("model crashed")

    with open_service(toy_engine_config, run_dir=tmp_path, chat=broken) as service:
        with pytest.raises(RuntimeError):
            service.answer(QUESTION)
        assert service.health()["errors"] == 1
    logged = json.loads((tmp_path / REQUESTS_FILE).read_text())
    assert logged["error"] == "RuntimeError: model crashed"
    assert logged["question"] == QUESTION


def test_raw_queries(toy_engine_config, citing_chat):
    with open_service(toy_engine_config, chat=citing_chat) as service:
        results = service.query(
            [{"op": "search", "text": "Zorvex-7 opening pressure"}, {"op": "get", "ids": ["x"]}]
        )
        assert results[0]["ids"][0] == "f-zorvex7-open"
        assert results[1]["ids"] == []
        for bad in ([], "search", [{"op": "drop"}], [{"op": "get", "ids": ["a"]}] * 17):
            with pytest.raises(QueryError):
                service.query(bad)


def test_requests_are_serialized(toy_engine_config, citing_chat):
    active, overlaps = [], []

    def chat(messages):
        active.append(1)
        overlaps.append(len(active))
        result = citing_chat(messages)
        active.pop()
        return result

    with open_service(toy_engine_config, chat=chat) as service:
        threads = [threading.Thread(target=service.answer, args=(QUESTION,)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert service.requests == 4
    assert max(overlaps) == 1


def test_needs_an_engine_section():
    with (
        pytest.raises(ConfigError, match=r"\[engine\]"),
        open_service(RunConfig(name="e", kind="smoke")),
    ):
        pass
