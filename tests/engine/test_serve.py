from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from ragdoll.engine import serve
from ragdoll.engine.service import open_service


@pytest.fixture
def server(toy_engine_config, citing_chat):
    with open_service(toy_engine_config, chat=citing_chat) as service:
        httpd = serve.EngineHTTPServer(
            ("127.0.0.1", 0), service, max_body_bytes=2048, access_log=False
        )
        thread = threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join()


def call(server, method, path, body=None, raw=None):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(server.url + path, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_health(server):
    status, body = call(server, "GET", "/health")
    assert status == 200
    assert body["status"] == "ok"
    assert body["graph"]["kg_id"] == "toy-brennmoor"


def test_answer(server):
    question = "What is the opening pressure of Zorvex-7 relief valve?"
    status, body = call(server, "POST", "/v1/answer", {"question": question})
    assert status == 200
    assert body["answer"] == "See [f-zorvex7-open]."
    assert body["citations"] == ["f-zorvex7-open"]
    assert body["sources"][0]["cited_by"] == ["f-zorvex7-open"]
    assert "retrieval" not in body
    status, traced = call(server, "POST", "/v1/answer", {"question": question, "trace": True})
    assert status == 200
    assert traced["retrieval"]["items"] == traced["context_items"]
    assert traced["request_id"] != body["request_id"]
    assert call(server, "GET", "/health")[1]["requests"] == 2


def test_query(server):
    status, body = call(
        server, "POST", "/v1/query", {"queries": [{"op": "about", "entity": "e-kaltra"}]}
    )
    assert status == 200
    assert "f-kaltra-founded" in body["results"][0]["ids"]


@pytest.mark.parametrize(
    ("method", "path", "body", "raw", "status", "message"),
    [
        ("GET", "/nope", None, None, 404, "no endpoint"),
        ("GET", "/v1/answer", None, None, 405, "accepts POST"),
        ("POST", "/health", {}, None, 405, "accepts GET"),
        ("POST", "/v1/answer", None, b"{not json", 400, "not JSON"),
        ("POST", "/v1/answer", None, b"[1]", 400, "JSON object"),
        ("POST", "/v1/answer", {"question": 3}, None, 400, "must be a string"),
        ("POST", "/v1/answer", {"question": " "}, None, 400, "empty question"),
        ("POST", "/v1/answer", {"question": "q", "trace": 1}, None, 400, "true or false"),
        ("POST", "/v1/answer", {"question": "q", "x": 1}, None, 400, "unknown key"),
        ("POST", "/v1/answer", {"question": "q" * 3000}, None, 413, "larger than 2048"),
        ("POST", "/v1/query", {"queries": [{"op": "drop"}]}, None, 400, "op must be one of"),
        ("POST", "/v1/query", {"q": []}, None, 400, "the body must be"),
    ],
)
def test_errors(server, method, path, body, raw, status, message):
    got, payload = call(server, method, path, body, raw)
    assert got == status
    assert message in payload["error"]


def test_engine_failure_is_500(toy_engine_config):
    def broken(messages):
        raise RuntimeError("model crashed")

    with open_service(toy_engine_config, chat=broken) as service:
        httpd = serve.EngineHTTPServer(("127.0.0.1", 0), service, access_log=False)
        thread = threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            status, body = call(httpd, "POST", "/v1/answer", {"question": "Pump P2?"})
            assert status == 500
            assert body["error"] == "RuntimeError: model crashed"
            assert call(httpd, "GET", "/health")[1]["errors"] == 1
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join()


def test_cli_refuses_remote_host(tmp_path, capsys):
    config = tmp_path / "e.toml"
    config.write_text(
        'name = "e"\nkind = "engine"\n[engine]\nkg_path = "kg.json"\n[serve]\nhost = "0.0.0.0"\n'
    )
    assert serve.main([str(config)]) == 2
    assert "not a loopback address" in capsys.readouterr().err


def test_cli_rejects_remote_override(tmp_path, capsys, monkeypatch):
    from ragdoll import paths

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    config = tmp_path / "e.toml"
    config.write_text(
        f'name = "e"\nkind = "engine"\n[engine]\nkg_path = "{paths.REPO_ROOT}/examples/toy-kg.json"\n'
    )
    assert serve.main([str(config), "--host", "0.0.0.0"]) == 2
    assert "command line: serve.host" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()
