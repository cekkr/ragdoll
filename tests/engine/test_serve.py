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


TOKEN = "s3cret-token-for-tests"


@pytest.fixture
def guarded(toy_engine_config, citing_chat):
    with open_service(toy_engine_config, chat=citing_chat) as service:
        httpd = serve.EngineHTTPServer(("127.0.0.1", 0), service, access_log=False, token=TOKEN)
        thread = threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join()


def authed(server, method, path, body=None, authorization=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(server.url + path, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    if authorization is not None:
        request.add_header("Authorization", authorization)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read()), response.headers
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read()), exc.headers


def test_token_is_required(guarded):
    question = {"question": "What is the opening pressure of Zorvex-7 relief valve?"}
    for authorization in (None, "Bearer wrong-token", f"Basic {TOKEN}", "Bearer"):
        for method, path, body in (("GET", "/health", None), ("POST", "/v1/answer", question)):
            status, reply, headers = authed(guarded, method, path, body, authorization)
            assert status == 401, (authorization, path)
            assert reply == {"error": "missing or wrong bearer token"}
            assert headers["WWW-Authenticate"].startswith("Bearer")
    status, reply, _ = authed(guarded, "POST", "/v1/answer", question, f"Bearer {TOKEN}")
    assert status == 200 and reply["citations"] == ["f-zorvex7-open"]
    assert authed(guarded, "GET", "/health", None, f"bearer {TOKEN}")[0] == 200
    # Refused requests never reach the engine.
    assert guarded.service.requests == 1


def test_cli_refuses_to_start_without_its_token(tmp_path, monkeypatch, capsys):
    from ragdoll import paths

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    monkeypatch.delenv("RAGDOLL_TEST_TOKEN", raising=False)
    config = paths.REPO_ROOT / "configs" / "toy-engine.toml"
    code = serve.main([str(config), "--set", "serve.token_env=RAGDOLL_TEST_TOKEN"])
    assert code == 2
    assert "$RAGDOLL_TEST_TOKEN must hold a token" in capsys.readouterr().err
    assert serve.main([str(config), "--host", "0.0.0.0", "--set", "serve.allow_remote=true"]) == 2
    assert "needs authentication" in capsys.readouterr().err


def test_multi_user_learning(toy_engine_config, citing_chat, tmp_path, monkeypatch):
    from dataclasses import replace

    from ragdoll.config import ConfigError, LearningConfig, LearningUser

    learning = LearningConfig(
        tmp_path / "journal.sqlite3", "owner", (LearningUser("reader", "TEST_READER"),)
    )
    config = replace(toy_engine_config, learning=learning)
    address = ("127.0.0.1", 0)
    owner = f"Bearer {TOKEN}"
    other = "Bearer another-test-reader-token"
    topic = {"subject": "Atlas", "predicate": "route"}
    body = {"question": "Compare", "evidence": topic, "trace": True}
    with open_service(config, chat=citing_chat) as service:
        with pytest.raises(ConfigError, match="requires"):
            serve.EngineHTTPServer(address, service)
        monkeypatch.setenv("TEST_READER", TOKEN)
        with pytest.raises(ConfigError, match="distinct"):
            serve.EngineHTTPServer(address, service, token=TOKEN)
        monkeypatch.setenv("TEST_READER", other.split()[1])
        with serve.EngineHTTPServer(address, service, token=TOKEN, access_log=False) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:

                def post(path, data, who):
                    return authed(httpd, "POST", "/v1/" + path, data, who)[:2]

                claim = dict(topic, value="Private")
                assert post("learn", claim, None)[0] == 401
                assert post("learn", dict(claim, user="owner"), other)[0] == 400
                assert post("learn", dict(claim, priority="high"), owner)[0] == 400
                assert post("learn", claim, owner)[0] == 200
                assert "Private" not in json.dumps(post("answer", body, other))
                assert post("answer", body, owner)[1]["evidence"]["preferred"] == "Private"
                assert post("learn", dict(topic, value="East", shared=True), other)[0] == 200
                reply = post("answer", body, owner)[1]
                assert "East" in reply["answer"]
                assert reply["evidence"]["preferred"] == "Private"
                assert post("answer", body, other)[1]["evidence"]["preferred"] == "East"
            finally:
                httpd.shutdown()
                thread.join()
