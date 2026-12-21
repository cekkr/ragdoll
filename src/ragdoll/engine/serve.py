"""Local HTTP API of the engine (standard library only).

    python -m ragdoll.engine.serve CONFIG [--host HOST] [--port PORT] [--verbose]

Loads the engine once (``kind = "engine"`` config,
:func:`ragdoll.engine.service.open_service`) and serves JSON over HTTP on
``[serve] host:port`` (default ``127.0.0.1:8765``) until interrupted. Requests
are answered one at a time (the model is not thread-safe); each is logged to
``runs/engine/<UTC>-<name>/requests.jsonl``.

Authentication: with ``[serve] token_env = "NAME"`` every request must carry
``Authorization: Bearer <token>``, the token being the value of the environment
variable ``NAME`` (at least 16 characters; the server refuses to start without
it). Without ``token_env`` the API is open and only a loopback host is accepted;
a non-loopback host needs both ``allow_remote = true`` and ``token_env``. The
server speaks plain HTTP: beyond one machine, put it behind a TLS proxy, or the
token crosses the network in clear text.

Endpoints (request and response bodies are JSON, UTF-8):

``GET /health``
    ``{"status": "ok", "graph": {...}, "model": {...}, "planning_rounds": n,
    "requests": n, "errors": n}``.
``POST /v1/answer`` with ``{"question": "...", "trace": false}``
    The answer with its citations and cited sources:
    ``{"request_id", "question", "answer", "citations", "invalid_citations",
    "sources": [{"id", "title", "licence", "uri", "cited_by"}],
    "context_items", "context_tokens", "planning_rounds", "prompt_tokens",
    "completion_tokens", "finish_reason", "timings"}``; with ``"trace": true``
    also ``reasoning`` and ``retrieval`` (queries, ranking, planning rounds).
With ``[learning]``, bearer credentials select a user and ``POST /v1/learn``
accepts a statement or structured claim. ``/v1/answer`` also accepts an
``evidence`` filter. Learning logs omit question and answer content.

``POST /v1/query`` with ``{"queries": [{"op": "search", "text": "..."}, ...]}``
    Runs up to 16 graph queries (``ragdoll.engine.query`` JSON form: ``search``,
    ``about``, ``neighbors``, ``get``, ``path``, ``branch``) under one budget:
    ``{"results": [{"query", "ids", "scores"?, "edges"?, "truncated"?}]}``.

Errors are ``{"error": "<message>"}`` with status 400 (malformed request or
query), 401 (missing or wrong token), 404 (unknown path), 405 (wrong method), 411 (no
Content-Length), 413 (body larger than ``[serve] max_body_bytes``) or 500 (engine failure,
also logged).

Exit status: 0 stopped (Ctrl-C, SIGINT or SIGTERM), 2 config, graph, store, model or bind error.
"""

from __future__ import annotations

import argparse
import hmac
import json
import signal
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ragdoll import __version__
from ragdoll.config import MIN_TOKEN_CHARS, ConfigError, ServeConfig, serve_token
from ragdoll.engine.query import QueryError
from ragdoll.engine.service import EngineService

#: Keys accepted in a ``/v1/answer`` body.
ANSWER_KEYS = frozenset({"question", "trace", "evidence"})


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class EngineHandler(BaseHTTPRequestHandler):
    """Routes requests to the server's :class:`EngineService`."""

    server: EngineHTTPServer
    server_version = f"ragdoll/{__version__}"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        routes = {
            "/health": ("GET", self._health),
            "/v1/answer": ("POST", self._answer),
            "/v1/learn": ("POST", self._learn),
            "/v1/query": ("POST", self._query),
        }
        path = self.path.split("?", 1)[0]
        try:
            if path not in routes:
                raise ApiError(HTTPStatus.NOT_FOUND, f"no endpoint {path}")
            allowed, handler = routes[path]
            self.user = self._authenticate()
            if method != allowed:
                raise ApiError(HTTPStatus.METHOD_NOT_ALLOWED, f"{path} accepts {allowed} only")
            status, body = HTTPStatus.OK, handler()
        except ApiError as exc:
            status, body = exc.status, {"error": str(exc)}
            if status == HTTPStatus.UNAUTHORIZED:
                self.close_connection = True  # the body was not read
        except Exception as exc:  # noqa: BLE001 - an engine failure must not kill the server
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            if self.server.service.journal:
                body = {"error": "engine failure"}
            else:
                traceback.print_exc(file=sys.stderr)
                body = {"error": f"{type(exc).__name__}: {exc}"}
        self._send(status, body)

    def _authenticate(self) -> str | None:
        token = self.server.token
        if token is None:
            return
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        user = None
        for name, credential in self.server.credentials.items():
            if hmac.compare_digest(given.strip().encode(), credential.encode()):
                user = name
        if scheme.lower() != "bearer" or user is None:
            raise ApiError(HTTPStatus.UNAUTHORIZED, "missing or wrong bearer token")

        return user

    def _learn(self) -> dict[str, Any]:
        data = self._json_body()
        try:
            return {"id": self.server.service.learn(data, user=self.user)}
        except ValueError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

    def _health(self) -> dict[str, Any]:
        return self.server.service.health()

    def _answer(self) -> dict[str, Any]:
        body = self._json_body()
        unknown = sorted(set(body) - ANSWER_KEYS)
        if unknown:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown key(s) {unknown}")
        question, trace = body.get("question"), body.get("trace", False)
        if not isinstance(question, str):
            raise ApiError(HTTPStatus.BAD_REQUEST, "question must be a string")
        if not isinstance(trace, bool):
            raise ApiError(HTTPStatus.BAD_REQUEST, "trace must be true or false")
        try:
            if "evidence" in body and not isinstance(body["evidence"], dict):
                raise ValueError("evidence must be an object")
            served = self.server.service.answer(
                question, user=self.user, evidence=body.get("evidence")
            )
        except QueryError:
            raise  # a budget or query failure inside the engine: 500
        except ValueError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
        return served.payload(trace=trace)

    def _query(self) -> dict[str, Any]:
        body = self._json_body()
        if set(body) != {"queries"}:
            raise ApiError(HTTPStatus.BAD_REQUEST, 'the body must be {"queries": [...]}')
        try:
            return {"results": self.server.service.query(body["queries"])}
        except QueryError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

    def _json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required") from None
        if length < 0:
            raise ApiError(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
        if length > self.server.max_body_bytes:
            self.close_connection = True  # the unread body would corrupt the next request
            raise ApiError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"body larger than {self.server.max_body_bytes} bytes",
            )
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"the body is not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "the body must be a JSON object")
        return data

    def _send(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        if status == HTTPStatus.UNAUTHORIZED:
            self.send_header("WWW-Authenticate", 'Bearer realm="ragdoll"')
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.access_log:
            super().log_message(format, *args)


class EngineHTTPServer(ThreadingHTTPServer):
    """HTTP server holding the service the handlers use."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        service: EngineService,
        *,
        max_body_bytes: int = 65536,
        access_log: bool = True,
        token: str | None = None,
    ) -> None:
        self.service = service
        self.token = token
        self.credentials = {}
        if service.journal is not None:
            if not token or len(token) < MIN_TOKEN_CHARS:
                raise ConfigError("learning over HTTP requires serve.token_env for the owner")
            learning = service.journal.config
            self.credentials[learning.owner] = token
            for user in learning.users:
                credential = serve_token(ServeConfig(token_env=user.token_env))
                if credential in self.credentials.values():
                    raise ConfigError("learning users need distinct credentials")
                self.credentials[user.id] = credential
        elif token is not None:
            self.credentials["owner"] = token
        self.max_body_bytes = max_body_bytes
        self.access_log = access_log
        super().__init__(address, EngineHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        host = f"[{host}]" if ":" in str(host) else host
        return f"http://{host}:{port}"


def _interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    from dataclasses import replace

    from ragdoll.config import add_override_argument, load_run_config
    from ragdoll.engine.service import SERVICE_ERRORS, open_service
    from ragdoll.runs import create_run_dir

    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.serve",
        description="Serve the engine's JSON API on a local port.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    parser.add_argument("--host", help="override [serve] host")
    parser.add_argument("--port", type=int, help="override [serve] port (0: any free port)")
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        if config.kind != "engine":
            raise ConfigError('serving needs kind = "engine"')
        settings = config.serve
        overrides = {k: v for k, v in (("host", args.host), ("port", args.port)) if v is not None}
        if overrides:
            try:
                settings = replace(settings, **overrides)
            except ConfigError as exc:
                raise ConfigError(f"command line: {exc}") from exc
        token = serve_token(settings)
        if config.learning and not token:
            raise ConfigError("learning over HTTP requires serve.token_env")
        print("loading the model and the graph...", file=sys.stderr)
        run_dir = create_run_dir(config)
        with open_service(config, run_dir=run_dir, verbose=args.verbose) as service:
            try:
                server = EngineHTTPServer(
                    (settings.host, settings.port),
                    service,
                    max_body_bytes=settings.max_body_bytes,
                    token=token,
                )
            except OSError as exc:
                raise ConfigError(
                    f"cannot listen on {settings.host}:{settings.port}: {exc}"
                ) from exc
            with server:
                auth = f"token from ${settings.token_env}" if token else "no authentication"
                print(
                    f"serving on {server.url} ({auth}; requests: {service.log_path})",
                    file=sys.stderr,
                )
                stop_signals = (signal.SIGINT, signal.SIGTERM)
                for signum in stop_signals:  # also when started in the background
                    signal.signal(signum, _interrupt)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    print("stopping", file=sys.stderr)
    except SERVICE_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
