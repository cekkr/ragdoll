"""A loaded engine shared by the request interfaces (answer CLI, chat CLI, HTTP API).

:func:`open_service` turns a run config into a ready :class:`EngineService`:
the engine graph (``[engine]``, :func:`~ragdoll.engine.ingest.build_engine_kg`),
the graph store (:func:`~ragdoll.engine.session.open_store`), the model
(``[inference]`` GGUF, or a ``chat`` stand-in), retrieval (``[retrieval]``) and
planning (``[planning]``). Everything is released when the block exits.

:class:`EngineService` serializes requests with a lock (llama.cpp and the
cheetah client are not thread-safe), gives each one a request id and, when it
has a log file, appends one JSON line per request (``requests.jsonl``): the
answer, citations, sources, timings, prompt sizes and the whole retrieval and
planning trace — or the error. That file is the engine's per-request
observability record. With learning enabled it contains metadata only.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from ragdoll.backends.gguf import BackendUnavailableError, ModelLoadError
from ragdoll.config import ConfigError, RunConfig
from ragdoll.engine.answer import ChatFn, Engine, EngineAnswer
from ragdoll.engine.ingest import IngestError, build_engine_kg
from ragdoll.engine.learning import Journal
from ragdoll.engine.query import QueryBudget, QueryError, QueryRunner, parse_query
from ragdoll.engine.retrieval import Retriever, TokenCounter, estimate_tokens
from ragdoll.engine.session import open_store
from ragdoll.engine.store import GraphStoreError, kg_info
from ragdoll.paths import REPO_ROOT
from ragdoll.pitfalls import PitfallError, pitfalls

#: Per-request log written into the run directory.
REQUESTS_FILE = "requests.jsonl"

#: Longest question accepted, in characters.
MAX_QUESTION_CHARS = 2000

#: Most queries one raw ``query`` request may run.
MAX_RAW_QUERIES = 16

#: Errors :func:`open_service` raises for bad configs, graphs, stores or models.
SERVICE_ERRORS = (
    ConfigError,
    IngestError,
    GraphStoreError,
    ModelLoadError,
    BackendUnavailableError,
    sqlite3.Error,
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class ServedAnswer:
    """An answer and the id of the request that produced it."""

    request_id: str
    answer: EngineAnswer

    def payload(self, *, trace: bool = False) -> dict[str, Any]:
        """The API form: answer, citations, sources, sizes and timings (and the trace)."""
        result = self.answer
        data: dict[str, Any] = {
            "request_id": self.request_id,
            "question": result.question,
            "answer": result.text,
            "citations": list(result.citations),
            "invalid_citations": list(result.invalid_citations),
            "sources": [dict(s) for s in result.sources],
            "context_items": list(result.retrieval.items),
            "context_tokens": result.retrieval.context_tokens,
            "planning_rounds": len(result.retrieval.rounds),
            "prompt_tokens": result.completion.prompt_tokens,
            "completion_tokens": result.completion.completion_tokens,
            "finish_reason": result.completion.finish_reason,
            "mean_logprob": result.completion.mean_logprob,
            "min_logprob": result.completion.min_logprob,
            "timings": dict(result.timings),
        }
        if result.evidence is not None:
            data["evidence"] = result.evidence
        if result.lesson_review is not None:
            data["lesson_review"] = result.lesson_review
        if result.pitfalls is not None:
            data["pitfalls"] = {k: v for k, v in result.pitfalls.items() if trace or k != "drafts"}
        if trace:
            data["reasoning"] = result.completion.reasoning
            data["retrieval"] = result.retrieval.to_dict()
        return data


class EngineService:
    """Thread-safe front of one :class:`Engine`; see the module docstring."""

    def __init__(
        self,
        engine: Engine,
        *,
        graph: Mapping[str, Any] | None = None,
        model: Mapping[str, Any] | None = None,
        log_path: Path | None = None,
        journal: Journal | None = None,
        prompt_budget: int | None = None,
    ) -> None:
        self.engine = engine
        self.journal = journal
        self.prompt_budget = prompt_budget
        self.graph = dict(graph or {})
        self.model = dict(model or {})
        self.log_path = log_path
        self.requests = 0
        self.errors = 0
        self._lock = threading.Lock()
        self._log: IO[str] | None = (
            None if log_path is None else log_path.open("a", encoding="utf-8")
        )

    def refresh(self) -> None:
        if self.journal is None:
            raise ValueError("learning is disabled")
        with self._lock:
            self.journal.refresh()

    def learn(self, data: dict[str, Any], *, user: str | None = None) -> str:
        """Append a statement from the authenticated user or local owner."""
        if self.journal is None:
            raise ValueError("learning is disabled")
        with self._lock:
            return self.journal.learn(data, self.journal.config.owner if user is None else user)

    def answer(
        self, question: str, *, user: str | None = None, evidence: dict[str, Any] | None = None
    ) -> ServedAnswer:
        """Answer one question; raises ``ValueError`` for an empty or too long question."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("empty question")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question longer than {MAX_QUESTION_CHARS} characters")
        request_id = uuid.uuid4().hex[:16]
        with self._lock:
            self.requests += 1
            started = _now()
            try:
                decision = None
                if self.journal is not None:
                    actor = self.journal.config.owner if user is None else user
                    decision = self.journal.lookup(question, actor, evidence)
                elif evidence is not None:
                    raise ValueError("learning is disabled")
                result = self.engine.answer(
                    question, decision=decision, prompt_budget=self.prompt_budget
                )
            except Exception as exc:
                self.errors += 1
                error = (
                    {"error": type(exc).__name__, "redacted": True}
                    if self.journal
                    else {"question": question, "error": f"{type(exc).__name__}: {exc}"}
                )
                self._write({"request_id": request_id, "time_utc": started, **error})
                raise
            entry = (
                {
                    "redacted": True,
                    "timings": result.timings,
                    "evidence": result.evidence is not None,
                }
                if self.journal
                else result.to_dict()
            )
            self._write({"request_id": request_id, "time_utc": started, **entry})
        return ServedAnswer(request_id, result)

    def query(self, queries: Sequence[Any]) -> list[dict[str, Any]]:
        """Run raw JSON graph queries under one budget; raises :class:`QueryError`."""
        if not isinstance(queries, Sequence) or isinstance(queries, str) or not queries:
            raise QueryError("queries must be a non-empty array")
        if len(queries) > MAX_RAW_QUERIES:
            raise QueryError(f"at most {MAX_RAW_QUERIES} queries per request")
        parsed = [parse_query(q) for q in queries]
        with self._lock:
            runner = QueryRunner(self.engine.retriever.store, QueryBudget())
            return [runner.run(q).to_dict() for q in parsed]

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "graph": self.graph,
            "model": self.model,
            "planning_rounds": self.engine.planning.max_rounds,
            "pitfalls": len(self.engine.catalogue) if self.engine.pitfalls.check else None,
            "requests": self.requests,
            "errors": self.errors,
        }

    def _write(self, entry: dict[str, Any]) -> None:
        if self._log is not None:
            self._log.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            self._log.flush()

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None


@contextmanager
def open_service(
    config: RunConfig,
    *,
    run_dir: Path | None = None,
    verbose: bool = False,
    chat: ChatFn | None = None,
) -> Iterator[EngineService]:
    """Yield a ready service for ``config``; ``chat`` replaces the GGUF model (tests).

    With ``run_dir`` the service logs requests to ``run_dir/requests.jsonl`` and
    a private cheetah server keeps its data under ``run_dir/cheetah``.
    """
    if config.engine is None:
        raise ConfigError("the engine needs an [engine] section")
    kg = build_engine_kg(config.engine, root=REPO_ROOT)
    try:
        catalogue = pitfalls(kg) if config.pitfalls.check else ()
    except PitfallError as exc:
        raise ConfigError(f"pitfalls: {exc}") from exc
    try:
        journal = Journal(config.learning, kg, config.retrieval) if config.learning else None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise ConfigError(f"learning: {exc}") from exc
    with ExitStack() as stack:
        count_tokens: TokenCounter = estimate_tokens
        model_info: dict[str, Any] = {"backend": "stand-in"}
        if chat is None:
            from ragdoll.backends.gguf import GGUFModel

            started = time.perf_counter()
            model = stack.enter_context(
                GGUFModel(config.inference, seed=config.seed, verbose=verbose)
            )
            chat, count_tokens = model.chat, model.count_tokens
            model_info = {
                "backend": "gguf",
                "gguf_path": str(config.inference.resolved_gguf_path()),
                "architecture": model.architecture,
                "n_ctx": config.inference.n_ctx,
                "load_s": round(time.perf_counter() - started, 3),
            }
        store = stack.enter_context(
            open_store(config.engine, kg, config.retrieval, workdir=run_dir)
        )
        engine = Engine(
            Retriever(store, config.retrieval, count_tokens=count_tokens),
            chat,
            config.planning,
            config.grounding,
            config.pitfalls,
            catalogue,
            review_lessons=bool(config.engine.lesson_graphs),
        )
        service = EngineService(
            engine,
            graph=kg_info(kg).to_dict(),
            journal=journal,
            prompt_budget=config.inference.n_ctx - config.inference.max_tokens,
            model=model_info,
            log_path=None if run_dir is None else run_dir / REQUESTS_FILE,
        )
        stack.callback(service.close)
        yield service
