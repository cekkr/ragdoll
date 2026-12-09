"""Answer questions: retrieve context from the graph, then ask the model.

    python -m ragdoll.engine.answer CONFIG "QUESTION" [--json] [--verbose]

``Engine.answer(question)`` retrieves a context bundle
(:class:`~ragdoll.engine.retrieval.Retriever`), renders the prompt with the
shared builder (:func:`ragdoll.context.build_messages`, byte-identical to
training) and returns the model's answer with its citations checked against
what the model was shown. The model is any ``chat`` callable returning a
:class:`~ragdoll.backends.gguf.Completion`; the CLI loads the ``[inference]``
GGUF. No query planning by the model yet: retrieval runs once per question
(model-driven queries are Planned, ROADMAP phase 3/4).

The CLI takes a ``kind = "engine"`` config, writes nothing to ``runs/`` and
prints the answer (or, with ``--json``, the answer, citations and retrieval
trace). Exit status: 0 answered, 2 config, graph, store or model error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import Completion
from ragdoll.context import build_messages, extract_citations
from ragdoll.engine.retrieval import Retrieval, Retriever

ChatFn = Callable[[list[dict[str, str]]], Completion]


@dataclass(frozen=True)
class EngineAnswer:
    question: str
    text: str
    #: Cited ids in order of first appearance.
    citations: tuple[str, ...]
    #: Cited ids that were not in the retrieved context.
    invalid_citations: tuple[str, ...]
    retrieval: Retrieval
    completion: Completion

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.text,
            "citations": list(self.citations),
            "invalid_citations": list(self.invalid_citations),
            "reasoning": self.completion.reasoning,
            "prompt_tokens": self.completion.prompt_tokens,
            "completion_tokens": self.completion.completion_tokens,
            "finish_reason": self.completion.finish_reason,
            "retrieval": self.retrieval.to_dict(),
        }


class Engine:
    """Retrieval plus model: one :meth:`answer` per question."""

    def __init__(self, retriever: Retriever, chat: ChatFn) -> None:
        self.retriever = retriever
        self.chat = chat

    def answer(self, question: str) -> EngineAnswer:
        question = question.strip()
        if not question:
            raise ValueError("empty question")
        retrieval = self.retriever.retrieve(question)
        completion = self.chat(build_messages(question, retrieval.bundle))
        citations = tuple(dict.fromkeys(extract_citations(completion.text)))
        citable = retrieval.bundle.citable_ids()
        return EngineAnswer(
            question=question,
            text=completion.text,
            citations=citations,
            invalid_citations=tuple(c for c in citations if c not in citable),
            retrieval=retrieval,
            completion=completion,
        )


def main(argv: list[str] | None = None) -> int:
    from ragdoll.backends.gguf import BackendUnavailableError, GGUFModel, ModelLoadError
    from ragdoll.config import ConfigError, load_run_config
    from ragdoll.engine.ingest import IngestError, build_engine_kg
    from ragdoll.engine.session import open_store
    from ragdoll.engine.store import GraphStoreError
    from ragdoll.paths import REPO_ROOT

    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.answer",
        description="Answer a question from the knowledge graph with the local model.",
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config)
        if config.engine is None:
            raise ConfigError("answering needs an [engine] section")
        kg = build_engine_kg(config.engine, root=REPO_ROOT)
        with (
            GGUFModel(config.inference, seed=config.seed, verbose=args.verbose) as model,
            open_store(config.engine, kg) as store,
        ):
            retriever = Retriever(store, config.retrieval, count_tokens=model.count_tokens)
            result = Engine(retriever, model.chat).answer(args.question)
    except (
        ConfigError,
        IngestError,
        GraphStoreError,
        ModelLoadError,
        BackendUnavailableError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.text)
        print(f"\ncontext: {', '.join(result.retrieval.items) or '(none)'}")
        if result.invalid_citations:
            print(f"citations not in the context: {', '.join(result.invalid_citations)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
