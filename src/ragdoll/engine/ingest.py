"""Ingest documents into the knowledge graph, and assemble the engine's graph.

    python -m ragdoll.engine.ingest CONFIG     # e.g. configs/toy-engine.toml

Documents (Markdown or plain text) become one :class:`~ragdoll.knowledge.Source`
each and a sequence of :class:`~ragdoll.knowledge.Chunk` nodes. Chunking packs
whole paragraphs up to ``chunk_words`` words; a longer paragraph is split at
sentence ends, and only a single over-long sentence is cut between words.
Chunk text is whitespace-normalized (one line), because the context serializer
renders each chunk on one line.

Ids are stable for unchanged inputs: ``doc-<file stem>`` for the source and
``doc-<file stem>.c<NNN>`` for its chunks, so citations survive a re-ingest.
Entity and fact extraction from documents needs a teacher LLM and is Planned
(see ROADMAP.md, phase 1); ingestion today adds retrievable text only.

The CLI builds the engine's graph (``[engine] kg_path`` plus ``documents``),
writes it with a report into ``runs/engine/<UTC>-<name>/`` (``kg.json``,
``ingest.json``) and loads it into the configured store. Exit status: 0 done,
2 config, input or store error.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from ragdoll.config import ConfigError, EngineConfig, add_override_argument, load_run_config
from ragdoll.knowledge import Chunk, KnowledgeGraph, KnowledgeGraphError, Source, load_kg

#: File suffixes ingested from a directory.
DOCUMENT_SUFFIXES = (".md", ".markdown", ".txt")

KG_FILE = "kg.json"
REPORT_FILE = "ingest.json"

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class IngestError(ValueError):
    """A document is missing, unreadable or yields an invalid graph."""


def document_files(paths: Sequence[Path]) -> list[Path]:
    """Expand directories (non-recursive, sorted) and check every file exists."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if p.suffix.lower() in DOCUMENT_SUFFIXES)
            if not found:
                raise IngestError(f"{path}: no {'/'.join(DOCUMENT_SUFFIXES)} files")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise IngestError(f"{path}: no such file or directory")
    if len(set(files)) != len(files):
        raise IngestError("a document is listed twice")
    return files


def slug(text: str, max_length: int = 40) -> str:
    """Lower-case id fragment: letters and digits joined by ``-``."""
    value = _SLUG_RE.sub("-", text.lower()).strip("-")[:max_length].strip("-")
    return value or "doc"


def document_title(path: Path, text: str) -> str:
    """The first Markdown heading, else the file name."""
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match and match.group(1):
            return match.group(1)
        if line.strip():
            break
    return path.name


def _blocks(text: str) -> list[tuple[str, bool]]:
    """``(text, is_heading)`` for every blank-line separated block, whitespace collapsed."""
    blocks: list[tuple[str, bool]] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            blocks.append((" ".join(" ".join(current).split()), False))
            current.clear()

    for line in text.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            if heading.group(1):
                blocks.append((" ".join(heading.group(1).split()), True))
        elif line.strip():
            current.append(line.strip())
        else:
            flush()
    flush()
    return blocks


def paragraphs(text: str) -> list[str]:
    """Blank-line separated blocks, whitespace collapsed; headings are their own block."""
    return [block for block, _ in _blocks(text)]


def _pieces(paragraph: str, max_words: int) -> list[str]:
    """A paragraph as pieces of at most ``max_words`` words, cut at sentence ends."""
    if len(paragraph.split()) <= max_words:
        return [paragraph]
    pieces: list[str] = []
    for sentence in _SENTENCE_RE.split(paragraph):
        words = sentence.split()
        while len(words) > max_words:
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if words:
            pieces.append(" ".join(words))
    return pieces


def chunk_text(text: str, max_words: int, *, title: str | None = None) -> list[str]:
    """Pack paragraphs (or their sentence pieces) into chunks of at most ``max_words`` words.

    A heading is never left as the last block of a chunk: it starts the next one.
    The first heading is dropped when it equals ``title`` (the serializer
    already names the source of every chunk).
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    blocks = _blocks(text)
    if title is not None and blocks and blocks[0] == (" ".join(title.split()), True):
        blocks = blocks[1:]
    chunks: list[str] = []
    current: list[tuple[str, bool]] = []
    for block, is_heading in blocks:
        for piece in _pieces(block, max_words):
            size = sum(len(c.split()) for c, _ in current)
            if current and size + len(piece.split()) > max_words:
                carry = [current.pop()] if current[-1][1] else []
                if current:
                    chunks.append(" ".join(c for c, _ in current))
                current = carry
            current.append((piece, is_heading))
    if current:
        chunks.append(" ".join(c for c, _ in current))
    return chunks


def documents_to_kg(
    files: Sequence[Path],
    *,
    licence: str,
    chunk_words: int,
    kg_id: str = "documents",
    root: Path | None = None,
) -> KnowledgeGraph:
    """One source per file and its chunks, as a knowledge graph.

    ``root`` makes source URIs relative (``doc/<path>``); otherwise the file
    name is used, so a graph never records absolute local paths.
    """
    sources: list[Source] = []
    chunks: list[Chunk] = []
    used: set[str] = set()
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise IngestError(f"{path}: cannot read as UTF-8 text: {exc}") from exc
        base = f"doc-{slug(path.stem)}"
        source_id, n = base, 2
        while source_id in used:
            source_id, n = f"{base}-{n}", n + 1
        used.add(source_id)
        try:
            uri = path.resolve().relative_to(root.resolve()).as_posix() if root else path.name
        except ValueError:
            uri = path.name
        title = document_title(path, text)
        sources.append(Source(id=source_id, title=title, licence=licence, uri=uri))
        pieces = chunk_text(text, chunk_words, title=title)
        if not pieces:
            raise IngestError(f"{path}: the document has no text")
        chunks.extend(
            Chunk(id=f"{source_id}.c{i:03d}", source=source_id, text=piece)
            for i, piece in enumerate(pieces, 1)
        )
    try:
        return KnowledgeGraph(id=kg_id, version="1", sources=tuple(sources), chunks=tuple(chunks))
    except KnowledgeGraphError as exc:
        raise IngestError(f"ingested documents form an invalid graph: {exc}") from exc


def merge_graphs(base: KnowledgeGraph, extra: KnowledgeGraph) -> KnowledgeGraph:
    """``base`` plus every node of ``extra``; ids must not collide.

    The result keeps ``base``'s id; its version names what was added, e.g.
    ``1+documents.1a2b3c4d``, so the store's identity changes with the input.
    """
    try:
        return KnowledgeGraph(
            id=base.id,
            version=f"{base.version}+{extra.id}.{extra.content_hash()[:8]}",
            sources=base.sources + extra.sources,
            entities=base.entities + extra.entities,
            facts=base.facts + extra.facts,
            procedures=base.procedures + extra.procedures,
            chunks=base.chunks + extra.chunks,
        )
    except KnowledgeGraphError as exc:
        raise IngestError(f"cannot merge {extra.id!r} into {base.id!r}: {exc}") from exc


def build_engine_kg(settings: EngineConfig, *, root: Path | None = None) -> KnowledgeGraph:
    """The engine's graph: ``kg_path`` (if any) plus the ingested ``documents``."""
    base = None
    if settings.kg_path is not None:
        try:
            base = load_kg(settings.kg_path)
        except (OSError, KnowledgeGraphError) as exc:
            raise IngestError(f"{settings.kg_path}: {exc}") from exc
    if not settings.documents:
        assert base is not None  # EngineConfig requires kg_path or documents
        return base
    docs = documents_to_kg(
        document_files(settings.documents),
        licence=settings.document_licence or "",
        chunk_words=settings.chunk_words,
        root=root,
    )
    return docs if base is None else merge_graphs(base, docs)


def main(argv: list[str] | None = None) -> int:
    # Imported here: the store sessions pull in the backends.
    from ragdoll.engine.session import open_store
    from ragdoll.engine.store import GraphStoreError, kg_info
    from ragdoll.knowledge import save_kg
    from ragdoll.paths import REPO_ROOT
    from ragdoll.runs import create_run_dir, write_json

    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.ingest",
        description="Build the engine's knowledge graph and load it into the store.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        if config.engine is None:
            raise ConfigError("ingestion needs an [engine] section")
        kg = build_engine_kg(config.engine, root=REPO_ROOT)
        run_dir = create_run_dir(config)
        save_kg(kg, run_dir / KG_FILE)
        with open_store(config.engine, kg, workdir=run_dir) as store:
            info = store.info()
        report = {
            "store": config.engine.store,
            "kg": kg_info(kg).to_dict(),
            "stored": None if info is None else info.to_dict(),
            "documents": [str(p) for p in document_files(config.engine.documents)]
            if config.engine.documents
            else [],
        }
        write_json(run_dir / REPORT_FILE, report)
    except (ConfigError, IngestError, GraphStoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    counts = ", ".join(f"{n} {k}" for k, n in report["kg"]["counts"].items())
    print(f"ingested {kg.id} {kg.version}: {counts}")
    print(f"graph: {run_dir / KG_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
