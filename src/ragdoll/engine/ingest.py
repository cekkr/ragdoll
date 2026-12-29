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

Procedures are extracted by rule (:func:`extract_procedures`): a section whose
heading starts with ``Procedure:`` becomes a :class:`~ragdoll.knowledge.Procedure`
``doc-<stem>.p<NN>`` named by the rest of the heading, instead of chunks. Its
numbered list (``1.`` or ``1)``, numbered from 1 without gaps; indented lines
continue an item) gives the steps ``doc-<stem>.p<NN>.s<NN>``; a paragraph
``Before you start: a; b.`` gives the preconditions; other paragraphs of the
section stay text and are chunked. A step continues with the next one unless
it ends with control sentences in the form :func:`ragdoll.dataset.synthetic.procedure_answer`
writes: ``If <condition>, go to step N.`` (several, or ``Then: if …, go to step
N; if …, go to step M.``; ``Otherwise, go to step N.`` is the condition
``otherwise``), ``Then go to step N.`` (a jump), ``The procedure ends here.``.
The last step ends the procedure. A malformed section is an error naming the
file and the heading. Entity and fact extraction needs a teacher LLM and is
Planned (see ROADMAP.md, phase 1).

With ``[engine] positions`` documents are cut by :mod:`ragdoll.passages` instead:
every chunk records its section and lines, and ``Procedure:`` sections stay text.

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
from ragdoll.knowledge import (
    Chunk,
    KnowledgeGraph,
    KnowledgeGraphError,
    Procedure,
    Source,
    Step,
    Transition,
    load_kg,
)
from ragdoll.passages import PassageError, positioned_graph, slug
from ragdoll.pitfalls import catalogue_problems
from ragdoll.runs import latest_run

#: File suffixes ingested from a directory.
DOCUMENT_SUFFIXES = (".md", ".markdown", ".txt")

KG_FILE = "kg.json"
REPORT_FILE = "ingest.json"

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_PROCEDURE_RE = re.compile(r"^procedure:\s*(?P<name>\S.*)$", re.IGNORECASE)
_ITEM_RE = re.compile(r"^\s{0,3}(?P<n>\d+)[.)]\s+(?P<text>.*)$")
_PRECONDITIONS_RE = re.compile(r"^before you start:\s*(?P<list>.+)$", re.IGNORECASE)
_GOTO_RE = re.compile(
    r"^(?:if\s+(?P<when>.+?),|(?P<otherwise>otherwise),?)?\s*go to step (?P<n>\d+)$",
    re.IGNORECASE,
)
_END_SENTENCE = "the procedure ends here."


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


def _control(sentence: str) -> list[tuple[str | None, int]] | None:
    """``[(condition, step number)]`` of a control sentence, ``[]`` for an end, else ``None``."""
    text = " ".join(sentence.split())
    if text.lower() == _END_SENTENCE:
        return []
    body = re.sub(r"^then:?\s*", "", text, flags=re.IGNORECASE).rstrip(".")
    found = []
    for part in body.split(";"):
        match = _GOTO_RE.match(part.strip())
        if match is None:
            return None
        when = "otherwise" if match["otherwise"] else match["when"]
        found.append((when, int(match["n"])))
    return found


def _step(number: int, text: str, count: int, where: str) -> tuple[str, list | None]:
    """Step text without its trailing control sentences, and its transitions.

    Transitions are ``None`` (continue with the next step), ``[]`` (end) or
    ``[(condition, number), ...]``.
    """
    sentences = _SENTENCE_RE.split(" ".join(text.split()))
    controls: list[tuple[str | None, int]] = []
    ends = False
    while len(sentences) > 1 and (found := _control(sentences[-1])) is not None:
        sentences.pop()
        if found:
            controls[:0] = found
        else:
            ends = True
    if ends and controls:
        raise IngestError(f"{where}: step {number} both ends and goes on")
    for _when, target in controls:
        if not 1 <= target <= count or target == number:
            raise IngestError(f"{where}: step {number} goes to step {target}, which is not valid")
    conditional = [c for c in controls if c[0] is not None]
    if conditional and len(conditional) != len(controls):
        raise IngestError(f"{where}: step {number} mixes conditional and plain jumps")
    if ends:
        return " ".join(sentences), []
    return " ".join(sentences), controls or None


def _section(
    lines: Sequence[str],
) -> tuple[list[tuple[int, list[str]]], list[str], list[str]]:
    """Numbered items, preconditions and other paragraphs of a procedure section."""
    items: list[tuple[int, list[str]]] = []
    paragraphs_: list[list[str]] = [[]]
    in_item = False
    for line in lines:
        item = _ITEM_RE.match(line)
        if item:
            items.append((int(item["n"]), [item["text"]]))
            in_item = True
            paragraphs_.append([])
        elif not line.strip():
            in_item = False
            paragraphs_.append([])
        elif items and (in_item or line.startswith((" ", "\t"))):
            items[-1][1].append(line.strip())
            in_item = True
        else:
            paragraphs_[-1].append(line)
    preconditions: list[str] = []
    prose: list[str] = []
    for paragraph in paragraphs_:
        joined = " ".join(" ".join(paragraph).split())
        if not joined:
            continue
        pre = _PRECONDITIONS_RE.match(joined)
        if pre:
            preconditions.extend(p.strip().rstrip(".") for p in pre["list"].split(";") if p.strip())
        else:
            prose.append(joined)
    return items, preconditions, prose


def extract_procedures(text: str, source_id: str, where: str) -> tuple[list[Procedure], str]:
    """Procedures of the ``Procedure:`` sections of ``text``, and the text left to chunk."""
    lines = text.splitlines()
    kept: list[str] = []
    procedures: list[Procedure] = []
    i = 0
    while i < len(lines):
        heading = _HEADING_RE.match(lines[i])
        match = _PROCEDURE_RE.match(heading.group(1)) if heading else None
        if match is None:
            kept.append(lines[i])
            i += 1
            continue
        name = " ".join(match["name"].split())
        section_where = f"{where}: procedure {name!r}"
        j = i + 1
        while j < len(lines) and not _HEADING_RE.match(lines[j]):
            j += 1
        items, preconditions, prose = _section(lines[i + 1 : j])
        if not items:
            raise IngestError(f"{section_where}: no numbered steps")
        numbers = [n for n, _ in items]
        if numbers != list(range(1, len(items) + 1)):
            raise IngestError(f"{section_where}: steps must be numbered 1 to {len(items)}")
        proc_id = f"{source_id}.p{len(procedures) + 1:02d}"
        step_ids = [f"{proc_id}.s{n:02d}" for n in numbers]
        steps = []
        for n, parts in items:
            step_text, controls = _step(n, " ".join(parts), len(items), section_where)
            if not step_text:
                raise IngestError(f"{section_where}: step {n} has no text")
            if controls is None:
                transitions = (Transition(step_ids[n]),) if n < len(items) else ()
            else:
                transitions = tuple(Transition(step_ids[t - 1], w) for w, t in controls)
            steps.append(Step(id=step_ids[n - 1], text=step_text, next=transitions))
        procedures.append(
            Procedure(
                id=proc_id,
                name=name,
                steps=tuple(steps),
                sources=(source_id,),
                preconditions=tuple(preconditions),
            )
        )
        if prose:
            kept.extend([f"## {name}", "", *(f"{p}\n" for p in prose)])
        i = j
    return procedures, "\n".join(kept)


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
    procedures: list[Procedure] = []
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
        found, rest = extract_procedures(text, source_id, str(path))
        procedures.extend(found)
        pieces = chunk_text(rest, chunk_words, title=title)
        if not pieces and not found:
            raise IngestError(f"{path}: the document has no text")
        chunks.extend(
            Chunk(id=f"{source_id}.c{i:03d}", source=source_id, text=piece)
            for i, piece in enumerate(pieces, 1)
        )
    try:
        return KnowledgeGraph(
            id=kg_id,
            version="1",
            sources=tuple(sources),
            procedures=tuple(procedures),
            chunks=tuple(chunks),
        )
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
    """The engine's graph: ``kg_path`` or ``kg_run`` (if any), the ingested ``documents`` and the
    ``pitfalls`` catalogues (each checked with :func:`ragdoll.pitfalls.catalogue_problems`)."""
    graphs: list[KnowledgeGraph] = []
    if settings.kg_path is not None:
        try:
            graphs.append(load_kg(settings.kg_path))
        except (OSError, KnowledgeGraphError) as exc:
            raise IngestError(f"{settings.kg_path}: {exc}") from exc
    if settings.kg_run is not None:
        run = latest_run("engine", settings.kg_run)
        if run is None or not (run / KG_FILE).is_file():
            raise IngestError(f"no engine run named {settings.kg_run!r} with a {KG_FILE}")
        try:
            graphs.append(load_kg(run / KG_FILE))
        except (OSError, KnowledgeGraphError) as exc:
            raise IngestError(f"{run / KG_FILE}: {exc}") from exc
    if settings.documents and settings.positions:
        try:
            placed = positioned_graph(
                document_files(settings.documents),
                licence=settings.document_licence or "",
                chunk_words=settings.chunk_words,
                root=root,
            )
        except PassageError as exc:
            raise IngestError(str(exc)) from exc
        graphs.append(placed)
    elif settings.documents:
        graphs.append(
            documents_to_kg(
                document_files(settings.documents),
                licence=settings.document_licence or "",
                chunk_words=settings.chunk_words,
                root=root,
            )
        )
    for path in settings.pitfalls:
        try:
            catalogue = load_kg(path)
        except (OSError, KnowledgeGraphError) as exc:
            raise IngestError(f"{path}: {exc}") from exc
        problems = catalogue_problems(catalogue)
        if problems:
            raise IngestError(f"{path}: not a sound pitfall catalogue: {'; '.join(problems)}")
        graphs.append(catalogue)
    assert graphs  # EngineConfig requires one of them
    kg = graphs[0]
    for extra in graphs[1:]:
        kg = merge_graphs(kg, extra)
    return kg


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
        with open_store(config.engine, kg, config.retrieval, workdir=run_dir) as store:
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
