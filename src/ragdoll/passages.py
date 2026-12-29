"""Cut a long document into passages that know where they stand (shared).

A book chunked like a note loses what a reader always has: the chapter, the
place on the page and the order of events. :func:`positioned_graph` turns
documents into chunks whose :class:`~ragdoll.knowledge.Place` records the
section and the line numbers in the file, so an answer can say where it was
found, and two passages that disagree can be put in order.

- A section starts at a Markdown heading or at a line ``Chapter IV.`` /
  ``CHAPTER 4: Title`` that follows a blank line (the title may stand on the next
  line). A heading without text before the next one is a table of contents
  entry or a parent heading and is dropped.
- A passage never crosses a section. Paragraphs are packed up to ``chunk_words``;
  a longer paragraph is cut at sentence ends.
- The header and the licence that Project Gutenberg adds around a book are left out
  (the lines still count, so a line number is the one an editor shows).

The engine (``[engine] positions``, ``ragdoll.engine.ingest``) and the question
set builder (``ragdoll.dataset.questions``) both call this, so a passage has the
same id in both.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ragdoll.knowledge import Chunk, KnowledgeGraph, KnowledgeGraphError, Place, Source

#: Bump when the same file gives other passages (ids and gold citations move).
PASSAGES_VERSION = "1"

_MARKDOWN_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_CHAPTER_RE = re.compile(r"^\s{0,3}(chapter\s+([ivxlc]+|\d+)\b[.:]?)\s*(.*)$", re.IGNORECASE)
_GUTENBERG_START = "*** START OF"
_GUTENBERG_END = "*** END OF"
_TITLE_RE = re.compile(r"^Title:\s*(\S.*)$")
_SENTENCE_RE = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)_]))(?<!\bMr\.)(?<!\bMrs\.)(?<!\bDr\.)(?<!\bSt\.)"
    r"\s+(?=[A-Z0-9\"'“‘(_])"
)
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class PassageError(ValueError):
    """A document cannot be read or holds no text."""


@dataclass
class _Section:
    title: str | None = None
    chapter: int | None = None
    #: Paragraphs as ``(word, line number)`` lists.
    paragraphs: list[list[tuple[str, int]]] = field(default_factory=list)


def slug(text: str, max_length: int = 40) -> str:
    """Lower-case id fragment: letters and digits joined by ``-``."""
    value = _SLUG_RE.sub("-", text.lower()).strip("-")[:max_length].strip("-")
    return value or "doc"


def chapter_number(text: str) -> int | None:
    """``4`` for ``4`` and ``IV``; ``None`` for letters that are no Roman numeral."""
    if text.isdigit():
        return int(text)
    values = [_ROMAN[c] for c in text.lower()]
    pairs = zip(values, [*values[1:], 0], strict=True)
    total = sum(-v if v < after else v for v, after in pairs)
    return total if _to_roman(total) == text.lower() else None


def _to_roman(number: int) -> str:
    steps = ((100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"))
    out = ""
    for value, letters in (*steps, (4, "iv"), (1, "i")):
        while number >= value:
            out, number = out + letters, number - value
    return out


def _body(lines: Sequence[str]) -> tuple[int, int, str | None]:
    """Range of the document's own lines, and the title a Gutenberg header gives."""
    start, end, title = 0, len(lines), None
    for i, line in enumerate(lines):
        if line.startswith(_GUTENBERG_START):
            start = i + 1
            named = (_TITLE_RE.match(before) for before in lines[:i])
            title = next((m[1].strip() for m in named if m), None)
        elif line.startswith(_GUTENBERG_END):
            end = i
            break
    return start, end, title


def _sections(lines: Sequence[str], start: int, end: int) -> list[_Section]:
    sections = [_Section()]
    current: list[tuple[str, int]] = []

    def flush() -> None:
        if current:
            sections[-1].paragraphs.append(list(current))
            current.clear()

    i, after_break = start, True
    while i < end:
        line = lines[i]
        markdown = _MARKDOWN_RE.match(line)
        named = _CHAPTER_RE.match(markdown[1] if markdown else line)
        number = chapter_number(named[2]) if named else None
        if markdown and markdown[1]:
            flush()
            sections.append(_Section(" ".join(markdown[1].split()), number))
            after_break = True
        elif named and number is not None and after_break:
            title = named[3]
            if not title and i + 1 < end and lines[i + 1].strip():
                i += 1
                title = lines[i]
            flush()
            sections.append(_Section(" ".join(f"{named[1]} {title}".split()), number))
            after_break = True
        elif line.strip():
            current.extend((word, i + 1) for word in line.split())
            after_break = False
        else:
            flush()
            after_break = True
        i += 1
    flush()
    return [s for s in sections if s.paragraphs]


def _pieces(paragraph: list[tuple[str, int]], max_words: int) -> list[list[tuple[str, int]]]:
    """The paragraph, or its sentences packed up to ``max_words`` words."""
    if len(paragraph) <= max_words:
        return [paragraph]
    pieces: list[list[tuple[str, int]]] = [[]]
    at = 0
    for sentence in _SENTENCE_RE.split(" ".join(word for word, _ in paragraph)):
        words = paragraph[at : at + len(sentence.split())]
        at += len(words)
        if pieces[-1] and len(pieces[-1]) + len(words) > max_words:
            pieces.append([])
        while len(words) > max_words:
            pieces[-1].extend(words[:max_words])
            words = words[max_words:]
            pieces.append([])
        pieces[-1].extend(words)
    return [p for p in pieces if p]


def passages(text: str, chunk_words: int) -> tuple[str | None, list[tuple[Place, str]]]:
    """The title a Gutenberg header names (else ``None``) and the passages in order."""
    lines = text.splitlines()
    start, end, title = _body(lines)
    found: list[tuple[Place, str]] = []
    for section in _sections(lines, start, end):
        packed: list[list[tuple[str, int]]] = [[]]
        for paragraph in section.paragraphs:
            for piece in _pieces(paragraph, chunk_words):
                if packed[-1] and len(packed[-1]) + len(piece) > chunk_words:
                    packed.append([])
                packed[-1].extend(piece)
        for words in packed:
            place = Place(words[0][1], words[-1][1], section.title, section.chapter)
            found.append((place, " ".join(word for word, _ in words)))
    return title, found


def positioned_graph(
    files: Sequence[Path],
    *,
    licence: str,
    chunk_words: int,
    kg_id: str = "documents",
    root: Path | None = None,
) -> KnowledgeGraph:
    """One source per file and its passages: ``doc-<stem>`` and ``doc-<stem>.cNNN``.

    ``root`` makes source URIs relative; without it the file name is used.
    """
    sources: list[Source] = []
    chunks: list[Chunk] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise PassageError(f"{path}: cannot read as UTF-8 text: {exc}") from exc
        title, found = passages(text, chunk_words)
        if not found:
            raise PassageError(f"{path}: the document has no text")
        if title is None:
            heading = next((m[1] for m in map(_MARKDOWN_RE.match, text.splitlines()) if m), None)
            title = heading or path.name
        inside = root is not None and path.resolve().is_relative_to(root.resolve())
        uri = path.resolve().relative_to(root.resolve()).as_posix() if inside else path.name
        source_id = f"doc-{slug(path.stem)}"
        sources.append(Source(id=source_id, title=title, licence=licence, uri=uri))
        chunks.extend(
            Chunk(f"{source_id}.c{i:03d}", source_id, piece, place)
            for i, (place, piece) in enumerate(found, 1)
        )
    try:
        return KnowledgeGraph(id=kg_id, version="1", sources=tuple(sources), chunks=tuple(chunks))
    except KnowledgeGraphError as exc:
        raise PassageError(f"the documents form an invalid graph: {exc}") from exc
