"""Read documents in order and note the situation at each point.

``python -m ragdoll.engine.reading CONFIG`` (``[reading]``, ``[engine] positions``).
A passage on its own does not say where the story stands: "he was captain now"
means something else in chapter 5 than in chapter 15. The local model reads the
passages from first to last. At each step it sees the next few and its own last
note, and writes a new note as JSON (:data:`READING_GRAMMAR`): the place, who is
there, what happens, and what is true for now but may change. The note becomes
the ``state`` of the chunks it has just read (``ragdoll.knowledge.Chunk``), which
search finds and the context shows, marked as "at this point".

A note is the model's text, not the document's. Code checks each part: names and
numbers must occur in the passage or in the last accepted note
(``ragdoll.grounding.unsupported``). A refused place or list of people keeps its
last value, anything else refused is left out. That does not prove a note right.

A step never sees later text, so no state gives away what happens next.

Writes ``kg.json`` (load it with ``[engine] kg_run``), ``reading.jsonl`` (one line per
step: prompt, reply, note, what was refused) and ``reading.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ragdoll.config import (
    ConfigError,
    ReadingConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.engine.ingest import KG_FILE, IngestError, build_engine_kg
from ragdoll.grounding import GROUNDING_VERSION, unsupported
from ragdoll.knowledge import Chunk, KnowledgeGraph, save_kg
from ragdoll.paths import REPO_ROOT
from ragdoll.runs import create_run_dir, write_json

#: Version of the prompt, the note format and its checks.
READING_VERSION = "1"
STEPS_FILE = "reading.jsonl"
REPORT_FILE = "reading.json"

READING_SYSTEM_PROMPT = (
    "You read a document from start to end and keep a short note of the situation. "
    "You get your last note and the next passage. Reply with the note as it stands at the "
    "end of this passage, as one JSON object:\n"
    '"place": where the scene is now;\n'
    '"present": the names of those who are in the scene now;\n'
    '"happening": one sentence on what happens in this passage;\n'
    '"for_now": up to three short sentences on what is true at this point but may change '
    "later, such as who leads, who is captured or hurt, who has an object, or what somebody "
    "wrongly believes. Keep an earlier one only while it is still true.\n"
    "Use only names and facts from the passage and your last note. Do not use what you "
    "remember about the document from elsewhere."
)

READING_GRAMMAR = r"""
root ::= "{\"place\": " short ", \"present\": [" (name (", " name){0,9})? "], \"happening\": " long ", \"for_now\": [" (mid (", " mid){0,2})? "]}"
short ::= "\"" char{1,80} "\""
name ::= "\"" char{1,40} "\""
mid ::= "\"" char{1,120} "\""
long ::= "\"" char{1,220} "\""
char ::= [^"\\\x00-\x1f]
"""


@dataclasses.dataclass(frozen=True)
class Note:
    place: str = ""
    present: tuple[str, ...] = ()
    happening: str = ""
    for_now: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)

    def text(self) -> str:
        """The note as the one line a context shows."""
        parts = [
            f"in {self.place}" if self.place else "",
            f"with {', '.join(self.present)}" if self.present else "",
            self.happening.rstrip("."),
            *(f.rstrip(".") for f in self.for_now),
        ]
        return "; ".join(" ".join(p.split()) for p in parts if p.strip())


def steps(kg: KnowledgeGraph, passage_words: int) -> Iterator[list[Chunk]]:
    """Consecutive chunks of one section, up to ``passage_words`` words together."""
    group: list[Chunk] = []
    size = 0
    for chunk in kg.chunks:
        words = len(chunk.text.split())
        moved = bool(group) and _section(group[-1]) != _section(chunk)
        if group and (moved or size + words > passage_words):
            yield group
            group, size = [], 0
        group.append(chunk)
        size += words
    if group:
        yield group


def _section(chunk: Chunk) -> tuple[str, str | None]:
    return chunk.source, chunk.place.section if chunk.place else None


def _where(group: list[Chunk]) -> str | None:
    first, last = group[0].place, group[-1].place
    if first is None or last is None:
        return None
    return dataclasses.replace(first, last_line=last.last_line).label()


def reading_messages(title: str, chunks: Iterable[Chunk], last: Note) -> list[dict[str, str]]:
    chunks = list(chunks)
    section = _section(chunks[0])[1]
    user = (
        f"Document: {title}{f', {section}' if section else ''}\n\n"
        f"Last note:\n{last.to_json()}\n\n"
        "Passage:\n" + "\n".join(c.text for c in chunks)
    )
    return [
        {"role": "system", "content": READING_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_note(text: str) -> Note | None:
    """The note of a reply, or ``None`` when it is cut off or malformed."""
    try:
        data = json.loads(text)
        note = Note(
            data["place"], tuple(data["present"]), data["happening"], tuple(data["for_now"])
        )
    except (ValueError, KeyError, TypeError):
        return None
    texts = (note.place, *note.present, note.happening, *note.for_now)
    return note if all(isinstance(t, str) for t in texts) else None


def check_note(note: Note, last: Note, seen: str) -> tuple[Note, list[str]]:
    """``note`` without parts that name something neither ``seen`` nor ``last`` holds."""
    allowed = f"{seen} {last.text()}"
    refused: list[str] = []

    def ok(what: str, text: str) -> bool:
        missing = unsupported(text, allowed)
        if missing:
            refused.append(f"{what}: {', '.join(missing)}")
        return bool(text.strip()) and not missing

    present = tuple(dict.fromkeys(p for p in note.present if ok("present", p)))
    return (
        Note(
            place=note.place if ok("place", note.place) else last.place,
            present=present or (last.present if note.present else ()),
            happening=note.happening if ok("happening", note.happening) else "",
            for_now=tuple(dict.fromkeys(f for f in note.for_now if ok("for_now", f))),
        ),
        refused,
    )


def read(
    kg: KnowledgeGraph,
    chat: Callable[..., Any],
    settings: ReadingConfig,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[KnowledgeGraph, dict[str, Any]]:
    """``kg`` with the state noted for each chunk, and a summary."""
    titles = {s.id: s.title for s in kg.sources}
    states: dict[str, str] = {}
    last, source = Note(), None
    counts = {"steps": 0, "malformed": 0, "refused_parts": 0}
    for number, group in enumerate(steps(kg, settings.passage_words), 1):
        if settings.limit is not None and number > settings.limit:
            break
        if group[0].source != source:
            last, source = Note(), group[0].source
        title = titles[group[0].source]
        messages = reading_messages(title, group, last)
        started = time.perf_counter()
        completion = chat(messages, max_tokens=settings.max_tokens, grammar=READING_GRAMMAR)
        note = parse_note(completion.text)
        refused: list[str] = []
        if note is None:
            counts["malformed"] += 1
        else:
            seen = " ".join([title, _section(group[0])[1] or "", *(c.text for c in group)])
            last, refused = check_note(note, last, seen)
            if last.text():
                states.update({c.id: last.text() for c in group})
        counts["steps"] += 1
        counts["refused_parts"] += len(refused)
        if on_step is not None:
            on_step(
                {
                    "step": number,
                    "chunks": [c.id for c in group],
                    "place": _where(group),
                    "reply": completion.text,
                    "malformed": note is None,
                    "refused": refused,
                    "state": last.text() if note is not None else None,
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                    "seconds": round(time.perf_counter() - started, 3),
                }
            )
    chunks = tuple(dataclasses.replace(c, state=states.get(c.id)) for c in kg.chunks)
    noted = dataclasses.replace(kg, version=f"{kg.version}+reading", chunks=chunks)
    return noted, {**counts, "chunks": len(chunks), "chunks_with_state": len(states)}


def run(config: RunConfig, *, chat: Callable[..., Any] | None = None) -> Path:
    """Read as configured; ``chat`` replaces the model (tests)."""
    if config.reading is None or config.engine is None:
        raise ConfigError('reading needs kind = "engine", [engine] and [reading]')
    from ragdoll.backends.gguf import GGUFModel

    kg = build_engine_kg(config.engine, root=REPO_ROOT)
    model = None
    if chat is None:
        model = GGUFModel(config.inference, seed=config.seed)
        chat = model.chat
    try:
        run_dir = create_run_dir(config)
        with (run_dir / STEPS_FILE).open("w", encoding="utf-8") as out:

            def save(step: dict[str, Any]) -> None:
                out.write(json.dumps(step, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{step['step']}] {step['place']}: {step['state']}", flush=True)

            noted, summary = read(kg, chat, config.reading, save)
    finally:
        if model is not None:
            model.close()
    save_kg(noted, run_dir / KG_FILE)
    write_json(
        run_dir / REPORT_FILE,
        {
            "version": READING_VERSION,
            "grounding": GROUNDING_VERSION,
            "model": str(config.inference.resolved_gguf_path()),
            "content_hash": noted.content_hash(),
            **summary,
        },
    )
    print(f"{summary}\ngraph: {run_dir / KG_FILE}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    from ragdoll.backends.gguf import BackendUnavailableError, ModelLoadError

    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.reading",
        description="Read documents in order with the local model and note each passage's state.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run(load_run_config(args.config, args.overrides))
    except (ConfigError, IngestError, BackendUnavailableError, ModelLoadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
