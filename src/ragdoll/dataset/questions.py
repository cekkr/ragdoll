"""Written questions about one document, as evaluation records.

A question file is JSON Lines, one question a line::

    {"id": "pp-001", "split": "test", "kind": "fact", "question": "…", "answer": "…",
     "keys": [["seven", "7"]], "evidence": ["words copied from the document"]}

- ``evidence`` are short quotes, not line numbers: :func:`question_records` finds
  each one in the document, so a wrong quote stops the build and a passage's id
  follows from the text. The passages that hold them are the gold citations.
- ``keys`` are what a right answer must contain; each is a list of accepted
  forms, the first ones preferred. One form of each must occur in ``answer``.
- Without ``evidence`` the document does not answer the question: the record is
  ``not_in_graph`` and the right answer is the refusal.
- ``kind`` groups the results (``provenance.params["question_kind"]``).

The file is evaluation data: ``split`` is ``test`` or ``validation`` (settings may
be chosen on the latter), never ``train``.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from ragdoll.config import QuestionsConfig
from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite
from ragdoll.knowledge import Chunk, KnowledgeGraph
from ragdoll.passages import PASSAGES_VERSION, PassageError, positioned_graph
from ragdoll.paths import REPO_ROOT
from ragdoll.records import QUESTION_KIND, Provenance, Record

GENERATOR = "ragdoll.dataset.questions"
#: Bump when the same file gives other records.
GENERATOR_VERSION = "1"
KINDS = ("fact", "explain", "state", "change", "order", "infer", "none")
_FIELDS = {"id", "split", "kind", "question", "answer", "keys", "evidence"}


class QuestionError(ValueError):
    """The question file is malformed or does not match its document."""


def _flat(text: str) -> str:
    """Text for quote search: one space between words, typographic quotes made plain."""
    text = text.translate(str.maketrans("“”‘’", "\"\"''"))
    return re.sub(r"\s+", " ", text).strip()


class _Finder:
    """Finds quotes in the passages, also across a passage border."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.text = ""
        self.spans: list[tuple[int, int, str]] = []
        for chunk in kg.chunks:
            start = len(self.text)
            self.text += _flat(chunk.text) + " "
            self.spans.append((start, len(self.text) - 1, chunk.id))

    def find(self, quote: str) -> list[str]:
        wanted = _flat(quote)
        at = self.text.find(wanted)
        if not wanted or at < 0:
            raise QuestionError(f"quote not in the document: {quote!r}")
        if self.text.find(wanted, at + 1) >= 0:
            raise QuestionError(f"quote occurs more than once: {quote!r}")
        end = at + len(wanted)
        return [i for start, stop, i in self.spans if start < end and at < stop]


def _read(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{n}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise QuestionError(f"{where}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict) or set(row) != _FIELDS:
            raise QuestionError(f"{where}: a question has exactly the fields {sorted(_FIELDS)}")
        if row["split"] not in ("test", "validation") or row["kind"] not in KINDS:
            raise QuestionError(f"{where}: unknown split or kind")
        if (row["kind"] == "none") == bool(row["evidence"]):
            raise QuestionError(f"{where}: evidence is required, except for kind 'none'")
        rows.append(row)
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise QuestionError(f"{path}: no questions, or an id used twice")
    return rows


def _keys(row: dict[str, Any]) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    """The form of each key that the expected answer uses, and its other forms."""
    chosen: dict[str, list[str]] = {}
    for forms in row["keys"]:
        used = next((f for f in forms if _flat(f).lower() in _flat(row["answer"]).lower()), None)
        if used is None:
            raise QuestionError(f"{row['id']}: the answer holds none of {forms}")
        chosen[used] = [f for f in forms if f != used]
    return tuple(chosen), chosen


def question_records(
    settings: QuestionsConfig, *, distractors: int, seed: int
) -> tuple[list[Record], dict[str, Any], KnowledgeGraph]:
    """Records of every question, a source summary for the manifest, and the graph."""
    try:
        kg = positioned_graph(
            [settings.document],
            licence=settings.document_licence,
            chunk_words=settings.chunk_words,
            root=REPO_ROOT,
        )
        rows = _read(settings.path)
    except (OSError, PassageError) as exc:
        raise QuestionError(str(exc)) from exc
    finder = _Finder(kg)
    ids = [chunk.id for chunk in kg.chunks]
    licence = " AND ".join(sorted({settings.licence, settings.document_licence}))
    records = []
    for row in rows:
        try:
            gold = list(dict.fromkeys(i for q in row["evidence"] for i in finder.find(q)))
        except QuestionError as exc:
            raise QuestionError(f"{row['id']}: {exc}") from exc
        keys, aliases = _keys(row)
        rng = random.Random(f"{seed}:{row['id']}")
        rest = [i for i in ids if i not in gold]
        others = rng.sample(rest, min(distractors, len(rest)))
        shown = sorted([*gold, *others], key=ids.index)
        answerable = bool(gold)
        params: dict[str, Any] = {QUESTION_KIND: row["kind"]}
        if any(aliases.values()):
            params["key_aliases"] = {k: v for k, v in aliases.items() if v}
        places = [kg.node(i) for i in gold]
        assert all(isinstance(p, Chunk) and p.place for p in places)
        params["places"] = [p.place.label() for p in places]
        records.append(
            Record(
                id=row["id"],
                task_type=("multi_hop" if len(gold) > 1 else "fact_qa")
                if answerable
                else "not_in_graph",
                split=row["split"],
                group=row["id"],
                question=row["question"],
                answer=f"{row['answer']} {cite(*gold)}" if answerable else NOT_IN_CONTEXT,
                answerable=answerable,
                context=ContextBundle.from_graph(kg, shown),
                provenance=Provenance(
                    generator=GENERATOR,
                    generator_version=GENERATOR_VERSION,
                    source=f"{settings.path.name} on {kg.sources[0].title}",
                    licence=licence,
                    params=params,
                ),
                citations=tuple(gold),
                answer_keys=keys if answerable else (),
            )
        )
    summary = {
        "kind": "questions",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "passages_version": PASSAGES_VERSION,
        "chunk_words": settings.chunk_words,
        "records": len(records),
    }
    return records, summary, kg
