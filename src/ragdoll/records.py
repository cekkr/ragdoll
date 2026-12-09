"""Dataset record schema and JSONL storage (shared contract).

``ragdoll.dataset`` writes records with this module and ``ragdoll.finetune``
reads them with it; neither imports the other. A dataset is a directory of
JSON Lines files, one per split (``train.jsonl``, ``validation.jsonl``,
``test.jsonl``), plus ``manifest.json`` (see ragdoll.dataset.manifest).

Each record is one supervised example: a question, the retrieved context it
comes with (a :class:`ragdoll.context.ContextBundle`, stored as a subgraph so
the prompt is rendered by the shared serializer at training *and* inference
time), the reference answer, and what a grader needs (citations, answer keys,
procedure steps), plus provenance.

Schema version :data:`RECORD_SCHEMA_VERSION` = 1. Task types implemented so
far are in :data:`TASK_TYPES`; ``query_trace`` and ``conflicting`` are planned.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, ContextError, build_messages
from ragdoll.knowledge import ID_RE, KnowledgeGraphError

#: Version of the record layout. Bump it on incompatible changes.
RECORD_SCHEMA_VERSION = 1

#: Task types (see ROADMAP.md phase 1).
#:   fact_qa      one fact answers the question
#:   multi_hop    two or more linked facts are needed
#:   procedure    give the steps of a procedure in order
#:   unanswerable the context does not contain the answer; the model must say so
TASK_TYPES = ("fact_qa", "multi_hop", "procedure", "unanswerable")

SPLITS = ("train", "validation", "test")

#: Manifest file inside a dataset directory (written by ragdoll.dataset.manifest).
MANIFEST_FILE = "manifest.json"

_RECORD_KEYS = {
    "schema_version", "id", "task_type", "split", "group", "question", "answer", "answerable",
    "citations", "answer_keys", "steps", "context", "provenance",
}  # fmt: skip
_PROVENANCE_KEYS = {
    "generator", "generator_version", "source", "licence", "params", "teacher_model",
    "prompt_version",
}  # fmt: skip


class RecordError(ValueError):
    """A record violates the schema."""


@dataclass(frozen=True)
class Provenance:
    """Where a record comes from (AGENTS.md: provenance and reproducibility)."""

    #: Producing code, e.g. ``ragdoll.dataset.synthetic``.
    generator: str
    generator_version: str
    #: Input it was derived from, e.g. ``kg:toy-brennmoor@1#256a368ababd``.
    source: str
    #: Licence of the content (of the source; the most restrictive one if several).
    licence: str
    #: Generation parameters (JSON values only).
    params: Mapping[str, Any] = field(default_factory=dict)
    #: Teacher LLM id when one wrote or graded the record.
    teacher_model: str | None = None
    #: Version of the teacher prompt.
    prompt_version: str | None = None

    def __post_init__(self) -> None:
        for name in ("generator", "generator_version", "source", "licence"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise RecordError(f"provenance.{name} must be a non-empty string")
        try:
            json.dumps(self.params)
        except TypeError as exc:
            raise RecordError(f"provenance.params must be JSON values: {exc}") from exc


@dataclass(frozen=True)
class Record:
    id: str
    task_type: str
    split: str
    #: Leakage group: records sharing a group always land in the same split.
    group: str
    question: str
    #: Reference answer (the training target), citing ids as ``[id]``.
    answer: str
    answerable: bool
    #: Context the model sees with the question; ``None`` only for closed-book records.
    context: ContextBundle | None
    provenance: Provenance
    #: Ids a correct answer must cite.
    citations: tuple[str, ...] = ()
    #: Strings a correct answer must contain (case-insensitive), e.g. ``("42 kPa",)``.
    answer_keys: tuple[str, ...] = ()
    #: Procedure tasks: step ids in the order a correct answer gives them.
    steps: tuple[str, ...] = ()
    schema_version: int = RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise RecordError(f"record {self.id!r}: {message}")

        check(self.schema_version == RECORD_SCHEMA_VERSION, "unsupported schema_version")
        check(isinstance(self.id, str) and bool(ID_RE.fullmatch(self.id)), "invalid id")
        check(self.task_type in TASK_TYPES, f"task_type must be one of {TASK_TYPES}")
        check(self.split in SPLITS, f"split must be one of {SPLITS}")
        for name in ("group", "question", "answer"):
            value = getattr(self, name)
            check(isinstance(value, str) and bool(value.strip()), f"{name} must be non-empty")
        check(
            self.answerable == (self.task_type != "unanswerable"),
            "answerable must be false exactly for unanswerable records",
        )
        if not self.answerable:
            check(not self.citations and not self.steps, "unanswerable records cite nothing")
            check(self.answer == NOT_IN_CONTEXT, f"unanswerable answer must be {NOT_IN_CONTEXT!r}")
        else:
            check(bool(self.citations), "answerable records need citations")
        check((self.task_type == "procedure") == bool(self.steps), "steps only for procedures")
        if self.context is not None:
            missing = set(self.citations) - self.context.citable_ids()
            check(not missing, f"citations not in context: {sorted(missing)}")

    def prompt_messages(self, *, with_context: bool = True) -> list[dict[str, str]]:
        """Messages up to the question (shared prompt builder)."""
        return build_messages(self.question, self.context if with_context else None)

    def training_messages(self) -> list[dict[str, str]]:
        """Prompt messages plus the reference answer as the assistant turn."""
        return [*self.prompt_messages(), {"role": "assistant", "content": self.answer}]

    def to_dict(self) -> dict[str, Any]:
        p = self.provenance
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "task_type": self.task_type,
            "split": self.split,
            "group": self.group,
            "question": self.question,
            "answer": self.answer,
            "answerable": self.answerable,
            "citations": list(self.citations),
            "answer_keys": list(self.answer_keys),
            "steps": list(self.steps),
            "context": self.context.to_dict() if self.context is not None else None,
            "provenance": {
                "generator": p.generator,
                "generator_version": p.generator_version,
                "source": p.source,
                "licence": p.licence,
                "params": dict(p.params),
                "teacher_model": p.teacher_model,
                "prompt_version": p.prompt_version,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Record:
        if not isinstance(data, Mapping):
            raise RecordError("record must be a JSON object")
        unknown = set(data) - _RECORD_KEYS
        if unknown:
            raise RecordError(f"unknown record key(s): {', '.join(sorted(unknown))}")
        prov = data.get("provenance")
        if not isinstance(prov, Mapping) or set(prov) - _PROVENANCE_KEYS:
            raise RecordError("provenance must be an object with known keys only")
        try:
            context = data.get("context")
            return cls(
                schema_version=data.get("schema_version"),
                id=data["id"],
                task_type=data["task_type"],
                split=data["split"],
                group=data["group"],
                question=data["question"],
                answer=data["answer"],
                answerable=data["answerable"],
                citations=tuple(data.get("citations", ())),
                answer_keys=tuple(data.get("answer_keys", ())),
                steps=tuple(data.get("steps", ())),
                context=ContextBundle.from_dict(context) if context is not None else None,
                provenance=Provenance(**prov),
            )
        except (KeyError, TypeError) as exc:
            raise RecordError(f"malformed record: {exc!r}") from exc
        except (ContextError, KnowledgeGraphError) as exc:
            raise RecordError(f"record {data.get('id')!r}: invalid context: {exc}") from exc


def write_records(path: str | Path, records: Iterable[Record]) -> int:
    """Write records as JSON Lines (one compact object per line); returns the count."""
    count = 0
    with Path(path).open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True))
            out.write("\n")
            count += 1
    return count


def iter_records(path: str | Path) -> Iterator[Record]:
    """Read records from a JSON Lines file; errors name the file and line."""
    path = Path(path)
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                yield Record.from_dict(json.loads(line))
            except (json.JSONDecodeError, RecordError) as exc:
                raise RecordError(f"{path}:{number}: {exc}") from exc


def read_records(path: str | Path) -> list[Record]:
    return list(iter_records(path))


def split_path(dataset_dir: str | Path, split: str) -> Path:
    """File holding ``split`` inside a dataset directory."""
    if split not in SPLITS:
        raise RecordError(f"split must be one of {SPLITS}")
    return Path(dataset_dir) / f"{split}.jsonl"
