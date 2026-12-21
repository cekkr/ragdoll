"""Classic mistakes as graph data: describe, detect, avoid and revise.

A *pitfall* is a mistake models (and people) make again and again — a mutable
default argument, a bare ``except``, comparing floats with ``==``. ragdoll
keeps them where it keeps every other fact: in the knowledge graph, as an
entity of type :data:`PITFALL_TYPE` with these facts (one value each):

    applies to          when the mistake can happen, in words the model can match
                        against a task ("functions with default parameter values")
    mistake             what goes wrong and why
    fix                 what to do instead
    detection pattern   a Python regular expression that finds the mistake in code
                        (applied with ``re.MULTILINE`` to the answer's Python blocks)
    wrong example       code that makes the mistake (``\\n`` written as two
                        characters for a line break: a fact value is one line)
    right example       the same code done right
    risk pattern        optional: a regular expression for the construct the
                        mistake lives in (present in both examples); the dataset
                        importers use it to find tasks the pitfall applies to

So the model can *learn the skill* (look the pitfall up before writing risky
code, apply its fix, cite it) while *the facts stay in the graph*: a new
mistake found in production is added to the catalogue (:func:`add_pitfall`,
``python -m ragdoll.engine.pitfalls add``) and the engine catches it from the
next request on, without retraining.

:func:`catalogue_problems` checks a catalogue against itself: every pattern
compiles, fires on its wrong example and on no right example of the whole
catalogue, and a risk pattern matches both examples. :func:`detect` finds
pitfalls in an answer's code; :func:`build_revision_messages` (format
:data:`REVISION_FORMAT_VERSION`) asks the model to rewrite a draft that
made one, with the pitfall's facts in the context — the engine's
interception step (``[pitfalls] check``).

Detection is lexical (regular expressions): it finds the shapes it was
written for and nothing else. Patterns are trusted configuration; a pattern
with catastrophic backtracking slows every checked answer.

Shared by ``ragdoll.dataset``, ``ragdoll.finetune`` and ``ragdoll.engine``.
"""

from __future__ import annotations

import functools
import io
import re
import tokenize
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ragdoll.code import python_code
from ragdoll.context import ContextBundle, serialize_context
from ragdoll.knowledge import (
    ID_RE,
    Entity,
    Fact,
    KnowledgeGraph,
    KnowledgeGraphError,
    Source,
)

#: Version of the detection semantics; recorded with every check.
PITFALLS_VERSION = "1"
#: Version of :func:`build_revision_messages` output (its prompt bytes).
REVISION_FORMAT_VERSION = "1"
PITFALL_TYPE = "pitfall"

APPLIES = "applies to"
MISTAKE = "mistake"
FIX = "fix"
DETECTION = "detection pattern"
WRONG = "wrong example"
RIGHT = "right example"
RISK = "risk pattern"
REQUIRED = (APPLIES, MISTAKE, FIX, DETECTION, WRONG, RIGHT)
PREDICATES = (*REQUIRED, RISK)
#: Facts shown to the model about a pitfall it made or should avoid.
SHOWN = (APPLIES, MISTAKE, FIX, RIGHT)

REVISION_SYSTEM_PROMPT = (
    "You revise a draft answer to a programming question. The draft contains code that "
    "makes a known mistake described in the context. Write the whole answer again with the "
    "mistake fixed the way the context's fix says, keep everything else that is correct, "
    "and cite the fix as [id]. Use only the context and the question."
)


class PitfallError(ValueError):
    """An invalid pitfall catalogue or pitfall."""


@functools.lru_cache(maxsize=256)
def without_comments(code: str) -> str:
    """``code`` with every ``#`` comment replaced by spaces (positions kept).

    Uses the Python tokenizer; code it cannot tokenize (a fragment, another
    language) is returned unchanged.
    """
    try:
        tokens = [
            t
            for t in tokenize.generate_tokens(io.StringIO(code).readline)
            if t.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError):
        return code
    if not tokens:
        return code
    lines = code.splitlines(keepends=True)
    for token in tokens:
        (row, start), (_, end) = token.start, token.end
        line = lines[row - 1]
        lines[row - 1] = line[:start] + " " * (end - start) + line[end:]
    return "".join(lines)


def example_code(value: str) -> str:
    """A ``wrong``/``right example`` value as code: the two characters ``\\n`` are line breaks."""
    return value.replace("\\n", "\n")


@dataclass(frozen=True)
class Pitfall:
    id: str
    name: str
    #: Predicate → fact id.
    facts: Mapping[str, str]
    #: Predicate → value.
    values: Mapping[str, str]
    pattern: re.Pattern[str]
    risk: re.Pattern[str] | None = None

    def find(self, code: str) -> list[tuple[int, str]]:
        """``(line number, line)`` of every match of the detection pattern in ``code``.

        Comments are blanked first (:func:`without_comments`), so a comment
        that mentions a mistake is not one.
        """
        found: list[tuple[int, str]] = []
        lines = code.splitlines()
        for match in self.pattern.finditer(without_comments(code)):
            # A match that starts with line breaks belongs to the line after them.
            start = match.start() + len(match.group(0)) - len(match.group(0).lstrip("\n"))
            line = code.count("\n", 0, start) + 1
            text = lines[line - 1].strip() if line <= len(lines) else ""
            if (line, text) not in found:
                found.append((line, text))
        return found

    def at_risk(self, code: str) -> bool:
        """Whether ``code`` contains the construct the mistake lives in."""
        return self.risk is not None and self.risk.search(without_comments(code)) is not None

    def shown_items(self) -> tuple[str, ...]:
        """Fact ids the model sees about this pitfall (:data:`SHOWN`, in that order)."""
        return tuple(self.facts[p] for p in SHOWN if p in self.facts)


@dataclass(frozen=True)
class Hit:
    pitfall: str
    name: str
    line: int
    text: str
    #: Fact id of the pitfall's ``fix`` (what a revision cites).
    fix: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pitfall": self.pitfall,
            "name": self.name,
            "line": self.line,
            "text": self.text,
            "fix": self.fix,
        }


def _compile(pattern: str, where: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern, re.MULTILINE)
    except re.error as exc:
        raise PitfallError(f"{where}: invalid regular expression: {exc}") from exc


def pitfalls(kg: KnowledgeGraph) -> tuple[Pitfall, ...]:
    """Every pitfall entity of ``kg`` with its facts, in entity id order.

    Raises :class:`PitfallError` for a pitfall without a required fact, with a
    predicate given twice, or with a pattern that does not compile.
    """
    by_subject: dict[str, list[Fact]] = {}
    for fact in kg.facts:
        by_subject.setdefault(fact.subject, []).append(fact)
    found = []
    for entity in sorted(kg.entities, key=lambda e: e.id):
        if entity.type != PITFALL_TYPE:
            continue
        facts: dict[str, str] = {}
        values: dict[str, str] = {}
        for fact in by_subject.get(entity.id, ()):
            if fact.predicate not in PREDICATES:
                continue
            if fact.predicate in facts:
                raise PitfallError(f"{entity.id}: {fact.predicate!r} given twice")
            if fact.value is None:
                raise PitfallError(f"{entity.id}: {fact.predicate!r} must be a value")
            facts[fact.predicate] = fact.id
            values[fact.predicate] = fact.value
        missing = [p for p in REQUIRED if p not in facts]
        if missing:
            raise PitfallError(f"{entity.id}: missing {', '.join(missing)}")
        found.append(
            Pitfall(
                id=entity.id,
                name=entity.name,
                facts=facts,
                values=values,
                pattern=_compile(values[DETECTION], f"{entity.id} {DETECTION}"),
                risk=_compile(values[RISK], f"{entity.id} {RISK}") if RISK in values else None,
            )
        )
    return tuple(found)


def catalogue_problems(kg: KnowledgeGraph) -> list[str]:
    """Everything wrong with ``kg`` as a pitfall catalogue (empty when it is sound)."""
    try:
        catalogue = pitfalls(kg)
    except PitfallError as exc:
        return [str(exc)]
    if not catalogue:
        return ["no pitfall entities"]
    problems = []
    rights = {p.id: example_code(p.values[RIGHT]) for p in catalogue}
    for pitfall in catalogue:
        wrong = example_code(pitfall.values[WRONG])
        if not pitfall.find(wrong):
            problems.append(f"{pitfall.id}: the detection pattern misses the wrong example")
        for other, right in rights.items():
            if pitfall.find(right):
                problems.append(
                    f"{pitfall.id}: the detection pattern fires on {other}'s right example"
                )
        if pitfall.risk is not None:
            for kind, code in (("wrong", wrong), ("right", rights[pitfall.id])):
                if not pitfall.at_risk(code):
                    problems.append(f"{pitfall.id}: the risk pattern misses the {kind} example")
        for predicate in (APPLIES, MISTAKE, FIX):
            if "\n" in pitfall.values[predicate]:
                problems.append(f"{pitfall.id}: {predicate!r} must be one line")
    return problems


def detect(text: str, catalogue: Iterable[Pitfall], *, code: bool = False) -> list[Hit]:
    """Pitfalls in ``text``: an answer's Python blocks (or, with ``code``, ``text`` itself).

    An answer without fenced Python code has no hits: prose is never checked.
    """
    source = text if code else python_code(text)
    if not source:
        return []
    hits = []
    for pitfall in catalogue:
        for line, snippet in pitfall.find(source):
            hits.append(Hit(pitfall.id, pitfall.name, line, snippet, pitfall.facts[FIX]))
    return hits


def build_revision_messages(
    question: str, bundle: ContextBundle, draft: str, hits: Sequence[Hit]
) -> list[dict[str, str]]:
    """Chat messages asking the model to rewrite ``draft`` without the ``hits``.

    ``bundle`` is the answer's context with each hit pitfall's :data:`SHOWN`
    facts added. Format version :data:`REVISION_FORMAT_VERSION`.
    """
    lines = [f"- {h.name} [{h.fix}]: line {h.line}: {h.text}" for h in hits]
    return [
        {"role": "system", "content": REVISION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n{serialize_context(bundle)}\n\nQuestion: {question}\n\n"
                f"Draft answer:\n{draft.strip()}\n\n"
                "Known mistakes in the draft:\n" + "\n".join(lines)
            ),
        },
    ]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def add_pitfall(
    kg: KnowledgeGraph,
    *,
    name: str,
    applies_to: str,
    mistake: str,
    fix: str,
    detection: str,
    wrong: str,
    right: str,
    risk: str | None = None,
    pitfall_id: str | None = None,
    source: Source | None = None,
    version: str | None = None,
) -> KnowledgeGraph:
    """``kg`` with one more pitfall, refused (:class:`PitfallError`) unless the catalogue stays sound.

    The new pitfall cites ``source`` (added when new), else the catalogue's
    first source. Its pattern must catch ``wrong``, spare ``right`` and every
    right example already in the catalogue; the existing patterns must spare
    ``right``. ``version`` defaults to the old version plus one when it is an
    integer, else ``<old>+1``.
    """
    pid = pitfall_id or f"pit-{_slug(name)}"
    if not ID_RE.fullmatch(pid):
        raise PitfallError(f"invalid pitfall id {pid!r}")
    if pid in kg:
        raise PitfallError(f"{pid} already exists")
    sources = kg.sources
    if source is None:
        if not kg.sources:
            raise PitfallError("the catalogue has no source; give one")
        source = kg.sources[0]
    elif source.id not in kg:
        sources = (*sources, source)
    values = {
        APPLIES: applies_to,
        MISTAKE: mistake,
        FIX: fix,
        DETECTION: detection,
        WRONG: wrong,
        RIGHT: right,
        **({RISK: risk} if risk else {}),
    }
    facts = tuple(
        Fact(
            id=f"{pid}.{_slug(predicate)}",
            subject=pid,
            predicate=predicate,
            value=value,
            sources=(source.id,),
        )
        for predicate, value in values.items()
    )
    old = kg.version
    try:
        new = KnowledgeGraph(
            id=kg.id,
            version=version or (str(int(old) + 1) if old.isdigit() else f"{old}+1"),
            sources=sources,
            entities=(*kg.entities, Entity(pid, PITFALL_TYPE, name, (source.id,))),
            facts=(*kg.facts, *facts),
            procedures=kg.procedures,
            chunks=kg.chunks,
        )
    except KnowledgeGraphError as exc:
        raise PitfallError(str(exc)) from exc
    problems = catalogue_problems(new)
    if problems:
        raise PitfallError("; ".join(problems))
    return new
