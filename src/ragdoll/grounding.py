"""Strict grounding: an answer may state only what its context (or the question) says.

The model is trained to answer from retrieved graph context, but a fluent model
can still fill a gap from what it remembers: a real person's birth year that
the graph lacks, or the real-world value where the graph holds another one.
:func:`grounding_problems` checks an answer against the context it was shown:

- an answer that is not a refusal must cite at least one item;
- every citation must be an item (or procedure step) of the context;
- every capitalised word and every number of the answer (citations removed)
  must occur in the question or in the text of a cited item (an entity
  named by a cited fact counts with it): a name or number from anywhere else
  came from the model, not from the graph. Integers up to
  :data:`MAX_FREE_INTEGER` are allowed (counts and step numbers).

Code (fenced blocks and inline `code` spans) is not checked: it is the model's skill, and its
identifiers are not claims about the graph (the prose around the code is
checked like any answer). Citations inside code are not read either.

A refusal (it starts with :data:`~ragdoll.context.NOT_IN_CONTEXT` or
:data:`~ragdoll.context.DO_NOT_KNOW`) is checked the same way after its first
sentence, so "not in the context, but X is Y" cannot smuggle in a remembered
fact.

:func:`enforce` replaces an answer with problems by ``NOT_IN_CONTEXT``. The
engine applies it when ``[grounding] strict`` is set; evaluation applies it in
the modes with context and records the original answer. Shared by
``ragdoll.engine`` and ``ragdoll.finetune``; depends only on ``ragdoll.context``
and ``ragdoll.knowledge``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ragdoll.code import strip_code
from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, ContextBundle, extract_citations
from ragdoll.knowledge import Chunk, Fact, Procedure

#: Version of the checks; recorded with every enforced answer.
#: 3: code (fenced blocks, inline spans) is not checked.
GROUNDING_VERSION = "3"
#: Integers up to this value need no support (counts, step numbers, list positions).
MAX_FREE_INTEGER = 12

_CITATION_RE = re.compile(r"\[[^\]]*\]")
_CAPS_RE = re.compile(r"\b[A-Z][\w'’-]*")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)*")
_POSSESSIVE_RE = re.compile(r"(?<=\w)['’]s\b")
#: Sentence words that start with a capital without naming anything.
_FREE_WORDS = frozenset(
    {
        *("a", "according", "after", "also", "although", "an", "and", "as", "at", "because"),
        *("before", "both", "but", "by", "consequently", "each", "either", "finally", "first"),
        *("following", "from", "given", "hence", "however", "i", "if", "in", "it", "its"),
        *("moreover", "no", "not", "nothing", "of", "on", "one", "only", "or", "second"),
        *("since", "so", "step", "that", "the", "then", "there", "therefore", "these", "they"),
        *("third", "this", "those", "thus", "to", "two", "yes"),
        # Question words: answers often echo a sub-question ("What city …? Phoenix [c12]").
        *("what", "who", "whom", "whose", "which", "where", "when", "why", "how"),
        # Pronouns and sentence openers that name nothing.
        *("he", "she", "his", "her", "him", "we", "our", "you", "your", "their", "them"),
        *("based", "steps", "note", "answer", "context", "question", "sources", "source"),
        *("here", "overall", "together", "summary", "final", "next", "last", "lastly"),
        *("is", "was", "are", "were", "does", "did", "do", "has", "had", "have", "can"),
    }
)


def is_refusal(answer: str) -> bool:
    text = answer.strip()
    return text.startswith((NOT_IN_CONTEXT.rstrip("."), DO_NOT_KNOW.rstrip(".")))


def item_texts(bundle: ContextBundle, item_ids: Iterable[str]) -> list[str]:
    """The text a reader sees for each id: values, entity names, step and chunk text."""
    kg = bundle.graph
    names = {e.id: e.name for e in kg.entities}
    texts: list[str] = []
    for item_id in item_ids:
        if item_id not in kg:
            continue
        node = kg.node(item_id) if item_id in bundle.items else kg.procedure_of_step(item_id)
        if isinstance(node, Fact):
            target = node.value if node.value is not None else names.get(str(node.object), "")
            texts.append(f"{names.get(node.subject, '')} {node.predicate} {target}")
        elif isinstance(node, Procedure):
            parts = [node.name, *node.preconditions, names.get(str(node.subject), "")]
            for step in node.steps:
                parts.append(step.text)
                parts += [t.when for t in step.next if t.when]
            texts.append(" ".join(parts))
        elif isinstance(node, Chunk):
            source = kg.node(node.source)
            place = node.place.label() if node.place else ""
            parts = [getattr(source, "title", ""), place, node.state or "", node.text]
            texts.append(" ".join(part for part in parts if part))
    return texts


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER_RE.findall(text)}


def _words(text: str) -> set[str]:
    """Lower-case words of ``text``, also split at apostrophes and hyphens ("d'Oro": oro)."""
    words = set(_WORD_RE.findall(_POSSESSIVE_RE.sub("", text).lower()))
    return words | {part for word in words for part in re.split(r"['’-]", word) if part}


def unsupported(text: str, allowed: str) -> list[str]:
    """Capitalised words and numbers of ``text`` that ``allowed`` does not contain."""
    text = _POSSESSIVE_RE.sub("", _CITATION_RE.sub(" ", text))
    allowed_words = _words(allowed) | _FREE_WORDS
    allowed_numbers = _numbers(allowed)
    missing = [w for w in _CAPS_RE.findall(text) if not _words(w) <= allowed_words]
    for number in _NUMBER_RE.findall(text):
        plain = number.replace(",", "")
        if plain in allowed_numbers:
            continue
        if plain.isdigit() and int(plain) <= MAX_FREE_INTEGER:
            continue
        missing.append(number)
    return sorted(set(missing))


def grounding_problems(answer: str, bundle: ContextBundle | None, question: str) -> list[str]:
    """Why ``answer`` is not grounded in ``bundle`` (empty: grounded)."""
    text = answer.strip()
    if not text:
        return ["empty answer"]
    refusal = is_refusal(text)
    if refusal:
        # The refusal sentence itself is grounded; what follows is checked.
        first = NOT_IN_CONTEXT if text.startswith(NOT_IN_CONTEXT.rstrip(".")) else DO_NOT_KNOW
        text = text[len(first.rstrip(".")) :].lstrip(". ")
        if not text:
            return []
    problems: list[str] = []
    cited = list(dict.fromkeys(extract_citations(text)))
    citable = bundle.citable_ids() if bundle is not None else set()
    invalid = [c for c in cited if c not in citable]
    if invalid:
        problems.append(f"citations not in the context: {invalid}")
    valid = [c for c in cited if c in citable]
    if not refusal and not valid:
        problems.append("no citation of the context")
    allowed = " ".join([question, *(item_texts(bundle, valid) if bundle is not None else [])])
    extra = unsupported(strip_code(text), allowed)
    if extra:
        problems.append(f"names or numbers not in the question or cited items: {extra}")
    return problems


def enforce(answer: str, bundle: ContextBundle | None, question: str) -> tuple[str, list[str]]:
    """``(answer, [])`` when grounded, else ``(NOT_IN_CONTEXT, problems)``."""
    problems = grounding_problems(answer, bundle, question)
    return (NOT_IN_CONTEXT if problems else answer), problems
