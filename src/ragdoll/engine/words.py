"""Learned words: spellings that mean the same thing lead to the same nodes.

A store can be taught *concepts*: groups of words, in any language, that name
one thing (``river``, ``fiume``, ``río``). A search for one of them then also
finds the nodes that say another, scored by how much the two words share. The
question and the planner's queries stay as they were written, and no language
has to be declared: the association lives in the store.

cheetah learns them itself (``GRAPH_WORDS``, followed by ``GRAPH_RECALL``).
:class:`WordConcepts` is the same rule in Python for the memory store:

* the strength between two words is the square root of the cosine of their
  concept weights, so a word with many senses is only weakly associated through
  one of them;
* the longest known phrase wins over the words inside it;
* only words some node says are followed, at most ``MAX_ASSOCIATES`` of them;
* a word some node says itself needs its stand-ins less: their strength counts
  to the fourth power, so a true translation still leads to the other nodes and
  a loose synonym no longer pulls in every long text.

The same words measure how much two *texts* say the same thing
(:meth:`WordConcepts.compare`, cheetah's ``GRAPH_WORDS compare``): every word
looks for itself or its best stand-in in the other text, and grammatical words
count for little (:data:`MINOR`).

:func:`teach` fills a store from the word file that ships with a model
(``[retrieval] words_file``, :mod:`ragdoll.engine.wordpack`) or from WordNet and
the Open Multilingual Wordnet alone (``wordnet_dir``), limited to what the graph
can say.
"""

from __future__ import annotations

import functools
import heapq
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ragdoll.config import ConfigError, RetrievalConfig
from ragdoll.engine.text import STOPWORDS, node_texts, tokens
from ragdoll.engine.wordpack import WordPack, WordPackError
from ragdoll.knowledge import KnowledgeGraph
from ragdoll.lexicon import Lexicon, load_lexicon

if TYPE_CHECKING:
    from ragdoll.engine.store import GraphStore, MemoryGraphStore

#: Concept id -> the words that name it, with the weight of that sense.
Concepts = Mapping[str, Mapping[str, float]]

# The limits of thirds/cheetah/src/graph_words.go.
MAX_PHRASE = 4
MAX_ASSOCIATES = 16
MAX_PEERS = 512
MIN_COSINE = 0.05
SAID_POWER = 4
MAX_TEXTS = 256
MAX_TEXT_TOKENS = 512

#: How much a grammatical word counts when two texts are compared.
MINOR = 0.15

#: Italian and Spanish function words that some language also uses as a noun or
#: verb ("come", "dove", "con"). A question is full of them and they mean nothing.
FUNCTION_WORDS = frozenset(
    """
    alla alle anche che chi come con cosa cual cuando cuanto cuál cuándo cuánto cómo dal dalla
    degli dei del della delle dello desde donde dov dove dónde era este esta esto gli hacia han
    hasta las los nel nella nelle nello ogni otro otra para per perché pero più por porque qual
    quale quali quando quanto que questa questo qué quella quello quien quién sin sobre solo sono
    sua sue sui sul sulla suo sus tra una uno
    """.split()  # noqa: SIM905 - a word block reads better than 90 quoted strings
)


@dataclass(frozen=True)
class Comparison:
    """How much a text and another say the same: the mean of both coverages."""

    score: float
    #: The share of the first text that the other one repeats, and the reverse.
    covers: float
    covered: float


class WordConcepts:
    """What the memory store has learned; the rule is cheetah's (see the module docstring).

    ``other`` is, per word, the weight of the senses no taught concept covers;
    ``minor`` are the grammatical words.
    """

    def __init__(
        self,
        concepts: Concepts,
        other: Mapping[str, float] | None = None,
        minor: Collection[str] = (),
    ) -> None:
        self._other = dict(other or {})
        self._minor = frozenset(minor)
        self._concepts = {c: _ranked(words) for c, words in concepts.items()}
        by_word: dict[str, dict[str, float]] = defaultdict(dict)
        for concept, words in concepts.items():
            for word, weight in words.items():
                by_word[word][concept] = weight
        self._words = {word: _ranked(senses) for word, senses in by_word.items()}

    def associates(
        self, word: str, indexed: Callable[[str], bool], limit: int = MAX_ASSOCIATES
    ) -> list[tuple[str, float]]:
        """Indexed words that can stand for ``word``, strongest first."""
        senses = self._words.get(word, {})
        dots: dict[str, float] = defaultdict(float)
        for concept, weight in senses.items():
            if len(dots) >= MAX_PEERS:
                break
            for peer, other in self._concepts[concept].items():
                if peer != word:
                    dots[peer] += weight * other
        norm = self._norm(word)
        found = []
        for peer, dot in dots.items():
            if all(indexed(token) for token in peer.split()):
                cosine = min(1.0, dot / (norm * self._norm(peer)))
                if cosine >= MIN_COSINE:
                    found.append((peer, math.sqrt(cosine)))
        return heapq.nsmallest(limit, found, key=lambda pair: (-pair[1], pair[0]))

    def _norm(self, word: str) -> float:
        return math.hypot(*self._words.get(word, {}).values(), self._other.get(word, 0.0))

    def substitutes(
        self,
        query: Sequence[str],
        indexed: Callable[[str], bool],
        limit: int = MAX_ASSOCIATES,
        *,
        damp: bool = True,
    ) -> dict[str, dict[str, float]]:
        """For each query token, the words that can stand for it or for its phrase."""
        out: dict[str, dict[str, float]] = defaultdict(dict)
        covered = [False] * len(query)
        for width in range(min(MAX_PHRASE, len(query)), 0, -1):
            for start in range(len(query) - width + 1):
                span = range(start, start + width)
                phrase = " ".join(query[start : start + width])
                if any(covered[i] for i in span) or phrase not in self._words:
                    continue
                found = self.associates(phrase, indexed, limit)
                if damp and all(indexed(token) for token in phrase.split()):
                    found = [(word, strength**SAID_POWER) for word, strength in found]
                for i in span:
                    covered[i] = True
                    out[query[i]].update(found)
        return out

    def compare(self, text: str, others: Sequence[str]) -> list[Comparison]:
        """How much ``text`` says the same as each of ``others``."""
        source, targets = text_tokens(text), [text_tokens(other) for other in others]
        present = {token for target in targets for token in target}
        stand_ins = self.substitutes(source, present.__contains__, MAX_PEERS, damp=False)
        said = set(source)
        found = []
        for target in targets:
            here = set(target)
            answered: dict[str, float] = defaultdict(float)
            best = {}
            for token in said:
                best[token] = 0.0
                for phrase, strength in stand_ins.get(token, {}).items():
                    parts = phrase.split()
                    if here.issuperset(parts):
                        best[token] = max(best[token], strength)
                        for part in parts:
                            answered[part] = max(answered[part], strength)
                if token in here:
                    best[token] = 1.0
            for token in said & here:
                answered[token] = 1.0
            covers, covered = self._share(source, best), self._share(target, answered)
            found.append(Comparison((covers + covered) / 2, covers, covered))
        return found

    def _share(self, text: Sequence[str], best: Mapping[str, float]) -> float:
        weights = [MINOR if token in self._minor else 1.0 for token in text]
        return sum(w * best.get(t, 0.0) for w, t in zip(weights, text, strict=True)) / sum(weights)


def text_tokens(text: str) -> list[str]:
    found = tokens(text)
    if not 1 <= len(found) <= MAX_TEXT_TOKENS:
        raise ValueError(f"a text to compare needs 1 to {MAX_TEXT_TOKENS} words, not {len(found)}")
    return found


def _ranked(row: Mapping[str, float]) -> dict[str, float]:
    return dict(sorted(row.items(), key=lambda pair: (-pair[1], pair[0])))


def search_phrase(name: str) -> str | None:
    """``name`` as the query terms it becomes, or ``None`` when it is no use as a search.

    A phrase that keeps only one of its words ("set out", "of course") would
    teach that word a meaning it does not have alone.
    """
    words = tokens(name)
    kept = [w for w in words if w not in STOPWORDS and w not in FUNCTION_WORDS]
    if not kept or len(kept) > MAX_PHRASE:
        return None
    if len(kept) == 1 and (len(words) > 1 or len(kept[0]) < 3):
        return None
    return " ".join(kept)


@functools.lru_cache(maxsize=1)
def _sense_phrases(lexicon: Lexicon) -> dict[str, tuple[str, ...]]:
    found = {}
    for sense, by_language in lexicon.lemmas.items():
        names = (search_phrase(name) for names in by_language.values() for name in names)
        if phrases := tuple(dict.fromkeys(phrase for phrase in names if phrase)):
            found[sense] = phrases
    return found


def wordnet_concepts(lexicon: Lexicon, vocabulary: Collection[str]) -> dict[str, dict[str, float]]:
    """The senses worth teaching a store whose nodes say ``vocabulary``.

    A sense is kept when one of its words, in any language, can be found there.
    The other senses of the words it brings in are kept too, reduced to those
    words: they lead nowhere, but they are what makes an ambiguous word a weak
    association. A sense counts more the more WordNet's corpora use it.
    """
    senses = _sense_phrases(lexicon)
    words: set[str] = set()
    for phrases in senses.values():
        if any(all(token in vocabulary for token in phrase.split()) for phrase in phrases):
            words.update(phrases)
    return {
        sense: dict.fromkeys(kept, round(1 + math.log1p(lexicon.uses.get(sense, 0)), 4))
        for sense, phrases in senses.items()
        if (kept := [phrase for phrase in phrases if phrase in words])
    }


def vocabulary(kg: KnowledgeGraph) -> Collection[str]:
    """Every word a node of ``kg`` says."""
    return {token for text in node_texts(kg).values() for token in tokens(text)}


def teach(store: GraphStore, kg: KnowledgeGraph, settings: RetrievalConfig) -> None:
    """Make ``store`` (holding ``kg``) know exactly the words ``settings`` asks for.

    ``words_file`` holds more than ``wordnet_dir`` (WordNet included), so it goes
    first. Without either that is nothing, so a server that outlives the run
    does not keep associations of an earlier configuration.
    """
    concepts: Concepts = {}
    if settings.words_file is not None:
        try:
            with WordPack(settings.words_file) as pack:
                concepts, other = pack.concepts(vocabulary(kg))
                store.learn_words(concepts, other=other, minor=pack.minor_words())
        except WordPackError as exc:
            raise ConfigError(str(exc)) from exc
        return
    if settings.wordnet_dir is not None:
        try:
            concepts = wordnet_concepts(load_lexicon(settings.wordnet_dir), vocabulary(kg))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    store.learn_words(concepts)


def memory_store(kg: KnowledgeGraph, settings: RetrievalConfig) -> MemoryGraphStore:
    """A memory store of ``kg`` that knows the configured words (trace graphs, tests)."""
    from ragdoll.engine.store import MemoryGraphStore

    store = MemoryGraphStore(kg)
    teach(store, kg, settings)
    return store
