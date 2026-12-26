"""WordNet sense lookups in English, Italian and Spanish, grouped by synset."""

from __future__ import annotations

from collections.abc import Iterator

from ragdoll.config import ImportConfig
from ragdoll.context import ContextBundle
from ragdoll.dataset.importers import GENERATOR, GENERATOR_VERSION, ImportFailed, pick
from ragdoll.knowledge import Entity, Fact, KnowledgeGraph, Source
from ragdoll.lexicon import ARCHIVES, LANGUAGES, ORIGIN, Lexicon, load_lexicon
from ragdoll.planning import PLANNING_FORMAT_VERSION
from ragdoll.records import Provenance, Record, Trace, TraceRound

_POS = {"n": "noun", "v": "verb", "a": "adjective", "r": "adverb"}
_TITLES = {
    "eng": "Princeton WordNet 3.0",
    "ita": "MultiWordNet",
    "spa": "Multilingual Central Repository",
}


def _pairs(lexicon: Lexicon) -> Iterator[tuple[str, str, str, str, str]]:
    """One task per sense. Avoid guessing the sense or asking for an identical spelling."""
    for sense, by_language in lexicon.lemmas.items():
        if len(by_language) < 2:
            continue
        choices = []
        for source, words in by_language.items():
            for word in words:
                # A long single content word makes search independent of short stopwords.
                if not word.isalpha() or len(word) < 8 or len(lexicon.index[source][word]) != 1:
                    continue
                for target, others in by_language.items():
                    other = next((w for w in others if word not in w and w not in word), None)
                    if other:
                        choices.append((source, word, target, other))
        if choices:
            yield sense, *choices[int(sense[:8]) % len(choices)]


def _wording(
    source: str, target: str, word: str, other: str, sense: str, link: str, answer: str
) -> tuple[str, str]:
    """The question and cited response use the language of the input lemma."""
    if source == "ita":
        language = {"ita": "italiano", "eng": "inglese", "spa": "spagnolo"}[target]
        task = "sinonimo" if source == target else f"termine in {language}"
        return (
            f"Quale {task} è indicato per «{word}»?",
            f"«{word}» ha il senso {sense} [{link}]. Il {task} è «{other}» [{answer}].",
        )
    if source == "spa":
        language = {"ita": "italiano", "eng": "inglés", "spa": "español"}[target]
        task = "sinónimo" if source == target else f"término en {language}"
        return (
            f"¿Qué {task} figura para «{word}»?",
            f"«{word}» tiene el sentido {sense} [{link}]. El {task} es «{other}» [{answer}].",
        )
    task = "synonym" if source == target else f"{LANGUAGES[target]} translation"
    return (
        f"What {task} is listed for “{word}”?",
        f"“{word}” has sense {sense} [{link}]. Its {task} is “{other}” [{answer}].",
    )


def convert(config: ImportConfig, licence: str) -> Iterator[tuple[Record, str]]:
    try:
        lexicon = load_lexicon(config.path.parent)
    except ValueError as exc:
        raise ImportFailed(str(exc)) from exc
    pairs = {sense: pair for sense, *pair in _pairs(lexicon)}
    chosen = pick(pairs, config.limit)
    for sense, (source, word, target, other) in pairs.items():
        if chosen is not None and sense not in chosen:
            continue
        key = f"wn-{sense}"
        entry, concept = f"{key}-word", f"{key}-sense"
        link, answer, noise = f"{key}-link", f"{key}-term", f"{key}-pos"
        sources = tuple(
            Source(
                f"src-{lang}",
                _TITLES[lang],
                "WordNet-3.0" if lang == "eng" else "CC-BY-3.0",
                ORIGIN + ("wordnet.zip" if lang == "eng" else "omw-1.4.zip"),
            )
            for lang in dict.fromkeys(("eng", source, target))
        )
        graph = KnowledgeGraph(
            key,
            "1",
            sources,
            (Entity(entry, "lemma", word), Entity(concept, "sense", sense)),
            (
                Fact(link, entry, "sense", (f"src-{source}",), object=concept),
                Fact(
                    answer,
                    concept,
                    f"{LANGUAGES[target].lower()} term",
                    (f"src-{target}",),
                    value=other,
                ),
                Fact(noise, concept, "part of speech", ("src-eng",), value=_POS[sense[-1]]),
            ),
        )
        kind = "synonym" if source == target else "translation"
        question, response = _wording(source, target, word, other, sense, link, answer)
        rounds = (
            TraceRound(
                {
                    "action": "query",
                    "note": f"Find the sense linked to “{word}”.",
                    "queries": [{"op": "search", "text": word}],
                },
                (link,),
            ),
            TraceRound(
                {
                    "action": "query",
                    "note": f"Follow [{link}] to find the {LANGUAGES[target]} term.",
                    "queries": [{"op": "about", "entity": concept}],
                },
                (answer, noise),
            ),
            TraceRound(
                {
                    "action": "answer",
                    "note": f"[{answer}] gives the requested term. Omit the part of speech.",
                    "discard": [noise],
                }
            ),
        )
        yield (
            Record(
                id=key,
                task_type="query_trace",
                group=key,
                split="train",
                question=question,
                answer=response,
                answer_keys=(other,),
                answerable=True,
                citations=(link, answer),
                context=ContextBundle.from_graph(graph, ()),
                trace=Trace("lookup", graph, rounds, PLANNING_FORMAT_VERSION),
                provenance=Provenance(
                    GENERATOR,
                    GENERATOR_VERSION,
                    f"wordnet:3.0+omw:1.4#{sense}",
                    licence,
                    {
                        "source_language": source,
                        "target_language": target,
                        "kind": kind,
                        "synset": sense,
                        "archives": ARCHIVES,
                        "notices": lexicon.notices,
                    },
                ),
            ),
            kind,
        )
