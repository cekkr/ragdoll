"""Importers: external datasets converted into ragdoll records.

Each importer reads a file the user downloaded (ragdoll never fetches data)
and yields records in the shared schema, so imported examples are rendered,
validated, curated and replayed exactly like generated ones. The registry
:data:`IMPORTERS` records, per format, where the data comes from and its
licence. A licence marked verified was read from the dataset's own page; an
importer without one refuses to run until the config states the licence
(``[[dataset.imports]] licence``), after the user checked the terms.

Formats (``ragdoll.config.IMPORT_FORMATS``):

``wordnet``
    Princeton WordNet and the Italian and Spanish wordnets in OMW 1.4.
    A guided search finds the sense, then an about query finds its term.

``musique``
    MuSiQue (Trivedi et al., TACL 2022), JSON Lines as distributed
    (``musique_ans_v1.0_*.jsonl`` / ``musique_full_v1.0_*.jsonl``): ``id``,
    ``paragraphs`` (``idx``, ``title``, ``paragraph_text``, ``is_supporting``),
    ``question``, ``question_decomposition`` (``id``, ``question``,
    ``answer``, ``paragraph_support_idx``), ``answer``, ``answer_aliases``,
    ``answerable`` (absent means answerable). Each example becomes a
    ``query_trace`` record with pattern ``decomposed``: its paragraphs are the
    chunks of a per-example graph (one source per title), the first context is
    empty, and each planning round searches with one sub-question, ``#k``
    replaced by the answer of step ``k`` (``A >> B`` becomes ``A B``),
    expecting the step's supporting paragraph. Unanswerable examples end with
    the refusal. Search results are store-specific, so these traces are only
    proven by replay (``ragdoll.finetune.traces``).

    Licence: MuSiQue's own work (questions, decompositions, answers) is
    CC BY 4.0, but its paragraphs are Wikipedia text, which is CC BY-SA. A
    licence on a collection cannot remove the share-alike terms of the text
    in it, and CC BY material may be incorporated into CC BY-SA works, so
    the records are CC BY-SA 4.0. Each paragraph's source points to its
    Wikipedia article (:func:`wikipedia_url`, attribution by link as
    Wikipedia asks reusers); ``provenance.source`` names the MuSiQue example.

``kqapro``
    KQA Pro (Cao et al., ACL 2022): ``train.json`` / ``val.json`` with
    ``kb.json`` next to them; converted by :mod:`ragdoll.dataset.kqapro`
    (programs → ``about`` chains, inverse hops, comparisons and relation
    questions over a per-example graph cut from the knowledge base). Licence
    CC BY-SA 4.0, as the authors' README states.

``opc-sft``
    OpenCoder ``opc-sft-stage2`` ``educational_instruct`` (Parquet as
    distributed, or JSON Lines): programming tasks with a reference solution
    and tests, converted by :mod:`ragdoll.dataset.opcsft` into ``code`` traces
    that look up the function's signature and example calls and, with a
    pitfall catalogue, the known mistakes the task risks. MIT, as the dataset
    card states.

Patching on import: ``counterfactual = true`` replaces every name-like answer
(and alias) by an invented name throughout the example — paragraphs,
question, sub-questions, answer — so the model cannot answer from memory
(the Faithfulness-QA idea). Examples whose substituted step answers no longer
appear in their supporting paragraph are skipped. The substitutions are kept
in ``provenance.params`` and the record's lineage.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ragdoll.config import ImportConfig
from ragdoll.context import NOT_IN_CONTEXT, ContextBundle, cite
from ragdoll.knowledge import Chunk, KnowledgeGraph, Source
from ragdoll.lexicon import LICENCE as WORDNET_LICENCE
from ragdoll.records import Provenance, Record, Trace, TraceRound

GENERATOR = "ragdoll.dataset.importers"
#: Bump when converted questions, answers, graphs or traces change (9: adds opc-sft;
#: 10: MuSiQue records list the source's other accepted answers in
#: ``provenance.params.answer_aliases``; questions, answers and traces unchanged).
#: 11 adds sense-aligned WordNet traces; 12 skips MuSiQue counterfactuals whose supporting
#: passages give the answer two unrelated invented names.
GENERATOR_VERSION = "12"


class ImportFailed(ValueError):
    """An import cannot run: missing file, unknown licence, malformed input."""


@dataclass(frozen=True)
class Importer:
    format: str
    title: str
    url: str
    #: Verified licence of the data, or None when it must come from the config.
    licence: str | None
    #: Where the licence was read.
    licence_evidence: str
    convert: Callable[[ImportConfig, str], Iterator[tuple[Record | None, str]]]


def import_records(config: ImportConfig) -> tuple[list[Record], dict[str, Any]]:
    """Records converted from one import, and what happened (counts, skips)."""
    importer = IMPORTERS[config.format]
    licence = resolve_licence(importer, config)
    if config.format == "wordnet" and config.path.name != "wordnet.zip":
        raise ImportFailed("wordnet expects wordnet.zip next to omw-1.4.zip")
    if not config.path.is_file():
        raise ImportFailed(
            f"{config.format}: {config.path} not found; download it from {importer.url}"
        )
    records: list[Record] = []
    outcomes: Counter[str] = Counter()
    for record, outcome in importer.convert(config, licence):
        outcomes[outcome] += 1
        if record is not None:
            records.append(record)
    stats = {
        "format": config.format,
        "path": str(config.path),
        "licence": licence,
        "licence_verified": importer.licence is not None,
        "counterfactual": config.counterfactual,
        "limit": config.limit,
        "records": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
    }
    if config.records is not None:
        stats["records_list"] = str(config.records)
    return records, stats


def resolve_licence(importer: Importer, config: ImportConfig) -> str:
    if importer.licence is None:
        if config.licence is None:
            raise ImportFailed(
                f"{config.format}: no verified licence is recorded for {importer.title}; check "
                f"its terms ({importer.url}) and set licence in [[dataset.imports]]"
            )
        return config.licence
    if config.licence is not None and config.licence != importer.licence:
        raise ImportFailed(
            f"{config.format}: licence {config.licence!r} differs from the verified "
            f"{importer.licence!r} ({importer.licence_evidence})"
        )
    return importer.licence


def _lines(path: Path, limit: int | None) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        count = 0
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if limit is not None and count >= limit:
                return
            count += 1
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ImportFailed(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(data, dict):
                raise ImportFailed(f"{path}:{number}: expected a JSON object")
            yield number, data


def pick(ids: Iterable[str], limit: int | None) -> set[str] | None:
    """The ``limit`` ids with the smallest SHA-256 (None: no limit).

    A stable sample independent of file order; growing ``limit`` only adds ids.
    """
    if limit is None:
        return None
    return set(sorted(ids, key=lambda i: hashlib.sha256(i.encode("utf-8")).hexdigest())[:limit])


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._") or "x"


def _wordnet(config: ImportConfig, licence: str) -> Iterator[tuple[Record | None, str]]:
    from ragdoll.dataset.wordnet import convert

    yield from convert(config, licence)


def _opcsft(config: ImportConfig, licence: str) -> Iterator[tuple[Record | None, str]]:
    # Imported here: ragdoll.dataset.opcsft uses this module's helpers.
    from ragdoll.dataset.opcsft import convert

    yield from convert(config, licence)


def _kqapro(config: ImportConfig, licence: str) -> Iterator[tuple[Record | None, str]]:
    # Imported here: ragdoll.dataset.kqapro uses this module's helpers.
    from ragdoll.dataset.kqapro import convert

    yield from convert(config, licence)


# -- MuSiQue -----------------------------------------------------------------

MUSIQUE_URL = "https://github.com/StonyBrookNLP/musique"
WIKIPEDIA_ARTICLE = "https://en.wikipedia.org/wiki/"


def wikipedia_url(title: str) -> str:
    """The English Wikipedia article a MuSiQue paragraph title names."""
    return WIKIPEDIA_ARTICLE + quote(title.replace(" ", "_"), safe="/()_,'-.:!")


_HASH_RE = re.compile(r"#(\d+)")


def _musique(config: ImportConfig, licence: str) -> Iterator[tuple[Record | None, str]]:
    groups = _musique_groups(config.path)
    chosen = pick(groups, config.limit)
    suffix = ".cf" if config.counterfactual else ""
    listed = listed_questions(config.records) if config.records is not None else {}
    if config.records is not None:
        chosen = {example for example in groups if f"mq.{example}{suffix}" in listed}
    for number, data in _lines(config.path, None):
        if chosen is not None and str(data.get("id")) not in chosen:
            continue
        try:
            record, outcome = _musique_record(
                data, licence, config.counterfactual, groups[str(data["id"])]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ImportFailed(f"{config.path}:{number}: malformed MuSiQue example: {exc}") from exc
        if config.records is not None:
            key = f"mq.{data['id']}{suffix}"
            if record is None:
                raise ImportFailed(f"{config.records}: {key} is not convertible: {outcome}")
            if record.question != listed[key]:
                raise ImportFailed(f"{config.records}: the question of {key} has changed")
        yield record, outcome


def listed_questions(path: Path) -> dict[str, str]:
    """Record id -> question of a reviewed list (``[[dataset.imports]] records``)."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["questions"]
        listed = {str(entry["id"]): str(entry["question"]) for entry in entries}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ImportFailed(f"{path}: cannot read the list of records: {exc!r}") from exc
    if not listed or len(listed) != len(entries):
        raise ImportFailed(f"{path}: the list of records is empty or repeats an id")
    return listed


def _musique_groups(path: Path) -> dict[str, str]:
    """Leakage group of every example id in the file.

    MuSiQue composes questions from shared single-hop questions, and different
    compositions can produce the same question text. Examples that share a
    single-hop question id or a normalized question are one group (connected
    components over the whole file, so a group does not depend on `limit`),
    named after the smallest example id in it.
    """
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        root = parent.setdefault(key, key)
        while root != parent[root]:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    ids: list[str] = []
    for number, data in _lines(path, None):
        try:
            example = "e:" + str(data["id"])
            keys = ["q:" + " ".join(detokenize(str(data["question"])).lower().split())]
            keys += ["h:" + str(step["id"]) for step in data["question_decomposition"]]
        except (KeyError, TypeError) as exc:
            raise ImportFailed(f"{path}:{number}: malformed MuSiQue example: {exc}") from exc
        ids.append(example)
        for key in keys:
            union(example, key)
    # Name each component after its smallest example id ("e:" keys sort first).
    names: dict[str, str] = {}
    for example in sorted(ids):
        names.setdefault(find(example), example[2:])
    return {example[2:]: f"musique-{slug(names[find(example)])}" for example in ids}


def _aliases(answer: str, aliases: Iterable[str], elsewhere: Sequence[str]) -> list[str]:
    """MuSiQue's other accepted answers that can only mean the answer.

    An alias needs two characters and a capital letter or a digit ("uni" and "bio" match
    unrelated words), and must not occur in ``elsewhere``, the question and the earlier
    steps' answers: stopping at an earlier step is a wrong answer.
    """
    kept = set()
    for alias in aliases:
        word = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)
        if (
            len(alias) > 1
            and alias.lower() != answer.lower()
            and re.search(r"[A-Z0-9]", alias)
            and not any(word.search(text) for text in elsewhere)
        ):
            kept.add(alias)
    return sorted(kept)


def _musique_record(
    data: Mapping[str, Any], licence: str, counterfactual: bool, group: str
) -> tuple[Record | None, str]:
    source_id = str(data["id"])
    paragraphs = sorted(data["paragraphs"], key=lambda p: int(p["idx"]))
    steps = list(data["question_decomposition"])
    answerable = bool(data.get("answerable", True))
    question = detokenize(str(data["question"]))
    answer = detokenize(str(data["answer"]))
    aliases = [detokenize(str(a)) for a in data.get("answer_aliases", ())]
    texts = {int(p["idx"]): detokenize(str(p["paragraph_text"])) for p in paragraphs}
    step_questions = [detokenize(str(s["question"])) for s in steps]
    step_answers = [detokenize(str(s["answer"])) for s in steps]
    supports = [s.get("paragraph_support_idx") for s in steps]
    if answerable and any(s is None or int(s) not in texts for s in supports):
        return None, "skipped_missing_support"
    if any(int(n) > i for i, q in enumerate(step_questions) for n in _HASH_RE.findall(q)):
        return None, "skipped_bad_reference"  # "#4" in a step that has no fourth before it

    substitutions: dict[str, str] = {}
    if counterfactual:
        persons = _person_answers(step_questions, step_answers)
        substitutions = _counterfactual_names(
            source_id,
            [*step_answers, answer, *aliases],
            persons=persons,
            paragraphs=[*texts.values(), question, *step_questions],
        )
        if not substitutions:
            return None, "skipped_no_names"
        sub = _substituter(substitutions)
        before, answer_before = texts, answer
        texts = {k: sub(v) for k, v in texts.items()}
        question, answer = sub(question), sub(answer)
        step_questions = [sub(q) for q in step_questions]
        step_answers = [sub(a) for a in step_answers]
        if answerable and _split_names(
            {renamed for a in (answer_before, *aliases) if (renamed := sub(a)) != a},
            " ".join(texts[int(s)] for s in supports),
        ):
            return None, "skipped_split_names"
        # An alias no substitution touches is the real name: it must not count as right.
        aliases = [renamed for a in aliases if (renamed := sub(a)) != a]
        if texts == before:
            return None, "skipped_no_names"  # no paragraph names them: not counterfactual
        if answerable and any(
            a.lower() not in texts[int(s)].lower() for a, s in zip(step_answers, supports)
        ):
            return None, "skipped_counterfactual_unverified"

    titles: dict[str, str] = {}
    for p in paragraphs:
        titles.setdefault(detokenize(str(p["title"])), f"s{len(titles):02d}")
    sources = tuple(
        Source(id=sid, title=title, licence=licence, uri=wikipedia_url(title))
        for title, sid in titles.items()
    )
    chunks = tuple(
        Chunk(
            id=f"c{int(p['idx']):02d}",
            source=titles[detokenize(str(p["title"]))],
            text=texts[int(p["idx"])],
        )
        for p in paragraphs
    )
    graph = KnowledgeGraph(
        id=f"musique-{slug(source_id)}", version="1.0", sources=sources, chunks=chunks
    )

    rounds = []
    resolved = []
    for index, step_question in enumerate(step_questions):
        text = _resolve(step_question, step_answers)
        resolved.append(text)
        support = supports[index]
        expect = (f"c{int(support):02d}",) if answerable and support is not None else ()
        rounds.append(
            TraceRound({"action": "query", "queries": [{"op": "search", "text": text}]}, expect)
        )
    rounds.append(TraceRound({"action": "answer"}))

    if answerable:
        citations = tuple(dict.fromkeys(f"c{int(s):02d}" for s in supports))
        found = "; ".join(
            f"{q if q.endswith('?') else q + ':'} {a} {cite(f'c{int(s):02d}')}"
            for q, a, s in zip(resolved, step_answers, supports)
        )
        reply = f"{found}. The answer is {answer}."
        keys: tuple[str, ...] = (answer,)
    else:
        citations, reply, keys = (), NOT_IN_CONTEXT, ()

    kept = _aliases(answer, aliases, [question, *step_answers[:-1]]) if answerable else []
    lineage: tuple[Mapping[str, Any], ...] = ()
    if counterfactual:
        lineage = (
            {
                "op": "counterfactual",
                "patch": "import",
                "author": GENERATOR,
                "reason": "answer entities replaced by invented names",
            },
        )
    record = Record(
        id=f"mq.{slug(source_id)}" + (".cf" if counterfactual else ""),
        task_type="query_trace",
        split="train",
        group=group,
        question=question,
        answer=reply,
        answerable=answerable,
        context=ContextBundle.from_graph(graph, ()),
        provenance=Provenance(
            generator=GENERATOR,
            generator_version=GENERATOR_VERSION,
            source=f"musique:{source_id}",
            licence=licence,
            params={
                "format": "musique",
                "counterfactual": counterfactual,
                **({"substitutions": substitutions} if substitutions else {}),
                **({"answer_aliases": kept} if kept else {}),
            },
            lineage=lineage,
        ),
        citations=citations,
        answer_keys=keys,
        trace=Trace(pattern="decomposed", graph=graph, rounds=tuple(rounds)),
    )
    return record, "converted" if answerable else "converted_unanswerable"


_PTB_QUOTED_RE = re.compile(r"\s*``\s*(.*?)\s*''\s*", re.DOTALL)
_CONTRACTION_RE = re.compile(r"(\w) (n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)
_SPACE_BEFORE_RE = re.compile(r"\s+([,.;:!?%)\]])")
_SPACE_AFTER_RE = re.compile(r"([(\[])\s+")


def detokenize(text: str) -> str:
    """Undo Penn-Treebank tokenization in MuSiQue text.

    ````quoted''`` (with spaces on either side, as the source has them) becomes
    ``"quoted"``; ``wo n't`` -> ``won't``, ``is n't`` -> ``isn't``, ``it 's`` ->
    ``it's``; no space before ``,.;:!?%)]`` or after ``([``. Hyphens spaced as
    `` - `` are left alone (they are also dashes).
    """
    text = _PTB_QUOTED_RE.sub(lambda m: f' "{m.group(1)}" ', text)
    text = text.replace("``", '"').replace("''", '"')
    text = _CONTRACTION_RE.sub(r"\1\2", text)
    text = re.sub(r"\b([Ww])o n't\b", r"\1on't", text).replace("ca n't", "can't")
    text = _SPACE_BEFORE_RE.sub(r"\1", text)
    text = _SPACE_AFTER_RE.sub(r"\1", text)
    return " ".join(text.split())


def _resolve(question: str, answers: list[str]) -> str:
    """A sub-question with ``#k`` replaced by answer ``k`` (``A >> B`` -> ``A B``)."""
    text = _HASH_RE.sub(lambda m: answers[int(m.group(1)) - 1], question)
    if " >> " in text:
        head, _, tail = text.partition(" >> ")
        text = f"{head.strip()} {tail.strip()}"
    return text.strip()


_NAME_LIKE = re.compile(r"^[A-Z][^\d]*[A-Za-z]$")
_SYLLABLES = ("ka", "lo", "mir", "ven", "dra", "sul", "tor", "nel", "rav", "zen", "bri", "qua")


#: MuSiQue sub-question relations (``#1 >> relation``) whose answer is a person.
PERSON_RELATIONS = frozenset(
    {
        "author",
        "cast member",
        "child",
        "composer",
        "creator",
        "director",
        "father",
        "founded by",
        "lyrics by",
        "mother",
        "performer",
        "producer",
        "screenwriter",
        "sibling",
        "spouse",
    }
)
#: Natural-language sub-questions that ask for a person ("who wrote ...").
_PERSON_QUESTION_RE = re.compile(
    r"^(?:who(?:'s| is| was)(?! the (?:manufacturer|publisher|developer|owner|operator|"
    r"record label|broadcaster|company|network|team|country|organization|band|group)\b)"
    r"|who (?:sings|sang|wrote|plays|played|fathered|signed|said|created|scored|served|"
    r"founded|composed|designed|directed|painted|married|invented)\b|whom is)",
    re.IGNORECASE,
)


def _person_answers(questions: Sequence[str], answers: Sequence[str]) -> frozenset[str]:
    """Answers of sub-questions that ask for a person (by relation or question form)."""
    persons = set()
    for question, answer in zip(questions, answers, strict=True):
        if " >> " in question:
            relation = question.split(" >> ", 1)[1].strip()
            if relation in PERSON_RELATIONS:
                persons.add(answer)
        elif _PERSON_QUESTION_RE.match(question.strip()):
            persons.add(answer)
    return frozenset(persons)


#: Capitalised words that start a sentence or title a name rather than being part of one.
_NOT_NAME_PARTS = frozenset(
    """A After An And As At Before But By Dr During For From He If In Lady Lord Mr Mrs Ms
    Of On Or Prince Princess Queen King Saint Sir She Since St The Their They This To
    When While With""".split()  # noqa: SIM905 - a word block reads better
)
_TOKEN_BEFORE_RE = re.compile(r"([^\s]+)\s+$")


def _short_form(words: Sequence[str], texts: Sequence[str]) -> bool:
    """Whether the last word of a name stands alone in ``texts`` and in no other name.

    "Watt" alone in a paragraph about James Watt is a short form (rename it, or
    the original name leaks). "Union" in "Soviet Union" belongs to another name,
    so renaming "Union" everywhere would be wrong.
    """
    last, before = words[-1], words[-2]
    pattern = re.compile(rf"(?<!\w){re.escape(last)}(?!\w)")
    alone = False
    for text in texts:
        for match in pattern.finditer(text):
            previous = _TOKEN_BEFORE_RE.search(text[: match.start()])
            token = previous.group(1).strip("\"'([") if previous else ""
            if token == before:
                continue  # the full name
            if token[:1].isupper() and token.isalpha() and token not in _NOT_NAME_PARTS:
                return False  # part of another name
            alone = True
    return alone


def _counterfactual_names(
    seed: str,
    answers: list[str],
    persons: frozenset[str] = frozenset(),
    paragraphs: Sequence[str] = (),
) -> dict[str, str]:
    """Invented replacements for name-like answers (capitalised, no digits).

    The last word of a multi-word name is renamed too when the name is one of
    ``persons`` (people are named again by surname) or when the word stands
    alone in ``paragraphs`` and is part of no other name there
    (:func:`_short_form`). Otherwise it is kept: renaming "Union" of "European
    Union" everywhere would also rename "Soviet Union".
    """
    rng = random.Random(f"counterfactual:{seed}")
    out: dict[str, str] = {}
    # Longest first, ties by text: set order varies with the string hash seed.
    for answer in sorted(set(answers), key=lambda a: (-len(a), a)):
        if not _NAME_LIKE.match(answer) or len(answer) < 3 or answer in out:
            continue
        words = answer.split()
        fake = " ".join(
            "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()
            for _ in words
        )
        out[answer] = fake
        # A person is often named again by surname alone: rename it too, or the
        # original name leaks and the paragraph no longer matches the new name.
        if (
            len(words) >= 2
            and all(w[:1].isupper() and w.isalpha() for w in words)
            and len(words[-1]) >= 4
            and (answer in persons or _short_form(words, paragraphs))
        ):
            out.setdefault(words[-1], fake.split()[-1])
    return out


def _split_names(accepted: Iterable[str], support: str) -> bool:
    """Whether the supporting text gives one answer two unrelated invented names.

    Aliases are renamed one by one, so "U.S." and "United States" become two places.
    A model that reads the passage then gives a name the record counts as wrong.
    """
    words = [
        set(re.findall(r"\w+", name))
        for name in accepted
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", support)
    ]
    return any(not a & b for i, a in enumerate(words) for b in words[i + 1 :])


def _substituter(substitutions: Mapping[str, str]) -> Callable[[str], str]:
    names = sorted(substitutions, key=len, reverse=True)
    pattern = re.compile("|".join(rf"(?<!\w){re.escape(n)}(?!\w)" for n in names))
    return lambda text: pattern.sub(lambda m: substitutions[m.group(0)], text)


IMPORTERS: dict[str, Importer] = {
    "wordnet": Importer(
        format="wordnet",
        title="Princeton WordNet 3.0 and Open Multilingual Wordnet 1.4",
        url="https://github.com/nltk/nltk_data/tree/gh-pages/packages/corpora",
        licence=WORDNET_LICENCE,
        licence_evidence="wordnet/LICENSE and omw-1.4/{ita,mcr}/LICENSE (CC BY 3.0 for Italian and Spanish)",
        convert=_wordnet,
    ),
    "musique": Importer(
        format="musique",
        title="MuSiQue",
        url=MUSIQUE_URL,
        licence="CC-BY-SA-4.0",
        licence_evidence=(
            "README, section Data: MuSiQue is distributed under a CC BY 4.0 License; "
            "its paragraphs are Wikipedia text (CC BY-SA, en.wikipedia.org/wiki/"
            "Wikipedia:Copyrights), and CC BY works may be incorporated into CC BY-SA "
            "works (creativecommons.org/faq), so the records are CC BY-SA 4.0"
        ),
        convert=_musique,
    ),
    "kqapro": Importer(
        format="kqapro",
        title="KQA Pro",
        url="https://github.com/shijx12/KQAPro_Baselines",
        licence="CC-BY-SA-4.0",
        licence_evidence=(
            "KQAPro_Baselines README (the authors' repository): 'This dataset is licensed "
            "under a Creative Commons Attribution-ShareAlike 4.0 International'; the "
            "repository code is MIT; the third-party Hugging Face mirror drt/kqa_pro "
            "labels the data MIT, which the authors do not state"
        ),
        convert=_kqapro,
    ),
    "opc-sft": Importer(
        format="opc-sft",
        title="OpenCoder opc-sft-stage2 (educational_instruct)",
        url="https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2",
        licence="MIT",
        licence_evidence=(
            "dataset card (README.md front matter 'license: mit') at revision "
            "7d28f40d579edd7c24402d17d0c7639f991e6f8d; educational_instruct was generated by "
            "the OpenCoder authors from their own algorithmic corpus; the evol_instruct and "
            "mceval_instruct parts copy other datasets and are not read"
        ),
        convert=_opcsft,
    ),
}
