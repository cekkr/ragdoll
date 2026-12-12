"""Teacher patches: model-written rewrites of template text, checked before use.

    python -m ragdoll.dataset.teacher CONFIG     # kind = "teacher" with a [teacher] section

Two kinds of rewrite, written as ``edit`` patches (``ragdoll.dataset.curate``
format) to ``runs/teacher/<UTC>-<name>/patches.jsonl``:

``question``  fictional-world questions (template text) are paraphrased so
              they read as a person would ask them;
``answer``    MuSiQue reference answers (which echo the sub-questions) are
              rewritten as plain sentences that state the answer and the
              facts leading to it, citing each.

The teacher is any chat model (``[inference]``; by default the local reference
GGUF): it only rephrases, it never adds facts. Every rewrite must pass
mechanical checks or it is not used (the record keeps its text):

- question: one question ending in ``?``, every entity name of the original
  kept verbatim, no capitalised word or number that the original lacks, no
  answer key that the original lacks, at least one content word of the
  original kept, a length within half to twice the original's;
- answer: exactly the original citations, every answer key, every
  capitalised word and number found in the question, the cited excerpts or
  the original answer (no invented names or numbers), no refusal, no markup,
  one paragraph of at most 600 characters.

Each record gets ``attempts`` tries: greedy first, then sampled at
``retry_temperature``. ``results.jsonl`` keeps every attempt with its problems
(for review); ``teacher.json`` summarizes. Only ``train`` and ``validation``
records are rewritten: test records change only to fix defects. Apply the
patches with ``[curate] teacher_run``. Exit status: 0 done, 2 config, dataset
or model error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, Completion, GGUFModel, ModelLoadError
from ragdoll.config import (
    ConfigError,
    RunConfig,
    TeacherConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, extract_citations
from ragdoll.dataset_files import DatasetError, load_dataset, load_manifest, locate_dataset
from ragdoll.knowledge import KnowledgeGraph
from ragdoll.records import PATCH_FORMAT_VERSION, SPLITS, Record, RecordError
from ragdoll.runs import create_run_dir, latest_run, model_state, write_json

GENERATOR = "ragdoll.dataset.teacher"
#: Version of the teacher prompts and checks; part of every patch reason. 2: cited facts
#: (KQA Pro answers) are listed under "Excerpts" as ``[id] subject | predicate | value``;
#: prompts with cited chunks only (MuSiQue) are unchanged.
TEACHER_PROMPT_VERSION = "2"
#: Version of the acceptance checks (``check_question``, ``check_answer``). 4: a name may
#: not grow into another ("river of Corardun" → "Corardun River"), and an inverse question
#: may not ask for the relation of the given name ("has X as their employer" → "X's employer"),
#: and answer keys must be in the text, not only in a citation id. 5: the answer to a yes/no
#: question (KQA Pro verify) must start with its verdict, as evaluation reads it there.
TEACHER_CHECKS_VERSION = "5"
PATCHES_FILE = "patches.jsonl"
RESULTS_FILE = "results.jsonl"
REPORT_FILE = "teacher.json"
WORLDS = "ragdoll.dataset.worlds"
IMPORTERS = "ragdoll.dataset.importers"

ChatFn = Callable[..., Completion]

QUESTION_SYSTEM = (
    "You paraphrase questions for a question-answering dataset. Rewrite the question so it "
    "reads naturally, the way a person would ask it. Keep its exact meaning. Keep every name "
    "exactly as written. Do not add information and do not answer it. Reply with the "
    "rewritten question only."
)
ANSWER_SYSTEM = (
    "You rewrite reference answers for a question-answering dataset. Write one to three plain "
    "sentences that first give the final answer and then the facts that lead to it. Put each "
    "citation id in square brackets right after the fact it supports, using exactly the ids of "
    "the draft. Use only facts stated in the excerpts and the draft, and keep names exactly as "
    "written there. No lists, no markdown. Reply with the answer only."
)

_STOP = frozenset(
    {
        "a",
        "after",
        "all",
        "also",
        "although",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "before",
        "both",
        "by",
        "called",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "either",
        "finally",
        "first",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "hence",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "however",
        "i",
        "in",
        "is",
        "it",
        "its",
        "later",
        "least",
        "less",
        "many",
        "more",
        "most",
        "much",
        "name",
        "named",
        "no",
        "not",
        "of",
        "on",
        "one",
        "or",
        "our",
        "second",
        "she",
        "should",
        "since",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "third",
        "this",
        "those",
        "thus",
        "to",
        "two",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "yes",
        "you",
    }
)
_CAPS_RE = re.compile(r"\b[A-Z][\w'’-]*")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)*")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def kind_of(record: Record) -> str | None:
    """``question``, ``answer`` or None (nothing to rewrite)."""
    generator = record.provenance.generator
    if generator == WORLDS:
        return "question"
    if generator == IMPORTERS and record.answerable and record.citations:
        return "answer"
    return None


def record_graph(record: Record) -> KnowledgeGraph:
    if record.trace is not None:
        return record.trace.graph
    assert record.context is not None
    return record.context.graph


def question_messages(record: Record) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": QUESTION_SYSTEM},
        {"role": "user", "content": f"Question: {record.question}"},
    ]


def cited_lines(record: Record) -> list[str]:
    """The record's cited chunks and facts as ``[id] text`` lines, in citation order.

    A fact reads ``subject | predicate | value`` with entity names, so the rewrite
    can use the same names as the draft.
    """
    graph = record_graph(record)
    chunks = {c.id: c for c in graph.chunks}
    facts = {f.id: f for f in graph.facts}
    names = {e.id: e.name for e in graph.entities}
    lines = []
    for cid in record.citations:
        if cid in chunks:
            lines.append(f"[{cid}] {chunks[cid].text}")
        elif cid in facts:
            fact = facts[cid]
            value = fact.value if fact.value is not None else names[str(fact.object)]
            lines.append(f"[{cid}] {names[fact.subject]} | {fact.predicate} | {value}")
    return lines


def answer_messages(record: Record) -> list[dict[str, str]]:
    excerpts = "\n".join(cited_lines(record))
    user = (
        f"Question: {record.question}\n\nExcerpts:\n{excerpts}\n\n"
        f"Draft answer: {record.answer}\n\nRewritten answer:"
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": user},
    ]


def clean(text: str) -> str:
    """The reply without surrounding quotes, labels or whitespace."""
    text = text.strip()
    for label in ("Rewritten answer:", "Rewritten question:", "Question:", "Answer:"):
        if text.startswith(label):
            text = text[len(label) :].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    return text


#: World predicates and relations (``ragdoll.dataset.worlds.SCHEMA``), longest first, and
#: word stems of which a paraphrase must keep one for each that the original asks about.
PREDICATE_STEMS: dict[str, tuple[str, ...]] = {
    "mouth settlement": ("mouth settlement",),
    "source region": ("source region",),
    "founding year": ("found",),
    "release year": ("releas",),
    "birth year": ("born", "birth"),
    "staff count": ("staff", "employ", "worker", "people"),
    "mean depth": ("deep", "depth"),
    "home town": ("hometown", "home", "from"),
    "headquarters": ("headquarter", "based"),
    "population": ("populat", "people", "inhabit", "resident"),
    "profession": ("profession", "occupation", "job"),
    "employer": ("employ", "work"),
    "designer": ("design",),
    "director": ("direct", "lead", "head", "run"),
    "governor": ("govern",),
    "climate": ("climate",),
    "terrain": ("terrain", "landscape"),
    "capital": ("capital",),
    "length": ("long", "length"),
    "sector": ("sector", "industry"),
    "region": ("region",),
    "maker": ("make", "made", "maker", "manufactur", "produc", "build", "built"),
    "river": ("river",),
    "area": ("area", "large", "big", "small", "size"),
    "mass": ("mass", "heav", "weigh", "light"),
}
#: Comparison words of the opposite direction, which a paraphrase must not use.
OPPOSITE = {
    "higher": (
        "lower",
        "smaller",
        "less",
        "fewer",
        "earlier",
        "shorter",
        "shallower",
        "lighter",
        "older",
        "first",
    ),
    "lower": (
        "higher",
        "larger",
        "bigger",
        "greater",
        "more",
        "later",
        "longer",
        "deeper",
        "heavier",
        "younger",
        "last",
    ),
}
_PERSON_RELATIONS = frozenset({"director", "designer", "governor"})
#: Words that talk about the task instead of answering (a rewrite must not use them).
_META_RE = re.compile(
    r"\b(draft|rewritten|rewrite|excerpts?|context|passages?|incorrect(?:ly)?|according to)\b",
    re.IGNORECASE,
)
_NEGATIONS = frozenset({"not", "no", "never", "nor", "neither", "none", "cannot", "nothing"})
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"])")
_WH = ("what", "which", "who", "whom", "whose", "how", "when", "where")
_POSSESSIVE_RE = re.compile(r"(?<=\w)['’]s\b")


def asked_predicates(question: str) -> list[str]:
    """The :data:`PREDICATE_STEMS` phrases ``question`` contains (longest match first)."""
    text = normalize(question)
    found = []
    for phrase in PREDICATE_STEMS:
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            found.append(phrase)
            text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    return found


def _unsupported(text: str, allowed: str) -> list[str]:
    """Capitalised words and numbers of ``text`` that ``allowed`` does not contain."""
    text = _POSSESSIVE_RE.sub("", text)
    allowed_words = words(allowed)
    allowed_numbers = set(_NUMBER_RE.findall(allowed))
    missing = [w for w in _CAPS_RE.findall(text) if not (words(w) <= allowed_words)]
    missing += [n for n in _NUMBER_RE.findall(text) if n not in allowed_numbers]
    return sorted(set(missing))


#: An inverse question: "... has NAME as its RELATION?" or "... whose RELATION is NAME".
_INVERSE_RE = re.compile(
    r"has (?P<name1>[A-Z][^?]*?) as (?:its|their) (?P<rel1>[a-z][a-z ]*?)\?"
    r"|whose (?P<rel2>[a-z][a-z ]*?) is (?P<name2>[A-Z][^?.]*?)[?.]"
)


def check_question(record: Record, text: str) -> list[str]:
    """Problems of a paraphrase of ``record.question`` (empty: usable)."""
    original = record.question
    problems = []
    if "\n" in text or not text.endswith("?") or text.count("?") != 1:
        problems.append("not exactly one question ending in '?'")
    if not 0.5 * len(original) <= len(text) <= 2 * len(original):
        problems.append(f"length {len(text)} outside half to twice the original's")
    if normalize(text) == normalize(original):
        problems.append("unchanged")
    names = sorted({e.name for e in record_graph(record).entities if e.name in original})
    lost = [n for n in names if n not in text]
    if lost:
        problems.append(f"names changed or lost: {lost}")
    # A number can decide the answer (the reading that selects a procedure branch).
    numbers = [n for n in _NUMBER_RE.findall(original) if n not in _NUMBER_RE.findall(text)]
    if numbers:
        problems.append(f"numbers changed or lost: {numbers}")
    first, _, rest = text.partition(" ")
    extra = [w for w in _unsupported(rest, original) if w.lower() not in _STOP]
    if _NUMBER_RE.search(first) and first not in original:
        extra.append(first)
    if extra:
        problems.append(f"words or numbers not in the original: {extra}")
    leaked = [k for k in record.answer_keys if normalize(k) in normalize(text)]
    leaked = [k for k in leaked if normalize(k) not in normalize(original)]
    if leaked:
        problems.append(f"answer in the question: {leaked}")
    said = words(_POSSESSIVE_RE.sub("", text))
    dropped = [
        phrase
        for phrase in asked_predicates(original)
        if not any(
            (stem in normalize(text)) if " " in stem else any(w.startswith(stem) for w in said)
            for stem in PREDICATE_STEMS[phrase]
        )
    ]
    if dropped:
        problems.append(f"asks no longer about: {dropped}")
    for word, opposite in OPPOSITE.items():
        if word in words(original) and said & set(opposite):
            problems.append(f"comparison direction changed ({word})")
    wh = sum(1 for w in _WORD_RE.findall(text.lower()) if w in _WH)
    if wh > max(1, sum(1 for w in _WORD_RE.findall(original.lower()) if w in _WH)):
        problems.append("more than one question")
    # "the river of Corardun" (a settlement) must not become "the Corardun River".
    for name in names:
        for glued in re.finditer(re.escape(name) + r" [A-Z][\w-]*", text):
            if glued.group(0) not in original:
                problems.append(f"name turned into another: {glued.group(0)!r}")
    # "Which person has X as their employer?" must not become "Who is X's employer?".
    inverse = _INVERSE_RE.search(original)
    if inverse:
        name = inverse.group("name1") or inverse.group("name2")
        relation = inverse.group("rel1") or inverse.group("rel2")
        flat = " ".join(text.lower().split())
        if f"{relation} of {name.lower()}" in flat or f"{name.lower()}'s {relation}" in flat:
            problems.append(f"asks for the {relation} of {name} instead")
    who = re.match(r"who (?:is|was) the (\w+)", normalize(text))
    if who and who.group(1) not in _PERSON_RELATIONS:
        problems.append(f"'who' asks for a {who.group(1)}")
    return problems


def check_answer(record: Record, text: str) -> list[str]:
    """Problems of a rewrite of ``record.answer`` (empty: usable)."""
    problems = []
    if not text or "\n" in text or len(text) > 600:
        problems.append("not one paragraph of at most 600 characters")
    if any(mark in text for mark in ("*", "`", "#", "- ", "_")):
        problems.append("markup")
    lowered = normalize(text)
    if NOT_IN_CONTEXT.lower().rstrip(".") in lowered or DO_NOT_KNOW.lower().rstrip(".") in lowered:
        problems.append("refusal")
    cited = extract_citations(text)
    if set(cited) != set(record.citations):
        problems.append(f"citations: {sorted(set(cited))} instead of {sorted(record.citations)}")
    bare = re.sub(r"\[[^\]]*\]", "", text)
    if "[" in bare or "]" in bare:
        problems.append("brackets other than citations")
    # Keys are looked for in the text without citations: "country" is in "[f-q1-country-q16]".
    missing = [k for k in record.answer_keys if normalize(k) not in normalize(bare)]
    if missing:
        problems.append(f"answer keys missing: {missing}")
    allowed = " ".join([record.question, record.answer, *cited_lines(record)])
    unsupported = [
        w for w in _unsupported(re.sub(r"\[[^\]]*\]", " ", text), allowed) if w.lower() not in _STOP
    ]
    if unsupported:
        problems.append(f"words or numbers not in the question, excerpts or draft: {unsupported}")
    if normalize(text) == normalize(record.answer):
        problems.append("unchanged")
    meta = sorted({m.group(0).lower() for m in _META_RE.finditer(text)})
    if meta:
        problems.append(f"talks about the task: {meta}")
    said = set(_WORD_RE.findall(text.lower()))
    negated = sorted(w for w in said if w in _NEGATIONS or w.endswith(("n't", "n’t")))
    draft = set(_WORD_RE.findall(f"{record.question} {record.answer}".lower()))
    if [w for w in negated if w not in draft]:
        problems.append(f"negation not in the draft: {negated}")
    sentences = _SENTENCE_RE.split(bare.strip())
    ends = normalize(f"{sentences[0]} {sentences[-1]}")
    if record.answer_keys and not any(normalize(k) in ends for k in record.answer_keys):
        problems.append("answer not in the first or last sentence")
    verdicts = [normalize(k) for k in record.answer_keys if normalize(k) in ("yes", "no")]
    first = _WORD_RE.findall(lowered)[:1]
    if verdicts and first != verdicts[:1]:
        problems.append(f"does not start with {verdicts[0]!r}")
    return problems


def rewrite(
    record: Record, chat: ChatFn, settings: TeacherConfig, max_attempts: int | None = None
) -> tuple[str | None, list[dict[str, Any]]]:
    """The first rewrite of ``record`` that passes its checks, and every attempt."""
    kind = kind_of(record)
    if kind is None:
        return None, []
    messages = question_messages(record) if kind == "question" else answer_messages(record)
    check = check_question if kind == "question" else check_answer
    attempts = []
    tries = settings.attempts if max_attempts is None else min(settings.attempts, max_attempts)
    for number in range(tries):
        temperature = 0.0 if number == 0 else settings.retry_temperature
        completion = chat(messages, temperature=temperature)
        text = clean(completion.text)
        problems = check(record, text)
        attempts.append({"temperature": temperature, "text": text, "problems": problems})
        if not problems:
            return text, attempts
    return None, attempts


def teacher_patches(
    records: Iterable[Record],
    chat: ChatFn,
    settings: TeacherConfig,
    author: str,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    replies: dict[str, list[str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``edit`` patches for the records of ``settings.splits`` and a summary.

    With ``replies`` (record id → recorded reply texts of an earlier run) the
    recorded replies are checked again, in order, with the current checks; only
    records without recorded replies are given to ``chat``.
    """
    patches: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    problems: Counter[str] = Counter()
    for record in records:
        kind = kind_of(record)
        if record.split not in settings.splits or kind is None:
            continue
        if replies is None or record.id not in replies:
            text, attempts = rewrite(record, chat, settings)
        else:
            recorded = list(replies[record.id])
            text, attempts = rewrite(
                record, _replayed(recorded), settings, max_attempts=len(recorded)
            )
        counts[f"{kind}:tried"] += 1
        for attempt in attempts:
            for problem in attempt["problems"]:
                problems[f"{kind}: {problem.split(':')[0]}"] += 1
        if text is not None:
            counts[f"{kind}:accepted"] += 1
            counts[f"{kind}:accepted_attempt_{len(attempts)}"] += 1
            patches.append(
                {
                    "format": PATCH_FORMAT_VERSION,
                    "patch": f"teacher.{kind}.{record.id}",
                    "op": "edit",
                    "record": record.id,
                    "author": author,
                    "reason": (
                        f"teacher prompt v{TEACHER_PROMPT_VERSION}: {kind} rewrite passed "
                        f"the checks (v{TEACHER_CHECKS_VERSION}) of ragdoll.dataset.teacher"
                    ),
                    "set": {kind: text},
                }
            )
        if on_result is not None:
            original = record.question if kind == "question" else record.answer
            on_result(
                {
                    "record": record.id,
                    "split": record.split,
                    "kind": kind,
                    "original": original,
                    "accepted": text,
                    "attempts": attempts,
                }
            )
    summary = {"counts": dict(sorted(counts.items())), "problems": dict(problems.most_common())}
    return patches, summary


def _replayed(texts: list[str]) -> ChatFn:
    queue = list(texts)

    def chat(messages: Sequence[dict[str, str]], temperature: float = 0.0) -> Completion:
        text = queue.pop(0)
        return Completion(text, None, text, "", 0, 0, "recorded")

    return chat


def recorded_replies(run_dir: Path) -> dict[str, list[str]]:
    """Record id → reply texts of the attempts in a teacher run's ``results.jsonl``."""
    out: dict[str, list[str]] = {}
    with (run_dir / RESULTS_FILE).open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            out[row["record"]] = [a["text"] for a in row["attempts"]]
    return out


def changed_texts(records: Sequence[Record], run_dir: Path) -> list[str]:
    """Ids of ``records`` whose text differs from what a teacher run rewrote."""
    rewrote: dict[str, str] = {}
    with (run_dir / RESULTS_FILE).open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            rewrote[row["record"]] = row["original"]
    return [
        record.id
        for record in records
        if record.id in rewrote
        and rewrote[record.id]
        != (record.question if kind_of(record) == "question" else record.answer)
    ]


def run(config: RunConfig, *, chat: ChatFn | None = None, author: str | None = None) -> Path:
    """Write teacher patches for the dataset ``[teacher]`` names; ``chat`` overrides the model."""
    if config.teacher is None:
        raise ConfigError('teacher patches need kind = "teacher" and a [teacher] section')
    settings = config.teacher
    dataset_dir = locate_dataset(settings.dataset_dir, settings.dataset_run)
    manifest = load_manifest(dataset_dir)
    records: list[Record] = []
    for split in SPLITS:
        if split in settings.splits:
            records += load_dataset(dataset_dir, split)[1]
    if settings.limit is not None:
        records = records[: settings.limit]

    model = None
    replies = None
    reused = None
    changed: list[str] = []
    if settings.reuse_run is not None:
        reused = latest_run("teacher", settings.reuse_run)
        if reused is None:
            raise ConfigError(f"no teacher run named {settings.reuse_run!r}")
        earlier = json.loads((reused / REPORT_FILE).read_text(encoding="utf-8"))
        replies = recorded_replies(reused)
        if Path(earlier["dataset_dir"]).resolve() != dataset_dir.resolve():
            # A rebuilt dataset reuses the replies of the texts that did not
            # change; the changed ones go to the model like a new run.
            for record_id in changed_texts(records, reused):
                replies.pop(record_id, None)
        changed = [
            r.id
            for r in records
            if r.split in settings.splits and kind_of(r) is not None and r.id not in replies
        ]
        if not changed:
            author = earlier.get("author")
            chat = _replayed([])
    if chat is None:
        model = GGUFModel(config.inference, seed=config.seed)
        gguf = config.inference.resolved_gguf_path()
        commit = model_state(gguf).get("repo_commit")
        author = f"agent:{gguf.name}" + (f"@{commit[:8]}" if commit else "")

        def chat(messages: Sequence[dict[str, str]], temperature: float = 0.0) -> Completion:
            return model.chat(list(messages), temperature=temperature, max_tokens=300)

    try:
        run_dir = create_run_dir(config)
        with (run_dir / RESULTS_FILE).open("w", encoding="utf-8") as out:

            def save(result: dict[str, Any]) -> None:
                out.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                mark = "ok" if result["accepted"] is not None else "x"
                print(f"  [{result['kind']}] {result['record']}: {mark}", flush=True)

            patches, summary = teacher_patches(
                records, chat, settings, author or "agent:unknown", on_result=save, replies=replies
            )
    finally:
        if model is not None:
            model.close()
    with (run_dir / PATCHES_FILE).open("w", encoding="utf-8") as out:
        for patch in patches:
            out.write(json.dumps(patch, ensure_ascii=False, sort_keys=True) + "\n")
    write_json(
        run_dir / REPORT_FILE,
        {
            "dataset_dir": str(dataset_dir),
            "dataset_version": manifest.get("dataset_version"),
            "prompt_version": TEACHER_PROMPT_VERSION,
            "checks_version": TEACHER_CHECKS_VERSION,
            "reused_replies_from": str(reused) if reused is not None else None,
            "asked_model": changed,
            "author": author,
            "splits": list(settings.splits),
            "patches": len(patches),
            **summary,
        },
    )
    print(json.dumps(summary["counts"], indent=2))
    print(f"{len(patches)} patches: {run_dir / PATCHES_FILE}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.teacher",
        description="Write checked model rewrites of template text as patch files.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run(load_run_config(args.config, args.overrides))
    except (
        ConfigError,
        DatasetError,
        RecordError,
        ModelLoadError,
        BackendUnavailableError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
