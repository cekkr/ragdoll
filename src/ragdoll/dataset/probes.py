"""Let a supervisor model word probe questions in advance.

The questions :mod:`ragdoll.probes` composes name each relation by its predicate
("What is the employer of that person?"). A model that only matches words can
answer those. An *indirect* wording ("Which organization does that person work
for?") needs the link between how people say it and what the graph calls it.

``python -m ragdoll.dataset.probes CONFIG`` (``kind = "teacher"`` with
``[wordings]``) composes probes from the graphs of a dataset, asks the
``[inference]`` model to word their graph parts differently, and keeps a wording
only if :func:`check_wording` finds no problem. It runs once, before training or
probing. The supervisor sees the question only: it never sees, writes or grades an
answer, and operations, facts and expected answers stay those code derived.

Output in ``runs/teacher/<UTC>-<name>/``: ``probes.jsonl`` (probes with both
wordings, read by ``[probe] wordings_run``), ``results.jsonl`` (every reply and its
problems) and ``wordings.json``. The test split is refused. Exit status: 0, 2.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, GGUFModel, ModelLoadError
from ragdoll.config import ConfigError, RunConfig, add_override_argument, load_run_config
from ragdoll.dataset.synth import asks_for, parse_reply
from ragdoll.dataset_files import DatasetError, load_dataset, load_manifest, locate_dataset
from ragdoll.grounding import unsupported
from ragdoll.probes import (
    GRAPH_OPS,
    PROBE_COMPOSER_VERSION,
    Part,
    Probe,
    composable,
    compose,
    group_graph,
    mentions,
    source_name,
    spread,
    taught_ids,
    write_probes,
)
from ragdoll.records import SPLITS, Record, RecordError
from ragdoll.runs import create_run_dir, model_state, write_json

#: Version of the prompt below and of :func:`check_wording`.
WORDING_PROMPT_VERSION = "1"
WORDING_CHECKS_VERSION = "1"
PROBES_FILE = "probes.jsonl"
RESULTS_FILE = "results.jsonl"
REPORT_FILE = "wordings.json"

WORDING_SYSTEM = (
    "You reword short questions so that they ask for exactly the same thing in other words. "
    "You get a JSON list of parts that belong together. Reply with one JSON object "
    '{"parts": [...]} that holds one reworded part per given part, in the same order. Say '
    "what a relation means instead of repeating its name. Keep every name exactly as written. "
    "Keep words like 'that person' or 'part 1' that point to an earlier part. Keep what is asked for and "
    "in which direction. A part that asks for every entry must still ask for all of them. Add "
    "no names, numbers, hints or answers."
)
#: Worked examples, about things no dataset contains.
WORDING_EXAMPLES = (
    (
        [
            "What is the director of Oakmere Trust?",
            "What is the employer of that person?",
            "What is the headquarters of that organization?",
        ],
        [
            "Who runs Oakmere Trust?",
            "Which organization does that person work for?",
            "In which settlement is that organization based?",
        ],
    ),
    (
        [
            "What is the staff count of Pellworth Mill?",
            "What is the region of the answer of part 2?",
            "List every device whose designer is Ada Quill.",
        ],
        [
            "How many people work at Pellworth Mill?",
            "Which region does the answer of part 2 belong to?",
            "Which devices, all of them, did Ada Quill design?",
        ],
    ),
    (
        ['What is the "place of birth" of Ivo Carrand?', "List every terrain recorded for Lowfen."],
        ["Where was Ivo Carrand born?", "What are all the kinds of terrain noted for Lowfen?"],
    ),
)
#: Words every wording may use with a capital letter.
_QUESTION_WORDS = (
    "What Which Who Whom Whose Where When How In At On Of For From By To List Name Give Tell "
    "Find State All Every Each Is Are Was Were Does Did Do Has Have And The A An Under With"
)
_BACK_RE = re.compile(r"\b(that|this|it|its|they|their|them)\b", re.IGNORECASE)
_ALL_RE = re.compile(r"\b(all|every|each|list|everyone|everything)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(r"\b(not|no|never|without|except|other than)\b", re.IGNORECASE)
_PEOPLE_RE = re.compile(
    r"\b(person|persons|people|who|whom|human|humans|everyone)\b", re.IGNORECASE
)

ChatFn = Callable[..., Any]


def wording_messages(parts: Sequence[str]) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": WORDING_SYSTEM}]
    for given, reworded in WORDING_EXAMPLES:
        messages.append({"role": "user", "content": json.dumps(given, ensure_ascii=False)})
        reply = json.dumps({"parts": reworded}, ensure_ascii=False)
        messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "user", "content": json.dumps(list(parts), ensure_ascii=False)})
    return messages


def check_wording(probe: Probe, number: int, text: str, names: dict[str, str]) -> list[str]:
    """Why ``text`` may not stand for part ``number`` (empty: it may).

    ``names`` maps the entity ids of the probe's graph to their names, ``type:<id>``
    to their types.
    """
    part = probe.parts[number]
    problems = []
    if not 10 <= len(text) <= 200 or text[-1] not in "?." or text.count("?") > 1:
        problems.append("not one short question")
    if mentions(part.question, text):
        problems.append("unchanged")
    name = names[part.entity] if part.entity else ""
    if name and name not in text:
        problems.append(f"{name!r} not named verbatim")
    back = re.search(r"\bpart \d\b", part.question)
    if not name and not (back.group(0) in text if back else _BACK_RE.search(text)):
        problems.append("does not point to the earlier part")
    for other, answer in zip(probe.parts, probe.answers, strict=True):
        if other.op not in GRAPH_OPS or answer is None:
            continue
        for value in answer if isinstance(answer, tuple) else (str(answer),):
            if mentions(text, value) and not mentions(name, value):
                problems.append(f"names the answer {value!r}")
    predicate = str(part.predicate)
    if not asks_for(text.replace(name, " ") if name else text, predicate):
        problems.append(f"does not ask for the {predicate}")
    types = " ".join(v for k, v in names.items() if k.startswith("type:"))
    allowed = f"{name} {_QUESTION_WORDS} {part.question} {types}"
    if extra := unsupported(text, allowed):
        problems.append(f"names or numbers not in the question: {extra}")
    if _NEGATION_RE.search(text) and not _NEGATION_RE.search(part.question):
        problems.append("adds a negation")
    if part.op == "lookup" and re.search(r"\b(list|every|each)\b", text, re.IGNORECASE):
        problems.append("asks for a list")
    if part.op != "lookup" and not _ALL_RE.search(text):
        problems.append("does not ask for every entry")
    if part.op == "holders" and not _keeps_direction(part, text):
        problems.append("does not say what to list")
    return problems


def _keeps_direction(part: Part, text: str) -> bool:
    """Whether a reworded ``holders`` part still asks for the things that point there."""
    match = re.match(r"List every (.+?) whose ", part.question)
    kind = match.group(1).split()[-1].casefold() if match else "entry"
    if kind in ("human", "person"):
        return bool(_PEOPLE_RE.search(text))
    return kind == "entry" or kind.rstrip("sy")[:6] in text.casefold()


def word(
    probe: Probe, names: dict[str, str], chat: ChatFn, *, attempts: int, retry_temperature: float
) -> tuple[Probe | None, list[dict[str, Any]]]:
    """``probe`` with every graph part reworded, or ``None``, and the attempts made."""
    asked = [i for i, part in enumerate(probe.parts) if part.op in GRAPH_OPS]
    accepted: dict[int, str] = {}
    tried = []
    for attempt in range(attempts):
        completion = chat(
            wording_messages([probe.parts[i].question for i in asked]),
            temperature=0.0 if attempt == 0 else retry_temperature,
        )
        reply = parse_reply(completion.text) or {}
        texts = reply.get("parts")
        problems: dict[str, list[str]] = {}
        if not isinstance(texts, list) or len(texts) != len(asked):
            problems["reply"] = [f"not a list of {len(asked)} parts"]
        else:
            for i, text in zip(asked, texts, strict=True):
                text = " ".join(str(text).split())
                found = check_wording(probe, i, text, names) if text else ["empty"]
                if found:
                    problems[str(i + 1)] = found
                else:
                    accepted.setdefault(i, text)
        tried.append({"reply": completion.text, "problems": problems})
        if len(accepted) == len(asked):
            parts = tuple(
                dataclasses.replace(part, indirect=accepted.get(i))
                for i, part in enumerate(probe.parts)
            )
            return dataclasses.replace(probe, parts=parts), tried
    return None, tried


def candidates(
    records: Sequence[Record], *, kinds: Sequence[str], limit: int
) -> tuple[list[Probe], dict[str, dict[str, str]], dict[str, tuple[str, str]]]:
    """Probes of the records' graphs, the names in each group, and its split and source.

    Training groups give probes about facts some answer rests on (only those can have
    been learned), validation groups about facts no training graph has.
    """
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if composable(record):
            groups[record.group].append(record)
    trained = [r for r in records if r.split == "train" and composable(r)]
    shown = {f for r in trained if r.trace is not None for f in r.trace.graph.facts}
    probes, names, places = [], {}, {}
    for group, members in sorted(groups.items()):
        graph = group_graph(members)
        split = members[0].split
        taught = {
            f
            for r in members
            if r.trace is not None
            for f in r.trace.graph.facts
            if f.id in taught_ids(r)
        }
        usable = [
            f.id for f in graph.facts if (f in taught if split == "train" else f not in shown)
        ]
        probes += [
            p
            for p in compose(graph, group=group, usable=usable, per_kind=32, limit=limit)
            if p.kind in kinds
        ]
        names[group] = {e.id: e.name for e in graph.entities}
        names[group] |= {f"type:{e.id}": e.type for e in graph.entities}
        places[group] = (split, source_name(members[0]))
    return probes, names, places


def run(config: RunConfig, *, chat: ChatFn | None = None, author: str = "agent:unknown") -> Path:
    """Word the probes ``[wordings]`` asks for; ``chat`` replaces the model."""
    if config.wordings is None:
        raise ConfigError('probe wordings need kind = "teacher" and a [wordings] section')
    settings = config.wordings
    dataset_dir = locate_dataset(settings.dataset_dir, settings.dataset_run)
    manifest = load_manifest(dataset_dir)
    records = [
        r for split in SPLITS if split != "test" for r in load_dataset(dataset_dir, split)[1]
    ]
    probes, names, places = candidates(
        records, kinds=settings.kinds, limit=config.planning.query_limit
    )
    chosen = spread(
        [p for p in probes if places[p.group][0] in settings.splits],
        settings.count,
        lambda p: (p.group, *places[p.group], p.kind),
        lambda p: hashlib.sha256(f"{config.seed}:{p.id}".encode()).hexdigest(),
    )
    if not chosen:
        raise ConfigError(f"{dataset_dir}: no graph gives a probe")
    model = None
    if chat is None:
        model = GGUFModel(config.inference, seed=config.seed)
        gguf = config.inference.resolved_gguf_path()
        commit = model_state(gguf).get("repo_commit")
        author = f"agent:{gguf.name}" + (f"@{commit[:8]}" if commit else "")

        def chat(messages: Sequence[dict[str, str]], temperature: float = 0.0) -> Any:
            return model.chat(list(messages), temperature=temperature, max_tokens=400)

    worded, reasons = [], Counter()
    try:
        run_dir = create_run_dir(config)
        with (run_dir / RESULTS_FILE).open("w", encoding="utf-8") as out:
            for probe in chosen:
                result, tried = word(
                    probe,
                    names[probe.group],
                    chat,
                    attempts=settings.attempts,
                    retry_temperature=settings.retry_temperature,
                )
                if result is not None:
                    worded.append(result)
                else:
                    last = [p for found in tried[-1]["problems"].values() for p in found]
                    reasons.update({re.split(r"[:'\"\[]", p)[0].strip() for p in last})
                row = {
                    "probe": probe.id,
                    "kind": probe.kind,
                    "accepted": result is not None,
                    "plain": probe.question(),
                    "indirect": result.question("indirect") if result is not None else None,
                    "attempts": tried,
                }
                out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                print(f"  [{probe.kind}] {probe.id}: {'ok' if result else 'x'}", flush=True)
    finally:
        if model is not None:
            model.close()
    write_probes(run_dir / PROBES_FILE, worded)
    write_json(
        run_dir / REPORT_FILE,
        {
            "dataset_dir": str(dataset_dir),
            "dataset_version": manifest.get("dataset_version"),
            "composer_version": PROBE_COMPOSER_VERSION,
            "prompt_version": WORDING_PROMPT_VERSION,
            "checks_version": WORDING_CHECKS_VERSION,
            "author": author,
            "asked": len(chosen),
            "accepted": len(worded),
            "accepted_by_kind": dict(sorted(Counter(p.kind for p in worded).items())),
            "accepted_by_split": dict(sorted(Counter(places[p.group][0] for p in worded).items())),
            "refused_for": dict(reasons.most_common()),
        },
    )
    print(f"{len(worded)} of {len(chosen)} probes worded: {run_dir / PROBES_FILE}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.probes",
        description="Let a supervisor model word probe questions in advance.",
    )
    parser.add_argument("config", type=Path, help='run config (kind = "teacher", [wordings])')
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
