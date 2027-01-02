"""Review worklist from engine request logs: real questions that went wrong.

    python -m ragdoll.dataset.requests LOG [LOG ...] [--out FILE]
        [--reason NAME ...] [--limit N]
        [--drafts FILE --kg ENGINE_KG_JSON --author human:NAME]

``LOG`` is a ``requests.jsonl`` written by the chat CLI or the HTTP API
(``ragdoll.engine.service``), or the run directory holding it. Every request
that shows one of :data:`REASONS` becomes one JSON line of the worklist (to
``--out`` or standard output), with what a reviewer needs to turn it into a
dataset record: the question, the answer, the context items and citations, the
planning errors. Repeated questions (same text up to case and spaces) are
listed once, with how often they were asked.

Reasons:

``error``              the request failed (the log holds the exception)
``refused``            the answer says the context does not contain the answer, or
                       that the model does not know: a retrieval or planning miss,
                       or a question the graph cannot answer
``invalid_citations``  the answer cites ids that were not in its context
``no_citations``       an answer (not a refusal) that cites nothing
``truncated``          generation stopped at ``max_tokens``
``planning_errors``    a planning round recorded invalid plans or repeated queries
``pitfall``            the engine found a known mistake in the answer's code
                       (``[pitfalls] check``): revised, or still there; the entry
                       lists the pitfalls. Production evidence for the catalogue
                       (``python -m ragdoll.engine.pitfalls``) and for training

Entries also carry the answer's token log-probabilities (``mean_logprob``,
``min_logprob``) for the reviewer. They are not a reason: measured with
``python -m ragdoll.finetune.confidence`` on the ``agentic-1k-v3`` baseline, they
do not tell wrong answers from right ones among answers that are not refusals.

It changes nothing and reads only the log: a person or an agent reviews each
entry, writes the correct record as an ``add`` patch (``ragdoll.dataset.curate``,
rules in ``docs/DATASETS.md``) into a training or validation split, never
test, and curates a new dataset version. Request logs can hold personal data
typed by users: the worklist copies questions and answers, so treat it like
the logs (never committed, checked before sharing).

``--drafts FILE`` also writes one draft ``add`` patch per entry that has a
context (:func:`draft_patch`): a ``train`` record with the question, the
context the engine assembled (rebuilt from ``--kg``, the engine graph, e.g.
the ``kg.json`` that ``python -m ragdoll.engine.ingest`` writes for the same
config), the model's answer and valid citations, and a ``review`` object
saying what went wrong. ``review`` is not a patch key, so ``curate`` refuses
the file until a reviewer has corrected the record (answer, citations,
answer keys, task type) and deleted ``review`` from each line they keep:
nothing a model got wrong reaches a dataset unread. Entries whose context
items are not in the graph (another graph version) get no draft.

Exit status: 0 written, 2 unreadable log or graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from ragdoll.code import python_code
from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, ContextBundle
from ragdoll.knowledge import KnowledgeGraph, load_kg
from ragdoll.pitfalls import Pitfall, pitfalls
from ragdoll.records import PATCH_FORMAT_VERSION, RECORD_SCHEMA_VERSION

#: File name the engine service writes (``ragdoll.engine.service.REQUESTS_FILE``).
REQUESTS_FILE = "requests.jsonl"
GENERATOR = "ragdoll.dataset.requests"
GENERATOR_VERSION = "1"
REASONS = (
    "error",
    "refused",
    "invalid_citations",
    "no_citations",
    "truncated",
    "planning_errors",
    "pitfall",
)
_REFUSALS = tuple(s.lower().rstrip(".") for s in (NOT_IN_CONTEXT, DO_NOT_KNOW))


class RequestLogError(ValueError):
    """A request log cannot be read."""


def log_path(path: Path) -> Path:
    """``path`` itself, or the request log inside a run directory."""
    return path / REQUESTS_FILE if path.is_dir() else path


def read_log(path: Path) -> Iterator[dict[str, Any]]:
    """The entries of one request log (errors name the file and line)."""
    path = log_path(path)
    try:
        with path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError as exc:
                    raise RequestLogError(f"{path}:{number}: invalid JSON: {exc}") from exc
                if isinstance(entry, dict) and entry.get("redacted") is True:
                    continue  # Learning sessions never supply material for curation.
                if not isinstance(entry, dict) or "question" not in entry:
                    raise RequestLogError(f"{path}:{number}: not a request entry")
                yield entry
    except OSError as exc:
        raise RequestLogError(f"{path}: cannot read: {exc}") from exc


def is_refusal(answer: str) -> bool:
    text = " ".join(answer.lower().split())
    return any(refusal in text for refusal in _REFUSALS)


def reasons(entry: dict[str, Any]) -> list[str]:
    """Which of :data:`REASONS` apply to one log entry."""
    if "error" in entry:
        return ["error"]
    found = []
    answer = str(entry.get("answer") or "")
    refused = is_refusal(answer)
    if refused:
        found.append("refused")
    if entry.get("invalid_citations"):
        found.append("invalid_citations")
    if not refused and not entry.get("citations"):
        found.append("no_citations")
    if entry.get("finish_reason") == "length":
        found.append("truncated")
    if planning_errors(entry):
        found.append("planning_errors")
    if pitfall_hits(entry):
        found.append("pitfall")
    return found


def pitfall_hits(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Pitfall hits the engine recorded for one request (every draft, then what remained)."""
    report = entry.get("pitfalls") or {}
    hits = [h for draft in report.get("found") or () for h in draft or ()]
    return [h for h in (*hits, *(report.get("remaining") or ())) if isinstance(h, dict)]


def planning_errors(entry: dict[str, Any]) -> list[str]:
    rounds = (entry.get("retrieval") or {}).get("rounds") or []
    return [str(e) for r in rounds if isinstance(r, dict) for e in r.get("errors") or ()]


def _key(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip().casefold()


def worklist(
    logs: Iterable[Path], wanted: Sequence[str] = REASONS
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Worklist entries of ``logs`` (first occurrence of each question) and a summary."""
    entries: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    total = 0
    for path in logs:
        for entry in read_log(path):
            total += 1
            found = [r for r in reasons(entry) if r in wanted]
            if not found:
                continue
            counts.update(found)
            key = _key(str(entry["question"]))
            if key in entries:
                item = entries[key]
                item["asked"] += 1
                item["reasons"] = sorted(set(item["reasons"]) | set(found), key=REASONS.index)
                continue
            retrieval = entry.get("retrieval") or {}
            entries[key] = {
                "log": str(log_path(path)),
                "request_id": entry.get("request_id"),
                "time_utc": entry.get("time_utc"),
                "question": entry["question"],
                "reasons": found,
                "asked": 1,
                "answer": entry.get("answer"),
                "error": entry.get("error"),
                "citations": entry.get("citations", []),
                "invalid_citations": entry.get("invalid_citations", []),
                "context_items": retrieval.get("items", []),
                "planning_rounds": len(retrieval.get("rounds") or ()),
                "planning_errors": planning_errors(entry),
                "finish_reason": entry.get("finish_reason"),
                "mean_logprob": entry.get("mean_logprob"),
                "min_logprob": entry.get("min_logprob"),
                "pitfalls": sorted({str(h.get("pitfall")) for h in pitfall_hits(entry)}),
                "pitfall_revisions": (entry.get("pitfalls") or {}).get("revisions", 0),
            }
    summary = {
        "requests": total,
        "listed": len(entries),
        "by_reason": {r: counts[r] for r in REASONS if counts[r]},
    }
    return list(entries.values()), summary


def lesson_drafts(item: dict[str, Any], catalogue: dict[str, Pitfall]) -> Iterator[dict[str, Any]]:
    """Produce deliberately incomplete, private review drafts, never approved lessons."""
    question = str(item["question"])
    code = python_code(item.get("answer") or "")
    for key in item["pitfalls"] or [""]:
        pitfall = catalogue.get(key)
        digest = hashlib.sha256(f"{_key(question)}|{key}".encode()).hexdigest()[:16]
        yield {
            "id": "rq-" + digest,
            "source": f"request {item['request_id'] or digest}" + (f" / {key}" if key else ""),
            "licence": "",
            "split": "train",
            "reviewed": False,
            "topic": pitfall.name if pitfall else key,
            "trigger": " ".join(question.split()),
            "mistake": pitfall.values["mistake"]
            if pitfall
            else " ".join(str(item.get("answer") or item.get("error") or "").split()),
            "fix": pitfall.values["fix"] if pitfall else "",
            **({"python": code} if code and pitfall and item["pitfall_revisions"] else {}),
        }


def draft_patch(item: dict[str, Any], kg: KnowledgeGraph, author: str) -> dict[str, Any] | None:
    """A draft ``add`` patch for one worklist entry (``None``: nothing to draft).

    The record is a starting point, not a valid record: a reviewer writes the
    answer, keeps the right citations, adds answer keys and picks the task
    type, then removes ``review``.
    """
    items = [i for i in item.get("context_items") or () if i in kg]
    if not items or len(items) != len(item["context_items"]):
        return None
    context = ContextBundle.from_graph(kg, items)
    answer = str(item.get("answer") or "")
    citations = [c for c in item.get("citations") or () if c in context.citable_ids()]
    request_id = str(item.get("request_id") or "")
    digest = hashlib.sha256(_key(str(item["question"])).encode()).hexdigest()[:12]
    record = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "id": f"rq.{digest}",
        "task_type": "fact_qa",
        "split": "train",
        "group": f"request-{digest}",
        "question": item["question"],
        "answer": "" if is_refusal(answer) else answer,
        "answerable": True,
        "citations": citations,
        "answer_keys": [],
        "steps": [],
        "context": context.to_dict(),
        "provenance": {
            "generator": GENERATOR,
            "generator_version": GENERATOR_VERSION,
            "source": f"request:{request_id}",
            "licence": " AND ".join(sorted({s.licence for s in context.graph.sources})) or "none",
            "params": {"graph": f"{kg.id}@{kg.version}"},
            "teacher_model": None,
            "prompt_version": None,
            "lineage": [],
        },
    }
    return {
        "format": PATCH_FORMAT_VERSION,
        "patch": f"rq-{request_id or digest}",
        "op": "add",
        "author": author,
        "reason": "engine request " + (request_id or "?") + ": " + ", ".join(item["reasons"]),
        "record": record,
        "review": {
            "reasons": item["reasons"],
            "model_answer": answer,
            "invalid_citations": item.get("invalid_citations", []),
            "planning_errors": item.get("planning_errors", []),
            "todo": (
                "write the correct answer citing context ids, set answer_keys and task_type "
                "(or answerable false, task_type unanswerable and the refusal sentence when "
                "the context cannot answer), then delete this review object"
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.requests",
        description="List engine requests that went wrong, as candidates for dataset records.",
    )
    parser.add_argument("logs", nargs="+", type=Path, help="requests.jsonl files or run dirs")
    parser.add_argument("--out", type=Path, help="write the worklist here (default: stdout)")
    parser.add_argument(
        "--reason", action="append", choices=REASONS, help="only these reasons (repeatable)"
    )
    parser.add_argument("--limit", type=int, help="at most this many entries")
    parser.add_argument("--drafts", type=Path, help="also write draft add patches here")
    parser.add_argument("--lesson-drafts", type=Path, help="write private JSONL for lesson review")
    parser.add_argument("--kg", type=Path, help="engine graph (KG JSON) for --drafts")
    parser.add_argument("--author", help="patch author for --drafts, e.g. human:NAME")
    args = parser.parse_args(argv)
    if args.drafts and not (args.kg and args.author):
        parser.error("--drafts needs --kg and --author")
    try:
        items, summary = worklist(args.logs, tuple(args.reason or REASONS))
        kg = load_kg(args.kg) if args.kg and (args.drafts or args.lesson_drafts) else None
        catalogue = {p.id: p for p in pitfalls(kg)} if kg and args.lesson_drafts else {}
    except (RequestLogError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.limit is not None:
        items = items[: max(args.limit, 0)]
    if args.lesson_drafts:
        if args.lesson_drafts in (args.out, args.drafts):
            parser.error("--lesson-drafts needs a separate output file")
        try:
            with args.lesson_drafts.open("x", encoding="utf-8") as out:
                summary["lesson_drafts"] = 0
                for item in items:
                    for draft in lesson_drafts(item, catalogue):
                        out.write(json.dumps(draft, ensure_ascii=False) + "\n")
                        summary["lesson_drafts"] += 1
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.drafts and kg is not None:
        drafts = [d for i in items if (d := draft_patch(i, kg, args.author)) is not None]
        args.drafts.write_text(
            "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in drafts), encoding="utf-8"
        )
        summary["drafts"] = len(drafts)
    text = "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in items)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(json.dumps(summary), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
