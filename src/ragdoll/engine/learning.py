"""Private, append-only evidence journal. Identity and document authority are server inputs."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

from ragdoll.config import EvidenceDocument, LearningConfig, RetrievalConfig
from ragdoll.evidence import Claim, Decision, check_revision, decide, instant
from ragdoll.knowledge import Fact, KnowledgeGraph
from ragdoll.lexicon import attribute_question, load_lexicon, translated_label

TOPIC = ("subject", "predicate", "context")
FIELDS = {*TOPIC, "value", "effective", "action", "replaces", "quote"}
FILTERS = {*TOPIC, "as_of", "known_on", "view", "history"}
MAX_PER_STREAM = 64


def _text(value: Any, key: str, limit: int = 100) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > limit
        or not value.isprintable()
        or any(ch in value for ch in "[]<>|")
    ):
        raise ValueError(f"invalid {key} (use plain text up to {limit} characters)")
    return " ".join(value.split())


def _topic(data: dict[str, Any]) -> tuple[str, str, str]:
    return (
        _text(data.get("subject"), "subject"),
        _text(data.get("predicate"), "predicate"),
        _text(data.get("context", "general"), "context"),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class Journal:
    def __init__(
        self, config: LearningConfig, kg: KnowledgeGraph, retrieval: RetrievalConfig | None = None
    ) -> None:
        self.retrieval = retrieval or RetrievalConfig()
        self.lexicon = (
            load_lexicon(self.retrieval.wordnet_dir) if self.retrieval.wordnet_dir else None
        )
        self.config = config
        self.kg = kg
        self.facts: dict[tuple[str, str], list[Fact]] = {}
        for fact in kg.facts:
            key = kg.entity(fact.subject).name.casefold(), fact.predicate.casefold()
            self.facts.setdefault(key, []).append(fact)
        self.users = {config.owner, *(user.id for user in config.users)}
        config.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not config.path.exists():
            config.path.touch(mode=0o600, exist_ok=True)
        if config.path.stat().st_mode & 0o077:
            raise ValueError("learning database must be private (mode 0600)")
        with self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError(f"unsupported learning database version {version}")
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("expected an empty learning database")
                db.execute("PRAGMA application_id=0x52414744")  # RAGD
                db.execute("PRAGMA user_version=1")
            elif db.execute("PRAGMA application_id").fetchone()[0] != 0x52414744:
                raise ValueError("expected a ragdoll learning database")
            db.execute("""CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY, subject TEXT, predicate TEXT, context TEXT,
                private_to TEXT, origin TEXT, payload TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS topics ON claims(subject, predicate, context)")
        self.refresh()

    def refresh(self) -> None:
        """Read a complete set of approved document editions in one transaction."""
        with self._transaction() as db:
            for document in self.config.documents:
                raw = document.path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if document.sha256 and digest != document.sha256:
                    raise ValueError(f"changed evidence document: {document.path.name}")
                for n, data in _annotations(document, raw.decode()):
                    self._append(
                        db,
                        data,
                        origin=f"doc-{document.origin}",
                        role=document.priority,
                        licence=document.licence,
                        uri=f"{document.path.name}#L{n}@{digest}",
                        private=None,
                    )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.config.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _append(
        self,
        db: sqlite3.Connection,
        data: dict[str, Any],
        *,
        origin: str,
        role: str,
        licence: str,
        uri: str | None,
        private: str | None,
    ) -> str:
        if set(data) - FIELDS:
            raise ValueError("unknown claim fields")
        now = _now()
        subject, predicate, context = _topic(data)
        value = _text(data.get("value"), "value", 240)
        quote = data.get("quote", f"{subject} | {predicate} | {context} | {value}")
        if (
            not isinstance(quote, str)
            or not quote.isprintable()
            or len(quote) > 2000
            or value not in quote
        ):
            raise ValueError("quote must include the stated value and fit on one line")
        claim = Claim(
            "m" + uuid.uuid4().hex[:16],
            subject,
            predicate,
            context,
            value,
            data.get("effective", now[:10]),
            origin,
            role,
            licence,
            now,
            quote,
            uri,
            data.get("action", "assert"),
            data.get("replaces"),
        )
        if not isinstance(claim.action, str) or (
            claim.replaces is not None and not isinstance(claim.replaces, str)
        ):
            raise ValueError("invalid revision")
        prior = [
            Claim(**json.loads(row[0]))
            for row in db.execute(
                """SELECT payload FROM claims WHERE subject=? AND predicate=? AND context=?
            AND origin=? AND private_to IS ?""",
                (*claim.topic, origin, private),
            )
        ]
        for old in prior:
            # Retry and reimport are idempotent even if the surrounding document changed.
            if replace(claim, id=old.id, recorded=old.recorded, uri=old.uri) == old:
                return old.id
        check_revision(claim, prior)
        if len(prior) >= MAX_PER_STREAM:
            raise ValueError("source history full for this topic")
        db.execute(
            "INSERT INTO claims VALUES (?,?,?,?,?,?,?)",
            (claim.id, *claim.topic, private, origin, json.dumps(asdict(claim))),
        )
        return claim.id

    def learn(self, data: dict[str, Any], user: str) -> str:
        if user not in self.users or not isinstance(data, dict):
            raise ValueError("invalid user or claim")
        data = dict(data)
        shared = data.pop("shared", False)
        if "statement" in data:
            text = data.pop("statement")
            allowed = {"context", "effective", "action", "replaces"}
            if not isinstance(text, str) or len(text) > 500 or set(data) - allowed:
                raise ValueError("expected a single statement")
            data.update(_statement(text))
        if not isinstance(shared, bool):
            raise ValueError("shared must be a boolean")  # noqa: TRY004
        with self._transaction() as db:
            return self._append(
                db,
                data,
                origin=f"user-{user}",
                role="own" if shared else "personal",
                licence="user-supplied",
                uri=None,
                private=None if shared else user,
            )

    def lookup(self, question: str, user: str, filters: dict[str, Any] | None) -> Decision | None:
        if user not in self.users:
            raise ValueError("unknown learning user")
        explicit = filters is not None
        if not explicit:
            filters = _parse_question(question)
            # Resolve only an aligned attribute in a plain, single-topic question.
            # Explicit filters, historical requests and writes always retain their keys.
            source, target = self.retrieval.query_language, self.retrieval.graph_language
            if self.lexicon and source != target:
                parsed = attribute_question(question, source)
                if (
                    parsed
                    and len(parsed[1]) == 1
                    and (not filters or set(filters) == {"subject", "predicate"})
                ):
                    subject, labels = parsed
                    predicate = translated_label(self.lexicon, labels[0], source, target)
                    if predicate:
                        translated = {"subject": subject, "predicate": predicate}
                        try:
                            _topic(translated)
                        except ValueError:
                            return None
                        filters = translated
            if filters is None:
                return None
        if not isinstance(filters, dict) or set(filters) - FILTERS:
            raise ValueError("invalid evidence filters")
        topic = _topic(filters)
        now = _now()
        today = now[:10]
        as_of = filters.get("as_of", now)
        known_on = filters.get("known_on", now)
        instant(as_of)
        instant(known_on)
        history = filters.get("history", False)
        view = filters.get("view", "compare")
        if not isinstance(history, bool):
            raise ValueError("history must be a boolean")  # noqa: TRY004
        with closing(sqlite3.connect(self.config.path)) as db:
            rows = db.execute(
                """SELECT payload FROM claims WHERE subject=? AND predicate=? AND context=?
                AND (private_to IS NULL OR private_to=?)""",
                (*(s.casefold() for s in topic), user),
            )
            claims = [Claim(**json.loads(row[0])) for row in rows]
        claims = [
            replace(c, role="peer") if c.role == "own" and c.origin != f"user-{user}" else c
            for c in claims
        ]
        if not explicit and not claims and view != "personal" and "as_of" not in filters:
            return None
        # A new opinion must not replace a matching curated KG fact. Its date is unknown,
        # so use the current snapshot only for a present-day general comparison.
        if (
            topic[2].casefold() == "general"
            and as_of in (today, now)
            and known_on in (today, now)
            and view != "personal"
        ):
            key = topic[0].casefold(), topic[1].casefold()
            for fact in self.facts.get(key, ()):
                value = fact.value if fact.value is not None else self.kg.entity(fact.object).name
                for i, ref in enumerate(fact.sources):
                    source = self.kg.node(ref)
                    claims.append(
                        Claim(
                            f"kg-{fact.id}-{i}",
                            *topic,
                            value,
                            today,
                            f"kg-{ref}",
                            "reviewed",
                            source.licence,
                            now,
                            f"Undated KG snapshot ({source.title}): {value}",
                            source.uri,
                        )
                    )
        return decide(claims, *topic, as_of=as_of, known_on=known_on, view=view, history=history)


def _parse_question(question: str) -> dict[str, Any] | None:
    """Only intercept unambiguous forms. Explicit filters work with any wording."""
    match = re.fullmatch(
        r"(?:what (?:is|was)|show) (?:the |(?P<mine>my ))?(?P<topic>.+?)"
        r"(?: in (?P<context>.+?))?(?: as of (?P<as_of>\d{4}-\d\d-\d\d))?\??",
        question.strip(),
        re.IGNORECASE,
    )
    if not match:
        return None
    data = {k: v for k, v in match.groupdict().items() if v}
    mine = data.pop("mine", None)
    if mine:
        data["view"] = "personal"
    name = data.pop("topic")
    parts = re.split(" of ", name, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        data["predicate"], data["subject"] = parts
    elif mine:
        data.update(subject="self", predicate=name)
    else:
        data.update(subject=name, predicate="definition")
    try:
        _topic(data)
    except ValueError:
        return None
    return data


def _statement(text: str) -> dict[str, str]:
    match = re.fullmatch(
        r"(?:my |the )?(?P<predicate>.+?) of (?P<subject>.+?) is (?P<value>.+?)\.?",
        text,
        re.IGNORECASE,
    )
    if not match:
        personal = re.fullmatch(r"my (.+?) is (.+?)\.?", text, re.IGNORECASE)
        if personal:
            return {
                "subject": "self",
                "predicate": personal[1],
                "value": personal[2],
                "quote": text,
            }
        definition = re.fullmatch(r"(?:the )?(.+?) is (.+?)\.?", text, re.IGNORECASE)
        if definition:
            return {
                "subject": definition[1],
                "predicate": "definition",
                "value": definition[2],
                "quote": text,
            }
        raise ValueError("use 'The <property> of <subject> is <value>' or a claim object")
    return {**match.groupdict(), "quote": text}


def _annotations(document: EvidenceDocument, text: str) -> Iterator[tuple[int, dict[str, Any]]]:
    """Annotations in a text file, or exact quotes anchored in an unmodified publication."""
    found = False
    if document.annotations is not None:
        raw = document.annotations.read_bytes()
        if hashlib.sha256(raw).hexdigest() != document.annotations_sha256:
            raise ValueError("changed document annotations")
        entries = json.loads(raw)
        if not isinstance(entries, list):
            raise ValueError("expected a list of annotations")
        for data in entries:
            if not isinstance(data, dict) or "effective" not in data:
                raise ValueError("expected a dated annotation")
            quote = data.get("quote")
            if not isinstance(quote, str) or not quote or text.count(quote) != 1:
                raise ValueError("quote must occur exactly once in the publication")
            yield text.count("\n", 0, text.index(quote)) + 1, data
            found = True
    else:
        for n, line in enumerate(text.splitlines(), 1):
            if line.startswith("Claim: "):
                data = json.loads(line[7:])
                if not isinstance(data, dict) or "effective" not in data:
                    raise ValueError("expected a dated Claim object")
            elif match := re.fullmatch(r"(\d{4}-\d\d-\d\d) \((.+?)\): (.+)", line):
                data = {**_statement(match[3]), "effective": match[1], "context": match[2]}
            else:
                continue
            yield n, data
            found = True
    if not found:
        raise ValueError(f"no dated claims in {document.path.name}")
