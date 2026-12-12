"""KQA Pro importer: knowledge-base questions with programs as graph-query traces.

KQA Pro (Cao et al., ACL 2022) pairs ~120K questions over a Wikidata-derived
knowledge base with KoPL programs. Files as distributed by the authors
(``KQAPro_Baselines`` README): ``train.json`` and ``val.json`` (JSON arrays of
``question``, ``sparql``, ``program`` (``function``, ``dependencies``,
``inputs``), ``choices``, ``answer``), ``test.json`` (no answers: not
importable) and ``kb.json`` (``concepts``: ``name``, ``instanceOf``;
``entities``: ``name``, ``instanceOf``, ``attributes`` (``key``, ``value``
with ``type`` string/quantity/date/year, ``value``, ``unit``), ``relations``
(``predicate``, ``object``, ``direction`` forward/backward)). ``kb.json`` is
read from the same directory as the question file.

Programs this importer converts (everything else is skipped and counted as
``skipped_function_<name>``):

* a chain ``Find`` → (``Relate`` | ``FilterConcept``)* → ``QueryAttr`` or
  ``What``: one ``about`` round per ``Relate`` (``"relation": "object"`` when
  KQA follows the relation backwards), then ``about`` the last entity for
  ``QueryAttr``; pattern ``inverse`` when a hop goes backwards, else ``chain``;
* ``SelectBetween`` of two branches: their hops (one round each), then one
  round ``about`` both entities, pattern ``compare``;
* ``QueryRelation`` of two branches (how is A related to B?): their hops, then
  ``about`` A, which returns the one fact from A to B (no query when a hop
  already found it); the answer names its predicate, pattern ``chain``
  (``inverse`` with a backward hop). KQA's answer is always the relation from
  A to B.
* ``Count`` of a ``Relate`` (after any of the above hops): the hops, then one
  ``about`` round that returns every fact of the counted relation; the answer
  lists them and states the number. Only when ``FilterConcept`` removed
  nothing (the context shows relations, not classes; else
  ``skipped_count_filtered``), the count is 1 to :data:`MAX_ITEMS`
  (``skipped_count_zero``, ``skipped_too_many_items``) and matches KQA's;
* ``VerifyStr``, ``VerifyNum``, ``VerifyYear``, ``VerifyDate`` after
  ``QueryAttr`` (is the value equal to, different from, more or less than,
  before or after the one asked?): the trace of the ``QueryAttr`` question;
  the answer starts with Yes or No, states the value and how it compares.
  The verdict is computed from the knowledge base and must equal KQA's
  (``skipped_answer_mismatch``); numbers compare only in the same unit
  (``skipped_verify_unit``).

``And`` of a ``Relate`` branch and a ``Find`` branch keeps the entities of
that name the relation reaches ("the Velmora twinned with Dunmere"): the
trace walks the relation, so the name needs no lookup. ``And`` of two
branches that both walked relations is skipped (``skipped_and_with_hops``).

``Find`` looks a name up among entities; only when no entity has it, among
concepts ("lawyer", "Hebrew"), which then act as entities: facts pointing to
them are found with ``"relation": "object"``. ``FilterConcept`` never keeps a
concept.

Every intermediate set must be one entity (after ``FilterConcept``), every
queried attribute must have one value, and the reply must contain KQA's
answer; otherwise the example is skipped (``skipped_ambiguous``,
``skipped_multivalued``, ``skipped_answer_mismatch``, ...).

Each example gets its own small graph cut from the knowledge base: the facts
the program needs, up to :data:`MAX_ITEMS` facts per queried entity and
direction (the needed ones plus other real facts of that entity, never of the
same predicate, so the answer stays unique and one ``about`` returns all of
them), an anchor fact naming the start entity in the first context, and
:data:`DISTRACTORS` attribute facts of unrelated entities. Rounds are checked
with the shared reference semantics (:func:`ragdoll.graph_query.reference_ids`)
like the world generator's: each returns its expected fact, adds an item and
is not truncated.

Licence: the authors' README states that the dataset is CC BY-SA 4.0 (a
third-party Hugging Face mirror labels it MIT; the authors' statement wins).
Sources point to the Wikidata item of each fact's subject.
"""

from __future__ import annotations

import functools
import json
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragdoll.config import ImportConfig
from ragdoll.context import ContextBundle, cite
from ragdoll.dataset.importers import GENERATOR, GENERATOR_VERSION, ImportFailed, pick, slug
from ragdoll.graph_query import About, reference_ids
from ragdoll.knowledge import PREDICATE_RE, Entity, Fact, KnowledgeGraph, Source
from ragdoll.records import Provenance, Record, Trace, TraceRound

KQAPRO_URL = "https://github.com/shijx12/KQAPro_Baselines"
WIKIDATA_ITEM = "https://www.wikidata.org/wiki/"
#: Items one ``about`` may return in a trace (<= the default ``[planning] query_limit``).
MAX_ITEMS = 5
#: Attribute facts of unrelated entities in the first context.
DISTRACTORS = 2
#: Most ``Relate`` hops converted.
MAX_HOPS = 4
#: Yes/no questions on a queried attribute value.
VERIFY_FUNCTIONS = ("VerifyStr", "VerifyNum", "VerifyYear", "VerifyDate")
#: A number with an optional unit, as ``VerifyNum`` gives it ("3500 second").
NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)(?:\s+(.+))?")


class _Skip(Exception):
    """The example does not fit what this importer converts; the message is the outcome."""


# -- knowledge base ------------------------------------------------------------


@dataclass(frozen=True)
class _Attribute:
    key: str
    text: str
    number: float | None
    unit: str


@dataclass
class KB:
    """The parts of ``kb.json`` the importer uses."""

    names: dict[str, str] = field(default_factory=dict)
    concept_names: dict[str, str] = field(default_factory=dict)
    concepts_of: dict[str, tuple[str, ...]] = field(default_factory=dict)
    by_name: dict[str, list[str]] = field(default_factory=dict)
    concepts_by_name: dict[str, list[str]] = field(default_factory=dict)
    out: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    into: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    attributes: dict[str, list[_Attribute]] = field(default_factory=dict)

    def name(self, node: str) -> str:
        return self.names.get(node) or self.concept_names[node]

    def kind(self, node: str) -> str:
        if node in self.concept_names:
            return "concept"
        concepts = self.concepts_of.get(node, ())
        return self.concept_names.get(concepts[0], "entity") if concepts else "entity"

    def is_a(self, node: str, concept_name: str) -> bool:
        """Whether ``node`` is an instance of a concept named ``concept_name`` (or a subclass)."""
        seen: set[str] = set()
        todo = list(self.concepts_of.get(node, ()))
        while todo:
            concept = todo.pop()
            if concept in seen:
                continue
            seen.add(concept)
            if self.concept_names.get(concept) == concept_name:
                return True
            todo.extend(self.concepts_of.get(concept, ()))
        return False


@functools.lru_cache(maxsize=2)
def load_kb(path: Path, mtime_ns: int = 0) -> KB:
    """Read ``kb.json`` (cached per path and modification time)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        kb = KB()
        for cid, concept in data["concepts"].items():
            kb.concept_names[cid] = str(concept["name"])
            kb.concepts_by_name.setdefault(str(concept["name"]), []).append(cid)
            kb.concepts_of[cid] = tuple(concept.get("instanceOf", ()))
        triples: set[tuple[str, str, str]] = set()
        for eid, entity in data["entities"].items():
            name = str(entity["name"])
            kb.names[eid] = name
            kb.by_name.setdefault(name, []).append(eid)
            kb.concepts_of[eid] = tuple(entity.get("instanceOf", ()))
            kb.attributes[eid] = [
                a
                for raw in entity.get("attributes", ())
                if (a := _attribute(str(raw["key"]), raw["value"])) is not None
            ]
            for rel in entity.get("relations", ()):
                obj, predicate = str(rel["object"]), str(rel["predicate"])
                if rel.get("direction", "forward") == "forward":
                    triples.add((eid, predicate, obj))
                else:
                    triples.add((obj, predicate, eid))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ImportFailed(f"{path}: not a KQA Pro knowledge base: {exc}") from exc
    for subject, predicate, obj in sorted(triples):
        kb.out.setdefault(subject, []).append((predicate, obj))
        kb.into.setdefault(obj, []).append((predicate, subject))
    return kb


def _attribute(key: str, value: Mapping[str, Any]) -> _Attribute | None:
    kind, raw = value.get("type"), value.get("value")
    if raw is None:
        return None
    if kind == "quantity":
        number = float(raw)
        unit = str(value.get("unit") or "1")
        text = _number_text(number)
        return _Attribute(key, text if unit == "1" else f"{text} {unit}", number, unit)
    if kind == "year":
        number = float(raw)
        return _Attribute(key, _number_text(number), number, "year")
    if kind in ("string", "date"):
        text = str(raw).strip()
        return _Attribute(key, text, None, "") if text else None
    return None


def _number_text(number: float) -> str:
    return str(int(number)) if number.is_integer() else repr(number)


# -- conversion -----------------------------------------------------------------


def convert(config: ImportConfig, licence: str) -> Iterator[tuple[Record | None, str]]:
    """Records of one KQA Pro question file (the ``kqapro`` importer)."""
    if config.counterfactual:
        raise ImportFailed("kqapro: counterfactual imports are not implemented")
    kb_path = config.path.with_name("kb.json")
    if not kb_path.is_file():
        raise ImportFailed(f"kqapro: {kb_path} not found; download it from {KQAPRO_URL}")
    kb = load_kb(kb_path, kb_path.stat().st_mtime_ns)
    try:
        examples = json.loads(config.path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ImportFailed(f"{config.path}: invalid JSON: {exc}") from exc
    if not isinstance(examples, list):
        raise ImportFailed(f"{config.path}: expected a JSON array of questions")
    stem = slug(config.path.stem)
    keys = [f"{stem}-{i}" for i in range(len(examples))]
    chosen = pick(keys, config.limit)
    distractor_pool = sorted(e for e, attrs in kb.attributes.items() if attrs)
    for index, data in enumerate(examples):
        if chosen is not None and keys[index] not in chosen:
            continue
        if not isinstance(data, dict) or "answer" not in data or "program" not in data:
            yield None, "skipped_no_answer"
            continue
        try:
            yield _Example(kb, stem, index, data, licence, distractor_pool).record(), "converted"
        except _Skip as skip:
            yield None, f"skipped_{skip}"
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ImportFailed(f"{config.path}: question {index}: malformed: {exc}") from exc


@dataclass
class _Branch:
    """An entity set during program execution, and how it was reached."""

    candidates: list[str]
    start: str | None = None
    #: Hops as [from entity, predicate, direction, to entity (set on resolve)].
    hops: list[list[Any]] = field(default_factory=list)
    #: Everything the last ``Relate`` reached, before filters (``Count`` checks it).
    reached: list[str] = field(default_factory=list)

    @property
    def end(self) -> str:
        """The entity the branch resolved to (after :meth:`resolve`)."""
        node = self.hops[-1][3] if self.hops else self.start
        assert node is not None
        return node

    def resolve(self) -> str:
        if len(self.candidates) != 1:
            raise _Skip("ambiguous")
        node = self.candidates[0]
        if self.start is None:
            self.start = node
        elif self.hops[-1][3] is None:
            self.hops[-1][3] = node
        return node


class _Example:
    def __init__(
        self,
        kb: KB,
        stem: str,
        index: int,
        data: Mapping[str, Any],
        licence: str,
        distractor_pool: Sequence[str],
    ) -> None:
        self.kb = kb
        self.stem = stem
        self.index = index
        self.question = str(data["question"]).strip()
        self.answer = str(data["answer"]).strip()
        self.program = list(data["program"])
        self.licence = licence
        self.pool = distractor_pool
        self.rng = random.Random(f"kqapro:{stem}:{index}")
        self.facts: dict[str, Fact] = {}
        #: KB ids of the entities and concepts the facts so far mention.
        self.nodes: dict[str, None] = {}

    # -- program execution ------------------------------------------------------

    def record(self) -> Record:
        values: list[Any] = []
        for step in self.program:
            function = str(step["function"])
            inputs = [str(i) for i in step.get("inputs", ())]
            deps = [values[d] for d in step.get("dependencies", ())]
            values.append(self._run(function, inputs, deps))
        final = values[-1]
        if not isinstance(final, tuple):
            raise _Skip("no_question")
        if final[0] == "compare":
            return self._compare(*final[1:])
        if final[0] == "relation":
            return self._relation_question(*final[1:])
        if final[0] == "count":
            return self._count(*final[1:])
        if final[0] == "verify":
            return self._verify(*final[1:])
        return self._chain(*final[1:])

    def _run(self, function: str, inputs: list[str], deps: list[Any]) -> Any:
        if function == "Find":
            name = inputs[0]
            found = list(self.kb.by_name.get(name) or self.kb.concepts_by_name.get(name, ()))
            if not found:
                raise _Skip("not_found")
            return _Branch(found)
        if function == "FilterConcept":
            branch = _copy(deps[0])
            branch.candidates = [
                e
                for e in branch.candidates
                if e not in self.kb.concept_names and self.kb.is_a(e, inputs[0])
            ]
            return branch
        if function == "Relate":
            branch = _copy(deps[0])
            node = branch.resolve()
            predicate, direction = inputs[0], inputs[1]
            if direction == "forward":
                found = [o for p, o in self.kb.out.get(node, ()) if p == predicate]
            elif direction == "backward":
                found = [s for p, s in self.kb.into.get(node, ()) if p == predicate]
            else:
                raise _Skip("direction")
            if len(branch.hops) >= MAX_HOPS:
                raise _Skip("too_many_hops")
            branch.hops.append([node, predicate, direction, None])
            branch.candidates = list(dict.fromkeys(found))
            branch.reached = list(branch.candidates)
            return branch
        if function == "And":
            first, second = _copy(deps[0]), _copy(deps[1])
            if first.hops and second.hops:
                raise _Skip("and_with_hops")
            # Keep the branch that walked relations: the other one only names the
            # entity ("the Speed whose original language is Hindi").
            base, other = (second, first) if second.hops else (first, second)
            keep = set(other.candidates)
            base.candidates = [e for e in base.candidates if e in keep]
            return base
        if function == "QueryAttr":
            branch = _copy(deps[0])
            branch.resolve()
            return ("chain", branch, inputs[0])
        if function == "What":
            branch = _copy(deps[0])
            branch.resolve()
            return ("chain", branch, None)
        if function == "SelectBetween":
            first, second = _copy(deps[0]), _copy(deps[1])
            first.resolve()
            second.resolve()
            return ("compare", first, second, inputs[0], inputs[1])
        if function == "QueryRelation":
            first, second = _copy(deps[0]), _copy(deps[1])
            first.resolve()
            second.resolve()
            return ("relation", first, second)
        if function == "Count":
            return ("count", _copy(deps[0]))
        if function in VERIFY_FUNCTIONS:
            queried = deps[0]
            if not (isinstance(queried, tuple) and queried[0] == "chain" and queried[2]):
                raise _Skip("verify_shape")
            op = inputs[1] if len(inputs) > 1 else "="
            return ("verify", queried[1], queried[2], function, inputs[0], op)
        raise _Skip(f"function_{function}")

    # -- traces -------------------------------------------------------------------

    def _walk(self, branch: _Branch) -> _Walk:
        """The facts, queries and answer clauses of a branch's relation hops."""
        assert branch.start is not None
        walk = _Walk(path=[branch.start])
        needed, queries, clauses, path = walk.needed, walk.queries, walk.clauses, walk.path
        for node, predicate, direction, target in branch.hops:
            if direction == "forward":
                fact = self._relation(node, predicate, target)
                queries.append((About(entity=self._eid(node)), fact))
            else:
                fact = self._relation(target, predicate, node)
                queries.append((About(entity=self._eid(node), relation="object"), fact))
            needed.append(fact)
            clauses.append(self._clause(fact))
            path.append(target)
            walk.backward |= direction == "backward"
        return walk

    def _chain(self, branch: _Branch, key: str | None) -> Record:
        if not branch.hops and key is None:
            raise _Skip("trivial")
        walk = self._walk(branch)
        needed, queries, clauses, path = walk.needed, walk.queries, walk.clauses, walk.path
        last = branch.end
        if key is not None:
            fact = self._value(last, key)
            queries.append((About(entity=self._eid(last)), fact))
            needed.append(fact)
            clauses.append(self._clause(fact))
        answer = _sentence(", and ".join(clauses))
        pattern = "inverse" if walk.backward else "chain"
        return self._finish(
            pattern, path[0], path, needed, queries, [[q] for q, _ in queries], answer
        )

    def _relation_question(self, first_branch: _Branch, second_branch: _Branch) -> Record:
        """How is A related to B: the hops to each, then ``about`` A for the fact to B.

        When a hop already found that fact ("the Speed whose original language is
        Hindi": how is it related to Hindi?) no further query is needed.
        """
        first, second = first_branch.end, second_branch.end
        if first == second:
            raise _Skip("relation_shape")
        predicates = {p for p, o in self.kb.out.get(first, ()) if o == second}
        if len(predicates) != 1:
            raise _Skip("multivalued" if predicates else "no_relation")
        walk = self._walk(first_branch).join(self._walk(second_branch))
        fact = self._relation(first, predicates.pop(), second)
        if fact not in walk.needed:
            walk.queries.append((About(entity=self._eid(first)), fact))
            walk.needed.append(fact)
            walk.clauses.append(self._clause(fact))
        return self._finish(
            "inverse" if walk.backward else "chain",
            walk.path[0],
            walk.path,
            walk.needed,
            walk.queries,
            [[q] for q, _ in walk.queries],
            _sentence(", and ".join(walk.clauses)),
            named=[second_branch.start],
        )

    def _count(self, branch: _Branch) -> Record:
        """The hops to the counted entity, then one ``about`` returning every counted fact."""
        if not branch.hops or branch.hops[-1][3] is not None:
            raise _Skip("count_shape")
        if set(branch.candidates) != set(branch.reached):
            raise _Skip("count_filtered")
        if not branch.candidates:
            raise _Skip("count_zero")
        if len(branch.candidates) > MAX_ITEMS:
            raise _Skip("too_many_items")
        if self.answer != str(len(branch.candidates)):
            raise _Skip("answer_mismatch")
        node, predicate, direction, _ = branch.hops[-1]
        before = _Branch([node], branch.start, [list(h) for h in branch.hops[:-1]])
        walk = self._walk(before)
        if direction == "forward":
            counted = [self._relation(node, predicate, t) for t in branch.candidates]
            query = About(entity=self._eid(node))
        else:
            counted = [self._relation(t, predicate, node) for t in branch.candidates]
            query = About(entity=self._eid(node), relation="object")
        counted.sort()
        listed = _listing([f"{self._name_of(self._far(f, direction))} {cite(f)}" for f in counted])
        n = len(counted)
        p = self.facts[counted[0]].predicate
        if direction == "forward":
            clause = f"the {p} of {self.kb.name(node)} is {listed}: {n} in all"
        else:
            verb, their = ("has", "its") if n == 1 else ("have", "their")
            clause = f"{listed} {verb} {self.kb.name(node)} as {their} {p}: {n} in all"
        rounds = [[q] for q, _ in walk.queries] + [[query]]
        return self._finish(
            "inverse" if walk.backward or direction == "backward" else "chain",
            walk.path[0],
            [*walk.path, *branch.candidates],
            [*walk.needed, *counted],
            [*walk.queries, *((query, f) for f in counted)],
            rounds,
            _sentence(", and ".join([*walk.clauses, clause])),
        )

    def _far(self, fact_id: str, direction: str) -> str | None:
        fact = self.facts[fact_id]
        return fact.object if direction == "forward" else fact.subject

    def _verify(self, branch: _Branch, key: str, function: str, asked: str, op: str) -> Record:
        """The ``QueryAttr`` trace; the answer says whether the value fits the question."""
        holds = self._holds(branch.end, key, function, asked, op)
        verdict = "yes" if holds else "no"
        if self.answer.casefold() != verdict:
            raise _Skip("answer_mismatch")
        walk = self._walk(branch)
        fact = self._value(branch.end, key)
        walk.queries.append((About(entity=self._eid(branch.end)), fact))
        walk.needed.append(fact)
        word = (
            {">": "after", "<": "before"}
            if function in ("VerifyYear", "VerifyDate")
            else {
                ">": "more than",
                "<": "less than",
            }
        )
        relation = "" if op in ("=", "!=") else f"{word[op]} "
        # What the value is with respect to the one asked; nothing when it is that value.
        if op == "!=":
            tail = f", not {asked}" if holds else ""
        elif op == "=":
            tail = "" if holds else f", not {asked}"
        else:
            tail = f", {relation}{asked}" if holds else f", not {relation}{asked}"
        clauses = [*walk.clauses, self._clause(fact) + tail]
        answer = f"{verdict.capitalize()}: " + ", and ".join(clauses) + "."
        return self._finish(
            "inverse" if walk.backward else "chain",
            walk.path[0],
            walk.path,
            walk.needed,
            walk.queries,
            [[q] for q, _ in walk.queries],
            answer,
        )

    def _holds(self, node: str, key: str, function: str, asked: str, op: str) -> bool:
        """KoPL's verification of ``node``'s ``key`` value against ``asked``."""
        attrs = [a for a in self.kb.attributes.get(node, ()) if a.key == key]
        if len(attrs) != 1:
            raise _Skip("multivalued" if attrs else "no_value")
        attr = attrs[0]
        if op not in ("=", "!=", "<", ">"):
            raise _Skip("verify_op")
        if function == "VerifyStr":
            if op not in ("=", "!="):
                raise _Skip("verify_op")
            have, want = attr.text.casefold(), asked.strip().casefold()
        elif function == "VerifyNum":
            match = NUMBER_RE.fullmatch(asked.strip())
            if attr.number is None or match is None or attr.unit == "year":
                raise _Skip("verify_value")
            if (match.group(2) or "1") != attr.unit:
                raise _Skip("verify_unit")
            have, want = attr.number, float(match.group(1))
        elif function == "VerifyYear":
            year = _year(attr)
            if year is None or not re.fullmatch(r"-?\d+", asked.strip()):
                raise _Skip("verify_value")
            have, want = year, int(asked)
        else:
            date, wanted = _date(attr.text), _date(asked)
            if attr.number is not None or date is None or wanted is None:
                raise _Skip("verify_value")
            have, want = date, wanted
        if op == "=":
            return have == want
        if op == "!=":
            return have != want
        return have > want if op == ">" else have < want  # type: ignore[operator]

    def _compare(self, first_branch: _Branch, second_branch: _Branch, key: str, op: str) -> Record:
        """The hops to each entity (one round each), then ``about`` both in one round."""
        first, second = first_branch.end, second_branch.end
        if first == second or op not in ("greater", "less"):
            raise _Skip("compare_shape")
        fa, fb = self._value(first, key), self._value(second, key)
        a = self._number(first, key)
        b = self._number(second, key)
        if a.unit != b.unit or a.number == b.number:
            raise _Skip("compare_values")
        higher = op == "greater"
        win, lose = (first, second) if (a.number > b.number) == higher else (second, first)
        wf, lf = (fa, fb) if win == first else (fb, fa)
        word = "higher" if higher else "lower"
        walk = self._walk(first_branch).join(self._walk(second_branch))
        found = _sentence(", and ".join(walk.clauses)) + " " if walk.clauses else ""
        answer = found + (
            f"{self.kb.name(win)} has the {word} {self._predicate(key)}: "
            f"{self.facts[wf].value} {cite(wf)}, against {self.facts[lf].value} {cite(lf)} "
            f"for {self.kb.name(lose)}."
        )
        values = [(About(entity=self._eid(first)), fa), (About(entity=self._eid(second)), fb)]
        rounds = [[q] for q, _ in walk.queries] + [[q for q, _ in values]]
        return self._finish(
            "compare",
            walk.path[0],
            [*walk.path, first, second],
            [*walk.needed, fa, fb],
            [*walk.queries, *values],
            rounds,
            answer,
            named=[second_branch.start],
        )

    def _finish(
        self,
        pattern: str,
        start: str,
        path: Sequence[str],
        needed: Sequence[str],
        queries: Sequence[tuple[About, str]],
        rounds_of: Sequence[Sequence[About]],
        answer: str,
        named: Sequence[str] = (),
    ) -> Record:
        if self.answer.casefold() not in answer.casefold():
            raise _Skip("answer_mismatch")
        on_path = {self._eid(p) for p in path}
        for query in dict.fromkeys(q for q, _ in queries):
            self._fill(query, needed, on_path)
        starts = dict.fromkeys((start, *named))
        first = list(dict.fromkeys(self._anchor(self._eid(n), needed, on_path) for n in starts))
        first += self._distractors(path)
        self.rng.shuffle(first)
        graph = self._graph()
        expect: dict[int, list[str]] = {}
        distinct: dict[int, About] = {}
        for query, fact_id in queries:
            expect.setdefault(id(query), []).append(fact_id)
            distinct[id(query)] = query
        if len({(q.entity, q.relation) for q in distinct.values()}) != len(distinct):
            raise _Skip("repeated_query")  # the planner refuses a query it already ran
        known = set(first)
        rounds: list[TraceRound] = []
        for group in rounds_of:
            found: list[str] = []
            for query in group:
                ids, truncated = reference_ids(graph, query)
                if truncated or len(ids) > MAX_ITEMS:
                    raise _Skip("too_many_items")
                found += ids
            wanted = tuple(f for q in group for f in expect[id(q)])
            if any(w not in found for w in wanted) or not set(found) - known:
                raise _Skip("round_check")
            known.update(found)
            reply = {"action": "query", "queries": [_query_json(q) for q in group]}
            rounds.append(TraceRound(reply, wanted))
        rounds.append(TraceRound({"action": "answer"}))
        return Record(
            id=f"kq.{self.stem}.{self.index:06d}",
            task_type="query_trace",
            split="train",
            group=f"kqapro-{self.stem}-{self._key(min(starts))}",
            question=self.question,
            answer=answer,
            answerable=True,
            context=ContextBundle.from_graph(graph, first),
            provenance=Provenance(
                generator=GENERATOR,
                generator_version=GENERATOR_VERSION,
                source=f"kqapro:{self.stem}:{self.index}",
                licence=self.licence,
                params={
                    "format": "kqapro",
                    "functions": [str(s["function"]) for s in self.program],
                },
            ),
            citations=tuple(needed),
            answer_keys=(self.answer,),
            trace=Trace(pattern=pattern, graph=graph, rounds=tuple(rounds)),
        )

    # -- graph building -----------------------------------------------------------

    def _key(self, node: str) -> str:
        return slug(node.lower())

    def _eid(self, node: str) -> str:
        return f"e-{self._key(node)}"

    def _predicate(self, text: str) -> str:
        predicate = " ".join(text.strip().lower().split())
        if not PREDICATE_RE.fullmatch(predicate):
            raise _Skip("predicate")
        return predicate

    def _add(self, fact: Fact, *nodes: str) -> str:
        for node in nodes:
            self.nodes.setdefault(node, None)
        self.facts.setdefault(fact.id, fact)
        return fact.id

    def _relation(self, subject: str, predicate: str, obj: str) -> str:
        p = self._predicate(predicate)
        fact = Fact(
            id=f"f-{self._key(subject)}-{slug(p)}-{self._key(obj)}",
            subject=self._eid(subject),
            predicate=p,
            object=self._eid(obj),
            sources=(self._source_id(subject),),
        )
        return self._add(fact, subject, obj)

    def _value(self, node: str, key: str) -> str:
        values = {a.text for a in self.kb.attributes.get(node, ()) if a.key == key}
        if len(values) != 1:
            raise _Skip("multivalued" if values else "no_value")
        return self._attribute_fact(node, key, values.pop())

    def _number(self, node: str, key: str) -> _Attribute:
        attrs = [a for a in self.kb.attributes.get(node, ()) if a.key == key]
        if len(attrs) != 1 or attrs[0].number is None:
            raise _Skip("compare_values")
        return attrs[0]

    def _attribute_fact(self, node: str, key: str, text: str) -> str:
        p = self._predicate(key)
        fact = Fact(
            id=f"f-{self._key(node)}-{slug(p)}",
            subject=self._eid(node),
            predicate=p,
            value=text,
            sources=(self._source_id(node),),
        )
        return self._add(fact, node)

    def _clause(self, fact_id: str) -> str:
        fact = self.facts[fact_id]
        target = fact.value if fact.value is not None else self._name_of(fact.object)
        return f"the {fact.predicate} of {self._name_of(fact.subject)} is {target} {cite(fact.id)}"

    def _name_of(self, eid: str | None) -> str:
        return self.kb.name(self._node_of(eid))

    def _node_of(self, eid: str | None) -> str:
        for node in self.nodes:
            if self._eid(node) == eid:
                return node
        raise KeyError(eid)

    def _source_id(self, node: str) -> str:
        return f"s-{self._key(node)}"

    def _fill(self, query: About, needed: Sequence[str], on_path: set[str]) -> None:
        """Other real facts for ``query``'s results, up to :data:`MAX_ITEMS`."""
        node = self._node_of(query.entity)
        have = [
            f
            for f in self.facts.values()
            if (f.subject if query.relation == "subject" else f.object) == query.entity
        ]
        taken = {f.predicate for f in have}
        options: list[tuple[str, Any]] = []
        if query.relation == "subject":
            options += [("attr", a) for a in self.kb.attributes.get(node, ())]
            options += [("out", r) for r in self.kb.out.get(node, ())]
        else:
            options += [("in", r) for r in self.kb.into.get(node, ())]
        self.rng.shuffle(options)
        for kind, option in options:
            if len(have) >= MAX_ITEMS:
                break
            raw = option.key if kind == "attr" else option[0]
            predicate = " ".join(raw.strip().lower().split())
            if predicate in taken or not PREDICATE_RE.fullmatch(predicate):
                continue
            if kind == "attr":
                same = {a.text for a in self.kb.attributes[node] if a.key == option.key}
                if len(same) != 1:
                    continue
                fact_id = self._attribute_fact(node, option.key, option.text)
            elif kind == "out":
                other = option[1]
                if self._eid(other) in on_path:
                    continue
                fact_id = self._relation(node, option[0], other)
            else:
                other = option[1]
                if self._eid(other) in on_path:
                    continue
                fact_id = self._relation(other, option[0], node)
            taken.add(predicate)
            have.append(self.facts[fact_id])

    def _anchor(self, eid: str, needed: Sequence[str], on_path: set[str]) -> str:
        """A fact naming ``eid`` that the question does not need: it lists the entity.

        One of its own facts if it has one, else a fact pointing to it, else
        its class (``instance of``; ``subclass of`` for a concept).
        """
        own = [f.id for f in self.facts.values() if f.subject == eid and f.id not in needed]
        if own:
            return self.rng.choice(own)
        node = self._node_of(eid)
        attrs = [a for a in self.kb.attributes.get(node, ())]
        self.rng.shuffle(attrs)
        taken = {f.predicate for f in self.facts.values() if f.subject == eid}
        for attr in attrs:
            try:
                predicate = self._predicate(attr.key)
            except _Skip:
                continue
            if predicate not in taken:
                return self._attribute_fact(node, attr.key, attr.text)
        pointing = [r for r in self.kb.into.get(node, ()) if self._eid(r[1]) not in on_path]
        self.rng.shuffle(pointing)
        for predicate, other in pointing:
            try:
                fact = self._relation(other, predicate, node)
            except _Skip:
                continue
            if fact not in needed:
                return fact
        # Last: what it is (``instanceOf`` in kb.json), for concepts a superclass.
        predicate = "subclass of" if node in self.kb.concept_names else "instance of"
        for parent in sorted(self.kb.concepts_of.get(node, ())):
            if self._eid(parent) not in on_path:
                return self._relation(node, predicate, parent)
        raise _Skip("no_anchor")

    def _distractors(self, path: Sequence[str]) -> list[str]:
        chosen: list[str] = []
        for node in self.rng.sample(list(self.pool), min(len(self.pool), DISTRACTORS * 4)):
            if len(chosen) >= DISTRACTORS:
                break
            if node in path or self._eid(node) in {f.subject for f in self.facts.values()}:
                continue
            attr = self.rng.choice(self.kb.attributes[node])
            try:
                chosen.append(self._attribute_fact(node, attr.key, attr.text))
            except _Skip:
                continue
        return chosen

    def _graph(self) -> KnowledgeGraph:
        nodes = list(self.nodes)
        named = {f.subject for f in self.facts.values()}
        named |= {f.object for f in self.facts.values() if f.object is not None}
        entities = tuple(
            Entity(
                id=self._eid(n),
                type=self.kb.kind(n),
                name=self.kb.name(n),
                sources=(self._source_id(n),),
            )
            for n in sorted(nodes, key=self._eid)
            if self._eid(n) in named
        )
        cited = {s for f in self.facts.values() for s in f.sources}
        cited |= {s for e in entities for s in e.sources}
        sources = tuple(
            Source(
                id=self._source_id(n),
                title=f"Wikidata: {self.kb.name(n)}",
                licence=self.licence,
                uri=WIKIDATA_ITEM + n if re.fullmatch(r"Q\d+", n) else None,
            )
            for n in sorted(nodes, key=self._eid)
            if self._source_id(n) in cited
        )
        return KnowledgeGraph(
            id=f"kqapro-{self.stem}-{self.index:06d}",
            version="1",
            sources=sources,
            entities=entities,
            facts=tuple(self.facts[i] for i in sorted(self.facts)),
        )


@dataclass
class _Walk:
    """What walking one or two branches' relation hops needs and finds."""

    path: list[str]
    needed: list[str] = field(default_factory=list)
    queries: list[tuple[About, str]] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    backward: bool = False

    def join(self, other: _Walk) -> _Walk:
        return _Walk(
            path=[*self.path, *other.path],
            needed=[*self.needed, *(f for f in other.needed if f not in self.needed)],
            queries=[*self.queries, *other.queries],
            clauses=[*self.clauses, *other.clauses],
            backward=self.backward or other.backward,
        )


def _copy(branch: Any) -> _Branch:
    if not isinstance(branch, _Branch):
        raise _Skip("program_shape")
    return _Branch(
        list(branch.candidates),
        branch.start,
        [list(h) for h in branch.hops],
        list(branch.reached),
    )


def _listing(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _year(attr: _Attribute) -> int | None:
    if attr.unit == "year" and attr.number is not None:
        return int(attr.number)
    date = _date(attr.text) if attr.number is None else None
    return date[0] if date else None


def _date(text: str) -> tuple[int, int, int] | None:
    """``1958-11-30`` or the knowledge base's ``1958/11/30`` as (year, month, day)."""
    match = re.fullmatch(r"(-?\d{1,4})[-/](\d{1,2})[-/](\d{1,2})", text.strip())
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def _query_json(query: About) -> dict[str, str]:
    data = {"op": "about", "entity": query.entity}
    if query.relation != "subject":
        data["relation"] = query.relation
    return data


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."
