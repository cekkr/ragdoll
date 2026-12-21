"""OpenCoder importer: programming tasks as ``code`` query traces.

OpenCoder's ``opc-sft-stage2`` (Huang et al., 2024; Hugging Face
``OpenCoder-LLM/opc-sft-stage2``, MIT) has four parts. This importer reads
``educational_instruct``: 118,278 (instruction, code, entry point, test
cases) tuples generated from an algorithmic corpus and checked by running
the tests. Files as distributed (``educational_instruct/train-*.parquet``,
read with pyarrow from the ``code`` extra) or the same rows as JSON Lines
(``seq_id``, ``instruction``, ``output``, ``code``, ``entry_point``,
``testcase``). ``scripts/setup_env.sh --with-opc-sft`` downloads them.

Coding is a skill trained into the weights; what the code must do is graph
data. Each task becomes a ``query_trace`` record with pattern ``code`` over a
small graph:

* a ``function`` entity named after the entry point, with its ``signature``
  (the reference solution's ``def`` line, parsed with :mod:`ast`, never run)
  and up to ``visible_tests`` ``example`` facts: the first single-line tests
  without ``assert`` (``is_palindrome("racecar") == True``). The other tests
  stay hidden and are kept in ``provenance.params.tests`` with the visible
  ones, for evaluation by execution (``[eval] execute_code``);
* with ``[[dataset.imports]] pitfalls`` (a catalogue, :mod:`ragdoll.pitfalls`),
  the pitfalls the task risks — those whose ``risk pattern`` matches the
  reference solution, at most :data:`MAX_PITFALLS` — and
  :data:`DISTRACTOR_PITFALLS` others, each with its ``applies to``,
  ``mistake`` and ``fix`` facts.

The first context lists the signature and every pitfall's ``applies to``;
one planning round asks ``about`` the function and ``about`` each pitfall
the task risks (never the distractors), then the model answers: the code in
a fenced block, a sentence citing the signature and the examples, and one
per pitfall citing its fix. Rounds are checked with the shared reference
semantics like the KQA Pro importer's.

Validation on import (outcomes in the build summary):

* ``skipped_pitfall_<id>``: the reference solution itself makes a catalogued
  mistake (a mutable default argument, ``== None`` ...). It is not taught;
  the counts are a measure of the source data;
* ``skipped_tests_fail``: with ``execute = true`` the reference solution is
  run against all its tests (:func:`ragdoll.code.run_tests`, a child
  process: this *executes dataset code*, so it is off by default) and kept
  only if every test passes;
* ``skipped_syntax``, ``skipped_no_entry_point`` (no top-level ``def`` of that
  name), ``skipped_no_tests``, ``skipped_examples`` (no short single-line
  test to show), ``skipped_long`` (code over :data:`MAX_CODE_CHARS`),
  ``skipped_fence`` (code containing a Markdown fence), ``skipped_duplicate``
  (a ``seq_id`` seen before).

Leakage groups join, over the whole file, tasks that share a function name
(case-insensitive) or the same instruction text (lower case, punctuation and
spaces ignored): the dataset has many variants of one task, under one name
("is_palindrome") or several ("longestprefix", "longestcommonprefix"), and they
must not straddle splits. A group is named after its alphabetically first
function name (``opc-fn-<name>``), so it does not depend on ``limit``.

Licence: the dataset card (revision :data:`OPC_REVISION`) states MIT. The
``evol_instruct`` and ``mceval_instruct`` parts are copies of other datasets
with their own terms and are not read. Pitfall facts come from the
catalogue file and keep its source (``examples/pitfalls``: Apache-2.0).
"""

from __future__ import annotations

import ast
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ragdoll.code import run_tests
from ragdoll.config import ImportConfig
from ragdoll.context import ContextBundle, cite
from ragdoll.graph_query import About, reference_ids
from ragdoll.knowledge import (
    Entity,
    Fact,
    KnowledgeGraph,
    KnowledgeGraphError,
    Source,
    load_kg,
)
from ragdoll.pitfalls import (
    APPLIES,
    FIX,
    MISTAKE,
    Pitfall,
    PitfallError,
    catalogue_problems,
    pitfalls,
)
from ragdoll.records import Provenance, Record, Trace, TraceRound

OPC_REPO = "OpenCoder-LLM/opc-sft-stage2"
OPC_URL = f"https://huggingface.co/datasets/{OPC_REPO}"
#: Dataset revision whose card and files were checked (scripts/setup_env.sh pins it).
OPC_REVISION = "7d28f40d579edd7c24402d17d0c7639f991e6f8d"
FIELDS = ("seq_id", "instruction", "code", "entry_point", "testcase")
MAX_CODE_CHARS = 2000
MAX_EXAMPLE_CHARS = 200
MAX_PITFALLS = 2
DISTRACTOR_PITFALLS = 2
#: Facts an ``about`` may return (the planner's default ``query_limit``).
MAX_ITEMS = 5
#: Pitfall facts a trace graph holds (``about`` returns all of them).
PITFALL_FACTS = (APPLIES, MISTAKE, FIX)


class _Skip(Exception):
    pass


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of an ``educational_instruct`` file: Parquet (pyarrow) or JSON Lines."""
    from ragdoll.dataset.importers import ImportFailed, _lines

    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportFailed(
                "opc-sft: reading Parquet needs pyarrow: pip install -e '.[code]' "
                "(or scripts/setup_env.sh --extras dev,code)"
            ) from exc
        try:
            table = pq.read_table(path)
        except (OSError, ValueError) as exc:
            raise ImportFailed(f"{path}: cannot read Parquet: {exc}") from exc
        missing = [f for f in FIELDS if f not in table.column_names]
        if missing:
            raise ImportFailed(
                f"{path}: missing columns {missing}; only educational_instruct is supported"
            )
        columns = {f: table.column(f).to_pylist() for f in FIELDS}
        return [{f: columns[f][i] for f in FIELDS} for i in range(table.num_rows)]
    rows = [data for _, data in _lines(path, None)]
    for number, row in enumerate(rows, 1):
        missing = [f for f in FIELDS if f not in row]
        if missing:
            raise ImportFailed(f"{path}: row {number}: missing {missing}")
    return rows


def load_catalogue(path: Path) -> KnowledgeGraph:
    from ragdoll.dataset.importers import ImportFailed

    try:
        kg = load_kg(path)
    except (OSError, KnowledgeGraphError) as exc:
        raise ImportFailed(f"{path}: {exc}") from exc
    problems = catalogue_problems(kg)
    if problems:
        raise ImportFailed(f"{path}: not a sound pitfall catalogue: {'; '.join(problems)}")
    return kg


def convert(config: ImportConfig, licence: str) -> Iterator[tuple[Record | None, str]]:
    """Records of one ``educational_instruct`` file (the ``opc-sft`` importer)."""
    from ragdoll.dataset.importers import ImportFailed, pick, slug

    if config.counterfactual:
        raise ImportFailed("opc-sft: counterfactual imports are not implemented")
    catalogue = load_catalogue(config.pitfalls) if config.pitfalls is not None else None
    found = pitfalls(catalogue) if catalogue is not None else ()
    rows = read_rows(config.path)
    subset = slug(config.path.parent.name if config.path.suffix == ".parquet" else config.path.stem)
    keys = [f"opc-{row.get('seq_id')}" for row in rows]
    chosen = pick(keys, config.limit)
    groups = task_groups(rows)
    seen: set[str] = set()
    for key, row, group in zip(keys, rows, groups, strict=True):
        if chosen is not None and key not in chosen:
            continue
        if key in seen:
            yield None, "skipped_duplicate"
            continue
        seen.add(key)
        try:
            task = _Task(row, subset, config, licence, catalogue, found, group)
            yield task.record(), "converted"
        except _Skip as skip:
            yield None, f"skipped_{skip}"
        except (TypeError, ValueError, KeyError, KnowledgeGraphError, PitfallError) as exc:
            raise ImportFailed(f"{config.path}: {key}: malformed: {exc}") from exc


def task_groups(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Leakage group of each row: rows sharing a function name or an instruction, joined."""
    from ragdoll.dataset.importers import slug

    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    names = []
    for row in rows:
        name = "fn:" + str(row.get("entry_point") or "").strip().lower()
        text = "q:" + " ".join(re.findall(r"[a-z0-9]+", str(row.get("instruction") or "").lower()))
        union(name, text)
        names.append(name)
    # Name keys sort before instruction keys, so a root is the first function name.
    return [f"opc-fn-{slug(find(name)[3:]) or 'x'}" for name in names]


def _signature(code: str, name: str) -> str:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        raise _Skip("syntax") from exc
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            return f"{prefix} {name}({ast.unparse(node.args)}){returns}"
    raise _Skip("no_entry_point")


class _Task:
    def __init__(
        self,
        row: Mapping[str, Any],
        subset: str,
        config: ImportConfig,
        licence: str,
        catalogue: KnowledgeGraph | None,
        found: Sequence[Pitfall],
        group: str,
    ) -> None:
        self.seq_id = str(row["seq_id"])
        self.instruction = " ".join(str(row["instruction"] or "").split())
        self.code = str(row["code"] or "").strip("\n")
        self.entry = str(row["entry_point"] or "").strip()
        tests = row["testcase"] or []
        if not isinstance(tests, list):
            raise TypeError("testcase must be a list")
        self.tests = [str(t).strip() for t in tests if str(t).strip()]
        self.subset = subset
        self.config = config
        self.licence = licence
        self.catalogue = catalogue
        self.found = found
        self.group = group
        self.rng = random.Random(f"opc-sft:{subset}:{self.seq_id}")

    def record(self) -> Record:
        from ragdoll.dataset.importers import GENERATOR, GENERATOR_VERSION, slug

        if not self.instruction or not self.entry.isidentifier():
            raise _Skip("no_entry_point")
        if not self.tests:
            raise _Skip("no_tests")
        if len(self.code) > MAX_CODE_CHARS:
            raise _Skip("long")
        if "```" in self.code:
            raise _Skip("fence")
        signature = _signature(self.code, self.entry)
        examples = [
            t.removeprefix("assert ").strip()
            for t in self.tests
            if t.startswith("assert ") and "\n" not in t and len(t) <= MAX_EXAMPLE_CHARS
        ][: self.config.visible_tests]
        if not examples:
            raise _Skip("examples")
        for pitfall in self.found:
            if pitfall.find(self.code):
                raise _Skip(f"pitfall_{pitfall.id}")
        if self.config.execute and not run_tests(self.code, self.tests).all_passed:
            raise _Skip("tests_fail")

        risked = [p for p in self.found if p.at_risk(self.code)]
        self.rng.shuffle(risked)
        risked = sorted(risked[:MAX_PITFALLS], key=lambda p: p.id)
        others = [p for p in self.found if p not in risked and not p.at_risk(self.code)]
        distractors = sorted(
            self.rng.sample(others, min(DISTRACTOR_PITFALLS, len(others))), key=lambda p: p.id
        )

        fn = f"fn-{slug(self.entry)}"
        source = Source(
            id=f"s-opc-{slug(self.seq_id)}",
            title=f"OpenCoder opc-sft-stage2 {self.subset} #{self.seq_id}",
            licence=self.licence,
            uri=OPC_URL,
        )
        sig = Fact(f"{fn}.signature", fn, "signature", value=signature, sources=(source.id,))
        shown = [
            Fact(f"{fn}.example-{i}", fn, "example", value=text, sources=(source.id,))
            for i, text in enumerate(examples, 1)
        ]
        facts = [sig, *shown]
        entities = [Entity(fn, "function", self.entry, (source.id,))]
        sources = [source]
        for pitfall in (*risked, *distractors):
            facts += self._pitfall_facts(pitfall)
            entity = self.catalogue.entity(pitfall.id) if self.catalogue is not None else None
            assert entity is not None
            entities.append(entity)
            for source_id in entity.sources:
                if all(s.id != source_id for s in sources):
                    sources.append(self.catalogue.node(source_id))
        graph = KnowledgeGraph(
            id=f"opc-{self.subset}-{slug(self.seq_id)}",
            version="1",
            sources=tuple(sources),
            entities=tuple(entities),
            facts=tuple(facts),
        )

        first = [sig.id, *(p.facts[APPLIES] for p in (*risked, *distractors))]
        self.rng.shuffle(first)
        queries = [About(fn), *(About(p.id) for p in risked)]
        expect = [f.id for f in shown] + [p.facts[k] for p in risked for k in (MISTAKE, FIX)]
        found: list[str] = []
        for query in queries:
            ids, truncated = reference_ids(graph, query)
            if truncated or len(ids) > MAX_ITEMS:
                raise _Skip("too_many_items")
            found += ids
        if any(e not in found for e in expect) or not set(found) - set(first):
            raise _Skip("round_check")
        rounds = (
            TraceRound(
                {
                    "action": "query",
                    "queries": [{"op": "about", "entity": q.entity} for q in queries],
                },
                tuple(expect),
            ),
            TraceRound({"action": "answer"}),
        )

        question = self.instruction
        if not re.search(rf"(?<![\w.]){re.escape(self.entry)}(?!\w)", question):
            question += f" Name the function {self.entry}."
        lines = [
            f"```python\n{self.code}\n```",
            (
                f"It has the signature {cite(sig.id)} and gives the results of the examples "
                f"{cite(*(f.id for f in shown))}."
            ),
        ]
        for pitfall in risked:
            fix = pitfall.values[FIX]
            lines.append(f"It avoids the pitfall {pitfall.name}: {fix} {cite(pitfall.facts[FIX])}.")
        citations = (sig.id, *(f.id for f in shown), *(p.facts[FIX] for p in risked))
        return Record(
            id=f"oc.{self.subset}.{slug(self.seq_id)}",
            task_type="query_trace",
            split="train",
            group=self.group,
            question=question,
            answer="\n".join(lines),
            answerable=True,
            context=ContextBundle.from_graph(graph, first),
            provenance=Provenance(
                generator=GENERATOR,
                generator_version=GENERATOR_VERSION,
                source=f"opc-sft-stage2:{self.subset}:{self.seq_id}",
                licence=self.licence,
                params={
                    "format": "opc-sft",
                    "revision": OPC_REVISION,
                    "subset": self.subset,
                    "seq_id": self.seq_id,
                    "entry_point": self.entry,
                    "tests": list(self.tests),
                    "visible_tests": len(shown),
                    "pitfalls": [p.id for p in risked],
                    "distractor_pitfalls": [p.id for p in distractors],
                    "catalogue": (
                        None
                        if self.catalogue is None
                        else f"{self.catalogue.id}@{self.catalogue.version}"
                    ),
                    "executed": self.config.execute,
                },
            ),
            citations=citations,
            answer_keys=(f"def {self.entry}(",),
            trace=Trace(pattern="code", graph=graph, rounds=rounds),
        )

    def _pitfall_facts(self, pitfall: Pitfall) -> list[Fact]:
        assert self.catalogue is not None
        return [self.catalogue.node(pitfall.facts[k]) for k in PITFALL_FACTS]
