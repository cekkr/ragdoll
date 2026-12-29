"""Ask a model about what it has learned so far, and check the answers without a judge.

The held-out evaluation (:mod:`ragdoll.finetune.evaluate`) asks the same kind of
question every time. This one composes new questions for each run
(:mod:`ragdoll.probes`) from the facts the training run had answered from by the
probed step (:mod:`ragdoll.finetune.exposure`), in three slices:

* ``old`` — taught before the recent steps and not since: is it retained?
* ``new`` — first taught in the recent steps: was it acquired?
* ``unseen`` — from the validation split, never in a trained prompt: does it transfer?

The graphs behind all of them, plus background ones, are loaded into **one**
graph store, by default a private cheetah server, so old and new facts compete
in every search. Then:

1. *The store is checked without a model.* Every graph query a probe needs runs on
   it and is compared with the answer computed from the graph itself.
2. *The model answers.* The engine retrieves and plans as in production. The model
   replies with one JSON entry per part and names the facts behind it.
3. *Code compares.* Every part is right or wrong, and a wrong one has a cause: the
   store returned something else, an earlier part was wrong, the planner never
   found the fact, or the model had it and still answered wrong.

``python -m ragdoll.finetune.probe CONFIG`` (``kind = "eval"`` with ``[probe]``)
writes to ``runs/eval/<UTC>-<name>/``: ``graph.json``, ``probes.jsonl`` (questions
with their expected answers), ``probe_answers.jsonl`` and ``probe_metrics.json``.
``[probe] repeat_dir`` asks the probes of such a directory again, for example with
another model, and reports what was learned and lost between the two. During
training, a ``[probe]`` section in the checkpoint-scoring config probes every
scored checkpoint.

Exit status: 0, 1 (the store returned wrong results), 2 (config or data error).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, GGUFModel, ModelLoadError
from ragdoll.config import (
    PROBE_SLICES,
    ConfigError,
    EngineConfig,
    ProbeConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.context import LEGACY_CONTEXT_FORMAT, ContextBundle
from ragdoll.dataset_files import DatasetError
from ragdoll.engine.answer import Engine
from ragdoll.engine.query import QueryBudget, QueryRunner
from ragdoll.engine.retrieval import Retriever, estimate_tokens
from ragdoll.engine.session import open_store
from ragdoll.engine.store import GraphStore, GraphStoreError
from ragdoll.finetune.export import EXPORT_REPORT
from ragdoll.finetune.exposure import Exposure, ExposureError, exposure, history
from ragdoll.finetune.metrics import wilson
from ragdoll.finetune.train import TRAIN_REPORT
from ragdoll.graph_query import Search, query_to_dict, reference_ids
from ragdoll.knowledge import KnowledgeGraph, KnowledgeGraphError, load_kg, save_kg
from ragdoll.probes import (
    GRAPH_OPS,
    PROBE_COMPOSER_VERSION,
    PROBE_FORMAT_VERSION,
    PROBE_MAX_TOKENS,
    WORDINGS,
    FactIndex,
    GraphUnion,
    Probe,
    ProbeError,
    build_probe_messages,
    check,
    compose,
    derive,
    group_graph,
    is_null,
    lookups,
    matches,
    parse_reply,
    path_query,
    read_probes,
    reply_grammar,
    resolve,
    source_name,
    spread,
)
from ragdoll.runs import create_run_dir, latest_run, write_json

#: The only cheetah database probes write; it is reset whenever the graph changes.
PROBE_DATABASE = "ragdoll_probe"
GRAPH_FILE = "graph.json"
PROBES_FILE = "probes.jsonl"
ANSWERS_FILE = "probe_answers.jsonl"
PROBE_METRICS_FILE = "probe_metrics.json"
#: Groups loaded per wanted probe, so that probes the joined graph spoils can be replaced.
SURPLUS = 2
#: Node budget of one store check: a ``path`` may visit more than a request is allowed to.
STORE_NODES = 100_000
#: Why a part is wrong, in the order the causes are ruled out.
CAUSES = ("store", "earlier", "lookup", "answer", "format")

ProbeChatFn = Callable[..., Any]


@dataclass(frozen=True)
class Selected:
    """A probe with its place in this run."""

    probe: Probe
    slice: str
    source: str
    #: Asked before, by the run this one continues or repeats.
    repeated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.probe.to_dict(),
            "slice": self.slice,
            "source": self.source,
            "repeated": self.repeated,
        }


@dataclass
class ProbeSet:
    graph: KnowledgeGraph
    probes: list[Selected]
    #: How the set was chosen, for the report.
    info: dict[str, Any] = field(default_factory=dict)


# -- choosing ------------------------------------------------------------------------


def select(
    learned: Exposure,
    settings: ProbeConfig,
    *,
    seed: int,
    limit: int,
    worded: Mapping[str, Probe] | None = None,
    earlier: Sequence[Probe] = (),
) -> ProbeSet:
    """Choose ``per_slice`` probes per slice and join the graph they are asked on.

    The choice is seeded with ``seed`` and the step, so every checkpoint gets other
    questions and the same call the same ones. It spreads over kinds first, then the
    sources of each kind, then leakage groups. ``worded`` restricts it to probes with
    supervisor wordings. ``earlier`` probes are asked again where they still fit a
    slice, at most ``repeat_share`` of each. ``limit`` is the planner's ``query_limit``.
    """

    def order(*key: str) -> str:
        return hashlib.sha256(":".join((str(seed), str(learned.step), *key)).encode()).hexdigest()

    recent = learned.recent_from(settings.recent_share)
    groups = {**learned.held_out, **learned.train}
    graphs = {name: group_graph(records) for name, records in groups.items()}
    sources = {name: source_name(records[0]) for name, records in groups.items()}
    by_group: dict[str, list[Probe]] = defaultdict(list)
    for probe in (worded or {}).values():
        by_group[probe.group].append(probe)
    pools: dict[str, dict[str, list[Probe]]] = {name: {} for name in settings.slices}
    for name, graph in graphs.items():
        trained = name in learned.train
        facts = {f.id: f for f in graph.facts}
        if worded is None:
            usable = [i for i, f in facts.items()
                      if (f in learned.taught if trained else f not in learned.shown)]  # fmt: skip
            found = compose(graph, group=name, usable=usable, per_kind=32, limit=limit)
        else:
            found = by_group.get(name, [])
        for probe in found:
            if probe.kind not in settings.kinds or not set(probe.facts) <= set(facts):
                continue
            place = learned.slice_of([facts[i] for i in probe.facts], recent)
            if place in pools and trained == (place != "unseen"):
                pools[place].setdefault(name, []).append(probe)

    # Load the groups of repeated probes, then of every slice in turn, then background.
    union, loaded = GraphUnion(), set()
    conflicts = 0

    def load(name: str) -> bool:
        nonlocal conflicts
        if name in loaded:
            return True
        graph = graphs[name]
        size = len(graph.entities) + len(graph.facts) + len(graph.sources)
        if len(union) + size > settings.graph_nodes:
            return False
        if not union.add(graph):
            conflicts += 1
            return False
        loaded.add(name)
        return True

    again = [p for p in earlier if p.group in graphs and load(p.group)]
    queues = {place: sorted(pool, key=lambda n: order(place, n)) for place, pool in pools.items()}
    drawn = {place: Counter() for place in pools}
    for number in range(SURPLUS * settings.per_slice):
        kind = settings.kinds[number % len(settings.kinds)]
        for place, queue in queues.items():
            # A group with a probe of this kind if one is left, from the source used least.
            queue.sort(
                key=lambda n: (
                    all(p.kind != kind for p in pools[place][n]),
                    drawn[place][sources[n]],
                )
            )
            while queue:
                name = queue.pop(0)
                if load(name):
                    drawn[place][sources[name]] += 1
                    break
    probing = len(loaded)
    for name in sorted(graphs, key=lambda n: order("background", n)):
        load(name)

    index = FactIndex(union.graph("probes"))
    nodes = {f.id: f for f in index.kg.facts}
    dropped: Counter[str] = Counter()

    def fits(probe: Probe) -> bool:
        problems = check(index, probe, limit)
        dropped.update({p.split(":")[0] for p in problems})
        return not problems

    chosen: list[Selected] = []
    available = {}
    quota = round(settings.repeat_share * settings.per_slice)
    for place, pool in pools.items():
        repeated = []
        for probe in sorted(again, key=lambda p: order("again", p.id)):
            facts = [nodes[i] for i in probe.facts if i in nodes]
            if (
                len(repeated) < quota
                and len(facts) == len(probe.facts)
                and learned.slice_of(facts, recent) == place
                and fits(probe)
            ):
                repeated.append(probe)
        known = {p.id for p in earlier}
        fresh = [p for name in sorted(pool) if name in loaded for p in pool[name]
                 if p.id not in known and fits(p)]  # fmt: skip
        available[place] = sum(len(found) for found in pool.values())
        picked = spread(
            fresh,
            settings.per_slice - len(repeated),
            lambda p: (p.kind, f"{p.kind}/{sources[p.group]}", p.group),
            lambda p: order("pick", p.id),
            already=repeated,
        )
        chosen += [Selected(p, place, sources[p.group], True) for p in repeated]
        chosen += [Selected(p, place, sources[p.group]) for p in picked]
    info = {
        "step": learned.step,
        "recent_from": recent,
        "learned_records": learned.learned,
        "taught_facts": len(learned.taught),
        "missing_history": learned.history.missing,
        "available": available,
        "groups": {"probed": probing, "background": len(loaded) - probing},
        "groups_left_out": {"conflicting": conflicts},
        "dropped": dict(dropped),
    }
    return ProbeSet(index.kg, chosen, info)


# -- the store, without a model ----------------------------------------------------------


def check_store(
    store: GraphStore, index: FactIndex, probes: Sequence[Probe], limit: int
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Run every graph query the probes need and compare it with the graph itself.

    ``about`` and ``path`` have one right result (:func:`ragdoll.graph_query.reference_ids`).
    A ``search`` for the name of an entity must return that entity. Returns the report
    and, per probe id, whether its queries were all right.
    """
    results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    right: dict[str, bool] = {}
    done: dict[Any, bool] = {}
    for probe in probes:
        queries: list[Any] = list(lookups(index, probe, limit))
        path = path_query(index, probe)
        queries += [path] if path is not None else []
        names = {str(p.entity): index.entity(p.entity).name for p in probe.parts if p.entity}
        targets = {Search(name, kinds=("entity",), limit=limit): i for i, name in names.items()}
        for query in [*queries, *targets]:
            if query not in done:
                started = time.perf_counter()
                result = QueryRunner(store, QueryBudget(max_nodes=STORE_NODES)).run(query)
                elapsed = (time.perf_counter() - started) * 1000
                if query in targets:
                    ok = targets[query] in result.ids
                else:
                    expected = reference_ids(index.kg, query)
                    ok = (tuple(result.ids), result.truncated) == (tuple(expected[0]), expected[1])
                done[query] = ok
                row = {"ok": ok, "ms": elapsed}
                if not ok:
                    row |= {"query": query_to_dict(query), "ids": list(result.ids)}
                results[query_to_dict(query)["op"]].append(row)
        right[probe.id] = all(done[q] for q in [*queries, *targets])
    report = {
        op: {
            "queries": len(rows),
            "right": sum(r["ok"] for r in rows),
            "median_ms": round(median(r["ms"] for r in rows), 2),
            "max_ms": round(max(r["ms"] for r in rows), 2),
        }
        for op, rows in sorted(results.items())
    }
    wrong = [{k: r[k] for k in ("query", "ids")} for rows in results.values() for r in rows
             if not r["ok"]]  # fmt: skip
    return {"ok": not wrong, "operations": report, "wrong": wrong}, right


# -- asking and scoring ------------------------------------------------------------------


def ask(
    chosen: Selected,
    index: FactIndex,
    wording: str,
    chat: ProbeChatFn,
    engine: Engine | None,
    *,
    store_right: bool = True,
) -> dict[str, Any]:
    """One answered and scored probe; without ``engine`` it is asked from memory."""
    probe = chosen.probe
    question = probe.question(wording)
    started = time.perf_counter()
    bundle: ContextBundle | None = None
    row: dict[str, Any] = {
        "probe": probe.id,
        "kind": probe.kind,
        "slice": chosen.slice,
        "source": chosen.source,
        "repeated": chosen.repeated,
        "wording": wording,
        "mode": "memory" if engine is None else "graph",
    }
    if engine is not None:
        retrieval = engine.retrieve(question)
        bundle = retrieval.bundle
        row |= {
            "context_items": list(bundle.items),
            "context_tokens": retrieval.context_tokens,
            "planning_rounds": retrieval.rounds,
        }
    completion = chat(
        build_probe_messages(question, bundle),
        max_tokens=PROBE_MAX_TOKENS,
        grammar=reply_grammar(probe),
    )
    row |= {
        "reply": completion.text,
        "mean_logprob": completion.mean_logprob,
        "seconds": round(time.perf_counter() - started, 2),
    }
    return {**row, **score(probe, index, completion.text, bundle, store_right=store_right)}


def score(
    probe: Probe,
    index: FactIndex,
    text: str,
    bundle: ContextBundle | None,
    *,
    store_right: bool = True,
) -> dict[str, Any]:
    """Compare a reply with the graph, part by part.

    Each part gets ``correct``; ``reasoned`` (it and everything it builds on is
    correct); ``cited`` (a right graph part names exactly the facts it rests on);
    ``consistent`` (a derived part follows from the model's own earlier answers,
    right or not); ``found`` (its facts were in the context) and, if wrong, a
    ``cause`` out of :data:`CAUSES`.
    """
    answers = resolve(index, probe.parts)
    shown = set() if bundle is None else set(bundle.items)
    try:
        replies = parse_reply(text, probe)
        problem = None
    except ProbeError as exc:
        replies, problem = [], str(exc)
    parts: list[dict[str, Any]] = []
    for i, (part, answer) in enumerate(zip(probe.parts, answers, strict=True)):
        earlier = [parts[j] for j in part.of]
        found = set(answer.facts) <= shown
        entry: dict[str, Any] = {"op": part.op, "expected": answer.value, "found": found}
        if problem is not None:
            parts.append(entry | {"correct": False, "reasoned": False, "cause": "format"})
            continue
        reply = replies[i]
        correct = matches(answer.value, reply.value)
        entry |= {
            "value": reply.value,
            "facts": list(reply.facts),
            "correct": correct,
            "reasoned": correct and all(e["reasoned"] for e in earlier),
        }
        if part.op in GRAPH_OPS:
            entry["cited"] = correct and set(reply.facts) == set(answer.facts)
        else:
            names = [index.entity(str(probe.parts[j].entity)).name if probe.parts[j].entity
                     else "" for j in part.of]  # fmt: skip
            own = derive(part.op, [replies[j].value for j in part.of], names)
            entry["consistent"] = matches(own, reply.value)
        if not correct:
            entry["cause"] = (
                "store" if not store_right
                else "earlier" if any(not e["correct"] for e in earlier)
                else "lookup" if bundle is not None and not found
                else "answer"
            )  # fmt: skip
        parts.append(entry)
    return {
        "parts": parts,
        "problem": problem,
        "correct": all(p["correct"] for p in parts),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Metrics of answered probes per slice, kind and source; shares are over parts."""

    def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        parts = [p for row in rows for p in row["parts"]]

        def share(field: str, among: Iterable[Mapping[str, Any]] = parts) -> float | None:
            values = [bool(p[field]) for p in among if field in p]
            return round(sum(values) / len(values), 4) if values else None

        solved = sum(row["correct"] for row in rows) / len(rows)
        absent = [p for p in parts if p["op"] in GRAPH_OPS and is_null(p["expected"])]
        present = [p for p in parts if p["op"] in GRAPH_OPS and not is_null(p["expected"])]
        remembered = [p for p in present if not p["found"]]
        result = {
            "probes": len(rows),
            "parts": len(parts),
            "solved": round(solved, 4),
            "solved_interval": [round(x, 4) for x in wilson(solved, len(rows))],
            "parts_correct": share("correct"),
            "parts_reasoned": share("reasoned"),
            "consistent": share("consistent"),
            "found": share("found", present),
            "cited": share("cited", present),
            "absent_recognized": share("correct", absent),
            "right_without_evidence": share("correct", remembered),
            "causes": dict(Counter(p["cause"] for p in parts if "cause" in p)),
            "median_seconds": round(median(row["seconds"] for row in rows), 2),
        }
        return {k: v for k, v in result.items() if v is not None}

    result = {"all": summary(rows)} if rows else {}
    for name in ("slice", "kind", "source"):
        values = {row[name] for row in rows}
        ordered = [v for v in PROBE_SLICES if v in values] if name == "slice" else sorted(values)
        result[f"by_{name}"] = {v: summary([r for r in rows if r[name] == v]) for v in ordered}
    return result


def agreement(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """How often both wordings of a probe get the same answers, right or wrong."""
    pairs: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["mode"] == "graph":
            pairs[row["probe"]][row["wording"]] = row
    both = [p for p in pairs.values() if len(p) == len(WORDINGS)]
    if not both:
        return None
    same = [
        all(
            matches(a.get("value"), b.get("value"))
            for a, b in zip(p["plain"]["parts"], p["indirect"]["parts"], strict=True)
        )
        for p in both
    ]
    return {"probes": len(both), "same_answers": round(sum(same) / len(same), 4)}


def transitions(
    before: Iterable[Mapping[str, Any]], after: Iterable[Mapping[str, Any]]
) -> dict[str, dict[str, int]]:
    """What changed for probes asked in both runs, by slice of the later one."""
    known = {(r["probe"], r["wording"], r["mode"]): r["correct"] for r in before}
    names = {(True, True): "kept", (True, False): "lost", (False, True): "learned",
             (False, False): "still_wrong"}  # fmt: skip
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for row in after:
        key = (row["probe"], row["wording"], row["mode"])
        if row["mode"] == "graph" and key in known:
            change = names[known[key], row["correct"]]
            result["all"][change] += 1
            result[row["slice"]][change] += 1
    return {place: dict(sorted(counts.items())) for place, counts in result.items()}


# -- a run ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Earlier:
    """The probes and answers of an earlier probe run."""

    run: Path
    probes: list[Selected]
    answers: list[dict[str, Any]]


def read_earlier(run: Path) -> Earlier:
    if not (run / PROBES_FILE).is_file() or not (run / PROBE_METRICS_FILE).is_file():
        raise ConfigError(f"{run} is not a finished probe run")
    version = _json(run / PROBE_METRICS_FILE)["format"]["probe"]
    if version != PROBE_FORMAT_VERSION:
        raise ConfigError(f"{run} used probe format {version}, this is {PROBE_FORMAT_VERSION}")
    probes = read_probes(run / PROBES_FILE)
    rows = _json_lines(run / PROBES_FILE)
    chosen = [Selected(p, r["slice"], r["source"], True) for p, r in zip(probes, rows, strict=True)]
    answers = run / ANSWERS_FILE
    return Earlier(run, chosen, _json_lines(answers) if answers.is_file() else [])


def probe_model(
    config: RunConfig,
    probes: ProbeSet,
    run_dir: Path,
    *,
    chat: ProbeChatFn | None,
    count_tokens: Callable[[str], int] = estimate_tokens,
    earlier: Earlier | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the graph, check the store, ask every probe, and write the report.

    Without ``chat`` only the store is checked.
    """
    settings = _settings(config)
    save_kg(probes.graph, run_dir / GRAPH_FILE)
    _write_lines(run_dir / PROBES_FILE, (p.to_dict() for p in probes.probes))
    index = FactIndex(probes.graph)
    engine_config = EngineConfig(
        kg_path=run_dir / GRAPH_FILE,
        store=settings.store,
        cheetah_port=settings.cheetah_port,
        cheetah_database=PROBE_DATABASE,
    )
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with open_store(engine_config, probes.graph, config.retrieval, workdir=run_dir) as store:
        loaded = time.perf_counter() - started
        store_report, right = check_store(
            store, index, [p.probe for p in probes.probes], config.planning.query_limit
        )
        if chat is not None:
            engine = Engine(
                Retriever(store, config.retrieval, count_tokens=count_tokens),
                chat,
                planning=config.planning,
            )
            wordings = WORDINGS if settings.wording == "both" else (settings.wording,)
            with (run_dir / ANSWERS_FILE).open("w", encoding="utf-8") as out:
                for chosen in probes.probes:
                    for wording in wordings:
                        for source in (engine, None) if settings.closed_book else (engine,):
                            row = ask(
                                chosen,
                                index,
                                wording,
                                chat,
                                source,
                                store_right=right[chosen.probe.id],
                            )
                            rows.append(row)
                            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                            out.flush()
                            print(
                                f"  [{row['slice']}/{row['mode']}] {row['probe']} {row['kind']}: "
                                f"{sum(p['correct'] for p in row['parts'])}/{len(row['parts'])}",
                                flush=True,
                            )
    report: dict[str, Any] = {
        **(extra or {}),
        "format": {
            "probe": PROBE_FORMAT_VERSION,
            "composer": PROBE_COMPOSER_VERSION,
            "context": LEGACY_CONTEXT_FORMAT,  # probes hold facts only
        },
        "selection": probes.info,
        "probes": {
            "total": len(probes.probes),
            "by_slice": dict(Counter(p.slice for p in probes.probes)),
            "by_kind": dict(sorted(Counter(p.probe.kind for p in probes.probes).items())),
            "repeated": sum(p.repeated for p in probes.probes),
        },
        "graph": {
            "content_hash": probes.graph.content_hash(),
            "entities": len(probes.graph.entities),
            "facts": len(probes.graph.facts),
            "sources": len(probes.graph.sources),
        },
        "store": {
            "backend": settings.store,
            "load_seconds": round(loaded, 2),
            **store_report,
        },
    }
    if rows:
        graph_rows = [r for r in rows if r["mode"] == "graph"]
        report["metrics"] = {
            wording: summarize([r for r in graph_rows if r["wording"] == wording])
            for wording in WORDINGS
            if any(r["wording"] == wording for r in graph_rows)
        }
        if settings.closed_book:
            report["memory"] = summarize(
                [r for r in rows if r["mode"] == "memory" and r["wording"] == wordings[0]]
            )
        report["agreement"] = agreement(rows)
        if earlier is not None:
            report["since"] = {
                "run": str(earlier.run),
                "changes": transitions(earlier.answers, rows),
            }
    write_json(run_dir / PROBE_METRICS_FILE, report)
    return report


def prepare(
    config: RunConfig,
    train_run: Path,
    step: int | None,
    *,
    earlier: Sequence[Probe] = (),
) -> ProbeSet:
    """The probes for ``train_run`` at ``step``."""
    settings = _settings(config)
    learned = exposure(history(train_run, step, settings.copies), settings.copies)
    worded = None
    if settings.wording != "plain":
        source = _run_dir(settings.wordings_dir, settings.wordings_run, "teacher")
        if not (source / PROBES_FILE).is_file():
            raise ConfigError(f"{source} holds no worded probes ({PROBES_FILE})")
        worded = {p.id: p for p in read_probes(source / PROBES_FILE) if p.has_indirect}
    return select(
        learned,
        settings,
        seed=config.seed,
        limit=config.planning.query_limit,
        worded=worded,
        earlier=earlier,
    )


def model_origin(gguf: Path, train_run: str | None, step: int | None) -> dict[str, Any]:
    """Which training made a model file, and whether it is the probed one.

    Read from the ``export.json`` next to the file. ``matches`` is ``None`` without one:
    ``old`` and ``new`` then describe the training run, not necessarily this model.
    """
    origin: dict[str, Any] = {"gguf": str(gguf), "trained_by": None, "matches": None}
    record = gguf.parent / EXPORT_REPORT
    if record.is_file():
        exported = _json(record)
        trained_by = exported.get("train_dir")
        origin["trained_by"] = Path(trained_by).name if trained_by else "no training (control)"
        origin["matches"] = train_run is not None and origin["trained_by"] == Path(train_run).name
        report = Path(train_run or "") / TRAIN_REPORT
        if origin["matches"] and report.is_file():
            made_at = exported.get("step") or _json(report).get("best_step")
            origin["matches"] = made_at == step
    return origin


def run(
    config: RunConfig,
    *,
    chat: ProbeChatFn | None = None,
    verbose: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Probe the configured model; returns the run directory and the report."""
    settings = _settings(config)
    earlier = None
    extra: dict[str, Any] = {}
    if settings.repeats:
        earlier = read_earlier(_run_dir(settings.repeat_dir, settings.repeat_run, "eval"))
        before = _json(earlier.run / PROBE_METRICS_FILE)
        probes = ProbeSet(
            load_kg(earlier.run / GRAPH_FILE),
            [p for p in earlier.probes if p.slice in settings.slices],
            before["selection"],
        )
        extra["train_run"] = before.get("train_run")
        if settings.wording != "plain" and not all(p.probe.has_indirect for p in probes.probes):
            raise ConfigError(f"{earlier.run} has probes without an indirect wording")
    else:
        if settings.train_dir is None and settings.train_run is None:
            raise ConfigError("[probe] needs train_dir, train_run, repeat_dir or repeat_run")
        train_run = _run_dir(settings.train_dir, settings.train_run, "finetune")
        extra["train_run"] = str(train_run)
        probes = prepare(config, train_run, settings.step)
    if not probes.probes:
        raise ConfigError(f"no probes to ask: {json.dumps(probes.info)}")
    if settings.store_only or chat is not None:
        run_dir = create_run_dir(config)
        answer = None if settings.store_only else chat
        report = probe_model(config, probes, run_dir, chat=answer, earlier=earlier, extra=extra)
        return run_dir, report
    with GGUFModel(config.inference, seed=config.seed, verbose=verbose) as model:
        run_dir = create_run_dir(config)
        extra["device"] = model.placement.to_dict()
        extra["model"] = model_origin(
            config.inference.resolved_gguf_path(), extra["train_run"], probes.info.get("step")
        )
        report = probe_model(
            config,
            probes,
            run_dir,
            chat=model.chat,
            count_tokens=model.count_tokens,
            earlier=earlier,
            extra=extra,
        )
    return run_dir, report


def probe_checkpoint(
    config: RunConfig,
    train_run: Path,
    step: int,
    model: GGUFModel,
    previous: Path | None,
) -> dict[str, Any]:
    """Probe the checkpoint of a running training that ``model`` holds.

    ``previous`` is the probe run of the scoring before: part of its probes is asked
    again, which shows what later steps made the model lose. The result is the entry
    for ``checkpoint_scores.jsonl``; a history that cannot be read is reported there
    and does not stop the scoring.
    """
    try:
        before = read_earlier(previous) if previous is not None else None
        probes = prepare(
            config, train_run, step, earlier=[p.probe for p in before.probes] if before else ()
        )
        if not probes.probes:
            return {"error": "no probes to ask", "selection": probes.info}
        run_dir = create_run_dir(replace(config, name=f"{config.name[:57]}-probes"))
        report = probe_model(
            config,
            probes,
            run_dir,
            chat=model.chat,
            count_tokens=model.count_tokens,
            earlier=before,
            extra={
                "train_run": str(train_run),
                "device": model.placement.to_dict(),
                "model": {"checkpoint_step": step, "trained_by": train_run.name, "matches": True},
            },
        )
    except (ConfigError, DatasetError, ExposureError, ProbeError, GraphStoreError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "dir": str(run_dir),
        "store_ok": report["store"]["ok"],
        "by_slice": {
            wording: {
                place: {k: m[k] for k in ("probes", "solved", "solved_interval", "parts_correct")}
                for place, m in metrics["by_slice"].items()
            }
            for wording, metrics in report["metrics"].items()
        },
        "changes": report.get("since", {}).get("changes"),
    }


def _settings(config: RunConfig) -> ProbeConfig:
    if config.probe is None:
        raise ConfigError('probing needs kind = "eval" and a [probe] section')
    return config.probe


def _run_dir(path: Path | None, name: str | None, kind: str) -> Path:
    found = path if path is not None else latest_run(kind, name or "")
    if found is None:
        raise ConfigError(f"no {kind} run named {name!r}")
    return found


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def _write_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def format_report(report: Mapping[str, Any]) -> str:
    """The report as text for the terminal."""
    store = report["store"]
    verdict = "all results right" if store["ok"] else "WRONG RESULTS"
    size = f"{report['graph']['facts']} facts loaded in {store['load_seconds']} s"
    lines = [f"store {store['backend']}: {verdict}, {size}"]
    for op, row in store["operations"].items():
        lines.append(
            f"  {op:<8} {row['right']}/{row['queries']} right, median {row['median_ms']} ms, "
            f"max {row['max_ms']} ms"
        )
    if "model" in report and not report["model"]["matches"]:
        made_by = report["model"]["trained_by"] or "an unknown training run"
        probed = f"{Path(str(report.get('train_run'))).name}, step {report['selection']['step']}"
        lines.append(f"note: the model comes from {made_by}, old and new describe {probed}")
    for note in report["selection"].get("missing_history", ()):
        lines.append(f"not covered: {note}")
    tables = [(f"graph, {w} wording", m) for w, m in report.get("metrics", {}).items()]
    if "memory" in report:
        tables.append(("from memory", report["memory"]))
    for title, metrics in tables:
        lines.append(f"{title}:")
        lines.append(f"  {'':<10}{'probes':>7}{'solved':>8}{'parts':>8}{'found':>8}{'cited':>8}")
        for name, row in [
            ("all", metrics["all"]),
            *metrics["by_slice"].items(),
            *metrics["by_kind"].items(),
            *metrics["by_source"].items(),
        ]:
            cells = [row.get(k) for k in ("solved", "parts_correct", "found", "cited")]
            shown = "".join(f"{'-' if c is None else format(c, '.2f'):>8}" for c in cells)
            lines.append(f"  {name:<10}{row['probes']:>7}{shown}")
        lines.append(f"  causes of wrong parts: {metrics['all']['causes'] or 'none'}")
    if report.get("agreement"):
        lines.append(f"both wordings, same answers: {report['agreement']['same_answers']:.2f}")
    for place, changes in report.get("since", {}).get("changes", {}).items():
        lines.append(f"asked before ({place}): {changes}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.probe", description=__doc__.split("\n", 1)[0]
    )
    parser.add_argument("config", type=Path, help='run config (kind = "eval" with [probe])')
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_dir, report = run(load_run_config(args.config, args.overrides), verbose=args.verbose)
    except (
        ConfigError,
        DatasetError,
        ExposureError,
        ProbeError,
        GraphStoreError,
        KnowledgeGraphError,
        BackendUnavailableError,
        ModelLoadError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    print(run_dir)
    return 0 if report["store"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
