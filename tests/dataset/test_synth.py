from __future__ import annotations

import itertools
import json
import random
import re

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import (
    ConfigError,
    PlanningConfig,
    RetrievalConfig,
    WorldsConfig,
    run_config_from_dict,
)
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset import synth
from ragdoll.dataset.curate import read_patches
from ragdoll.dataset.worlds import build_world
from ragdoll.dataset_files import load_dataset
from ragdoll.finetune.traces import replay_record

KB = paths.REPO_ROOT / "tests" / "data" / "kqapro-sample" / "kb.json"


def standin(messages, temperature=0.0):
    """A teacher that follows the prompts: questions name only the start entity."""
    system, user = messages[0]["content"], messages[-1]["content"]
    lines = re.findall(r"\[([^\]]+)\] (.+?) \| (.+?) \| (.+)", user)
    answer = re.search(r"^Answer: (.*)$", user, re.MULTILINE).group(1)
    if system.startswith("You write"):
        start = re.search(r"Start entity: (.*)", user).group(1)
        predicates = [p for _, _, p, _ in lines]
        steps = [f"What is the {p} at step {n}?" for n, p in enumerate(predicates, 1)]
        path = " of the ".join(reversed(predicates))
        question = f"What is the {path} of {start}?"
        text = json.dumps({"steps": steps, "question": question})
    else:
        parts = [f"The {p} of {s} is {o} [{i}]." for i, s, p, o in lines]
        text = " ".join(parts) + f" So the answer is {answer}."
    return Completion(text, None, text, user, 10, 5, "stop")


def config(**settings):
    return run_config_from_dict(
        {
            "name": "synth",
            "kind": "teacher",
            "seed": 3,
            "synth": {"sources": ["worlds"], "worlds_count": 3, **settings},
        }
    )


def test_config_rules():
    assert config().synth.variants == ("plain", "counterfactual", "absent")
    with pytest.raises(ConfigError, match="kqapro_kb"):
        config(sources=["kqapro"])
    with pytest.raises(ConfigError):
        config(min_hops=3, max_hops=2)
    with pytest.raises(ConfigError, match="teacher"):
        run_config_from_dict(
            {
                "name": "x",
                "kind": "eval",
                "eval": {"dataset_run": "d"},
                "synth": {"sources": ["worlds"]},
            }
        )


def test_chain_has_relation_hops_then_one_value():
    world = build_world(90001, WorldsConfig(count=1), seed=3)
    chain = synth.find_chain(world.kg, random.Random(1), 3)
    assert chain is not None and len(chain.facts) == 3
    assert all(f.object is not None for f in chain.facts[:-1])
    assert chain.answer.value is not None and chain.answer.subject == chain.entities[-1]
    for fact, direction, (here, there) in zip(
        chain.facts,
        chain.directions,
        zip(chain.entities, chain.entities[1:], strict=False),
        strict=False,
    ):
        ends = (
            (fact.subject, fact.object) if direction == "subject" else (fact.object, fact.subject)
        )
        assert ends == (here, there)


def test_hops_must_be_unique_in_the_whole_source():
    world = build_world(90001, WorldsConfig(count=1), seed=3)
    assert synth.find_chain(world.kg, random.Random(1), 3, unique_hop=lambda f, d: False) is None
    episodes = synth.KBEpisodes(config(sources=["kqapro"], kqapro_kb=str(KB)).synth, 3, set())
    kb = episodes.kb
    checked = 0
    for episode in itertools.islice(episodes.episodes(), 6):
        for fact in episode.kg.facts:
            if fact.object is None:
                continue
            subject, obj = episodes.nodes[fact.subject], episodes.nodes[fact.object]
            for direction, links in (("subject", kb.out[subject]), ("object", kb.into[obj])):
                count = sum(1 for raw, _ in links if raw.lower() == fact.predicate)
                assert episode.unique_hop(fact, direction) == (count == 1)
                checked += 1
    assert checked


def test_question_checks():
    world = build_world(90002, WorldsConfig(count=1), seed=3)
    chain = synth.find_chain(world.kg, random.Random(2), 2)
    names = {e.id: e.name for e in world.kg.entities}
    start, middle = names[chain.start], names[chain.entities[1]]
    predicate = chain.answer.predicate
    good = {"steps": ["a?", "b?"], "question": f"What is the {predicate} linked to {start}?"}
    question, _steps, problems = synth.check_question(world.kg, chain, good, ["x"])
    assert problems == [] and question == good["question"]
    bad = {"steps": ["a?"], "question": f"What is the {predicate} of {middle}, near Narnia?"}
    _q, _s, problems = synth.check_question(world.kg, chain, bad, [])
    text = " ".join(problems)
    assert "steps" in text and "start entity" in text and "intermediate" in text
    assert "Narnia" in text
    answer = str(chain.answer.value)
    leak = {"steps": ["a?", "b?"], "question": f"Is the {predicate} of {start} {answer}?"}
    assert "answer in the question" in " ".join(
        synth.check_question(world.kg, chain, leak, [answer])[2]
    )
    assert synth.check_question(world.kg, chain, {"skip": True}, [])[2] == [
        "skipped by the teacher"
    ]
    assert synth.parse_reply('```json\n{"skip": true}\n``` trailing') == {"skip": True}
    assert synth.parse_reply("no json") is None


@pytest.mark.parametrize(
    "text,predicate,others,turned",
    [
        ("What is the birth year of the person who employs Rosdra Works?", "employer", (), True),
        ("What does the employer of the Ostgormo Guild make?", "employer", (), True),
        ("Where is Ostgormo Guild's employer from?", "employer", (), True),
        ("What is the birth year of the person whose employer is Rosdra Works?", "employer", (), 0),
        ("What is the birth year of the person that Rosdra Works employs?", "employer", (), 0),
        ("What is the area of the region whose capital is Pelxan?", "capital", (), 0),
        ("Find the source region of Cormar River.", "region", ("source region",), 0),
        (
            "When was the series that Frasier is a derivative work of made?",
            "derivative work",
            (),
            1,
        ),
        ("How long is the series that Frasier is a derivative work of?", "derivative work", (), 0),
        ("When was the spouse of Amy Irving born?", "spouse", (), 0),
        ("What is in the city located in the region of Illinois?", "located in the region", (), 0),
    ],
)
def test_reversed_questions(text, predicate, others, turned):
    assert synth.asks_reversed(text, predicate, others) is bool(turned)


@pytest.mark.parametrize(
    "clause,turned",
    [
        ("Norist Sumar employs Rosdra Works", True),
        ("Rosdra Works is employed by Norist Sumar", True),
        ("Norist Sumar is the employer of the Rosdra Works", True),
        ("The employer of Rosdra Works is Norist Sumar", True),
        ("Norist Sumar is employed by Rosdra Works", False),
        ("Rosdra Works employs Norist Sumar", False),
        ("The employer of Norist Sumar is Rosdra Works", False),
        ("Norist Sumar has Rosdra Works as their employer", False),
    ],
)
def test_reversed_statements(clause, turned):
    assert synth.states_reversed(clause, "employer", "Norist Sumar", "Rosdra Works") is turned


def test_reversed_statement_reads_nested_names():
    campus, university = "Indiana University Bloomington", "Indiana University"
    right = f"The parent organization of {campus} is {university}"
    assert not synth.states_reversed(right, "parent organization", campus, university)
    wrong = f"The parent organization of {university} is {campus}"
    assert synth.states_reversed(wrong, "parent organization", campus, university)


def test_checks_refuse_a_turned_link():
    kg, chain = synth.reference_chain(synth.reasoning.reference("inverse-hop"))
    ref = synth.reasoning.reference("inverse-hop")
    value = str(chain.answer.value)
    assert synth.check_question(kg, chain, ref.reply(), [value])[2] == []
    start, link = kg.entity(chain.start).name, chain.facts[0]
    asked = chain.answer.predicate
    turned = {**ref.reply(), "question": f"What is the {asked} of the {link.predicate} of {start}?"}
    problem = f"turns {link.predicate!r} around"
    assert synth.check_question(kg, chain, turned, [value])[2] == [problem]
    subject = kg.entity(link.subject).name
    rest = ref.answer.split(f"[{link.id}]", 1)[1]
    answer = f"{subject} is the {link.predicate} of {start} [{link.id}]{rest}"
    assert f"{problem} before [{link.id}]" in synth.check_answer(kg, chain, ref.question, answer)
    # Sub-questions matter where they are trained on, in the notes of guided traces.
    steps = [f"What is the {link.predicate} of {start}?", *ref.reply()["steps"][1:]]
    reply = {**ref.reply(), "steps": steps}
    assert synth.check_question(kg, chain, reply, [value])[2] == []
    assert f"step 1 {problem}" in synth.check_question(kg, chain, reply, [value], guided=True)[2]


def test_batches_with_different_seeds_share_no_record_ids():
    made = {}
    for seed in (3, 4):
        cfg = config(sources=["worlds", "kqapro"], kqapro_kb=str(KB), kqapro_episodes=8)
        cfg = synth.dataclasses.replace(cfg, seed=seed)
        records, _ = synth.synthesize(cfg, standin, "stand-in", lambda result: None)
        made[seed] = {r.id for r in records}
        assert made[seed] and all(i.startswith(f"sy.s{seed}.") for i in made[seed])
    episodes = [{i.split(".", 2)[2] for i in ids} for ids in made.values()]
    # The same episode numbers come back, which used to give the same ids.
    assert episodes[0] & episodes[1] and not made[3] & made[4]


def test_answer_checks():
    world = build_world(90003, WorldsConfig(count=1), seed=3)
    chain = synth.find_chain(world.kg, random.Random(3), 2)
    template = synth.template_answer(world.kg, chain.facts)
    assert synth.check_answer(world.kg, chain, "q?", template) == []
    a, b = chain.facts
    swapped = template.replace(f"[{a.id}]", "[X]").replace(f"[{b.id}]", f"[{a.id}]")
    swapped = swapped.replace("[X]", f"[{b.id}]")
    assert "order" in " ".join(synth.check_answer(world.kg, chain, "q?", swapped))


@pytest.fixture
def synth_run(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    cfg = config(sources=["worlds", "kqapro"], kqapro_kb=str(KB), kqapro_episodes=6)
    run_dir, ok = synth.run(cfg, chat=standin)
    assert ok
    return run_dir


def test_run_writes_a_valid_dataset_whose_traces_replay(synth_run):
    report = json.loads((synth_run / synth.REPORT_FILE).read_text())
    assert report["records"] > 0 and report["validation_ok"]
    assert set(report["by_variant"]) == {"plain", "counterfactual", "absent"}
    records = []
    for split in ("train", "validation", "test"):
        records += load_dataset(synth_run, split)[1]
    assert len(records) == report["records"]
    retrieval, planning = RetrievalConfig(top_k=16, token_budget=4096), PlanningConfig(max_rounds=5)
    for record in records:
        assert not replay_record(record, retrieval, planning).problems, record.id
        params = record.provenance.params
        if params["variant"] == "absent":
            assert record.answer.startswith(NOT_IN_CONTEXT) and record.trace.pattern == "missing"
        if params["variant"] == "counterfactual":
            real = params["real_answer"][0]
            assert real not in record.answer and record.answer_keys[0] in record.answer
            assert params["source"] == "kqapro"
        if params["source"] == "worlds":
            assert "real_answer" not in params
    # The variants of one chain share question and split.
    by_question = {}
    for record in records:
        by_question.setdefault(record.question, set()).add(record.split)
    assert all(len(splits) == 1 for splits in by_question.values())


def test_patches_add_train_and_validation_only(synth_run):
    patches = read_patches(synth_run / synth.PATCHES_FILE)
    assert patches and {p.op for p in patches} == {"add"}
    assert {p.data["record"]["split"] for p in patches} <= {"train", "validation"}
    results = [json.loads(line) for line in (synth_run / synth.RESULTS_FILE).open()]
    assert results and all("outcome" in r for r in results)


def test_rejected_questions_fall_through(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))

    def lazy(messages, temperature=0.0):
        text = '{"steps": ["?"], "question": "What?"}'
        return Completion(text, None, text, "", 1, 1, "stop")

    run_dir, _ok = synth.run(config(worlds_count=1), chat=lazy)
    report = json.loads((run_dir / synth.REPORT_FILE).read_text())
    assert report["records"] == 0 and report["outcomes"] == {"question_rejected": 2}


def test_a_synth_run_is_found_by_dataset_run(synth_run):
    from ragdoll.dataset_files import locate_dataset

    assert locate_dataset(None, "synth") == synth_run


def test_test_entities_of_earlier_batches_are_excluded(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    probe = run_config_from_dict(
        {
            "name": "probe",
            "kind": "teacher",
            "seed": 3,
            "synth": {"sources": ["worlds"], "worlds_count": 3, "test_fraction": 0.8},
        }
    )
    run_dir, _ = synth.run(probe, chat=standin)
    held_out = set()
    for record in load_dataset(run_dir, "test")[1]:
        held_out.update(e.id for e in record.trace.graph.entities)
    settings = config(exclude_runs=["probe"]).synth
    assert held_out and synth.excluded_entities(settings) == held_out
    assert synth.excluded_entities(config().synth) == set()


def test_guided_synthesis_replays_and_keeps_only_evidence(tmp_path, monkeypatch):
    from dataclasses import replace

    from ragdoll.context import extract_citations
    from ragdoll.planning import GUIDED_SYSTEM_PROMPT, parse_plan

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    cfg = replace(
        config(
            sources=["worlds", "kqapro"],
            worlds_count=16,
            kqapro_kb=str(KB),
            kqapro_episodes=12,
            min_hops=3,
            max_hops=4,
        ),
        planning=PlanningConfig(guided=True, max_rounds=6),
    )
    directory, ok = synth.run(cfg, chat=standin)
    assert ok
    seen = set()
    prefixes = {}
    for split in ("train", "validation", "test"):
        manifest, records = load_dataset(directory, split)
        assert manifest["formats"]["planning"] == 2
        for record in records:
            trace = record.trace
            assert trace.planning_format == 2
            # Replay chooses the record's prompt even in a mixed dataset.
            replay = replay_record(record, RetrievalConfig(token_budget=4096), PlanningConfig())
            assert replay.ok, replay.problems
            assert replay.final_items == record.gold_context().items == record.citations
            assert trace.rounds[-1].action == "answer"
            assert 4 <= len(trace.rounds) <= 6
            if len(trace.rounds) == 6:
                seen.add("pivot")
                assert trace.rounds[0].queries[0].get("relation", "subject") == "subject"
                assert trace.rounds[1].queries[0]["relation"] == "object"
                assert trace.rounds[1].reply["discard"]
            for step in replay.steps[:-1]:
                assert step["messages"][0]["content"] == GUIDED_SYSTEM_PROMPT
                prompt = step["messages"][1]["content"]
                plan = parse_plan(step["target"])
                assert plan.note
                for item in (*extract_citations(plan.note), *plan.discard):
                    assert f"[{item}]" in prompt
                assert not set(plan.discard).intersection(record.citations)
                for q in plan.queries:
                    assert f"- {q['entity']}:" in prompt
            assert "Discarded item ids" not in replay.steps[-1]["messages"][1]["content"]
            # The missing, changed and plain answers become distinguishable only
            # after the final lookup, including in the model's retrieval notes.
            prefix = replay.steps[:-2]
            assert prefixes.setdefault(record.provenance.params["episode"], prefix) == prefix
            seen.add(record.provenance.params["variant"])
    assert seen == {"absent", "plain", "counterfactual", "pivot"}


def test_guided_goals_do_not_copy_teacher_leaks():
    question = "When was the builder of Tarnwick Mill founded?"
    goal = synth._lookup_goal(
        question, "Was Oredale Foundry founded in 1842?", "founding year", True
    )
    assert "Oredale" not in goal and "1842" not in goal
    step = "When was that builder founded?"
    assert synth._lookup_goal(question, step, "founding year", True) == step


def test_guided_coverage_rejects_missing_relations_and_leaks():
    from ragdoll.dataset.reasoning import reference

    ref = reference("three-hops-mixed")
    kg, chain = synth.reference_chain(ref)

    def problems(reply):
        return synth.check_question(kg, chain, reply, ["312 metre"], guided=True)[2]

    assert not problems(ref.reply())
    incomplete = {**ref.reply(), "question": "What is the elevation of the maker of Kestrel-9?"}
    assert "missing relation at step 2" in problems(incomplete)
    leaked = {**ref.reply(), "steps": [*ref.steps[:2], "What is the elevation of Dunmarsh?"]}
    assert "step 3 reveals a hidden endpoint" in problems(leaked)
    broken = ref.answer.replace("in Dunmarsh", "there")
    assert any("endpoint" in p for p in synth.check_answer(kg, chain, ref.question, broken))


def test_guided_depth_schedule_and_replay():
    from dataclasses import replace

    cfg = replace(
        config(min_hops=1, max_hops=5, worlds_count=10),
        planning=PlanningConfig(guided=True, max_rounds=7),
    )
    attempts = []
    records, report = synth.synthesize(cfg, standin, "fixture", attempts.append)
    assert [row["hops"] for row in attempts] == [1, 2, 3, 4, 5] * 4
    assert set(report["by_hops"]) == set(range(1, 6))
    for record in records:
        replay = replay_record(record, RetrievalConfig(token_budget=4096), cfg.planning)
        assert replay.ok and replay.final_items == record.citations
        assert len(record.citations) == record.provenance.params["hops"] - int(
            not record.answerable
        )
        assert len(record.trace.rounds) <= 7
    for low, high in ((0, 1), (1, 6)):
        with pytest.raises(ConfigError):
            config(min_hops=low, max_hops=high)


def test_train_depth_cycle_preserves_held_out_schedule():
    from dataclasses import replace

    cfg = replace(
        config(min_hops=1, max_hops=3, worlds_count=25),
        planning=PlanningConfig(guided=True, max_rounds=7),
    )
    with pytest.raises(ConfigError, match="train_hops"):
        replace(cfg.synth, train_hops=(1, 3))
    with pytest.raises(ConfigError, match="train_hops"):
        config(train_hops=[2, 3, 3])
    cycle = (1, 2, 3, 3)
    adapted = replace(cfg, synth=replace(cfg.synth, train_hops=cycle))
    attempts = []
    original, _ = synth.synthesize(cfg, standin, "fixture", lambda _: None)
    records, _ = synth.synthesize(adapted, standin, "fixture", attempts.append)

    def held_out(rows):
        return [r.to_dict() for r in rows if r.split != "train"]

    assert held_out(original) and held_out(original) == held_out(records)
    train = [
        row["hops"]
        for row, ep in zip(attempts, synth.world_episodes(cfg.synth, cfg.seed), strict=True)
        if synth.assign_split(
            ep.group, cfg.seed, cfg.synth.validation_fraction, cfg.synth.test_fraction
        )
        == "train"
    ]
    assert len(train) > 10 and train == list(itertools.islice(itertools.cycle(cycle), len(train)))


def test_readiness_curates_only_train_and_replays_every_decision(tmp_path, monkeypatch):
    from dataclasses import replace

    from ragdoll.dataset.curate import curate
    from ragdoll.records import split_path

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    planning = PlanningConfig(guided=True, max_rounds=7, stop_on_path=True)
    base, ok = synth.run(
        replace(config(worlds_count=25, min_hops=1, max_hops=5), planning=planning),
        chat=standin,
    )
    assert ok
    child, ok = curate(
        run_config_from_dict(
            {
                "kind": "dataset",
                "name": "readiness",
                "curate": {
                    "base_dir": str(base),
                    "guided_readiness": True,
                    "allowed_licences": ["Apache-2.0"],
                },
            }
        )
    )
    assert ok
    for split in ("validation", "test"):
        assert split_path(child, split).read_bytes() == split_path(base, split).read_bytes()
    originals = {r.id: r for r in load_dataset(base, "train")[1]}
    rows = {r.id: r for r in load_dataset(child, "train")[1]}
    depths = set()
    for r in rows.values():
        if r.id in originals:
            assert r == originals[r.id]
            continue
        parent = originals[r.provenance.params["parent"]]
        assert r.group == parent.group and r.provenance.lineage[-1]["op"] == "add"
        replay = replay_record(r, RetrievalConfig(token_budget=4096), planning)
        assert replay.ok, replay.problems
        assert set(replay.final_items) == set(r.citations)
        if r.provenance.params["readiness"] == "bridge":
            (gap,) = set(r.citations) - set(r.context.items)
            assert gap in r.citations[1:-1] and r.citations[-1] in r.context.items
            assert r.trace.pattern == "evidence_query"
            assert r.trace.rounds[0].expect == (gap,)
            assert [step.action for step in r.trace.rounds] == ["query", "answer"]
            assert gap not in r.trace.rounds[0].reply["note"]
        if r.trace.pattern != "evidence_ready":
            continue
        assert (parent.id + ".bridge" in rows) == (len(r.citations) >= 3)
        depths.add(len(r.citations))
        query = rows[parent.id + ".evidence_query"]
        missing = rows[parent.id + ".evidence_missing"]
        assert query.context == missing.context
        assert set(r.context.items) - set(query.context.items) == {r.citations[-1]}
        assert r.citations[-1] not in missing.trace.graph
        assert not missing.answerable and missing.answer.startswith(NOT_IN_CONTEXT)
        assert len(replay.rounds) == 1 and replay.rounds[0]["plan"]["action"] == "answer"
        a, b = [
            replay_record(x, RetrievalConfig(token_budget=4096), planning) for x in (query, missing)
        ]
        assert len(a.rounds) == len(b.rounds) == 2
        assert a.steps[0] == b.steps[0]
        assert a.rounds[0]["queries"][0]["query"]["op"] == "about"
        assert a.steps[1]["target"] != b.steps[1]["target"]
    assert depths == {1, 2, 3, 4, 5}
